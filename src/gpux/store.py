"""Durable records of every attempt to run a job remotely.

An attempt is one try at running one job on one service. Its record is written
to disk BEFORE each remote step, so a crash or a lost connection can never make
gpux forget that something might be running.

Two questions are tracked separately:

    submit: did the service accept it?   (Kaggle: the notebook. Colab: the VM.)
    launch: did the user's script start?
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# submit states
PREPARED = "prepared"
SUBMITTING = "submitting"
REJECTED = "rejected"
ACCEPTED = "accepted"
UNKNOWN = "unknown"

# launch states
NOT_SENT = "not_sent"
QUEUED = "queued"
SENDING = "sending"
NOT_STARTED = "not_started"  # the wrapper ran and declined to start the script
STARTED = "started"
LAUNCH_UNKNOWN = "launch_unknown"
FINISHED = "finished"
LOST = "lost"
SETUP_FAILED = "setup_failed"  # packages could not be installed; the script never ran

# Uncertain states can still move forward when evidence turns up later. Nothing
# ever moves back to a state from which the job would be sent again.
SUBMIT_MOVES = {
    PREPARED: {SUBMITTING, REJECTED},
    SUBMITTING: {REJECTED, ACCEPTED, UNKNOWN},
    UNKNOWN: {ACCEPTED},
    REJECTED: set(),
    ACCEPTED: set(),
}
LAUNCH_MOVES = {
    NOT_SENT: {QUEUED, SENDING},
    QUEUED: {STARTED, NOT_STARTED, FINISHED, LOST, SETUP_FAILED},
    SENDING: {STARTED, NOT_STARTED, FINISHED, LAUNCH_UNKNOWN, SETUP_FAILED},
    LAUNCH_UNKNOWN: {STARTED, NOT_STARTED, FINISHED, LOST, SETUP_FAILED},
    STARTED: {FINISHED, LOST, SETUP_FAILED},  # Kaggle says "running" before the wrapper says anything
    LOST: {FINISHED, NOT_STARTED, SETUP_FAILED},
    NOT_STARTED: set(),
    FINISHED: set(),
    SETUP_FAILED: set(),
}


class InvalidMove(Exception):
    """A state change that would contradict what is already recorded."""


def new_id() -> str:
    return secrets.token_hex(8)


@dataclass
class Attempt:
    attempt_id: str
    run_id: str
    service: str  # "colab" or "kaggle"
    account: str
    name: str  # the resource name gpux intends to create
    source_hash: str  # hash of the exact source sent to the service
    run_dir: str
    label: str = ""  # for a race, the value this attempt is testing
    group: str = ""  # the setting a seeded job belongs to; "" when not seeded
    seed: int | None = None
    resumed_from: str = ""  # the run whose files this attempt started from
    pip: list[str] = field(default_factory=list)  # packages installed before the script
    need_gpu: bool = True
    time_limit: int = 1800
    queue_limit: int = 1200

    submit: str = PREPARED
    launch: str = NOT_SENT
    detail: str = ""
    result: dict[str, Any] | None = None

    # Identity confirmed by the provider
    notebook: str = ""  # Kaggle owner/slug
    notebook_id: int | None = None
    version: int | None = None
    url: str = ""
    endpoint: str = ""  # Colab
    sessions_before: list[str] | None = None

    released: bool = False
    release_error: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def outcome(self) -> dict[str, Any]:
        """The result, for code that has already checked there is one."""
        if self.result is None:
            raise ValueError(f"attempt {self.attempt_id} has no result yet")
        return self.result

    @property
    def may_retry(self) -> bool:
        """True only if the script did not start and can no longer start."""
        return self.submit == REJECTED or self.launch == NOT_STARTED

    @property
    def connection_dropped(self) -> bool:
        """True if only a lost connection kept the script from starting."""
        return self.launch == NOT_STARTED and (self.result or {}).get("reason") == "connection"

    @property
    def settled(self) -> bool:
        """True if there is nothing more to learn about this attempt."""
        return self.may_retry or self.launch in (FINISHED, SETUP_FAILED)

    @property
    def unfinished(self) -> bool:
        """True if `gpux check` could still learn something."""
        return self.submit not in (PREPARED, REJECTED) and not self.settled and not self.released

    @property
    def may_hold_resource(self) -> bool:
        """True if a VM or notebook may still exist because of this attempt."""
        return not self.released and self.submit in (SUBMITTING, UNKNOWN, ACCEPTED)


def state_dir() -> Path:
    override = os.environ.get("GPUX_STATE_DIR")
    if override:
        return Path(override)
    base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "gpux"


class Store:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else state_dir()
        self.attempts = self.root / "attempts"
        self.locks = self.root / "locks"
        for folder in (self.root, self.attempts, self.locks, self.root / "colab"):
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            folder.chmod(0o700)

    @property
    def colab_config(self) -> Path:
        """Session file for Colab's CLI. It holds tokens; gpux never opens it."""
        return self.root / "colab" / "sessions.json"

    def save(self, attempt: Attempt) -> None:
        """Write the record so that a crash leaves the old or the new version."""
        attempt.updated_at = time.time()
        # mkstemp creates the file readable only by its owner (0600).
        fd, tmp = tempfile.mkstemp(dir=self.attempts, prefix=".tmp-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(asdict(attempt), f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.attempts / f"{attempt.attempt_id}.json")
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        # The rename itself is only durable once the folder is synced.
        folder = os.open(self.attempts, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)

    def move(
        self,
        attempt: Attempt,
        *,
        submit: str | None = None,
        launch: str | None = None,
        **changes: Any,
    ) -> None:
        """Change state, and any other fields, in a single write."""
        for current, new, moves in (
            (attempt.submit, submit, SUBMIT_MOVES),
            (attempt.launch, launch, LAUNCH_MOVES),
        ):
            if new and new != current and new not in moves[current]:
                raise InvalidMove(f"{attempt.attempt_id}: {current} -> {new}")
        for key in changes:
            if not hasattr(attempt, key):
                raise AttributeError(key)
        attempt.submit = submit or attempt.submit
        attempt.launch = launch or attempt.launch
        for key, value in changes.items():
            setattr(attempt, key, value)
        self.save(attempt)

    def load(self, attempt_id: str) -> Attempt:
        path = self.attempts / f"{attempt_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Attempt)}
        return Attempt(**{k: v for k, v in data.items() if k in known})

    def all(self, run_id: str | None = None) -> list[Attempt]:
        found = [self.load(p.stem) for p in self.attempts.glob("[!.]*.json")]
        if run_id:
            found = [a for a in found if a.run_id == run_id]
        return sorted(found, key=lambda a: a.created_at)

    @contextlib.contextmanager
    def lock_run(self, run_id: str) -> Iterator[bool]:
        """Yield True if this process now owns the run.

        `gpux run` holds the lock while it works. The system drops it if the
        process dies, so a free lock means nobody is working on the run.
        """
        with open(self.locks / f"{run_id}.lock", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    def recover(self, attempt: Attempt) -> None:
        """Reread a record left mid-step by a crash. Call with the run locked."""
        if attempt.submit == SUBMITTING:
            self.move(
                attempt,
                submit=UNKNOWN,
                detail="gpux stopped while submitting, so the job may exist",
            )
        if attempt.launch == SENDING:
            self.move(
                attempt,
                launch=LAUNCH_UNKNOWN,
                detail="gpux stopped while launching, so the script may have run",
            )
