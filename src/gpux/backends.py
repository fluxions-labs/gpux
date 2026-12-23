"""The two services, driven through their official command-line tools.

Both classes offer the same operations:

    account()           who is signed in
    run(attempt, ...)   submit, follow and collect one attempt
    check(attempt)      look again at an unfinished attempt; never starts anything
    verify(attempt)     prove that a remote resource belongs to this attempt
    release(attempt)    remove it, only if verify() succeeds

gpux never reads or stores credentials.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import remote
from . import store as st
from .store import Attempt, Store

TESTED_VERSIONS = {"colab": "0.8.1", "kaggle": "2.2.6"}
COLAB_SCOPES = ("colaboratory", "userinfo.email")

LAUNCH_WAIT = 180  # seconds to hear GPUX_STARTED from Colab
PROVIDER_EXTRA = 15 * 60  # Kaggle's own timeout, beyond the script's limit
LOCAL_EXTRA = 20 * 60  # how long this machine waits beyond the script's limit

Say = Callable[[str], None]


def kaggle_budget(time_limit: int, pip: list[str]) -> int:
    """Seconds asked of Kaggle for a job: the script, packing, and pip if any.
    The same number drives ordering, eligibility and the push itself."""
    return time_limit + PROVIDER_EXTRA + (remote.SETUP_LIMIT if pip else 0)


class ServiceProblem(Exception):
    """The service could not be used or understood. Says nothing about the job."""


class NotInstalled(ServiceProblem):
    pass


@dataclass
class Reply:
    code: int | None  # None if the command timed out
    out: str


@dataclass
class Proof:
    ok: bool
    reason: str
    gone: bool = False  # the resource no longer exists


def seconds_setting(name: str, default: float) -> float:
    """Timings can be shortened through the environment by the tests."""
    return float(os.environ.get(name, default))


class Tool:
    """Runs one provider's command-line program."""

    def __init__(self, program: str):
        self.program = program

    def path(self) -> str:
        found = shutil.which(self.program)
        if not found:  # pipx's folder is often missing from PATH
            local = Path.home() / ".local" / "bin" / self.program
            found = str(local) if local.exists() and not os.environ.get("GPUX_STRICT_PATH") else None
        if not found:
            raise NotInstalled(f"the {self.program} command is not installed")
        return found

    def start(self, args: list[str], env: dict[str, str] | None = None) -> subprocess.Popen:
        # Its own session: Ctrl-C reaches gpux only, so gpux can stop in order
        # instead of having a submission cut off halfway.
        return subprocess.Popen(
            [self.path(), *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env={**os.environ, **(env or {})},
            start_new_session=True,
        )

    def run(self, *args: str, timeout: float = 120, env: dict[str, str] | None = None) -> Reply:
        proc = self.start(list(args), env)
        try:
            out, _ = proc.communicate(timeout=timeout)
            return Reply(proc.returncode, out)
        except subprocess.TimeoutExpired:
            kill(proc)
            out, _ = proc.communicate()
            return Reply(None, out or "")
        except BaseException:
            kill(proc)
            raise

    def version(self) -> str:
        args = ["version"] if self.program == "colab" else ["--version"]
        found = re.search(r"\d+\.\d+\.\d+", self.run(*args, timeout=60).out)
        return found.group(0) if found else "unknown"


def kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class LineReader:
    """Reads a process's output in the background so waiting can have a limit."""

    def __init__(self, proc: subprocess.Popen):
        self.proc = proc
        assert proc.stdout is not None  # always started with a pipe
        self.stdout = proc.stdout
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        try:
            for line in self.stdout:
                self.lines.put(line.rstrip("\n"))
        except ValueError:
            pass
        self.lines.put(None)

    def next(self, timeout: float) -> str | None:
        """One line. None at the end; raises queue.Empty if nothing arrived."""
        return self.lines.get(timeout=timeout)


def tail(text: str, lines: int = 3) -> str:
    kept = [l.strip() for l in text.splitlines() if l.strip()]
    return " / ".join(kept[-lines:])[:400]


def read_result(folder: Path, attempt_id: str) -> dict | None:
    """result.json if it is this attempt's, otherwise the marker in the log."""
    try:
        data = json.loads((folder / "result.json").read_text())
        if data.get("attempt") == attempt_id:
            return data
    except (OSError, ValueError, AttributeError):
        pass
    try:
        log = (folder / "log.txt").read_text(errors="replace")
    except OSError:
        return None
    return remote.find_marker(log, remote.RESULT, attempt_id) or remote.find_marker(
        log, remote.NOT_STARTED, attempt_id
    )


def unpack_outputs(folder: Path) -> bool:
    """True once every packed file is in outputs/.

    Files are unpacked beside it first, so a half-finished outputs/ never
    looks complete.
    """
    archive, target, partial = folder / "outputs.zip", folder / "outputs", folder / "outputs.part"
    if archive.exists():
        shutil.rmtree(partial, ignore_errors=True)
        try:
            with zipfile.ZipFile(archive) as z:
                z.extractall(partial)
            shutil.rmtree(target, ignore_errors=True)
            partial.rename(target)
            archive.unlink()
        except (zipfile.BadZipFile, OSError):
            return False  # keep the archive; the next download replaces it
    return target.exists()


class Backend:
    name = ""
    label = ""

    def __init__(self, store: Store, cancel: threading.Event | None = None):
        self.store = store
        # Set by Ctrl-C. Submissions always finish; only waiting is cut short.
        self.cancel = cancel or threading.Event()
        self.tool = Tool(self.name)
        self.poll = seconds_setting("GPUX_POLL", 10)
        self.launch_wait = seconds_setting("GPUX_LAUNCH_WAIT", LAUNCH_WAIT)
        self.local_extra = seconds_setting("GPUX_LOCAL_EXTRA", LOCAL_EXTRA)
        self.drop_wait = seconds_setting("GPUX_DROP_WAIT", 5)

    def folder(self, attempt: Attempt) -> Path:
        path = Path(attempt.run_dir) / attempt.service / attempt.attempt_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def settle(self, attempt: Attempt, result: dict) -> bool:
        """Record the wrapper's report. True if the attempt is now complete.

        An attempt is finished only when its files have arrived too. Until then
        the remote copy is the only one, so it must stay reachable.
        """
        if result.get("status") == "not_started":
            reason = "the machine had no GPU" if result.get("reason") == "no_gpu" else "it was not started"
            self.store.move(attempt, launch=st.NOT_STARTED, result=result, detail=reason)
            return True
        if result.get("status") == "setup_failed":
            detail = str(result.get("detail", "")).strip().splitlines()
            self.store.move(attempt, launch=st.SETUP_FAILED, result=result, detail=f"pip: {detail[-1] if detail else '?'}")
            return True
        if unpack_outputs(self.folder(attempt)) or not result.get("files"):
            self.store.move(attempt, launch=st.FINISHED, result=result, detail="")
            return True
        self.store.move(
            attempt,
            launch=attempt.launch if attempt.launch == st.LOST else st.STARTED,
            result=result,
            detail="its files could not be downloaded yet",
        )
        return False

    def close(self, attempt: Attempt, why: str) -> None:
        """The remote copy is gone: settle with whatever is on this computer."""
        result = attempt.result or read_result(self.folder(attempt), attempt.attempt_id)
        if not attempt.settled:
            if result and not self.settle(attempt, result):
                result = {**result, "complete": False, "download_failed": True}
                self.store.move(attempt, launch=st.FINISHED, result=result, detail="")
            elif not result and st.LOST in st.LAUNCH_MOVES[attempt.launch]:
                self.store.move(attempt, launch=st.LOST, detail=why)
        self.store.move(attempt, released=True, release_error="")

    def same_account(self, attempt: Attempt) -> Proof:
        try:
            current = self.account()
        except ServiceProblem as e:
            return Proof(False, f"could not confirm the account ({e})")
        if current.lower() != attempt.account.lower():
            return Proof(False, "it was created by a different account from the one signed in")
        return Proof(True, "same account")

    # Provided by each service
    def account(self) -> str:
        raise NotImplementedError

    def run(self, attempt: Attempt, payload: str, say: Say, log: Say) -> None:
        raise NotImplementedError

    def check(self, attempt: Attempt, say: Say) -> None:
        raise NotImplementedError

    def verify(self, attempt: Attempt) -> Proof:
        raise NotImplementedError

    def release(self, attempt: Attempt) -> Proof:
        raise NotImplementedError

    # Kaggle only
    offer: Any = None  # set by the scheduler when the user could switch to Colab

    def quota(self) -> dict:
        raise NotImplementedError

    # Colab only
    def cost(self) -> str:
        raise NotImplementedError

    def unexplained(self, attempt: Attempt) -> list[str]:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Kaggle
# --------------------------------------------------------------------------- #

PUSHED = re.compile(r"Kernel version (\d+) successfully pushed\.\s+.*?(https?://\S+)")
STATUS = re.compile(r'has status "(?:KernelWorkerStatus\.)?(\w+)"')
KAGGLE_REFUSED = re.compile(r"^(400|401|403|429) Client Error\b.*/SaveKernel\b", re.M)
NOT_FOUND = re.compile(r"^404 Client Error\b", re.M)
PULL_FORBIDDEN = re.compile(r"^403 Client Error\b.*/GetKernel\b", re.M)

# Raised by the CLI before it sends anything. "Kernel push error:" is left out
# on purpose: the CLI prints it for any error the server attached to its reply.
KAGGLE_INVALID = re.compile(
    r"^(Invalid folder:|Metadata file not found:|Title must be at least|"
    r"A source file must be specified|Source file not found:|"
    r"ID or slug must be specified|A valid language must be specified|"
    r"A valid kernel type must be specified)",
    re.M,
)
KAGGLE_DONE = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}


def classify_push(reply: Reply) -> tuple[str, dict]:
    """Decide what a push reply proves. Anything unfamiliar is UNKNOWN."""
    found = PUSHED.search(reply.out)
    if found:
        return st.ACCEPTED, {"version": int(found.group(1)), "url": found.group(2)}
    if reply.code and (KAGGLE_REFUSED.search(reply.out) or KAGGLE_INVALID.search(reply.out)):
        return st.REJECTED, {}
    return st.UNKNOWN, {}


class Kaggle(Backend):
    name = "kaggle"
    label = "Kaggle"

    def account(self) -> str:
        # `config view` answers from a cache; `quota` proves the sign-in works.
        self.quota()
        found = re.search(r"^- username: (\S+)", self.tool.run("config", "view").out, re.M)
        if not found or found.group(1) == "None":
            raise ServiceProblem("could not read the Kaggle username")
        return found.group(1)

    def quota(self) -> dict:
        """Hours of GPU left this week, and in total."""
        reply = self.tool.run("quota", "--format", "json")
        try:
            rows = json.loads(reply.out[reply.out.index("[") :])
            gpu = next(r for r in rows if r["resource"] == "GPU")
            return {
                "remaining": float(gpu["remaining"].rstrip("h")),
                "total": float(gpu["total"].rstrip("h")),
                "refresh": gpu.get("refreshAt", ""),
            }
        except (ValueError, KeyError, StopIteration, TypeError):
            raise ServiceProblem(f"not signed in to Kaggle, or no reply: {tail(reply.out)}")

    # ---- submitting ----

    def submit(self, attempt: Attempt, payload: str) -> None:
        notebook = f"{attempt.account}/{attempt.name}"
        self.store.move(attempt, submit=st.SUBMITTING, notebook=notebook)
        with tempfile.TemporaryDirectory(prefix="gpux-") as folder:
            Path(folder, "main.py").write_text(payload, encoding="utf-8")
            meta = {
                "id": notebook,
                "title": attempt.name,
                "code_file": "main.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": attempt.need_gpu,
                "enable_internet": True,
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            Path(folder, "kernel-metadata.json").write_text(json.dumps(meta))
            args = ["kernels", "push", "-p", folder, "-t", str(kaggle_budget(attempt.time_limit, attempt.pip))]
            if attempt.need_gpu:
                args += ["--accelerator", "NvidiaTeslaT4"]
            reply = self.tool.run(*args, timeout=seconds_setting("GPUX_PUSH_WAIT", 180))

        state, found = classify_push(reply)
        if state == st.ACCEPTED:
            match = re.search(r"/code/([^/\s]+/[^/\s]+)", found["url"])
            if match and match.group(1).lower() != notebook.lower():
                # Kaggle chose another name. Record what it confirmed.
                found["notebook"] = match.group(1)
            self.store.move(attempt, submit=st.ACCEPTED, launch=st.QUEUED, **found)
            self._learn_id(attempt)
            return
        self.store.move(attempt, submit=state, detail=tail(reply.out) or "no reply from Kaggle")
        if state == st.UNKNOWN:
            self.reconcile(attempt)

    def _pull(self, notebook: str, version: int | None) -> tuple[dict, str] | Reply:
        """(metadata, source) of one version, or the CLI's reply on failure."""
        with tempfile.TemporaryDirectory(prefix="gpux-") as folder:
            reply = self.tool.run("kernels", "pull", f"{notebook}/{version}", "-m", "-p", folder)
            try:
                meta = json.loads(Path(folder, "kernel-metadata.json").read_text())
                return meta, Path(folder, Path(meta["code_file"]).name).read_text(encoding="utf-8")
            except (OSError, ValueError, KeyError):
                return reply

    def _is_ours(self, attempt: Attempt, meta: dict, source: str) -> Proof:
        if meta.get("id", "").lower() != attempt.notebook.lower():
            return Proof(False, "Kaggle returned a different notebook")
        if attempt.notebook_id is not None and meta.get("id_no") != attempt.notebook_id:
            return Proof(False, "its notebook ID differs from the one gpux created")
        if attempt.attempt_id not in source or remote.source_hash(source) != attempt.source_hash:
            return Proof(False, "its source is not what gpux submitted")
        return Proof(True, "ID and source match")

    def _learn_id(self, attempt: Attempt) -> None:
        pulled = self._pull(attempt.notebook, attempt.version)
        if isinstance(pulled, tuple) and self._is_ours(attempt, *pulled).ok:
            self.store.move(attempt, notebook_id=pulled[0].get("id_no"))

    def version_absent(self, notebook: str, version: int) -> bool:
        """True only if both lookups say 404. Quick Save versions do show up."""
        status = self.tool.run("kernels", "status", f"{notebook}/{version}")
        if not NOT_FOUND.search(status.out):
            return False
        pulled = self._pull(notebook, version)
        return isinstance(pulled, Reply) and bool(NOT_FOUND.search(pulled.out))

    def reconcile(self, attempt: Attempt) -> bool:
        """After an unclear reply, accept only on evidence of exactly version 1.

        The name is random, so a notebook there with our source is ours. "Not
        found" proves nothing: the push may still be on its way.
        """
        if self.status(attempt.notebook, 1) is None:
            return False
        pulled = self._pull(attempt.notebook, 1)
        if not isinstance(pulled, tuple) or not self._is_ours(attempt, *pulled).ok:
            return False
        if not self.version_absent(attempt.notebook, 2):
            return False
        self.store.move(
            attempt,
            submit=st.ACCEPTED,
            launch=st.QUEUED,
            version=1,
            notebook_id=pulled[0].get("id_no"),
            url=f"https://www.kaggle.com/code/{attempt.notebook}",
            detail="",
        )
        return True

    # ---- following ----

    def status(self, notebook: str, version: int | None) -> str | None:
        found = STATUS.search(self.tool.run("kernels", "status", f"{notebook}/{version}").out)
        return found.group(1) if found else None

    def run(self, attempt: Attempt, payload: str, say: Say, log: Say) -> None:
        self.submit(attempt, payload)
        if attempt.submit != st.ACCEPTED:
            return
        say(f"queued on Kaggle: {attempt.url}")
        target = f"{attempt.notebook}/{attempt.version}"
        queued_at = time.monotonic()
        queue_until = queued_at + attempt.queue_limit
        say_at = queued_at + 60
        finish_by = None
        offer = self.offer
        feed: KaggleFeed | None = None
        try:
            while True:
                status = self.status(attempt.notebook, attempt.version)
                now = time.monotonic()
                if status in KAGGLE_DONE:
                    if feed:
                        self._show(feed, attempt, wait=min(5, self.poll))
                    self.collect(attempt)
                    # Whatever the live view missed is in the saved log.
                    for line in script_lines(self.folder(attempt), attempt)[feed.shown if feed else 0 :]:
                        log(line)
                    return
                if status and status not in ("QUEUED", "NEW_SCRIPT") and finish_by is None:
                    say("Kaggle machine is running")
                    finish_by = now + attempt.time_limit + self.local_extra
                    if attempt.pip:
                        finish_by += remote.SETUP_LIMIT
                    feed = KaggleFeed(self.tool, target, attempt.attempt_id, log, self.cancel)
                if self.cancel.is_set():
                    self.store.move(attempt, detail="you stopped watching; Kaggle may still run it")
                    return
                if finish_by is None and now > say_at:
                    say(f"still in Kaggle's queue after {round((now - queued_at) / 60)} min")
                    say_at = now + 120
                if finish_by is None and now > queue_until:
                    self.store.move(attempt, detail="still queued on Kaggle when --queue-limit ran out")
                    return
                if finish_by is not None and now > finish_by:
                    self.store.move(attempt, detail="Kaggle did not report a finish in time")
                    return
                if feed:
                    self._show(feed, attempt, wait=self.poll)
                elif offer and finish_by is None and offer.accepted(now - queued_at, self.poll):
                    say("cancelling the Kaggle job first")
                    if self.withdraw(attempt):
                        return
                    say("could not prove it was cancelled before it started, so staying with Kaggle")
                    offer = None
                elif not offer:
                    self.cancel.wait(self.poll)
        finally:
            if feed:
                feed.close()

    def withdraw(self, attempt: Attempt) -> bool:
        """Cancel a queued job. True only if it never started and no longer can.

        Kaggle's CLI has no cancel command, so this deletes the notebook. The
        status is read last, right before deleting, to keep the gap in which
        Kaggle could still start the job as short as possible.
        """
        if not self.verify(attempt).ok or self.status(attempt.notebook, attempt.version) != "QUEUED":
            return False
        self.tool.run("kernels", "delete", attempt.notebook, "-y")
        for tries in range(4):  # the list can lag behind the deletion
            if self.notebook_absent(attempt.notebook):
                self.store.move(
                    attempt, launch=st.NOT_STARTED, detail="cancelled while queued", released=True, release_error=""
                )
                return True
            time.sleep(self.poll * tries / 4)
        return False

    def _show(self, feed: KaggleFeed, attempt: Attempt, wait: float) -> None:
        feed.pump(wait)
        if feed.started and attempt.launch == st.QUEUED:
            self.store.move(attempt, launch=st.STARTED)

    def collect(self, attempt: Attempt) -> None:
        """Fetch files and the saved log of a version that has ended."""
        folder = self.folder(attempt)
        target = f"{attempt.notebook}/{attempt.version}"
        for tries in range(3):
            reply = self.tool.run("kernels", "output", target, "-p", str(folder), "-o", timeout=1800)
            if reply.code == 0:
                break
            time.sleep(self.poll * tries)
        saved = folder / f"{attempt.notebook.split('/')[1]}.log"
        if saved.exists():
            (folder / "log.txt").write_text(plain_log(saved.read_text(errors="replace")))
            saved.unlink()
        result = read_result(folder, attempt.attempt_id)
        if result:
            self.settle(attempt, result)
        elif reply.code == 0:
            self.store.move(attempt, launch=st.LOST, detail="the outcome could not be recovered")
        else:
            self.store.move(attempt, detail=f"finished, but its files could not be fetched: {tail(reply.out)}")

    def check(self, attempt: Attempt, say: Say) -> None:
        if attempt.submit == st.UNKNOWN and not self.reconcile(attempt):
            say(f"cannot confirm whether Kaggle accepted {attempt.notebook}")
            return
        if attempt.submit != st.ACCEPTED or attempt.settled:
            return
        status = self.status(attempt.notebook, attempt.version)
        if status in KAGGLE_DONE:
            self.collect(attempt)
        else:
            self.store.move(attempt, detail=f"Kaggle says: {(status or 'no answer').lower()}")

    # ---- cleaning up ----

    def notebook_absent(self, notebook: str) -> bool:
        """True only if the owner's whole notebook list lacks this one.

        Kaggle does not say when more pages follow, so gpux reads on until it
        gets an empty page. Anything unexpected means "not confirmed".
        """
        for page in range(1, 101):
            reply = self.tool.run(
                "kernels", "list", "--mine", "--sort-by", "dateCreated",
                "--page-size", "100", "--page", str(page), "--format", "json",
            )
            if reply.code != 0:
                return False
            if reply.out.strip() == "Not found":
                return True
            try:
                refs = [row["ref"].lower() for row in json.loads(reply.out[reply.out.index("[") :])]
            except (ValueError, KeyError, TypeError, AttributeError):
                return False
            if not refs or notebook.lower() in refs:
                return False
        return False

    def verify(self, attempt: Attempt) -> Proof:
        account = self.same_account(attempt)
        if not account.ok:
            return account
        if attempt.submit == st.UNKNOWN and not self.reconcile(attempt):
            return Proof(False, "Kaggle never confirmed it, so gpux cannot prove it is yours to delete")
        if attempt.submit != st.ACCEPTED:
            return Proof(False, "Kaggle never accepted it")
        pulled = self._pull(attempt.notebook, attempt.version)
        if isinstance(pulled, Reply):
            # GetKernel can return 403 for a deleted private notebook.
            missing = NOT_FOUND.search(pulled.out) or PULL_FORBIDDEN.search(pulled.out)
            if missing and self.notebook_absent(attempt.notebook):
                return Proof(False, "it no longer exists", gone=True)
            return Proof(False, f"Kaggle did not return it ({tail(pulled.out, 1)})")
        ours = self._is_ours(attempt, *pulled)
        if not ours.ok:
            return ours
        if attempt.notebook_id is None:
            self.store.move(attempt, notebook_id=pulled[0].get("id_no"))
        if attempt.version != 1:
            return Proof(False, "it has versions that this attempt did not create")
        if not self.version_absent(attempt.notebook, 2):
            return Proof(False, "it may have newer versions, and deleting removes every version")
        return Proof(True, "ID, source and only version match")

    def release(self, attempt: Attempt) -> Proof:
        proof = self.verify(attempt)
        if proof.gone:
            self.close(attempt, "its notebook is gone and left no result")
            return proof
        if not proof.ok:
            self.store.move(attempt, release_error=proof.reason)
            return proof
        reply = self.tool.run("kernels", "delete", attempt.notebook, "-y")
        if reply.code != 0:
            self.store.move(attempt, release_error=tail(reply.out) or "no reply")
            return Proof(False, f"Kaggle did not confirm the deletion ({attempt.release_error})")
        self.close(attempt, "it was removed before its result was collected")
        return Proof(True, "deleted")


class KaggleFeed:
    """Live view of a running notebook's log.

    Display only: the follower can exit while the job is still queued or
    running, so its exit never says anything about the job. It is simply
    restarted. Kaggle then replays from the top, so lines already read are
    skipped.
    """

    def __init__(self, tool: Tool, target: str, attempt_id: str, log: Say, cancel: threading.Event):
        self.tool, self.target, self.attempt_id, self.log = tool, target, attempt_id, log
        self.cancel = cancel
        self.read = 0  # lines received, for skipping after a restart
        self.shown = 0  # lines of the script's own output
        self.started = self.reported = False
        self._open()

    def _open(self) -> None:
        self.reader = LineReader(self.tool.start(["kernels", "logs", "-f", self.target]))
        self.position = 0

    def pump(self, wait: float) -> None:
        until = time.monotonic() + wait
        while (left := until - time.monotonic()) > 0 and not self.cancel.is_set():
            try:
                line = self.reader.next(min(left, 0.5))
            except queue.Empty:
                continue
            if line is None:
                self.cancel.wait(left)
                self._open()
                return
            self.position += 1
            if self.position > self.read:
                self.read = self.position
                self._take(line)

    def _take(self, line: str) -> None:
        if remote.find_marker(line, remote.STARTED, self.attempt_id) or remote.find_marker(
            line, remote.SETUP, self.attempt_id
        ):
            self.started = True  # for display, pip's output counts too
        elif remote.find_marker(line, remote.RESULT, self.attempt_id):
            self.reported = True  # the rest is Kaggle converting the notebook
        elif self.started and not self.reported:
            self.log(line)
            self.shown += 1

    def close(self) -> None:
        kill(self.reader.proc)


def script_lines(folder: Path, attempt: Attempt) -> list[str]:
    """The script's own output, cut out of the saved log."""
    try:
        lines = (folder / "log.txt").read_text(errors="replace").splitlines()
    except OSError:
        return []
    start = end = None
    for i, line in enumerate(lines):
        if start is None and (
            remote.find_marker(line, remote.STARTED, attempt.attempt_id)
            or remote.find_marker(line, remote.SETUP, attempt.attempt_id)
        ):
            start = i + 1
        if remote.find_marker(line, remote.RESULT, attempt.attempt_id):
            end = i
    return lines[start:end] if start is not None else []


def plain_log(text: str) -> str:
    """Kaggle saves logs as JSON events. Keep the text up to gpux's report."""
    try:
        text = "".join(e.get("data", "") for e in json.loads(text))
    except (ValueError, AttributeError, TypeError):
        return text
    kept = []
    for line in text.splitlines(keepends=True):
        kept.append(line)
        if line.startswith(remote.RESULT + " "):
            break
    return "".join(kept)


# --------------------------------------------------------------------------- #
# Colab
# --------------------------------------------------------------------------- #

CONNECTION_LOST = "RuntimeError: Connection was lost."
# Until the wrapper reports a start, an error line can only be the CLI's own.
CLI_ERROR = re.compile(r"^(\w+\.)*\w*(Error|Exception|Timeout)\b")
COLAB_REFUSED = re.compile(r"Allocation refused \(precondition failed\)|Backend rejected accelerator")
SESSION_LINE = re.compile(r"^\[([^\]]*)\] (\S+) \| Hardware:", re.M)


def classify_new(reply: Reply) -> str:
    if reply.code == 0 and "Session READY" in reply.out:
        return st.ACCEPTED
    if reply.code and COLAB_REFUSED.search(reply.out):
        return st.REJECTED
    return st.UNKNOWN


class Colab(Backend):
    name = "colab"
    label = "Colab"

    def colab(self, *args: str, timeout: float = 120, env: dict[str, str] | None = None) -> Reply:
        return self.tool.run("--config", str(self.store.colab_config), *args, timeout=timeout, env=env)

    def whoami(self) -> tuple[str, list[str]]:
        """(email, missing permissions)"""
        reply = self.tool.run("whoami")
        email = re.search(r"^Email:\s+(\S+@\S+)", reply.out, re.M)
        scopes = re.findall(r"^\s+- (\S+)", reply.out, re.M)
        if reply.code != 0 or not scopes:
            raise ServiceProblem("not signed in to Colab")
        granted = {s.rsplit("/", 1)[-1] for s in scopes}
        return email.group(1) if email else "", [s for s in COLAB_SCOPES if s not in granted]

    def account(self) -> str:
        email, missing = self.whoami()
        if missing or not email:
            raise ServiceProblem(f"Colab sign-in is missing: {', '.join(missing) or 'email'}")
        return email

    def units(self) -> float:
        reply = self.tool.run("usage")
        found = re.search(r"Current balance: ([\d.,]+)", reply.out)
        if not found:
            raise ServiceProblem(f"could not read Colab usage: {tail(reply.out)}")
        return float(found.group(1).replace(",", ""))

    def cost(self) -> str:
        """What a GPU run may cost this account, in words."""
        try:
            units = self.units()
        except ServiceProblem:
            return "which may use compute units if your account has any"
        if units > 0:
            return f"which may use some of your {units:.0f} compute units"
        return "on its free T4 allowance"

    def sessions(self) -> dict[str, str]:
        """{endpoint: name} of every VM on the account.

        Colab's CLI can print an empty list when sign-in fails, so an empty
        list is believed only if the sign-in is known to work.
        """
        reply = self.colab("sessions")
        found = {endpoint: name for name, endpoint in SESSION_LINE.findall(reply.out)}
        if reply.code != 0 or (not found and "No active sessions" not in reply.out):
            raise ServiceProblem(f"could not list Colab sessions: {tail(reply.out)}")
        if not found:
            self.account()
        return found

    # ---- submitting ----

    def allocate(self, attempt: Attempt) -> None:
        self.store.move(attempt, sessions_before=sorted(self.sessions()))
        self.store.move(attempt, submit=st.SUBMITTING)
        args = ["new", "-s", attempt.name] + (["--gpu", "T4"] if attempt.need_gpu else [])
        # No retries inside the CLI: a refusal of the second request could
        # otherwise hide a first request that did create a VM.
        reply = self.colab(
            *args,
            timeout=seconds_setting("GPUX_NEW_WAIT", 660),
            env={"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "300"},
        )
        state = classify_new(reply)
        if state == st.REJECTED:
            self.store.move(attempt, submit=st.REJECTED, detail=tail(reply.out))
            return
        if not self.reconcile(attempt):
            self.store.move(attempt, submit=st.UNKNOWN, detail=tail(reply.out) or "no reply from Colab")

    def reconcile(self, attempt: Attempt) -> bool:
        """Accept if gpux's private session list ties our name to a live VM."""
        try:
            sessions = self.sessions()
        except ServiceProblem:
            return False
        endpoint = next((e for e, name in sessions.items() if name == attempt.name), None)
        if not endpoint:
            return False
        self.store.move(attempt, submit=st.ACCEPTED, endpoint=endpoint, detail="")
        return True

    def unexplained(self, attempt: Attempt) -> list[str]:
        """VMs that appeared around an unclear allocation. Not proof of anything."""
        known = {a.endpoint for a in self.store.all()} | set(attempt.sessions_before or [])
        return [e for e, name in self.sessions().items() if e not in known and name == "?"]

    # ---- running ----

    def run(self, attempt: Attempt, payload: str, say: Say, log: Say) -> None:
        self.allocate(attempt)
        if attempt.submit != st.ACCEPTED:
            return
        if self.cancel.is_set():
            self.release(attempt)
            return
        say("Colab machine is ready")
        self.launch(attempt, payload, say, log)
        if self.cancel.is_set() and not attempt.settled and not attempt.result:
            if attempt.launch == st.SENDING:
                self.store.move(attempt, launch=st.LAUNCH_UNKNOWN)
            self.store.move(attempt, launch=st.LOST, detail="you stopped it")
        # Only stop the VM once the script has ended and its files are here, or
        # its time is long over. An unclear launch might still be working.
        if attempt.launch in (st.FINISHED, st.NOT_STARTED, st.LOST, st.SETUP_FAILED) and not attempt.released:
            self.release(attempt)

    def launch(self, attempt: Attempt, payload: str, say: Say, log: Say) -> None:
        folder = self.folder(attempt)
        fd, path = tempfile.mkstemp(suffix=".py", prefix="gpux-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        self.store.move(attempt, launch=st.SENDING)
        config = str(self.store.colab_config)
        proc = self.tool.start(["--config", config, "exec", "-s", attempt.name, "-f", path, "--timeout", "0"])
        reader = LineReader(proc)
        launch_by = time.monotonic() + self.launch_wait
        finish_by = None
        reported = dropped = installing = False
        # After losing its connection the CLI prints an error but can hang
        # instead of exiting. An error followed by silence means it is gone.
        error_at = None
        try:
            with open(folder / "log.txt", "w", encoding="utf-8") as saved:
                while not reported and not self.cancel.is_set():
                    deadline = finish_by or launch_by
                    try:
                        line = reader.next(max(0.01, min(0.5, deadline - time.monotonic())))
                    except queue.Empty:
                        now = time.monotonic()
                        dropped = error_at is not None and now - error_at >= self.drop_wait
                        if dropped or now >= deadline:
                            break
                        continue
                    if line is None:
                        dropped = True
                        break
                    failed = line.strip() == CONNECTION_LOST or (finish_by is None and CLI_ERROR.match(line))
                    error_at = time.monotonic() if failed else None
                    saved.write(line + "\n")
                    saved.flush()
                    if remote.find_marker(line, remote.STARTED, attempt.attempt_id):
                        self.store.move(attempt, launch=st.STARTED)
                        finish_by = time.monotonic() + attempt.time_limit + self.local_extra
                    elif remote.find_marker(line, remote.SETUP, attempt.attempt_id):
                        # pip is running; the script has not started. Give it its own time.
                        installing = True
                        launch_by = time.monotonic() + remote.SETUP_LIMIT + self.launch_wait
                    elif remote.find_marker(line, remote.RESULT, attempt.attempt_id) or remote.find_marker(
                        line, remote.NOT_STARTED, attempt.attempt_id
                    ):
                        reported = True
                    elif finish_by is not None or installing:
                        log(line)
        finally:
            if reported:
                try:  # let the CLI close its connection normally
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            kill(proc)
            os.unlink(path)

        if self.cancel.is_set() and not reported:
            return
        if attempt.launch == st.SENDING and not reported:
            if dropped:
                say("the connection to Colab dropped. Checking whether your script started")
            # No marker was heard. The wrapper also leaves one as a file.
            if self._fetch(attempt, "started.json"):
                self.store.move(attempt, launch=st.STARTED)
                finish_by = time.monotonic() + attempt.time_limit + self.local_extra
            elif not self._fetch(attempt, "result.json"):
                if dropped and self.never_started(attempt) and self.stop(attempt).ok:
                    self.store.move(
                        attempt,
                        launch=st.NOT_STARTED,
                        result={"status": "not_started", "reason": "connection"},
                        detail="the connection dropped before the script was sent",
                        released=True,
                        release_error="",
                    )
                    return
                self.store.move(
                    attempt,
                    launch=st.LAUNCH_UNKNOWN,
                    detail="Colab did not confirm that the script started, but it may have",
                )
                return
        while not self.collect(attempt):
            if attempt.result:
                return  # the script ended; only its files are missing
            if dropped:
                say("the connection to Colab dropped, but your script started. Waiting for its result")
                dropped = False
            if finish_by is None or time.monotonic() >= finish_by:
                self.store.move(attempt, launch=st.LOST, detail="the outcome could not be recovered")
                return
            if self.cancel.wait(self.poll):
                return

    def never_started(self, attempt: Attempt) -> bool:
        """True only if the VM itself says gpux's folder is not there.

        The wrapper makes that folder before anything else, so without it the
        script cannot have started. A failed lookup proves nothing. Looking
        twice, some seconds apart, allows for a wrapper that was just arriving.
        """
        work = remote.FOLDERS["colab"][0].format(id=attempt.attempt_id).strip("/")
        top = str(Path(work).parents[1])
        for look in range(2):
            if look and self.cancel.wait(self.poll):
                return False
            if self.colab("ls", "-s", attempt.name, top).code != 0:
                return False
            reply = self.colab("ls", "-s", attempt.name, work)
            if reply.code != 1 or f"File or directory not found: {work}" not in reply.out:
                return False
        return True

    def _fetch(self, attempt: Attempt, name: str) -> bool:
        publish = remote.FOLDERS["colab"][1].format(id=attempt.attempt_id)
        target = self.folder(attempt) / name
        partial = target.with_name(name + ".part")
        reply = self.colab("download", "-s", attempt.name, f"{publish}/{name}", str(partial), timeout=900)
        if reply.code != 0 or not partial.exists():
            return False
        partial.replace(target)
        return True

    def collect(self, attempt: Attempt) -> bool:
        """True once the wrapper's report and any files are in hand."""
        folder = self.folder(attempt)
        self._fetch(attempt, "result.json")
        result = read_result(folder, attempt.attempt_id)
        if not result:
            return False
        for tries in range(1, 4):
            if result.get("files"):
                self._fetch(attempt, "outputs.zip")
            if self.settle(attempt, result):
                return True
            if tries == 3 or self.cancel.wait(self.poll * tries):
                break
        return False

    def check(self, attempt: Attempt, say: Say) -> None:
        if attempt.submit == st.UNKNOWN and not self.reconcile(attempt):
            say("cannot confirm whether Colab created a VM for this run")
            for endpoint in self.unexplained(attempt):
                say(f"a VM gpux cannot identify is running. If it is yours to stop: colab stop -s {endpoint}")
            return
        if attempt.submit != st.ACCEPTED or attempt.settled or attempt.released:
            return
        if attempt.launch == st.NOT_SENT:
            self.store.move(attempt, detail="the VM was created, but the script was never sent")
            return
        if attempt.endpoint not in self.sessions():
            self.close(attempt, "the VM is gone and left no result")
        elif not self.collect(attempt) and not attempt.result:
            self.store.move(attempt, detail="no result yet; the VM is still up")

    # ---- cleaning up ----

    def verify(self, attempt: Attempt) -> Proof:
        account = self.same_account(attempt)
        if not account.ok:
            return account
        if attempt.submit == st.UNKNOWN:
            self.reconcile(attempt)
        if not attempt.endpoint:
            return Proof(False, "Colab never told gpux which VM this was, so gpux cannot prove ownership")
        try:
            sessions = self.sessions()
        except ServiceProblem as e:
            return Proof(False, str(e))
        if attempt.endpoint not in sessions:
            return Proof(False, "it no longer exists", gone=True)
        return Proof(True, "endpoint matches")

    def stop(self, attempt: Attempt) -> Proof:
        """Stop the VM if it is provably ours, and confirm that it is gone."""
        proof = self.verify(attempt)
        if not proof.ok:
            return proof
        reply = self.colab("stop", "-s", attempt.endpoint)
        try:
            if attempt.endpoint not in self.sessions():
                return Proof(True, "stopped")
        except ServiceProblem as e:
            return Proof(False, f"could not confirm that it stopped ({e})")
        return Proof(False, f"Colab did not stop it ({tail(reply.out)})")

    def release(self, attempt: Attempt) -> Proof:
        proof = self.stop(attempt)
        if proof.ok or proof.gone:
            self.close(attempt, "it was removed before its result was collected")
        else:
            self.store.move(attempt, release_error=proof.reason)
        return proof


BACKENDS = {"kaggle": Kaggle, "colab": Colab}
