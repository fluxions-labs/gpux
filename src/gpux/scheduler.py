"""Decides where jobs go, and when a job may be tried somewhere else."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import select
import sys
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import remote, report
from . import store as st
from .backends import BACKENDS, Backend, Colab, Kaggle, ServiceProblem, kaggle_budget, seconds_setting
from .store import Attempt, Store


DROP_RETRIES = 2  # extra tries after a connection that dropped before the script
KAGGLE_RESERVE = 3 * 3600  # keep this much of Kaggle's week for later, if Colab can take the job


@dataclass
class Job:
    script: str
    source: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    need_gpu: bool = True
    time_limit: int = 1800
    queue_limit: int = 1200
    label: str = ""
    group: str = ""  # for --seeds: the setting this job is one seed of
    seed: int | None = None
    inputs: str = ""  # files from the run being continued: a zip, base64 (see pack_outputs)
    inputs_note: str = ""  # those files in words, for messages
    resumed_from: str = ""
    pip: list[str] = field(default_factory=list)


def say(text: str) -> None:
    """gpux's own messages use stderr, so stdout holds only the script's output."""
    print(f"gpux: {text}", file=sys.stderr, flush=True)


def log(text: str) -> None:
    print(text, flush=True)


def new_run_id() -> str:
    return time.strftime("%m%d-%H%M%S-") + st.new_id()[:4]


def make_attempt(backend: Backend, job: Job, run_id: str, run_dir: Path) -> tuple[Attempt, str]:
    attempt_id = st.new_id()
    payload = remote.build(
        attempt_id=attempt_id,
        service=backend.name,
        script_name=Path(job.script).name,
        source=job.source,
        args=job.args,
        env=job.env,
        time_limit=job.time_limit,
        need_gpu=job.need_gpu,
        inputs=job.inputs,
        pip=job.pip,
        setup_limit=seconds_setting("GPUX_SETUP_LIMIT", remote.SETUP_LIMIT),
    )
    attempt = Attempt(
        attempt_id=attempt_id,
        run_id=run_id,
        service=backend.name,
        account=backend.account(),
        name=f"gpux-{attempt_id}",
        source_hash=remote.source_hash(payload),
        run_dir=str(run_dir),
        label=job.label,
        group=job.group,
        seed=job.seed,
        resumed_from=job.resumed_from,
        pip=job.pip,
        need_gpu=job.need_gpu,
        time_limit=job.time_limit,
        queue_limit=job.queue_limit,
    )
    backend.store.save(attempt)
    return attempt, payload


MANIFEST = "job.json"


def write_manifest(run_dir: Path, kind: str, services: list[str], jobs: list[Job]) -> None:
    """What was asked for, saved with the run so that `gpux resume` can ask
    for the same again. Written before anything is submitted."""
    run_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "gpux": __import__("gpux").__version__,
        "kind": kind,
        "services": services,
        "pip": jobs[0].pip,
        "resumed_from": jobs[0].resumed_from,
        "jobs": [
            {
                "label": j.label, "group": j.group, "seed": j.seed, "script": j.script, "source": j.source,
                "args": j.args, "env": j.env, "need_gpu": j.need_gpu, "time_limit": j.time_limit,
                "queue_limit": j.queue_limit,
            }
            for j in jobs
        ],
    }
    (run_dir / MANIFEST).write_text(json.dumps(data, indent=2), encoding="utf-8")


def hours_needed(job: Job) -> float:
    return kaggle_budget(job.time_limit, job.pip) / 3600


def why_not(backend: Backend, job: Job, quota: dict | None = None) -> str:
    """A reason this service cannot take the job, found before submitting.

    `quota` is a snapshot taken moments ago, for the first job only. Later
    jobs pass nothing, so the balance is read again after each one.
    """
    size = payload_size(job, backend.name)
    if size > remote.PAYLOAD_LIMIT[backend.name]:
        return remote.too_large(backend.name, size)
    try:
        backend.account()
        if backend.name == "kaggle" and job.need_gpu:
            left = (quota or backend.quota())["remaining"]
            needed = hours_needed(job)
            if left < needed:
                return f"{left:.1f} GPU hours left, and this job could need {needed:.1f}"
    except ServiceProblem as e:
        return str(e)
    return ""


@dataclass
class Snapshot:
    """What both services said at the start. Shown once, and used to pick the
    first service; after that, Kaggle's balance is re-read before each job."""

    kaggle: dict | None = None  # Kaggle.quota(), or None if it could not be read
    colab_units: float | None = None

    @classmethod
    def take(cls, store: Store, services: list[str]) -> "Snapshot":
        def quiet(work):
            try:
                return work()
            except ServiceProblem:
                return None

        from concurrent.futures import ThreadPoolExecutor as Pool

        with Pool(2) as pool:
            k = pool.submit(quiet, Kaggle(store).quota) if "kaggle" in services else None
            c = pool.submit(quiet, Colab(store).units) if "colab" in services else None
            return cls(k.result() if k else None, c.result() if c else None)

    def line(self) -> str:
        from . import setup

        parts = []
        if self.kaggle is not None:
            parts.append(f"Kaggle: {setup.kaggle_line(self.kaggle)}")
        if self.colab_units is not None:
            parts.append(f"Colab: {setup.colab_line(self.colab_units)}")
        return ". ".join(parts)


def order_services(snapshot: Snapshot, job: Job, services: list[str]) -> tuple[list[str], str]:
    """Kaggle first, unless this job would eat into the reserve and Colab is
    there to take it. Returns the order and the reason, if the order changed."""
    if services != ["kaggle", "colab"] or snapshot.kaggle is None or not job.need_gpu:
        return services, ""
    left = snapshot.kaggle["remaining"]
    reserve = seconds_setting("GPUX_KAGGLE_RESERVE", KAGGLE_RESERVE) / 3600
    if left - hours_needed(job) < reserve:
        return ["colab", "kaggle"], f"Kaggle has {left:.1f} hours left, so Colab goes first"
    return services, ""


def execute(backend: Backend, attempt: Attempt, payload: str, say, log) -> None:
    """Run one attempt, leaving a truthful record even if something breaks."""
    try:
        backend.run(attempt, payload, say, log)
    except ServiceProblem as e:
        if attempt.submit == st.PREPARED:  # nothing had been sent yet
            backend.store.move(attempt, submit=st.REJECTED, detail=str(e))
        else:
            backend.store.recover(attempt)
            backend.store.move(attempt, detail=str(e))
    except BaseException:
        backend.store.recover(attempt)
        raise


def submit_job(backend: Backend, job: Job, run_id: str, run_dir: Path, say, log, note=lambda attempt: None) -> Attempt:
    """One job on one service, trying again if the connection drops too early.

    Each new try needs proof that the last one never started and that its VM
    is gone, so the script still runs at most once.
    """
    for tries in range(1 + DROP_RETRIES):
        if tries:
            problem = why_not(backend, job)
            if problem:
                say(f"not trying again: {problem}")
                break
            say(f"your script had not started, so trying again on a new machine ({tries} of {DROP_RETRIES})")
        attempt, payload = make_attempt(backend, job, run_id, run_dir)
        note(attempt)
        execute(backend, attempt, payload, say, log)
        if not attempt.connection_dropped or backend.cancel.is_set():
            break
    return attempt


class Offer:
    """While Kaggle queues, lets someone at the keyboard switch to Colab.

    It never decides alone: without a "y" the job keeps its place in the queue.
    """

    def __init__(self, colab: Backend, job: Job):
        self.colab, self.job, self.cancel = colab, job, colab.cancel
        self.after = seconds_setting("GPUX_OFFER_AFTER", 120)
        self.asked = self.closed = False

    @staticmethod
    def possible() -> bool:
        """Is this a terminal, with gpux in the foreground?"""
        try:
            fd = sys.stdin.fileno()
            return os.isatty(fd) and sys.stderr.isatty() and os.tcgetpgrp(fd) == os.getpgrp()
        except (OSError, ValueError, AttributeError):
            return False

    def accepted(self, waited: float, wait: float) -> bool:
        """Wait up to `wait` seconds. True once the user has said yes."""
        if not self.asked and not self.closed and waited >= self.after and self.possible():
            if why_not(self.colab, self.job):
                self.closed = True
            else:
                import termios

                termios.tcflush(sys.stdin, termios.TCIFLUSH)  # ignore earlier key presses
                say(f"Kaggle is busy. Colab may be quicker, {self.colab.cost()}")
                say("type y and Enter to cancel on Kaggle and use Colab, or just keep waiting")
                self.asked = True
        until = time.monotonic() + wait
        while (left := until - time.monotonic()) > 0 and not self.cancel.is_set():
            if not self.asked or self.closed or not self.possible():
                self.cancel.wait(left)
            elif select.select([sys.stdin], [], [], min(left, 0.5))[0]:
                line = os.read(sys.stdin.fileno(), 1000).decode(errors="replace")
                if line.strip().lower() in ("y", "yes"):
                    return True
                self.closed = not line  # end of input: stop listening
        return False


def run_job(store: Store, job: Job, services: list[str], run_id: str, run_dir: Path, cancel: threading.Event,
            snapshot: Snapshot | None = None):
    """Try the services in order. Returns the last attempt, or None.

    The next service is tried only after a confirmed non-start. After any
    unclear outcome the job stays where it is, because sending it again could
    run it twice.
    """
    attempt = None
    for name in services:
        if cancel.is_set():
            break
        backend = BACKENDS[name](store, cancel)
        problem = why_not(backend, job, snapshot.kaggle if snapshot else None)
        if problem:
            say(f"skipping {backend.label}: {problem}")
            continue
        if name == "colab" and job.need_gpu:
            say(f"using Colab, {backend.cost()}")
        else:
            say(f"using {backend.label}")
        if name == "kaggle" and "colab" in services[services.index(name) + 1 :]:
            backend.offer = Offer(BACKENDS["colab"](store, cancel), job)
        attempt = submit_job(backend, job, run_id, run_dir, say, log)
        if not attempt.may_retry:
            break
        say(f"{backend.label} did not start the job: {attempt.detail}")
    return attempt


def supervise(work, cancel: threading.Event) -> bool:
    """Run `work` in the background. Returns True if Ctrl-C was pressed.

    Working in a thread lets a submission finish and be recorded, rather than
    being cut off at the one moment when its outcome would be unclear.
    """
    failure: list[BaseException] = []
    finished = threading.Event()

    def guarded():
        try:
            work()
        except BaseException as e:
            failure.append(e)
        finally:
            finished.set()

    threading.Thread(target=guarded, daemon=True).start()
    interrupted = False
    # Not Thread.join: before Python 3.13, Ctrl-C during a join marks the
    # thread as ended while it is still running, and the VM would be left up.
    while not finished.is_set():
        try:
            finished.wait(0.2)
        except KeyboardInterrupt:
            if interrupted:
                say("quitting now. Run `gpux check` to see what was left behind")
                raise
            interrupted = True
            cancel.set()
            say("stopping. This can take a moment (Ctrl-C again to quit immediately)")
    if failure:
        raise failure[0]
    return interrupted


def explain_leftover(attempt: Attempt) -> None:
    """Say what is uncertain and what the user can do about it."""
    say(f"{BACKENDS[attempt.service].label}: {report.describe(attempt)}")
    if attempt.service == "kaggle" and attempt.submit == st.ACCEPTED:
        say(f"notebook: {attempt.url}")
    elif attempt.service == "colab" and not attempt.released and attempt.submit == st.ACCEPTED:
        say("its Colab VM is still up and may be using compute units")
    if not attempt.released:
        say(f"look again:  gpux check {attempt.run_id}")
        say(f"remove it:   gpux clean {attempt.run_id}")


def opening(store: Store, job: Job, services: list[str]) -> tuple[Snapshot, list[str]]:
    """Read both balances once, say them, and decide which service goes first."""
    snapshot = Snapshot.take(store, services)
    if (line := snapshot.line()):
        say(line)
    services, reason = order_services(snapshot, job, services)
    if reason:
        say(reason)
    return snapshot, services


def run(store: Store, job: Job, services: list[str]) -> int:
    run_id = new_run_id()
    run_dir = Path.cwd() / "runs" / run_id
    cancel = threading.Event()
    done: list[Attempt | None] = [None]
    write_manifest(run_dir, "run", services, [job])
    snapshot, services = opening(store, job, services)

    def work():
        done[0] = run_job(store, job, services, run_id, run_dir, cancel, snapshot)

    with store.lock_run(run_id):
        interrupted = supervise(work, cancel)
    attempt = done[0]
    if attempt is None:
        say("no service could take this job. Run `gpux setup` for details")
    elif attempt.launch in (st.FINISHED, st.SETUP_FAILED):
        say("report card")
        print(report.card(attempt, BACKENDS[attempt.service].label), file=sys.stderr)
        if attempt.release_error:
            say(f"could not remove its VM: {attempt.release_error}")
    elif attempt.may_retry:
        say("the job never started")
    else:
        explain_leftover(attempt)
    return 130 if interrupted else report.exit_code(attempt)


class Race:
    """Several jobs shared between the services, one at a time on each.

    A service leaves the race when it refuses a job, or when one of its jobs
    ends up pending or unclear. Refused jobs go back in the queue; unclear ones
    do not, because they may already be running.
    """

    def __init__(self, store: Store, jobs: list[Job], services: list[str], run_id: str, run_dir: Path, cancel,
                 snapshot: Snapshot | None = None):
        self.store, self.services, self.cancel = store, services, cancel
        self.run_id, self.run_dir = run_id, run_dir
        self.waiting = deque(jobs)
        self.active = 0
        self.changed = threading.Condition()
        self.attempts: dict[str, Attempt] = {}  # latest attempt for each label
        self.failure: BaseException | None = None
        self.snapshot = snapshot or Snapshot()
        # The first service in the list gets the first job, whichever thread
        # wakes first. The hold is lifted when it takes one, or gives up.
        self.hold: str | None = services[0] if len(services) > 1 else None

    def release_hold(self, name: str) -> None:
        with self.changed:
            if self.hold == name:
                self.hold = None
                self.changed.notify_all()

    def next_job(self, name: str) -> Job | None:
        """Wait while the queue is empty but another service might hand a job
        back, or while the first job is being held for another service."""
        with self.changed:
            while not self.cancel.is_set():
                held = self.hold is not None and self.hold != name and bool(self.waiting)
                if held or (not self.waiting and self.active):
                    self.changed.wait(0.5)
                    continue
                break
            if not self.waiting or self.cancel.is_set():
                return None
            if self.hold == name:
                self.hold = None
                self.changed.notify_all()
            self.active += 1
            return self.waiting.popleft()

    def done(self, job: Job | None = None) -> None:
        with self.changed:
            self.active -= 1
            if job:
                self.waiting.appendleft(job)
            self.changed.notify_all()

    def work(self, name: str) -> None:
        try:
            self._work(name)
        finally:
            self.release_hold(name)

    def _work(self, name: str) -> None:
        backend = BACKENDS[name](self.store, self.cancel)
        quota = self.snapshot.kaggle  # for the first check only; then re-read
        while job := self.next_job(name):
            give_back = None
            try:
                tag = f"{job.label} on {backend.label}"
                problem, quota = why_not(backend, job, quota), None
                if problem:
                    say(f"{backend.label} is leaving the race: {problem}")
                    give_back = job
                    return
                units = f", {backend.cost()}" if name == "colab" and job.need_gpu else ""
                say(f"{tag}{units}")
                attempt = submit_job(backend, job, self.run_id, self.run_dir,
                                     lambda t, tag=tag: say(f"[{tag}] {t}"),
                                     lambda t, tag=tag: log(f"[{tag}] {t}"),
                                     lambda a, label=job.label: self.attempts.__setitem__(label, a))
                say(f"[{tag}] {report.describe(attempt)}")
                if attempt.may_retry:
                    say(f"{backend.label} is leaving the race")
                    give_back = job
                    return
                if attempt.launch not in (st.FINISHED, st.LOST, st.SETUP_FAILED):
                    say(f"{backend.label} takes no more jobs until this one is settled")
                    return
            except BaseException as e:
                self.failure = self.failure or e
                self.cancel.set()
                return
            finally:
                self.done(give_back)

    def run(self) -> None:
        workers = [threading.Thread(target=self.work, args=(s,), daemon=True) for s in self.services]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if self.failure:
            raise self.failure


def race(store: Store, jobs: list[Job], services: list[str], kind: str = "race") -> int:
    """`kind` is "race" for one script with several values, "queue" for unrelated scripts."""
    run_id = new_run_id()
    run_dir = Path.cwd() / "runs" / run_id
    cancel = threading.Event()
    write_manifest(run_dir, kind, services, jobs)
    snapshot, services = opening(store, jobs[0], services)
    contest = Race(store, jobs, services, run_id, run_dir, cancel, snapshot)
    with store.lock_run(run_id):
        interrupted = supervise(contest.run, cancel)
    results = [(job.label, contest.attempts.get(job.label)) for job in jobs]
    plan = {job.label: (job.group, job.seed) for job in jobs}
    table = report.race_table(results, kind, plan)
    (run_dir / f"{kind}.txt").write_text(table + "\n")
    print(table)
    if any(a and a.unfinished for _, a in results):
        say(f"some jobs are unsettled. Look again: gpux check {run_id}")
    if interrupted:
        return 130
    return 0 if all(a and report.exit_code(a) == 0 for _, a in results) else 1


class CannotResume(Exception):
    pass


# Base64 adds a third, so a zip this large fills the largest script any
# service takes. Packing stops here: the files cannot be sent anywhere.
MAX_ZIP = max(remote.PAYLOAD_LIMIT.values()) * 3 // 4


def pack_outputs(folder: Path) -> tuple[str, str, bool]:
    """Zip the regular files under `folder`, streaming from disk, and encode
    once. Returns (packed, note, too_big). Packing stops as soon as the zip
    passes MAX_ZIP, so memory stays bounded whatever the files add up to.
    Symlinks and anything resolving outside the folder are left out."""
    root = folder.resolve()
    files = []
    for parent, _, names in os.walk(folder):
        for name in names:
            path = Path(parent) / name
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                continue
            files.append((path.stat().st_size, str(path.relative_to(folder)), path))
    raw = sum(size for size, _, _ in files)
    largest = ", ".join(f"{name} ({size / 1e6:.1f} MB)" for size, name, _ in sorted(files, reverse=True)[:3])
    note = f"{len(files)} file{'s' * (len(files) != 1)}, {raw / 1e6:.1f} MB" + (f"; largest: {largest}" if files else "")
    buffer = io.BytesIO()
    too_big = False
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for _, name, path in sorted(files, key=lambda f: f[1]):
            z.write(path, name)  # reads the file in chunks
            if buffer.tell() > MAX_ZIP:
                too_big = True
                break
    if too_big:
        return "", note, True
    return base64.b64encode(buffer.getvalue()).decode(), note, False


def checkpoint_of(store: Store, run_id: str, label: str, incomplete: bool) -> tuple[str, str, str]:
    """(packed files, note, problem) for a job of an earlier run. A problem
    means the job cannot be continued, and says why."""
    attempts = [a for a in store.all(run_id) if a.label == label]
    if not attempts:
        return "", "", "never ran"
    a = attempts[-1]
    store.recover(a)
    if a.unfinished:
        return "", "", f"unfinished ({report.describe(a)}). Finish or clean it first: gpux check {run_id}"
    if a.launch != st.FINISHED:
        return "", "", report.describe(a)
    r = a.result
    if r.get("download_failed"):
        return "", "", "its files were never downloaded"
    if r["exit_code"] not in (0, remote.TIME_LIMIT_CODE):
        return "", "", f"exited with code {r['exit_code']}; fix the script and run it again"
    if r.get("skipped") and not incomplete:
        # Continuing without them would quietly start over from scratch.
        names = ", ".join(r["skipped"][:5])
        return "", "", (f"not all of its files came back; packing skipped {names}. Continuing without them "
                        f"would start from scratch. Use --incomplete if that is what you want")
    if not r["files"]:
        return "", "no files", ""
    folder = Path(a.run_dir) / a.service / a.attempt_id / "outputs"
    if not folder.is_dir():
        return "", "", f"its files are not in {folder}"
    packed, note, too_big = pack_outputs(folder)
    if too_big:
        limits = " or ".join(f"{s.capitalize()}'s {remote.PAYLOAD_LIMIT[s] / 1e6:.1f} MB" for s in remote.PAYLOAD_LIMIT)
        return "", note, (f"its saved files ({note}) are more than any service takes inside a script, "
                          f"{limits}. Save smaller checkpoints, or delete some of them from {folder}")
    return packed, note, ""


def payload_size(job: Job, service: str) -> int:
    """How large the script sent to `service` would be, in bytes."""
    return len(remote.build(
        attempt_id="0" * 16, service=service, script_name=Path(job.script).name, source=job.source,
        args=job.args, env=job.env, time_limit=job.time_limit, need_gpu=job.need_gpu, inputs=job.inputs,
        pip=job.pip, check_size=False,
    ).encode())


def fit_services(jobs: list[Job], services: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Services whose script size limit every job fits. Returns (fitting
    services, notes about services dropped, problems with jobs that fit nowhere)."""
    fitting, notes, problems = list(services), [], []
    for job in jobs:
        sizes = {s: payload_size(job, s) for s in services}
        ok = [s for s in services if sizes[s] <= remote.PAYLOAD_LIMIT[s]]
        name = job.label or "the job"
        if not ok:
            limits = " or ".join(f"{s.capitalize()}'s {remote.PAYLOAD_LIMIT[s] / 1e6:.1f} MB" for s in services)
            problems.append(f"{name}: with its saved files ({job.inputs_note}) the script is "
                            f"{max(sizes.values()) / 1e6:.1f} MB, more than {limits}. "
                            f"Save smaller checkpoints, or delete some of them from runs/")
            continue
        for s in services:
            if s not in ok and s in fitting:
                fitting.remove(s)
                notes.append(f"{name} saved {job.inputs_note.split(';')[0]}, more than {s.capitalize()}'s "
                             f"{remote.PAYLOAD_LIMIT[s] / 1e6:.1f} MB scripts allow, so not using {s.capitalize()}")
    return fitting, notes, problems


def plan_resume(store: Store, run_id: str, services: list[str] | None, time_limit: int | None,
                pip: list[str] | None = None, incomplete: bool = False):
    """Everything needed to run the jobs again, checked before any service is
    contacted. Raises CannotResume with the full list of reasons."""
    run_dir = Path.cwd() / "runs" / run_id
    manifest = run_dir / MANIFEST
    if not manifest.exists():
        if store.all(run_id):
            raise CannotResume(f"run {run_id} was made before gpux could continue runs, so it has no job record")
        raise CannotResume(f"no run called {run_id} in {run_dir.parent}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    jobs, problems = [], []
    for j in data["jobs"]:
        inputs, note, problem = checkpoint_of(store, run_id, j["label"], incomplete)
        if problem:
            problems.append(f"{j['label'] or 'the job'}: {problem}")
            continue
        jobs.append(Job(
            script=j["script"], source=j["source"], args=j["args"], env=j["env"], need_gpu=j["need_gpu"],
            time_limit=time_limit or j["time_limit"], queue_limit=j["queue_limit"], label=j["label"],
            group=j.get("group", ""), seed=j.get("seed"), inputs=inputs, inputs_note=note, resumed_from=run_id,
            pip=list(dict.fromkeys([*data.get("pip", []), *(pip or [])])),
        ))
    if problems:
        raise CannotResume("cannot continue run " + run_id + ":\n  " + "\n  ".join(problems))
    services, notes, problems = fit_services(jobs, services or data["services"])
    if problems:
        raise CannotResume("cannot continue run " + run_id + ":\n  " + "\n  ".join(problems))
    return data["kind"], services, jobs, notes


def resume(store: Store, run_id: str, services: list[str] | None, time_limit: int | None,
           pip: list[str] | None = None, incomplete: bool = False) -> int:
    """Run the same jobs again, each starting with the files it saved."""
    try:
        with store.lock_run(run_id) as free:
            if not free:
                raise CannotResume(f"another gpux is working on run {run_id}")
            kind, services, jobs, notes = plan_resume(store, run_id, services, time_limit, pip, incomplete)
    except CannotResume as e:
        say(str(e))
        return 1
    for note in notes:
        say(note)
    carried = "; ".join(f"{j.label}: {j.inputs_note.split(';')[0]}" if j.label else j.inputs_note.split(";")[0]
                        for j in jobs)
    say(f"continuing run {run_id} with its saved files ({carried})")
    if kind == "run":
        return run(store, jobs[0], services)
    return race(store, jobs, services, kind)


def check(store: Store, run_id: str | None) -> int:
    """Look again at unfinished attempts. Never submits, launches or stops."""
    attempts = store.all(run_id)
    if run_id and not attempts:
        say(f"no run called {run_id}")
        return 1
    todo = attempts if run_id else [a for a in attempts if a.unfinished]
    if not todo:
        say("nothing is unfinished")
        return 0
    for rid in dict.fromkeys(a.run_id for a in todo):
        with store.lock_run(rid) as free:
            print(f"Run {rid}")
            for attempt in (a for a in todo if a.run_id == rid):
                if free:
                    attempt = store.load(attempt.attempt_id)
                    store.recover(attempt)
                    if attempt.unfinished:
                        backend = BACKENDS[attempt.service](store)
                        try:
                            backend.check(attempt, lambda t: print(f"  {t}"))
                        except ServiceProblem as e:
                            print(f"  could not check: {e}")
                label = BACKENDS[attempt.service].label + (f" [{attempt.label}]" if attempt.label else "")
                if attempt.resumed_from:
                    label += f" (continues {attempt.resumed_from})"
                state = report.describe(attempt) if free else "another gpux is working on it"
                print(f"  {label}: {state}")
                if free and attempt.launch in (st.FINISHED, st.SETUP_FAILED):
                    print(report.card(attempt, BACKENDS[attempt.service].label))
                elif attempt.url and not attempt.settled:
                    print(f"  {attempt.url}")
    return 0


def what(attempt: Attempt) -> str:
    """The exact resource an attempt points to."""
    if attempt.service == "kaggle":
        return f"Kaggle notebook {attempt.notebook}"
    return f"Colab VM {attempt.endpoint}" if attempt.endpoint else f"Colab VM for {attempt.name} (never identified)"


def clean(store: Store, run_id: str | None, yes: bool) -> int:
    """List what gpux can prove it created, ask, then remove exactly that."""
    held = [a for a in store.all(run_id) if a.may_hold_resource]
    if not held:
        say("nothing to clean up")
        return 0
    removable, kept = [], 0
    with contextlib.ExitStack() as locks:
        locked = {rid: locks.enter_context(store.lock_run(rid)) for rid in {a.run_id for a in held}}
        print("Checking what belongs to gpux...")

        def inspect(attempt: Attempt):
            if not locked[attempt.run_id]:
                return attempt, None
            attempt = store.load(attempt.attempt_id)
            store.recover(attempt)
            return attempt, BACKENDS[attempt.service](store).verify(attempt)

        with ThreadPoolExecutor(4) as pool:
            checked = list(pool.map(inspect, held))
        for attempt, proof in checked:
            if proof is None:
                print(f"  busy    {what(attempt)}: a gpux command is using it")
                kept += 1
            elif proof.ok:
                state = "" if attempt.settled else f"  <- {report.describe(attempt)}"
                print(f"  remove  {what(attempt)}{state}")
                removable.append(attempt)
            elif proof.gone:
                print(f"  gone    {what(attempt)}")
                BACKENDS[attempt.service](store).close(attempt, "it is gone and left no result")
            else:
                print(f"  keep    {what(attempt)}: {proof.reason}")
                show_manual_steps(store, attempt)
                kept += 1
        if not removable:
            return 1 if kept else 0
        if any(a.service == "kaggle" for a in removable):
            print("Deleting a Kaggle notebook removes its saved output too. Copies in runs/ stay.")
        if any(a.result and not a.settled for a in removable):
            print("Some files have not been downloaded, and removing now would lose them. Try gpux check first.")
        if not yes:
            try:
                answer = input(f"Remove {'this' if len(removable) == 1 else f'these {len(removable)}'}? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("Nothing was removed.")
                return 1
        for attempt in removable:
            # release() proves ownership again: things may have changed meanwhile.
            proof = BACKENDS[attempt.service](store).release(attempt)
            if proof.gone:
                print(f"  gone    {what(attempt)}")
            elif proof.ok:
                print(f"  removed {what(attempt)}")
            else:
                print(f"  kept    {what(attempt)}: {proof.reason}")
                kept += 1
    return 1 if kept else 0


def show_manual_steps(store: Store, attempt: Attempt) -> None:
    if attempt.service == "kaggle":
        print(f"          look for it at https://www.kaggle.com/code/{attempt.notebook}")
        return
    if attempt.endpoint:
        return
    try:
        suspects = BACKENDS["colab"](store).unexplained(attempt)
    except ServiceProblem:
        return
    for endpoint in suspects:
        print(f"          {endpoint} appeared since then. If it is not yours to keep: colab stop -s {endpoint}")
    if not suspects:
        print(f"          no unexplained VM is running. To forget it: gpux clean {attempt.run_id} --forget")


def forget(store: Store, run_id: str) -> int:
    """Drop records that can never be proven, without touching any service."""
    count = 0
    with store.lock_run(run_id) as free:
        for attempt in store.all(run_id) if free else []:
            store.recover(attempt)
            if attempt.submit == st.UNKNOWN and attempt.may_hold_resource:
                store.move(attempt, released=True, detail="forgotten by you; gpux removed nothing")
                count += 1
    say(f"forgot {count} unconfirmed submission{'s' * (count != 1)}. Nothing was removed from your accounts")
    return 0


def remind(store: Store) -> None:
    """Mention anything gpux created that may still exist."""
    held = [a for a in store.all() if a.may_hold_resource]
    idle = set()
    for run_id in {a.run_id for a in held}:
        with store.lock_run(run_id) as free:
            if free:
                idle.add(run_id)
    held = [a for a in held if a.run_id in idle]  # the rest are in use right now
    vms = sum(a.service == "colab" for a in held)
    books = len(held) - vms
    parts = []
    if vms:
        parts.append(f"{vms} Colab VM{'s' * (vms > 1)} that may still be using compute units")
    if books:
        parts.append(f"{books} Kaggle notebook{'s' * (books > 1)}")
    if parts:
        say(f"still on your accounts: {' and '.join(parts)}. Remove with: gpux clean")
