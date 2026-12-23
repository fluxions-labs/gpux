"""Decides where jobs go, and when a job may be tried somewhere else."""

from __future__ import annotations

import contextlib
import os
import select
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import remote, report
from . import store as st
from .backends import BACKENDS, PROVIDER_EXTRA, Backend, ServiceProblem, seconds_setting
from .store import Attempt, Store


DROP_RETRIES = 2  # extra tries after a connection that dropped before the script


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
        need_gpu=job.need_gpu,
        time_limit=job.time_limit,
        queue_limit=job.queue_limit,
    )
    backend.store.save(attempt)
    return attempt, payload


def why_not(backend: Backend, job: Job) -> str:
    """A reason this service cannot take the job, found before submitting."""
    try:
        backend.account()
        if backend.name == "kaggle" and job.need_gpu:
            left = backend.quota()["remaining"]
            needed = (job.time_limit + PROVIDER_EXTRA) / 3600
            if left < needed:
                return f"{left:.1f} GPU hours left, and this job could need {needed:.1f}"
    except ServiceProblem as e:
        return str(e)
    return ""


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


def run_job(store: Store, job: Job, services: list[str], run_id: str, run_dir: Path, cancel: threading.Event):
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
        problem = why_not(backend, job)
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

    def guarded():
        try:
            work()
        except BaseException as e:
            failure.append(e)

    thread = threading.Thread(target=guarded, daemon=True)
    thread.start()
    interrupted = False
    while thread.is_alive():
        try:
            thread.join(0.2)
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


def run(store: Store, job: Job, services: list[str]) -> int:
    run_id = new_run_id()
    run_dir = Path.cwd() / "runs" / run_id
    cancel = threading.Event()
    done: list[Attempt | None] = [None]

    def work():
        done[0] = run_job(store, job, services, run_id, run_dir, cancel)

    with store.lock_run(run_id):
        interrupted = supervise(work, cancel)
    attempt = done[0]
    if attempt is None:
        say("no service could take this job. Run `gpux setup` for details")
    elif attempt.launch == st.FINISHED:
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

    def __init__(self, store: Store, jobs: list[Job], services: list[str], run_id: str, run_dir: Path, cancel):
        self.store, self.services, self.cancel = store, services, cancel
        self.run_id, self.run_dir = run_id, run_dir
        self.waiting = deque(jobs)
        self.active = 0
        self.changed = threading.Condition()
        self.attempts: dict[str, Attempt] = {}  # latest attempt for each label
        self.failure: BaseException | None = None

    def next_job(self) -> Job | None:
        """Wait while the queue is empty but another service might hand a job back."""
        with self.changed:
            while not self.waiting and self.active and not self.cancel.is_set():
                self.changed.wait(0.5)
            if not self.waiting or self.cancel.is_set():
                return None
            self.active += 1
            return self.waiting.popleft()

    def done(self, job: Job | None = None) -> None:
        with self.changed:
            self.active -= 1
            if job:
                self.waiting.appendleft(job)
            self.changed.notify_all()

    def work(self, name: str) -> None:
        backend = BACKENDS[name](self.store, self.cancel)
        while job := self.next_job():
            give_back = None
            try:
                tag = f"{job.label} on {backend.label}"
                problem = why_not(backend, job)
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
                if attempt.launch not in (st.FINISHED, st.LOST):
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
    contest = Race(store, jobs, services, run_id, run_dir, cancel)
    with store.lock_run(run_id):
        interrupted = supervise(contest.run, cancel)
    results = [(job.label, contest.attempts.get(job.label)) for job in jobs]
    table = report.race_table(results, kind)
    if run_dir.exists():
        (run_dir / f"{kind}.txt").write_text(table + "\n")
    print(table)
    if any(a and a.unfinished for _, a in results):
        say(f"some jobs are unsettled. Look again: gpux check {run_id}")
    if interrupted:
        return 130
    return 0 if all(a and report.exit_code(a) == 0 for _, a in results) else 1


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
                state = report.describe(attempt) if free else "another gpux is working on it"
                print(f"  {label}: {state}")
                if free and attempt.launch == st.FINISHED:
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
