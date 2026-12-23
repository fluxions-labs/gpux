"""Decides where jobs go, and when a job may be tried somewhere else."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import remote, report
from . import store as st
from .backends import BACKENDS, PROVIDER_EXTRA, Backend, ServiceProblem
from .store import Attempt, Store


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
            say("using Colab, which may use compute units from your account")
        else:
            say(f"using {backend.label}")
        attempt, payload = make_attempt(backend, job, run_id, run_dir)
        execute(backend, attempt, payload, say, log)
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


def remind(store: Store) -> None:
    """Mention anything gpux created that may still exist."""
    held = [a for a in store.all() if a.may_hold_resource]
    vms = sum(a.service == "colab" for a in held)
    books = len(held) - vms
    parts = []
    if vms:
        parts.append(f"{vms} Colab VM{'s' * (vms > 1)} that may still be using compute units")
    if books:
        parts.append(f"{books} Kaggle notebook{'s' * (books > 1)}")
    if parts:
        say(f"still on your accounts: {' and '.join(parts)}. Remove with: gpux clean")
