import json
import multiprocessing
import stat

import pytest

from gpux import store as s


@pytest.fixture
def store(tmp_path):
    return s.Store(tmp_path / "state")


def make(store, **kw):
    a = s.Attempt(
        attempt_id=s.new_id(), run_id="run1", service="kaggle", account="me",
        name="gpux-x", source_hash="h", run_dir="runs/run1", **kw,
    )
    store.save(a)
    return a


def test_record_survives_a_reload_and_is_private(store):
    a = make(store)
    store.move(a, submit=s.SUBMITTING)
    store.move(a, submit=s.ACCEPTED, launch=s.QUEUED, version=1, notebook="me/gpux-x")
    assert store.load(a.attempt_id) == a
    path = store.attempts / f"{a.attempt_id}.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700


def test_failed_write_keeps_the_old_record(store, monkeypatch):
    a = make(store)
    monkeypatch.setattr(s.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        store.move(a, submit=s.SUBMITTING)
    monkeypatch.undo()
    assert store.load(a.attempt_id).submit == s.PREPARED
    assert [p.name for p in store.attempts.iterdir()] == [f"{a.attempt_id}.json"]


def test_only_a_confirmed_non_start_may_be_retried(store):
    retryable = {
        (sub, lau)
        for sub in s.SUBMIT_MOVES
        for lau in s.LAUNCH_MOVES
        if make(store, submit=sub, launch=lau).may_retry
    }
    assert all(sub == s.REJECTED or lau == s.NOT_STARTED for sub, lau in retryable)
    assert (s.UNKNOWN, s.NOT_SENT) not in retryable
    assert (s.ACCEPTED, s.LAUNCH_UNKNOWN) not in retryable
    assert (s.ACCEPTED, s.LOST) not in retryable


def test_unknown_can_never_become_rejected(store):
    a = make(store)
    store.move(a, submit=s.SUBMITTING)
    store.move(a, submit=s.UNKNOWN)
    with pytest.raises(s.InvalidMove):
        store.move(a, submit=s.REJECTED)
    assert store.load(a.attempt_id).submit == s.UNKNOWN


def test_a_started_script_can_never_look_unsent(store):
    a = make(store, submit=s.ACCEPTED, launch=s.STARTED)
    for state in (s.NOT_SENT, s.SENDING, s.QUEUED, s.NOT_STARTED):
        with pytest.raises(s.InvalidMove):
            store.move(a, launch=state)


def test_crash_mid_step_reads_back_as_unknown(store):
    a = make(store)
    store.move(a, submit=s.SUBMITTING)
    b = make(store, submit=s.ACCEPTED)
    store.move(b, launch=s.SENDING)
    for x in store.all():
        store.recover(x)
    a, b = store.load(a.attempt_id), store.load(b.attempt_id)
    assert a.submit == s.UNKNOWN and not a.may_retry and a.may_hold_resource
    assert b.launch == s.LAUNCH_UNKNOWN and not b.may_retry


def test_released_and_rejected_attempts_hold_nothing(store):
    assert not make(store, submit=s.REJECTED).may_hold_resource
    assert not make(store, submit=s.ACCEPTED, released=True).may_hold_resource
    assert make(store, submit=s.ACCEPTED, release_error="network").may_hold_resource


def _try_lock(root, queue):
    with s.Store(root).lock_run("run1") as owned:
        queue.put(owned)


def test_run_lock_shows_whether_another_process_is_working(store):
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()

    def probe():
        p = ctx.Process(target=_try_lock, args=(store.root, queue))
        p.start()
        p.join(30)
        return queue.get(timeout=5)

    with store.lock_run("run1") as mine:
        assert mine is True
        assert probe() is False
    assert probe() is True


def test_unfinished_temp_files_are_ignored(store):
    a = make(store)
    (store.attempts / ".tmp-abc.json").write_text(json.dumps({"broken": 1}))
    assert [x.attempt_id for x in store.all()] == [a.attempt_id]
