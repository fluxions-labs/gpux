"""Sending a job a second time: only ever after proof that it did not start."""

import os
import pty
import threading
import time

import pytest

from gpux import cli, remote, scheduler
from gpux import store as st

DROPS = ["dropped_before_start", "hangs_before_start"]


def script(world, monkeypatch):
    path = world.root / "train.py"
    path.write_text("print('HELLO')")
    monkeypatch.chdir(world.root)
    return str(path)


# ---- a connection that drops before the script ----


@pytest.mark.parametrize("mode", DROPS)
def test_drop_before_start_is_proven_and_the_vm_stopped(world, mode):
    world.scenario(exec=mode)
    a = world.run("colab")
    assert a.connection_dropped and a.may_retry and a.released
    assert world.remote_state("colab") == {}
    assert any("dropped. Checking" in s for s in world.said)


@pytest.mark.parametrize("mode", DROPS)
def test_job_is_sent_again_after_a_proven_drop(world, monkeypatch, capfd, mode):
    world.scenario(exec=[mode, "ok"])
    assert cli.main([script(world, monkeypatch), "--on", "colab"]) == 0
    out, err = capfd.readouterr()
    assert out.count("HELLO") == 1 and "trying again" in err
    assert len(world.calls("new")) == 2 and world.remote_state("colab") == {}


def test_old_vm_is_stopped_before_the_next_is_created(world, monkeypatch):
    world.scenario(exec=["dropped_before_start", "ok"])
    cli.main([script(world, monkeypatch), "--on", "colab"])
    steps = [w for c in world.calls("colab") for w in c if w in ("new", "exec", "stop")]
    assert steps == ["new", "exec", "stop"] * 2


def test_retries_are_limited(world, monkeypatch, capfd):
    world.scenario(exec="dropped_before_start")
    assert cli.main([script(world, monkeypatch), "--on", "colab"]) == 125
    assert len(world.calls("exec")) == 1 + scheduler.DROP_RETRIES
    assert "never started" in capfd.readouterr().err and world.remote_state("colab") == {}


@pytest.mark.parametrize("trouble", [{"ls_fails": "top"}, {"ls_fails": "work"}, {"stop_fails": True}])
def test_no_retry_without_proof(world, monkeypatch, trouble):
    world.scenario(exec="dropped_before_start", **trouble)
    assert cli.main([script(world, monkeypatch), "--on", "colab"]) == 123
    assert len(world.calls("exec")) == 1
    [a] = world.store.all()
    assert a.launch == st.LAUNCH_UNKNOWN and not a.may_retry and not a.released


def test_no_retry_if_the_folder_appears_on_the_second_look(world, monkeypatch):
    world.scenario(exec="dropped_before_start")
    a, payload = world.attempt("colab")
    work = remote.FOLDERS["colab"][0].format(id=a.attempt_id)
    real, looks = world.colab.colab, []

    def slow_arrival(*args, **kw):
        if args[0] == "ls" and a.attempt_id in args[-1]:
            looks.append(1)
            if len(looks) == 2:
                os.makedirs(work)
        return real(*args, **kw)

    monkeypatch.setattr(world.colab, "colab", slow_arrival)
    world.colab.run(a, payload, world.said.append, world.logged.append)
    assert len(looks) == 2 and a.launch == st.LAUNCH_UNKNOWN and not world.calls("stop")


@pytest.mark.parametrize("mode", ["dropped_but_ran", "dropped_after_start", "hangs_after_start"])
def test_a_script_that_started_is_never_sent_again(world, monkeypatch, mode):
    world.scenario(exec=mode)
    started = time.monotonic()
    assert cli.main([script(world, monkeypatch), "--on", "colab"]) == 0
    assert len(world.calls("exec")) == 1 and time.monotonic() - started < 15


def test_race_keeps_colab_after_a_proven_drop(world, monkeypatch, capfd):
    world.scenario(exec=["dropped_before_start", "ok"])
    assert cli.main(["race", script(world, monkeypatch), "n=1,2", "--on", "colab"]) == 0
    assert "leaving the race" not in capfd.readouterr().err


# ---- switching from Kaggle's queue ----


@pytest.fixture
def keyboard(monkeypatch):
    """A real terminal on stdin. Returns a function that types into it."""
    ours, theirs = pty.openpty()
    stdin = os.fdopen(theirs, "r")
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr(scheduler.Offer, "possible", staticmethod(lambda: True))
    monkeypatch.setenv("GPUX_OFFER_AFTER", "0")
    yield lambda text: os.write(ours, text.encode())
    os.close(ours)
    stdin.close()


def answer(monkeypatch, keyboard, text):
    """Type `text` once the question is on screen."""
    real = scheduler.say

    def say(message):
        real(message)
        if message.startswith("type y"):
            threading.Timer(0.1, keyboard, [text]).start()

    monkeypatch.setattr(scheduler, "say", say)


def test_yes_cancels_on_kaggle_then_runs_on_colab(world, monkeypatch, capfd, keyboard):
    world.scenario(queued_polls=10**6, run_payload=False)
    answer(monkeypatch, keyboard, "y\n")
    assert cli.main([script(world, monkeypatch)]) == 0
    out, err = capfd.readouterr()
    assert out.count("HELLO") == 1 and "Kaggle is busy" in err
    assert world.remote_state("kaggle") == {}
    order = [w for c in world.calls() for w in c if w in ("push", "delete", "new")]
    assert order == ["push", "delete", "new"]


@pytest.mark.parametrize("typed", ["n\n", "\n", "maybe\n"])
def test_anything_but_yes_keeps_the_place_in_the_queue(world, monkeypatch, keyboard, typed):
    world.scenario(queued_polls=12)
    answer(monkeypatch, keyboard, typed)
    assert cli.main([script(world, monkeypatch)]) == 0
    assert not world.calls("delete") and not world.calls("new")


@pytest.mark.parametrize("trouble", [{"delete_fails": True}, {"delete_ignored": True}, {"list_fails": True}])
def test_unproven_cancellation_never_reaches_colab(world, monkeypatch, capfd, keyboard, trouble):
    world.scenario(queued_polls=10**6, run_payload=False, **trouble)
    answer(monkeypatch, keyboard, "y\n")
    assert cli.main([script(world, monkeypatch), "--queue-limit", "4s"]) == 123
    assert not world.calls("new") and "staying with Kaggle" in capfd.readouterr().err
    assert not world.store.all()[0].may_retry


def test_job_that_starts_while_answering_is_left_alone(world, monkeypatch):
    world.scenario(queued_polls=0, running_polls=10**6)
    a, payload = world.attempt("kaggle")
    world.kaggle.submit(a, payload)
    assert not world.kaggle.withdraw(a)
    assert not world.calls("delete") and a.launch == st.QUEUED


def test_nothing_is_offered_without_a_terminal(world, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_OFFER_AFTER", "0")
    world.scenario(queued_polls=5)
    assert cli.main([script(world, monkeypatch)]) == 0
    assert "Kaggle is busy" not in capfd.readouterr().err


def test_nothing_is_offered_when_kaggle_was_asked_for(world, monkeypatch, capfd, keyboard):
    world.scenario(queued_polls=5)
    assert cli.main([script(world, monkeypatch), "--on", "kaggle"]) == 0
    assert "Kaggle is busy" not in capfd.readouterr().err


def test_nothing_is_offered_when_colab_cannot_take_it(world, monkeypatch, capfd, keyboard):
    world.scenario(queued_polls=5, colab_signed_out=True)
    assert cli.main([script(world, monkeypatch)]) == 0
    assert "Kaggle is busy" not in capfd.readouterr().err
