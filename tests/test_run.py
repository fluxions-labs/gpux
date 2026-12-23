import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpux import cli, report, scheduler
from gpux import store as st


@pytest.fixture
def script(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def write(text="print('HELLO')"):
        Path("train.py").write_text(text)
        return "train.py"

    return write


def last(world):
    return world.store.all()[-1]


def test_shorthand_equals_run(world, script, capfd):
    script("import sys; print('ARGS', sys.argv[1:])")
    for argv in (["train.py"], ["run", "train.py"]):
        assert cli.main([*argv, "--on", "kaggle", "--", "--lr", "0.1"]) == 0
        captured = capfd.readouterr()
        assert captured.out == "ARGS ['--lr', '0.1']\n", "stdout holds only the script's output"
        assert "report card" in captured.err


def test_auto_prefers_kaggle(world, script):
    script()
    assert cli.main(["train.py"]) == 0
    assert last(world).service == "kaggle" and not world.calls("new")


def test_the_balance_is_shown_before_the_run(world, script, capfd):
    script()
    assert cli.main(["train.py"]) == 0
    err = capfd.readouterr().err
    assert "Kaggle: 29.5 of 30 GPU hours left this week" in err and "Colab: 799 compute units left" in err
    assert len(world.calls("quota")) <= 3, "the opening balance must not be re-read for the single job"


def test_colab_goes_first_when_kaggle_is_nearly_out(world, script, capfd):
    script()
    world.scenario(quota=2.0)  # enough for one 45 min job, but inside the 3 h reserve
    assert cli.main(["train.py"]) == 0
    err = capfd.readouterr().err
    assert "Kaggle has 2.0 hours left, so Colab goes first" in err
    assert last(world).service == "colab" and not world.calls("kernels", "push")


def test_an_unreadable_balance_keeps_kaggle_first(world, script, capfd):
    script()
    world.scenario(quota_garbage=True)
    assert cli.main(["train.py"]) == 0
    err = capfd.readouterr().err
    assert "so Colab goes first" not in err and "GPU hours left this week" not in err
    assert last(world).service == "colab", "Kaggle was tried first and could not be used"
    assert "skipping Kaggle" in err


def test_a_script_too_large_for_kaggle_falls_back_to_colab(world, script, capfd):
    script(f"X = {'x' * 1_100_000!r}\nprint('BIG')")
    assert cli.main(["train.py"]) == 0
    err = capfd.readouterr().err
    assert "skipping Kaggle: the script would be" in err and "Kaggle takes at most 1.0 MB" in err
    assert last(world).service == "colab" and not world.calls("kernels", "push")


def test_ordering_counts_the_pip_budget(world, script, capfd):
    script()
    world.scenario(quota=3.8)  # 30 min + 15 min packing leaves 3.05 h; with pip's 10 min, 2.88 h
    assert cli.main(["train.py"]) == 0
    assert last(world).service == "kaggle" and "Colab goes first" not in capfd.readouterr().err
    assert cli.main(["train.py", "--pip", "timm"]) == 0
    assert last(world).service == "colab" and "Colab goes first" in capfd.readouterr().err


def test_an_explicit_service_ignores_the_reserve(world, script, capfd):
    script()
    world.scenario(quota=2.0)
    assert cli.main(["train.py", "--on", "kaggle"]) == 0
    assert last(world).service == "kaggle" and "Colab goes first" not in capfd.readouterr().err


def test_script_exit_code_is_returned_and_never_retried(world, script):
    script("import sys; sys.exit(7)")
    assert cli.main(["train.py"]) == 7
    assert len(world.store.all()) == 1


@pytest.mark.parametrize("scenario", [{"push": "403"}, {"quota": 0.5}, {"kaggle_signed_out": True}])
def test_falls_back_only_when_kaggle_cannot_start_it(world, script, capfd, scenario):
    script()
    world.scenario(**scenario)
    assert cli.main(["train.py"]) == 0
    assert last(world).service == "colab" and last(world).launch == st.FINISHED
    assert "may use some of your 799 compute units" in capfd.readouterr().err


def test_no_gpu_on_kaggle_falls_back(world, script, tmp_path, monkeypatch):
    script()
    flag = tmp_path / "seen"
    (tmp_path / "bin" / "nvidia-smi").write_text(
        f"#!/bin/sh\nif [ ! -e {flag} ]; then : > {flag}; exit 1; fi\necho '0, Tesla T4, 80, 1000, 15360'\n"
    )
    assert cli.main(["train.py"]) == 0
    assert [a.launch for a in world.store.all()] == [st.NOT_STARTED, st.FINISHED]


@pytest.mark.parametrize("push", ["500", "generic_error_unsaved", "dropped_unsaved", "interrupted"])
def test_unclear_submission_never_falls_back(world, script, capfd, push):
    script()
    world.scenario(push=push)
    assert cli.main(["train.py"]) == report.UNRESOLVED
    assert not world.calls("new") and len(world.calls("push")) == 1
    assert "gpux check" in capfd.readouterr().err


def test_compute_unit_notice_comes_before_the_vm(world, script, monkeypatch):
    script()
    events = []
    monkeypatch.setattr(scheduler, "say", lambda t: events.append((t, len(world.calls("new")))))
    cli.main(["train.py", "--on", "colab"])
    assert next(n for t, n in events if "compute units" in t) == 0


def test_refused_everywhere(world, script):
    script()
    world.scenario(push="403", new="412")
    assert cli.main(["train.py"]) == report.NEVER_STARTED


def test_time_limit_code(world, script):
    script("import time; time.sleep(60)")
    assert cli.main(["train.py", "--time-limit", "1s"]) == 124


@pytest.mark.parametrize("argv", [["nope.py"], ["train.py", "--time-limit", "7h"], ["train.py", "--time-limit", "30"], ["train.py", "--env", "X"]])
def test_mistakes_are_caught_locally(world, script, argv):
    script()
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert world.store.all() == [] and not world.calls("push")


def test_syntax_error_costs_nothing(world, script, capsys):
    script("print('hi'\n")
    with pytest.raises(SystemExit):
        cli.main(["train.py"])
    assert "syntax error on line 1" in capsys.readouterr().err and not world.calls("push")


def test_env_warning_covers_both_services(world, script, capfd):
    script("import os; print(os.environ['SEED'])")
    assert cli.main(["train.py", "--env", "SEED=4"]) == 0
    captured = capfd.readouterr()
    assert captured.out == "4\n" and "Kaggle" in captured.err and "Colab's local history" in captured.err


def test_check_reports_and_starts_nothing(world, script, capsys):
    script()
    world.scenario(queued_polls=10_000)
    assert cli.main(["train.py", "--queue-limit", "1s"]) == report.UNRESOLVED
    capsys.readouterr()
    cli.main(["check"])
    assert "waiting on Kaggle" in capsys.readouterr().out
    world.scenario(queued_polls=0, running_polls=0)
    assert cli.main(["check"]) == 0
    assert "finished" in capsys.readouterr().out
    assert len(world.calls("push")) == 1 and not world.calls("new") and not world.calls("delete")
    cli.main(["check"])
    assert "nothing is unfinished" in capsys.readouterr().err


def test_check_leaves_a_live_run_alone(world, capsys):
    a, _ = world.attempt("kaggle")
    world.store.move(a, submit=st.SUBMITTING)
    with world.store.lock_run("run1"):
        cli.main(["check"])
        assert "another gpux" in capsys.readouterr().out
        assert world.store.load(a.attempt_id).submit == st.SUBMITTING
    cli.main(["check"])
    assert world.store.load(a.attempt_id).submit == st.UNKNOWN


@pytest.fixture
def start(tmp_path):
    started = []

    def _start(*argv):
        started.append(launch(tmp_path, *argv))
        return started[-1]

    yield _start
    for p in started:
        p.kill()
        p.wait()


def launch(tmp_path, *argv):
    src = Path(cli.__file__).parents[1]
    code = (
        "import signal,sys;from gpux import remote,cli;"
        # Shell background jobs start with Ctrl-C ignored; undo that here.
        "signal.signal(signal.SIGINT, signal.default_int_handler);"
        f"remote.FOLDERS.update({ {k: v for k, v in __import__('gpux.remote', fromlist=['x']).FOLDERS.items()} !r});"
        "sys.exit(cli.main(sys.argv[1:]))"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code, *argv], cwd=tmp_path, text=True,
        env={**os.environ, "PYTHONPATH": str(src)}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def wait_for(check, seconds=15):
    until = time.time() + seconds
    while time.time() < until:
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


def test_ctrl_c_stops_the_colab_vm(world, script, start):
    script("import time; print('UP', flush=True); time.sleep(60)")
    p = start("train.py", "--on", "colab")
    wait_for(lambda: any(a.launch == st.STARTED for a in world.store.all()))
    p.send_signal(signal.SIGINT)
    _, err = p.communicate(timeout=20)
    assert p.returncode == 130, err
    assert world.remote_state("colab") == {} and last(world).released
    assert last(world).launch == st.LOST and not last(world).may_retry


def test_ctrl_c_on_kaggle_says_it_may_still_run(world, script, start):
    script()
    world.scenario(queued_polls=10_000)
    p = start("train.py")
    wait_for(lambda: any(a.launch == st.QUEUED for a in world.store.all()))
    p.send_signal(signal.SIGINT)
    _, err = p.communicate(timeout=20)
    assert p.returncode == 130 and "Kaggle may still run it" in err and "gpux clean" in err


def test_tips():
    def tip(**kw):
        gpu = {"name": "T4", "avg_util": 80, "max_util": 99, "peak_mb": 5000, "total_mb": 15000}
        base = {"oom": False, "timed_out": False, "exit_code": 0, "seconds": 100, "gpus": [gpu]}
        gpus = [{**gpu, **g} for g in kw.pop("gpus", [{}])]
        return report.tip({**base, "gpus": gpus, **kw}, "kaggle")

    idle = {"avg_util": 0, "max_util": 0, "peak_mb": 3}
    assert "kept busy" in tip()
    assert "saw no GPU work" in tip(gpus=[idle]) and "can be missed" in tip(gpus=[idle])
    assert "only briefly" in tip(gpus=[{**idle, "peak_mb": 300}])
    assert "sat idle" in tip(gpus=[{}, idle])
    assert "mostly waiting" in tip(gpus=[{"avg_util": 10}])
    assert "larger batch" in tip(gpus=[{"avg_util": 35}, idle])
    assert "nearly full" in tip(gpus=[{"peak_mb": 14500}])
    assert "out of memory" in tip(oom=True, exit_code=1)
    assert "Too short" in tip(seconds=12)
    assert tip(exit_code=1) == ""


def test_trouble_before_submitting_allows_fallback(world, script, monkeypatch):
    script()
    monkeypatch.setattr(scheduler.BACKENDS["kaggle"], "submit", _raise(scheduler.ServiceProblem("offline")))
    assert cli.main(["train.py"]) == 0
    assert [a.submit for a in world.store.all()] == [st.REJECTED, st.ACCEPTED]


def test_a_bug_while_submitting_is_recorded_as_unknown(world, script, monkeypatch):
    script()
    monkeypatch.setattr("gpux.backends.classify_push", _raise(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        cli.main(["train.py"])
    assert last(world).submit == st.UNKNOWN and not world.calls("new")


def _raise(error):
    def fail(*a, **k):
        raise error

    return fail


def test_free_accounts_are_not_warned_about_units(world, script, capfd):
    script()
    world.scenario(units=0)
    assert cli.main(["train.py", "--on", "colab"]) == 0
    err = capfd.readouterr().err
    assert "free T4 allowance" in err and "compute units" not in err
    cli.main(["setup"])
    assert "T4 GPUs at no cost" in capfd.readouterr().out
