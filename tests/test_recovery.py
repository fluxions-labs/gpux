"""Results and files must survive trouble that happens after the script ends."""

from pathlib import Path

import pytest

from gpux import cli, report
from gpux import store as st

EXIT_7 = "open('model.pt', 'w').write('weights'); print('SAVED'); raise SystemExit(7)"


def model(world, a):
    backend = getattr(world, a.service)
    return backend.folder(a) / "outputs" / "model.pt"


@pytest.mark.parametrize("trouble", ["download_fails", "download_corrupt"])
def test_colab_files_can_be_fetched_later(world, trouble):
    world.scenario(**{trouble: ["outputs.zip"]})
    a = world.run("colab", EXIT_7)
    assert a.launch != st.FINISHED and a.unfinished and not a.may_retry
    assert not a.released and len(world.remote_state("colab")) == 1, "the VM holds the only copy"
    assert a.result["exit_code"] == 7 and "code 7" in report.describe(a)

    world.scenario(**{trouble: []})
    world.colab.check(a, world.said.append)
    assert a.launch == st.FINISHED and a.result["exit_code"] == 7
    assert model(world, a).read_text() == "weights"
    assert len(world.calls("exec")) == 1 and not world.calls("stop")


def test_kaggle_files_can_be_fetched_later(world):
    world.scenario(output_partial=True)
    a = world.run("kaggle", EXIT_7)
    assert a.launch != st.FINISHED and a.unfinished and a.result["exit_code"] == 7
    world.scenario(output_partial=False)
    world.kaggle.check(a, world.said.append)
    assert a.launch == st.FINISHED and model(world, a).read_text() == "weights"
    assert len(world.calls("push")) == 1


def test_a_result_already_in_the_log_survives_losing_the_vm(world):
    world.scenario(download_fails=["result.json", "outputs.zip"])
    a = world.run("colab", EXIT_7)
    a.result = None  # as if gpux died before recording what the log says
    world.store.save(a)
    world.set_remote_state("colab", {})
    world.colab.check(a, world.said.append)
    assert a.launch == st.FINISHED and report.exit_code(a) == 7
    assert a.result["download_failed"] and a.released
    assert "could not be downloaded" in report.card(a, "Colab")


def test_no_files_means_nothing_is_reported_missing(world):
    world.scenario(stop_fails=True)
    a = world.run("colab", "raise SystemExit(3)")
    assert a.launch == st.FINISHED and a.result["exit_code"] == 3


def test_vm_gone_without_any_result_is_lost(world):
    world.scenario(exec="dropped_before_start", ls_fails=True)
    a = world.run("colab")
    world.set_remote_state("colab", {})
    world.colab.check(a, world.said.append)
    assert a.launch == st.LOST and a.released


def test_clean_warns_first_and_keeps_the_known_result(world, capsys):
    world.scenario(download_fails=["outputs.zip"])
    a = world.run("colab", EXIT_7)
    assert cli.main(["clean", "--yes"]) == 0
    assert "files" in capsys.readouterr().out
    a = world.store.load(a.attempt_id)
    assert a.released and a.launch == st.FINISHED and a.result["exit_code"] == 7
    assert a.result["download_failed"]


def test_run_says_how_to_get_the_files(world, tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    Path("train.py").write_text(EXIT_7)
    world.scenario(download_fails=["outputs.zip"])
    assert cli.main(["train.py", "--on", "colab"]) == report.UNRESOLVED
    err = capfd.readouterr().err
    assert "code 7" in err and "gpux check" in err and "compute units" in err


def finished(label, code, accuracy):
    result = {"exit_code": code, "timed_out": False, "started_at": 0, "seconds": 1, "metrics": {"accuracy": accuracy}}
    return label, st.Attempt("id" + label, "r", "colab", "me", "n", "h", "d", submit=st.ACCEPTED, launch=st.FINISHED, result=result)


def test_a_failed_job_never_wins_a_race():
    table = report.race_table([finished("lr=1", 7, "0.99"), finished("lr=2", 0, "0.90"), finished("lr=3", 0, "0.80")])
    assert "0.90 *" in table and "0.99 *" not in table


def test_a_lone_success_among_failures_is_not_called_best():
    assert "*" not in report.race_table([finished("lr=1", 7, "0.99"), finished("lr=2", 0, "0.90")])
