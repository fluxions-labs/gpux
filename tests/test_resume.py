"""`gpux resume`: run again, starting from the files the last run saved."""

import json
import os
from pathlib import Path

import pytest

from gpux import cli, remote
from gpux import store as st

COUNT = """
import argparse, os
p = argparse.ArgumentParser(); p.add_argument("--lr", default="0"); a = p.parse_args()
n = int(open("count.txt").read()) if os.path.exists("count.txt") else 0
n += 1
open("count.txt", "w").write(str(n))
print("lr", a.lr)
print(f"GPUX_METRIC count={n}")
"""


@pytest.fixture
def here(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("count.py").write_text(COUNT)
    return tmp_path


def run_id(world):
    return world.store.all()[0].run_id


def outputs(attempt):
    return Path(attempt.run_dir) / attempt.service / attempt.attempt_id / "outputs"


def test_resume_carries_the_saved_file_back(world, here, capfd):
    assert cli.main(["count.py"]) == 0
    first = run_id(world)
    assert (outputs(world.store.all()[0]) / "count.txt").read_text() == "1"
    assert cli.main(["resume", first]) == 0
    err = capfd.readouterr().err
    assert f"continuing run {first} with its saved files (1 file, 0.0 MB)" in err
    new = [a for a in world.store.all() if a.run_id != first]
    assert len(new) == 1 and new[0].resumed_from == first
    assert new[0].result["metrics"]["count"] == "2"
    assert (outputs(new[0]) / "count.txt").read_text() == "2"
    assert f"From    run {first}" in err


def test_each_job_of_a_race_gets_its_own_files(world, here):
    assert cli.main(["race", "count.py", "lr=0.1,0.2"]) == 0
    first = run_id(world)
    assert cli.main(["resume", first]) == 0
    new = [a for a in world.store.all() if a.run_id != first]
    assert sorted(a.label for a in new) == ["lr=0.1", "lr=0.2"]
    assert all(a.result["metrics"]["count"] == "2" for a in new)


def test_the_time_limit_tip_names_the_run(world, here, capfd):
    Path("slow.py").write_text("import time\ntime.sleep(30)")
    assert cli.main(["slow.py", "--time-limit", "1s"]) == 124
    assert f"gpux resume {run_id(world)}" in capfd.readouterr().err


def test_an_unfinished_job_blocks_the_whole_resume(world, here, capfd):
    world.scenario(queued_polls=10_000)
    assert cli.main(["race", "count.py", "lr=0.1,0.2", "--queue-limit", "1s"]) == 1
    world.scenario(queued_polls=0)
    before = len(world.calls())
    assert cli.main(["resume", run_id(world)]) == 1
    err = capfd.readouterr().err
    assert "cannot continue run" in err and "unfinished" in err and "gpux check" in err
    assert len(world.calls()) == before, "no service was contacted"


def test_a_job_that_never_ran_blocks_it(world, here, capfd):
    assert cli.main(["race", "count.py", "lr=0.1,0.2"]) == 0
    manifest = Path("runs") / run_id(world) / "job.json"
    data = json.loads(manifest.read_text())
    data["jobs"].append({**data["jobs"][0], "label": "lr=0.3"})
    manifest.write_text(json.dumps(data))
    before = len(world.calls())
    assert cli.main(["resume", run_id(world)]) == 1
    assert "lr=0.3: never ran" in capfd.readouterr().err
    assert len(world.calls()) == before


def random_file(path, size):
    path.write_bytes(os.urandom(size))  # incompressible, like a real checkpoint


def test_oversized_files_on_the_second_job_stop_everything_before_any_call(world, here, capfd):
    assert cli.main(["race", "count.py", "lr=0.1,0.2"]) == 0
    second = next(a for a in world.store.all() if a.label == "lr=0.2")
    random_file(outputs(second) / "big.bin", 8_000_000)  # 10.7 MB once encoded: too much for Colab too
    before = len(world.calls())
    assert cli.main(["resume", run_id(world)]) == 1
    err = capfd.readouterr().err
    assert "lr=0.2: its saved files (2 files, 8.0 MB" in err and "Colab's 9.5 MB" in err and "big.bin" in err
    assert len(world.calls()) == before
    assert len(world.store.all()) == 2, "no new attempt was made"


def test_files_too_big_for_kaggle_move_the_whole_resume_to_colab(world, here, capfd):
    assert cli.main(["race", "count.py", "lr=0.1,0.2"]) == 0
    second = next(a for a in world.store.all() if a.label == "lr=0.2")
    random_file(outputs(second) / "model.bin", 2_000_000)
    pushes = len(world.calls("kernels", "push"))
    assert cli.main(["resume", run_id(world)]) == 0
    err = capfd.readouterr().err
    assert "lr=0.2 saved 2 files, 2.0 MB, more than Kaggle's 1.0 MB scripts allow, so not using Kaggle" in err
    new = [a for a in world.store.all() if a.run_id != run_id(world)]
    assert len(new) == 2 and {a.service for a in new} == {"colab"}
    assert len(world.calls("kernels", "push")) == pushes
    assert all(a.result["metrics"]["count"] == "2" for a in new)


def test_an_explicit_service_that_cannot_take_the_files_is_refused(world, here, capfd):
    assert cli.main(["count.py"]) == 0
    random_file(outputs(world.store.all()[0]) / "model.bin", 2_000_000)
    before = len(world.calls())
    assert cli.main(["resume", run_id(world), "--on", "kaggle"]) == 1
    assert "more than Kaggle's 1.0 MB" in capfd.readouterr().err
    assert len(world.calls()) == before


def test_symlinks_in_the_saved_files_are_ignored(world, here):
    assert cli.main(["count.py"]) == 0
    first = world.store.all()[0]
    huge = here / "huge.bin"
    random_file(huge, 12_000_000)
    os.symlink(huge, outputs(first) / "link.bin")
    assert cli.main(["resume", first.run_id]) == 0
    new = [a for a in world.store.all() if a.run_id != first.run_id][0]
    assert new.result["metrics"]["count"] == "2"
    assert not (outputs(new) / "link.bin").exists()


def test_the_original_service_choice_is_kept(world, here):
    assert cli.main(["count.py", "--on", "colab"]) == 0
    assert cli.main(["resume", run_id(world)]) == 0
    assert [a.service for a in world.store.all()] == ["colab", "colab"]
    assert not world.calls("kernels", "push")
    assert cli.main(["resume", run_id(world), "--on", "kaggle", "--time-limit", "2m"]) == 0
    assert world.store.all()[-1].service == "kaggle" and world.store.all()[-1].time_limit == 120


def test_runs_without_a_job_record_cannot_be_resumed(world, here, capfd):
    assert cli.main(["count.py"]) == 0
    (Path("runs") / run_id(world) / "job.json").unlink()
    assert cli.main(["resume", run_id(world)]) == 1
    assert "has no job record" in capfd.readouterr().err
    assert cli.main(["resume", "nope"]) == 1
    assert "no run called nope" in capfd.readouterr().err


def test_arguments_after_dashes_are_refused(world, here):
    with pytest.raises(SystemExit):
        cli.main(["resume", "x", "--", "--lr", "1"])


def test_build_refuses_a_script_the_service_would_not_take():
    big = remote.pack_inputs({"big": os.urandom(800_000)})  # about 1.07 MB once encoded
    with pytest.raises(ValueError, match="Kaggle takes at most 1.0 MB"):
        remote.build(attempt_id="a", service="kaggle", script_name="t.py", source="", inputs=big)
    assert remote.build(attempt_id="a", service="colab", script_name="t.py", source="", inputs=big)
    assert remote.build(attempt_id="a", service="kaggle", script_name="t.py", source="", inputs=big, check_size=False)
    assert 'GPUX_INPUTS = ""' in remote.build(attempt_id="a", service="kaggle", script_name="t.py", source="")


def test_files_that_packing_skipped_block_resume_unless_asked(world, here, capfd):
    assert cli.main(["count.py"]) == 0
    a = world.store.all()[0]
    # As if the remote packer had run out of room or time for model.bin.
    world.store.move(a, result={**a.result, "skipped": ["model.bin"], "complete": False})
    before = len(world.calls())
    assert cli.main(["resume", a.run_id]) == 1
    err = capfd.readouterr().err
    assert "packing skipped model.bin" in err and "start from scratch" in err and "--incomplete" in err
    assert len(world.calls()) == before
    assert cli.main(["resume", a.run_id, "--incomplete"]) == 0
    assert world.store.all()[-1].result["metrics"]["count"] == "2"


def test_packing_stops_early_and_stays_small_for_huge_outputs(world, here):
    assert cli.main(["count.py"]) == 0
    folder = outputs(world.store.all()[0])
    random_file(folder / "a.bin", 4_000_000)
    random_file(folder / "b.bin", 4_000_000)
    random_file(folder / "c.bin", 4_000_000)
    from gpux import scheduler
    packed, note, too_big = scheduler.pack_outputs(folder)
    assert too_big and packed == "" and "4 files, 12.0 MB" in note and "a.bin (4.0 MB)" in note
