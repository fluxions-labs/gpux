from pathlib import Path

import pytest

from gpux import cli
from gpux import store as st

SCRIPT = """
import argparse, time
p = argparse.ArgumentParser(); p.add_argument("--lr", default="0"); p.add_argument("--n", default="0")
p.add_argument("--seed", type=int, default=0); a = p.parse_args()
time.sleep(0.3)
print("n", a.n, "seed", a.seed)
print(f"GPUX_METRIC accuracy={1 - float(a.lr.split('_')[0]) - a.seed / 100}")
if a.seed == 2 and a.lr == "0.2":
    raise SystemExit(3)  # one seed of one setting diverges
"""


@pytest.fixture
def race(world, tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    Path("train.py").write_text(SCRIPT)

    def _race(*argv):
        code = cli.main(["race", "train.py", *argv])
        out, err = capfd.readouterr()
        return code, out, err

    return _race


def rows(out):
    return {l.split()[0]: l for l in out.splitlines() if l.startswith("lr=")}


def test_each_value_runs_once_and_both_services_help(world, race):
    code, out, err = race("lr=0.1,0.2,0.3,0.4", "--", "--n", "5")
    assert code == 0
    assert sorted(a.label for a in world.store.all()) == ["lr=0.1", "lr=0.2", "lr=0.3", "lr=0.4"]
    assert {a.service for a in world.store.all()} == {"kaggle", "colab"}
    assert "0.9 *" in rows(out)["lr=0.1"] and out.count("*") == 2
    assert "n 5" in out and "may use some of your 799 compute units" in err


def test_vary_is_the_same_as_positional(world, race):
    assert race("--vary", "lr=0.1,0.2")[0] == 0
    assert [a.label for a in world.store.all()] and len(world.store.all()) == 2


@pytest.mark.parametrize("down", [{"push": "403"}, {"new": "412"}, {"kaggle_signed_out": True}, {"colab_signed_out": True}])
def test_one_service_down_and_the_other_finishes(world, race, down):
    world.scenario(**down)
    code, out, err = race("lr=0.1,0.2,0.3")
    assert code == 0, out + err
    assert len(rows(out)) == 3
    done = [a.label for a in world.store.all() if a.launch == st.FINISHED]
    assert sorted(done) == ["lr=0.1", "lr=0.2", "lr=0.3"]


def test_unclear_job_is_not_requeued_and_its_service_stops(world, race):
    world.scenario(push="dropped_unsaved")
    code, out, err = race("lr=0.1,0.2,0.3")
    assert code == 1
    assert len(world.calls("push")) == 1, "Kaggle must not take a second job"
    unclear = [a for a in world.store.all() if a.service == "kaggle"]
    assert len(unclear) == 1 and unclear[0].submit == st.UNKNOWN
    assert "unconfirmed" in rows(out)[unclear[0].label]
    assert sum(a.label == unclear[0].label for a in world.store.all()) == 1
    assert sum(a.launch == st.FINISHED for a in world.store.all()) == 2
    assert "gpux check" in err


def test_a_job_pending_in_the_queue_is_shown(world, race):
    world.scenario(queued_polls=10_000)
    code, out, _ = race("lr=0.1,0.2,0.3", "--queue-limit", "1s")
    assert code == 1 and sum("waiting on Kaggle" in r for r in rows(out).values()) == 1
    assert sum("finished" in r for r in rows(out).values()) == 2


def test_both_down(world, race):
    world.scenario(push="403", new="412")
    code, out, _ = race("lr=0.1,0.2")
    assert code == 1 and sum(a.launch == st.FINISHED for a in world.store.all()) == 0
    assert any("not started" in r for r in rows(out).values()) or "never started" in out


@pytest.mark.parametrize("argv", [[], ["lr"], ["lr="], ["lr=1,1"], ["lr=1", "--vary", "lr=2"]])
def test_bad_sweeps_are_refused_locally(world, race, argv):
    with pytest.raises(SystemExit):
        race(*argv)
    assert world.store.all() == []


def means(out):
    lines = out.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Mean over seeds"))
    return {l.split()[0]: l for l in lines[start + 2 :] if l.strip() and not l.startswith("Both")}


def test_seeds_repeat_every_setting_and_show_the_mean(world, race):
    code, out, _ = race("lr=0.1,0.3", "--seeds", "3")
    assert code == 0
    labels = sorted(a.label for a in world.store.all())
    assert labels == sorted(f"lr={lr} seed={i}" for lr in ("0.1", "0.3") for i in range(3))
    assert "seed 2" in out
    summary = means(out)
    assert set(summary) == {"lr=0.1", "lr=0.3"}
    assert "0.89 (3/3; 0.88 to 0.9) *" in summary["lr=0.1"] and "0.69 (3/3; 0.68 to 0.7)" in summary["lr=0.3"]
    assert "*" not in summary["lr=0.3"]


def test_a_failed_seed_is_left_out_of_the_mean_and_its_group_cannot_win(world, race):
    code, out, _ = race("lr=0.2,0.3", "--seeds", "3")
    assert code == 1  # lr=0.2 seed=2 exits 3, even though it printed a metric
    summary = means(out)
    assert "(2/3;" in summary["lr=0.2"] and "*" not in summary["lr=0.2"]
    assert "(3/3;" in summary["lr=0.3"]
    assert not any("*" in row for row in summary.values()), "one complete group alone is not a winner"


def test_seeds_alone(world, race):
    code, out, _ = race("--seeds", "2")
    assert code == 0 and sorted(a.label for a in world.store.all()) == ["seed=0", "seed=1"]
    assert "all" in means(out)


@pytest.mark.parametrize("argv", [["--seeds", "1"], ["--seeds", "x"], ["seed=1,2", "--seeds", "2"]])
def test_bad_seeds_are_refused_locally(world, race, argv):
    with pytest.raises(SystemExit):
        race(*argv)
    assert world.store.all() == [] and not world.calls()


def test_the_preferred_service_gets_the_first_job(world, race):
    world.scenario(quota=2.0)  # inside the reserve: Colab goes first
    code, out, err = race("lr=0.1,0.2,0.3")
    assert code == 0 and "Colab goes first" in err
    first = [a for a in world.store.all() if a.label == "lr=0.1"]
    assert first and first[0].service == "colab"
    assert {a.service for a in world.store.all()} == {"kaggle", "colab"}, "Kaggle still helps"


def test_kaggle_rereads_its_balance_before_each_job(world, race):
    # 1.5 h at the start; each push costs 1 h. A 30 min job needs 0.75 h.
    world.scenario(quota=1.5, quota_per_job=1.0)
    code, out, err = race("lr=0.1,0.2,0.3,0.4")
    assert code == 0
    assert len(world.calls("kernels", "push")) == 1, "the second Kaggle job must see the lower balance"
    assert "0.5 GPU hours left, and this job could need 0.8" in err
    assert sum(a.launch == st.FINISHED for a in world.store.all()) == 4


def test_groups_come_from_the_plan_not_from_label_text(world, race):
    # Sweep values that themselves contain "seed=" stay separate settings.
    code, out, _ = race("lr=0.1_seed=9,0.3_seed=9", "--seeds", "2")
    summary = means(out)
    assert set(summary) == {"lr=0.1_seed=9", "lr=0.3_seed=9"}


def test_a_queue_of_scripts_named_like_seeds_gets_no_seed_summary(world, tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    for name in ("seed=1.py", "seed=2.py"):
        Path(name).write_text("print('GPUX_METRIC accuracy=0.5')")
    assert cli.main(["run", "seed=1.py", "seed=2.py"]) == 0
    assert "Mean over seeds" not in capfd.readouterr().out
