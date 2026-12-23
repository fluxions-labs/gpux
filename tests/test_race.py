from pathlib import Path

import pytest

from gpux import cli
from gpux import store as st

SCRIPT = """
import argparse, time
p = argparse.ArgumentParser(); p.add_argument("--lr"); p.add_argument("--n", default="0"); a = p.parse_args()
time.sleep(0.3)
print("n", a.n)
print(f"GPUX_METRIC accuracy={1 - float(a.lr)}")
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
    code, out, _ = race("lr=0.1,0.2,0.3")
    assert code == 0 and len(rows(out)) == 3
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
