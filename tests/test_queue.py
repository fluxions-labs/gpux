"""`gpux run a.py b.py c.py`: unrelated scripts share both services."""

from pathlib import Path

import pytest

from gpux import cli
from gpux import store as st

OK = """
import sys, time
time.sleep(0.3)
print("args", sys.argv[1:])
print("GPUX_METRIC accuracy={}")
"""
BAD = "import sys; print('GPUX_METRIC accuracy=0.99'); sys.exit(3)"


@pytest.fixture
def queue(world, tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)

    def _queue(scripts: dict[str, str], *argv):
        for name, text in scripts.items():
            Path(name).write_text(text)
        code = cli.main(["run", *scripts, *argv])
        out, err = capfd.readouterr()
        return code, out, err

    return _queue


def rows(out):
    """Table rows: a label, then the service it ran on."""
    table = {}
    for line in out.splitlines():
        words = line.split()
        if len(words) > 1 and not words[0].startswith("[") and words[1] in ("Kaggle", "Colab", "-"):
            table[words[0]] = line
    return table


def test_each_script_runs_once_on_whichever_service_is_free(world, queue):
    code, out, err = queue({"a.py": OK.format(0.5), "b.py": OK.format(0.6), "c.py": OK.format(0.7)}, "--", "--n", "5")
    assert code == 0
    attempts = world.store.all()
    assert sorted(a.label for a in attempts) == ["a.py", "b.py", "c.py"]
    assert {a.service for a in attempts} == {"kaggle", "colab"}
    assert len(world.calls("kernels", "push")) + len(world.calls("exec")) == 3
    assert "args ['--n', '5']" in out
    assert set(rows(out)) == {"a.py", "b.py", "c.py"}
    assert all("finished" in r for r in rows(out).values())
    assert Path("runs").exists() and list(Path("runs").glob("*/queue.txt"))


def test_metrics_with_the_same_name_are_not_compared(world, queue):
    code, out, _ = queue({"a.py": OK.format(0.5), "b.py": OK.format(0.9)})
    assert code == 0 and "*" not in out


def test_one_failing_script_does_not_stop_the_others(world, queue):
    code, out, _ = queue({"a.py": OK.format(0.5), "bad.py": BAD, "c.py": OK.format(0.7)})
    assert code == 1
    assert "code 3" in rows(out)["bad.py"]
    assert sum(a.launch == st.FINISHED for a in world.store.all()) == 3


def test_same_file_name_twice_gets_a_suffix(world, queue, tmp_path):
    (tmp_path / "sub").mkdir()
    code, out, _ = queue({"a.py": OK.format(0.5), "sub/a.py": OK.format(0.6)})
    assert code == 0 and set(rows(out)) == {"a.py", "a.py#2"}


def test_a_single_script_is_a_plain_run(world, queue):
    code, out, err = queue({"a.py": OK.format(0.5)})
    assert code == 0 and "report card" in err
    assert not list(Path("runs").glob("*/*.txt"))
    assert len(world.store.all()) == 1


def test_a_missing_file_stops_everything_before_anything_is_sent(world, queue):
    with pytest.raises(SystemExit):
        queue({"a.py": OK.format(0.5)}, "missing.py")
    assert world.store.all() == [] and not world.calls()


def test_a_script_too_large_for_kaggle_goes_to_colab_without_stopping_the_queue(world, queue, capfd):
    big = f"X = {'x' * 1_100_000!r}\nprint('BIG', len(X))\n"
    code, out, err = queue({"a.py": OK.format(0.5), "big.py": big, "c.py": OK.format(0.7)})
    assert code == 0  # and no uncaught error cancelled the other jobs
    attempts = {a.label: a for a in world.store.all()}
    assert attempts["big.py"].service == "colab" and attempts["big.py"].launch == st.FINISHED
    assert sum(a.launch == st.FINISHED for a in attempts.values()) == 3
