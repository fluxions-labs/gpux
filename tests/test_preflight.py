"""--pip, the import warning, and --local: mistakes caught cheaply."""

from pathlib import Path

import pytest

from gpux import cli, preflight, remote
from gpux import store as st


@pytest.mark.parametrize("text", ["timm", "timm==0.9", "pkg[extra]>=1,<2", "scikit-learn", "a.b_c", "x~=1.0"])
def test_requirements_that_pip_understands_are_accepted(text):
    assert preflight.requirement(text) == text


@pytest.mark.parametrize("text", ["--index-url x", "-e .", "git+https://x/y", "a b", "/tmp/x", "x @ file:///y", "-timm", ""])
def test_options_paths_and_urls_are_not_requirements(text):
    with pytest.raises(Exception):
        preflight.requirement(text)


def test_imports_and_what_is_unknown():
    source = "import os, torch\nfrom sklearn.model_selection import train_test_split\nimport timm\nimport cv2\nfrom . import x"
    assert preflight.imports(source) == {"os", "torch", "sklearn", "timm", "cv2"}
    assert preflight.unknown_imports(source, []) == ["timm"]
    assert preflight.unknown_imports(source, ["timm==0.9"]) == []
    assert preflight.unknown_imports("import yaml", ["PyYAML"]) == []
    assert preflight.unknown_imports("import yaml", []) == ["yaml"]


@pytest.fixture
def here(world, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_unknown_imports_warn_but_do_not_block(world, here, capfd):
    Path("t.py").write_text("try:\n    import nosuchmod_gpux\nexcept ImportError:\n    pass\nprint('ok')")
    assert cli.main(["t.py"]) == 0
    assert "imports nosuchmod_gpux, which may not be installed there. Add --pip nosuchmod_gpux" in capfd.readouterr().err
    assert cli.main(["t.py", "--pip", "nosuchmod_gpux"]) == 0
    assert "may not be installed" not in capfd.readouterr().err


def test_pip_runs_before_the_script_and_kaggle_gets_the_extra_time(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_FAKE_PIP", "ok")
    Path("t.py").write_text("print('HELLO')")
    assert cli.main(["t.py", "--pip", "timm", "--on", "kaggle", "--time-limit", "10m"]) == 0
    a = world.store.all()[0]
    assert a.pip == ["timm"] and a.launch == st.FINISHED
    push = world.calls("kernels", "push")[0]
    assert push[push.index("-t") + 1] == str(600 + 15 * 60 + remote.SETUP_LIMIT)
    log = (Path(a.run_dir) / "kaggle" / a.attempt_id / "log.txt").read_text()
    assert log.index("GPUX_SETUP") < log.index("Successfully installed") < log.index("GPUX_STARTED")
    assert "Successfully installed" in capfd.readouterr().out, "pip's output is shown"


def test_a_failed_install_is_reported_without_running_the_script(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_FAKE_PIP", "fail")
    Path("t.py").write_text("open('ran', 'w')")
    assert cli.main(["t.py", "--pip", "nosuchpkg", "--on", "kaggle"]) == 125
    a = world.store.all()[0]
    assert a.launch == st.SETUP_FAILED and a.settled and not a.unfinished and not a.may_retry
    err = capfd.readouterr().err
    assert "packages could not be installed (pip: ERROR: No matching distribution" in err
    assert "pip install nosuchpkg" in err
    log = (Path(a.run_dir) / "kaggle" / a.attempt_id / "log.txt").read_text()
    assert "GPUX_STARTED" not in log and not (Path(a.run_dir) / "kaggle" / a.attempt_id / "outputs" / "ran").exists()


def test_a_failed_install_in_a_race_frees_the_service_and_fills_the_table(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_FAKE_PIP", "fail")
    Path("t.py").write_text("print('x')")
    assert cli.main(["race", "t.py", "lr=1,2,3", "--pip", "nosuchpkg"]) == 1
    attempts = world.store.all()
    assert len(attempts) == 3 and all(a.launch == st.SETUP_FAILED for a in attempts)
    out = capfd.readouterr().out
    assert out.count("packages could not be installed") == 3 and "*" not in out


def test_colab_waits_through_a_slow_install(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_FAKE_PIP", "slow:5")  # longer than GPUX_LAUNCH_WAIT=3
    Path("t.py").write_text("print('HELLO')")
    assert cli.main(["t.py", "--pip", "timm", "--on", "colab"]) == 0
    a = world.store.all()[0]
    assert a.launch == st.FINISHED and a.released
    assert "Collecting part 4" in capfd.readouterr().out


@pytest.mark.parametrize("module, package", [("nosuch_mod", "nosuch_mod"), ("cv2", "opencv-python")])
def test_a_missing_module_names_the_pip_to_add(world, here, capfd, module, package):
    Path("t.py").write_text(f"import {module}")
    assert cli.main(["t.py", "--on", "kaggle"]) == 1
    assert f"add --pip {package}" in capfd.readouterr().err


def test_resume_keeps_the_original_pip_and_adds_more(world, here, monkeypatch):
    monkeypatch.setenv("GPUX_FAKE_PIP", "ok")
    Path("t.py").write_text("print('x')")
    assert cli.main(["t.py", "--pip", "timm"]) == 0
    assert cli.main(["resume", world.store.all()[0].run_id, "--pip", "einops"]) == 0
    assert world.store.all()[-1].pip == ["timm", "einops"]


def test_local_runs_here_and_touches_nothing(world, here, monkeypatch, capfd):
    state = here / "never"
    monkeypatch.setenv("GPUX_STATE_DIR", str(state))
    Path("t.py").write_text("import sys\nopen('out.txt', 'w').write('x')\nprint('LOCAL')\nsys.exit(7)")
    assert cli.main(["t.py", "--local", "--", "--lr", "1"]) == 7
    out, err = capfd.readouterr()
    assert "LOCAL" in out and "GPUX_" not in out
    assert "exited with code 7" in err and "it wrote 1 file" in err
    assert not state.exists() and not world.calls() and not Path("runs").exists()


def test_local_stops_at_its_own_limit_and_says_so(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_STATE_DIR", str(here / "never"))
    Path("t.py").write_text("import time\nprint('tick')\ntime.sleep(30)")
    assert cli.main(["t.py", "--local", "--time-limit", "2s"]) == 0
    err = capfd.readouterr().err
    assert "stopped after 2s on purpose" in err and "not a failure" in err


def test_local_notes_a_missing_module(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_STATE_DIR", str(here / "never"))
    Path("t.py").write_text("import nosuch_mod")
    assert cli.main(["t.py", "--local"]) == 1
    assert "this was your computer, not a GPU" in capfd.readouterr().err


def test_local_takes_one_script(world, here):
    Path("a.py").write_text("")
    Path("b.py").write_text("")
    with pytest.raises(SystemExit):
        cli.main(["a.py", "b.py", "--local"])


def test_a_child_that_pip_leaves_behind_does_not_hold_setup_open(world, here, monkeypatch):
    monkeypatch.setenv("GPUX_FAKE_PIP", "hang-child:30")  # pip exits at once; its child keeps the pipe
    monkeypatch.setenv("GPUX_SETUP_LIMIT", "20")
    Path("t.py").write_text("print('HELLO')")
    import time
    start = time.monotonic()
    assert cli.main(["t.py", "--pip", "timm", "--on", "kaggle"]) == 0
    assert time.monotonic() - start < 15, "setup must end a moment after pip does, not when its child does"
    assert world.store.all()[0].launch == st.FINISHED


def test_a_pip_that_never_ends_is_killed_at_the_deadline(world, here, monkeypatch):
    monkeypatch.setenv("GPUX_FAKE_PIP", "slow:60")
    monkeypatch.setenv("GPUX_SETUP_LIMIT", "2")
    Path("t.py").write_text("print('HELLO')")
    assert cli.main(["t.py", "--pip", "timm", "--on", "kaggle"]) == 125
    a = world.store.all()[0]
    assert a.launch == st.SETUP_FAILED and "did not finish within 2 seconds" in a.detail


def test_local_has_no_upload_limit(world, here, monkeypatch, capfd):
    monkeypatch.setenv("GPUX_STATE_DIR", str(here / "never"))
    Path("t.py").write_text(f"X = {'x' * 1_200_000!r}\nprint('BIG', len(X))")
    assert cli.main(["t.py", "--local"]) == 0
    assert "BIG 1200000" in capfd.readouterr().out
