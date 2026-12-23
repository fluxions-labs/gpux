import sys

import pytest

from gpux import cli
from gpux import store as st


def test_ready(world, capsys):
    assert cli.main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "Ready: Colab and Kaggle" in out
    assert "GPU access is not verified" in out  # quota alone proves sign-in only
    assert "student@example.com" not in out


def test_missing_permission_is_explained(world, capsys):
    world.scenario(scopes=["userinfo.email"])
    assert cli.main(["setup"]) == 0
    out = capsys.readouterr().out
    assert "permissions are missing: colaboratory" in out and "Ready: Kaggle." in out


def test_nothing_ready(world, capsys):
    world.scenario(colab_signed_out=True, kaggle_signed_out=True)
    assert cli.main(["setup"]) == 1


def test_not_installed(world, capsys, tmp_path):
    (tmp_path / "bin" / "colab").unlink()
    cli.main(["setup"])
    assert "pipx install google-colab-cli" in capsys.readouterr().out


def test_gpu_refusal_gives_the_phone_fix(world, capsys, tmp_path):
    (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 1\n")
    assert world.run("kaggle").launch == st.NOT_STARTED
    cli.main(["setup"])
    assert "phone-verified" in capsys.readouterr().out


def test_gpu_success_is_remembered(world, capsys):
    world.run("kaggle")
    cli.main(["setup"])
    assert "GPU access works" in capsys.readouterr().out


def test_quota(world, capsys):
    assert cli.main(["quota"]) == 0
    out = capsys.readouterr().out
    assert "29.5 of 30 GPU hours" in out and "799 compute units" in out


@pytest.fixture
def no_colab(world, tmp_path, monkeypatch):
    """A terminal, no Colab tool, and a pipx that would install one."""
    tools = tmp_path / "bin"
    (tools / "colab").rename(tmp_path / "colab")
    (tools / "pipx").write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/pipx.log"\ncp "{tmp_path}/colab" "{tools}/colab"\n')
    (tools / "pipx").chmod(0o755)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    return tmp_path


def test_setup_installs_a_missing_tool_when_told_to(no_colab, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert cli.main(["setup"]) == 0
    assert (no_colab / "pipx.log").read_text().startswith("install google-colab-cli")
    assert "Ready: Colab and Kaggle" in capsys.readouterr().out


def test_setup_installs_nothing_without_a_yes(no_colab, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert cli.main(["setup"]) == 0
    assert not (no_colab / "pipx.log").exists()
    assert "Ready: Kaggle." in capsys.readouterr().out


def test_a_failed_install_leaves_the_other_service_usable(no_colab, monkeypatch, capsys):
    (no_colab / "bin" / "pipx").write_text("#!/bin/sh\nexit 1\n")
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert cli.main(["setup"]) == 0
    assert "Ready: Kaggle." in capsys.readouterr().out


def test_setup_without_pipx_says_where_to_get_it(no_colab, monkeypatch, capsys):
    (no_colab / "bin" / "pipx").unlink()
    monkeypatch.setattr("builtins.input", lambda _: "")
    cli.main(["setup"])
    assert "https://pipx.pypa.io" in capsys.readouterr().out
