import pytest

from gpux import backends
from gpux import store as st

EXIT_7 = "open('model.pt', 'w').write('weights'); print('SAVED'); raise SystemExit(7)"


def test_checkpoint_then_exit_7_comes_back_and_vm_stops(world):
    a = world.run("colab", EXIT_7)
    assert (a.submit, a.launch) == (st.ACCEPTED, st.FINISHED)
    assert a.result["exit_code"] == 7 and "SAVED" in world.logged
    assert (world.colab.folder(a) / "outputs" / "model.pt").read_text() == "weights"
    assert a.released and world.remote_state("colab") == {}


@pytest.mark.parametrize("mode", ["412", "400"])
def test_recognised_refusals_allow_fallback(world, mode):
    world.scenario(new=mode)
    a = world.run("colab")
    assert a.submit == st.REJECTED and a.may_retry and not world.calls("exec")


def test_capacity_error_is_unknown(world):
    world.scenario(new="503")
    a = world.run("colab")
    assert a.submit == st.UNKNOWN and not a.may_retry and not world.calls("exec")


def test_timeout_after_the_session_was_saved_is_recovered(world):
    world.scenario(new="timeout_but_saved")
    a = world.run("colab")
    assert a.launch == st.FINISHED and len(world.calls("new")) == 1


def test_unidentified_vm_is_shown_but_never_stopped(world):
    world.set_remote_state("colab", {"vm-mine": {}})
    world.scenario(new="timeout_allocated")
    a = world.run("colab")
    assert a.submit == st.UNKNOWN and a.endpoint == ""
    extra = world.colab.unexplained(a)
    assert len(extra) == 1 and extra != ["vm-mine"]
    proof = world.colab.release(a)
    assert not proof.ok and "cannot prove" in proof.reason
    assert not world.calls("stop") and len(world.remote_state("colab")) == 2


@pytest.mark.parametrize("mode", ["dropped_before_start", "hangs_before_start", "silent"])
def test_unconfirmed_launch_is_never_repeated(world, mode):
    world.scenario(exec=mode, ls_fails=True)
    a = world.run("colab")
    assert a.launch == st.LAUNCH_UNKNOWN and not a.may_retry
    assert len(world.remote_state("colab")) == 1, "it may be working, so leave the VM up"
    world.colab.check(a, world.said.append)
    assert len(world.calls("exec")) == 1 and not world.calls("stop")
    assert world.colab.release(a).ok and world.remote_state("colab") == {}


@pytest.mark.parametrize("mode", ["dropped_after_start", "dropped_but_ran"])
def test_result_survives_a_lost_connection(world, mode):
    world.scenario(exec=mode)
    a = world.run("colab", EXIT_7)
    assert a.launch == st.FINISHED and a.result["exit_code"] == 7
    assert len(world.calls("exec")) == 1 and a.released


def test_no_gpu_counts_as_not_started_and_stops_the_vm(world, tmp_path):
    (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 1\n")
    a = world.run("colab", "print('SHOULD NOT RUN')")
    assert a.may_retry and a.released and world.remote_state("colab") == {}


def test_release_leaves_other_vms_alone(world):
    world.set_remote_state("colab", {"vm-mine": {}})
    a = world.run("colab")
    assert a.released and list(world.remote_state("colab")) == ["vm-mine"]


def test_failed_stop_keeps_the_record(world):
    world.scenario(stop_fails=True)
    a = world.run("colab")
    assert a.launch == st.FINISHED and not a.released and a.release_error
    world.scenario(stop_fails=False)
    assert world.colab.release(a).ok


def test_release_refuses_another_account(world):
    world.scenario(stop_fails=True)
    a = world.run("colab")
    world.scenario(stop_fails=False, colab_user="else@example.com")
    before = len(world.calls("stop"))
    assert "different account" in world.colab.release(a).reason
    assert len(world.calls("stop")) == before


def test_empty_list_is_not_believed_when_signed_out(world):
    world.scenario(colab_signed_out=True)
    with pytest.raises(backends.ServiceProblem):
        world.colab.sessions()


@pytest.mark.parametrize("missing", ["colaboratory", "userinfo.email"])
def test_missing_permission_is_named(world, missing):
    world.scenario(scopes=[s for s in backends.COLAB_SCOPES if s != missing])
    assert world.colab.whoami()[1] == [missing]
    with pytest.raises(backends.ServiceProblem, match=missing.replace(".", r"\.")):
        world.colab.account()


def test_token_never_reaches_the_run_folder(world, tmp_path):
    world.run("colab", EXIT_7)
    assert "SECRET-TOKEN" in world.store.colab_config.read_text()
    for f in (tmp_path / "runs").rglob("*"):
        assert not f.is_file() or b"SECRET-TOKEN" not in f.read_bytes()
