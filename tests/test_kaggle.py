import json

import pytest

from gpux import backends
from gpux import store as st

EXIT_7 = "open('model.pt', 'w').write('weights'); print('SAVED'); raise SystemExit(7)"


def test_checkpoint_then_exit_7_comes_back(world):
    a = world.run("kaggle", EXIT_7)
    assert (a.submit, a.launch) == (st.ACCEPTED, st.FINISHED)
    assert a.result["exit_code"] == 7
    folder = world.kaggle.folder(a)
    assert (folder / "outputs" / "model.pt").read_text() == "weights"
    assert world.logged == ["SAVED"]
    assert "NbConvertApp" not in (folder / "log.txt").read_text()
    assert a.version == 1 and a.notebook_id == 1000


@pytest.mark.parametrize("mode", ["invalid", "400", "401", "403", "429"])
def test_recognised_refusals_allow_fallback(world, mode):
    world.scenario(push=mode)
    a = world.run("kaggle")
    assert a.submit == st.REJECTED and a.may_retry and world.remote_state("kaggle") == {}


@pytest.mark.parametrize("mode", ["500", "503", "generic_error_unsaved", "dropped_unsaved", "interrupted"])
def test_everything_else_stays_unknown(world, mode):
    world.scenario(push=mode)
    a = world.run("kaggle")
    assert a.submit == st.UNKNOWN and not a.may_retry
    assert len(world.calls("push")) == 1


@pytest.mark.parametrize("mode", ["dropped_saved", "generic_error_saved"])
def test_saved_but_reply_lost_is_found_again_with_one_push(world, mode):
    world.scenario(push=mode)
    a = world.run("kaggle")
    assert len(world.calls("push")) == 1
    assert (a.submit, a.launch, a.version) == (st.ACCEPTED, st.FINISHED, 1)


def test_lost_reply_with_a_second_version_is_not_accepted(world):
    world.scenario(push="dropped_saved_twice")
    a = world.run("kaggle")
    assert a.submit == st.UNKNOWN and not a.may_retry
    assert not world.calls("output")


def test_check_finds_a_late_push_without_submitting(world):
    world.scenario(push="dropped_unsaved")
    a, payload = world.attempt("kaggle")
    world.kaggle.run(a, payload, world.said.append, world.logged.append)
    assert a.submit == st.UNKNOWN
    world.scenario(push="ok")
    world.set_remote_state("kaggle", {a.notebook: {"id": 5, "versions": [{"source": payload, "polls": 0}]}})
    world.scenario(running_polls=99)
    world.kaggle.check(a, world.said.append)
    assert a.submit == st.ACCEPTED and a.notebook_id == 5
    assert len(world.calls("push")) == 1


def test_follower_exit_while_running_is_not_the_end(world):
    world.scenario(follower_quits=2, queued_polls=2, running_polls=6)
    a = world.run("kaggle", "for i in range(6): print('line', i)")
    assert a.launch == st.FINISHED
    assert [l for l in world.logged if l] == [f"line {i}" for i in range(6)]


def test_queue_limit_leaves_it_pending(world):
    world.scenario(queued_polls=10_000)
    a = world.run("kaggle", queue_limit=1)
    assert (a.submit, a.launch) == (st.ACCEPTED, st.QUEUED)
    assert not a.may_retry and not a.settled and "queued" in a.detail
    world.scenario(queued_polls=0, running_polls=0)
    world.kaggle.check(a, world.said.append)
    assert a.launch == st.FINISHED and len(world.calls("push")) == 1


def test_missing_report_is_not_called_success(world):
    world.scenario(no_result=True)
    a = world.run("kaggle")
    assert a.launch == st.LOST and "could not be recovered" in a.detail


def test_download_trouble_can_be_retried_later(world):
    world.scenario(output_fails=True)
    a = world.run("kaggle")
    assert a.launch != st.LOST and not a.settled
    world.scenario(output_fails=False)
    world.kaggle.check(a, world.said.append)
    assert a.launch == st.FINISHED


def test_no_gpu_counts_as_not_started(world, tmp_path):
    (tmp_path / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 1\n")
    a = world.run("kaggle", "print('SHOULD NOT RUN')")
    assert a.launch == st.NOT_STARTED and a.may_retry and world.logged == []


# ---- cleanup ----


def finished(world):
    a = world.run("kaggle")
    assert a.launch == st.FINISHED
    return a, world.remote_state("kaggle")


def refuses(world, a, words):
    proof = world.kaggle.release(a)
    assert not proof.ok and not proof.gone and words in proof.reason
    assert not world.calls("delete")
    assert not a.released and a.may_hold_resource and a.release_error


def test_release_deletes_only_its_own_notebook(world):
    a, data = finished(world)
    data["student/gpux-unrelated"] = {"id": 9, "versions": [{"source": "mine", "polls": 0}]}
    world.set_remote_state("kaggle", data)
    assert world.kaggle.release(a).ok and a.released
    assert list(world.remote_state("kaggle")) == ["student/gpux-unrelated"]


def test_release_refuses_an_identical_second_version(world):
    a, data = finished(world)
    data[a.notebook]["versions"] *= 2
    world.set_remote_state("kaggle", data)
    refuses(world, a, "newer versions")


def test_release_refuses_edited_source(world):
    a, data = finished(world)
    data[a.notebook]["versions"][0]["source"] += "\nprint('my edit')"
    world.set_remote_state("kaggle", data)
    refuses(world, a, "source")


def test_release_refuses_another_notebook_id(world):
    a, data = finished(world)
    data[a.notebook]["id"] = 77
    world.set_remote_state("kaggle", data)
    refuses(world, a, "ID")


def test_release_refuses_another_account(world):
    a, _ = finished(world)
    world.scenario(kaggle_user="someone-else")
    refuses(world, a, "different account")


def test_release_refuses_what_kaggle_never_confirmed(world):
    world.scenario(push="dropped_unsaved")
    refuses(world, world.run("kaggle"), "cannot prove")


def test_failed_deletion_keeps_the_record_for_another_try(world):
    a, _ = finished(world)
    world.scenario(delete_fails=True)
    assert not world.kaggle.release(a).ok
    assert world.store.load(a.attempt_id).may_hold_resource
    world.scenario(delete_fails=False)
    assert world.kaggle.release(a).ok


def test_signed_out_is_reported(world):
    world.scenario(kaggle_signed_out=True)
    with pytest.raises(backends.ServiceProblem, match="not signed in"):
        world.kaggle.account()
