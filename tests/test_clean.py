import pytest

from gpux import cli
from gpux import store as st


@pytest.fixture
def answer(monkeypatch):
    def _answer(text, before=lambda: None):
        def reply(prompt):
            before()
            return text

        monkeypatch.setattr("builtins.input", reply)

    return _answer


def test_nothing_to_clean(world, capsys):
    assert cli.main(["clean"]) == 0
    assert "nothing to clean" in capsys.readouterr().err


def test_lists_exact_resources_and_no_means_no(world, answer, capsys):
    a = world.run("kaggle")
    world.scenario(exec="dropped_before_start", ls_fails=True)
    b = world.run("colab")
    answer("")
    assert cli.main(["clean"]) == 1
    out = capsys.readouterr().out
    assert a.notebook in out and b.endpoint in out and "Nothing was removed" in out
    assert not world.calls("delete") and not world.calls("stop")


def test_removes_only_gpux_resources(world, answer, capsys):
    a = world.run("kaggle")
    world.scenario(exec="dropped_before_start", ls_fails=True)
    world.run("colab")
    books = world.remote_state("kaggle")
    books["student/gpux-unrelated-1"] = {"id": 9, "versions": [{"source": "mine", "polls": 0}]}
    world.set_remote_state("kaggle", books)
    world.set_remote_state("colab", {**world.remote_state("colab"), "vm-mine": {}})
    answer("y")
    assert cli.main(["clean"]) == 0
    assert list(world.remote_state("kaggle")) == ["student/gpux-unrelated-1"]
    assert list(world.remote_state("colab")) == ["vm-mine"]
    assert "gpux-unrelated-1" not in capsys.readouterr().out
    assert cli.main(["clean"]) == 0 and len(world.calls("delete")) == 1


def test_version_added_while_the_question_is_open(world, answer, capsys):
    a = world.run("kaggle")

    def edit():
        books = world.remote_state("kaggle")
        books[a.notebook]["versions"] *= 2
        world.set_remote_state("kaggle", books)

    answer("y", before=edit)
    assert cli.main(["clean"]) == 1
    assert "newer versions" in capsys.readouterr().out and not world.calls("delete")


def test_failed_removal_is_offered_again(world, capsys):
    world.run("kaggle")
    world.scenario(delete_fails=True)
    assert cli.main(["clean", "--yes"]) == 1
    world.scenario(delete_fails=False)
    assert cli.main(["clean", "--yes"]) == 0
    assert world.remote_state("kaggle") == {}


def test_notebook_deleted_on_website_stops_appearing(world, capsys):
    a = world.run("kaggle")
    world.set_remote_state("kaggle", {})
    assert cli.main(["clean"]) == 0
    first = capsys.readouterr()
    assert f"gone    Kaggle notebook {a.notebook}" in first.out
    assert "still on your accounts" not in first.err
    assert world.store.load(a.attempt_id).released
    assert cli.main(["clean"]) == 0
    assert "nothing to clean" in capsys.readouterr().err
    assert not world.calls("delete")


def test_forbidden_pull_keeps_notebook_found_on_a_later_page(world, capsys):
    a = world.run("kaggle")
    world.set_remote_state("kaggle", {"student/other": {"id": 9}, **world.remote_state("kaggle")})
    world.scenario(pull_forbidden=True, list_page_size=1)
    assert cli.main(["clean", "--yes"]) == 1
    assert f"keep    Kaggle notebook {a.notebook}" in capsys.readouterr().out
    assert len(world.calls("--mine")) == 2 and not world.calls("delete")
    assert not world.store.load(a.attempt_id).released


def test_forbidden_pull_with_unavailable_listing_keeps_record(world, capsys):
    a = world.run("kaggle")
    world.set_remote_state("kaggle", {})
    world.scenario(list_fails=True)
    assert cli.main(["clean", "--yes"]) == 1
    assert f"keep    Kaggle notebook {a.notebook}" in capsys.readouterr().out
    assert not world.store.load(a.attempt_id).released and not world.calls("delete")


def test_unidentified_vm_is_explained_not_stopped(world, capsys):
    world.scenario(new="timeout_allocated")
    world.run("colab")
    (vm,) = world.remote_state("colab")
    assert cli.main(["clean", "--yes"]) == 1
    out = capsys.readouterr().out
    assert "cannot prove ownership" in out and f"colab stop -s {vm}" in out
    assert not world.calls("stop")


def test_forget_drops_only_unconfirmed_records(world, capsys):
    good = world.run("kaggle")
    world.scenario(push="dropped_unsaved")
    lost = world.run("kaggle")
    assert cli.main(["clean", "run1", "--forget"]) == 0
    assert world.store.load(lost.attempt_id).released
    assert not world.store.load(good.attempt_id).released
    assert not world.calls("delete")


def test_a_live_run_is_left_alone(world, capsys):
    world.run("kaggle")
    with world.store.lock_run("run1"):
        assert cli.main(["clean", "--yes"]) == 1
    assert "using it" in capsys.readouterr().out and not world.calls("delete")


def test_reminder_until_clean(world, capsys):
    world.run("kaggle")
    cli.main(["quota"])
    assert "1 Kaggle notebook" in capsys.readouterr().err
    cli.main(["clean", "--yes"])
    capsys.readouterr()
    cli.main(["quota"])
    assert capsys.readouterr().err == ""


def test_no_reminder_about_a_run_in_progress(world, capsys):
    world.run("kaggle")
    with world.store.lock_run("run1"):
        cli.main(["quota"])
    assert capsys.readouterr().err == ""
