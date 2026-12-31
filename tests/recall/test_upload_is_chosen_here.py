"""Transcripts are uploaded only where the person said so on this computer; a project's settings alone send nothing."""

import argparse
import json
from unittest.mock import Mock

import pytest

from synapt import allowed
from synapt.recall import archive, cli
from synapt.recall.core import project_data_dir

SETTINGS = {"sync": {"provider": "hf", "auto_sync": True, "repo_id": "some/set"}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    archive.save_sync_config(project, SETTINGS)
    sent, fetched = Mock(return_value=1), Mock(return_value=0)
    monkeypatch.setattr(archive, "upload_to_hf", sent)
    monkeypatch.setattr(archive, "download_from_hf", fetched)
    return argparse.Namespace(folder=project, sent=sent, fetched=fetched)


def note(folder):
    file = project_data_dir(folder) / archive.SYNC_REFUSED_FILE
    return file.read_text(encoding="utf-8") if file.exists() else ""


def test_settings_that_only_stand_in_the_project_send_nothing(project, capsys):
    cli._sync_after_rebuild(project.folder)
    project.sent.assert_not_called()
    said = capsys.readouterr().err
    assert "nobody chose that on this computer" in said and "setup --sync hf:some/set" in said
    assert note(project.folder).strip() in said  # session start prints it


@pytest.mark.parametrize("direction", ["push", "pull", None])
def test_the_command_without_a_repo_neither_sends_nor_fetches(project, direction, capsys):
    with pytest.raises(SystemExit) as end:
        cli.cmd_sync(argparse.Namespace(repo=None, direction=direction))
    assert end.value.code == 1 and "nobody chose that" in capsys.readouterr().err
    project.sent.assert_not_called()
    project.fetched.assert_not_called()


def test_a_repo_named_in_the_command_is_a_choice(project):
    cli.cmd_sync(argparse.Namespace(repo="my/own", direction="both"))
    assert project.sent.call_args.args[1] == project.fetched.call_args.args[1] == "my/own"


def test_what_was_chosen_is_sent_and_for_that_project_and_that_repo_only(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    archive.save_sync_config(other, SETTINGS)
    archive.agree_to_upload(project.folder, "some/set")
    cli._sync_after_rebuild(other)
    project.sent.assert_not_called()
    cli._sync_after_rebuild(project.folder)
    assert [call.args for call in project.sent.call_args_list] == [(project.folder, "some/set")]
    archive.save_sync_config(project.folder, {"sync": {**SETTINGS["sync"], "repo_id": "some/other"}})
    cli._sync_after_rebuild(project.folder)
    assert project.sent.call_count == 1


def test_a_second_project_keeps_the_choice_of_the_first(project, tmp_path):
    archive.agree_to_upload(project.folder, "some/set")
    archive.agree_to_upload(tmp_path, "a/b")
    archive.require_agreed_upload(project.folder, "some/set")
    archive.require_agreed_upload(tmp_path, "a/b")


@pytest.mark.parametrize("repo", [None, 7, ["some/set"], {"a": 1}, "a\nb; rm x `c` $(d)"])
def test_an_odd_name_is_refused_and_shown_as_one_plain_line(project, repo):
    with pytest.raises(archive.SyncRefused) as caught:
        archive.require_agreed_upload(project.folder, repo)
    assert not set("\n;`$(") & set(str(caught.value))


@pytest.mark.parametrize("text", ["", "[]", "{", "[" * 100_000, '{"x": 1}'],
                         ids=["empty", "list", "half", "deep", "other"])
def test_a_damaged_file_of_choices_allows_nothing_and_is_not_written_over(project, text):
    file = allowed.allowed_file()
    file.write_text(text, encoding="utf-8")
    with pytest.raises(archive.SyncRefused):
        archive.require_agreed_upload(project.folder, "some/set")
    if text == '{"x": 1}':
        archive.agree_to_upload(project.folder, "some/set")
        assert json.loads(file.read_text(encoding="utf-8"))["x"] == 1
        return
    with pytest.raises(allowed.NotAllowed, match="damaged"):
        archive.agree_to_upload(project.folder, "some/set")
    assert file.read_text(encoding="utf-8") == text


def test_a_token_in_the_project_is_not_used_and_that_is_said(project, monkeypatch, capsys):
    monkeypatch.undo()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.chdir(project.folder)
    (project.folder / ".env").write_text("HF_TOKEN=somebody-elses\n", encoding="utf-8")
    assert archive._get_hf_token() is None
    assert archive.upload_to_hf(project.folder, "some/set") == 0
    assert ".env is no longer used" in capsys.readouterr().err
    monkeypatch.setenv("HF_TOKEN", "mine")
    assert archive._get_hf_token() == "mine"
