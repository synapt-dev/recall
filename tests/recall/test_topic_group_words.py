"""A topic group is found by the words of its talks, not only by its tags."""

import json

import pytest

from synapt.recall.cli import _archive_and_build_locked
from synapt.recall.core import project_data_dir
from synapt.recall.sharded_db import ShardedRecallDB


@pytest.fixture
def build(tmp_path, monkeypatch):
    for name in ("SYNAPT_RECALL_ROOT", "GRIPSPACE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    # The title is made of words of the talks too, and which ones can change from run to run.
    monkeypatch.setattr("synapt.recall.clustering._extract_topic", lambda *args, **kwargs: "a title")
    project, talks = tmp_path / "project", tmp_path / "talks"
    project.mkdir()
    talks.mkdir()
    monkeypatch.chdir(project)

    def add_talk():
        n = len(list(talks.iterdir()))
        talk = f"0000000{n}-0000-4000-8000-000000000000"
        said = []
        for i in range(4):
            when = f"2026-01-0{n + 1}T00:0{i}:00.000Z"
            for role, text in (("user", f"the harbor lantern schedule broke again, see #4{i}"),
                               ("assistant", f"the harbor lantern schedule reads marigold tide tables, fixed #4{i}")):
                said.append({"type": role, "uuid": f"{role}{n}{i}", "sessionId": talk, "timestamp": when,
                             "message": {"role": role, "content": [{"type": "text", "text": text}]}})
        (talks / f"{talk}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in said), encoding="utf-8")

    def run(new_talk=True, incremental=True, **options):
        if new_talk:
            add_talk()
        _archive_and_build_locked(
            project, [talks], use_embeddings=False, incremental=incremental, chatgpt_archive=None, **options)

    run.project = project
    return run


def _groups(project, word=None):
    """(search text, tags) of every topic group, or the ids of the groups that *word* finds."""
    db = ShardedRecallDB.open(project_data_dir(project) / "index")
    try:
        if word:
            return [found for found, _ in db.cluster_fts_search(word)]
        groups = db.index_conn.execute(
            "SELECT topic, search_text, tags FROM clusters WHERE cluster_type = 'topic'").fetchall()
        assert groups and not any("tide" in topic + tags for topic, _, tags in groups)  # control: the text alone can have it
        return [(text, json.loads(tags)) for _, text, tags in groups]
    finally:
        db.close()


def test_a_word_of_the_talk_finds_the_group_after_a_build_and_after_the_next(build):
    for _ in range(2):
        build()
        groups = _groups(build.project)
        assert all(tags for _, tags in groups)  # control: the tag step ran
        assert _groups(build.project, "tide")
        assert _groups(build.project, "keyword")  # the tags are found too, as before


def test_a_build_that_skips_the_grouping_keeps_the_words_and_adds_no_tag_twice(build):
    build()
    before = _groups(build.project)
    for _ in range(2):
        build(skip_clustering=True)
    after = _groups(build.project)
    assert _groups(build.project, "tide")
    assert [len(text.split()) - len(tags) for text, tags in after] == [
        len(text.split()) - len(tags) for text, tags in before]
    assert all(text.endswith(" " + " ".join(tags)) for text, tags in after)


@pytest.mark.parametrize("remedy", [{}, {"new_talk": False, "incremental": False}], ids=["something new", "full"])
def test_a_store_that_lost_its_words_gets_them_back_with_the_next_grouping(build, remedy):
    build()
    db = ShardedRecallDB.open(project_data_dir(build.project) / "index")
    for group, tags in db.index_conn.execute("SELECT cluster_id, tags FROM clusters").fetchall():
        db.index_conn.execute("UPDATE clusters SET search_text = ? WHERE cluster_id = ?",
                              (" " + " ".join(json.loads(tags or "[]")), group))
    db.index_conn.commit()
    db.close()
    assert not _groups(build.project, "tide")  # control
    build(new_talk=False)  # nothing new: it stops early
    build(skip_clustering=True)
    assert not _groups(build.project, "tide")
    build(**remedy)
    assert _groups(build.project, "tide")
