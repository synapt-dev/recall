"""A read never marks a message as read without showing it or saying so."""

import re
import threading

import pytest

from synapt.recall import channel as ch
from synapt.recall.channel import (
    channel_directive, channel_has_unread, channel_join, channel_mute, channel_post,
    channel_read, channel_unread, channel_unread_read, check_directives)


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SYNAPT_AGENT_ID", "reader")
    channel_join("dev", agent_name="reader", project_dir=tmp_path)
    channel_unread_read(agent_name="reader", project_dir=tmp_path)
    return tmp_path


def post(root, count, who="writer", start=0):
    ids = []
    for n in range(start, start + count):
        out = channel_post("dev", f"note-{n:02d}", agent_name=who, project_dir=root)
        ids.append(re.search(r"\[id=(m_\w+)\]", out).group(1))
    return ids


def left(root):
    return channel_unread(agent_name="reader", project_dir=root)["dev"]


def read(root, **kw):
    return channel_read("dev", agent_name="reader", project_dir=root, **kw)


def catch_up(root, **kw):
    return channel_unread_read(agent_name="reader", project_dir=root, **kw)


@pytest.mark.parametrize("count", [20, 21, 50])
def test_unread_shows_or_tells(room, count):
    ids = post(room, count)
    out = catch_up(room)
    lines = out.replace(f"The oldest is {ids[0]}", "")
    missing = [i for i in ids if i not in lines]
    assert len(missing) == count - 20
    assert (f"{len(missing)} older unread in #dev not shown" in out) == bool(missing)
    assert left(room) == 0


def test_the_notice_leads_to_every_message(room):
    ids = post(room, 30)
    post(room, 3, who="noisy", start=30)
    channel_join("dev", agent_name="late", project_dir=room)
    ids += post(room, 20, start=33)
    out = catch_up(room)
    limit = int(re.search(r"limit=(\d+)", out).group(1))
    again = read(room, limit=limit)
    assert all(i in again for i in ids)


def test_the_count_leaves_out_joins_and_muted(room):
    channel_mute("noisy", channel="dev", agent_name="reader", project_dir=room)
    post(room, 5)
    post(room, 7, who="noisy", start=5)
    for n in range(4):
        channel_join("dev", agent_name=f"guest-{n}", project_dir=room)
    post(room, 20, start=12)
    assert "5 older unread in #dev" in catch_up(room)


def test_only_joins_and_muted_left_out_says_nothing(room):
    channel_mute("noisy", channel="dev", agent_name="reader", project_dir=room)
    post(room, 3, who="noisy")
    channel_join("dev", agent_name="guest", project_dir=room)
    post(room, 20, start=3)
    assert "older unread" not in catch_up(room)


@pytest.mark.parametrize("kw", [{"limit": 1}, {"msg_type": "directive"}, {"limit": 4}])
def test_a_plain_read_that_hides_one_keeps_the_mark(room, kw):
    post(room, 5)
    read(room, **kw)
    assert left(room) == 5
    assert channel_has_unread(agent_name="reader", project_dir=room)["dev"] is True


def test_a_since_that_hides_one_keeps_the_mark(room):
    post(room, 2)
    cut = ch._now_iso()
    post(room, 1, start=2)
    read(room, since=cut)
    assert left(room) == 3


def test_a_plain_read_that_shows_all_moves_the_mark(room):
    post(room, 5)
    read(room, limit=5)
    assert left(room) == 0
    assert channel_has_unread(agent_name="reader", project_dir=room)["dev"] is False


def test_old_read_messages_do_not_hold_the_mark(room):
    post(room, 30)
    catch_up(room)
    post(room, 2, start=30)
    read(room, limit=2)
    assert left(room) == 0


def test_a_hidden_join_or_muted_post_does_not_hold_the_mark(room):
    channel_mute("noisy", channel="dev", agent_name="reader", project_dir=room)
    post(room, 1, who="noisy")
    channel_join("dev", agent_name="guest", project_dir=room)
    post(room, 1, start=1)
    read(room, limit=1)
    assert left(room) == 0


def test_a_post_landing_during_the_read_stays_unread(room, monkeypatch):
    post(room, 3)
    real = ch._read_messages

    def slow(path, since=None):
        log = real(path, since=since)
        monkeypatch.setattr(ch, "_read_messages", real)
        post(room, 1, start=3)
        return log

    monkeypatch.setattr(ch, "_read_messages", slow)
    assert "note-03" not in read(room)
    assert left(room) == 1
    assert channel_has_unread(agent_name="reader", project_dir=room)["dev"] is True


def test_a_slow_reader_does_not_move_the_mark_back(room, monkeypatch):
    """Two readers of one identity: the slow one read first and marks last."""
    post(room, 3)
    real = ch._read_messages

    def slow(path, since=None):
        log = real(path, since=since)
        monkeypatch.setattr(ch, "_read_messages", real)
        post(room, 2, start=3)
        assert "note-04" in read(room)
        return log

    monkeypatch.setattr(ch, "_read_messages", slow)
    read(room)
    assert left(room) == 0


def test_two_readers_and_a_writer_lose_nothing(room):
    ids, seen, errors = [], [], []
    done = threading.Event()

    def writer():
        try:
            for n in range(60):
                ids.extend(post(room, 1, start=n))
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    def reader():
        try:
            while not done.is_set():
                seen.append(catch_up(room, limit=1000))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=t) for t in (writer, reader, reader)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    seen.append(catch_up(room, limit=1000))
    assert not errors
    assert [i for i in ids if i not in "".join(seen)] == []
    assert left(room) == 0


def test_a_post_dated_ahead_does_not_hide_later_ones(room):
    ahead = ch.ChannelMessage(
        timestamp="2999-01-01T00:00:00.000000Z", from_agent="writer",
        channel="dev", type="message", body="from the future")
    ch._append_message(ahead, room)
    read(room)
    ids = post(room, 1)
    assert ids[0] in catch_up(room)


def test_the_notice_names_the_oldest_since_a_later_post_pushes_it_out(room):
    ids = post(room, 30)
    out = catch_up(room)
    limit = int(re.search(r"limit=(\d+)", out).group(1))
    assert f"The oldest is {ids[0]};" in out
    post(room, 4, start=30)
    assert ids[0] not in read(room, limit=limit)
    assert ids[0] in read(room, limit=limit + 4)


def _ask(root, kind):
    """One message that check_directives brings to the reader."""
    if kind == "directive":
        channel_directive("dev", "please look", to="reader", agent_name="writer", project_dir=root)
    elif kind == "mention":
        channel_post("dev", "@reader please look", agent_name="writer", project_dir=root)
    else:
        channel_post("dev", "please look", agent_name="writer", project_dir=root, msg_type="intent")


def _brought(root, who="reader"):
    return "please look" in check_directives(agent_name=who, project_dir=root)


KINDS = pytest.mark.parametrize("kind", ["directive", "mention", "intent"])


@KINDS
def test_what_a_read_showed_is_not_brought_again_though_the_mark_stays(room, kind):
    post(room, 6)
    _ask(room, kind)
    assert _brought(room)
    assert "please look" in read(room, limit=5)
    assert left(room) >= 7
    assert not _brought(room) and not _brought(room)


@KINDS
def test_what_a_read_hid_is_still_brought(room, kind):
    _ask(room, kind)
    post(room, 6)
    assert "please look" not in read(room, limit=5)
    assert _brought(room)


def test_a_message_listed_by_its_length_alone_is_still_brought(room):
    post(room, 1)
    _ask(room, "mention")
    post(room, 1, start=1)
    out = read(room, limit=2, max_read_chars=8)
    assert "please look" not in out and "chars, not shown" in out
    assert _brought(room)


def test_one_reader_does_not_silence_another(room):
    channel_join("dev", agent_name="second", project_dir=room)
    channel_unread_read(agent_name="second", project_dir=room)
    post(room, 6)
    channel_post("dev", "@reader @second please look", agent_name="writer", project_dir=room)
    read(room, limit=5)
    assert not _brought(room) and _brought(room, "second")


def test_the_record_goes_when_the_mark_moves(room):
    post(room, 6)
    _ask(room, "mention")
    read(room, limit=5)

    def rows():
        conn = ch._open_db(room)
        try:
            return conn.execute("SELECT COUNT(*) FROM shown_unread").fetchone()[0]
        finally:
            conn.close()

    assert rows() == 1
    read(room, limit=20)
    assert left(room) == 0 and rows() == 0
    _ask(room, "mention")
    assert _brought(room)
