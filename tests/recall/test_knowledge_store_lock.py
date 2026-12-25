"""A fact saved while knowledge.jsonl is being rewritten is not lost, and no rewrite waits on itself.

Each lost-fact row stops a rewrite after its last read and before its replace, and there a real second process saves
a fact. The save must wait for the rewrite, then land in the new file.
"""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from synapt.recall import _filelock
from synapt.recall import archive as A
from synapt.recall import journal as J
from synapt.recall import knowledge as K
from synapt.recall.archive import export_recall_archive, import_recall_archive
from synapt.recall.core import project_index_dir

SRC = str(Path(K.__file__).resolve().parents[2])
HOLD = 1.5  # seconds the rewrite stays stopped; a save that does not wait ends well inside it
SAVE = (
    "import sys; from pathlib import Path; from synapt.recall import knowledge as K; "
    "K.append_node(K.KnowledgeNode.create(content='a fact saved late ' + sys.argv[2], category='fact', "
    "node_id=sys.argv[2]), Path(sys.argv[1]))"
)


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = SRC + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _save(path, nid):
    return subprocess.Popen([sys.executable, "-c", SAVE, str(path), nid], env=_env())


def node(text, nid, **kw):
    n = K.KnowledgeNode.create(content=text, category="fact", node_id=nid)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def ids(path):
    return sorted(json.loads(line)["id"] for line in path.read_bytes().splitlines() if line.strip())


class _StopPoint:
    """Wraps *name* of *module*: the first call starts a save of "late" and holds the rewrite HOLD seconds."""

    def __init__(self, monkeypatch, module, name, path, when=lambda *a: True):
        self.path, self.save, self.ended_in_hold = path, None, None
        real = getattr(module, name)

        def stop(*a, **kw):
            if self.save is None and when(*a):
                self.save = _save(self.path, "late")
                try:
                    self.save.wait(timeout=HOLD)
                    self.ended_in_hold = True
                except subprocess.TimeoutExpired:
                    self.ended_in_hold = False
            return real(*a, **kw)

        monkeypatch.setattr(module, name, stop)

    def finish(self):
        assert self.save is not None, "the stop point was never reached"
        assert self.save.wait(timeout=30) == 0


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    from synapt.recall import embeddings

    monkeypatch.setattr(embeddings, "get_embedding_provider", lambda *a, **kw: None)


def _with_duplicates(root):
    kn = K._knowledge_path(root)
    kn.parent.mkdir(parents=True, exist_ok=True)
    old = node("the build cache lives in the home folder of the box", "k1")
    K.append_node(old, kn)
    old.confidence = 0.9
    K.append_node(old, kn)  # a second record of k1: compact has one to remove
    # The same words as k1 (only case and a full stop differ), so the dedup pass merges the two.
    K.append_node(node("the build cache lives in the home folder of the Box.", "k2"), kn)
    return kn


def test_a_fact_saved_while_compact_rewrites_is_kept(tmp_path, monkeypatch):
    kn = _with_duplicates(tmp_path)
    stop = _StopPoint(monkeypatch, K, "_write_kept", kn)
    assert K.compact_knowledge(kn) == 1
    stop.finish()
    assert "late" in ids(kn), "a save that landed during compact is gone"
    assert stop.ended_in_hold is False, "the save did not wait for compact"


def test_a_fact_saved_while_dedup_rewrites_is_kept(tmp_path, monkeypatch):
    kn = _with_duplicates(tmp_path)
    stop = _StopPoint(monkeypatch, K, "_write_kept", kn)
    assert K.dedup_knowledge_nodes(project_dir=tmp_path) == 1
    stop.finish()
    assert "late" in ids(kn), "a save that landed during the dedup rewrite is gone"
    assert stop.ended_in_hold is False, "the save did not wait for the dedup rewrite"


def _stores(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, nids in ((a, ("a1", "a2")), (b, ("b1",))):
        root.mkdir()
        for i in nids:
            K.save_knowledge_node(node(f"fact {i} text", i), K._knowledge_path(root), project_index_dir(root))
    return a, b


def test_a_fact_saved_while_a_merge_rewrites_is_kept(tmp_path, monkeypatch):
    a, b = _stores(tmp_path)
    out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
    kn = K._knowledge_path(b)
    # _replace_store, not the rename inside it: where the store is rewritten in place there is no rename.
    stop = _StopPoint(monkeypatch, K, "_replace_store", kn, when=lambda f, p, *r: Path(p).name == "knowledge.jsonl")
    import_recall_archive(b, out, mode="merge")
    stop.finish()
    assert ids(kn) == ["a1", "a2", "b1", "late"], "a save that landed during the merge's rewrite is gone"
    assert stop.ended_in_hold is False, "the save did not wait for the merge"


PROBE = (
    "import fcntl, sys\n"
    "f = open(sys.argv[1], 'rb')\n"
    "try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print('free')\n"
    "except OSError: print('busy')\n"
)


@pytest.mark.skipif(os.name == "nt" or not J._RENAME_OVER_OPEN,
                    reason="the store is rewritten in place under the lock (Windows); there is no rename to stop at")
@pytest.mark.parametrize("rewrite", ["compact", "dedup", "merge"])
def test_the_save_lock_is_held_at_the_replace(tmp_path, monkeypatch, rewrite):
    """Read from another process at the replace itself, so a lock let go a moment early is seen, not raced."""
    if rewrite == "merge":
        a, b = _stores(tmp_path)
        out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
        kn = K._knowledge_path(b)
    else:
        kn = _with_duplicates(tmp_path)
    seen, real = [], A._replace_text

    def at_replace(p, *r):
        if Path(p).name == "knowledge.jsonl":
            seen.append(subprocess.run([sys.executable, "-c", PROBE, str(kn)], capture_output=True, text=True,
                                       timeout=30).stdout.strip())
        return real(p, *r)

    monkeypatch.setattr(A, "_replace_text", at_replace)
    if rewrite == "compact":
        K.compact_knowledge(kn)
    elif rewrite == "dedup":
        K.dedup_knowledge_nodes(project_dir=tmp_path)
    else:
        import_recall_archive(b, out, mode="merge")
    assert seen == ["busy"]


TIDY = (
    "import sys; from pathlib import Path; from synapt.recall import knowledge as K\n"
    "for _ in range(15): K.compact_knowledge(Path(sys.argv[1]))\n"
)
SAVES = (
    "import sys; from pathlib import Path; from synapt.recall import knowledge as K\n"
    "kn = Path(sys.argv[1])\n"
    "for i in range(30):\n"
    "    n = K.KnowledgeNode.create(content='saved %d' % i, category='fact', node_id='s%d' % i)\n"
    "    K.append_node(n, kn); n.confidence = 0.9; K.append_node(n, kn)\n"
)


def test_two_tidies_and_a_writer_at_once_lose_nothing(tmp_path):
    kn = _with_duplicates(tmp_path)
    procs = [subprocess.Popen([sys.executable, "-c", s, str(kn)], env=_env()) for s in (TIDY, TIDY, SAVES)]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0]
    K.compact_knowledge(kn)
    assert ids(kn) == sorted(["k1", "k2"] + [f"s{i}" for i in range(30)])


EVERY = (
    "import sys; from pathlib import Path\n"
    "from synapt.recall import embeddings; embeddings.get_embedding_provider = lambda *a, **k: None\n"
    "from synapt.recall import knowledge as K\n"
    "from synapt.recall.archive import export_recall_archive, import_recall_archive\n"
    "a, b = Path(sys.argv[1]), Path(sys.argv[2]); kn = K._knowledge_path(b)\n"
    "n = K.KnowledgeNode.create(content='the build cache lives in the home folder', category='fact', node_id='k1')\n"
    "K.append_node(n, kn); K.append_node(n, kn)\n"
    "K.append_node(K.KnowledgeNode.create(content='the build cache lives in the home folder now', category='fact',"
    " node_id='k2'), kn)\n"
    "K.compact_knowledge(kn); K.dedup_knowledge_nodes(project_dir=b)\n"
    "K.batch_update_nodes({'k2': {'confidence': 0.8}}, kn)\n"
    "out, _ = export_recall_archive(a, Path(sys.argv[3]))\n"
    "import_recall_archive(b, out, mode='merge')\n"
    "print('end')\n"
)


def test_every_rewrite_and_save_in_one_process_ends(tmp_path):
    """A rewrite that took the save lock twice, or saved while holding it, would wait on itself forever."""
    a, b = _stores(tmp_path)
    run = subprocess.run([sys.executable, "-c", EVERY, str(a), str(b), str(tmp_path / "x.synapt-archive")],
                         env=_env(), capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().endswith("end")


@pytest.mark.skipif(os.name == "nt" or not J._RENAME_OVER_OPEN or os.geteuid() == 0,
                    reason="a mode that root reads past, or a store rewritten in place, which needs write access")
@pytest.mark.parametrize("rewrite", ["nothing to compact", "compact", "dedup", "merge"])
def test_a_store_the_user_may_not_write_is_still_read_and_replaced(tmp_path, rewrite):
    """The lock is taken on a handle that only reads: a file at 0444 in a folder the user writes is tidied as before."""
    if rewrite == "merge":
        a, b = _stores(tmp_path)
        out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
        kn = K._knowledge_path(b)
    elif rewrite == "nothing to compact":
        kn = K._knowledge_path(tmp_path)
        kn.parent.mkdir(parents=True)
        K.append_node(node("one fact", "k1"), kn)
    else:
        kn = _with_duplicates(tmp_path)
    os.chmod(kn, 0o444)
    try:
        if rewrite == "merge":
            import_recall_archive(b, out, mode="merge")
            assert ids(kn) == ["a1", "a2", "b1"]
        elif rewrite == "dedup":
            assert K.dedup_knowledge_nodes(project_dir=tmp_path) == 1
        else:
            assert K.compact_knowledge(kn) == (0 if rewrite == "nothing to compact" else 1)
        assert os.stat(kn).st_mode & 0o777 == 0o444, "the rewrite opened the file the user closed"
        assert not list(kn.parent.glob("*.tmp"))
    finally:
        os.chmod(kn, 0o644)


@pytest.mark.parametrize("rewrite", ["compact", "dedup", "merge"])
def test_a_store_on_a_lock_that_needs_a_writing_handle_is_tidied(tmp_path, monkeypatch, rewrite):
    """On NFS, Linux turns a flock into a byte-range lock, and an exclusive one on a handle that only reads is EBADF."""
    real = _filelock.lock_exclusive

    def nfs_lock(f):
        if not f.writable():
            raise OSError(errno.EBADF, "Bad file descriptor")
        return real(f)

    if rewrite == "merge":
        a, b = _stores(tmp_path)
        out, _ = export_recall_archive(a, tmp_path / "a.synapt-archive")
        kn = K._knowledge_path(b)
    else:
        kn = _with_duplicates(tmp_path)
    monkeypatch.setattr(_filelock, "lock_exclusive", nfs_lock)
    if rewrite == "merge":
        import_recall_archive(b, out, mode="merge")
        assert ids(kn) == ["a1", "a2", "b1"]
    elif rewrite == "dedup":
        assert K.dedup_knowledge_nodes(project_dir=tmp_path) == 1
    else:
        assert K.compact_knowledge(kn) == 1


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="a mode that root writes past, or that Windows has not")
def test_a_new_store_in_a_folder_the_user_may_not_write_raises(tmp_path):
    kn = tmp_path / "knowledge.jsonl"
    os.chmod(tmp_path, 0o555)
    try:
        with pytest.raises(PermissionError):
            with K._store_locked(kn, create=True):
                pass
        assert not kn.exists()
    finally:
        os.chmod(tmp_path, 0o755)
