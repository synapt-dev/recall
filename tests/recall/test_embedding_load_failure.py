"""A failed embedding-model load is remembered for a bounded time, not retried on every embed.

``LocalEmbeddings._ensure_model`` used to leave ``_model`` unset when ``SentenceTransformer`` raised, so every
``embed()`` and ``dim`` ran the whole load again (on a box with no network, 131 s per lookup). The embed child keeps one
``LocalEmbeddings`` for its life, so the server path retried per request too. A failure is now remembered for
``RECALL_EMBED_RETRY_S`` (default 600 s, the child's own idle exit); within that bound ``embed()`` raises
``EmbeddingUnavailable`` at once, with one warning per failure, and search falls back to keyword results as before.
"""

from __future__ import annotations

import logging
import sys
import textwrap
import types

import pytest

from synapt.recall import embeddings as emb


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _raising_model(monkeypatch, loads: list, fail_times: int = 10**6) -> None:
    """A sentence_transformers whose model load raises the first ``fail_times`` times, counting every attempt."""

    class _FakeST:
        def __init__(self, name, device=None):
            loads.append(name)
            if len(loads) <= fail_times:
                raise OSError("no network (test)")

        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, batch_size=32, show_progress_bar=False):
            import numpy  # the real model returns an ndarray, which embed() turns into lists

            return numpy.zeros((len(texts), 384), dtype="float32")

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


@pytest.fixture
def clock(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))  # no cached weights, so nothing sets HF_HUB_OFFLINE
    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    c = _Clock()
    monkeypatch.setattr(emb, "_clock", c, raising=False)
    return c


def test_a_failed_load_is_remembered_within_the_bound(monkeypatch, clock):
    loads: list = []
    _raising_model(monkeypatch, loads)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    assert len(loads) == 1


def test_dim_and_embed_share_the_memory(monkeypatch, clock):
    loads: list = []
    _raising_model(monkeypatch, loads)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.dim
    clock.now += 10
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    assert len(loads) == 1


def test_the_memory_ends_with_the_bound(monkeypatch, clock):
    loads: list = []
    _raising_model(monkeypatch, loads)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    clock.now += 601
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    assert len(loads) == 2


def test_the_bound_is_read_from_the_environment(monkeypatch, clock):
    monkeypatch.setenv("RECALL_EMBED_RETRY_S", "30")
    loads: list = []
    _raising_model(monkeypatch, loads)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    clock.now += 29
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    clock.now += 2
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    assert len(loads) == 2


@pytest.mark.parametrize("raw", ["0", "-5", "inf", "nan", "soon"])
def test_a_bad_bound_is_refused(monkeypatch, clock, raw):
    monkeypatch.setenv("RECALL_EMBED_RETRY_S", raw)
    with pytest.raises(ValueError):
        emb._retry_seconds()


def test_a_success_after_the_bound_clears_the_memory(monkeypatch, clock):
    loads: list = []
    _raising_model(monkeypatch, loads, fail_times=1)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    clock.now += 601
    assert len(p.embed(["a"])) == 1
    assert len(loads) == 2


def test_one_warning_per_failure_not_per_call(monkeypatch, clock, caplog):
    loads: list = []
    _raising_model(monkeypatch, loads)
    p = emb.LocalEmbeddings(device="cpu")
    caplog.set_level(logging.DEBUG, logger="synapt.recall.embeddings")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    for _ in range(3):
        clock.now += 1
        with pytest.raises(emb.EmbeddingUnavailable):
            p.embed(["a"])
    warnings = [r for r in caplog.records if r.name == "synapt.recall.embeddings" and r.levelno >= logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert "(OSError)" in warnings[0].getMessage()


def test_a_missing_package_is_remembered_too(monkeypatch, clock):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])


CHILD = textwrap.dedent(
    """
    import sys, types
    log = sys.argv[1]
    class _FakeST:
        def __init__(self, name, device=None):
            with open(log, "a") as f:
                f.write("load\\n")
            raise OSError("no network (test)")
    m = types.ModuleType("sentence_transformers")
    m.SentenceTransformer = _FakeST
    sys.modules["sentence_transformers"] = m
    from synapt.recall import embed_child
    sys.exit(embed_child.main())
    """
)


def test_the_child_remembers_a_failed_load(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    log = tmp_path / "loads.txt"
    p = emb.ChildEmbeddings(cmd=[sys.executable, "-c", CHILD, str(log)], timeout=60)
    try:
        with pytest.raises(emb.EmbedChildError) as first:
            p.embed(["a"])
        assert "OSError" in str(first.value)
        with pytest.raises(emb.EmbedChildError) as second:
            p.embed(["a"])
        assert isinstance(second.value, emb.EmbeddingUnavailable), repr(second.value)
    finally:
        p._stop()
    assert log.read_text().splitlines() == ["load"]
