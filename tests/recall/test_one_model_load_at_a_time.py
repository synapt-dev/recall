"""One embedding model is loaded at a time in a process.

A terminal search after a build that was killed starts the rest of the vectors in a thread and loads the model for its
own question at the same moment. Two loads at once fail inside transformers ("Cannot copy out of meta tensor"), and the
search then said the network was at fault and used words alone. No model and no network here: the class is a stand-in
that raises when a second load begins before the first has ended, as the library does."""
from __future__ import annotations

import contextlib
import sys
import threading
import time
import types

import pytest

from synapt.recall import embeddings as emb


class _Library:
    """What sentence_transformers does here: how many loads began, how many ran at once, whether each fails."""

    def __init__(self):
        self.loads, self.inside, self.most, self.fail = 0, 0, 0, False
        self.count = threading.Lock()
        self.meet = None  # a barrier: each load waits inside for the other, so they overlap on a slow machine too

    def load(self):
        with self.count:
            self.loads += 1
            self.inside += 1
            self.most = max(self.most, self.inside)
        time.sleep(0.05) if self.meet is None else self.meet.wait(10)
        with self.count:
            alone, self.inside = self.most == 1, self.inside - 1
        if self.fail:
            raise OSError("no model here")
        if not alone:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")


@pytest.fixture
def library(monkeypatch):
    lib = _Library()

    class SentenceTransformer:
        def __init__(self, *args, **kwargs):
            lib.load()

        def get_sentence_embedding_dimension(self):
            time.sleep(0.05)
            return 3

        def encode(self, texts, **kwargs):
            return types.SimpleNamespace(tolist=lambda: [[1.0, 0.0, 0.0] for _ in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=SentenceTransformer))
    monkeypatch.setattr(emb, "_load_cached_first", lambda cls, name, **kwargs: cls(name, **kwargs))
    return lib


def _together(*calls):
    """Each call in a thread of its own, all let go at once: what each returned, or the error it raised."""
    start, got = threading.Barrier(len(calls)), [None] * len(calls)

    def run(n, call):
        start.wait(10)
        try:
            got[n] = call()
        except Exception as exc:
            got[n] = exc

    threads = [threading.Thread(target=run, args=(n, call), daemon=True) for n, call in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive(), "a load never came back"
    return got


def test_the_search_and_the_build_each_with_a_model_of_their_own(library):
    search, build = emb.LocalEmbeddings(device="cpu"), emb.LocalEmbeddings(device="cpu")
    got = _together(lambda: search.embed(["a"]), lambda: build.embed(["b", "c"]))
    assert got == [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]] * 2]
    assert (library.loads, library.most) == (2, 1)


def test_without_the_lock_the_two_loads_collide(library, monkeypatch):
    """The control: the stand-in fails as the library does, so the row above can go red."""
    monkeypatch.setattr(emb, "_model_load_lock", contextlib.nullcontext())
    library.meet = threading.Barrier(2)
    got = _together(lambda: emb.LocalEmbeddings(device="cpu").embed(["a"]),
                    lambda: emb.LocalEmbeddings(device="cpu").embed(["b"]))
    assert library.most == 2 and any("NotImplementedError" in str(g) for g in got)


def test_one_model_shared_by_both_is_loaded_once(library):
    shared = emb.LocalEmbeddings(device="cpu")
    assert _together(lambda: shared.embed(["a"]), lambda: shared.embed(["b"])) == [[[1.0, 0.0, 0.0]]] * 2
    assert library.loads == 1


def test_who_waited_for_a_load_that_failed_does_not_load_again(library):
    library.fail = True
    shared = emb.LocalEmbeddings(device="cpu")
    got = _together(lambda: shared.embed(["a"]), lambda: shared.embed(["b"]))
    assert [type(g) for g in got] == [emb.EmbeddingUnavailable] * 2
    assert library.loads == 1
    library.fail = False
    assert emb.LocalEmbeddings(device="cpu").embed(["a"]) == [[1.0, 0.0, 0.0]], "a failed load lets the next one in"


def test_the_width_is_there_as_soon_as_the_model_is(library):
    shared, seen = emb.LocalEmbeddings(device="cpu"), []

    def ask_until_loaded():
        while shared._model is None:
            time.sleep(0.001)
        seen.append(shared.dim)

    _together(lambda: shared.embed(["a"]), ask_until_loaded)
    assert seen == [3]
