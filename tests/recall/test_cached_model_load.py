"""A model in the local cache loads without asking the hub, and only when the cache holds all of it.

``LocalEmbeddings._load_model`` used to set ``HF_HUB_OFFLINE=1`` in ``os.environ`` when a cache folder existed.
``huggingface_hub`` reads that variable once, when it is imported, and importing ``sentence_transformers`` imports
it first, so the switch did nothing in that process and every load still asked the hub; it also leaked into child
processes started later. A cached model is now loaded with ``local_files_only=True``, which is read per call.

With ``local_files_only=True`` a missing config is no error: sentence-transformers quietly uses defaults, so a
model whose small files are not all known in the cache (cached, or recorded by the hub as absent) loads the old
way. The fixtures below copy the two real cache shapes: all-MiniLM-L6-v2 and the ms-marco cross-encoder.
"""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

pytest.importorskip("huggingface_hub")

from huggingface_hub import constants

from synapt.recall import embeddings as emb
from synapt.recall import reranker

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_TOKENIZER = ["tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"]
_MODULES = [
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
]
_MINILM_FILES = ["modules.json", "config_sentence_transformers.json", "sentence_bert_config.json", "config.json",
                 "1_Pooling/config.json", "model.safetensors"] + _TOKENIZER
_MINILM_ABSENT = ["2_Normalize/config.json"]
_RERANKER_FILES = ["config.json", "model.safetensors"] + _TOKENIZER
_RERANKER_ABSENT = ["modules.json"]


def _cache_folder(hub, repo, files, absent=(), modules=None):
    """A hub cache folder for ``repo`` laid out as huggingface_hub writes it: ``files`` in one snapshot, and
    ``absent`` recorded as not in the repo (empty files under ``.no_exist/<commit>/``)."""
    folder = hub / ("models--" + repo.replace("/", "--"))
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(_COMMIT)
    for root, names in (("snapshots", files), (".no_exist", absent)):
        for name in names:
            path = folder / root / _COMMIT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("" if root == ".no_exist" else "{}")
    if "modules.json" in files:
        text = modules if modules is not None else json.dumps(_MODULES)
        (folder / "snapshots" / _COMMIT / "modules.json").write_text(text)
    return folder


def _fake_sentence_transformers(monkeypatch, calls, fail=None):
    """A sentence_transformers whose classes record each call's name and kwargs; ``fail(kwargs)`` may raise."""

    class _Fake:
        def __init__(self, name, **kwargs):
            calls.append((type(self).__name__, name, kwargs))
            if fail is not None:
                fail(kwargs)

        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, batch_size=32, show_progress_bar=False):
            import numpy

            return numpy.zeros((len(texts), 384), dtype="float32")

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = type("SentenceTransformer", (_Fake,), {})
    module.CrossEncoder = type("CrossEncoder", (_Fake,), {})
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """The hub cache folder, at HF_HOME/hub; huggingface_hub fixed its default at import, so that is set too."""
    home = tmp_path / "hf"
    (home / "hub").mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(home))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(home / "hub"))
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "")  # recorded, so a value the code sets is undone after the test
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.delenv("RECALL_EMBED_RETRY_S", raising=False)
    reranker.clear_cache()
    yield home / "hub"
    reranker.clear_cache()


def _local_only(kwargs):
    return kwargs.get("local_files_only") is True


def _embed_calls(monkeypatch, fail=None):
    calls: list = []
    _fake_sentence_transformers(monkeypatch, calls, fail)
    emb.LocalEmbeddings(device="cpu").embed(["a"])
    return calls


def test_a_cached_model_loads_from_the_cache_without_touching_the_environment(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [True]
    assert "HF_HUB_OFFLINE" not in os.environ


def test_the_full_cache_of_the_default_model_loads_local_only_under_its_repo_id(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls = _embed_calls(monkeypatch)
    assert [(name, _local_only(kw)) for _, name, kw in calls] == [(_MINILM, True)]


def test_a_cached_load_that_misses_a_file_loads_again_from_the_hub(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)

    def fail(kwargs):
        if _local_only(kwargs):
            raise FileNotFoundError("weights missing from the cache (test)")

    calls = _embed_calls(monkeypatch, fail)
    assert [_local_only(kw) for _, _, kw in calls] == [True, False]
    assert calls[-1][1] == "all-MiniLM-L6-v2"


def test_a_model_not_in_the_cache_loads_from_the_hub_once(monkeypatch, hub):
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


def test_the_users_own_offline_setting_is_left_to_the_library(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


def test_a_load_that_fails_both_ways_is_one_failure_for_the_retry_bound(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls: list = []

    def fail(kwargs):
        raise OSError("no network (test)")

    _fake_sentence_transformers(monkeypatch, calls, fail)
    p = emb.LocalEmbeddings(device="cpu")
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    before = len(calls)
    with pytest.raises(emb.EmbeddingUnavailable):
        p.embed(["a"])
    assert len(calls) == before


def test_the_reranker_loads_its_real_cache_shape_from_the_cache(monkeypatch, hub):
    _cache_folder(hub, _RERANKER, _RERANKER_FILES, _RERANKER_ABSENT)
    calls: list = []
    _fake_sentence_transformers(monkeypatch, calls)
    monkeypatch.setattr(reranker, "get_reranker_device", lambda: "cpu")
    assert reranker._load_model(_RERANKER) is not None
    assert [(cls, _local_only(kw)) for cls, _, kw in calls] == [("CrossEncoder", True)]


def test_a_cached_folder_without_modules_json_loads_from_the_hub(monkeypatch, hub):
    _cache_folder(hub, _MINILM, [f for f in _MINILM_FILES if f != "modules.json"], _MINILM_ABSENT)
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


@pytest.mark.parametrize("missing", ["config_sentence_transformers.json", "sentence_bert_config.json",
                                     "1_Pooling/config.json"])
def test_a_cut_off_download_missing_one_small_file_loads_from_the_hub(monkeypatch, hub, missing):
    _cache_folder(hub, _MINILM, [f for f in _MINILM_FILES if f != missing], _MINILM_ABSENT)
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


_SHAPES = {"embedding": (_MINILM, _MINILM_FILES, _MINILM_ABSENT),
           "reranker": (_RERANKER, _RERANKER_FILES, _RERANKER_ABSENT)}


def _shape_calls(monkeypatch, hub, shape, drop=(), add=(), absent=(), records=True):
    """Load the model of ``shape`` from a cache of its real files less ``drop``, plus ``add``, with ``absent``
    (and its real records unless ``records`` is false) recorded as not in the repo; for each call the
    library got, whether it was local only."""
    repo, files, recorded = _SHAPES[shape]
    _cache_folder(hub, repo, [f for f in files if f not in drop] + list(add),
                  list(recorded) * records + list(absent))
    calls: list = []
    _fake_sentence_transformers(monkeypatch, calls)
    if shape == "embedding":
        emb.LocalEmbeddings(device="cpu").embed(["a"])
    else:
        monkeypatch.setattr(reranker, "get_reranker_device", lambda: "cpu")
        assert reranker._load_model(repo) is not None
    return [_local_only(kw) for _, _, kw in calls]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("missing", ["tokenizer_config.json", "config.json"])
def test_a_cache_missing_a_transformer_config_loads_from_the_hub(monkeypatch, hub, shape, missing):
    assert _shape_calls(monkeypatch, hub, shape, drop=[missing]) == [False]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("recorded", [False, True], ids=["unknown", "recorded-absent"])
def test_a_cache_without_a_weight_file_loads_from_the_hub(monkeypatch, hub, shape, recorded):
    weights = ["model.safetensors", "pytorch_model.bin"]
    assert _shape_calls(monkeypatch, hub, shape, drop=weights, absent=weights * recorded) == [False]


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_cache_with_the_older_weight_file_loads_from_the_cache(monkeypatch, hub, shape):
    assert _shape_calls(monkeypatch, hub, shape, drop=["model.safetensors"], add=["pytorch_model.bin"]) == [True]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("recorded", [False, True], ids=["unknown", "recorded-absent"])
def test_a_cache_without_a_vocabulary_loads_from_the_hub(monkeypatch, hub, shape, recorded):
    vocabs = ["vocab.txt", "tokenizer.json"]
    assert _shape_calls(monkeypatch, hub, shape, drop=vocabs, absent=vocabs * recorded) == [False]


@pytest.mark.parametrize("shape", _SHAPES)
@pytest.mark.parametrize("kept", ["vocab.txt", "tokenizer.json"])
def test_a_cache_with_one_vocabulary_file_loads_from_the_cache(monkeypatch, hub, shape, kept):
    dropped = {"vocab.txt": "tokenizer.json", "tokenizer.json": "vocab.txt"}[kept]
    assert _shape_calls(monkeypatch, hub, shape, drop=[dropped], absent=[dropped]) == [True]


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_cache_written_by_a_library_that_never_asked_for_the_absent_files_loads_from_the_hub(
        monkeypatch, hub, shape):
    # sentence-transformers 5.2.3 asks for neither 2_Normalize/config.json nor modules.json of a cross-encoder,
    # so the hub records neither as absent: a full cache then loads the old way, which asks the hub.
    assert _shape_calls(monkeypatch, hub, shape, records=False) == [False]


def test_a_cache_in_another_folder_than_the_load_reads_is_not_used(monkeypatch, hub, tmp_path):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    (tmp_path / "st").mkdir()
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(tmp_path / "st"))
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


def test_a_folder_with_the_models_name_goes_to_the_library_as_given(monkeypatch, hub, tmp_path):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    (tmp_path / "cwd" / "all-MiniLM-L6-v2").mkdir(parents=True)
    (tmp_path / "cwd" / "all-MiniLM-L6-v2" / "modules.json").write_text(json.dumps(_MODULES))
    monkeypatch.chdir(tmp_path / "cwd")
    calls = _embed_calls(monkeypatch)
    assert [(name, _local_only(kw)) for _, name, kw in calls] == [("all-MiniLM-L6-v2", False)]


def test_a_damaged_modules_json_loads_the_old_way_without_an_error(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT, modules=json.dumps(_MODULES)[:40])
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [False]


@pytest.mark.parametrize("second_cached, local", [(True, True), (False, False)], ids=["cached", "unknown"])
def test_a_transformer_config_under_an_older_name(monkeypatch, hub, second_cached, local):
    files = [f for f in _MINILM_FILES if f != "sentence_bert_config.json"]
    _cache_folder(hub, _MINILM, files + ["sentence_roberta_config.json"] * second_cached,
                  _MINILM_ABSENT + ["sentence_bert_config.json"])
    calls = _embed_calls(monkeypatch)
    assert [_local_only(kw) for _, _, kw in calls] == [local]


def test_an_error_that_is_not_a_missing_file_is_raised_without_a_second_load(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls: list = []

    def fail(kwargs):
        raise RuntimeError("out of memory on the device (test)")

    _fake_sentence_transformers(monkeypatch, calls, fail)
    with pytest.raises(RuntimeError):
        emb.LocalEmbeddings(device="cpu").embed(["a"])
    assert len(calls) == 1


def test_a_type_error_from_inside_the_load_is_raised_without_a_second_load(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls: list = []

    def fail(kwargs):
        raise TypeError("a bad config value (test)")

    _fake_sentence_transformers(monkeypatch, calls, fail)
    with pytest.raises(emb.EmbeddingUnavailable, match=r": TypeError\. "):
        emb.LocalEmbeddings(device="cpu").embed(["a"])
    assert len(calls) == 1


def _fake_old_sentence_transformers(monkeypatch, calls):
    """A sentence_transformers before 3.0.0: constructors that take no local_files_only and no **kwargs."""

    class SentenceTransformer:
        def __init__(self, model_name_or_path=None, modules=None, device=None, cache_folder=None,
                     use_auth_token=None):
            calls.append(("SentenceTransformer", model_name_or_path, {"device": device}))

        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, batch_size=32, show_progress_bar=False):
            import numpy

            return numpy.zeros((len(texts), 384), dtype="float32")

    class CrossEncoder:
        def __init__(self, model_name, num_labels=None, max_length=None, device=None, tokenizer_args={},
                     automodel_args={}, default_activation_function=None):
            calls.append(("CrossEncoder", model_name, {"device": device}))

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    module.CrossEncoder = CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_a_sentence_transformers_before_3_loads_a_cached_model_by_one_plain_call(monkeypatch, hub):
    _cache_folder(hub, _MINILM, _MINILM_FILES, _MINILM_ABSENT)
    calls: list = []
    _fake_old_sentence_transformers(monkeypatch, calls)
    emb.LocalEmbeddings(device="cpu").embed(["a"])
    assert calls == [("SentenceTransformer", "all-MiniLM-L6-v2", {"device": "cpu"})]


def test_a_sentence_transformers_before_3_loads_a_cached_reranker_by_one_plain_call(monkeypatch, hub):
    _cache_folder(hub, _RERANKER, _RERANKER_FILES, _RERANKER_ABSENT)
    calls: list = []
    _fake_old_sentence_transformers(monkeypatch, calls)
    monkeypatch.setattr(reranker, "get_reranker_device", lambda: "cpu")
    assert reranker._load_model(_RERANKER) is not None
    assert calls == [("CrossEncoder", _RERANKER, {"device": "cpu"})]
