"""A folder in the project that has a model's name is not loaded as that model.

The model libraries take a name for a path when something of that name is in the current folder, and look there before
the hub and the cache. Recall works in a project's folder, which can be a clone of a stranger's repository, and some
library versions run Python files a model folder brings. So every loader refuses such a name, and only a full path, or
one that begins with ``~``, names a person's own folder. The libraries are stand-ins here: a load they are asked for is
recorded, so a loader that forgets to ask ``model_to_load`` is seen handing the name on.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import types
from pathlib import Path

import pytest

from synapt._models import _utils, convert, llamacpp_client, onnx_client, transformers_client, vllm_client
from synapt._models._utils import MODEL_IN_FOLDER_HINT, ModelNameInFolder, model_to_load
from synapt._models.mlx_client import MLXClient, MLXOptions
from synapt.recall import _model_router, embeddings, reranker

_ST = "all-MiniLM-L6-v2"
_BASE = "google/flan-t5-base"
_ADAPTER = "someone/adapter"


class _Model:
    """Whatever a library returns: it takes any call the loaders make on a model."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: self

    def named_modules(self):
        return []

    def get_sentence_embedding_dimension(self):
        return 384


@pytest.fixture
def loads(monkeypatch, tmp_path):
    """The names the libraries were asked to load, in order. The current folder is an empty project."""
    asked: list[str] = []

    def load(name, *args, **kwargs):
        asked.append(str(name))
        return _Model()

    def module(name, **members):
        made = types.ModuleType(name)
        made.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, made)

    auto = types.SimpleNamespace(from_pretrained=load)
    module("sentence_transformers", SentenceTransformer=load, CrossEncoder=load)
    module("transformers", AutoModelForSeq2SeqLM=auto, AutoTokenizer=auto)
    module("peft", PeftModel=types.SimpleNamespace(from_pretrained=lambda base, name: load(name)))
    module("vllm", LLM=lambda model, **kwargs: load(model))
    module("llama_cpp", Llama=lambda model_path, **kwargs: load(model_path))
    module("onnxruntime", SessionOptions=_Model, GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=1))
    module("optimum")
    module("optimum.onnxruntime", ORTModelForSeq2SeqLM=auto)
    module("mlx")
    module("mlx.core", eval=lambda *args: None)
    sys.modules["mlx"].core = sys.modules["mlx.core"]
    module("mlx.utils", tree_unflatten=lambda layers: layers)
    module("mlx_lm")
    module("mlx_lm.utils", load=lambda name, **kwargs: (load(name), _Model()))
    module("mlx_lm.tuner")
    module("mlx_lm.tuner.utils", load_adapters=lambda model, name: load(name), remove_lora_layers=lambda model: None)
    monkeypatch.setattr(transformers_client, "_resolve_device", lambda device: "cpu")
    monkeypatch.setattr(embeddings, "_cached_repo", lambda name: None)
    for owner, name in ((MLXClient, "_BASE_CACHE"), (MLXClient, "_CURRENT_ADAPTER"), (MLXClient, "_FUSED_CACHE"),
                        (transformers_client, "_MODEL_CACHE"), (vllm_client, "_ENGINE_CACHE"),
                        (llamacpp_client, "_MODEL_CACHE"), (onnx_client, "_ONNX_CACHE"), (reranker, "_reranker_cache"),
                        (_model_router, "_client_cache")):
        monkeypatch.setattr(owner, name, {})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return asked


def _adapter_settings(monkeypatch, base):
    """The hub holds an adapter whose settings name ``base``; a folder's settings are read as they are."""
    real = _utils.read_adapter_config

    def read(name):
        return {"base_model_name_or_path": base} if name == _ADAPTER else real(name)

    monkeypatch.setattr(transformers_client, "read_adapter_config", read)
    monkeypatch.setattr(convert, "read_adapter_config", read)


def _folder(path):
    """A folder every loader here would take for a model."""
    path.mkdir(parents=True)
    (path / "model.onnx").write_text("")
    return path


def _embed(name):
    provider = embeddings.LocalEmbeddings(name, device="cpu")
    provider._load_model()


def _rerank(name):
    if reranker._load_model(name) is None:
        raise ModelNameInFolder("the reranker keeps the order and logs the reason")


def _mlx():
    return MLXClient(MLXOptions(max_tokens=1))


# loader: (the name that lies in the project, the load of it)
_LOADERS = {
    "embeddings": (_ST, _embed),
    "embeddings, the owner's folder": (f"sentence-transformers/{_ST}", lambda name: _embed(name.split("/")[-1])),
    "reranker": (reranker.DEFAULT_RERANKER_MODEL, _rerank),
    "reranker, the owner's folder": (reranker.DEFAULT_RERANKER_MODEL, lambda name: _rerank(name.split("/")[-1])),
    "mlx": (_model_router.DEFAULT_DECODER_MODEL, lambda name: _mlx()._load(name)),
    "mlx adapter": (_ADAPTER, lambda name: _mlx()._load("base/model", adapter_path=name)),
    "mlx fused": (_model_router.DEFAULT_DECODER_MODEL, lambda name: _mlx()._load_fused(name, ["/adapter"])),
    "mlx fused adapter": (_ADAPTER, lambda name: _mlx()._load_fused("base/model", [name])),
    "transformers": (_BASE, lambda name: transformers_client.TransformersClient()._load(name)),
    "transformers, the adapter's base": (_BASE, lambda name: transformers_client.TransformersClient()._load(_ADAPTER)),
    "convert": (_BASE, lambda name: convert._load_and_merge(name, None)),
    "convert, the adapter's base": (_BASE, lambda name: convert._load_and_merge(_ADAPTER, None)),
    "convert, the base given": (_BASE, lambda name: convert._load_and_merge(_ADAPTER, name)),
    "onnx": (_BASE, lambda name: onnx_client.OnnxClient()._load(name)),
    "llama.cpp": (llamacpp_client.DEFAULT_MODEL_FILE, lambda name: llamacpp_client.LlamaCppClient()._get_llm(name)),
    "vllm": (_model_router.DEFAULT_DECODER_MODEL, lambda name: vllm_client.VLLMClient()._get_engine(name)),
}
_OWNERS = [loader for loader in _LOADERS if loader.endswith("the owner's folder")]


@pytest.mark.parametrize("loader", _LOADERS)
def test_a_folder_of_the_project_with_the_models_name_is_not_loaded(loads, monkeypatch, tmp_path, loader):
    name, load = _LOADERS[loader]
    _adapter_settings(monkeypatch, _BASE)
    _folder(tmp_path / "project" / name)
    with pytest.raises(ModelNameInFolder):
        load(name)
    assert name not in loads and name.split("/")[-1] not in loads


@pytest.mark.parametrize("home", [False, True], ids=["full path", "from ~"])
@pytest.mark.parametrize("loader", [loader for loader in _LOADERS if loader not in _OWNERS])
def test_a_model_named_by_a_full_path_is_loaded(loads, monkeypatch, tmp_path, loader, home):
    name, load = _LOADERS[loader]
    mine = _folder(tmp_path / "home" / name)
    _folder(tmp_path / "project" / name)
    given = f"~/{name}" if home else str(mine)
    _adapter_settings(monkeypatch, given)
    load(given)
    assert str(mine) in [os.path.normpath(asked) for asked in loads]
    assert name not in loads


@pytest.mark.parametrize("loader", [loader for loader in _LOADERS if loader not in ("onnx", "llama.cpp")])
def test_a_name_is_handed_on_as_it_is_when_the_project_has_nothing_of_that_name(loads, monkeypatch, loader):
    name, load = _LOADERS[loader]
    _adapter_settings(monkeypatch, _BASE)
    load(name)
    assert (name.split("/")[-1] if loader in _OWNERS else name) in loads


def test_a_file_and_a_link_that_leads_nowhere_count_too(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a-file").write_text("")
    with pytest.raises(ModelNameInFolder):
        model_to_load("a-file")
    try:
        (tmp_path / "a-link").symlink_to(tmp_path / "nothing")
    except OSError:
        pytest.skip("no links here")
    with pytest.raises(ModelNameInFolder):
        model_to_load("a-link")


def test_a_home_that_is_not_known_is_no_way_to_a_folder_of_the_project(tmp_path, monkeypatch):
    """``~nobody`` stays as it is when there is no such person. Windows makes a full path of it, beside the home."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "~no-such-person-here").mkdir()
    if os.name == "nt":
        given = Path(model_to_load("~no-such-person-here"))
        assert given.is_absolute() and tmp_path not in given.parents
        return
    with pytest.raises(ModelNameInFolder):
        model_to_load("~no-such-person-here")


def test_embedding_says_so_in_one_line(loads, tmp_path, caplog):
    _folder(tmp_path / "project" / _ST)
    with caplog.at_level(logging.WARNING), pytest.raises(embeddings.EmbeddingUnavailable) as raised:
        embeddings.LocalEmbeddings(device="cpu").embed(["a"])
    assert loads == []
    assert MODEL_IN_FOLDER_HINT in str(raised.value)
    assert [_ST in r.getMessage() and MODEL_IN_FOLDER_HINT in r.getMessage() for r in caplog.records] == [True]
    child = embeddings._child_unavailable_line(f"EmbeddingUnavailable: {raised.value}")
    assert MODEL_IN_FOLDER_HINT in child


def test_the_reranker_says_so_in_one_line(loads, tmp_path, caplog):
    _folder(tmp_path / "project" / reranker.DEFAULT_RERANKER_MODEL)
    with caplog.at_level(logging.WARNING):
        assert reranker._load_model(reranker.DEFAULT_RERANKER_MODEL) is None
    assert [MODEL_IN_FOLDER_HINT in r.getMessage() for r in caplog.records] == [True]


def test_the_choice_of_a_client_does_not_fail_on_it_and_says_so(loads, tmp_path, caplog):
    _folder(tmp_path / "project" / _BASE)
    with caplog.at_level(logging.WARNING):
        assert not onnx_client.OnnxClient.is_available(_BASE)
    assert [MODEL_IN_FOLDER_HINT in r.getMessage() for r in caplog.records] == [True]


def test_an_adapters_own_settings_are_read_from_a_full_path(loads, tmp_path):
    adapter = _folder(tmp_path / "home" / "adapter")
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": _BASE}))
    _folder(tmp_path / "project" / _BASE)
    with pytest.raises(ModelNameInFolder):
        transformers_client.TransformersClient()._load(str(adapter))
    assert loads == []


@pytest.mark.skipif(sys.platform == "win32", reason="such a name cannot be a file there")
def test_a_name_with_a_line_break_is_said_on_one_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a\nb\x1b[2J").mkdir()
    with pytest.raises(ModelNameInFolder) as raised:
        model_to_load("a\nb\x1b[2J")
    assert str(raised.value).isprintable() and MODEL_IN_FOLDER_HINT in str(raised.value)
