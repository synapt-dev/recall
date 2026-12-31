"""Shared utilities for model clients."""

from __future__ import annotations

import json
import os
import sqlite3

# What a person can do about a failed model call or store read, since the line names only the error's kind. Our own
# words: no address, no host, nothing taken from the error.
MODEL_FETCH_HINT = ("The model is fetched once from the Hugging Face hub and then read from the local cache: check the "
                    "network, the proxy setting and the cache folder.")
MODEL_BACKEND_HINT = ("The model backend did not answer: check that it is installed or running, the network and the "
                      "proxy setting.")
MODEL_IN_FOLDER_HINT = ("Something with the model's name is in the folder recall works in, so recall did not load it. If it "
                        "is your model, name it by its full path; if not, move it away.")
STORE_HINT = "check that the folder and its files can be read."


class KindOnlyError(RuntimeError):
    """An error whose text recall built from an error's kind and a fixed hint, so it can be shown whole."""


def error_kind_line(exc: BaseException, hint: str) -> str:
    """What a log line, a screen or a reply may say of ``exc``: its kind and ``hint``, never a library's text.

    A library that cannot parse a proxy address (a password holding '#', '/' or '?', or ':' typed for '@') puts the
    address into its error, password and all, and such a text cannot be told from a harmless one. Three texts pass:
    a KindOnlyError's, which is ours, a missing module's, which the import system writes from a name, and an error
    SQLite reports (such as a full disk), which says what to do, as sqlite_error_text gives it.
    """
    if isinstance(exc, sqlite3.Error):
        return sqlite_error_text(exc)
    if isinstance(exc, (KindOnlyError, ModuleNotFoundError)):
        return str(exc)
    return f"{type(exc).__name__}: {hint}"


def sqlite_error_text(exc: sqlite3.Error) -> str:
    """What may be shown of a sqlite3 error: its text, cut before the stored text where it quotes one.

    SQLite's own words (a full disk, a lock, a damaged file) say what to do. The one error known to quote a stored
    text is Python's "Could not decode to UTF-8 column '...' with text '...'", which quotes the whole stored text, and
    that can hold anything a session held, a proxy address and its password too. Only the part before " with text "
    is kept: the column's name says what is damaged.
    """
    text = str(exc)
    if text.startswith("Could not decode to UTF-8"):
        return text.split(" with text ", 1)[0]
    return text


class ModelNameInFolder(KindOnlyError):
    """A model was asked for by name, and the folder recall works in holds something of that name."""


def _in_folder_line(name: str) -> str:
    """The name, quoted so that it stays on one line (an adapter's settings can hold any text), and the hint."""
    return f"{name[:200]!r}: {MODEL_IN_FOLDER_HINT}"


def model_to_load(name: str, *also: str) -> str:
    """What to hand a library for the model ``name``. Every loader asks this first, for each name it hands on.

    The libraries take a name for a path when something of that name is in the current folder, before they look on
    the hub or in the cache. That folder is a project, and a project can be a stranger's: its folder would be loaded
    as the model, and some libraries run code a model brings. So only a full path, or one that begins with ``~``, is
    a person's own folder. Any other name is refused while something of that name is there; ``also`` holds names the
    library makes out of ``name``. The process is not moved to another folder: relative paths elsewhere would change.
    """
    path = os.path.expanduser(name)
    if os.path.isabs(path):
        return path
    for asked in (name, *also):
        if os.path.lexists(asked):
            raise ModelNameInFolder(_in_folder_line(asked))
    return name


def read_adapter_config(model: str) -> dict | None:
    """Read adapter_config.json from a local path or HuggingFace repo. ``model`` comes from ``model_to_load``.

    Returns the parsed config dict, or None if not a PEFT adapter.
    """
    if os.path.isdir(model):
        cfg_path = os.path.join(model, "adapter_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                return json.load(f)
        return None

    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model, "adapter_config.json")
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def fix_bare_json(text: str) -> str:
    """Wrap bare JSON fields in braces.

    T5 models fine-tuned for JSON output often drop the outer braces,
    producing '"key": "value"' instead of '{"key": "value"}'.
    """
    if text and not text.startswith("{") and text.startswith('"'):
        try:
            json.loads("{" + text + "}")
            return "{" + text + "}"
        except (json.JSONDecodeError, ValueError):
            pass
    return text


def get_onnx_cache_dir(model_name: str) -> str:
    """Get the cache directory for a converted ONNX model."""
    cache_dir = os.path.expanduser("~/.synapt/models/onnx")
    safe_name = model_name.replace("/", "--")
    return os.path.join(cache_dir, safe_name)
