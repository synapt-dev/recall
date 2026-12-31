"""Shared utilities for model clients."""

from __future__ import annotations

import json
import os
import sqlite3
import traceback

# What a person can do about a failed model call or store read, since the line names only the error's kind. Our own
# words: no address, no host, nothing taken from the error.
MODEL_FETCH_HINT = ("The model is fetched once from the Hugging Face hub and then read from the local cache: check the "
                    "network, the proxy setting and the cache folder.")
MODEL_BACKEND_HINT = ("The model backend did not answer: check that it is installed or running, the network and the "
                      "proxy setting.")
MODEL_IN_FOLDER_HINT = ("Something with the model's name is in the folder recall works in, so recall did not load it. If it "
                        "is your model, name it by its full path; if not, move it away.")
STORE_HINT = "check that the folder and its files can be read."


class ShownError(Exception):
    """An error whose whole text recall wrote for a person, so the tool door and the command line show it whole.

    Its text holds only recall's own words and what the person gave (a setting's value, a path), never a library's
    text. It is defined here and not in cli.py: ``python -m synapt.recall.cli`` runs cli.py as __main__ while other
    modules import synapt.recall.cli, so a class defined there would exist twice and an isinstance check could miss.
    """


class ShownValueError(ShownError, ValueError):
    """A refusal of a value the person gave (such as a setting), in recall's own words."""


class ShownRuntimeError(ShownError, RuntimeError):
    """A failure recall describes in its own words."""


class KindOnlyError(ShownRuntimeError):
    """An error whose text recall built from an error's kind and a fixed hint, so it can be shown whole."""


def setting_number(raw: str) -> float:
    """``float(raw)``, or nan for a text that is no number, so the setting's check refuses it in its own words.

    float's own refusal ("could not convert string to float") names no setting, and the tool door shows it by its
    kind alone.
    """
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def error_kind_line(exc: BaseException, hint: str) -> str:
    """What a log line, a screen or a reply may say of ``exc``: its kind and ``hint``, never a library's text.

    A library that cannot parse a proxy address (a password holding '#', '/' or '?', or ':' typed for '@') puts the
    address into its error, password and all, and such a text cannot be told from a harmless one. Three texts pass:
    a ShownError's (a KindOnlyError among them), which is ours, a missing module's, which the import system writes
    from a name, and an error SQLite reports (such as a full disk), which says what to do, as sqlite_error_text gives
    it.
    """
    if isinstance(exc, sqlite3.Error):
        return sqlite_error_text(exc)
    if isinstance(exc, (ShownError, ModuleNotFoundError)):
        return str(exc)
    return f"{type(exc).__name__}: {hint}"


def kind_and_line(exc: BaseException, hint: str) -> str:
    """error_kind_line with the error's kind always first, for a line that named the kind before the text."""
    line = error_kind_line(exc, hint)
    kind = type(exc).__name__
    return line if line.startswith(f"{kind}: ") else f"{kind}: {line}"


def sqlite_error_text(exc: sqlite3.Error) -> str:
    """What may be shown of a sqlite3 error: its text, cut before the stored text where it quotes one.

    SQLite's own words (a full disk, a lock, a damaged file) say what to do. The one error known to quote a stored
    text is Python's "Could not decode to UTF-8 column '...' with text '...'", which quotes the whole stored text, and
    that can hold anything a session held, a proxy address and its password too. Only the part before " with text "
    is kept: the column's name says what is damaged. It is looked for anywhere in the text, not only at its start: a
    wrapper's error can quote it in the middle.
    """
    text = str(exc)
    if "Could not decode to UTF-8" in text:
        return text.split(" with text ", 1)[0]
    return text


# Recall's own fixed words for a refresh of the transcript tail that stopped (query_freshness raises them); a reason
# may show them whole.
REFRESH_STOP_WORDS = frozenset({"source_shorter_than_cursor", "malformed_complete_record"})


def error_reason(exc: BaseException, sep: str = ":") -> str:
    """What a freshness line may say of a failed refresh: the error's kind, then SQLite's words or one of ours.

    The line stands under a good answer, and an error's text can hold anything: a stored text SQLite quotes (a
    transcript path, a session's words) or a proxy address a library could not parse. SQLite's words are kept as
    sqlite_error_text gives them, so a lock or a full disk is still named; recall's own refusals (ShownError) and fixed
    words are kept whole; anything else shows its kind alone.
    """
    kind = type(exc).__name__
    if isinstance(exc, sqlite3.Error):
        return f"{kind}{sep}{sqlite_error_text(exc)}"
    if isinstance(exc, ShownError) or str(exc) in REFRESH_STOP_WORDS:
        return f"{kind}{sep}{exc}"
    return kind


def error_trace(exc: BaseException) -> str:
    """error_reason, then where it happened: the calls and their source lines, for a log line that had a traceback.

    A traceback ends in the error's own text, and in that of every error it was raised from or during, so only the
    frames of ``exc`` itself are given.
    """
    frames = "".join(traceback.format_tb(exc.__traceback__)).rstrip()
    return error_reason(exc, ": ") + (f"\nTraceback (most recent call last):\n{frames}" if frames else "")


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
