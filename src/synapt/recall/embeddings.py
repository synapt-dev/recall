"""Embedding provider abstraction for local-first semantic search.

Supports two backends:
  1. Local: sentence-transformers (all-MiniLM-L6-v2, ~90MB, runs offline)
  2. Ollama: API-based (legacy, requires running Ollama server)

Auto-selects the best available backend via get_embedding_provider().
Falls back gracefully: local -> Ollama -> None (BM25-only).

Usage:
    from synapt.recall.embeddings import get_embedding_provider

    provider = get_embedding_provider()
    if provider:
        vectors = provider.embed(["func hello()", "struct User"])
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import threading
import urllib.request
from typing import List, Optional

from synapt._models._utils import (
    MODEL_FETCH_HINT, MODEL_IN_FOLDER_HINT, KindOnlyError, ModelNameInFolder, ShownValueError, model_to_load,
    setting_number,
)

# The ONE cosine for the package lives in vector_math, which refuses a width
# mismatch instead of truncating the dot product. This name is re-exported
# because hybrid, consolidate and knowledge already import it from here; they
# inherit the fix without their call sites changing. Nothing here re-implements
# it -- a second definition is what let the truncation survive in three places.
from synapt.recall.vector_math import cosine_similarity  # noqa: F401


_DEVICES = ("cpu", "mps", "cuda")
_process_default_device: str | None = None

# A failed model load is remembered this long (RECALL_EMBED_RETRY_S). Without it every embed() ran the whole load
# again, and with no network and no cached weights that is a network attempt per lookup (the first such lookup
# took 131 s on a box, measured once). 600 s is the embed child's own idle exit, so a quiet child starts clean anyway.
DEFAULT_RETRY_S = 600.0
_clock = __import__("time").monotonic  # a test seam


class EmbeddingUnavailable(KindOnlyError):
    """The model failed to load recently and is not retried until the bound passes; callers fall back to keywords."""


# What a person can do about a failed load, since the line names only the error's kind.
_LOAD_HINT = MODEL_FETCH_HINT
# The one way to get search by meaning that reaches every kind of install: a plain `pip install` of the package it needs
# goes past a uv tool or pipx install of synapt. Every message that names the repair uses these words.
INSTALL_MEANING = 'install "synapt[all]" (several GB) the way you installed synapt (uv tool, pipx or pip)'
_IMPORT_HINT = "sentence-transformers or a package it needs did not import: reinstall it."


def _load_hint(exc: Exception) -> str:
    if isinstance(exc, ModelNameInFolder):
        return MODEL_IN_FOLDER_HINT
    return _IMPORT_HINT if isinstance(exc, ImportError) else _LOAD_HINT


def _load_failed_line(kind: str, hint: str, age: float, bound: float) -> str:
    """The line a failed model load leaves in a search's note and in errors further out.

    It names the error's kind (its class name) and never its text: requests and urllib3 put a proxy address they
    cannot parse into the text whole, password and all.
    """
    return f"model load failed {age:.0f}s ago, next try in {bound - age:.0f}s: {kind}. {hint}"


def _child_unavailable_line(error: str) -> str:
    """What the parent says of the child's failed load: the child's reply where it is _load_failed_line's, word for
    word, else the kind alone. EmbeddingUnavailable passes whole wherever it is caught, and a reply that only starts
    like ours could carry any text."""
    hints = "|".join(re.escape(hint) for hint in (_LOAD_HINT, _IMPORT_HINT, MODEL_IN_FOLDER_HINT))
    ours = rf"EmbeddingUnavailable: model load failed -?\d+s ago, next try in -?\d+s: [^\W\d]\w*\. (?:{hints})"
    if re.fullmatch(ours, error):
        return f"the embedding child failed: {error}"
    return "the embedding child failed: EmbeddingUnavailable (its reply is left out: it is not recall's own line)"


def _retry_seconds() -> float:
    """The bound from ``RECALL_EMBED_RETRY_S``; missing is the default, anything not a positive finite number is a
    ValueError, never read as "retry now" or "never retry"."""
    raw = os.environ.get("RECALL_EMBED_RETRY_S", "").strip()
    if not raw:
        return DEFAULT_RETRY_S
    value = setting_number(raw)
    if not value > 0 or value == float("inf"):
        raise ShownValueError(f"RECALL_EMBED_RETRY_S must be a positive finite number, got {raw!r}")
    return value


def set_process_default_device(device: str) -> None:
    """Make `device` this process's default, below SYNAPT_EMBED_DEVICE.

    The MCP servers call this with "cpu": a long-lived server embeds one query
    or one knowledge node at a time, and on Apple Silicon loading the model
    onto MPS holds about 1 GB of graphics memory until the process exits
    (`del` + `torch.mps.empty_cache()` returned none of it, measured). Batch
    builds do not call it, so they keep the device `_detect_device` picks.
    Held in-process rather than in the environment, so a subprocess the
    server starts does not inherit it.
    """
    global _process_default_device
    if device not in _DEVICES:
        raise ValueError(f"device must be one of {_DEVICES}, got {device!r}")
    _process_default_device = device


_use_child_embedder = False


def use_child_embedder(on: bool = True) -> None:
    """Make this process embed through `ChildEmbeddings` instead of `LocalEmbeddings`.

    The MCP server calls this at startup: once torch is imported a process keeps about
    410 MB of it however much else it releases (measured on Linux), so the server leaves
    torch to a child that exits when idle.
    Builds and the CLI do not call it; they exit anyway. Clears the provider cache so the
    next `get_embedding_provider()` resolves under the new setting.
    """
    global _use_child_embedder
    with _singleton_lock:
        _use_child_embedder = bool(on)
        _singleton_cache.clear()


def _module_present(name: str) -> bool:
    """Whether `name` can be resolved here, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _detect_device() -> str:
    """Pick the safest available torch device for embedding inference.

    Apple Silicon CPU path hits a Accelerate BLAS alignment fault (SIGBUS) on
    sentence-transformers matmul; prefer MPS when available. Linux and other
    CPU-only environments fall back to "cpu" cleanly.

    Env override: SYNAPT_EMBED_DEVICE=cpu|mps|cuda, then the process default
    (`set_process_default_device`), then the probe.
    """
    import os
    override = os.environ.get("SYNAPT_EMBED_DEVICE", "").strip().lower()
    if override in _DEVICES:
        return override
    if _process_default_device is not None:
        return _process_default_device
    try:
        import torch
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


# The names sentence-transformers tries, in order, for a Transformer module's own config.
_TRANSFORMER_CONFIGS = [f"sentence_{kind}_config.json" for kind in (
    "bert", "roberta", "distilbert", "camembert", "albert", "xlm-roberta", "xlnet")]
# A Transformer module needs one of each of these in the cache itself; a record that one is not in the repo
# is not enough. Without a weight file the load fails; without a vocabulary, transformers 5 builds a tokenizer
# of special tokens alone and raises nothing. Other tokenizer files are not counted, so they load the old way.
_WEIGHTS = ["model.safetensors", "pytorch_model.bin"]
_VOCABS = ["tokenizer.json", "vocab.txt"]


def _cache_holds(try_to_load_from_cache, repo: str, cache_dir: str | None) -> bool:
    """True when every file sentence-transformers needs is known in the cache.

    Known means cached, or recorded by the hub as not in the repo. With local_files_only=True a
    missing config is no error: the library quietly uses defaults (a plain mean-pooled model, a
    default max_seq_length) or fails in a way that is not a missing file, so a cut-off download
    must load the old way. modules.json comes first; a repo recorded without it (a cross-encoder)
    is one Transformer at the root. The hub writes those records only for files the library asked
    for, so with a library that does not ask, a full cache still loads the old way.
    """
    modules = try_to_load_from_cache(repo, "modules.json", cache_dir=cache_dir)
    if modules is None:
        return False
    wanted, transformers = [], [""]
    if isinstance(modules, str):
        with open(modules, encoding="utf8") as f:
            entries = json.load(f)
        is_transformer = [entry["type"].rsplit(".", 1)[-1] == "Transformer" for entry in entries]
        transformers = [entry["path"] for entry, tf in zip(entries, is_transformer) if tf]
        wanted = [["config_sentence_transformers.json"]] + [
            [f"{entry['path']}/{name}" for name in (_TRANSFORMER_CONFIGS if tf else ["config.json"])]
            for entry, tf in zip(entries, is_transformer)]
    wanted += [[f"{path}/{name}"] for path in transformers for name in ("config.json", "tokenizer_config.json")]
    for names in wanted:
        for name in names:  # the library stops at the first one it finds
            found = try_to_load_from_cache(repo, name.lstrip("/"), cache_dir=cache_dir)
            if found is None:
                return False
            if isinstance(found, str):
                break
    return all(
        any(isinstance(try_to_load_from_cache(repo, f"{path}/{name}".lstrip("/"), cache_dir=cache_dir), str)
            for name in names)
        for path in transformers for names in (_WEIGHTS, _VOCABS))


def _cached_repo(model_name: str) -> str | None:
    """The repo id whose local cache holds all of `model_name` that sentence-transformers reads, or None.

    Accept both fully-qualified (`sentence-transformers/all-MiniLM-L6-v2`) and shorthand
    (`all-MiniLM-L6-v2`) names. A full path is left to the library, as is a user who set
    HF_HUB_OFFLINE. Anything unexpected in the
    cache means the old way, never an error.
    """
    if "HF_HUB_OFFLINE" in os.environ or os.path.isdir(model_name):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    # Look where the load reads: sentence-transformers passes SENTENCE_TRANSFORMERS_HOME as its
    # cache folder; without it, cache_dir=None is the hub's own default, read at call time.
    cache_dir = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
    repos = [model_name]
    if "/" not in model_name:
        repos.append(f"sentence-transformers/{model_name}")
    for repo in repos:
        try:
            if _cache_holds(try_to_load_from_cache, repo, cache_dir):
                return repo
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # not a valid repo id, or a modules.json of another shape
    return None


def _takes_local_files_only(cls) -> bool:
    """True when `cls(...)` accepts local_files_only: sentence-transformers 3.0.0 and later.

    Older versions (2.x) take no such keyword and would raise TypeError, so they load the old way.
    The signature is asked before the call rather than catching TypeError after it, which would hide
    a TypeError from inside a real load and load twice. A signature that cannot be read means the old way.
    """
    import inspect

    try:
        params = inspect.signature(cls).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "local_files_only" or p.kind is p.VAR_KEYWORD for p in params)


def _load_cached_first(cls, model_name: str, **kwargs):
    """`cls(model_name, **kwargs)`, from the local cache with no hub request when it holds the model.

    huggingface_hub reads HF_HUB_OFFLINE once, at import, so setting it here would come too late;
    local_files_only is read per call. A cached load that misses a file raises OSError (the hub's
    LocalEntryNotFoundError is one) and loads again the usual way, which downloads what is missing.
    Any other error, such as running out of memory on the device, is raised at once.
    """
    # A name without an owner gets the library's own: sentence-transformers for embeddings, cross-encoder for rerankers.
    owners = () if "/" in model_name else ("sentence-transformers", "cross-encoder")
    model_name = model_to_load(model_name, *(f"{owner}/{model_name}" for owner in owners))
    repo = _cached_repo(model_name) if _takes_local_files_only(cls) else None
    if repo is not None:
        try:
            return cls(repo, local_files_only=True, **kwargs)
        except OSError as exc:
            import logging
            logging.getLogger(__name__).info(
                "cached copy of %s did not load (%s); loading from the hub", repo, type(exc).__name__)
    return cls(model_name, **kwargs)


class EmbeddingProvider:
    """Base class for embedding backends."""

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        raise NotImplementedError

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        raise NotImplementedError

    def embed_single(self, text: str) -> List[float]:
        """Embed one text. Convenience wrapper."""
        return self.embed([text])[0]


# One model is loaded at a time in this process. A search can start the build of the vectors in a thread and load the
# model for its own question at the same moment, and two loads at once fail inside transformers. One lock for every
# LocalEmbeddings, not one each: the search and the build may hold two of them.
_model_load_lock = threading.Lock()


class LocalEmbeddings(EmbeddingProvider):
    """Local embeddings via sentence-transformers. No network required.

    Model loading is deferred to first use (lazy initialization) to avoid
    semaphore/deadlock issues when the provider is created before
    multiprocessing forks.

    The device is resolved at first use too. `_detect_device` imports torch,
    and building a provider is common where nothing is ever embedded (a
    long-lived server on a store with nothing to embed): importing torch and
    sentence-transformers took one such process from 8 MB to 366 MB of
    physical footprint, measured with `footprint` on macOS.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 device: str | None = None):
        self._model_name = model_name
        self._device = device
        self._model = None
        self._dim_cached: int | None = None
        self._failed_at: float | None = None
        self._failed_reason = ""
        self._failed_hint = ""
        # One load or batch at a time: a search and the fill of facts share this provider, two threads could each
        # load the model, and a tokenizer is not shown safe to share.
        self._lock = threading.Lock()

    def _ensure_model(self) -> None:
        """Load the model on first use, not at init time.

        A load that raises is remembered for ``_retry_seconds()``: within that bound this raises EmbeddingUnavailable
        at once instead of loading again, and the failure is logged once, here, not once per call. A caller that waited
        for another's load finds the model, or that failure, and does not load again.
        """
        if self._model is not None:
            return
        with _model_load_lock:
            if self._model is not None:
                return
            if self._failed_at is not None:
                age = _clock() - self._failed_at
                bound = _retry_seconds()
                if age < bound:
                    raise EmbeddingUnavailable(_load_failed_line(self._failed_reason, self._failed_hint, age, bound))
            try:
                self._load_model()
                return
            except Exception as exc:
                self._failed_at = _clock()
                self._failed_reason = type(exc).__name__  # its kind, never its text: see _load_failed_line
                self._failed_hint = _load_hint(exc)
            # Past the except block, so nothing raised from here on, _retry_seconds on a bad setting included, is
            # chained to the library's error: its text, and a traceback's chain to it, would carry the address.
            bound = _retry_seconds()
            import logging
            logging.getLogger(__name__).warning(
                "embedding model %s did not load (%s); semantic search is off for %.0fs, keyword search continues. %s",
                self._model_name, self._failed_reason, bound, self._failed_hint)
            raise EmbeddingUnavailable(_load_failed_line(self._failed_reason, self._failed_hint, 0.0, bound)) from None

    def _load_model(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            if self._device is None:
                self._device = _detect_device()

            model = _load_cached_first(SentenceTransformer, self._model_name, device=self._device)
            self._dim_cached = model.get_sentence_embedding_dimension()
            self._model = model  # last: a caller in another thread that sees the model reads the width with it

    @property
    def dim(self) -> int:
        with self._lock:
            self._ensure_model()
        return self._dim_cached  # type: ignore[return-value]

    def embed(self, texts: List[str]) -> List[List[float]]:
        with self._lock:  # held for one batch, so a search waits for one batch at most
            self._ensure_model()
            embeddings = self._model.encode(texts, batch_size=32, show_progress_bar=False)
        return embeddings.tolist()


class EmbedChildError(RuntimeError):
    """The embedding child could not answer: it would not start, died, timed out, or replied
    with an error. Raised where an in-process embed failure would raise, so a search takes the
    same BM25 path with this reason."""


class EmbedChildUnavailable(EmbedChildError, EmbeddingUnavailable):
    """The child's model failed to load recently and the child is waiting out the bound (see LocalEmbeddings)."""


class ChildEmbeddings(EmbeddingProvider):
    """Embeddings from `synapt.recall.embed_child`, a process that holds the model and torch.

    One child at a time. Requests are serialised by a lock; a request that waits longer than
    `timeout` for the lock, or for a reply, is an `EmbedChildError`, never a hang. A request that
    meets the child as it exits (for idle, or because it died) is retried ONCE on a new child.
    """

    def __init__(self, cmd: list[str] | None = None, timeout: float = 60.0, nice: int = 0):
        self._cmd = cmd or [sys.executable, "-I", "-m", "synapt.recall.embed_child"]
        self._timeout = timeout
        self._nice = nice
        self._lock = threading.Lock()
        self._proc = None
        self._dim_cached: int | None = None

    def _start(self) -> None:
        import queue
        import subprocess

        self._proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        self._lower_priority(self._proc.pid)
        # Replies come through a reader thread and a queue, not select(): on Windows select()
        # takes sockets only, so a pipe there cannot be waited on with a timeout any other way.
        replies: "queue.Queue[str | None]" = queue.Queue()

        def read(stdout=self._proc.stdout) -> None:
            try:
                for reply in stdout:
                    replies.put(reply)
            except (OSError, ValueError):
                pass
            replies.put(None)  # EOF: the child exited

        self._replies = replies
        self._reader = threading.Thread(target=read, name="synapt-embed-child-reader", daemon=True)
        self._reader.start()

    def _lower_priority(self, pid: int) -> None:
        """Make the child `nice` steps nicer than this process, from the parent after the spawn.

        Not a preexec_fn: that runs Python code in the forked child, which the subprocess
        documentation calls unsafe when the parent has threads, and the build starts from a
        background thread. The cost is the few milliseconds before the child is lowered.
        POSIX only: Windows has no process nice value, and there the child runs at normal priority.
        """
        if not self._nice or sys.platform == "win32" or not hasattr(os, "setpriority"):
            return
        try:
            target = min(19, os.getpriority(os.PRIO_PROCESS, 0) + self._nice)
            os.setpriority(os.PRIO_PROCESS, pid, target)
        except OSError:
            pass  # the child keeps normal priority; the build is slower to yield, not wrong

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()  # the child reads EOF and exits
        except Exception:  # noqa: BLE001 - a closed pipe is the point
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()
            proc.wait()
        # The child is gone, so its stdout reaches EOF and the reader ends; only then is the
        # pipe closed, never under a read that is still blocked on it.
        self._reader.join(timeout=5)
        try:
            proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass

    def running(self) -> bool:
        """Whether the child is up now (a search or a save started it, and it has not exited)."""
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _exchange(self, line: str) -> str:
        """Send one line and read one reply; '' when the child exited without answering."""
        import queue

        if self._proc is None or self._proc.poll() is not None:
            self._stop()
            self._start()
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return ""
        try:
            reply = self._replies.get(timeout=self._timeout)
        except queue.Empty:
            self._stop()
            raise EmbedChildError(f"the embedding child gave no reply in {self._timeout:g}s") from None
        return reply or ""

    def _request(self, request: dict) -> dict:
        if not self._lock.acquire(timeout=self._timeout):
            raise EmbedChildError(f"waited {self._timeout:g}s for the embedding child")
        try:
            line = json.dumps(request) + "\n"
            reply = self._exchange(line)
            if not reply:
                self._stop()  # it exited as we asked (idle, or it died): one retry on a new child
                reply = self._exchange(line)
            if not reply:
                self._stop()
                raise EmbedChildError("the embedding child exited without answering, twice")
            answer = json.loads(reply)
        finally:
            self._lock.release()
        if "error" in answer:
            error = str(answer["error"])
            if error.startswith("EmbeddingUnavailable:"):
                raise EmbedChildUnavailable(_child_unavailable_line(error))
            raise EmbedChildError(f"the embedding child failed: {error}")
        return answer

    @property
    def dim(self) -> int:
        if self._dim_cached is None:
            self._dim_cached = int(self._request({"op": "dim"})["dim"])
        return self._dim_cached

    def embed(self, texts: List[str]) -> List[List[float]]:
        from synapt.recall.embed_child import unpack

        return unpack(self._request({"op": "embed", "texts": list(texts)}))

    def close(self) -> None:
        """Close the child's stdin; it exits (the no-orphan rule, from the parent's side)."""
        with self._lock:
            self._stop()


class OllamaEmbeddings(EmbeddingProvider):
    """Embeddings via Ollama API. Requires running Ollama server."""

    def __init__(self, model: str = "qwen3-embedding:0.6b",
                 base_url: str = "http://localhost:11434"):
        self.model = model
        self.api_url = f"{base_url}/api/embed"
        self._dim: Optional[int] = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            # Probe with a dummy embed to get dimension
            vecs = self.embed(["dim probe"])
            self._dim = len(vecs[0])
        return self._dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        all_embeddings: List[List[float]] = []
        # Batch in groups of 32
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            payload = json.dumps({
                "model": self.model,
                "input": batch,
                "keep_alive": "0",
            }).encode("utf-8")
            req = urllib.request.Request(
                self.api_url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            all_embeddings.extend(data["embeddings"])
        return all_embeddings


# `cosine_similarity` was defined here. It is now imported above from
# vector_math, which is the single owner of the width rule; see that module for
# why a mismatched pair raises rather than scoring.


_singleton_lock = threading.Lock()
_singleton_cache: dict[bool, tuple[bool, Optional[EmbeddingProvider]]] = {}
# Why the last resolution per ``prefer_local`` found no provider: "absent" (no
# sentence-transformers, no Ollama answering) or "width" (Ollama refused for its width).
_none_because: dict[bool, str] = {}

# Set on the log records that say no provider was found, so a command can keep them
# off the terminal and say it its own way (`synapt recall search`, `synapt init`).
NO_PROVIDER_NOTE = "synapt_no_provider_note"


def no_provider_because(prefer_local: bool = True) -> Optional[str]:
    """Why ``get_embedding_provider(prefer_local)`` returned None: "absent", "width", or None if it found one."""
    cached = _singleton_cache.get(prefer_local)
    if cached is None or cached[1] is not None:
        return None
    return _none_because.get(prefer_local)

# How much nicer than the server a background chunk-embedding build runs, when the
# embedding model lives in a child process. A POLICY DEFAULT, not a measurement: nice
# only matters under CPU contention. Override with RECALL_EMBED_BUILD_NICE (0 = off).
DEFAULT_BUILD_NICE = 10


def build_nice() -> int:
    raw = os.environ.get("RECALL_EMBED_BUILD_NICE", "").strip()
    if not raw:
        return DEFAULT_BUILD_NICE
    try:
        return max(0, min(19, int(raw)))
    except ValueError:
        return DEFAULT_BUILD_NICE


# Free memory a build must read, per helper it would add, before it starts a child of its own. A POLICY
# DEFAULT, not a measurement: room for one more model plus margin; the real helper's size was not measured.
# Override with RECALL_EMBED_SECOND_HELPER_MIN_MB.
DEFAULT_SECOND_HELPER_MIN_MB = 2048
# How often a build that holds its own child reads the memory again: the interval of the CLI build's
# pressure watchdog.
MEMORY_RECHECK_S = 15.0
_MEMORY_COMMAND_TIMEOUT_S = 5.0
_VM_STAT = "/usr/bin/vm_stat"
_SYSCTL = "/usr/sbin/sysctl"


def second_helper_min_bytes() -> int:
    raw = os.environ.get("RECALL_EMBED_SECOND_HELPER_MIN_MB", "").strip()
    try:
        mb = int(raw) if raw else DEFAULT_SECOND_HELPER_MIN_MB
    except ValueError:
        mb = DEFAULT_SECOND_HELPER_MIN_MB
    return max(0, mb) * 1024 * 1024


def available_memory_bytes() -> int | None:
    """Memory this process could still take, in bytes; None when it cannot be read.

    Read only by a server whose build would start, or holds, a child of its own. Never raises: an
    unreadable instrument is None, and None means the build shares the search's child. Not cli.py's
    gate: that one passes without reading on every platform but the Mac, and its floor is for a whole
    build, not for one more child.
    """
    try:
        if sys.platform == "win32":
            return _windows_available()
        if sys.platform == "darwin":
            return _darwin_available()
        if sys.platform.startswith("linux"):
            return _linux_available()
    except Exception:  # noqa: BLE001 - cannot tell, so share
        return None
    return None


def _linux_available(meminfo: str = "/proc/meminfo", cgroup: str = "/sys/fs/cgroup") -> int | None:
    """MemAvailable, and in a container no more than its memory limit leaves."""
    fields = {}
    with open(meminfo, encoding="ascii") as f:
        for line in f:
            name, _, rest = line.partition(":")
            if rest.strip().endswith("kB"):
                fields[name] = int(rest.split()[0]) * 1024
    if "MemAvailable" not in fields:
        return None
    room = _cgroup_room(cgroup)
    return fields["MemAvailable"] if room is None else min(fields["MemAvailable"], room)


def _cgroup_room(cgroup: str) -> int | None:
    """What the memory limit of this cgroup leaves; None when there is no limit. v1 writes "no limit" as a
    huge number, which the min() with MemAvailable then passes over."""
    v2 = os.path.join(cgroup, "memory.max")
    if os.path.exists(v2):
        with open(v2, encoding="ascii") as f:
            limit = f.read().strip()
        if limit == "max":
            return None
        with open(os.path.join(cgroup, "memory.current"), encoding="ascii") as f:
            return max(0, int(limit) - int(f.read()))
    v1 = os.path.join(cgroup, "memory", "memory.limit_in_bytes")
    if os.path.exists(v1):
        with open(v1, encoding="ascii") as f:
            limit = int(f.read())
        with open(os.path.join(cgroup, "memory", "memory.usage_in_bytes"), encoding="ascii") as f:
            return max(0, limit - int(f.read()))
    return None


def _command_output(cmd: list[str], timeout: float) -> str | None:
    """The command's stdout, or None when it fails or outlasts *timeout* (it is killed and waited for)."""
    import subprocess

    try:
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _darwin_available(vm_stat: str = _VM_STAT, sysctl: str = _SYSCTL,
                      timeout: float = _MEMORY_COMMAND_TIMEOUT_S) -> int | None:
    """Free + inactive + speculative pages; 0 when the kernel's pressure level is above NORMAL (1),
    the level cli.py's gate refuses at."""
    import re

    level = _command_output([sysctl, "-n", "kern.memorystatus_vm_pressure_level"], timeout)
    if level is not None and level.strip().isdigit() and int(level) > 1:
        return 0
    out = _command_output([vm_stat], timeout)
    if out is None:
        return None
    page = re.search(r"page size of (\d+)", out)
    free = re.search(r"Pages free:\s+(\d+)", out)
    inactive = re.search(r"Pages inactive:\s+(\d+)", out)
    if not (page and free and inactive):
        return None
    speculative = re.search(r"Pages speculative:\s+(\d+)", out)
    pages = int(free.group(1)) + int(inactive.group(1)) + (int(speculative.group(1)) if speculative else 0)
    return pages * int(page.group(1))


def _windows_available(kernel32=None) -> int | None:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
            (name, ctypes.c_ulonglong) for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if kernel32 is None:
        kernel32 = ctypes.windll.kernel32
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def _gb(n: int) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


def _short_of_room(helpers: int) -> str | None:
    """None when free memory reads enough for *helpers* more children; else what was read, for the note."""
    need = helpers * second_helper_min_bytes()
    try:
        free = available_memory_bytes()
    except Exception:  # noqa: BLE001 - a reader that raises cannot tell
        free = None
    if free is None:
        return "free memory could not be read"
    if free >= need:
        return None
    room = "two helpers need, as the search's is not loaded yet" if helpers == 2 else "a second helper needs"
    return f"free memory read {_gb(free)}, below the {_gb(need)} {room}"


_build_note = threading.local()


def take_build_note() -> str | None:
    """Why the last `get_build_embedding_provider()` call in this thread shared the search's child, once."""
    note = getattr(_build_note, "text", None)
    _build_note.text = None
    return note


def is_own_build_child(provider) -> bool:
    """Whether *provider* is a child a build started for itself (the shared one runs at nice 0)."""
    return isinstance(provider, ChildEmbeddings) and provider._nice > 0


class OwnChildWatch:
    """Reads the memory every `MEMORY_RECHECK_S` while a build holds its own child, by `_clock`."""

    def __init__(self):
        self._next = _clock() + MEMORY_RECHECK_S

    def short(self) -> str | None:
        """None while memory reads enough for one more child, or before the interval is up; else why."""
        now = _clock()
        if now < self._next:
            return None
        self._next = now + MEMORY_RECHECK_S
        return _short_of_room(1)


def get_build_embedding_provider() -> Optional[EmbeddingProvider]:
    """The provider a BACKGROUND chunk-embedding build should use.

    When the model lives in the embed child, the build gets its OWN child at a lower
    priority, so interactive query embedding (the shared child, serialized by one lock)
    is not queued behind a whole-store build. The caller closes it when the build ends.
    Only when free memory reads enough for it: else, or when the memory cannot be read,
    the build shares the search's child, and `take_build_note()` says why. A build that
    starts as a store opens comes before any search, so the search's child is not running
    yet and will be: then the reading must hold room for two.
    In-process providers (the CLI, tests) are returned as they are: a thread's priority
    cannot be lowered portably, so there the build runs at normal priority.
    """
    _build_note.text = None
    provider = get_embedding_provider()
    if isinstance(provider, ChildEmbeddings):
        nice = build_nice()
        if nice:
            short = _short_of_room(1 if provider.running() else 2)
            if short is None:
                return ChildEmbeddings(cmd=provider._cmd, timeout=provider._timeout, nice=nice)
            _build_note.text = (f"vectors are being built with the search's embedding helper, not a second one: "
                                f"{short}. A search may wait a moment while the build runs.")
    return provider


def get_embedding_provider(prefer_local: bool = True) -> Optional[EmbeddingProvider]:
    """Auto-select the best available embedding provider.

    Returns a cached singleton so the model is loaded at most once per
    process.  Thread-safe via double-checked locking.  Caches separately
    per ``prefer_local`` value.

    Fixes #357 — previous behaviour created a new provider (and
    re-loaded the model) on every call.

    Priority: local sentence-transformers -> Ollama -> None (BM25-only).
    """
    cached = _singleton_cache.get(prefer_local)
    if cached is not None:
        return cached[1]

    with _singleton_lock:
        # Double-check after acquiring lock
        cached = _singleton_cache.get(prefer_local)
        if cached is not None:
            return cached[1]

        provider = _resolve_provider(prefer_local)
        _singleton_cache[prefer_local] = (True, provider)
        return provider


def _resolve_provider(prefer_local: bool) -> Optional[EmbeddingProvider]:
    """Resolve the embedding provider without caching."""
    import logging
    log = logging.getLogger(__name__)
    # Local import: storage does not import embeddings, and the width this store
    # can hold is storage's constant, so it is read from its one home.
    from synapt.recall.storage import EMBEDDING_DIM

    if prefer_local:
        # Resolve the SPEC, do not import: importing sentence-transformers pulls
        # in torch, the same cost LocalEmbeddings now defers to first use. A
        # package that is present but raises on import is reported present, so
        # its real error surfaces at the first embed instead of being read as
        # absent (the rule _mlx.py states for its backends).
        if _module_present("sentence_transformers"):
            return ChildEmbeddings() if _use_child_embedder else LocalEmbeddings()
        log.info(
            "sentence-transformers not installed. For search by meaning, " + INSTALL_MEANING,
            extra={NO_PROVIDER_NOTE: True},
        )

    try:
        provider = OllamaEmbeddings()
        # Verify Ollama is reachable, and reuse the SAME probe to check the WIDTH
        # of what it actually serves. The store's blob column is a fixed-width
        # format derived from storage.EMBEDDING_DIM, so a provider of any other
        # width cannot be written at all: struct.pack raises, the node has
        # already landed, and the save reports failure over a row that search
        # still finds. Two hardcoded constants disagreeing.
        probe = provider.embed(["test"])
        width = len(probe[0]) if probe else 0
        if width != EMBEDDING_DIM:
            # VISIBLE BY DESIGN: a provider silently ignored leaves a user
            # wondering why their working Ollama is not being used. Name the
            # model and both widths, once, at the point of refusal.
            log.warning(
                "Ollama embeddings model %r returns %d dimensions but this store "
                "holds %d; REFUSING it so the store is never handed an "
                "unwritable vector (search falls back to BM25 keyword matching). "
                "Pull a %d-dimension model, or %s.",
                provider.model, width, EMBEDDING_DIM, EMBEDDING_DIM, INSTALL_MEANING,
            )
            _none_because[prefer_local] = "width"
            return None
        return provider
    except Exception:
        log.info("Ollama embeddings unavailable (server not running or model not pulled)",
                 extra={NO_PROVIDER_NOTE: True})

    log.warning(
        "No embedding provider found — search will use BM25 only (keyword matching). "
        "For search by meaning, " + INSTALL_MEANING,
        extra={NO_PROVIDER_NOTE: True},
    )
    _none_because[prefer_local] = "absent"
    return None
