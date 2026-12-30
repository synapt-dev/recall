"""Metadata contract for the installable MCP server surface."""

from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path


_PROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
_BASE = _PROJECT["project"]["dependencies"]
_EXTRAS = _PROJECT["project"]["optional-dependencies"]

# Exact strings from the pre-split `all` extra.  Package-name comparison is not
# enough: lowering a bound keeps the name while weakening an existing full
# install promise.
_FORMER_ALL = {
    "fastapi>=0.100",
    "uvicorn[standard]>=0.20",
    "sse-starlette>=1.0",
    "markdown>=3.4",
    "nh3>=0.2.14",
    "anthropic>=0.77.0",
    "openai-agents>=0.10.0",
    "google-adk>=1.0.0",
    "langchain-core>=0.2",
    "crewai>=1.15.4",
    "huggingface_hub>=0.20",
    "onnxruntime>=1.16",
    "optimum[onnxruntime]>=1.16",
    "transformers>=4.30",
    "peft>=0.7",
    "synapt-extract>=0.6.0",
    # The code index once used tree-sitter-language-pack, which from 1.0.0 fetched its
    # parsers from GitHub at first use; these five packages carry the parsers in their wheels.
    # tree-sitter 0.25.1 is the oldest that loads the language version these grammars use.
    "tree-sitter>=0.25.1,<0.28",
    "tree-sitter-python>=0.25.0,<0.26",
    "tree-sitter-javascript>=0.25.0,<0.26",
    "tree-sitter-typescript>=0.23.2,<0.24",
    "tree-sitter-rust>=0.24.2,<0.25",
    "tree-sitter-go>=0.25.0,<0.26",
}


def _names(requirements: list[str]) -> set[str]:
    return {requirement.split("[", 1)[0].split("=", 1)[0].split(">", 1)[0].strip() for requirement in requirements}


def _assert_former_all(full: set[str]) -> None:
    missing = _FORMER_ALL - full
    assert not missing, f"full weakened or dropped former all requirements: {sorted(missing)}"


def test_server_closure_stays_installable_without_model_or_provider_stacks() -> None:
    assert _BASE == ["mcp[cli]>=1.21.1,<2"]
    assert _EXTRAS["server"] == ["mcp[cli]>=1.21.1,<2"]
    assert _EXTRAS["source-render"] == ["tiktoken>=0.12,<1"]
    assert set(_EXTRAS["full-runtime"]) == {
        "sentence-transformers>=2.0",
        "mlx-lm>=0.10; sys_platform == 'darwin' and platform_machine == 'arm64'",
        "anthropic>=0.70",
        "openai-agents>=0.10",
    }


def test_full_install_keeps_every_previously_base_runtime_dependency() -> None:
    full = set(_EXTRAS["full"])
    assert set(_EXTRAS["full-runtime"]) <= full
    assert _names(_EXTRAS["full-runtime"]) <= _names(_EXTRAS["all"])


def test_full_preserves_every_exact_pre_split_all_requirement() -> None:
    _assert_former_all(set(_EXTRAS["full"]))


def test_exact_pin_guard_rejects_deletion_and_weaker_substitution() -> None:
    full = set(_EXTRAS["full"])
    for removed in ("anthropic>=0.77.0", "openai-agents>=0.10.0"):
        mutated = full - {removed}
        try:
            _assert_former_all(mutated)
        except AssertionError:
            continue
        raise AssertionError(f"deleting {removed} did not make the exact-pin guard fail")

    weakened = (full - {"anthropic>=0.77.0"}) | {"anthropic>=0.70"}
    try:
        _assert_former_all(weakened)
    except AssertionError:
        return
    raise AssertionError("replacing the former exact anthropic pin with its weaker runtime bound passed")
