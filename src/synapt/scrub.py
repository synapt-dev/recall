"""Stdlib-only secret scrubbing shared by normal and bounded paths."""

from __future__ import annotations

import hashlib
import re


def _placeholder(secret: str) -> str:
    digest = hashlib.sha256(secret.encode()).hexdigest()[:8]
    return f"[REDACTED:{digest}]"


def _redact(match: re.Match) -> str:
    return _placeholder(match.group())


def _redact_value(match: re.Match) -> str:
    return match.group(1) + _placeholder(match.group(3))


def _key(prefix: str, rest: str) -> re.Pattern:
    """A key with a fixed prefix, not in the middle of a word.

    An escaped line end (backslash and n as two characters) counts as a start. The look behind stands after the
    prefix on purpose: a pattern that begins with plain text is searched many times faster.
    """
    lit = re.escape(prefix)
    return re.compile(rf"{lit}(?:(?<![A-Za-z0-9]{lit})|(?<=\\[nrt]{lit})){rest}")


# Keys with a fixed prefix. Lengths are floors: a vendor that makes a key longer is still covered.
_PREFIXED: list[tuple[str, re.Pattern]] = [
    (prefix, _key(prefix, rest))
    for prefix, rest in [
        ("ak-", r"[A-Za-z0-9]{20,}"),  # Modal, id and secret
        # "as-" also ends plain words such as "use-as-something", so a digit or two capitals are asked for.
        ("as-", r"(?=[A-Za-z]*[0-9]|[a-z]*[A-Z][a-z]*[A-Z])[A-Za-z0-9]{20,}"),
        ("sk-svcacct-", r"[A-Za-z0-9_-]{20,}"),  # OpenAI
        ("sk-admin-", r"[A-Za-z0-9_-]{20,}"),
        ("sk-or-", r"(?:v\d+-)?[a-f0-9]{64,}"),  # OpenRouter
        ("sk-lf-", r"[a-f0-9-]{36,}"),  # Langfuse
        ("AIza", r"[A-Za-z0-9_-]{35,}"),  # Google
        ("sk_live_", r"[A-Za-z0-9]{10,}"),  # Stripe
        ("sk_test_", r"[A-Za-z0-9]{10,}"),
        ("rk_live_", r"[A-Za-z0-9]{10,}"),
        ("rk_test_", r"[A-Za-z0-9]{10,}"),
        ("sk_prod_", r"[A-Za-z0-9]{10,}"),
        ("rk_prod_", r"[A-Za-z0-9]{10,}"),
        ("sk_", r"[a-f0-9]{48,}"),  # ElevenLabs
        ("ASIA", r"[A-Z0-9]{16}(?![A-Za-z0-9])"),  # AWS, short-lived
        ("ABSK", r"[A-Za-z0-9+/]{100,}={0,2}"),  # AWS Bedrock
        ("glpat-", r"[A-Za-z0-9_.=-]{20,}"),  # GitLab
        ("gldt-", r"[A-Za-z0-9_.=-]{20,}"),
        ("glrt-", r"[A-Za-z0-9_.=-]{20,}"),
        ("glptt-", r"[A-Za-z0-9_.=-]{20,}"),
        ("glcbt-", r"[A-Za-z0-9_.=-]{20,}"),
        ("hooks.slack.com/", r"(?:services|workflows|triggers)/[A-Za-z0-9/+]{40,}"),
        ("discord.com/api/webhooks/", r"\d{17,20}/[A-Za-z0-9_-]{60,}"),
        ("discordapp.com/api/webhooks/", r"\d{17,20}/[A-Za-z0-9_-]{60,}"),
        ("gsk_", r"[A-Za-z0-9]{40,}"),  # Groq
        ("xai-", r"[A-Za-z0-9_]{70,}"),
        ("pplx-", r"[A-Za-z0-9]{40,}"),  # Perplexity
        ("r8_", r"[A-Za-z0-9]{37,}"),  # Replicate
        ("nvapi-", r"[A-Za-z0-9_-]{60,}"),  # NVIDIA
        ("lsv2_", r"(?:pt|sk)_[a-f0-9]{32}_[a-f0-9]{10,}"),  # LangSmith
        ("dapi", r"[a-f0-9]{32}(?:-\d+)?"),  # Databricks
        ("lin_api_", r"[A-Za-z0-9]{40,}"),  # Linear
        ("ntn_", r"[0-9]{11}[A-Za-z0-9]{35,}"),  # Notion
        ("SG.", r"[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43,}"),  # SendGrid
        ("AccountKey=", r"[A-Za-z0-9+/]{86}=="),  # Azure storage
        ("dop_v1_", r"[a-f0-9]{64,}"),  # DigitalOcean
        ("doo_v1_", r"[a-f0-9]{64,}"),
        ("dor_v1_", r"[a-f0-9]{64,}"),
        ("hvs.", r"[A-Za-z0-9_-]{90,}"),  # Vault
        ("tskey-", r"[a-z]+-[A-Za-z0-9_-]{20,}"),  # Tailscale
        ("cfut_", r"[A-Za-z0-9_-]{40,}"),  # Cloudflare
        ("cfat_", r"[A-Za-z0-9_-]{40,}"),
        ("re_", r"[A-Za-z0-9]{8}_[A-Za-z0-9]{24,}"),  # Resend
        ("phx_", r"[A-Za-z0-9]{40,}"),  # PostHog
        ("wandb_v1_", r"[A-Za-z0-9]{27}_[A-Za-z0-9]{49,}"),
        ("dckr_pat_", r"[A-Za-z0-9_-]{27,}"),  # Docker
        ("figp_", r"[A-Za-z0-9_-]{40,}"),  # Figma
    ]
]
# Telegram has no prefix but the bot's number, which is no secret and stays.
_PREFIXED.append((":A", re.compile(r":A(?<=[0-9]{8}:A)[A-Za-z0-9_-]{34}(?![A-Za-z0-9_-])")))

# The slowest one, and it can match only where the text holds "://", so that is asked first.
_DATABASE_URL = re.compile(
    r"(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://"
    r"[^@\s]{0,64}:[^@\s]{1,128}@[^\s]+",
    re.IGNORECASE,
)

PATTERNS: list[re.Pattern] = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{22,}"),
    re.compile(r"gh[posur]_[A-Za-z0-9]{36,}"),
    re.compile(r"(?:xox[bpeas]|xapp)-[A-Za-z0-9./-]{10,}"),
    re.compile(r"pypi-[A-Za-z0-9_-]{50,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    # bare-value coverage (no NAME= context needed) for three more
    # vendor families, from each vendor's own public documentation only.
    #   Supabase personal access token: sbp_ + 40 hex chars, per
    #   supabase.com/docs/reference/cli's own masked example
    #   (sbp_ followed by 40 asterisks) -- an exact documented length.
    re.compile(r"sbp_[a-f0-9]{40}"),
    #   npm access token: npm_ prefix is documented (github.blog's 2021
    #   announcement of npm's new token format); no primary source commits to
    #   an exact total length or a single confirmed charset, so this uses the
    #   same open-floor convention as hf_/ghp_ above rather than inventing one.
    re.compile(r"npm_[A-Za-z0-9]{20,}"),
    #   RunPod scoped API key: rpa_ prefix, documented at
    #   runpod.io/blog/scoped-api-keys-runpod for NEW keys only -- RunPod's
    #   own post states legacy (pre-scoped-key) keys "remain in their legacy
    #   format," which is undocumented and NOT matched by this pattern.
    re.compile(r"rpa_[A-Za-z0-9]{15,}"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(
        r"Authorization:\s*(?:Bearer|Key|Basic|Token)\s+[A-Za-z0-9._/+:=-]{8,}",
        re.IGNORECASE,
    ),
    re.compile(
        r"-----BEGIN[A-Z \t]*PRIVATE KEY-----"
        r"[\s\S]*?"
        r"-----END[A-Z \t]*PRIVATE KEY-----",
    ),
    re.compile(r"-----BEGIN[A-Z \t]*PRIVATE KEY-----"),
    _DATABASE_URL,
    re.compile(
        r"(?:API_KEY|SECRET_KEY|_TOKEN|_SECRET|PASSWORD|PRIVATE_KEY|ACCESS_KEY"
        r"|_KEY|_CREDENTIAL|_CREDENTIALS|_AUTH|_PASS|_PASSPHRASE)"
        r"(?![A-Za-z_])"
        # a closing quote goes only with its opening one: alone it ends the string around it
        r"""[=:]\s*(['"])?[A-Za-z0-9_/+.:=-]{8,}(?(1)['"]?)""",
        re.IGNORECASE,
    ),
]

# A name that says its value is a secret, then the value in quotes: "api_key": "...", apiKey = '...', and the
# same with escaped quotes. Only the value goes, so a JSON line stays JSON. A closed list on purpose:
# primary_key, cache_key and the like are not secrets, and what goes here is gone for good.
_PASSWORD_NAME = r"(?:password|passwd|passphrase)"
_SECRET_NAME = (
    r"(?:api[_-]?(?:key|secret)|client[_-]?secret|secret(?:[_-]?access)?[_-]?key|private[_-]?key|access[_-]?key"
    r"|(?:access|refresh|auth|bearer|session|id|api|bot)[_-]?token|authorization"
    r"|(?<![A-Za-z0-9_-])(?:token|secret))"
)
_SCHEME = r"(?:(?:Bearer|Basic|Key|Token)\s+)?"
# What stands for a value but is none: a placeholder of ours, ${NAME}, {{name}}, <name>, $NAME, a look-up in code.
_NO_VALUE = (
    r"(?!\[REDACTED:[0-9a-f]{8}\](?:[\\\"'\s@]|$)|\$|\{\{|<|%\(|os\.environ|process\.env)"
)


# Looked for from the sign outwards, "=" or ":" and a quote, then the name before it, then the value: such signs
# are rare in a text, and a search that starts at the name costs many times more.
_ASSIGN = re.compile(r"""[:=]\s{0,4}\\*["']""")
_NAME_BEFORE = re.compile(
    rf"""(?:({_PASSWORD_NAME})|{_SECRET_NAME})(?:\\*["'])?\s{{0,4}}\Z""", re.IGNORECASE
)
_NAME_WINDOW = 40
_QUOTED_VALUE = re.compile(
    rf"""([:=]\s{{0,4}}(\\*["']){_SCHEME})({_NO_VALUE}(?:(?!\2)(?:\\.|[^\s\\]))+)(?=\2)""", re.IGNORECASE
)
# Shorter than this is a word, not a secret. People choose passwords, so theirs are shorter.
_PASSWORD_FLOOR = 8
_SECRET_FLOOR = 16

# Each with what must be in the text (in small letters) before the pattern is tried.
_KEEP_NAME: list[tuple[str, re.Pattern]] = [
    # a header or an option, without quotes
    (
        "x-api-key",
        re.compile(rf"(\bx-api-key:\s{{0,4}})()({_NO_VALUE}[A-Za-z0-9._/+=-]{{16,}})", re.IGNORECASE),
    ),
    (
        "--",
        re.compile(
            r"((?<!\S)--(?:api-key|(?:access-|auth-)?token|password|secret)[ =])()"
            rf"({_NO_VALUE}[^\s\"'\\-][^\s\"'\\]{{15,}})"
        ),
    ),
    # https://user:password@host
    (
        "@",
        re.compile(rf"(https?://[^/\s:@\"']{{0,64}}:)()({_NO_VALUE}[^/\s@\"']{{1,256}})(?=@[A-Za-z0-9])"),
    ),
]

_SECRET_NAME_RE = re.compile(rf".*(?:({_PASSWORD_NAME})|{_SECRET_NAME})", re.IGNORECASE | re.DOTALL)
_NAMED_VALUE_RE = re.compile(rf"({_SCHEME})({_NO_VALUE}\S+)", re.IGNORECASE)

_ARTIFACT_TAG_RE = re.compile(
    r"<(system-reminder|local-command-caveat|available-deferred-tools|env)"
    r"(?:\s[^>]*)?>.*?</\1>",
    re.DOTALL,
)
_ARTIFACT_OPEN_RE = re.compile(
    r"<(system-reminder|local-command-caveat|available-deferred-tools)"
    r"(?:\s[^>]*)?>.*",
    re.DOTALL,
)
_INTERRUPTED_LITERAL = "[Request interrupted by user for tool use]"
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MARKDOWN_BOLD_ITALIC_RE = re.compile(r"\*{1,2}([^*]+)\*{1,2}")


def strip_system_artifacts(text: str) -> str:
    """Remove runtime-injected artifacts from user-visible text."""
    if not text:
        return text
    text = _ARTIFACT_TAG_RE.sub("", text)
    text = _ARTIFACT_OPEN_RE.sub("", text)
    text = text.replace(_INTERRUPTED_LITERAL, "")
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def strip_markdown_formatting(text: str) -> str:
    """Remove bold and italic Markdown markers."""
    if not text:
        return text
    return _MARKDOWN_BOLD_ITALIC_RE.sub(r"\1", text)


def scrub_text(text: str) -> str:
    """Replace supported secret classes with deterministic placeholders."""
    if not text:
        return text
    for pattern in PATTERNS:
        if pattern is _DATABASE_URL and "://" not in text:
            continue
        text = pattern.sub(_redact, text)
    for hint, pattern in _PREFIXED:
        if hint in text:
            text = pattern.sub(_redact, text)
    text = _scrub_quoted(text)
    lower = text.lower()
    for hint, pattern in _KEEP_NAME:
        if hint in lower:
            text = pattern.sub(_redact_value, text)
    return text


def _scrub_quoted(text: str) -> str:
    """Take the value out of ``api_key = "..."`` and ``"api_key": "..."``, and leave the name and the quotes."""
    out, done = [], 0
    for sign in _ASSIGN.finditer(text):
        if sign.start() < done:
            continue
        said = _NAME_BEFORE.search(text, max(0, sign.start() - _NAME_WINDOW), sign.start())
        value = _QUOTED_VALUE.match(text, sign.start()) if said else None
        if value is None or len(value.group(3)) < (_PASSWORD_FLOOR if said.group(1) else _SECRET_FLOOR):
            continue
        out += [text[done : value.start(3)], _placeholder(value.group(3))]
        done = value.end(3)
    return "".join(out) + text[done:] if out else text


def says_secret(name: object) -> bool:
    """Whether *name* says that the value stored under it is a secret."""
    return isinstance(name, str) and _SECRET_NAME_RE.fullmatch(name) is not None


def scrub_named(name: object, text: str) -> str:
    """Scrub a value that is stored under *name*: a name that says "secret" is enough to take the whole value."""
    text = scrub_text(text)
    said = _SECRET_NAME_RE.fullmatch(name) if isinstance(name, str) else None
    value = _NAMED_VALUE_RE.fullmatch(text) if said else None
    if value is None or len(value.group(2)) < (_PASSWORD_FLOOR if said.group(1) else _SECRET_FLOOR):
        return text
    return value.group(1) + _placeholder(value.group(2))
