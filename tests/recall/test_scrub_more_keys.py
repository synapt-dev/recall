"""Keys the cleaner did not know: fixed prefixes, a name in quotes, and what must stay.

No string here looks like a live key: every one is put together from a prefix and made-up characters.
"""

import json
import random
import re
import string

import pytest

from synapt.recall.scrub import scrub_jsonl
from synapt.scrub import scrub_named, scrub_text

ALNUM = string.ascii_letters + string.digits
URLSAFE = ALNUM + "-_"
HEX = "0123456789abcdef"
UPPER = string.ascii_uppercase + string.digits
DIGITS = string.digits
MARK = re.compile(r"\[REDACTED:[0-9a-f]{8}\]")


def _J(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)


def made(length, alphabet=ALNUM, seed=7):
    """Made-up characters, the same on every run; both ends are letters or digits."""
    rng = random.Random(f"{seed}/{length}/{alphabet}")
    ends = [c for c in alphabet if c.isalnum()]
    middle = "".join(rng.choice(alphabet) for _ in range(length - 2))
    return rng.choice(ends) + middle + rng.choice(ends)


# name: (what stays in front, the prefix, the rest at its shortest)
KEYS = {
    "modal id": ("", "ak-", made(22)),
    "modal secret": ("", "as-", made(22)),
    "openai service account": ("", "sk-svcacct-", made(100, URLSAFE)),
    "openai admin": ("", "sk-admin-", made(100, URLSAFE)),
    "openrouter": ("", "sk-or-", "v1-" + made(64, HEX)),
    "langfuse": ("", "sk-lf-", "-".join(made(n, HEX) for n in (8, 4, 4, 4, 12))),
    "google": ("", "AIza", made(35, URLSAFE)),
    "stripe live": ("", "sk_live_", made(24)),
    "stripe test": ("", "sk_test_", made(24)),
    "stripe restricted live": ("", "rk_live_", made(24)),
    "stripe restricted test": ("", "rk_test_", made(24)),
    "stripe prod": ("", "sk_prod_", made(24)),
    "stripe restricted prod": ("", "rk_prod_", made(24)),
    "elevenlabs": ("", "sk_", made(48, HEX)),
    "aws short-lived": ("", "ASIA", made(16, UPPER)),
    "aws bedrock": ("", "ABSK", made(110) + "="),
    "github user": ("", "ghu_", made(36)),
    "github refresh": ("", "ghr_", made(36)),
    "gitlab personal": ("", "glpat-", made(20)),
    "gitlab personal, new form": ("", "glpat-", made(27, URLSAFE) + ".01." + made(9)),
    "gitlab deploy": ("", "gldt-", made(20)),
    "gitlab runner": ("", "glrt-", made(20)),
    "gitlab trigger": ("", "glptt-", made(40, HEX)),
    "gitlab job": ("", "glcbt-", made(20)),
    "slack webhook": ("https://", "hooks.slack.com/", "services/" + "/".join((made(9, UPPER), made(9, UPPER), made(24)))),
    "slack workflow": ("https://", "hooks.slack.com/", "workflows/" + "/".join((made(9, UPPER), made(9, UPPER), made(24)))),
    "slack trigger": ("https://", "hooks.slack.com/", "triggers/" + "/".join((made(9, UPPER), made(13, DIGITS), made(32)))),
    "discord webhook": ("https://", "discord.com/api/webhooks/", made(18, DIGITS) + "/" + made(68, URLSAFE)),
    "discord webhook, old host": ("https://", "discordapp.com/api/webhooks/", made(18, DIGITS) + "/" + made(68, URLSAFE)),
    "groq": ("", "gsk_", made(40)),
    "xai": ("", "xai-", made(80)),
    "perplexity": ("", "pplx-", made(48)),
    "replicate": ("", "r8_", made(37)),
    "nvidia": ("", "nvapi-", made(64, URLSAFE)),
    "langsmith": ("", "lsv2_", "pt_" + made(32, HEX) + "_" + made(10, HEX)),
    "databricks": ("", "dapi", made(32, HEX)),
    "linear": ("", "lin_api_", made(40)),
    "notion": ("", "ntn_", made(11, DIGITS) + made(35)),
    "sendgrid": ("", "SG.", made(22, URLSAFE) + "." + made(43, URLSAFE)),
    "azure storage": ("", "AccountKey=", made(86, ALNUM + "+/") + "=="),
    "telegram": (made(10, DIGITS), ":A", made(34, URLSAFE)),
    "digitalocean personal": ("", "dop_v1_", made(64, HEX)),
    "digitalocean oauth": ("", "doo_v1_", made(64, HEX)),
    "digitalocean refresh": ("", "dor_v1_", made(64, HEX)),
    "vault": ("", "hvs.", made(95, URLSAFE)),
    "tailscale": ("", "tskey-", "auth-" + made(12) + "-" + made(32)),
    "cloudflare user": ("", "cfut_", made(48)),
    "cloudflare account": ("", "cfat_", made(48)),
    "resend": ("", "re_", made(8) + "_" + made(24)),
    "posthog": ("", "phx_", made(43)),
    "wandb": ("", "wandb_v1_", made(27) + "_" + made(49)),
    "docker": ("", "dckr_pat_", made(27, URLSAFE)),
    "figma": ("", "figp_", made(40)),
    "pypi with a hyphen": ("", "pypi-", "AgEI" + made(10) + "-" + made(120, URLSAFE)),
}


@pytest.mark.parametrize("name", KEYS)
@pytest.mark.parametrize("around", ["see {} here", '("{}")', "x={};", r"first line\n{}\n", "{}"])
def test_a_key_with_a_fixed_prefix_goes_whole(name, around):
    front, prefix, rest = KEYS[name]
    result = scrub_text(around.format(front + prefix + rest))
    assert MARK.search(result)
    left = MARK.sub("", result)
    assert not any(rest[i : i + 6] in left for i in range(len(rest) - 5))
    assert scrub_text(result) == result


@pytest.mark.parametrize("name", [n for n in KEYS if n not in ("aws short-lived", "azure storage", "databricks", "telegram")])
def test_a_longer_key_of_the_same_kind_goes_whole(name):
    front, prefix, rest = KEYS[name]
    more = rest.rstrip("=") + made(12, HEX, seed=8)
    assert MARK.fullmatch(scrub_text(front + prefix + more).removeprefix(front))


# Telegram begins with its number; the others are older rules without a start, or a host that may follow a label.
NO_START = ("telegram", "pypi with a hyphen", "github user", "github refresh", "slack webhook", "slack workflow", "slack trigger")
NO_START += ("discord webhook", "discord webhook, old host")


@pytest.mark.parametrize("name", [n for n in KEYS if n not in NO_START])
def test_a_prefix_in_the_middle_of_a_word_is_no_key(name):
    _, prefix, rest = KEYS[name]
    text = "word" + prefix + rest
    if name == "elevenlabs":
        text = "ta" + text
    assert scrub_text(text) == text


V = made(24)
P = "hunt!er2x"
QUOTED = {
    "json": ('{"api_key": "%s"}', V),
    "json, no space": ('{"client_secret":"%s"}', V),
    "json in json": (r'{\"api_key\": \"%s\"}', V),
    "json in json in json": (r"\\\"secret_key\\\": \\\"%s\\\"", V),
    "api secret": ('{"api_secret": "%s"}', V),
    "private key by name": ('{"private_key": "%s"}', V),
    "authorization": ('{"Authorization": "%s"}', V),
    "x-api-key": ('{"x-api-key": "%s"}', V),
    "camel case": ("apiKey: '%s'", V),
    "space before the sign": ('api_key = "%s"', V),
    "python dict": ("{'access_token': '%s'}", V),
    "bare token": ('{"token": "%s"}', V),
    "bare secret": ('{"secret": "%s"}', V),
    "name with a start": ('{"stripe_secret_key": "%s"}', V),
    "password": ('{"password": "%s"}', P),
    "password with a start": ('{"db_password":"%s"}', P),
    "passphrase": ('passphrase = "%s"', P),
    "password with an escaped quote": (r'{"password": "%s"}', r"a\"b" + P),
}


@pytest.mark.parametrize("name", QUOTED)
def test_a_value_under_a_secret_name_goes_and_the_name_stays(name):
    form, value = QUOTED[name]
    result = scrub_text(form % value)
    assert MARK.sub("%s", result) == form
    assert scrub_text(result) == result
    if form.startswith('{"'):
        json.loads(result)


def test_the_scheme_stays_beside_the_key():
    result = scrub_text('{"Authorization": "Bearer %s"}' % V)
    assert MARK.sub("%s", result) == '{"Authorization": "Bearer %s"}'


def test_two_values_in_one_line():
    result = scrub_text('{"api_key": "%s", "user": "ann", "password": "%s"}' % (V, P))
    assert MARK.sub("%s", result) == '{"api_key": "%s", "user": "ann", "password": "%s"}'


def test_a_secret_inside_another_value():
    form = """{"cmd": "login(password = '%s')"}"""
    assert MARK.sub("%s", scrub_text(form % P)) == form


@pytest.mark.parametrize(
    "form",
    ["curl -H x-api-key: %s url", "run --token %s now", "run --api-key=%s now", "clone https://user:%s@host.example/x"],
)
def test_a_value_without_quotes(form):
    result = scrub_text(form % V)
    assert MARK.sub("%s", result) == form
    assert scrub_text(result) == result


def test_the_quote_around_a_command_stays():
    line = _J({"cmd": "export MY_TOKEN=" + V})
    result = scrub_text(line)
    assert V not in result
    assert MARK.search(json.loads(result)["cmd"])


@pytest.mark.parametrize(
    "text",
    [
        "break-even-analysis-for-the-new-plan",
        "peak-memory-usage-of-the-first-run",
        "a branch fix/speak-to-agent-bracketed-paste",
        "ak-is-not-a-key-when-words-follow-it",
        "render-as-internationalization",
        "use-as-representativeSample",
        '{"primary_key": "customer_id_and_more_text"}',
        '{"cache_key": "%s"}' % made(40, HEX),
        '{"token_count": "12345678901234567890"}',
        '{"next_page_token": "%s"}' % made(24),
        '{"session": "e43f3562-50f4-47a6-9776-b91128013f84"}',
        '{"api_key": "${OPENAI_API_KEY_FROM_ENV}"}',
        '{"api_key": "{{ secrets.OPENAI_API_KEY }}"}',
        '{"api_key": "{{secrets.OPENAI_API_KEY}}"}',
        '{"api_key": "%(api_key_from_the_file)s"}',
        "run --token=process.env.THE_NAME_OF_IT now",
        "run --token=os.environ.get(THE_NAME_OF_IT) now",
        'api_key = os.environ["OPENAI_API_KEY"]',
        'password="$(cat /run/some/file)"',
        '{"password": "<your-password-here>"}',
        '{"password": "short"}',
        '{"password": "eight words are a sentence, not a password"}',
        'passphrase = "one two three four five six"',
        "commit " + made(40, HEX),
        "http://localhost:3000/@scope/pkg",
        "https://example.com:8080/a@b",
        "--token-budget 100000000000000000000",
        "SG.md and AIza and dapi and re_run_all_of_the_tests",
    ],
)
def test_what_is_no_secret_stays(text):
    assert scrub_text(text) == text


@pytest.mark.parametrize(
    "text",
    ['api_key="' + "\\" * 50_000, 'api_key="' * 10_000, "https://a:" * 20_000, "token =   " * 20_000, "glpat-" + "a." * 50_000],
    ids=["backslashes", "names", "urls", "spaces", "dots"],
)
def test_a_text_made_to_be_slow_ends(text):
    assert scrub_text(text)


@pytest.mark.parametrize("rest", ["abcdefghijklmnopqrst7", "7abcdefghijklmnopqrst", "abcdefghijKlmnopqrstU"])
def test_an_as_key_needs_a_digit_or_two_capitals(rest):
    assert MARK.fullmatch(scrub_text("as-" + rest))


BY_NAME = {
    "a field": {"api_key": V},
    "a field further in": {"config": {"client_secret": V}},
    "a list": {"api_key": [V, V]},
    "a header": {"headers": {"Authorization": "Bearer " + V}},
    "JSON in a text": {"content": _J({"api_key": V, "note": "ghp_" + made(36)})},
    "JSON in JSON": {"content": _J({"body": _J({"api_key": V})})},
    "a password": {"password": V[:12]},
}


@pytest.mark.parametrize("way", ["input", "toolUseResult"])
@pytest.mark.parametrize("shape", BY_NAME)
def test_a_value_known_by_its_name_alone_is_taken_out_of_a_transcript(tmp_path, shape, way):
    given = BY_NAME[shape]
    content = [{"type": "tool_use", "id": "toolu_1", "name": "Call", "input": given}] if way == "input" else "hi"
    line = {"type": "assistant", "message": {"role": "assistant", "content": content}}
    path = tmp_path / "t.jsonl"
    path.write_text(_J(line if way == "input" else {**line, "toolUseResult": given}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = path.read_text(encoding="utf-8")
    assert V[:12] not in after and "[REDACTED:" in after
    kept = json.loads(after)
    kept = kept["message"]["content"][0]["input"] if way == "input" else kept["toolUseResult"]
    assert list(kept) == list(given)


def test_a_name_reaches_only_its_own_value(tmp_path):
    path = tmp_path / "t.jsonl"
    given = {"api_key": {"note": V}, "primary_key": V, "after": V}
    path.write_text(_J({"type": "user", "toolUseResult": given}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    assert json.loads(path.read_text(encoding="utf-8"))["toolUseResult"] == given


@pytest.mark.parametrize("who", ["user", "assistant", "commentary"])
def test_a_private_key_in_several_blocks_of_a_codex_message_is_taken_out(tmp_path, who):
    from synapt.recall.codex import parse_codex_transcript

    begin, end = "-----BEGIN PRIVATE" + " KEY-----", "-----END PRIVATE" + " KEY-----"

    def said(role, *texts, **more):
        kind = "input_text" if role == "user" else "output_text"
        return {"type": "response_item", "timestamp": "2026-01-01T00:00:00Z", "payload": {
            "type": "message", "role": role, "content": [{"type": kind, "text": t} for t in texts], **more}}

    parts = ["see " + begin, V, end + " after"]
    lines = [{"type": "session_meta", "payload": {"id": "s1"}}]
    lines.append({"type": "response_item", "payload": {"type": "reasoning", "summary": [], "content": None}})  # as Codex writes it
    lines.append(said("user", *(parts if who == "user" else ["a question"])))
    if who == "commentary":
        lines.append(said("assistant", *parts, phase="commentary"))
    lines.append(said("assistant", *(parts if who == "assistant" else ["an answer"])))
    path = tmp_path / "rollout-2026-01-01T00-00-00-s1.jsonl"
    path.write_text("".join(_J(line) + "\n" for line in lines), encoding="utf-8")
    chunks = _J([c.to_dict() for c in parse_codex_transcript(path)])
    assert V not in chunks and "see " in chunks and " after" in chunks


class TestScrubNamed:
    @pytest.mark.parametrize("name", ["api_key", "apiKey", "x-api-key", "AWS_SECRET_ACCESS_KEY", "token", "db_password"])
    def test_a_secret_name_takes_the_value(self, name):
        assert MARK.fullmatch(scrub_named(name, V))

    def test_the_scheme_stays(self):
        assert MARK.sub("%s", scrub_named("Authorization", "Bearer " + V)) == "Bearer %s"

    def test_a_password_may_be_short(self):
        assert MARK.fullmatch(scrub_named("password", P))
        assert scrub_named("api_key", P) == P

    @pytest.mark.parametrize("name", ["token_count", "primary_key", "cache_key", "file_path", "nextPageToken", "", None, 3])
    def test_another_name_leaves_it(self, name):
        assert scrub_named(name, V) == V

    @pytest.mark.parametrize("value", ["${MY_API_KEY_FROM_ENV}", "the key is in the safe at home", "", "[REDACTED:0123abcd]"])
    def test_what_is_no_value_stays(self, value):
        assert scrub_named("api_key", value) == value

    def test_the_text_rules_hold_under_any_name(self):
        assert scrub_named("command", "echo ghp_" + made(36)) != "echo ghp_" + made(36)

    def test_the_same_secret_has_the_same_mark_as_in_a_text(self):
        assert scrub_named("api_key", V) in scrub_text('{"api_key": "%s"}' % V)


@pytest.mark.parametrize("own", ["# AGENTS.md\n", "<permissions>\n", "<environment_context>\n"])
def test_a_key_begun_in_a_block_that_codex_added_does_not_cut_what_the_user_said(tmp_path, own):
    from synapt.recall.codex import parse_codex_transcript

    begin, end = ("-" * 5 + word + " PRIVATE KEY" + "-" * 5 for word in ("BEGIN", "END"))
    path = tmp_path / "rollout.jsonl"
    path.write_text("".join(_J(line) + "\n" for line in [
        {"type": "session_meta", "timestamp": "2026-01-01T00:00:00Z", "payload": {"id": "s"}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:01Z", "payload": {
            "type": "message", "role": "user", "content": [
                {"type": "input_text", "text": own + "a key starts with " + begin},
                {"type": "input_text", "text": f"why does my marigold file end with {end}"}]}},
        {"type": "response_item", "timestamp": "2026-01-01T00:00:02Z", "payload": {
            "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "so it does"}]}},
    ]), encoding="utf-8")
    chunks = parse_codex_transcript(path)
    assert "why does my marigold file end with" in chunks[0].user_text
    assert "a key starts with" not in chunks[0].user_text
