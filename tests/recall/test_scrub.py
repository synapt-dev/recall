"""Tests for synapt.recall.scrub — secret detection and redaction."""

import json
import random
import re
import sqlite3
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from synapt.recall.scrub import scrub_jsonl, scrub_text


# ---------------------------------------------------------------------------
# Token prefix patterns
# ---------------------------------------------------------------------------

class TestTokenPrefixes:
    """Known token prefixes should always be redacted."""

    def test_anthropic_key(self):
        text = "my key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz"
        result = scrub_text(text)
        assert "sk-ant-" not in result
        assert "[REDACTED:" in result

    def test_openai_project_key(self):
        text = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
        result = scrub_text(text)
        assert "sk-proj-" not in result
        assert "[REDACTED:" in result

    def test_openai_legacy_key(self):
        text = "sk-abcdefghijklmnopqrstuvwxyz123456"
        result = scrub_text(text)
        assert "sk-" not in result
        assert "[REDACTED:" in result

    def test_huggingface_token(self):
        text = "HF_TOKEN=hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"
        result = scrub_text(text)
        assert "hf_" not in result
        assert "[REDACTED:" in result

    def test_github_pat(self):
        text = "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn"
        result = scrub_text(text)
        assert "ghp_" not in result
        assert "[REDACTED:" in result

    def test_github_oauth(self):
        text = "gho_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn"
        result = scrub_text(text)
        assert "gho_" not in result

    def test_github_fine_grained_pat(self):
        text = "github_pat_11ABCDEF0aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890"
        result = scrub_text(text)
        assert "github_pat_" not in result
        assert "[REDACTED:" in result

    def test_slack_bot_token(self):
        text = "SLACK_BOT_TOKEN=xoxb-123456789012-123456789012-abcdefghij"
        result = scrub_text(text)
        assert "xoxb-" not in result
        assert "[REDACTED:" in result

    def test_slack_user_token(self):
        text = "xoxp-123456789012-123456789012-abcdefghij"
        result = scrub_text(text)
        assert "xoxp-" not in result

    def test_slack_app_token(self):
        text = "xapp-1-A0123456789-1234567890123-abcdefabcdef"
        result = scrub_text(text)
        assert "xapp-" not in result

    def test_pypi_token(self):
        text = "pypi-AgEIcHlwaS5vcmcCJGNmNTI5MjczLTljYWYtNDdlOS1hMWYwLWVjM2FjY2MwY2M5OQ"
        result = scrub_text(text)
        assert "pypi-" not in result
        assert "[REDACTED:" in result

    def test_modal_token(self):
        text = "ak-abcdefghijklmnopqrstuvwxyz"
        result = scrub_text(text)
        assert "ak-" not in result
        assert "[REDACTED:" in result

    def test_aws_access_key(self):
        text = "AKIAIOSFODNN7EXAMPLE"
        result = scrub_text(text)
        assert "AKIA" not in result
        assert "[REDACTED:" in result

    def test_supabase_personal_access_token_bare(self):
        """sbp_ + 40 hex chars, per supabase.com/docs/reference/cli
        (the CLI's own masked example is sbp_ followed by 40 asterisks). A BARE
        token with no NAME= context must be caught -- that's the gap this fixes.
        Built at runtime, not as a literal: GitHub's own push protection
        matches the sbp_+40-hex SHAPE regardless of whether the value is real,
        so a literal invented token of this exact shape gets blocked on push."""
        fake_hex = ("0123456789abcdef" * 3)[:40]
        text = f"sbp_{fake_hex}"
        result = scrub_text(text)
        assert fake_hex not in result
        assert "[REDACTED:" in result

    def test_npm_access_token_bare(self):
        """npm_ prefix (github.blog's 2021 npm token-format
        announcement); exact length is not documented anywhere primary, so this
        matches the codebase's own open-floor convention (see hf_/ghp_ above)
        rather than inventing an exact length."""
        text = "npm_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789"
        result = scrub_text(text)
        assert "npm_aBcD" not in result
        assert "[REDACTED:" in result

    def test_runpod_scoped_api_key_bare(self):
        """rpa_ prefix, documented at runpod.io/blog/scoped-api-keys-runpod
        for NEW scoped keys only -- legacy RunPod keys have no documented prefix
        and are explicitly NOT covered (see the near-miss test below)."""
        text = "rpa_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456"
        result = scrub_text(text)
        assert "rpa_ABCD" not in result
        assert "[REDACTED:" in result


# ---------------------------------------------------------------------------
# Structured secrets
# ---------------------------------------------------------------------------

class TestStructuredSecrets:

    def test_bearer_token(self):
        text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"
        result = scrub_text(text)
        assert "eyJhbG" not in result
        assert "[REDACTED:" in result

    def test_pem_private_key(self):
        text = "-----BEGIN RSA PRIVATE KEY-----"
        result = scrub_text(text)
        assert "PRIVATE KEY" not in result
        assert "[REDACTED:" in result

    def test_pem_ec_private_key(self):
        text = "-----BEGIN EC PRIVATE KEY-----"
        result = scrub_text(text)
        assert "PRIVATE KEY" not in result

    def test_pem_full_block(self):
        text = textwrap.dedent("""\
            -----BEGIN RSA PRIVATE KEY-----
            MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQC7
            -----END RSA PRIVATE KEY-----""")
        result = scrub_text(text)
        assert "MIIEvg" not in result
        assert "PRIVATE KEY" not in result
        assert "[REDACTED:" in result

    def test_bearer_with_base64_chars(self):
        text = "Authorization: Bearer dXNlcjpwYXNz/d29yZA+foo=="
        result = scrub_text(text)
        assert "dXNlcjpwYXNz" not in result
        assert "[REDACTED:" in result

    def test_jwt_token(self):
        text = "token: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        result = scrub_text(text)
        assert "eyJhbG" not in result
        assert "[REDACTED:" in result

    def test_authorization_key_header(self):
        """fal.ai style: Authorization: Key uuid:hex"""
        text = 'Authorization: Key 974a80a2-f836-4942-8bb9-07c215e5c404:e1b0ba4aca5aa0be5563e6c185397aeb'
        result = scrub_text(text)
        assert "974a80a2" not in result
        assert "[REDACTED:" in result

    def test_authorization_basic_header(self):
        text = "Authorization: Basic dXNlcm5hbWU6cGFzc3dvcmQ="
        result = scrub_text(text)
        assert "dXNlcm5hbWU" not in result
        assert "[REDACTED:" in result

    def test_authorization_token_header(self):
        text = "Authorization: Token abc123def456ghi789jkl012"
        result = scrub_text(text)
        assert "abc123def" not in result
        assert "[REDACTED:" in result

    def test_postgres_connection_string(self):
        text = "DATABASE_URL=postgres://myuser:s3cr3tP4ss@db.example.com:5432/mydb"
        result = scrub_text(text)
        assert "s3cr3tP4ss" not in result
        assert "[REDACTED:" in result

    def test_mongodb_connection_string(self):
        text = "MONGO_URI=mongodb+srv://admin:hunter2@cluster0.abc123.mongodb.net/db"
        result = scrub_text(text)
        assert "hunter2" not in result
        assert "[REDACTED:" in result

    def test_redis_connection_string(self):
        text = "REDIS_URL=redis://:mypassword@redis.example.com:6379/0"
        result = scrub_text(text)
        assert "mypassword" not in result
        assert "[REDACTED:" in result


# ---------------------------------------------------------------------------
# Env var assignments
# ---------------------------------------------------------------------------

class TestEnvVarAssignments:

    def test_token_equals(self):
        text = "HF_TOKEN=hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"
        result = scrub_text(text)
        # Both the env var pattern and the hf_ prefix should catch this
        assert "hf_aBcD" not in result

    def test_api_key_quoted(self):
        text = 'export OPENAI_API_KEY="sk-proj-abc123def456ghi789"'
        result = scrub_text(text)
        assert "sk-proj-" not in result

    def test_password_assignment(self):
        text = "DB_PASSWORD=supersecretpassword123"
        result = scrub_text(text)
        assert "supersecretpassword123" not in result

    def test_secret_with_colon(self):
        text = "API_SECRET: my_long_secret_value_here"
        result = scrub_text(text)
        assert "my_long_secret_value_here" not in result

    def test_access_key_assignment(self):
        text = "AWS_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE"
        result = scrub_text(text)
        assert "AKIAIOSFODNN7EXAMPLE" not in result

    def test_secret_key_assignment(self):
        text = "SECRET_KEY=django-insecure-abc123def456ghi789jkl012"
        result = scrub_text(text)
        assert "django-insecure" not in result
        assert "[REDACTED:" in result

    def test_aws_secret_access_key(self):
        text = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        result = scrub_text(text)
        assert "wJalrXUtnFEMI" not in result

    def test_fal_key(self):
        """The exact FAL_KEY that leaked in production — issue #63."""
        text = 'export FAL_KEY="974a80a2-f836-4942-8bb9-07c215e5c404:e1b0ba4aca5aa0be5563e6c185397aeb"'
        result = scrub_text(text)
        assert "974a80a2" not in result
        assert "e1b0ba4a" not in result
        assert "[REDACTED:" in result

    def test_fal_key_unquoted(self):
        text = "FAL_KEY=974a80a2-f836-4942-8bb9-07c215e5c404:e1b0ba4aca5aa0be5563e6c185397aeb"
        result = scrub_text(text)
        assert "974a80a2" not in result
        assert "[REDACTED:" in result

    def test_stripe_key(self):
        # Use a clearly-fake key to avoid GitHub push protection
        text = "STRIPE_KEY=sk_fake_XXXXXXXXXXXXXXXXXXXX1234"
        result = scrub_text(text)
        assert "sk_fake_" not in result
        assert "[REDACTED:" in result

    def test_encryption_key(self):
        text = "ENCRYPTION_KEY=aGVsbG93b3JsZGhlbGxvd29ybGQ="
        result = scrub_text(text)
        assert "aGVsbG93" not in result
        assert "[REDACTED:" in result

    def test_credential_assignment(self):
        text = "GCP_CREDENTIAL=long-credential-value-here-12345"
        result = scrub_text(text)
        assert "long-credential" not in result
        assert "[REDACTED:" in result

    def test_auth_assignment(self):
        text = "GITHUB_AUTH=ghp_abc123def456ghi789jkl012mno345pqr678"
        result = scrub_text(text)
        assert "ghp_abc123" not in result
        assert "[REDACTED:" in result

    def test_passphrase_assignment(self):
        text = "GPG_PASSPHRASE=my-super-secret-passphrase-2026"
        result = scrub_text(text)
        assert "my-super-secret" not in result
        assert "[REDACTED:" in result

    def test_grep_output_fal_key(self):
        """Grep output showing FAL_KEY in .zshrc — the actual leak scenario."""
        text = '16:export FAL_KEY=974a80a2-f836-4942-8bb9-07c215e5c404:e1b0ba4aca5aa0be5563e6c185397aeb'
        result = scrub_text(text)
        assert "974a80a2" not in result
        assert "[REDACTED:" in result


# ---------------------------------------------------------------------------
# Deterministic hashing
# ---------------------------------------------------------------------------

class TestDeterministic:

    def test_same_secret_same_placeholder(self):
        secret = "hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"
        r1 = scrub_text(f"first: {secret}")
        r2 = scrub_text(f"second: {secret}")
        # Extract the [REDACTED:xxxx] placeholders
        import re
        matches1 = re.findall(r"\[REDACTED:\w+\]", r1)
        matches2 = re.findall(r"\[REDACTED:\w+\]", r2)
        assert matches1 == matches2

    def test_different_secrets_different_placeholders(self):
        r1 = scrub_text("hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ")
        r2 = scrub_text("hf_ZyXwVuTsRqPoNmLkJiHgFeDcBa")
        assert "[REDACTED:" in r1
        assert "[REDACTED:" in r2
        assert r1 != r2


# ---------------------------------------------------------------------------
# Non-secrets preserved
# ---------------------------------------------------------------------------

class TestPreservation:

    def test_normal_text_unchanged(self):
        text = "This is a normal conversation about code."
        assert scrub_text(text) == text

    def test_short_token_like_string_unchanged(self):
        # "sk-" followed by fewer than 20 chars should not match
        text = "sk-short"
        assert scrub_text(text) == text

    def test_code_snippet_unchanged(self):
        text = "def hello():\n    return 'world'"
        assert scrub_text(text) == text

    def test_file_paths_unchanged(self):
        text = "src/synapt/recall/core.py:201"
        assert scrub_text(text) == text

    def test_empty_string(self):
        assert scrub_text("") == ""

    def test_none_like_empty(self):
        # scrub_text handles empty/falsy gracefully
        assert scrub_text("") == ""

    def test_git_sha_unchanged(self):
        # 40-char hex SHA should NOT be caught (no token prefix)
        text = "commit a5d520d1234567890abcdef1234567890abcdef"
        assert scrub_text(text) == text

    def test_uuid_unchanged(self):
        text = "session e43f3562-50f4-47a6-9776-b91128013f84"
        assert scrub_text(text) == text

    def test_token_type_not_redacted(self):
        # _TOKEN followed by a letter should NOT match (e.g., TOKEN_TYPE)
        text = "ACCESS_TOKEN_TYPE=bearer"
        assert scrub_text(text) == text

    def test_secret_manager_not_redacted(self):
        text = "AWS_SECRET_MANAGER_ARN=arn:aws:sm:us-east-1"
        assert scrub_text(text) == text

    def test_task_hyphen_not_redacted(self):
        # "task-" contains "sk-" but should NOT match (no word boundary)
        text = "task-managementServiceHandlerForUsers2026"
        assert scrub_text(text) == text

    def test_flask_hyphen_not_redacted(self):
        text = "flask-restfulApplicationFactorySetup"
        assert scrub_text(text) == text

    def test_primary_key_not_redacted(self):
        """PRIMARY_KEY=id is too short to match the 8-char minimum."""
        text = "PRIMARY_KEY=id"
        assert scrub_text(text) == text

    def test_foreign_key_not_redacted(self):
        text = "FOREIGN_KEY=user_id"
        # 7 chars — just under the minimum
        assert scrub_text(text) == text

    def test_key_name_not_redacted(self):
        """_KEY followed by a letter should not match (e.g., KEY_NAME)."""
        text = "CACHE_KEY_NAME=user_sessions"
        assert scrub_text(text) == text

    def test_jwt_like_short_not_redacted(self):
        """Short eyJ strings that aren't real JWTs should pass through."""
        text = "eyJhbG.short.x"
        assert scrub_text(text) == text

    def test_url_without_creds_not_redacted(self):
        """postgres:// URL without user:pass should not match."""
        text = "postgres://localhost:5432/mydb"
        assert scrub_text(text) == text

    def test_supabase_short_token_not_redacted(self):
        """Precision: sbp_ followed by fewer than 40 hex chars
        (e.g. a truncated example in a doc, or the word appearing as a prefix
        of something else) must not match -- 40 is the documented length, not
        a floor."""
        text = "sbp_deadbeef"
        assert scrub_text(text) == text

    def test_npm_prose_not_redacted(self):
        """Precision: 'npm_' is a real string that appears in prose
        (package names, env var names) without being a token -- too short to
        pass the floor should stay untouched."""
        text = "npm_config_registry is set in .npmrc"
        assert scrub_text(text) == text

    def test_runpod_legacy_key_bare_still_uncovered(self):
        """The actual limitation -- a BARE legacy RunPod key (no
        rpa_ prefix, no NAME= context) has no documented shape to key a
        pattern off, so it passes through untouched. This is the honest,
        tested boundary of what this fix covers, not a silent gap."""
        text = "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6"
        assert scrub_text(text) == text

    def test_http_url_not_redacted(self):
        """Regular HTTP URLs should not match connection string pattern."""
        text = "https://example.com/api/v1"
        assert scrub_text(text) == text

    def test_authorization_no_value_not_redacted(self):
        """Authorization header without a long-enough value should pass."""
        text = "Authorization: Bearer short"
        assert scrub_text(text) == text


# ---------------------------------------------------------------------------
# scrub_jsonl
# ---------------------------------------------------------------------------

class TestScrubJsonl:

    def test_roundtrip(self, tmp_path):
        src = tmp_path / "test.jsonl"
        entries = [
            {
                "type": "human",
                "message": {
                    "content": "my token is hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"
                },
                "timestamp": "2026-03-02T10:00:00Z",
            },
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": "I see your token sk-ant-api03-abcdefghijklmnopqrstuvwxyz"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "export HF_TOKEN=hf_secret12345678901234"}},
                    ]
                },
            },
        ]
        src.write_text("\n".join(json.dumps(e) for e in entries) + "\n")

        dst = tmp_path / "scrubbed.jsonl"
        scrub_jsonl(src, dst)

        scrubbed = dst.read_text()
        assert "hf_aBcD" not in scrubbed
        assert "sk-ant-" not in scrubbed
        assert "hf_secret" not in scrubbed
        assert "[REDACTED:" in scrubbed

        # Verify it's still valid JSONL
        for line in scrubbed.strip().split("\n"):
            json.loads(line)

    def test_inplace(self, tmp_path):
        src = tmp_path / "test.jsonl"
        src.write_text(json.dumps({
            "type": "human",
            "message": {"content": "token hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"},
        }) + "\n")

        result = scrub_jsonl(src)
        assert result == src
        assert "hf_aBcD" not in src.read_text()

    def test_malformed_lines_scrubbed(self, tmp_path):
        """Malformed JSON lines should still have secrets scrubbed."""
        src = tmp_path / "test.jsonl"
        src.write_text(
            "broken json with hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ\n"
            + json.dumps({"type": "human", "message": {"content": "clean"}}) + "\n"
        )

        dst = tmp_path / "out.jsonl"
        scrub_jsonl(src, dst)

        lines = dst.read_text().strip().split("\n")
        assert "hf_aBcD" not in lines[0]
        assert "[REDACTED:" in lines[0]
        assert json.loads(lines[1])["message"]["content"] == "clean"

    def test_thinking_block_scrubbed(self, tmp_path):
        """Secrets inside thinking blocks should be scrubbed."""
        src = tmp_path / "test.jsonl"
        entry = {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "The user's token is hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ",
                    }
                ]
            },
        }
        src.write_text(json.dumps(entry) + "\n")

        dst = tmp_path / "out.jsonl"
        scrub_jsonl(src, dst)

        result = json.loads(dst.read_text().strip())
        thinking = result["message"]["content"][0]["thinking"]
        assert "hf_aBcD" not in thinking
        assert "[REDACTED:" in thinking

    def test_nested_tool_input_scrubbed(self, tmp_path):
        """Secrets in nested tool_use input dicts should be scrubbed."""
        src = tmp_path / "test.jsonl"
        entry = {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "name": "Bash",
                        "input": {
                            "command": "curl -H 'Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig'",
                            "env": {"HF_TOKEN": "hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ"},
                        },
                    }
                ]
            },
        }
        src.write_text(json.dumps(entry) + "\n")

        dst = tmp_path / "out.jsonl"
        scrub_jsonl(src, dst)

        result = json.loads(dst.read_text().strip())
        inp = result["message"]["content"][0]["input"]
        assert "eyJhbG" not in inp["command"]
        assert "hf_aBcD" not in inp["env"]["HF_TOKEN"]
        assert "[REDACTED:" in inp["command"]
        assert "[REDACTED:" in inp["env"]["HF_TOKEN"]

    def test_tool_result_content_scrubbed(self, tmp_path):
        """Secrets in tool_result content blocks should be scrubbed."""
        src = tmp_path / "test.jsonl"
        entry = {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "content": [
                            {"type": "text", "text": "Found key: sk-ant-api03-abcdefghijklmnopqrstuvwxyz"},
                        ],
                    }
                ]
            },
        }
        src.write_text(json.dumps(entry) + "\n")

        dst = tmp_path / "out.jsonl"
        scrub_jsonl(src, dst)

        result = json.loads(dst.read_text().strip())
        text = result["message"]["content"][0]["content"][0]["text"]
        assert "sk-ant-" not in text
        assert "[REDACTED:" in text

    def test_tool_result_string_content_scrubbed(self, tmp_path):
        """Tool results with plain string content should be scrubbed."""
        src = tmp_path / "test.jsonl"
        entry = {
            "type": "assistant",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "content": "Error: invalid token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn",
                    }
                ]
            },
        }
        src.write_text(json.dumps(entry) + "\n")

        dst = tmp_path / "out.jsonl"
        scrub_jsonl(src, dst)

        result = json.loads(dst.read_text().strip())
        content = result["message"]["content"][0]["content"]
        assert "ghp_" not in content
        assert "[REDACTED:" in content


# ---------------------------------------------------------------------------
# System artifact stripping
# ---------------------------------------------------------------------------

from synapt.recall.scrub import strip_system_artifacts


class TestStripSystemArtifacts:
    """strip_system_artifacts removes Claude Code injected tags."""

    def test_removes_system_reminder(self):
        text = "Hello\n<system-reminder>\nDo not respond.\n</system-reminder>\nWorld"
        assert strip_system_artifacts(text) == "Hello\n\nWorld"

    def test_removes_local_command_caveat(self):
        text = "<local-command-caveat>Caveat: messages below</local-command-caveat>Fix the bug"
        assert strip_system_artifacts(text) == "Fix the bug"

    def test_removes_available_deferred_tools(self):
        text = "Start\n<available-deferred-tools>\nTool1\nTool2\n</available-deferred-tools>\nEnd"
        assert strip_system_artifacts(text) == "Start\n\nEnd"

    def test_removes_env_block(self):
        text = "Intro\n<env>PATH=/usr/bin</env>\nBody"
        assert strip_system_artifacts(text) == "Intro\n\nBody"

    def test_removes_interrupted_marker(self):
        text = "Some text [Request interrupted by user for tool use] more text"
        assert strip_system_artifacts(text) == "Some text  more text"

    def test_preserves_normal_text(self):
        text = "This is a normal message with <b>html</b> tags."
        assert strip_system_artifacts(text) == text

    def test_multiple_tags(self):
        text = (
            "<system-reminder>A</system-reminder>"
            "Real content"
            "<local-command-caveat>B</local-command-caveat>"
            " more content"
        )
        assert strip_system_artifacts(text) == "Real content more content"

    def test_empty_string(self):
        assert strip_system_artifacts("") == ""

    def test_collapses_blank_lines(self):
        text = "A\n\n\n\n\nB"
        assert strip_system_artifacts(text) == "A\n\nB"

    def test_strips_leading_trailing_whitespace(self):
        text = "  \n<system-reminder>noise</system-reminder>\n  Hello  \n  "
        assert strip_system_artifacts(text) == "Hello"

    def test_tag_with_attributes(self):
        text = '<system-reminder foo="bar">content</system-reminder>Real'
        assert strip_system_artifacts(text) == "Real"

    def test_unrecognized_tags_pass_through(self):
        text = "<custom-tag>Keep this</custom-tag>"
        assert strip_system_artifacts(text) == text

    def test_truncated_tag_at_end_stripped(self):
        """Unclosed artifact tag at end of string (truncation case)."""
        text = "My question<local-command-caveat>Some caveat text truncat"
        assert strip_system_artifacts(text) == "My question"

    def test_truncated_system_reminder_stripped(self):
        text = "Focus text<system-reminder>\nNote: some file was"
        assert strip_system_artifacts(text) == "Focus text"

    def test_literal_env_in_prose_preserved(self):
        """Literal <env> in middle of text should not eat the rest."""
        text = "Set <env> variable PATH then restart"
        # <env> excluded from unclosed-tag regex to avoid false positives
        assert strip_system_artifacts(text) == text

    def test_closed_tag_then_text_preserved(self):
        """Properly closed tag + trailing text — open regex is a no-op."""
        text = "<system-reminder>noise</system-reminder>Keep this"
        assert strip_system_artifacts(text) == "Keep this"


# ---------------------------------------------------------------------------
# Every text of a line, whichever program wrote it
# ---------------------------------------------------------------------------

KEY = "hf_" + "Zq9Xw7" * 5
SAID = f"my key is {KEY} ok"
PICTURE = "iVBORw0KGgo/AKIA" + "ABCD2345" * 2 + "/9k="  # real base64, and a pattern would take a piece out of it


def _tool_use(**given):
    return {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": given}]}}


def _codex(kind, **payload):
    return {"timestamp": "2026-03-02T10:00:01Z", "type": kind, "payload": payload}


LINES = {
    "claude user": {"type": "user", "message": {"role": "user", "content": SAID}},
    "claude tool input": _tool_use(command=SAID, nested=[{"deep": [SAID]}]),
    "claude tool input named id": _tool_use(id=SAID, path=SAID),
    "claude toolUseResult": {"type": "user", "toolUseResult": {"stdout": SAID, "file": {"content": SAID}}},
    "claude toolUseResult text": {"type": "user", "toolUseResult": SAID},
    "claude summary": {"type": "summary", "summary": SAID, "leafUuid": "u9"},
    "claude queued prompt": {"type": "attachment", "attachment": {"type": "queued_command", "prompt": SAID,
                                                                "origin": {"kind": "human"}}},
    "codex message": _codex("response_item", type="message", role="user",
                            content=[{"type": "input_text", "text": SAID}]),
    "codex event": _codex("event_msg", type="agent_message", message=SAID),
    "codex command": _codex("response_item", type="function_call", call_id="c1", name="shell",
                            arguments=json.dumps({"cmd": f'export MY_TOKEN="{KEY}"'})),
    "codex output": _codex("response_item", type="function_call_output", call_id="c1", output=SAID),
    "codex compacted": _codex("compacted", message="", replacement_history=[{"content": [{"text": SAID}]}]),
    "an access key id": {"type": "user", "accessKeyId": "AKIA" + "ABCD2345" * 2},
}


@pytest.mark.parametrize("name", LINES)
def test_a_key_is_taken_out_of_every_kind_of_line(tmp_path, name):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(LINES[name]) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = path.read_text(encoding="utf-8")
    assert KEY not in after and "AKIA" not in after and "[REDACTED:" in after
    json.loads(after)


def test_a_text_that_only_begins_like_a_picture_is_cleaned(tmp_path):
    path = tmp_path / "t.jsonl"
    whole = "data:image/png;base64," + PICTURE
    path.write_text(json.dumps({"type": "user", "message": {"content": [whole, whole + " and " + SAID, "data:image/svg+xml,<text>" + KEY]}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    kept, after, drawn = json.loads(path.read_text(encoding="utf-8"))["message"]["content"]
    assert kept == whole and KEY not in after + drawn and "[REDACTED:" in after and "[REDACTED:" in drawn


def test_a_line_with_half_an_emoji_is_cleaned(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"type":"user","message":{"content":"é \\ud83d %s"}}\n{"type":"user"}\n' % SAID, encoding="utf-8")
    scrub_jsonl(path)
    first, second = path.read_text(encoding="utf-8").splitlines()
    assert KEY not in first and json.loads(first)["message"]["content"].startswith("é \ud83d my key is [REDACTED:")
    assert first.startswith('{"type":"user"') and second == '{"type":"user"}'


@pytest.mark.parametrize("text", [
    "{note} " + SAID, "[1] " + SAID, "{" + SAID + "}", json.dumps({"a": SAID}) + "\n", " " + json.dumps([SAID]),
    '{"a": "%s", "a": "x"}' % KEY, "[" * 5000 + SAID + "]" * 5000, '{"n": %s, "a": "%s"}' % ("9" * 5000, KEY),
], ids=["brace", "bracket", "braces, not json", "json and newline", "space and json", "name twice", "too deep", "long number"])
def test_a_text_that_looks_like_json_is_cleaned_whatever_it_is(tmp_path, text):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "toolUseResult": {"stdout": text}}) + "\n" + text.strip() + "\n", encoding="utf-8")
    scrub_jsonl(path)
    first, second = path.read_text(encoding="utf-8").splitlines()
    assert KEY not in first and "[REDACTED:" in json.loads(first)["toolUseResult"]["stdout"]
    assert KEY not in second and "[REDACTED:" in second


def test_a_field_kept_whole_is_a_text_and_not_a_box_around_one(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"id": {"text": SAID}, "parent": [SAID], "model": KEY}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = json.loads(path.read_text(encoding="utf-8"))
    assert KEY not in str(after["id"]) + str(after["parent"]) and after["model"] == KEY


def test_a_link_to_a_file_stays_a_link(tmp_path):
    (tmp_path / "real.jsonl").write_text(json.dumps({"text": SAID}) + "\n", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    try:
        link.symlink_to(tmp_path / "real.jsonl")
    except OSError:
        pytest.skip("this system does not let us make a link")
    scrub_jsonl(link)
    assert link.is_symlink() and KEY not in (tmp_path / "real.jsonl").read_text(encoding="utf-8")


def test_a_command_given_as_json_text_stays_json(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(LINES["codex command"]) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    line = json.loads(path.read_text(encoding="utf-8"))
    command = json.loads(line["payload"]["arguments"])["cmd"]
    assert command.startswith("export MY") and KEY not in command


def test_a_command_that_ends_in_a_named_value_stays_json(tmp_path):
    line = _codex("response_item", type="function_call", name="shell",
                  arguments=json.dumps({"workdir": "/w", "cmd": "export MY_TOKEN=plain4words8here"}, separators=(",", ":")))
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    given = json.loads(json.loads(path.read_text(encoding="utf-8"))["payload"]["arguments"])
    assert given["workdir"] == "/w" and "plain4words8here" not in given["cmd"]


def test_ids_paths_times_signatures_and_pictures_stay_whole(tmp_path):
    kept = {"uuid": KEY, "parentUuid": KEY, "sessionId": KEY, "cwd": f"/work/{KEY}", "timestamp": "2026-03-01T10:00:00Z"}
    entry = {**kept, "type": "user", "message": {"id": KEY, "role": "user", "content": [
        {"type": "text", "text": SAID},
        {"type": "thinking", "thinking": SAID, "signature": KEY},
        {"type": "tool_result", "tool_use_id": KEY, "content": SAID},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PICTURE}},
        {"type": "input_image", "image_url": "data:image/png;base64," + PICTURE}]}}
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = json.loads(path.read_text(encoding="utf-8"))
    text, thinking, result, image, linked = after["message"]["content"]
    assert {k: after[k] for k in kept} == kept
    assert (after["message"]["id"], thinking["signature"], result["tool_use_id"]) == (KEY, KEY, KEY)
    assert image["source"]["data"] == PICTURE and linked["image_url"].endswith(PICTURE)
    assert KEY not in text["text"] + thinking["thinking"] + result["content"]  # control: the same line was cleaned


def test_a_private_key_given_as_a_list_of_lines_is_taken_out(tmp_path):
    lines = ["-----BEGIN RSA PRIVATE" + " KEY-----", "MIIEowIBAAKCAQEA7", "x9Zq", "-----END RSA PRIVATE" + " KEY-----", "after"]
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "toolUseResult": {"lines": lines}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = json.loads(path.read_text(encoding="utf-8"))["toolUseResult"]["lines"]
    assert "MIIEow" not in str(after) and "x9Zq" not in str(after) and after[-1] == "after"


BEGIN, END = "-----BEGIN RSA PRIVATE" + " KEY-----", "-----END RSA PRIVATE" + " KEY-----"
BODY = "MIIEfake" + "Qx7" * 18
SPLIT = {
    "numbered lines": {"lines": [{"n": 1, "text": "a " + BEGIN}, {"n": 2, "text": BODY}, {"n": 3, "text": END + " after"}]},
    "one field a line": {"a": "a " + BEGIN, "b": BODY, "c": END + " after"},
    "rows with a number": [[1, "a " + BEGIN], [2, BODY], [3, END + " after"]],
    "a list with a number": ["a " + BEGIN, BODY, 3, END + " after"],
    "two keys": ["a " + BEGIN, BODY, END + BEGIN, BODY, END + " after"],
    "an end mark first": [END, "a " + BEGIN, BODY, BEGIN, BODY, END + " after"],
    "a mark as a name": {"a " + BEGIN: BODY, "c": END + " after"},
}


def _messages(shape):
    given, text = SPLIT[shape], json.dumps(SPLIT[shape])
    result = {"type": "tool_result", "tool_use_id": "toolu_1"}
    return {"said": text, "result": [{**result, "content": text}], "block by block": [
        {**result, "content": [{"type": "text", "text": t} for t in ("a " + BEGIN, BODY, END + " after")]}],
        "input": [{"type": "tool_use", "id": "toolu_1", "name": "Write", "input": given if isinstance(given, dict) else {"rows": given}}]}


@pytest.mark.parametrize("way", ["said", "result", "block by block", "input"])
@pytest.mark.parametrize("shape", [s for s in SPLIT if s != "a mark as a name"])
def test_a_private_key_spread_over_values_is_taken_out_of_a_line(tmp_path, shape, way):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": _messages(shape)[way]}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = path.read_text(encoding="utf-8")
    assert BODY not in after and "a [REDACTED:key]" in after and "[REDACTED:key] after" in after
    message = json.loads(after)["message"]["content"]
    if way != "said":  # what holds the texts together is not cut with them
        assert [b.get("tool_use_id") or b.get("id") for b in message] == ["toolu_1"]
    if way == "block by block":
        assert [b["type"] for b in message[0]["content"]] == ["text"] * 3


@pytest.mark.parametrize("shape", SPLIT)
def test_a_private_key_spread_over_values_does_not_reach_a_chunk(tmp_path, shape):
    from synapt.recall.core import parse_transcript

    path = tmp_path / "t.jsonl"
    said = {"type": "user", "uuid": "u1", "sessionId": "s", "timestamp": "2026-01-01T00:00:00Z",
            "message": {"role": "user", "content": json.dumps(SPLIT[shape])}}
    answer = {"type": "assistant", "uuid": "a1", "sessionId": "s", "timestamp": "2026-01-01T00:00:01Z",
              "message": {"role": "assistant", "content": [{"type": "text", "text": "yes"}]}}
    path.write_text(json.dumps(said) + "\n" + json.dumps(answer) + "\n", encoding="utf-8")
    chunks = str([c.to_dict() for c in parse_transcript(path)])
    assert BODY not in chunks and "after" in chunks


def test_two_private_keys_that_meet_in_one_text_are_both_taken_out(tmp_path):
    path = tmp_path / "t.jsonl"
    lines = ["a " + BEGIN, BODY + "\n" + END + " b " + BEGIN, BODY, END + " c"]
    path.write_text(json.dumps({"type": "user", "toolUseResult": {"lines": lines}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = json.loads(path.read_text(encoding="utf-8"))["toolUseResult"]["lines"]
    assert after == ["a [REDACTED:key]", "[REDACTED:key] b [REDACTED:key]", "[REDACTED:key]", "[REDACTED:key] c"]


def test_an_end_mark_with_no_key_before_it_takes_nothing_with_it(tmp_path):
    path = tmp_path / "t.jsonl"
    lines = ["a " + BEGIN, BODY, END + " b", "not a key", "a lone " + END]
    path.write_text(json.dumps({"type": "user", "toolUseResult": {"lines": lines}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = json.loads(path.read_text(encoding="utf-8"))["toolUseResult"]["lines"]
    assert after == ["a [REDACTED:key]", "[REDACTED:key]", "[REDACTED:key] b", "not a key", "a lone " + END]


def test_a_secret_in_the_name_of_a_field_is_taken_out(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "toolUseResult": {KEY: 1, "said": json.dumps({KEY: 1})}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    after = path.read_text(encoding="utf-8")
    assert KEY not in after and after.count("[REDACTED:") == 2


LETTERS = "AKIA" + "Z7" * 8  # could stand in the data of a picture: it has no dash


def test_only_a_picture_is_spared_as_one(tmp_path):
    def source(**more):
        return {"type": "base64", **more}

    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {"content": [
        source(media_type="image/png", data=PICTURE), source(data=KEY), source(media_type="text/plain", data=KEY),
        source(media_type="image/png", data=SAID), source(media_type="text/plain", data=LETTERS)]}}) + "\n", encoding="utf-8")
    scrub_jsonl(path)
    picture, *others = (s["data"] for s in json.loads(path.read_text(encoding="utf-8"))["message"]["content"])
    assert picture == PICTURE and KEY not in str(others) and LETTERS not in str(others)
    assert str(others).count("[REDACTED:") == 4


# The scrub before texts were taken value by value: one pass over the whole text. A copy, so that it stays as it was.
_ONE_PASS = [re.compile(p, f) for p, f in (
    (r"AKIA[0-9A-Z]{16}", 0),
    (r"Authorization:\s*(?:Bearer|Key|Basic|Token)\s+[A-Za-z0-9._/+:=-]{8,}", re.IGNORECASE),
    (r"-----BEGIN[A-Z \t]*PRIVATE KEY-----[\s\S]*?-----END[A-Z \t]*PRIVATE KEY-----", 0),
    (r"-----BEGIN[A-Z \t]*PRIVATE KEY-----", 0),
    (r"(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp)://[^@\s]{0,64}:[^@\s]{1,128}@[^\s]+", re.IGNORECASE),
    (r"(?:API_KEY|SECRET_KEY|_TOKEN|_SECRET|PASSWORD|PRIVATE_KEY|ACCESS_KEY|_KEY|_CREDENTIAL|_CREDENTIALS|_AUTH|_PASS|_PASSPHRASE)"
     r"(?![A-Za-z_])[=:]\s*['\"]?[A-Za-z0-9_/+.:=-]{8,}['\"]?", re.IGNORECASE))]
# Texts where the one pass took out more, and only by accident. Each was read; what is left in them is no part of a key.
_END_MARK_TAKEN = "another pattern took the END mark of the first key, so the cut ran on to a later END"
_ACCIDENTS = {
    3003: _END_MARK_TAKEN, 3185: _END_MARK_TAKEN, 10204: _END_MARK_TAKEN, 10242: _END_MARK_TAKEN,
    16634: "an address without a host ran on through the next fields to an @", 18528: _END_MARK_TAKEN, 18903: _END_MARK_TAKEN,
}


def test_no_text_keeps_a_secret_that_one_pass_over_it_took_out():
    from synapt.recall.scrub import scrub_string

    made = random.Random(7)
    secrets = (BODY, "AKIA" + "QWERTYUIOPASDFGH", "zq9Zq9zq9Z")
    pieces = ["TOKEN=", "DB_PASSWORD=", "Authorization: Bearer ", "postgres://u:", BEGIN, END, *secrets, "@h/db", "plain", "\n", " ", '"']

    def value(depth):
        kind = made.random()
        if depth and kind < .35:
            return {made.choice("abc") + str(i): value(depth - 1) for i in range(made.randint(1, 3))}
        if depth and kind < .6:
            return [value(depth - 1) for _ in range(made.randint(1, 4))]
        if kind < .65:
            return made.choice([1, None, True])
        return "".join(made.choice(pieces) for _ in range(made.randint(1, 4)))

    worse, taken = [], 0
    for number in range(20000):
        text = one_pass = json.dumps(value(3))
        for pattern in _ONE_PASS:
            one_pass = pattern.sub("[REDACTED]", one_pass)
        now = scrub_string(text)
        taken += any(one_pass.count(s) < text.count(s) for s in secrets)
        if any(one_pass.count(s) < now.count(s) for s in secrets) and number not in _ACCIDENTS:
            worse.append((number, text))
    assert taken > 2000, "control: the one pass has something to take out"
    assert not worse


CLEAN = ('{"a":1,"text":"no key, d\\u00e9j\\u00e0"}\n', '{ "a" : 1.0 , "text": "d\u00e9j\u00e0" }\r\n', "\n", "not json\n")


def test_a_line_with_nothing_to_take_out_is_kept_byte_for_byte(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_bytes(("".join(CLEAN) + '{"type":"user","text":"' + SAID + '"}\n' + '{"type": "user", "text": "' + SAID + '"}\n' + '{"last":"no newline"}').encode())
    scrub_jsonl(path)
    after = path.read_bytes().decode()
    assert after.startswith("".join(CLEAN)) and after.endswith('"}\n{"last":"no newline"}')
    assert KEY not in after and '{"type":"user","text":"my key' in after, "the cleaned line keeps its spacing"
    assert '{"type": "user", "text": "my key' in after, "and its spaces, where it had some"


def test_a_file_with_nothing_to_take_out_is_not_written_again(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_bytes("".join(CLEAN).encode())
    before = path.stat()
    scrub_jsonl(path)
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert scrub_jsonl(path, tmp_path / "copy.jsonl").read_bytes() == path.read_bytes()  # a copy is still made


def test_a_stop_part_way_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    from synapt.recall import scrub

    path = tmp_path / "t.jsonl"
    path.write_text('{"text":"%s"}\n{"text":"stop here"}\n' % SAID, encoding="utf-8")
    before = path.read_bytes()
    real = scrub.scrub_text

    def stop(text):
        if text == "stop here":
            raise KeyboardInterrupt
        return real(text)

    monkeypatch.setattr(scrub, "scrub_text", stop)
    with pytest.raises(KeyboardInterrupt):
        scrub_jsonl(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["t.jsonl"]


def test_a_stop_before_the_new_file_takes_its_place_leaves_the_old_one(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps({"text": SAID}) + "\n", encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr("os.replace", MagicMock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        scrub_jsonl(path)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["t.jsonl"]


# ---------------------------------------------------------------------------
# The ways into the index, and out
# ---------------------------------------------------------------------------

def _fields(chunk):
    return json.dumps(chunk.to_dict())


def _across(cut):
    """A text whose key lies across position *cut*: the first half alone matches no pattern."""
    return "x " * ((cut - 12) // 2) + KEY + " end"


def _claude_turn(tool, given, result, said="go", answer="ok"):
    """A question, a tool call with its result, and an answer."""
    lines = [("user", said), ("assistant", [{"type": "tool_use", "id": "t1", "name": tool, "input": given}]),
             ("user", [{"type": "tool_result", "tool_use_id": "t1", "content": result}]),
             ("assistant", [{"type": "text", "text": answer}])]
    return [{"type": role, "timestamp": "2026-03-01T10:00:00Z", "sessionId": "s", "message": {"role": role, "content": content}}
            for role, content in lines]


def _claude_texts(text):
    """*text* in every field of a Claude line that can hold one, one tool to a turn."""
    blocks = [{"type": "text", "text": text}]
    turns = [_claude_turn(tool, given, result) for tool, given, result in [
        ("Bash", {"command": text, "description": text}, text), ("Bash", {"command": "make"}, "error: " + text),
        ("Read", {"file_path": text}, text), ("Write", {"file_path": text, "content": text}, "ok"),
        ("Edit", {"file_path": text, "old_string": text, "new_string": text}, "ok"),
        ("Grep", {"pattern": "/" + text, "path": text}, text), ("Glob", {"pattern": "/" + text}, text),
        ("Agent", {"prompt": text}, blocks), ("WebSearch", {"query": text}, text),
        ("mcp__notes__find", {"query": text, "path": text}, blocks), ("AskUserQuestion", {"questions": [{"question": text}]}, text),
        ("AskUserQuestion", {}, blocks), ("Bash", {"command": "ls"}, "ok")]]
    turns[-1][0]["message"]["content"], turns[-1][3]["message"]["content"] = text, blocks
    turns.append(_claude_turn("Bash", {"command": "ls"}, "ok", said=blocks))
    turns.append([{**LINES["claude queued prompt"], "sessionId": "s", "timestamp": "2026-03-01T10:00:00Z"}])
    turns[-1][0]["attachment"] = {**turns[-1][0]["attachment"], "prompt": text}
    return [line for turn in turns for line in turn]


def _codex_texts(text):
    call = {"type": "function_call", "name": "shell", "call_id": "c"}
    return [_codex_said("user", text), _codex_said("assistant", text), _codex_said("assistant", text, phase="commentary"),
            _codex("event_msg", type="agent_message", message=text),
            _codex("response_item", **call, arguments=json.dumps({"cmd": "cat /" + text})), _codex("response_item", **call, arguments=text),
            _codex("response_item", type="custom_tool_call", name="patch", call_id="d", input=text),
            _codex("response_item", type="function_call_output", call_id="c", output=text)]


def _chatgpt_texts(text):
    kinds = [{"content_type": "text", "parts": [text]}, {"content_type": "code", "text": text},
             {"content_type": "multimodal_text", "parts": [{"text": text}, {"title": text}]}]
    return [(role, content) for content in kinds for role in ("user", "assistant", "tool")]


def _held_in(folder):
    """Every value of every table of every database below *folder*, in small letters."""
    found = []
    for path in sorted(folder.rglob("*.db")):
        db = sqlite3.connect(path)
        for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
            found += [f"{path.name} {table} {row}".lower() for row in db.execute(f'SELECT * FROM "{table}"')]
        db.close()
    return found


# Where a text is cut on its way in: edits, command arguments, results, errors, questions, tool texts, answers.
CUTS = (60, 160, 200, 600, 1200, 1500, 3000, 5000)


def test_no_part_of_a_key_reaches_the_index_from_any_text_of_any_program(tmp_path, monkeypatch):
    """A check on the outcome: a real build, and then a search of everything it wrote for eight signs of the key."""
    from synapt.recall import cli
    from synapt.recall.core import project_archive_dir
    from test_build_stop_keeps_work import Store

    key = "ghp_" + "a1B2c3D4e5F6g7H8i9J0kLmNoPqRsTuVwXyZ"
    texts = ["word " * ((cut - before) // 5) + "-" * ((cut - before) % 5) + key + " end" for cut in CUTS for before in (10, 20, 30)]
    store = Store(tmp_path, sharded=True)
    monkeypatch.chdir(store.project)
    store.add("s", [{**line, "uuid": f"u{n}"} for n, line in enumerate(line for text in texts for line in _claude_texts(text))])
    archive = project_archive_dir(store.project)
    archive.mkdir(parents=True, exist_ok=True)
    _codex_file(archive, *(line for text in texts for line in _codex_texts(text)))
    mapping = {f"n{n}": {"parent": f"n{n - 1}" if n else None, "message": {"author": {"role": role}, "content": content}}
               for n, (role, content) in enumerate(said for text in texts for said in _chatgpt_texts(text))}
    export = tmp_path / "conversations.json"
    export.write_text(json.dumps([{"id": "conversation-1", "current_node": f"n{len(mapping) - 1}", "mapping": mapping}]), encoding="utf-8")
    assert cli._archive_and_build(store.project, source_dirs=[store.source], use_embeddings=False, chatgpt_archive=str(export)) is not None

    rows = _held_in(store.index)
    for session, least in (("'s'", 300), ("c0dexsession", 24), ("conversation-1", 72)):
        assert sum("[redacted:" in row and session in row for row in rows) >= least, session
    parts = {key[n:n + 8].lower() for n in range(len(key) - 7)}
    left = [row for row in rows if any(part in row for part in parts)]
    assert not left, (len(left), left[0][:60], next(row[max(0, row.find(p) - 80):row.find(p) + 40] for row in left for p in parts if p in row))


@pytest.mark.parametrize("before", range(1, len(KEY), 3))
@pytest.mark.parametrize("tool, given, result, field, cut", [
    ("AskUserQuestion", {}, True, "assistant_text", 5000 - len("User selected: ")), ("Read", True, "ok", "files_touched", 0),
    ("Bash", {"command": "ls"}, True, "tool_content", 600), ("Grep", {"pattern": "x"}, True, "tool_content", 200),
    ("mcp__notes__find", {}, True, "tool_content", 200)], ids=["answer", "file path", "command result", "search result", "other result"])
def test_a_claude_turn_enters_the_index_clean(tmp_path, tool, given, result, field, cut, before):
    from synapt.recall.core import parse_transcript

    text = "x" * max(0, cut - before - 1) + " " + KEY
    turn = _claude_turn(tool, {"file_path": text} if given is True else given, text if result is True else result)
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in turn), encoding="utf-8")
    chunks = parse_transcript(path)
    held = "".join(json.dumps(c.to_dict()[field]) for c in chunks)
    assert chunks and not any(KEY[n:n + 8] in _fields(c) for c in chunks for n in range(len(KEY) - 7))
    assert "[RED" in held or before < 12


def test_a_claude_line_nested_too_deep_to_scrub_is_left_out(tmp_path):
    from synapt.recall.core import parse_transcript

    deep = json.dumps(SAID) + ', "more": ' + "[" * 3000 + "]" * 3000
    turn = [json.dumps(line) for line in _claude_turn("Bash", {"command": "ls"}, "ok", said="first", answer="last")]
    turn[2] = turn[2].replace('"ok"', deep)
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(turn) + "\n", encoding="utf-8")
    (chunk,) = parse_transcript(path)
    assert (chunk.user_text, chunk.assistant_text) == ("first", "last") and "my key" not in _fields(chunk)


def test_the_file_list_of_a_journal_entry_enters_the_index_clean():
    from synapt.recall.core import _journal_entry_to_chunk
    from synapt.recall.journal import JournalEntry

    chunk = _journal_entry_to_chunk(JournalEntry(timestamp="2026-03-01T10:00:00Z", session_id="s", files_modified=[f"a/{KEY}/b.py", "c.py"]), scrub_text)
    assert KEY not in _fields(chunk) and "[REDACTED:" in chunk.files_touched[0] and chunk.files_touched[1] == "c.py"


def _codex_file(tmp_path, *entries):
    path = tmp_path / "codex.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in [
        _codex("session_meta", id="c0dexsession", cwd="/work"), *entries]), encoding="utf-8")
    return path


def _codex_said(role, text, **more):
    kind = "input_text" if role == "user" else "output_text"
    return _codex("response_item", type="message", role=role, content=[{"type": kind, "text": text}], **more)


@pytest.mark.parametrize("entries", [
    [_codex_said("user", SAID)],
    [_codex("event_msg", type="user_message", message=SAID)],
    [_codex_said("user", "hi"), _codex_said("assistant", SAID)],
    [_codex_said("user", "hi"), _codex_said("assistant", _across(5000))],
    [_codex_said("user", "hi"), _codex_said("assistant", "ok"), _codex_said("assistant", _across(5000), phase="commentary")],
    [_codex_said("user", "hi"), _codex_said("assistant", "ok"), _codex("response_item", type="function_call",
        name="shell", arguments=json.dumps({"cmd": SAID}))],
    [_codex_said("user", "hi"), _codex_said("assistant", "ok"), _codex("response_item", type="function_call",
        name="shell", arguments=_across(200))],
    [_codex_said("user", "hi"), _codex_said("assistant", "ok"), _codex("response_item", type="custom_tool_call",
        name="patch", input=_across(160))],
], ids=["user", "user event", "assistant", "assistant cut", "commentary cut", "command", "command cut", "custom tool cut"])
def test_a_codex_turn_enters_the_index_clean(tmp_path, entries):
    from synapt.recall.codex import parse_codex_transcript

    chunks = parse_codex_transcript(_codex_file(tmp_path, *entries))
    assert len(chunks) == 1
    assert KEY[:9] not in _fields(chunks[0]) and "[REDACTED:" in _fields(chunks[0])


def test_a_codex_turn_added_since_the_last_build_is_clean_in_a_search_of_the_session(tmp_path, monkeypatch):
    from synapt.recall import live

    path = _codex_file(tmp_path, _codex_said("user", "hi"), _codex_said("assistant", SAID))
    monkeypatch.setattr(live, "_cache", live._LiveCache())
    _, chunks = live._get_live_chunks(str(path))
    assert len(chunks) == 1 and KEY[:9] not in _fields(chunks[0]) and "[REDACTED:" in _fields(chunks[0])


def test_a_codex_turn_added_since_the_last_build_is_saved_clean(tmp_path, monkeypatch):
    from synapt.recall.query_freshness import QueryFreshnessState, refresh_current_session
    from synapt.recall.sharded_db import ShardedRecallDB
    from synapt.recall.storage import RecallDB
    from test_query_freshness import SESSION, _codex_entry, _policy, _source

    path = tmp_path / "rollout-1.jsonl"
    path.write_text(json.dumps(_codex("session_meta", id=SESSION)) + "\n"
                    + _codex_entry("2026-08-30T10:20:01Z", "user", SAID)
                    + _codex_entry("2026-08-30T10:20:02Z", "assistant", SAID), encoding="utf-8")
    index = tmp_path / "index"
    index.mkdir()
    RecallDB(index / "recall.db").close()
    monkeypatch.setattr("synapt.recall.query_freshness.caller_transcripts", lambda root: [_source(path)])
    assert refresh_current_session(index, tmp_path, policy=_policy()).state is QueryFreshnessState.REFRESHED
    db = ShardedRecallDB.open(index)
    try:
        chunks = db.load_chunks()
    finally:
        db.close()
    assert len(chunks) == 1 and KEY[:9] not in _fields(chunks[0]) and "[REDACTED:" in _fields(chunks[0])


def test_when_an_older_codex_chunk_is_cleaned(tmp_path, monkeypatch, capsys):
    """An ordinary build leaves the chunks of a file it does not read again; a rescrub reads every file."""
    from synapt.recall import cli, codex
    from synapt.recall.core import project_archive_dir, project_index_dir
    from synapt.recall.sharded_db import ShardedRecallDB
    from test_build_stop_keeps_work import Store

    store = Store(tmp_path, sharded=True)
    monkeypatch.chdir(store.project)
    archive = project_archive_dir(store.project)
    archive.mkdir(parents=True, exist_ok=True)
    path = _codex_file(archive, _codex_said("user", SAID), _codex_said("assistant", "ok"))

    def held():
        db = ShardedRecallDB.open(project_index_dir(store.project))
        try:
            return [KEY in _fields(c) for c in db.load_chunks() if c.session_id == "c0dexsession" and ":journal:" not in c.id]
        finally:
            db.close()

    with monkeypatch.context() as old:
        old.setattr(codex, "scrub_text", lambda text: text)
        old.setattr("synapt.recall.scrub.scrub_text", lambda text: text)
        assert store.build() is not None
    assert held() == [True]
    store.add("s", None)
    store.build()
    assert held() == [True] and KEY in path.read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["synapt-recall", "rescrub", "--no-embeddings"])
    cli.main()
    assert held() == [False] and KEY not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("role, text", [("user", SAID), ("user", _across(1500)), ("assistant", _across(5000)), ("tool", SAID)])
def test_a_chatgpt_turn_enters_the_index_clean(role, text):
    from synapt.recall.chatgpt import parse_chatgpt_conversation

    said = {"user": "hi", role: text}
    mapping, parent = {}, None
    for n, (who, words) in enumerate(said.items()):
        mapping[f"n{n}"] = {"parent": parent, "message": {
            "author": {"role": who}, "content": {"content_type": "text", "parts": [words]}}}
        parent = f"n{n}"
    chunks = parse_chatgpt_conversation({"id": "conversation-1", "current_node": parent, "mapping": mapping})
    assert len(chunks) == 1
    assert KEY[:9] not in _fields(chunks[0]) and "[REDACTED:" in _fields(chunks[0])


def test_a_chatgpt_code_block_enters_the_index_clean():
    from synapt.recall.chatgpt import _extract_chatgpt_message_text

    text = _extract_chatgpt_message_text({"content": {"content_type": "code", "text": SAID}})
    assert text.startswith("my key is [REDACTED:") and KEY not in text


def test_channel_messages_enter_the_index_clean(tmp_path, monkeypatch):
    from synapt.recall.channel import channel_post
    from synapt.recall.core import project_index_dir
    from synapt.recall.sharded_db import ShardedRecallDB
    from test_build_stop_keeps_work import Store

    store = Store(tmp_path, sharded=True)
    monkeypatch.chdir(store.project)
    store.add("s", [{"type": "user", "uuid": "u1", "sessionId": "s", "timestamp": "2026-03-01T10:00:00Z",
                     "message": {"role": "user", "content": "hello"}}])
    channel_post("dev", SAID, project_dir=store.project)
    assert store.build() is not None
    db = ShardedRecallDB.open(project_index_dir(store.project))
    try:
        said = [c.assistant_text for c in db.load_chunks() if c.session_id == "channel_dev"]
    finally:
        db.close()
    assert len(said) == 1 and KEY not in said[0] and "my key is [REDACTED:" in said[0]


@pytest.mark.parametrize("name", ["claude user", "claude tool input", "claude queued prompt"])
def test_the_full_view_of_a_turn_is_clean_when_its_file_is_not(tmp_path, name):
    from synapt.recall.core import TranscriptChunk, TranscriptIndex

    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(LINES[name]) + "\n", encoding="utf-8")
    seen = TranscriptIndex._read_raw_turn(TranscriptChunk(
        id="s:t0", session_id="s", timestamp="2026-03-01T10:00:00Z", turn_index=0, user_text="", assistant_text="",
        transcript_path=str(path), byte_offset=0, byte_length=path.stat().st_size))
    assert "my key is [REDACTED:" in seen and KEY not in seen


def test_nothing_goes_up_with_a_key_in_it(tmp_path, capsys):
    from synapt.recall.archive import upload_to_hf
    from synapt.recall.core import project_archive_dir

    archive = project_archive_dir(tmp_path)
    archive.mkdir(parents=True)
    _codex_file(archive, *(e for n, e in LINES.items() if n.startswith("codex")))
    (tmp_path / "audit.jsonl").write_text(json.dumps({"what": SAID}) + "\n", encoding="utf-8")
    (tmp_path / "notes.md").write_bytes(f"one\r\n{SAID}\r\n".encode())
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00" + KEY.encode())
    sent = {}
    api = MagicMock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    api.upload_file.side_effect = lambda **k: sent.__setitem__(k["path_in_repo"], open(k["path_or_fileobj"], "rb").read())
    hub = MagicMock()
    hub.HfApi.return_value = api
    with patch.dict("sys.modules", {"huggingface_hub": hub}):
        upload_to_hf(tmp_path, "user/repo", token="fake-token", extra_files=["audit.jsonl", "notes.md", "blob.bin"])
    assert {n.rsplit("/", 1)[-1] for n in sent} == {"codex.jsonl", "audit.jsonl", "notes.md"}
    for name, body in sent.items():
        assert KEY.encode() not in body and b"[REDACTED:" in body, name
    assert sent["notes.md"].startswith(b"one\r\n") and sent["notes.md"].endswith(b" ok\r\n")
    assert "Not sent: blob.bin is not text" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# What a person asks to have saved
# ---------------------------------------------------------------------------

@pytest.fixture
def memory(tmp_path, monkeypatch):
    """The save tools on a store of their own; ``held()`` is every byte that store has on disk."""
    from synapt.recall import server
    from synapt.recall.core import project_data_dir, project_index_dir
    from synapt.recall.sharding import live_store_path
    from synapt.recall.storage import RecallDB

    monkeypatch.setenv("SYNAPT_RECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("GRIPSPACE_ROOT", raising=False)
    monkeypatch.setattr(server, "get_embedding_provider", lambda: None)
    monkeypatch.setattr(server, "_invalidate_cache", lambda: None)
    assert "saved: old" in server.recall_save(content="the port is 8080", node_id="old")
    db = RecallDB(live_store_path(project_index_dir()))
    monkeypatch.setattr(server, "_get_index", lambda: SimpleNamespace(_db=db))
    root = project_data_dir()
    assert tmp_path in root.parents
    yield SimpleNamespace(tools=server, db=db, root=root, held=lambda: b"".join(
        f.read_bytes() for f in root.rglob("*") if f.is_file()))
    db.close()


SAVES = {
    "a fact": lambda t, said: t.recall_save(content=said, tags=[said]),
    "an update": lambda t, said: t.recall_save(content=said, node_id="old"),
    "a correction": lambda t, said: t.recall_correct(question=said, wrong_answer=said, correct_answer=said),
    "a replacement": lambda t, said: t.recall_contradict(action="correct", old_node_id="old", new_content=said, reason=said),
    "a flag": lambda t, said: t.recall_contradict(action="flag", old_node_id="old", claim=said, reason=said),
    "a reminder": lambda t, said: t.recall_remind(action="add", text=said),
}


@pytest.mark.parametrize("name", SAVES)
def test_a_saved_text_is_cleaned_and_the_reply_says_so(memory, name):
    from synapt.recall.scrub import TAKEN_OUT

    reply = SAVES[name](memory.tools, SAID)
    assert reply.count(TAKEN_OUT) == 1 and KEY not in reply
    assert KEY.encode() not in memory.held() and b"my key is [REDACTED:" in memory.held()


@pytest.mark.parametrize("name", SAVES)
def test_a_saved_text_without_a_secret_is_kept_and_nothing_is_said(memory, name):
    from synapt.recall.scrub import TAKEN_OUT

    reply = SAVES[name](memory.tools, "the port is 9090 since commit 40062772dd9f650d6732f91bcfc5e29fecb4c12f")
    assert TAKEN_OUT not in reply
    assert b"the port is 9090 since commit 40062772dd9f650d6732f91bcfc5e29fecb4c12f" in memory.held()


def test_a_correction_still_finds_an_old_fact_that_holds_the_key(memory):
    from synapt.recall import knowledge

    path = memory.root / "knowledge.jsonl"
    node = knowledge.KnowledgeNode.create(content=SAID, category="fact", node_id="before")
    with open(path, "a", encoding="utf-8") as f:  # as it was written before anything was cleaned
        f.write(json.dumps(node.to_dict()) + "\n")
    reply = memory.tools.recall_correct(question="which key", wrong_answer=SAID, correct_answer="none is needed")
    assert "Superseded old node: my key is [REDACTED:" in reply and KEY not in reply
    assert {n.id: n.status for n in knowledge.read_nodes(path)}["before"] == "contradicted"


def test_a_batch_of_updates_is_cleaned(memory):
    from synapt.recall import knowledge

    path = memory.root / "knowledge.jsonl"
    assert knowledge.batch_update_nodes({"old": {"content": SAID, "contradiction_note": SAID}}, path) == 1
    assert KEY not in path.read_text(encoding="utf-8")


def test_a_fact_saved_by_other_code_is_cleaned_in_the_file_and_in_the_table(memory):
    """The integrations save through this one, not through the tools."""
    from synapt.recall import knowledge
    from synapt.recall.core import project_index_dir

    node = knowledge.KnowledgeNode.create(content=SAID, category="workflow", node_id="theirs")
    path = memory.root / "knowledge.jsonl"
    knowledge.save_knowledge_node(node, path, project_index_dir())
    in_file = {n.id: n.content for n in knowledge.read_nodes(path)}["theirs"]
    in_table = memory.db.get_knowledge_node("theirs")["content"]
    assert in_file == in_table and in_file.startswith("my key is [REDACTED:")


def test_a_correction_logged_by_other_code_is_cleaned(memory):
    from synapt.recall.corrections import log_correction

    log_correction(SAID, SAID, SAID, SAID)
    assert KEY.encode() not in memory.held() and memory.held().count(b"my key is [REDACTED:") == 4


def test_the_reminder_command_says_that_something_was_taken_out(memory, capsys):
    import argparse

    from synapt.recall import cli
    from synapt.recall.scrub import TAKEN_OUT

    given = dict(sticky=False, list=False, clear=None, pending=False)
    cli.cmd_remind(argparse.Namespace(text=SAID, **given))
    out = capsys.readouterr().out
    assert TAKEN_OUT in out and KEY not in out
    cli.cmd_remind(argparse.Namespace(text="buy milk", **given))
    assert TAKEN_OUT not in capsys.readouterr().out


def test_setup_with_sync_says_that_uploads_now_go_by_themselves(tmp_path, monkeypatch, capsys):
    from synapt.recall import archive, cli

    class Enough(Exception):
        pass

    def stop(*_args):
        raise Enough

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(archive, "download_from_hf", stop)
    args = MagicMock(sync="hf:user/repo")
    with pytest.raises(Enough):
        cli.cmd_setup(args)
    out = capsys.readouterr().out
    assert "a rebuild uploads new transcripts there by itself" in out
    saved_at = out.split("to false in ")[1].split("config.json")[0] + "config.json"
    assert json.loads(open(saved_at, encoding="utf-8").read())["sync"]["auto_sync"] is True
    archive.require_agreed_upload(tmp_path, "user/repo")  # and the choice is kept
