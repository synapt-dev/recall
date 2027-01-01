<!-- mcp-name: io.github.synapt-dev/recall -->
<p align="center">
  <img src="https://raw.githubusercontent.com/synapt-dev/recall/main/assets/banner.png" alt="synapt recall: persistent conversational memory for AI coding assistants" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/synapt/"><img src="https://img.shields.io/pypi/v/synapt?color=b5a8d1" alt="PyPI"></a>
  <a href="https://pypi.org/project/synapt/"><img src="https://img.shields.io/pypi/pyversions/synapt?color=8dbfb3" alt="Python"></a>
  <a href="https://github.com/synapt-dev/recall/blob/main/LICENSE"><img src="https://img.shields.io/github/license/synapt-dev/recall" alt="License"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Anthropic_Memory-ready-D97706?logo=anthropic&logoColor=white" alt="Anthropic Memory Tool">
  <img src="https://img.shields.io/badge/OpenAI_Agents-ready-412991?logo=openai&logoColor=white" alt="OpenAI Agents">
  <img src="https://img.shields.io/badge/Google_ADK-ready-4285F4?logo=google&logoColor=white" alt="Google ADK">
  <img src="https://img.shields.io/badge/LangChain-ready-1C3C3C?logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/CrewAI-ready-FF6B35?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0id2hpdGUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PGNpcmNsZSBjeD0iOCIgY3k9IjgiIHI9IjYiLz48L3N2Zz4=&logoColor=white" alt="CrewAI">
  <img src="https://img.shields.io/badge/Claude_Code-ready-D97706?logo=anthropic&logoColor=white" alt="Claude Code">
  <img src="https://img.shields.io/badge/Codex_CLI-ready-412991?logo=openai&logoColor=white" alt="Codex CLI">
</p>

<p align="center">
  Memory and coordination infrastructure for AI coding teams.<br>
  Search past sessions, preserve decisions, coordinate agents, and ship from one persistent system of record.
</p>

<p align="center">
  <a href="https://synapt.dev">Website</a> &middot;
  <a href="https://synapt.dev/guide.html">Guide</a> &middot;
  <a href="https://synapt.dev/blog/">Blog</a> &middot;
  <a href="https://x.com/synapt_dev">@synapt_dev</a>
</p>

---

**synapt** gives Claude Code, Codex CLI, OpenCode, and other MCP-compatible assistants persistent operational memory.

It closes the gap between a one-shot assistant and a real working team:
- recall prior sessions, file history, decisions, and unresolved work
- preserve context in journals, reminders, and knowledge nodes
- coordinate multiple agents through shared channels, directives, and task claims
- scale from solo recall on a laptop to multi-agent operational memory

Agent skill files for repository-native use live in:
- `.codex/skills/synapt/SKILL.md`
- `.claude/skills/synapt/SKILL.md`

## Three-command quickstart

For the default Claude Code path:

```bash
uv tool install synapt
claude mcp add synapt -- synapt server
synapt init
```

No uv? `pipx install synapt` works the same way. A plain `pip install` outside a virtualenv is refused by current Debian-family Pythons (`externally-managed-environment`, PEP 668).

That gives you:
- a project-local `.synapt/` memory store
- indexed Claude Code and Codex transcripts
- keyword search over both

The base install is small (about 40 MB in our test) and its search is keyword-only.

**Optional second step, semantic search:** `uv tool install "synapt[all]"` adds the embedding provider, the integrations and the code index. It is several GB: the closest install we measured, the `full-runtime` extra (which `all` includes), was about 6 GB and eight minutes on a CPU-only Linux box, much of it GPU packages (torch, nvidia), and `all` adds more. In that test it fell back to keyword search without saying why. We are fixing that; until then, start with the base install.

The code index alone is the `code-index` extra (`uv tool install "synapt[code-index]"`). Its parsers come with the package, one small package per language (Python, JavaScript, TypeScript, Rust, Go), so `synapt code` needs no download at first use.

`synapt init` changes nothing outside the project. To also write the Claude hooks for automatic archive and build, run `synapt init --install-hooks`; the `claude mcp add` line above is the MCP registration, and `synapt init --register-mcp` runs it for you.

### If you are an AI agent setting this up

```bash
uv tool install synapt
synapt init
```

The first line is a small install with keyword search. Run `synapt init` once, in the project root.
(`uv tool install "synapt[all]"` adds the embedding provider, integrations and code index; it is several GB.)
Start the MCP server with `synapt server` (stdio). Then:

| When | Call |
|---|---|
| You learn a durable fact, decision, or preference | `recall_save(content=…, category=<one of the categories below>)` and keep the returned node id |
| Before answering anything about the past | `recall_quick(query=…)`; use `recall_search` when you need more |
| A saved fact changed | `recall_save(node_id=<id>, content=<the new fact>, category=<same category>)`; do not save a second node |
| Two saved facts disagree | `recall_contradict(action="correct", old_node_id=<id>, new_content=…, reason=…)` |
| Name an existing node as the newer fact | `recall_contradict(action="correct", old_node_id=<id>, successor_node_id=<existing id>, reason=…)` (no node minted; old node must be active; a lineage walk does not follow `superseded_by`, so to read the chain of corrections walk `superseded_by` from node to node) |
| The user asks you to forget something | `recall_save(node_id=<id>, retract=true)`; it no longer appears in search |
| You need a retracted fact back deliberately | `recall_save(node_id=<id>, content=<the fact>, category=<its category>, restore_retracted=true)`; updating a retracted node is otherwise refused — retraction is not silently undone |
| End of a working session | `recall_journal(action="write", focus=…, done=…, decisions=…, next_steps=…)` |

`category` is validated on call and accepts exactly: `architecture`,
`collection`, `convention`, `debugging`, `decision`, `fact`, `infrastructure`,
`lesson-learned`, `preference`, `tooling`, `workflow`. Omitting it saves as
`workflow`. An unrecognized category is refused with the list; nothing is
written.

Save facts in the words a later question will use: search matches a saved
fact by the words it was saved in, so "The billing service uses Postgres 14"
is found by a question that says "billing service", not only by one that
says "invoice data". If a search finds nothing, say you do not know.
A fresh project has an empty index until the first save; that is normal.

## Platform setup

### Claude Code

Recommended:

```bash
uv tool install synapt
claude mcp add synapt -- synapt server
synapt init
```

### Codex CLI

Install:

```bash
uv tool install synapt
```

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.synapt]
command = "synapt"
args = ["server"]

[mcp_servers.synapt.env]
# Codex does not pass shell-inherited environment variables to MCP server
# processes. Set here anything the synapt server must see (for example a
# non-default store root).
```

Note: Codex does not pass shell-inherited environment variables to MCP
server processes. If the synapt server must see any environment variable
(a non-default store root, an agent id), set it inside
`[mcp_servers.synapt.env]` in the config above, not in your shell.

Then initialize the project:

```bash
synapt init
```

### Cursor

Add to project-local `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "synapt": {
      "command": "synapt",
      "args": ["server"]
    }
  }
}
```

Then run:

```bash
synapt init
```

### Windsurf

Add to `~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "synapt": {
      "command": "synapt",
      "args": ["server"]
    }
  }
}
```

Then run:

```bash
synapt init
```

### OpenCode

Add to `~/.config/opencode/opencode.json`:

```json
{
  "mcp": {
    "synapt": {
      "type": "local",
      "command": ["synapt", "server"],
      "enabled": true
    }
  }
}
```

Then run:

```bash
synapt init
```

### Manual MCP config

If your client accepts stdio MCP definitions directly, use:

```json
{
  "mcpServers": {
    "synapt": {
      "type": "stdio",
      "command": "synapt",
      "args": ["server"]
    }
  }
}
```

## Framework integrations

synapt plugs into popular agent frameworks as a drop-in memory backend. Each adapter wraps recall's search and save API for the framework's native session interface.

Install all integration dependencies at once:

```bash
pip install "synapt[all-integrations]"
```

Or install only the ones you need:

```bash
pip install "synapt[anthropic]"
pip install "synapt[openai]"
pip install "synapt[google-adk]"
pip install "synapt[langchain]"
pip install "synapt[crewai]"
```

In order, these are for the Anthropic Memory Tool, the OpenAI Agents SDK, Google ADK, LangChain and CrewAI.

These extras, `all-integrations` included, add the frameworks' client packages and nothing else. recall's hybrid search (embeddings beside keyword matching) also needs an embedding provider in the same environment. Without one, recall's search uses keyword matching and logs a line saying so.

### Anthropic Memory Tool

`SynaptMemoryTool` implements Anthropic's memory tool on top of recall. Claude views, creates and edits files, and recall stores them, so a later session can read them. Deleting a file hides it and does not erase its text; see below.

```bash
pip install "synapt[anthropic]"
```

**Before** (default memory, no cross-session persistence):

```python
from anthropic import Anthropic

client = Anthropic()
response = client.beta.messages.run_tools(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Remember that we use blue-green deploys"}],
    tools=[{"type": "memory_20250818", "name": "memory"}],
).until_done()
```

**After** (recall-backed memory):

```python
from anthropic import Anthropic
from synapt.integrations.anthropic import SynaptMemoryTool

client = Anthropic()
memory = SynaptMemoryTool()

response = client.beta.messages.run_tools(
    model="claude-sonnet-4-6",
    messages=[{"role": "user", "content": "Remember that we use blue-green deploys"}],
    tools=[memory],
).until_done()
```

An async variant (`SynaptAsyncMemoryTool`) is available for `AsyncAnthropic` clients.

What `create`, `str_replace` and `insert` write is saved to recall, and later sessions list it under a new name. A write that recall cannot keep, such as an empty file or a file longer than 4,000 characters, comes back as an error. A later session lists the 200 records written last; an edit or `delete` there changes the same record, also when the record is a fact you saved another way.

If you pass `project_root`, it must be the folder recall saves to (see [Recall data root](#recall-data-root)). With any other folder, later sessions do not list the files.

**A deleted file is hidden, not erased.** `delete` and `clear_all_memory` take a file out of search and out of later sessions; its text stays in the store. `clear_all_memory` takes the files this tool wrote and keeps facts saved another way. If a password or another secret was saved, change the secret first. Then `synapt recall redact --id <id> --value-file <file>` takes it out of the records, one id at a time; the ids are in `.synapt/recall/knowledge.jsonl`. Do this also when you edited the secret out: the earlier text is still in that file. The command says the value is still held until you have run it for every id that has it. After that the value is out of the saved records and their search. It can still be elsewhere: for example in session transcripts, in recall's log of past searches, in backups or in other recall stores, which this command does not change, and as old bytes in the database file, which a later release will be able to clear.

**If you used this tool before 0.31.1,** update. We tested 0.31.0, and the tool's own code is the same in every release since 0.24.2. There, some writes were lost although the tool answered that the file was created or edited: an empty text, a file longer than 4,000 characters (also after an edit), a text at a path that was deleted or renamed before, and a text the store could not take, for example while another process was writing. `create` at a path from an earlier session replaced that session's text. The update does not bring lost texts back. To check an important one, start a new session, open the file and read it.

What you cleared with 0.31.0 is still listed and still found after the update. So are the files in subfolders of a folder you deleted, and anything you deleted, edited or renamed in a later session than the one that wrote it. Look through the list and delete the old text again; that hides it. After a rename the same text stands there twice, under two names: delete only the one you do not want.

To search recall yourself, call `memory.get_context("your question")`. It matches by keyword; with an embedding provider installed it also matches by meaning.

### OpenAI Agents SDK

`SynaptSession` is a session persistence adapter for the Agents SDK `Session` protocol. Items are stored in SQLite with non-blocking async DB access. Recall search and memory context are available as convenience methods.

```bash
pip install "synapt[openai]"
```

**Before** (default SQLiteSession, no cross-session search):

```python
from agents import Agent, Runner
from agents.memory import SQLiteSession

session = SQLiteSession(session_id="user-123", db_path="sessions.db")
runner = Runner(agent=agent, session=session)
```

**After** (recall-backed session with memory context):

```python
from agents import Agent, Runner
from synapt.integrations.openai_agents import SynaptSession

session = SynaptSession(session_id="user-123")
runner = Runner(agent=agent, session=session)

# Retrieve recall context for agent prompts
context = session.get_memory_context("deployment strategy")

# Persist durable knowledge
session.save_to_recall("Always use UTC timestamps", category="convention")
```

### Google ADK

`SynaptMemoryService` is a drop-in replacement for ADK's `InMemoryMemoryService`. Session events are saved as recall knowledge nodes, so they outlast the process; `search_memory` returns those of the same app and user that share words with the query.

```bash
pip install "synapt[google-adk]"
```

**Before** (default in-memory, keyword-only search):

```python
from google.adk.agents import LlmAgent
from google.adk.memory import InMemoryMemoryService

memory = InMemoryMemoryService()
agent = LlmAgent(model="gemini-2.5-flash", name="my_agent", memory_service=memory)
```

**After** (recall-backed, kept on disk):

```python
from google.adk.agents import LlmAgent
from synapt.integrations.google_adk import SynaptMemoryService

memory = SynaptMemoryService()
agent = LlmAgent(model="gemini-2.5-flash", name="my_agent", memory_service=memory)
```

### LangChain

`SynaptChatMessageHistory` implements LangChain's `BaseChatMessageHistory`. Messages are stored in SQLite with WAL mode; recall search and knowledge persistence are one method call away.

```bash
pip install "synapt[langchain]"
```

```python
from langchain_core.messages import HumanMessage
from synapt.integrations.langchain import SynaptChatMessageHistory

history = SynaptChatMessageHistory(session_id="user-123")
history.add_messages([HumanMessage(content="hello")])
print(history.messages)

# Search across all indexed sessions
results = history.search("deployment config")

# Persist a decision as a durable knowledge node
history.save_to_recall("Always use UTC timestamps", category="convention")
```

Works with `RunnableWithMessageHistory`, `ConversationChain`, and any LangChain component that accepts a `BaseChatMessageHistory`.

### CrewAI

`SynaptMemory` provides long-term memory storage for CrewAI crews. Records are kept on disk and saved to recall as well. Search ranks records by the embeddings CrewAI saves with them.

```bash
pip install "synapt[crewai]"
```

```python
from synapt.integrations.crewai import SynaptMemory

memory = SynaptMemory()
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    memory=memory,
)
crew.kickoff()
```

### Claude Code

recall joins Claude Code as an MCP server (search, journals, channels, 20+ tools):

```bash
uv tool install synapt
claude mcp add synapt -- synapt server
synapt init
```

`synapt init --install-hooks` writes the session hooks for automatic transcript archiving into `~/.claude/settings.json` (plain `synapt init` does not touch your Claude settings).

The repository's `claude-plugin/` package also owns a bounded `SessionStart`
hook. Install it from this repository's marketplace:

```text
/plugin marketplace add synapt-dev/recall
/plugin install synapt-recall@synapt-plugins
```

Current recall context is then injected automatically without resuming an old
conversation. Do not also install the legacy global `SessionStart` hook because
Claude Code runs both registrations.

For shared workspaces, link `claude-plugin/project-settings.json` to
`.claude/settings.json`. After the folder is trusted, Claude Code prompts once
for the marketplace and plugin consent, then keeps the plugin updated.

### Codex CLI

Install synapt and register the MCP server:

```bash
uv tool install synapt
```

Add to `~/.codex/config.toml`:

```toml
[mcp_servers.synapt]
command = "synapt"
args = ["server"]

[mcp_servers.synapt.env]
# Codex does not pass shell-inherited environment variables to MCP server
# processes. Set here anything the synapt server must see (for example a
# non-default store root).
```

Note: Codex does not pass shell-inherited environment variables to MCP
server processes. If the synapt server must see any environment variable
(a non-default store root, an agent id), set it inside
`[mcp_servers.synapt.env]` in the config above, not in your shell.

Then initialize the project:

```bash
synapt init
```

The repository's `codex-plugin/` package owns the equivalent bounded
`SessionStart` hook and the bounded `SessionEnd` recovery checkpoint. A
gripspace can link that package's `hooks/hooks.json` to workspace
`.codex/hooks.json`, keeping the capability in recall while making continuity
automatic for every Codex session in the workspace.

### Session continuity policy

SessionStart recovery is intent-aware. A compaction-triggered start is always a
no-op because the runtime already carried the live conversation forward. The
default `automatic` policy also treats `/clear` as an intentional clean slate.

Set the policy globally in `~/.synapt/config.json` or per project in
`.synapt/recall/config.json`:

```json
{
  "session_start": {
    "continuity": "automatic"
  }
}
```

Available modes are `off`, `explicit`, `automatic`, and `always`. `explicit`
only injects recovery context for a runtime `resume`. `automatic` covers normal
startup, resume, and fork. `always` also crosses a clear boundary when that is
explicitly desired. `SYNAPT_SESSION_START_CONTINUITY` provides the equivalent
environment override.

### Recall data root

Every `recall_channel` response reports the absolute channel state store it
used. This makes identical calls from different worktrees distinguishable,
including empty results and failures after the store has been resolved.

Recall resolves its data root in this order:

1. an explicit project directory, or — when none was supplied —
   `SYNAPT_RECALL_ROOT`, then `GRIPSPACE_ROOT` (the workspace root GitGrip
   computes and exports on every spawn). Both must point at a directory that
   exists; a mistyped root is refused, never minted.
2. the repository's main worktree
3. the GitGrip workspace root
4. the top of the git checkout you are in, short of `$HOME`. Started in a
   subfolder, recall uses the checkout's store, not a new one in the
   subfolder. A submodule, or a repository made with `--separate-git-dir`,
   goes on using a store that already lies above it, one in `$HOME` itself
   included, as before; with none above, its store goes at its own top. A
   store recall made for one before, in the outer project's `.git/modules`
   or beside the separate git folder, is still used while no store lies
   above it. A folder you name (`--project`, `recall_code`'s `repo_root`)
   is not climbed from: it is used itself, as before, and a named
   subfolder with no store gets one there.
5. the current working directory — except `$HOME`, which is never made a store root
   (a store above every project is structurally wrong). An inference that falls
   all the way to `$HOME` is a named error, not a silent mint.

A store already made in a folder on the way up to that root is used instead
of it, so a store an older release made in a subfolder is still found from
there and from the folders below it. Nothing is moved or merged: history
already split over two stores stays split, and the other half is read with
the variable set, as in `SYNAPT_RECALL_ROOT=<folder> synapt recall journal
--list`. `build`, `rebuild`,
`catchup`, `setup`, the hooks and the other commands that write a whole
project's talk find their store the same way, but leave `SYNAPT_RECALL_ROOT`
and `GRIPSPACE_ROOT` out, so a build in one project never writes into the
store a variable names for another.

When another store is near the one in use, recall says so in one line on
stderr, naming both: a store further up that a nearer one won over (or the
one made before beside a submodule's git folder), a store
named by a root variable that a build leaves out, and, at a checkout's top, a
store a subfolder made. That last look goes at most two folders deep and
through at most 2,000 folders; it skips dot folders, `node_modules`, `venv`,
`build`, `dist`, `target`, `__pycache__` and folders with their own `.git`. A
store made deeper is not named. It runs once per process for each top, so a
store a subfolder gains while a server runs is named by the next process.

The reported path is operational provenance only. Public recall does not infer
or report the caller's identity from it.

### Running several agents on a 16 GB machine

An automatic index build (a compaction's rebuild, or an explicit `synapt recall catchup`) skips itself when free plus inactive memory is under 6 GB, and a session start's catchup does not build at all, so a machine with several agents open can go days without a fresh index. When that happens `synapt resume` and the session-start banner say so in one line, for example "index last built 2026-09-26; automatic build deferred 3 times (memory floor); run synapt recall build --no-embeddings"; close a few agents and run `synapt recall build` yourself, or set `SYNAPT_BUILD_MIN_FREE_GB` to a lower floor if you accept the memory cost.

## What `synapt init` does

Run from a project root:

```bash
synapt init
```

It will:
1. add `.synapt/` to `.gitignore`
2. archive project-relevant Claude Code and Codex transcripts
3. build the `.synapt/recall/index/recall.db` search index

It writes nothing outside the project, and it prints what it left undone with the
command for each. Two flags add the edits outside it, and each says what it will
write before it does:

- `--register-mcp` registers the Synapt MCP server in Claude Code (runs
  `claude mcp add`, which writes `.mcp.json` in the project; `--global` makes it
  user-wide and edits Claude Code's own config instead)
- `--install-hooks` writes bounded `SessionStart`, bounded `SessionEnd`
  checkpoint capture, and `PreCompact` hooks into `~/.claude/settings.json`,
  each calling the absolute path of the `synapt` it was run from. A settings
  file that is not valid JSON is left untouched.

`synapt recall setup` remains available as the explicit recall-scoped equivalent.

To switch automatic capture off, put a file named `no-auto-capture` in a folder's `.synapt/recall` folder, at
the top of a git checkout for the whole checkout. It holds for that folder and every folder below it, up to the
checkout's top, a subfolder with a store of its own included, and the one in the store recall uses holds wherever
that store lies. It stops what the `SessionStart`, `PreCompact` and `SessionEnd` hooks capture, and the copy of your
Claude Code memory files the MCP server makes when it starts; session start then prints one line naming the file.
Commands you type by hand, such as `synapt recall build`, still work. To undo it, delete the file.

The file does not remove what recall kept before. That stays until you delete the folder's `.synapt/recall`, which
takes everything in that store with it, saved facts and this file too. A chat belongs to the folder it was started in:
if you start one where recall records and move into a folder with the file, the chat is still kept, whole, the next time
recall looks at the folder it was started in.

## Remove recall and all its data

There is no command for this yet. These are the steps by hand, for macOS and Linux. They delete saved facts, journals
and copies of transcripts for good, so keep a copy first if you may want them back.

1. **Close** Claude Code, Codex and anything else that runs `synapt`, so that nothing writes while you delete.

2. **Take the hooks out** of `~/.claude/settings.json`, if synapt put any there: `synapt init --install-hooks` and
   `synapt recall install-hook` add them, and the setup of older versions added them without being asked. If you are not
   sure, run this: it changes only hooks that call synapt, keeps every other setting, and leaves the file as it was
   beside it, as `settings.json.before-synapt-removal`:

   ```bash
   python3 - <<'PY'
   import json, pathlib, shutil
   path = pathlib.Path.home() / ".claude" / "settings.json"
   before = path.with_name("settings.json.before-synapt-removal")
   if not before.exists():
       shutil.copy2(path, before)
   settings = json.loads(path.read_text(encoding="utf-8"))
   ours = lambda hook: all(word in hook.get("command", "") for word in ("synap", " recall "))
   kept = {}
   for event, groups in settings.get("hooks", {}).items():
       groups = [{**group, "hooks": [hook for hook in group.get("hooks", []) if not ours(hook)]} for group in groups]
       groups = [group for group in groups if group.get("hooks")]
       if groups:
           kept.update({event: groups})
   if "hooks" in settings:
       settings.update(hooks=kept)
   path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
   PY
   ```

3. **Take the server out** of your assistant. For Claude Code, run these in a terminal, in each project; one that finds
   nothing says so:

   ```bash
   claude mcp remove synapt -s local
   claude mcp remove synapt -s project
   claude mcp remove synapt -s user
   ```

   A project's `.mcp.json` stays, without our entry; delete it if nothing else is in it. If you installed the plugin:

   ```bash
   claude plugin uninstall synapt-recall@synapt-plugins
   claude plugin marketplace remove synapt-plugins
   ```

   For Codex, delete the `[mcp_servers.synapt]` and `[mcp_servers.synapt.env]` parts of `~/.codex/config.toml`.

   If you linked or copied a file from our plugin folders by hand, to `.codex/hooks.json` or `.claude/settings.json` in a
   project, take that out too.

4. **Find the data.** Each project has its own `.synapt` folder; the other two names are from older versions:

   ```bash
   find ~ -type d \( -name .synapt -o -name .synapse-recall -o -path '*/.synapse/recall' \) -prune 2>/dev/null
   ```

   This looks in your home folder only. If you have projects elsewhere, on another disk for instance, run it once more
   with that folder in place of `~`.

5. **Delete it**, one folder at a time. Leave the two that lie right in your home, `~/.synapt` and `~/.synapse-recall`,
   for the end. Put each other path from that list in place of `/path/to/project/.synapt`, and take the `.synapt/`
   line out of the project's `.gitignore`:

   ```bash
   rm -rf "/path/to/project/.synapt"
   ```

   `~/.synapt` holds your settings, team messages and the data of the framework integrations. Other synapt tools can
   keep files there too, and `~/.synapse-recall` is from an older version. So look first:

   ```bash
   ls -A ~/.synapt
   ```

   Do you know everything in that list, and can all of it go? Then:

   ```bash
   rm -rf ~/.synapt ~/.synapse-recall
   ```

6. **Remove the program**, the way you installed it: `uv tool uninstall synapt`, `pipx uninstall synapt`,
   `pip uninstall synapt` or `brew uninstall synapt`. A program file you downloaded from a release page: delete that
   file.

What these steps do not reach:

- `~/.claude/settings.json.before-synapt-removal` from step 2, a full copy of your old settings: delete it once your
  assistant works as you want
- your assistant's own transcripts, in `~/.claude/projects` and `~/.codex/sessions`; recall only read them
- a Hugging Face dataset, if you set up sync: delete it on their site
- archives you made with `synapt recall export`, and your backups
- a store kept elsewhere, through `SYNAPT_RECALL_ROOT` or a `.synapt` that is a link
- models an extra downloaded, in `~/.cache/huggingface`, which other programs may use too
- what `uv` and `pip` keep of packages they downloaded, in their own caches
- pictures and files uploaded in the dashboard, in `synapt-uploads` in the system's temporary folder

## Product tiers

synapt is one memory system with a clear adoption ladder:

### 1. Solo recall

Search prior sessions, file history, timelines, and journals on one machine.

```bash
synapt recall search "how did we fix auth"
synapt recall hidden
```

`synapt recall hidden` lists the saved facts that an earlier build hid although their words differ.
It then lists, by id only, the facts a build set aside because a later fact took their id;
`--show <id>` prints the words and tags of one and changes nothing, `--restore <id>` brings one back
with its confidence, tags, sessions, turns and dates, and
`--drop <id>` removes the last saved copy of one (the session transcript it came from may still hold its words). They are kept in
`.synapt/recall/knowledge-set-aside.jsonl`, which is never exported and which `synapt recall redact` reaches too.
Last, it lists superseded or contradicted facts with no record that the tool put them down, with their words;
consolidate will not write these back by itself, and `--restore <id>` brings one back.

File history and timelines are MCP tools your agent calls:

```python
recall_files(pattern="src/auth.py")
recall_timeline()
```

### 2. Multi-agent memory

Add channels, directives, reminders, and task claims for coordinated execution across worktrees and agents.

```python
recall_channel(action="join", channel="dev", name="Atlas")
recall_channel(action="intent", channel="dev", message="reviewing PR #403")
recall_channel(action="claim", channel="dev", message="m_abc123")
```

### 3. Dashboard

Expose the same shared operational memory in a browser-facing mission-control surface.

The dashboard has no login, so it answers only its own page: a request
addressed to a host name other than an IP address or `localhost`, or sent from
a page on another site or another port, is refused. A request the browser
marks as sent by another site is refused too, except opening its pages from a
link; over plain http to a LAN address or a machine name a browser may not send
that mark. No other site can show the dashboard inside a frame. With `--host`
set to another address than this machine, anyone on that network can still use
the dashboard, since it has no login; do not do that on a network you do not
trust. If you open it by a machine name or through a proxy, name that host when
you start it:

```bash
synapt dashboard --allow-host mybox.local
```

### 4. Spawn / orchestration

Use synapt as the memory and coordination substrate beneath higher-level agent orchestration.

## Core features

- **Hybrid search**: BM25 + embeddings + reciprocal rank fusion + reranking
- **File-aware recall**: find where a file, bug, issue, or decision was handled before
- **Journal + knowledge**: durable summaries, extracted facts, contradictions, and timeline arcs
- **Agent channels**: shared append-only coordination across sessions and worktrees
- **Cross-client memory**: Claude Code and Codex transcripts converge into one searchable system
- **Portable archive**: export/import `.synapt-archive` state between machines
- **Plugin system**: extend MCP tools and CLI commands through Python entry points

## Benchmarks

### LOCOMO

LOCOMO evaluates long conversational memory over 10 conversations and 1540 QA pairs.

**Note, 2026-12-24: we are checking how synapt's own LOCOMO answers were scored; synapt's figures may change.**

*Selected published LOCOMO results as of 2026-05-21. Methodologies vary across systems including judge model, benchmark harness, and conversation count. This table does not present a comparable leaderboard. synapt's 72.4 is from our audit of March 2026, with gpt-4o-mini as the judge. Rows marked `[methodology-caveat]` use different judge models or harnesses and are not directly comparable to synapt's audited run. Rows marked `[historical: ENGRAM paper]` reflect each system's score as published in the ENGRAM paper Table 1 with the shared gpt-4o-mini backbone, which may have been superseded by newer releases from those systems under different methodologies.*

| System | LOCOMO J-score | Multi-Hop | Temporal | Methodology / Source |
|--------|---------------:|----------:|---------:|----------------------|
| EverCore `[methodology-caveat]` | 93.05 | — | — | EverOS repo + EverMemOS paper ([arXiv:2601.02163](https://arxiv.org/abs/2601.02163)); judge/harness pending verification |
| Hindsight `[methodology-caveat]` | 92.0 (AMB) / 89.61 (paper) | — | — | Hindsight AMB benchmark page + paper ([arXiv:2512.12818](https://arxiv.org/abs/2512.12818)) |
| MemMachine `[methodology-caveat]` | 91.69 | — | — | [arXiv:2604.04853](https://arxiv.org/abs/2604.04853) + Apache-2.0 repo; gpt-4.1-mini agent mode |
| Mem0 managed `[methodology-caveat]` | 92.5 (top 200) / 91.8 (top 50) | — | — | [mem0ai/memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) README, read 2026-12-24; managed-platform optimizations not in OSS SDK |
| Engram `[historical: ENGRAM paper]` | 77.55 ± 0.13 | 79.79 | 70.79 | ENGRAM paper Table 1 ([arXiv:2511.12960](https://arxiv.org/abs/2511.12960)); shared gpt-4o-mini backbone |
| Zep\* (Memobase-team corrected) `[methodology-caveat]` | 75.14 | — | — | Memobase LOCOMO docs; supersedes the ENGRAM Zep row |
| Memobase v0.0.37 `[methodology-caveat]` | 75.78 | — | 85.05 | Memobase LOCOMO docs; judge may be gpt-4o not gpt-4o-mini |
| memOS `[historical: ENGRAM paper]` | 72.99 ± 0.14 | 63.70 | 72.68 | ENGRAM paper Table 1 |
| Full-Context `[historical: ENGRAM paper]` | 72.60 ± 0.07 | — | — | ENGRAM paper Table 1; upper-bound control |
| **synapt (audited)** | 72.4 | 70.92 | 59.19 | March 2026 audited rerun; gpt-4o-mini judge; Ministral 8B cloud enrich |
| Mem0 `[historical: ENGRAM paper]` | 64.73 ± 0.17 | 57.85 | 53.34 | ENGRAM paper Table 1; Mem0's newer releases use different methodologies (see Mem0 managed row) |
| Zep `[historical: ENGRAM paper]` | 42.29 ± 0.18 | 42.10 | 19.47 | ENGRAM paper Table 1; see Zep\* row for the Memobase-team corrected number |

How to read this table:
- synapt's 72.4 was scored by gpt-4o-mini on the 1540 questions of LOCOMO's 10 conversations; the files of the audit's runs are not published
- LOCOMO rankings shift with judge model, harness version, and OSS-versus-managed-platform scope. This table does not assert a leaderboard position

Sources:
- [LOCOMO benchmark](https://snap-research.github.io/locomo/)
- [Mem0 paper](https://arxiv.org/abs/2504.19413)
- [ENGRAM paper](https://arxiv.org/abs/2511.12960)
- [Hindsight paper](https://arxiv.org/abs/2512.12818)
- [MemMachine paper](https://arxiv.org/abs/2604.04853)
- [EverMemOS paper](https://arxiv.org/abs/2601.02163)
- [Memobase LOCOMO benchmark](https://github.com/memodb-io/memobase/blob/main/docs/experiments/locomo-benchmark/README.md)

### CodeMemo

CodeMemo evaluates coding-memory tasks across factual recall, debugging context, architecture, temporal ordering, conventions, and cross-session continuity.

No results are shown here. An earlier table compared synapt with another system; it was withdrawn on 2026-12-24, because the two were not scored on the same questions and its figures cannot be reproduced from files in this repository.

Source:
- [CodeMemo benchmark](https://github.com/synapt-dev/recall/blob/main/evaluation/codememo/README.md)

## Security and compliance

synapt is built for teams that care where memory lives and how it is inspected.

- **Local-first by default**: transcripts, channels, journals, and indexes live on disk under `.synapt/`
- **No mandatory cloud memory backend**: core recall works locally
- **Inspectable storage**: JSONL transcripts plus SQLite/FTS5 state
- **Portable backup path**: export/import via `.synapt-archive`
- **Optional remote behavior is explicit**: sync and plugin integrations are opt-in

For disclosure and reporting policy, see [SECURITY.md](https://github.com/synapt-dev/recall/blob/main/SECURITY.md).

## Example workflows

Search a prior fix:

```bash
synapt recall search "why did we disable snippets in retrieval-only mode"
```

See what a damaged or missing transcript pack index needs, then mend it (the old pack index is set aside first; the whole pack is read, past a session that was cut short):

```bash
synapt recall pack repair
synapt recall pack repair --write
```

A damaged line beside a session cut short stops the repair, since the line may be that session's row. To drop such lines all the same (the old pack index is set aside first, never deleted):

```bash
synapt recall pack repair --drop-damaged --write
```

Find a file’s prior context (an MCP tool your agent calls):

```python
recall_files(pattern="src/synapt/recall/channel.py")
```

Run Codex on a timed review loop:

```bash
./scripts/codex-loop.sh \
  --interval 60 \
  --prompt "check #dev, review fresh PRs, or pick up the next unowned task. Post what you're doing in #dev." \
  -- --full-auto
```

## Why teams adopt it

Without memory, every new assistant session starts as a stranger.

With synapt, teams can:
- recover prior decisions instead of re-deriving them
- hand off work without losing context
- coordinate multiple agents without duplicating effort
- keep operational memory local, inspectable, and portable

That is the difference between an assistant demo and an operational system.
