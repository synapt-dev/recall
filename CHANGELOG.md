# Changelog

All notable changes to synapt are documented here.

## [Unreleased]

### Changed
- **A concise search answers its first search after a rest much sooner.** Opening a store
  read the text of every chunk at once, to see whether its vectors were still current, and a
  concise search then loaded every chunk vector as well, though it searches only saved facts
  and topic summaries. Both now wait for the first search that needs the chunk vectors: any
  depth but concise, a search limited to the newest sessions, and the cross-session links.
  The wait moves; it does not go away. The first plain search after a concise one now pays it.
  A plain search on its own takes as long as before. A store whose text changed now
  starts its rebuild at the first search that needs the chunk vectors, not when it opens, so
  new or edited chunks are searched by meaning only after the first plain search has started
  that rebuild. A store with no chunk vectors yet still starts its first build when it opens.
  Saved facts with no vector (left by consolidation, an import, or a save while no model was
  there) no longer wait for that rebuild: the first concise search fills them in beside its
  answer, with the model it already holds, and the next concise search finds them by
  meaning. A fill that fails is tried once more by a later concise search, and its last
  warning says recall will not try again until the store is opened anew. A store that
  already holds such facts is healed the same way. After a fill, the next concise search reads the facts' vectors again. When the check or a fill fails, the log
  names the kind of error, or the column SQLite could not read, and never a stored turn's words.
- **`synapt recall consolidate` gets to its end on a large store.** At 8,000 saved facts each new fact embedded all
  the old ones again, and the last step compared every pair one by one for over 20 minutes, so a run with a time
  limit was stopped before it saved its merges, while the decision log already named them. The old facts are now
  embedded once a run, only facts that say the same words are compared, and the log is written after the merges are
  saved. The same facts merge as before, and a full build still lists the look-alikes;
  it is only faster where numpy is installed.
- **`synapt recall consolidate --list-merges`** writes the merges the next run would make to `merge-list.json` beside
  the saved facts, with the call that brings each one back, and changes nothing.
- **A fact corrected in 0.25.2 or older stays corrected after an upgrade.** Those releases wrote a confirmed
  correction to the search index only; the file of saved facts kept the old one. After an upgrade the session start
  showed the old fact, and a consolidation, or a build that merged two facts, made it active again. The start now
  takes the index's word where the file has nothing later, and a build or a consolidation writes the correction,
  and the fact that replaced the old one, into the file. A fact saved again after its correction stays.
- **After a compaction the session start shows what was said just before it.** The start used to do
  nothing after a compaction, so the agent woke with the client's summary alone and the person's last
  words, often the order being worked on, were out of its view. It now reads the client's own chat file
  from its end, past the compactions before (the person's words from before them have been through
  two summaries; an older summary or block is not the person's words), under a first line that says whose
  words these are, names the chat file, and says they are a record of what was said and not a new order
  ("word for word" only when no message of the person shown is cut or had a secret removed). A short
  message of the person, under 80 characters, comes with the agent's last sentence before it, marked as
  the agent's, so that "yes, the second one" keeps its question. It is chosen by what the client loses: on
  Claude Code the person's own words first, newest first, each with its time (when they do not all fit,
  the chat's first message, which says what the work was for, comes right after the newest), then the
  agent's answers
  without the very last one, which the client keeps; on Codex, which keeps the person's words itself, only
  the agent's answers. A long message is cut with a mark naming the chat file. It stays inside the
  client's limit (10,000 characters for Claude Code, 3,000 for Codex), and the last lines say how many of
  the person's messages and the agent's answers are left out, and where the chat file is. Secrets are
  masked as in the transcript copies; nothing new is saved. The policy `off` silences it. Each such
  start leaves one row in the run log: when, the chat id, the client, how many of the person's words and
  of the agent's answers went in and were left out, and the characters; or the reason there was nothing
  (`off` among them), or that it failed. Never the chat's text. The hook and
  both plugins now run on `compact`; an install made before says so in one line at the start until
  `synapt recall setup --install-hooks` is run again.
- **The hook before a compaction works from where the session started.** It took its project from the
  folder the shell was in, so after a `cd` into a subfolder it rebuilt nothing and left no trace. It now
  takes `CLAUDE_PROJECT_DIR`, else the folder the client names, leaves a row even when there is nothing to
  rebuild, and prints its progress on stderr: Claude Code hands this hook's stdout to its summarizer as
  instructions.
- **The session start fits what Claude Code puts before the model.** Claude Code takes up to 10,000
  characters of a hook's output whole; over that it saves the output to a file, shows the model the first
  2,000 characters and does not ask it to read the rest. The wake allowed itself 24,000 bytes, so a long
  start lost its facts, reminders and open steps without a word, and a one-time reminder in the lost part
  was taken out as shown. The wake now counts as the client does (UTF-16 units: "é" is one character, an
  emoji outside the basic plane is two) and stays under 9,000, leaving room for the line printed after
  it. The latest journal entry, where the open steps are, and the reminders take their room first; the
  other sources share what remains in the order they print, a cut names the tool that gives the rest
  (`recall_journal`, `recall_channel`, `recall_remind list`, ...) and a source left no room is named at
  the end. Reminders are counted in characters as well as items, and a one-time reminder is taken out only
  when it stood whole in the part the client shows; one that did not fit is there at the next start. A
  reminder too long for the reminders' room is printed as its beginning and `(cut; recall_remind list)`,
  and the list goes on past it; those that fit whole take their places first, one-time ones before sticky
  ones, so long ones, never shown whole and never taken out, cannot keep a short one behind them from
  showing. A reminder of several lines is printed whole or counted as cut, never as its first line alone.
  `recall startup --compact` keeps its 24,000 budget.
- **A search finds what was said a few minutes ago in a long running chat.** The search parsed the whole
  running chat on every call and then threw the work away when the index held any part of it, so on a
  large chat it took more than a minute and missed the newest words. It now asks the store up to which byte
  it holds the chat and reads only the end after that byte, newest first, under a size and a time limit,
  and opens the turns holding the most of your words first; when a limit leaves something out, the block
  says so. Lines added to a turn the index already
  holds are shown on their own and marked as such. The refresh before a search now has one second instead
  of five (the environment setting still overrides), takes at least one step, and no longer hashes the part
  it already indexed again on each search.
- **Consolidation chooses the journal entries it sends by a list of what runs took, not by time.** It
  used to send what was newer than the time of the last run, so an entry enriched or written later with
  an older time was passed over, and `import --merge` dropped that time, so the next run sent the whole
  journal to the model again. The store now lists the entries a run took, an entry like no other among
  them: it is passed by and does not become a fact by a plain run, as before; `--force` looks at all
  again. A merge keeps what either store took and sends what neither took. A run that makes no fact at
  all does not move the time and lists none of its new entries, so the next run sends them again, as
  before; only a group that had failed before and now went through is listed.
  `import` says what waits and how many the next plain run sends at most (new entries go once there are
  three, entries of failed groups whatever the number), a run says how many it takes, and the
  `recall_consolidate` tool sends nothing above 50 entries until it is called with `confirm=true`; its
  answer tells the agent to ask its user first and give them the count. The first run after the update
  writes the list at once, also when nothing is new: what the old time passed, in the journal of every
  worktree of the store, counts as taken, so a run in one worktree does not send another worktree's old
  entries. Entries an earlier version passed over stay passed over: `synapt recall consolidate --force`
  takes them, and sends the whole journal to the consolidation model once, which costs what a first
  consolidation of that journal costs. A damaged note of failed groups is read as none and logged; it
  stopped `synapt recall consolidate` before. A group that failed in one worktree keeps its place and its
  count when a run in another worktree comes between. An older recall that runs on the same store meanwhile,
  as after an update while an old server is still up, moves the time and not the list, so the next run
  sends what the older one took once more; that costs one sending and loses nothing.
- **Installing synapt with pip no longer forces one exact version of the `mcp` package.** It asked for
  `mcp[cli]==1.28.1`, so installing it beside another tool that needs a different `mcp` 1.x failed to
  resolve. It now takes any `mcp` from 1.21.1 up to, not including, 2.0. The released binary
  still carries the locked 1.28.1. The floor is 1.21.1 because 1.21.0 fails at import with current
  pydantic.
- **`synapt recall search` shows the answer without lines about setup before it.** A search no
  longer prints the content profile, "sentence-transformers not installed", "Ollama embeddings
  unavailable" or "No embedding provider found"; it shows warnings and up, and the other commands
  (`build`, `init`, `setup` and the rest) still show their progress. When the store holds vectors
  and nothing here can read them now, so search runs on words alone where it also ran on meaning,
  search says so in one line on stderr, with how to get it back. An Ollama model of the wrong width,
  embeddings that fail to load and a failed hybrid search still warn as before. Search's stdout is
  unchanged.
- **`synapt init` says once, in one line, when search will look for your words only**, and how
  to add search by meaning: install `"synapt[all]"` (several GB) the way you installed synapt (uv
  tool, pipx or pip). It says nothing about it when an embedding provider is at work. The line takes the place of
  the setup lines about the same; `synapt recall stats` still reports it when asked.
- **A session start no longer reads again the past sessions that changed nothing.** If your
  sessions start slowly on a project with many past sessions, this is for you. The catch-up kept
  opening every past transcript that never got a journal entry, at every start. It now remembers,
  in the project's own store beside its copied transcripts, which transcripts it read and found
  nothing in, for the folder it read them for, and skips them while they keep their size and time.
  Not beside the journal: SYNAPT_RECALL_ROOT or GRIPSPACE_ROOT can send the journal to another
  store, and this file names this project's transcripts. A transcript that grows or changes, or
  one that could not be read, is read again. If that file is lost or damaged, the start reads
  everything as before.
- **Recall started in a subfolder of a git checkout now uses the checkout's store.** If you already
  use recall from a subfolder of a git checkout, it keeps using the memory saved there; a subfolder
  you have not used before now shares the checkout's memory instead of starting empty. It takes the
  nearest store on the way up to the checkout's top, or makes one at the top, and no longer makes a
  store of its own in the subfolder. A folder whose `.synapt/recall` holds only your own recall
  files (the `no-auto-capture` file, reminders, settings or copied transcripts) counts as a store too. A store you already have in a subfolder stays where it is and
  is still used from there and from the folders below it, for as long as it is there; nothing is
  moved or merged, so history already split over two stores stays split, and when another store is
  near the one in use recall names both, at session start and in one line on stderr. A submodule, or a repository made with
  `--separate-git-dir`, goes on using a store that already lies above it, one in the home folder
  included; with none above, its store now goes at its own top, no longer inside the outer
  project's `.git` or beside the separate git folder. A store recall made before inside the outer
  project's `.git` is still used while no store lies above it; one beside a separate git folder
  is not (see 0.31.3). `build`, `rebuild`, `setup`, `catchup`, the hooks and
  the other commands that write a whole project's talk find their store the same way, and still
  leave `SYNAPT_RECALL_ROOT` and `GRIPSPACE_ROOT` out. A folder you name (`--project`,
  `recall_code`'s `repo_root`) is used as before. `import --path` into a subfolder of a checkout
  is now refused, and the refusal prints the two commands that work. A journal write that makes a
  store now keeps it out of git.
- **A keyword miss on a store with saved facts says so, and lists them when they fit.** `recall_quick`
  and `recall_search` used to answer "0 sessions across 0 chunks" over a store with fifty saved facts,
  and `recall_quick` added "Proceeding fresh is reasonable" and a hint to save the fact again. When
  the search matched by words alone and missed, both now say how many saved facts exist and that the
  answer may be saved in other words, then list every fact that stands or is in question and whose
  end date has not passed, newest first, one line each, when the lines come to 4000 characters or
  fewer; above that they give the count and ask for other words. `recall_quick` drops the two lines.
  A store whose only facts are in question, which said the index was empty, now lists them. A store
  with no saved fact, or only facts that were put down or have passed their end date, answers as
  before, and so does a miss after a search by meaning, a search narrowed by a date bound (given
  or taken from the query) or `min_confidence`, and the grep hook's fast path. Facts that cannot be read leave the answer as it
  was, with a line that says so.
- **The Claude Code and Codex plugins are now 0.3.1, so an update brings their new start hook.** The hook that
  starts recall after a compaction is a file of the plugin, and Claude Code keeps the copy it has until the
  plugin's version changes. A release now stops if a plugin's files changed and its version did not.
- **A `no-auto-capture` file holds for every folder below it, up to the checkout's top.** Put in
  `.synapt/recall` at the top of a git checkout, it now switches automatic capture off in every
  subfolder too, one with a store of its own included; the one in the store in use still counts. In
  0.31.1 only the file in the store in use counted, so a subfolder with its own store went on
  capturing under a no at the top. Session start now prints one line naming the file instead of
  saying nothing; `stats` and `setup` name it too. Commands typed by hand still work.

### Fixed
- **`synapt recall allow` on Windows tries again when another process has its file open.** When several ran at the
  same moment, one could end with "Access is denied" and its line was not written. A read at such a moment
  was taken as "nothing allowed". Both now try again for about a second. If the file is still refused then, the
  command says so and the file stays as it was. The fault came with 0.31.3.
- **Recall's log and the lines its commands print no longer quote a damaged text from the store.** When a stored
  text is not valid UTF-8, SQLite's error quotes it whole, and recall wrote that error to its log: a chat turn or a
  saved fact, and a key or an address in it, could end up there. It took a damaged row to happen, for example when
  search by meaning met one. The lines now name the kind of error, with SQLite's words up to the quoted text; an
  error from another library is named by its kind alone. Where the log had a traceback it still says where it
  happened. **Every release up to 0.31.2 has such lines.** Recall writes its log to standard error and
  keeps no file of it, so an old one is where your client or your shell kept that output: look there for "with
  text" after "Could not decode to UTF-8", and delete what should not stay. Still open: an error nobody caught,
  which Python prints itself, and a few replies that carry an error's text.
- **A build after a first search makes the vectors at once.** With search by meaning installed, `synapt recall
  search` on a new store starts the first vectors in the background and exits; the build after it waited five
  minutes for a process that was gone, printed "0 of 60 chunks" and ended without making any. A claim on the
  build now ends with its process when that ran on the same computer (on Linux, in the same process
  namespace, so a search in a sandbox leaves a build outside alone), and a build that waited for another one
  makes what that one left.
- **A search after a build that was killed says the build did not finish, not "No results found."**
  A build killed from outside (out of memory, or ended by the system) could not say it stopped, and
  a search then answered "No results found." as if there were nothing to find. Now a search there
  says "The last index build did not finish, so nothing was saved to search yet. Run `synapt init`
  again to finish it.", or, when part of the index was saved, gives the results and says on stderr
  that the index may be missing recent chats or topic groups. MCP searches say the same above the
  freshness line. While a build is running over an empty index, a search says so. The next
  `synapt init` says it builds on what the last build left, and `synapt init` now builds
  incrementally, so a second init reads only what changed; `synapt recall build --full` reads
  everything again. A second `synapt init` or `synapt recall build` that finds nothing new now
  builds the embeddings when a provider was installed since the first, as it says it does; before,
  it said "building them now" and built none.
- **A fact you had recall forget is no longer listed by the Anthropic memory tool.** A later session
  of the memory tool still listed a forgotten fact under a file name made of its first words, and
  opened it whole; a fact replaced by a correction, or merged into another, was listed the same way.
  The memory tool now lists only facts that stand, and facts in question (contested); a fact
  forgotten, retracted, superseded or contradicted, or with a state the tool does not know, is left
  out. Nothing in the store changes: a forgotten fact is still kept as forgotten, and a name it was
  listed under can be used for a new file.
- **Messages about search by meaning name an install that works for a uv tool or pipx install too.** Three of them
  said `pip install sentence-transformers`, which such an install never sees. Stats told a person with nothing
  installed to run a build, which makes no vector there; it now says what to install first, and says when a store
  holds vectors that nothing here can read.
- **`synapt orient` prints the newest journal entry's decisions under DECIDED, not RULED OUT.** The JSON key `ruled_out` is unchanged.
- **A search finds words in any alphabet, and words with accents.** The question was cut to the letters a to z
  before it was asked, so "überweisung", "año", "ключ" or "مفتاح" found nothing, or a wrong piece of a word. The
  whole word is asked for now, and an English word written against other letters ("Dockerを再起動") as well.
  The index is the same, so no rebuild is needed. Languages written without spaces (Chinese, Japanese, Thai)
  are still found only where spaces or signs stand around the word.
- **The open pull request line at session start no longer has `gh` send a usage event.** On a branch,
  recall runs `gh pr list` to show the open pull request, and `gh` sends a usage event of its own
  unless it is turned off (`GH_TELEMETRY=false`, `DO_NOT_TRACK`, or `gh config set telemetry disabled`).
  recall now sets `GH_TELEMETRY=false` for that one call and hands on the rest of your environment as it is. If you set `GH_TELEMETRY` yourself, your value is used.
- **A journal entry you write by hand is found in a project with no chats.** `recall build` stopped with
  "no transcripts found" when the project had no chat transcripts and no saved facts, so an entry written
  with `recall journal --write` was never indexed and search said there was no index; the build now runs
  when any worktree's journal has an entry. An entry written in another worktree of the same project is
  also read by a build run from any of them, where before it was read only when that worktree had chats
  archived. A journal line that cannot be read is skipped and named by its number, and the rest is built.
- **A tool call with a word it does not use now says so and does nothing.** Notes sent to
  `recall_journal` without `action="write"` were dropped and an old entry came back as if all was well;
  `recall_remind(action="clear", text=...)` cleared every reminder, sticky ones too; and
  `recall_save(retract=true, content=...)` hid the fact and dropped the new words. Each now answers with
  an error that names the word and the call to send instead, and nothing is read, written or cleared.
  A field sent at its default (empty, null or false) passes as before, and `reminder_id=""` on clear
  still clears nothing.
- **Under a `no-auto-capture` file, the SessionEnd checkpoint and the MCP server's memory sync write nothing.** Both
  went on under a no: the `SessionEnd` hook wrote `checkpoint.json` with your last words, and the MCP server copied
  your Claude Code memory files into its index when it started. Both now ask the same file. The checkpoint says one
  line on stderr, whoever starts it, the server one line naming the file.
  The `PreCompact` and `SessionEnd` hooks also ask it for the project the session started in, when the session has moved
  to another folder.
- **After one section of a memory file is edited, recall keeps finding your memory files.** When Claude
  edited one section of a memory file with two headings, the next start of recall could no longer index
  the memory files, and nothing in any of them was found from then on; the one sign was a line on stderr,
  `[claude_memory] iterator_failed: 0 file(s), generation None`. A memory file removed and put back
  unchanged, or a text changed back to its older words, did the same. The section that had not changed
  was refused as a duplicate of its own earlier copy, which was kept in the index marked deleted. Recall
  now takes out a replaced or removed section instead of marking it. A store that already has this fault
  stays stuck until the first start with this version and heals at that start, with nothing for you to do: the sections marked deleted by
  an earlier version are taken out before the memory files are indexed again.
- **A date recall cannot read is refused, not guessed.** `after` and `before` (in `recall_search`,
  `recall_files`, `recall_sessions`, `recall_timeline`, `synapt recall search` and `synapt recall sessions`)
  were compared as text and never checked: `before=yesterday` kept everything and `after=yesterday` nothing,
  `12/26/2026` was read by its month, a time with an offset was read as if it were UTC, and a turn stored at
  `12:00:00.000Z` fell outside `after=...T12:00:00Z`. Now you write a day as `2026-12-26` or a time as
  `2026-12-26T14:00:00Z` (an offset such as `-06:00`, a fraction of a second or a space for the T is fine; no zone
  means UTC). Anything else, also `yesterday`, `today` or `2026-02-30`, gets one line saying it is not a date recall
  can read and that nothing was searched, and the commands exit non-zero. `after` counts from that day on, the day
  itself included; `before` up to that day, the day itself not included; days are UTC. A blank value is left out, so a
  question that says "last week" still sets the dates when `after=""` is passed. The dashboard refuses a `since` it
  cannot read instead of showing every message since 1970.
- **Confirming a queued contradiction no longer closes it with the approved words written
  nowhere.** consolidate queues a contradiction against a fact it has written to
  `knowledge.jsonl`, and copies that file into the index only at its end. A confirm before
  then, while consolidate was still running or after it was stopped with Ctrl-C, found no old
  fact in the index, wrote nothing, closed the entry as confirmed and answered "old node
  superseded"; consolidate then copied the old fact into the index as active. The confirm now
  takes the old fact from `knowledge.jsonl` and makes the change there first, then in the
  index, and closes the entry last, so a confirm stopped part way leaves the entry pending
  and confirming it again finishes the change. Where neither store holds the old fact, the
  entry stays pending and the answer says that nothing was changed; it names ids and states,
  never the words of either fact. A store that already met this keeps the entry closed as
  confirmed and the old fact active, until you make the change yourself. The approved words
  are still in that entry, in the `new_content` column of the `pending_contradictions` table
  of `.synapt/recall/index/recall.db` (`index.db` in a split store); no command of recall
  lists a closed entry or confirms it again. Give them, with the old fact's id, to
  `recall_contradict` with `action="correct"` and `new_content`, once a sync or a finished
  consolidate has brought the old fact into the index. The sync that copies `knowledge.jsonl`
  into the index now holds the lock every save to that file takes, from its read to the end of
  its index write, so a save that lands while it runs, a confirm or any other, waits and is
  written to both stores after it, where before the sync wrote over the index what it had read
  before the save. A store this already happened to, with the old fact replaced in
  `knowledge.jsonl` and still active in the index, is put right by the next sync, which
  consolidate runs when it has new entries to read; until then search still shows the old fact.
- **Forgetting a fact no longer says its words back.** `recall_contradict` with `forget`
  answered "Content was:" and the first hundred characters of the fact, and that answer
  goes into the session transcript, which recall archives and searches. It now names the
  fact's id and that it is archived; a sentence about a damaged line follows only when one
  still hides the fact. A fact you forgot before stays archived in `knowledge.jsonl` and
  the index, as before, but its words stay where the old answer put them: in the
  transcript of that session and in recall's archived copy of it, where a search can still
  find them. This change does not take them out, and no recall command does:
  `synapt recall redact` takes a value out of `knowledge.jsonl` and the index and can
  count the transcript chunks that still hold it, but leaves saved transcripts as they are.
- **The code index carries its parsers.** Until now the parsers were fetched from GitHub at first use, and
  behind a firewall the code search found nothing. The `code-index` extra now installs tree-sitter with one
  package per language (tree-sitter-python, -javascript, -typescript, -rust, -go) in place of
  tree-sitter-language-pack. A language whose parser is missing or does not load is named in the answer with
  the reason and what to install, and its files are left unindexed so a later run picks them up. After an
  upgrade, install again with the extra you already have, for example `uv tool install "synapt[all]"` or
  `uv tool install "synapt[code-index]"`, to get the five packages; `uv tool install` drops an extra you do
  not name.
- **A `.tsx` file gives its names and imports to the code index.** It was parsed, but nothing in it was
  recorded, so its functions, classes and imports never came back. A file the index has already seen is
  read again only when it changes; to have every `.tsx` file read now, delete `code_index.db` in that
  repository's recall data folder and search again (the answer for a single repository prints its path).
- **The memory sync counts a file as synced only when the save says it wrote it, not when its
  reply holds the word "saved".** A save that failed answers "Knowledge save failed:" with the
  error, and when that error named a path holding "saved" (a folder `saved-work`), as it does
  when the store cannot be written, the sync counted the file as synced and said "complete"
  while the store did not have it. The other way round, a re-sync of a file whose update got
  its vector answered "updated ... embedded for vector search", with no "saved" in it, and the
  sync called that good file an error. The save now hands the sync what it did, and the sync
  counts by that; any other answer is an error that names the file and the first line of the
  reply. What `recall_save` says is unchanged, word for word. If a sync of yours said
  "complete" while the store could not be written, the files it could not write are not in
  your store, or the store holds their older text: nothing records them as synced, so the next
  sync that can write the store takes them up by itself, and until then search does not see
  them, or sees the older text.
- **A saved fact that another fact's id stood over is set aside, not deleted, when the store is
  tidied.** Two long facts that begin with the same words could get the same id, and the
  later one stood in place of the first. The first one's words stayed in
  `.synapt/recall/knowledge.jsonl` only until the next tidy of that file, which removed them
  for good and called them a "stale version". The file is tidied when a build indexes
  something new (one you run with `synapt recall build`, one your agent's build tool starts, or
  the one the hook runs as your agent compacts its context), when you import an archive with
  `--merge`, and when facts that say the same words are merged (in a build, or after
  `synapt recall consolidate`). An import with `--merge` could also bring a fact with the id of
  one of yours, and yours was gone. From this release on, each of those first copies the earlier
  fact, cleaned of anything that looks like a secret, to
  `.synapt/recall/knowledge-set-aside.jsonl`, and the build names it by id, never by its
  words. `synapt recall hidden` lists them by id only; `--show <id>` prints the words, dates and
  status of one and changes nothing, `--restore <id>` brings one back as a fact of its own,
  with the confidence, tags, sessions, turns and dates it was saved with, and
  `--drop <id>` removes the last saved copy of one. The session transcript it came from may
  still be in the store and hold its words; `--drop` does not look there. A fact that was retracted, forgotten or
  replaced is kept with that status and is not offered back. If that file cannot be written,
  the tidy does not run, `knowledge.jsonl` stays as it was, and the build or the import says
  so in one line; `synapt recall consolidate` keeps what it made and says so in its log.
  `synapt recall redact` reaches the file too, in the words and the tags of a fact there, and
  names the id a fact it rewrote comes back under now. It is never exported, and an import that
  replaces the store keeps it. `synapt recall stats` and the closing lines of a build name a
  line of it that recall cannot read, as they do for the other store files. On Linux and macOS
  only you can read it; on Windows it has the rights of its folder, and since the store is
  rewritten in place there, a stop in the middle of a tidy can cut `knowledge.jsonl` short, as
  before, though the set-aside file is written first.
  What stays as it is: a fact tidied away before this release is in no file of the store any
  more, and nothing brings it back. Its words may still be in the session transcript it came
  from, in a copy of the store kept by an earlier import, or in an archive you exported; recall
  does not look there by itself. Two such facts still share an id; until that is fixed, each
  new pair is set aside at its next tidy. When an archive brings a fact with the id of one of
  yours and yours was changed last, yours stays and the archive's is not added; it is still in the
  archive. An older version of a fact you changed can stand in
  the list too, if the change was made by a release that kept no date for it; read it with
  `--show`, then drop it, or leave it.
- **consolidate no longer writes back a fact you put down because your notes say it again.** A
  fact you retracted, forgot, corrected or turned down in a review stays as you left it when a later
  run finds its words in your notes, in any capitals. The run prints one line for it, such as
  `Left alone, retracted: <id>. To bring it back: recall_save(node_id="<id>", content=<the fact>, ...)`,
  with the id and none of the words; the decision log and the tool's reply say the same. This is
  asked before the content filters, which print the words they turn away. A fact the tool put down
  itself (the contradict consolidate makes with no index, the containment mark of older versions)
  may still come back: its decision-log line now names the revision that mark wrote, and the
  collection pass now writes that line too. A superseded or contradicted fact with no such line,
  including one whose log was lost, stays down and is listed by `synapt recall hidden` in a part of
  its own, "Put down, by whom is not recorded"; `--restore` takes its id. The build still counts
  only the facts an older merge hid. `recall_save(..., restore_retracted=true)` now brings back a
  forgotten fact as it does a retracted one; an update used to keep it hidden and answer "updated".
  A fact an earlier run already brought back stays active until you retract it again.
- **A reminder is taken out of the file only after it was written out.** `remind --pending`
  and the session start took the pending reminders out of `reminders.json` first and printed
  after, so a print that failed (a closed pipe, or with `--pending` a terminal whose code page
  has no sign for a letter in a reminder) lost every reminder it was about to show, and the
  session start also took out the reminders past the eight it shows. Now the reminders are
  read, printed, and marked after the print by id in a file read again, so a reminder another
  session added meanwhile stays; a once-only reminder still goes after it is shown and a sticky
  one still counts up. The session start leaves the reminders it withheld in the file for a
  later start; with eight or more sticky ones ahead of it a once-only reminder is not reached
  there, and `remind --pending` shows it. `--pending` prints a letter the terminal cannot show
  as its escape (such as `\U0001f680`). Reminders a failed print or the clip already took out cannot be brought back.
  As it stays: the MCP tool's `recall_remind` with `pending` takes them out when it answers, as
  before, and two sessions starting at the same moment can still show one reminder in both
  or lose one that was added between them, until that is mended on its own. A start that is
  stopped between its print and its mark shows those reminders once more next time.
- **Confirming a queued contradiction after its fact was corrected no longer leaves two current
  facts.** The confirm superseded the old fact again, so the correction and the queued words both
  stood; after a retract or a forget it brought the taken-back fact back as replaced. A confirm now
  first reads where the old fact's line ends, in `knowledge.jsonl` and the index, and writes nothing
  when that fact no longer stands: the entry stays pending and the answer names the fact that
  stands now and the one call that replaces it, `recall_contradict(action="resolve",
  contradiction_id=..., resolution="confirmed", old_node_id=...)`. With `resolve`, `old_node_id` is
  taken only when it names the active fact at the end of the old fact's line, and the confirm then
  supersedes that fact; an empty `old_node_id` counts as left out, as it does in a dismiss. When
  the fact that stands already says the queued words, the entry closes as confirmed with nothing
  written, if `old_node_id` is left out or names that fact; any other
  `old_node_id` writes nothing, the entry stays pending, and the answer says a confirm without it
  closes the entry. A taken-back, contested or lost line is refused with the way
  to close the entry, unless a confirm that stopped had already written the queued words; then
  the confirm without `old_node_id` settles it (a contested fact once its pair is settled). If
  confirm and dismiss each sent you to the other for such an entry, the same confirm now gets you
  out. Dismiss and `list` say what became of the old fact, and neither prints the
  words of a fact that no longer stands. A store that already has two current facts from this
  keeps both until you settle them: `recall_contradict(action="correct", old_node_id=<the one to
  drop>, successor_node_id=<the one to keep>)`.
- **A failed tool call and the freshness line under a search no longer show a text taken from the
  store or from a library.** SQLite refuses a stored text that is not UTF-8 with an error that quotes the
  whole text, and a library that cannot parse a proxy address puts the address in its error. The reply of a
  failed tool call, a plugin tool's too, now shows such an error by its kind: SQLite's own words are kept, cut
  before a quoted text (`OperationalError: Could not decode to UTF-8 column 'session_id'`, `database is
  locked`), a missing package keeps its name and says to install it, and any other error gives its kind and
  "call the tool again in a moment". The receipt of a failed build, which `recall_build_status` reads out in
  later sessions too, and the reply of a failed `recall_save` say the same. Shown whole as before:
  recall's own refusals (a bad `RECALL_QUICK_BUDGET_S` and the other settings, a root variable that names no
  folder, a start in the home folder with no workspace, an import that stopped half way, a store that is locked
  or damaged, the memory sync's account) and the account of a call's wrong arguments. A setting that is no
  number is refused in the setting's words. The freshness reasons and the catchup line keep the kind with
  SQLite's words or recall's own words, and the kind alone otherwise; the answer above the line is unchanged.
  A damaged row stays damaged; logs, transcripts and build receipts that already hold such a text are not
  touched. Still
  open: the handlers inside tools, the command line's tracebacks, and logs.
- **A build started with the `recall_build` tool is no longer reported failed when only a receipt write
  failed after the index was saved.** The build writes a small progress receipt as it goes. When one of
  those writes was refused after the save (a full disk; on Windows, a reader holding the receipt as it
  was replaced), `recall_build_status` said the build failed with that error, though the new index was
  saved and searched. Now a refused progress write is kept in the receipt's `warnings` and the build goes
  on, and an error in a later step after the save gives `completed` with a warning naming the step; the
  receipt also says `index_saved`, and only when it did save: a build with nothing new leaves the word out,
  since nothing was lost. An error before the save, a stop for memory and an interrupt are
  reported as before. When the last receipt write itself is refused, status says the outcome was not
  recorded, not that the process exited, and then how this server saw the build end: failed with its
  reason, or completed. If a build of yours was already
  marked failed this way, its receipt stays marked failed for good: nothing rewrites a finished receipt.
  To see that the index is there, run `recall_stats` or search for something from that session. Running
  `recall_build` again is safe. An older recall reading a new
  receipt ignores the two new fields.
- **A session start no longer runs git twice for every past session that changed no file.** At each
  start recall writes a journal entry for every past session that has none, and an entry is written
  only when the session changed a file in the project. It used to ask git for the branch and the
  recent commits for every such session first, and throw both answers away when nothing had changed,
  so on a project with many past sessions a start could take a very long time. In a linked checkout,
  finding the workspace's name started git for every session as well. Now git is asked only when an
  entry will be written, and once for the whole start, since the answers are the same for every
  entry. The entries, their order and what a start prints are as before, and a git that fails or
  hangs still leaves an entry with an empty branch and log. `synapt recall journal --write`, the entry written
  before a compact and the journal tool of the MCP server write the same entries as before.
- **In a store split with `synapt recall split`, a build that lands while recall is reading no longer
  leaves the session list of the store before it.** Only a store split with the split command is
  concerned; a store in one file has no `CURRENT` and was never affected. In a split store, recall keeps
  each shard's session overview in index.db under the name of the build it came from. It took that name
  from the `CURRENT` pointer after it had opened the shards, so a build that published in between had the
  older shards' overview filed under the new build's name. `recall_sessions` and `synapt recall sessions`
  then left out the sessions that build had added, in every process and after a restart, until the next
  build that published; resume chose its session from the same list, though a session it had just read
  from its transcript still showed. The name is now taken once, with the shards it opens. A store that
  already has this fault now heals at the first question, with no build: the cached overviews are kept
  under a new version number, and an entry written before this change is not read again. What stays is
  an unused row in index.db until its generation is collected.
- **A search with `after=`, `before=`, `agent_id=` or `depth="summary"` finds what they allow, and shows
  nothing they leave out, at full depth and in `depth="concise"`.** With enough nearer lines outside the
  dates, of another agent, or of raw turns before one journal line, the line you asked for was lost and the
  answer could be empty although it was there; a topic was found and shown by the words of all its turns,
  so old topics filled a concise answer under `after=` and a new topic showed its old turns; and on a
  store split into shards a search asked for every row lost its last one. The filters now make one set of allowed lines before the best are taken, by
  words, by meaning, by a name in the question, by a word at the end of a sentence, with or without the
  database and with `max_sessions`; a stored link follows only lines in that set. A topic is found and
  ranked by its lines in the set only and is left out when it has none; when some of its lines are outside,
  its stored heading and summary are not shown, since they were written from those lines too, and its
  dates, count and words come from the lines inside. In concise, a line in no topic shows as its turn, cut
  short. Saved facts keep their date rule: with dates, a fact from chats outside them is left out, and
  one with no known date is kept; `max_sessions` leaves no fact out. A fact's old source turn is no longer
  shown as a result. An empty answer says in one line what the search was limited to: the dates, the agent,
  journal entries only, the newest sessions of how many. With no dates it adds that saved facts are always
  searched; with dates, that saved facts from outside them were left out, when some were. Searches without
  these filters give the same answer as before.
- **With `after=`, `before=` or `agent_id=`, the turns shown beside a hit come from what the filters allow.**
  A turn from outside the dates or of another agent was still shown as a neighbour from `context=`, as the
  "User previously asked" line over a hit, and as the source snippet of a saved fact; those turns are now left
  out, and whether the saved fact comes is not changed. Searches without these filters give the same answer as before.
- **A search finds a line although a chat still running hides many better matches.** While a chat is open,
  recall reads its turns from the chat itself and hides the older copies it holds of that chat. When those
  hidden copies were the best matches for a word, a plain search could answer empty although another chat
  held the word. The search now looks past the hidden lines until it has as many results as asked for or
  there are no more. Searches while no chat is running give the same answer as before.
- **`synapt recall stats` names each store file with lines recall cannot read.** A line
  the reader of its file passes over was skipped without a word. Stats now says, per
  file, how many lines and which: `journal.jsonl: 1 line can't be read (line 2); it is
  skipped, not deleted`, the first three numbers and how many more past three, or
  `store files: all lines read` when there are none. The journal, the saved facts, the
  corrections, each room log and each cross-org inbox are counted, each by its own
  reader; two files of one name are named by their paths. The closing lines of
  `synapt recall build` say the same when there is damage, and nothing new when there is
  none; the `recall_stats` tool says it too. A line's content is never printed. The
  session start says nothing of it yet.
- **Correcting a fact that was already replaced, retracted or contested is refused, and the
  reply says what to do.** `recall_contradict(action="correct")` with new words ran on any
  fact: correcting the old fact of a line a second time pointed it at the newest fact and
  left the first replacement standing beside it, so search showed two current facts. The
  form that names an existing successor refused only by the index, so right after a
  correction whose index write failed it let a second replacement in. Both forms now ask
  one check, of `knowledge.jsonl` as well as the index, and write nothing when they
  refuse. A replaced fact names the fact that stands now, at the end of its line, with the
  call to correct that one; if that fact was retracted or is missing, the reply says no
  fact stands and gives the `recall_save(..., restore=True)` call. A retracted fact gives
  the `restore_retracted=True` call; neither reply repeats the words that were taken back.
  A contested fact names the other fact and the
  `resolve` call for the pair; if the other was retracted or archived meanwhile, the reply
  says so without its words and gives the call that keeps the fact still in question. A fact
  archived by `forget` says so. Where the two stores disagree, the one that says a fact was
  taken back counts, and a fact retracted after it was replaced leads to the one that
  stands now. Words the standing fact already says leave nothing to do.
  Every refusal still
  says "correct an active node". The same words again (or the same successor) still finish
  a correction that stopped part way. Not covered: confirming a queued contradiction whose
  old fact was replaced meanwhile still goes through and leaves two current facts.
- CrewAI: forgetting records older than a date with no other condition deleted every record,
  recent ones too. A delete now takes a record only when every condition it is given holds, so
  recent records stay. What an earlier forget took by mistake is gone from the CrewAI file; recall
  kept it, marked retracted, and does not bring it back by itself.
- CrewAI: the storage file dropped each record's embedding when it was written, so search gave
  every record the same score and did not rank. Embeddings are kept now, and search ranks by them.
  Records saved before this version have no embedding in the file and stay unranked until they are
  saved again.
- CrewAI: a delete given an empty list of record ids or of categories, or an empty metadata
  filter, deleted every record. An empty condition now deletes none.
- CrewAI: a delete or search given several categories took only records that had all of them. It
  now takes a record with any of them, as CrewAI's own store does.
- CrewAI: records whose times carried a time zone beside records whose times did not made a save,
  a forget by date or a scope summary fail. A time without a zone is now read as UTC and the two
  compare.
- CrewAI: when recall refused a save or a delete, nothing said so. A save now keeps every record
  in the CrewAI file, as before, and logs a warning that names each record recall did not take and
  why, for example a text over its 4000 characters. A delete that recall refuses raises with
  recall's reason and the file stays as it was. A delete of a record recall no longer holds still
  succeeds. A delete that recall could write to its file but not to its index, so that search
  could still show the fact, raises too; the same delete again finishes it.
- CrewAI: a scope took its neighbour, so a delete or search of `/a` also took `/ab`. A scope now
  takes itself and the scopes below it (`/a/b`) only, which narrows search the same way.
- CrewAI: the extra asked for crewai 1.4.0 or later, but 1.4.0 has no storage backend and the
  later versions we tried below 1.15.4 do not install beside recall. It now asks for 1.15.4 or
  later.
- CrewAI: counts were wrong in two ways. The summary of a scope counted its neighbour too, so the
  record count and categories of `/a` also took in the records of `/ab`; and a count of records or
  of categories stopped at 200, so a store of 500 records said 200. A scope summary now counts
  only the scope and the scopes below it, and every count goes over all its records.

## [0.31.3] - 2026-12-31

### Security
- **Recall asks git only about the checkout a folder is in.** Git is now started in the top folder of
  that checkout, with the settings of that checkout and your own, and the shell's `GIT_DIR` and the
  like no longer turn a question to another repository. In a bare repository, one without a `.git`,
  a journal entry no longer names the branch and the last commits.
- **Recall's own helpers come from the installed package only**, whatever is in the folder it works in.
  On Windows, `git`, `gh` and `claude` are taken from `PATH` only.
- **Recall no longer gives a model leave to run code of its own.** mlx-lm can still run a file a model
  brings, so name only models you trust. The models recall uses by default bring no code.
- **A folder of the project with a model's name is not loaded as that model.** The model libraries look for
  such a folder first. Recall now refuses the name while something of that name is in the folder it works in,
  and says so in one line. To use a model or an adapter from a folder of yours, give its full path, or one
  that begins with `~`; `./my-model` is no longer taken.
- **A project's config no longer chooses the models or the backend.** Of `.synapt/recall/config.json` in a
  project, recall now reads `max_tokens`, `query_freshness` and `session_start`, and `sync`; it
  says in one line when it ignores a key. If you chose a model per project, move `models` and `backend` to
  `~/.synapt/config.json`, or set the environment variable of that model.
- **A store with a link that leads out of it is left alone until you say yes.** Recall reads and writes
  nothing there, and says so at session start and in every command. If you made the link yourself, for
  example to keep the index on another disk, run `synapt recall allow --links` in that project once. The yes
  is for the links that are there, each to the place it leads to; for a link that is new or changed recall asks again.
- **After a build, recall deletes only its own old copies of the index.** It used to delete every folder it
  found beside them. Where a link in the store led to a folder of yours, that was your folders.
- **Transcripts are uploaded only where you chose it on this computer.** A project's settings alone no
  longer start an upload. If you use `setup --sync` today, run it once more, or run
  `synapt recall allow --upload hf:NAME/SET`. The token comes from `HF_TOKEN` in your environment; one in
  a project's `.env` is no longer used.
- **Which store a workspace shares is kept in your home folder.** Recall no longer follows the file
  `.synapt/gripspace-root` in a workspace. Where `GRIPSPACE_ROOT` is set it keeps the line again by
  itself; elsewhere run `synapt recall allow --root FOLDER`. Session start says when there is such a file.
- **A project gets only its own conversations.** A list of folders, a link or a `.git` file that comes with a
  project no longer makes recall take the sessions or the store of another project of yours; the other side
  has to name this one too. A row in a project's index no longer opens a session of another project, and
  `synapt recall enrich` no longer opens a file by a session id that is a path.
- **A folder that says it belongs to a workspace has to be known there.** A linked griptree uses the memory of
  its workspace only through a checkout that lies in it and that its repository names. A link to a checkout
  elsewhere no longer counts. A griptree whose worktrees were all pruned has its own memory. One with relative
  paths now shares its workspace's memory, and what it had of its own is still found.
- **A folder of sessions that two projects share is read for neither.** Claude Code gives `work/dev` and
  `work-dev` one folder. `synapt recall build` names such a folder and the other project. This also happens
  after you rename a project so that its folder keeps its name, for example `my_app` to `my-app`.
- **A linked worktree you moved by hand has its own memory until you run `git worktree repair`.** A repository
  made with `--separate-git-dir` no longer uses a store that lies beside its git folder.
- **A shared channel room needs a plain name.** An organization or repository in a workspace's address
  that is not one plain name makes no room, and the chat stays in the project.

What you said yes to is in `~/.synapt/allowed.json`. `synapt recall allow` shows the lines for a project.
For a project with many sessions, recall keeps in `~/.synapt/chat-folders` which folder each one was started in.

## [0.31.2] - 2026-12-27

### Security
- **The dashboard answers only its own page.** It has no login and listens on your machine, so
  until now a page on any other site, open in the same browser, could post to it (a channel line,
  a join, and with `--tmux-session` keys typed into an agent's pane), open its websocket, or reach
  it under a name of its own pointed at 127.0.0.1 and read what it shows. It now refuses a request
  addressed to a host name other than an IP address or `localhost` (400), one sent from a page on
  another site or another port, or from a page with no origin (403), and a change the browser marks
  as sent by another site (403). curl and scripts, which send none of these headers, work as
  before, and a link from another page still opens the dashboard. If you open the dashboard by a
  machine name or through a proxy, start it with `--allow-host NAME` (repeatable); opening it by
  its LAN address or through a forwarded port on localhost needs nothing.
- **A dashboard address loaded by another site is refused when the browser marks it so.** A page
  elsewhere could load a dashboard address as a picture or a script, which ran the request without
  reading the answer; any request the browser marks as sent by another site is now refused (403),
  except a person opening the dashboard's pages (`/`, `/console`, `/memento`) from a link. A
  browser sends that mark only to an https address or to this machine (`localhost`, 127.0.0.1), so
  over plain http to a LAN address or a machine name it may send none, and such a load is not
  refused. The Leonard Test on `/memento` now asks the model only when the dashboard's own page
  asks; any other request gets the fixed questions, as `?smart=0` gives.
- **No other site can show the dashboard inside a frame.** Its pages and answers now tell the browser that
  only the dashboard's own pages may frame it, so a page elsewhere cannot lay it under its own and
  lead your clicks onto it.
- **With `--host` set to another address than this machine, anyone on that network can still use
  the dashboard**, since it has no login; these checks stop other sites in your browser, not other
  people. Do not do that on a network you do not trust.
- **The dashboard draws every name as text.** A channel, org, project or member name holding
  HTML could run as script in the dashboard's page; such names are now shown as they are written.
- **Attachments that are not pictures download instead of opening in the dashboard.** png, jpg,
  jpeg, gif and webp are shown in the page as before; any other file, a text file, svg and bmp
  included, is now saved as a download when you open it.
- **The dashboard keeps to the channel store.** An org or project it is asked for must already be a
  folder in the store; one that is not there is answered with 404 and no folder is made. Channel
  and agent names holding a slash, a backslash or `..` are refused.
- **The dashboard's `/terminal` page is gone.** Nothing linked to it; the agent panel's pop-out
  window does the same work.

## [0.31.1] - 2026-12-26

After the update, restart your agents: a recall from before it that is still running can
lose a journal entry or a saved fact. If an earlier build said `ERROR` beside a transcript,
or a Codex session lacks turns, run `synapt recall build --full` once. `synapt recall hidden`
lists facts an earlier build hid although their words differ. If you ran `synapt recall
redact` before, stop your agents and run the same
command again with `--clean-file`.

### Fixed
- **A proxy password no longer reaches recall's log, screen or answers when a model call, a model download or an
  index load fails.** With HTTPS_PROXY set to an address whose password holds a '#', '/' or '?', or a ':' where the
  '@' belongs, the HTTP library puts part or all of the address into its error, and recall passed that text on: into
  the log and onto the screen when consolidation could not reach its model, into the recall_consolidate answer, into
  the prompt consolidation sends the model when it asks again, into the log when a llama.cpp model download failed,
  into the reason `recall build` prints when embeddings are unavailable or their background build fails, and into
  the error a search meets when the index cannot be read. Each of these now names the kind of error (such as
  `InvalidURL`) with one fixed sentence on what to check. A missing module's message, an error SQLite reports
  (such as "database or disk is full") and recall's own messages are still shown whole, but the one SQLite error
  that quotes a stored text is cut before the quote; an embedding child's reply that is not recall's own line is
  left out. Still open: enrichment, clustering and three other consolidation steps log whatever their model backend
  raised; a llama.cpp download error is now safe there, but another backend that puts an address into its errors would
  still reach those lines. sentence-transformers itself still logs a line holding the address ("Could not resolve the
  revision of ..."); and some commands and tool replies, `recall build` among
  them, can still show the start of a damaged stored text when they stop on it or could not finish.
  **A store that already has this fault:** if your proxy setting holds such a password, an earlier run could have
  written the password, or the part of it before that sign, wherever a failed model call or index load was
  reported: the terminal where you ran recall; the log your MCP host keeps of the recall server's output;
  `.synapt/dashboard.log`, if you started the dashboard in the background; your agent's chat transcript, which holds
  the recall_consolidate answer and search replies; and recall's own copy of that transcript under `.synapt/recall`
  and its search index, which a later search can return. One more place lies outside this machine: the text went
  into the prompt of consolidation's second try, so where that model does not run on this machine the text left it,
  and whoever hosts the model may hold it. This change stops new copies; it removes none of these.
  The sure step is to change the proxy's password. A new password with the same signs fails the same way again: '#',
  '/' and '?' break the address as they are. They can stay when written in percent form: `%23`, `%2F`, `%3F`, and
  the percent sign itself as `%25` (a bare '%' changes the password with no error). A ':' or an '@' inside the
  password parses as it is; the ':' that breaks the address is one typed in the place of the '@'.
- **A reminders file that cannot be read is no longer taken as empty and saved over.** When
  `reminders.json` was not JSON (an editor dropped a bracket), was JSON but not a list, or
  held a byte that is not UTF-8, `remind --list` said "No reminders." and the next
  `remind <text>` wrote a list of one over it, with no word. Now a read (`--list`,
  `--pending`, the session start, `recall_remind`) says the file cannot be read and changes
  nothing; the session start says it in one line and still starts. An add first copies the
  file beside itself as `reminders.json.damaged-<time>`, with its mode and never over an
  earlier copy, then saves the new reminder and says where the copy is; if no copy can be
  made, the reminder is not saved. For scripts: when the file cannot be read, `--list` and
  `--clear` now end with exit code 1, and so does an add that saved nothing; `--pending` and
  the session start still end with 0. An entry that is not a reminder, or has a wrong kind of
  value in one of its fields, and a key this version does not know, now go back into the file
  as they were (they used to be dropped by the next save; an entry that was no object at all
  stopped every reminder command, and one with a count written as text stopped `--list` and
  `--pending` and hid every reminder from the session start); `--list` says how many there
  are. `import --merge` keeps an unreadable reminders file the same way,
  and names an archive's reminders file it cannot read instead of passing over it (one that
  was not UTF-8 failed the import). `--clear <id>` with an id nobody has says so and how many
  stand, and writes nothing. `recall redact` names the kept copies. A file that was already
  written over before this change cannot be brought back.
- **On Windows, a search that runs while a build makes its new index live no longer fails.**
  A sharded store names its live index in a small pointer file, and the build swaps that file
  in one step. On Windows the swap holds the file for a moment, and a search that read it in
  that moment failed with "Permission denied". A search now tries again for up to 1.11
  seconds over 10 tries, as the build already did on its side, and goes on with what it
  reads. A pointer that still cannot be read is said in one sentence that names the file and
  what to do, at the prompt with exit code 1 and no traceback, and in the reply of the MCP
  server; it is never taken for an empty store. Linux and macOS do not wait: a refused read
  there is a real permission problem and is said at once. A build stopped for memory while
  the pointer cannot be read now says it cannot tell whether the new index went live, instead
  of ending in a traceback, and keeps its new copy, which the next build removes if it was
  not made live.
- **Search no longer hides a saved fact because a fact already printed is worded much
  like it.** The step that skips near-duplicate results compared whole printed blocks,
  heading and date line included, so `recall_search` printed "feeds the cat two cups" and
  left out "feeds the cat three cups", with no line saying so; the newer value saved second
  was the one hidden. Now two saved facts that do not say the same words both print while
  the answer still has room for facts, and a fact
  saved twice in the same words (the test the build merges by, in its entry below) and the
  same standing (the same status and `valid_until`) prints once, with a line
  `[Also saved as #<id> in the same words; not shown]`; with history asked for, a retracted
  fact and today's fact in the same words both print, each under its own heading. Pieces of talk are folded as before,
  with the same thresholds. In a store that reads as code, the cap on facts in an answer is
  two to five by the kind of question asked (about time, an error, a decision and so on), and
  some kinds have none; in a store of mixed talk the cap is at least five, and a store of
  personal talk shows facts only for the kinds that have a cap. A fact the old step would
  have skipped, met before the cap is full, is printed beside it without taking a place, so
  the facts that filled the cap before still fill it; once the cap is full, a lower fact is
  left out with no line, as before. Such a
  fact does spend tokens, so near the token limit a later result can fall out. Not covered: the check that warns
  of a contradiction between facts found together still looks only at pairs that share
  few words, so it says nothing for these pairs.
- **A proxy password no longer reaches recall's log when the embedding model cannot load.**
  With HTTPS_PROXY set to an address such as `http://user:pass#word@proxy.example:8080` (a
  '#', '/' or '?' in the password, a bad port, or a ':' where the '@' belongs), the model
  load fails with an error that holds part or all of the address, and recall wrote that text
  into its log at every search, including the server's log through the embed child. Now the
  log and the error a search meets name the kind of error only (such as `InvalidURL`), with
  one sentence on what to check, and still say that semantic search is off for how long while
  keyword search goes on. The line on a reranker that did not load (only with
  SYNAPT_RERANKER set) names the kind as well. A search that fails as a whole ("Search failed: ...") shows the
  text only of store faults and recall's own lines; any other error shows its kind. On the
  command line, sentence-transformers itself still logs a line holding the address.
- **Recall run in a git worktree beside its main folder uses the main folder's store, not one
  it happens to find above.** A worktree made beside its main folder (`projects/repo-feat`
  next to `projects/repo`) never passes the main folder on the way up, so recall looked on
  to the home folder, or to the top of the disk outside it, and used the first `.synapt`
  store it met: one in a shared projects folder, or one left at the temp folder's root. It
  now looks no further than the workspace the worktree lies in, or the worktree itself, and
  with no store there uses the main folder's, as a worktree inside its main folder always
  did. `GRIPSPACE_ROOT`, `SYNAPT_RECALL_ROOT` and the saved root marker are read as before.
  Transcripts and journal entries written from such a worktree before stay where they are, in
  `.synapt/recall/worktrees/<worktree folder name>/` in the store above, and facts it saved
  stay in that store's `knowledge.jsonl`; recall run in
  the worktree no longer sees them; nothing is moved or deleted. That folder is filed by
  name only, so in a shared folder it can as well hold the entries of another project's
  worktree of the same name. When a store above holds a folder of this worktree's name,
  recall says so on stderr, once in each process (each command, or a server once while it
  runs), and says that the entries there are this worktree's only
  if recall was run here before.
- **A server building vectors starts a second embedding helper only when free memory reads
  enough for it.** When a store needed vectors, the server started a helper of the build's
  own, at a lower priority, beside the one searches use, whatever the memory: on a laptop,
  a second model's worth of memory right after one search. Now the build takes its own
  helper only when at least 2 GB read as free (4 GB when the search's helper is not loaded
  yet, as when the build starts with the store opening); else, or when the memory cannot be
  read, it builds with the search's helper, and a search may wait for the batch in flight.
  While it holds its own, it reads again every 15 seconds and gives it back, once, if memory
  runs short, losing nothing it has built. The first `recall_search` reply during
  such a build says so in one line, with the free memory it read; on a Mac that reports memory
  pressure the line says 0.0 GB, whatever is free. 2 GB is a chosen number, not a measured one;
  `RECALL_EMBED_SECOND_HELPER_MIN_MB` changes it, and `RECALL_EMBED_BUILD_NICE=0` still
  means always share. Memory is read from `/proc/meminfo` and the container's memory
  limit on Linux, `vm_stat` and the kernel's pressure level on a Mac, and
  `GlobalMemoryStatusEx` on Windows. A running server keeps the helpers it has until it is
  started again. Several servers still keep a search helper each, the first search still
  loads one whatever the memory, and a resting helper still holds its memory for 600
  seconds.
- **A split store answers its first search after a rest much sooner; a store that was never
  split sees no change.** Before the first search answers, the load reads the text of every
  chunk to decide whether vectors need building. A store split into shards with
  `synapt recall split`, once a build has written it again, keeps each shard oldest first
  on disk, and that read walked it backwards, which with the disk cache empty is slow. It
  now reads each shard in ranges in the order it lies on disk, for the same result, and on
  made-up split stores with the cache empty the first search came much sooner. A
  store that was never split, which is what the usual build makes, is read as before. A much
  larger store was not measured.
- **A large transcript replaced by a new file under the same name is indexed as the new text
  alone.** When a file over the size limit is put in place of an older one, as a rename over
  it does, the first part of the new file replaces the older file's rows in the same write, and
  a new file with nothing to read (empty, one line with no end, a line too big or a broken first
  line) still takes them away. The older file is found by its path, so two files of one session
  in two places keep their own rows. A store in which a transcript was already replaced before
  this change is not cleaned by it: the older file's text stays searchable there until that
  transcript is replaced once more by one over the limit.
- **A transcript written over again stays searchable until its new text is in.** When a
  large transcript or the current session's file was rewritten, its old rows were taken
  out of search first and the new text was read after. If another build held the lock,
  the time ran out or the process was stopped in between, search found nothing of that
  session until a later catch-up. Now the old rows stay until the first part of the new
  text replaces them, in one write; until then search answers from the older text. A
  rewritten file that gives nothing to read (empty, one line with no end, a line too big
  or a broken first line) still loses its old rows, by a write of its own. When a large
  transcript's catch-up meets a rewrite but finds the lock held, its freshness line now
  says that none of the new text is indexed yet and that search still answers from the
  earlier text.
- **Consolidate no longer drops a new fact, or hides a saved one, because the words of one
  stand inside the other.** "Deploy to staging in web-api v2.1" was dropped beside a saved
  "do not deploy to staging in web-api v2.1", and the saved fact gained sources and
  confidence from its own opposite; "use tabs only in Makefiles" hid "use tabs". Now, when
  the model that reads your journal offers a new fact, it is dropped, and the saved one
  given its sources and more confidence, only when the two say the same words in the same
  order, by the rule in the build's entry below. If two saved facts come close, the one with
  the same words is the match. Every other close pair stays, both in search. So a newer
  "never deploy ..." no longer takes the place of an older "deploy ...": both stay until you
  retract one. When the model instead names a saved fact that the new one backs, that fact
  is given the sources and confidence and the new words are not kept, as before, with no
  look at the words. A question and a statement in the same words are now one fact here,
  as they already were in the clean-up at the end of the same run. With
  `SYNAPT_USE_EXTRACT` on (it is off unless you set it), such a kept pair goes to the
  conflict check, one model call each, when both facts record the journal entry they came
  from; a pair where either does not is kept with no call. If the check finds a conflict,
  both leave search and wait for your review. Your store is not gone back over: a fact
  dropped before this was never written, one that was hidden stays hidden until consolidate
  meets its words again, and credit given wrongly stays. `synapt recall hidden` does not
  list such a fact; to bring one back now, save it again by its id with
  `recall_save(node_id="<id>", content="<the fact>", restore=true)`.
- **Consolidate no longer writes a new fact over a saved one that has other words.** A fact's
  id comes from its first 300 characters, so a new fact that began like a long saved one took
  its id and replaced it, words and sources. A short fact you had corrected in place was
  written over too, when old notes said its first wording again. Now the new fact gets an id
  of its own, and the saved one stays as it was. Ids already in your store do not change. A
  fact already written over is not brought back: its old words are still a line in
  `knowledge.jsonl`, but only until the next `synapt recall build` that finds new input
  to read (one that says "Up to date" leaves the file as it is). `recall_correct` still makes
  ids the old way; `recall_save` makes them from the whole text.
- **A search keeps its answer when the source results cannot be counted.** When a search
  matched a memory file (such as a Claude Code `memory/` folder), it needed tiktoken and its
  o200k file to cut that part to size. Without tiktoken (a plain `pip install synapt`), or
  when the file could not be fetched, `recall_search` failed and the transcript results went
  with it; `recall_code` lost its code hits the same way. With no network the search could
  wait without end. Now the source part is left out and one line says why: without tiktoken
  it says to run `pip install "synapt[source-render]"`; when the fetch fails or is slow it
  says how long ago, and when recall will try again by itself. The line names the kind of
  error and not its text, since that text can hold a proxy address. A search waits at most 5
  seconds for the first load. A failed load, or one still hanging, is tried again after 10
  minutes, so a connection that died during the first fetch no longer needs a restart, and
  the rest of the answer is as it would be with no memory files. A memory file that quotes a
  special token such as `<|endoftext|>` no longer fails the search either. With a working
  counter nothing changes.
- **A retraction or a correction that stops halfway no longer loses what you said.**
  A retraction (`recall_save` with `retract=true`) and a correction made with
  `recall_contradict(action="correct", ...)` both write `knowledge.jsonl` and the index, and
  they wrote the index first. If the
  process stopped between the two (killed, out of memory), a
  retracted fact came back into search after the next sync, and a correction could
  leave the old fact superseded by a new fact that neither store held. Now the file is
  written first, and the new fact is written before the old one is marked, so a sync
  finishes what was started. A correction stopped after the new fact and before the
  old one is marked leaves both facts active; nothing is lost. When the index cannot
  be written (another process holds it, or the disk is full), the reply now says the
  change is in `knowledge.jsonl` and that search can show the old state until the
  next sync, instead of saying the save failed. A retracted fact that came back before this
  update stays in search; retract it again with `recall_save(node_id="<id>", retract=true)`.
- **Confirming a queued contradiction that stops halfway no longer drops the change.**
  The entry was marked confirmed before the correction was written, so a stop left the old
  fact standing and the entry never asked again. The new fact is written first now, with an id
  made from the entry, and the entry is marked last: confirming again finishes the change with
  one new fact. If the index refuses the write, the reply says so and the entry stays pending.
  A correction stopped the same way and corrected again with the same words now finishes
  with that one new fact too, instead of leaving a second one beside it.
  Dismissing an entry whose confirm stopped halfway now says the change is already written
  and changes nothing, unless the new fact has been retracted since; then the dismiss goes
  through and the old fact stays, and confirming it instead changes nothing and says so.
  A confirmed claim that names no saved fact is now written to
  `knowledge.jsonl` too, so it is no longer lost when the index is lost and built again.
  An entry that a stop before this update left confirmed with the old fact standing is not
  asked again; make the change by hand with
  `recall_contradict(action="correct", old_node_id="<id>", new_content="<the new fact>")`.
- **Answering a contested pair that stops halfway no longer leaves a fact the person took down
  standing, or one they kept hidden.** The answer now goes to `knowledge.jsonl` before the index,
  the fact that stays before the one taken down, and answering again after a stop, the same way
  or another, finishes it with nothing written twice; a refused index leaves the entry pending.
- **On Windows with Python 3.11, an import that stops at a saved fact the index cannot hold
  gives the real error.** It said that a file was being used by another process, since the
  index it was building was still open when its folder was cleared away. The import still
  stops there, and the saved facts stay as they were.
- **The catch-up a session start sets off reads each waiting transcript once, not once
  for each transcript folder.** On a project with several folders it ran far longer than
  needed: each folder's journal run read again every session that had given no journal
  entry, since there was nothing in it worth one, so with four folders such a session was
  read whole four times at every start. Now every
  folder is copied first and the journal runs once over all of them.
- **On Windows with Python 3.13, the journal leaves other projects' files out again.** The
  journal lists the files a session changed and skips those outside the project. From
  Python 3.13 on, Windows no longer calls a path absolute when it has a leading slash and
  no drive letter, such as `/c/Users/me/x.py` from Git Bash, so such a file of another
  project was listed. Entries already written are not changed. A file of the project itself
  is now listed too when its path is written `/c/...`, `/c:/...` or with a small drive letter.
- **The build no longer hides a saved fact because another one looks like it.** It
  merged two facts when their keywords or their meaning were close enough, and hid the
  older one. Keywords drop numbers, short words and "not", so "client 14" and "client 27",
  "owned by Alice" and "owned by Robert", "Team A" and "Team B", "dark mode is on" and
  "off", or "use X" and "do not use X" counted as one fact, and one of each pair left
  search without a word. Now a fact is hidden by itself only when both say the same words
  in the same order; case, the marks . , ; : ! ? at the end of a word, quote marks (but
  not the ' and " of 5' and 5") and a small-letter "the", "a" or "an" do not count. Close
  keywords or a close meaning now only find look-alikes: the build says how many pairs it
  found, shows the first five and leaves both in search, so near-doubles stay until somebody
  merges them. To find facts an earlier build hid this way, run
  `synapt recall hidden`; `synapt recall hidden --restore <id>` brings one back. The build
  says in one line when there are any. The clean-up at the end of `synapt recall
  consolidate` follows the same rule; so does the check it makes on each new fact, which
  has an entry of its own above.
- **Turn numbers stay right while a long session is indexed live.** A long reply is
  stored in several parts, each with a turn number of its own. When the live refresh
  read such a turn again, it counted from its last part, so every turn after it got a
  number too high, and more so with each long reply. A turn number shown during the
  session could then open another turn, or none, after the next full build. The refresh
  now counts from the turn's first part. A session indexed live by an older version is
  read again from its start the next time it is refreshed, if the transcript is no longer
  than 2 MiB and that refresh still has time left when it begins; the read is kept even
  when it runs past the refresh's time limit. Nothing is cleared first, and search finds
  what it found before at every step. A longer one goes on from where it was and keeps its
  numbers until the next full build mends them, and a transcript too long for the full
  build as well keeps them. A turn number shown before the upgrade may name another turn
  after it.
- **Old search history keeps every search of a day.** Searches older than 90 days are
  rolled up into one line per result per day. When a day was rolled up a second time
  (a search of that day recorded late, as an older version can), the second roll-up
  replaced the first: the count fell to the late searches alone and the earlier queries
  were gone. Moving history out of an older store kept the count but dropped the queries
  it brought. Both now add the counts, weight the average score by them, and keep each
  query of the day once. A roll-up that is stopped partway leaves the log as it was.
  History already lost this way does not come back.
- **A store SQLite could not check is no longer moved aside as damaged.** When the check of a
  full-text table said "unable to validate ...: database is locked" (or out of memory), as a row
  or as an error, a load took the whole store for damaged and moved it aside. Now an "unable
  to validate" answer counts as damage only when its reason names damage (malformed, corrupt);
  a store that could not be checked stays where it is. This is for the "unable to validate"
  answer only.
- **A running assistant sees an import right away.** After `synapt recall import`, an
  assistant that was already running kept searching the old index for up to five minutes,
  so it could miss what was just imported, and a contradiction flagged in that time was
  written to the old index, which the import had moved aside, and lost. Recall now notices
  that the index it holds was replaced and opens the new one on the next call. A store
  that only grew still waits as before, and so does one whose file is only gone for a
  moment while an import puts the new one in place. Restarting your agent after an import is still the
  surest way, and an assistant from before this update still needs it.
- **`synapt recall pack repair` mends a damaged transcript pack index.** Without `--write` it
  only reads and reports. With `--write` it holds the index lock for the whole run, sets
  the old index aside under a new name it prints, and renames a new index over it. A lost
  row is made again only when whole, its session named by the loose transcript with the
  same sha256 or by a remote the person names. While one packed session has no name,
  nothing changes. It never writes the pack, deletes a transcript or touches a remote.
  Seal and fetch now append to the index that is at its path once they hold the lock.
  The repair reads the whole pack, going on past a session that was cut short, so a row
  after it is made again too; a missing or empty pack index is said, and `--write` makes
  every row again. A damaged line beside a session cut short stops the run with nothing
  changed by default, since the line may be that session's row, and the message names the
  step that goes on, as a line to copy: `synapt recall pack repair --drop-damaged --write`,
  with the remote and `--index` you gave. Without `--write`, `--drop-damaged` changes nothing
  and says how many lines it would drop and which bytes of the pack they may be the rows of.
  With `--write` it sets the old index aside under a new name it prints, never deleted, drops
  the lines and says the same again with where the old index lies. A packed session with no
  name still stops the run, and the message says that is what is left. Afterwards
  `synapt recall pack` packs again, once, a session whose loose transcript is still there and
  whose row was dropped. On Windows `--write` is refused, so a stop there names no step. A
  refused run leaves no new file in the folder. A seal running beside a
  repair leaves one row for its session. When a whole row has no whole session of its
  sha256 at its place in the pack (the pack cut before or inside it, missing, empty, or
  bytes that hash to another sha256, or a raw or compressed length that is not the one
  there), and its session is not made again in the same run, the repair names that
  session, says where a whole copy is (its loose transcript, or the remote with a quoted
  `gunzip -c` line that never writes over a file, for a session name a file can have) or
  which folders and remote were looked at, names a loose file of
  that session's name with another sha256 and whether its start holds the session, and
  exits 1. `synapt recall pack --verify` says such a session in one line (`UNREADABLE` when
  its bytes are cut short or damaged, `SHA_MISMATCH` or `LENGTH_MISMATCH` when they read
  but are not the session of that row), checks the rest and exits 1;
  `synapt recall pack fetch` refuses a damaged segment in its own words where it stopped
  with a traceback. On Python 3.10 and 3.11
  every pack verb now takes its options before, after or between its words: an option
  before the remote, as in `synapt recall pack repair --write REMOTE`, left the remote
  "unrecognized", and the same held for `synapt recall pack push` and `synapt recall pack fetch`.
- **A damaged transcript pack index now says so in one line.** When a line of the pack
  index could not be read, or lacked one of its five fields (session, sha256, offset and
  the two lengths, each of its own type, the offset below 2**63), `synapt recall pack`, `synapt recall pack --verify`, `synapt recall pack push` and
  `synapt recall pack fetch` stopped with a Python traceback. They now print the one sentence
  that names the line and the file and points to `synapt recall pack repair`, and exit with
  code 1. Nothing in the pack folder is changed.
- **Tidying the journal no longer deletes a line it cannot read, and such a line no longer
  stops reading the journal.** At every session start recall tidies `journal.jsonl`: when it
  finds copies, it removes them and sorts the rest by time.
  A line it could not read (cut short, not JSON, JSON
  but no entry, or missing its time) was left out of the tidied file, so it was gone for
  good. A line that was no UTF-8, JSON that was a list or a number, or an entry whose time
  was not text, a text holding half of an emoji alone (recall writes one, as `\ud83d`,
  when a focus or a done item was cut inside an emoji), or a list such as `done` holding
  an item that is not text (`[5]`, `[null]`, an object) stopped the tidy or a reading of
  the journal with an error: the
  handoff at session start, `synapt recall build`, the enrichment, and an import of an
  archive whose journal held a line that was no UTF-8. Two lines that read the same
  counted as copies even when one held a field this version does not know or a value of
  the wrong type, so one of them was removed. Now every reader in recall skips a line it
  cannot read, the build and the enrichment included, and the tidy keeps it exactly as it
  was, after the readable entries, in its own order. An import carries such a line over
  byte for byte, and once however often it runs; channel files and dedup decisions are
  merged the same way. Any other field of the
  wrong type is read as empty (a text where a list belongs as a list of that text), and
  an item of a list that is not text is dropped while the text items stay, so its entry
  is no longer skipped, and every kept line is written back with its own bytes. A flag
  (`auto`, `enriched`, `repair`) is true only when it is `true`: an entry whose `auto` was
  the text `"false"`, a number, a list or an object counted as written by recall, so the
  tidy removed it beside a manual entry of its session, and now it is read as false and
  kept, by the enrichment too. Half of
  an emoji alone is read as the replacement sign U+FFFD, as in a transcript, so its entry
  is shown at session start and found by search; the line on disk keeps it.
  Two lines are copies only when reading lost nothing that tells them apart.
  A damaged line alone never makes the journal rewrite, tidying twice gives the same
  file, and this holds on Windows too, where the journal is rewritten in place. A line or
  an entry that an earlier tidy removed is gone, and nothing here brings it back. Not yet
  covered: the session start does not say that it kept a line it could not read, and the
  dashboard's memento pages read the journal on their own, so a JSON list there, or a
  time that is a number, can still fail those pages.
- **A stopped journal compaction no longer loses your journal.** Compaction rewrote
  `journal.jsonl` in place, so a session-start hook or import that was killed partway
  through left the journal cut short: the handoff and every checkpoint after the stop
  were gone, with no error. Compaction now writes a second file and renames it over the
  journal, so a stop leaves the old journal or the new one, never half. An entry written
  while a compaction was running is kept too, and a journal that is a link stays a link.
  An import that merges a journal now waits for a running compaction as well. On Windows
  the journal is still rewritten in place, so a stop there can still cut it short. What a
  stop cut off before this update does not come back.
  Restart your agent after the update: a recall from before it that is still running
  can write an entry to the old journal while a new one compacts, and that entry is lost.
- **A save written after a cut last line is no longer lost.** recall keeps saved facts,
  journal entries, corrections, direct messages, merged channel posts and build notes one
  per line. When a full disk or a stopped writer left the last line cut short, the next
  write joined that line, neither could be read back, and recall still said it had saved.
  Each of these writes now takes the file's lock, ends a cut line first, then adds its
  own line. A damaged line in the transcript pack index now stops with the file and line
  named; the packed sessions are not touched.
- **A downloaded embedding or reranker model can load without asking Hugging Face again.**
  Recall meant to skip the network once a model was cached, but the switch it set was read
  too late, so every load still checked the hub and, with no network, waited for it. A model
  now loads from the cache when the cache holds its config files, its tokenizer config, a
  weight file and a vocabulary file, and the hub's cache records which other files the repo
  lacks. sentence-transformers 6.3.0 asks for those files, so the records are there; with an
  older one, such as 5.2.3, they are not and the load is as before. A cache that lacks any of
  these loads the old way, which downloads what is missing.
- **A saved fact holding the wrong kind of value no longer stops the others.** If a line of
  `knowledge.jsonl` was edited by hand or written by another program so that a field held
  the wrong kind of value (a confidence that is a word, a date that is a number, a list of
  objects where a list of words belongs), `synapt recall consolidate --show` failed, the
  session start showed no saved facts at all, compact stopped (and with it the look-alike
  pass of every build), `synapt recall import --merge` failed in either direction, and a
  search that met that fact failed whole. Now such a line is treated like a line that
  cannot be read: every rewrite keeps it as it is, nothing read from the file uses it, and
  one warning names the file and the first line. When it is the newest line of its fact,
  the whole fact is left out of what is read from the file (the listing, the session start,
  compact, the import), and every rewrite keeps the fact's older lines as they are. Search
  and `recall_quick` read the index, where a row written before the line went bad still
  answers, through `build --full` too. Saving that fact again brings it back. A merge
  import carries every line of a fact that such a line names, from both stores, as it is,
  and its index holds what those lines show together, or nothing: a save made after the
  bad line, in either store, is shown and found after the import. If the line's own
  revision is of the wrong kind, recall cannot tell what is newer, and the fact stays out
  until the line is mended by hand. A field that is missing, as in lines from older
  releases, still reads as its default, and so does one that is null.
- **`recall_save` refuses a confidence of "nan" or "inf", and one word given as tags.** A
  confidence of "nan" or "inf" was saved as 1.00, fully sure, and "-inf" as 0.00; now the
  save is refused with a plain message and nothing is written. Called from Python with one
  word where a list belongs (`tags`, `source_sessions` or `source_turns`), the save split
  the word into its letters; now it is refused and the message shows the list to give.
  The tool's own door already refused one word there. A list holding an item that is no
  word, such as a number, is refused too: from Python, earlier releases saved it as a
  source, and such a fact is now left out of the listing until it is saved again. Saving it
  again without naming the list keeps the words of the stored list and drops the rest.
  `recall_sync_memory` now counts a file whose fact is refused as an error and names it.
  Before, a refusal that ends "Nothing was saved" was counted as synced: a memory file over
  the length limit was reported as synced and was not in the store. The next sync names
  such a file; it is stored once it is short enough.
- **A fact taken back while a damaged line hides it stays taken back.** When the newest line
  of a fact holds the wrong kind of value, `recall_save` with `retract` and
  `recall_contradict` with `forget` also write the retracted or archived fact into
  `knowledge.jsonl`, after the damaged line. In the index alone it would have been active
  again once that line was put right. If the damaged line's own revision is no number, the
  answer says so and names the status to give the line when you put it right.
- **One damaged line in the saved facts no longer stops saving.** A line of
  `knowledge.jsonl` that was not UTF-8 made every save, list, update, compact and merge
  import fail; a line that was not a fact was deleted the next time the file was
  compacted or merged. Now such a line is passed over, recall warns once how many lines
  it could not read, and a compact or a merge that rewrites the file keeps them as they were.
  Importing the same archive twice adds its unreadable lines once. `synapt recall redact`
  still stops with a Python error when the file holds a line that is not UTF-8.
- **A fact saved while the saved facts are tidied is no longer lost.** Compact, the dedup
  pass and a merge import rewrote `knowledge.jsonl` under a lock on another file, so a
  save that landed between their read and their replace was dropped without a word. Now
  each holds the lock a save takes, on the file itself, from its read to its replace, and
  a save that waited writes to the new file. Restart your agent after the update: a recall
  from before it that is still running can still lose a save this way.
- **A line cut inside a letter no longer hides every correction.** Corrections and messages
  from another workspace are saved with their letters as written; a save cut short inside a
  letter of more than one byte made the whole file unreadable, new saves too. Now that line
  alone is skipped, as other damaged lines are, and the bytes on disk are left as they were.
- **A build brings back saved facts that the index lacks.** Facts are kept in
  `knowledge.jsonl` and in the index. When the index was lost, moved aside or missed a
  write, search did not find those facts, most builds did not put them back, and nothing
  said so. Every build now compares the two, also in a store that holds only facts, writes
  only the difference, and prints how many facts it brought in. A retracted or forgotten
  fact stays hidden. A damaged line in the file is left out and counted, and the other
  facts still come in.
- **When a new save is close to an earlier note, the reply names that note, quotes its words
  and says it may conflict; it says "already says this" only when the words are the same.** A
  long rule with "does not run" for "runs" was called a copy, with the advice to save over the
  old rule; with an embedding model, a rule with one number changed got no line at all. Now
  the closest note that is not the same words is named as one that may conflict, with the
  `recall_contradict` call that flags it; one note at most is named. With a model it is the
  note closest in meaning, if it is close enough, and otherwise nothing is said. Without a
  model it is the note that shares the most
  words, if it shares 35% or more; otherwise the reply says that a rule changed in other
  words is not found. Only notes of the same category, with a confidence of 0.4 or more, are
  compared, as before. How many of the notes named truly conflict is not known. Rules saved
  before this are not looked at again: one that was written over is gone after the next
  `synapt recall build` that finds new input to read, and two that disagree both stay.
- **A saved fact keeps its meaning-search vector when it is written again.** Each
  write used to replace the stored row, and with it the vector, so after a sync of
  knowledge, or a correction or merge that rewrites a fact, a search by meaning no longer
  found those facts until their vectors were made again. The words of a replaced text also
  stayed in the word index. A fact is now updated in place: its vector stays while the text
  is the same, and is dropped when the text changes.
- **A vector is stored only for the text it was made from.** When two saves of one fact
  crossed, the newer text could end up with the older text's vector.
- **A whole index is no longer moved aside as corrupt.** SQLite keeps new pages in
  `recall.db-wal` and copies them into `recall.db` later. If that copy was stopped halfway,
  by a kill or a full disk, the next build or search read `recall.db` without its log,
  called it corrupt, moved it aside and started with an empty index. The two files are now
  read together before anything is moved. If you have files named `recall.db.corrupt-*`
  from an earlier version, keep them: they can be a whole store.
- Anthropic memory tool: in a later session, `delete`, `str_replace` and `insert`
  change the record the file was listed from. They used to leave the earlier text
  in recall. `rename` writes nothing to recall: the next session lists the file
  under a name made from its words again. An edit keeps the category, tags and
  confidence of a fact that was saved another way. What was cleared with an
  earlier release, or deleted or edited in a later session than the one that
  wrote it, is still listed after the update; delete the old text again, which
  now hides it.
- Anthropic memory tool: `create` at a path used before is saved as a file of its
  own. At the path of a deleted or renamed file the new text was lost when the
  session ended; at a path from an earlier session it replaced the earlier text.
- Anthropic memory tool: a write or delete that recall refuses is an error with
  recall's reason. `create` used to answer that the file was created, also for
  an empty file and for a text longer than 4,000 characters.
- Anthropic memory tool: clearing all memory removes from recall the files this
  tool wrote, and says how many were removed and kept. It used to remove nothing
  from recall. Deleting a directory also keeps facts saved another way. A deleted
  or cleared file is hidden from search and from later sessions; its text stays in
  the store.
- Anthropic memory tool: a new session lists the 200 records written last. It
  used to list the 200 with the highest confidence and to count deleted files
  among them, so in a store with more than that a new file could be saved and
  never listed.
- Anthropic memory tool: with `SYNAPT_RECALL_ROOT` set and no `project_root`, a
  later session lists the files from the store they were saved to.
- **A merge keeps two sessions apart whose ids begin alike.** Codex sessions started
  within about a minute of each other share the first 8 characters of their id, and
  recall names their turns by those. When one was in your store and the other in the
  archive, `synapt recall import --merge` kept only your turn wherever both had one of
  the same number. The turn that comes in now gets its whole session id as its name;
  yours keep theirs. Merge the archive again to get back what an earlier merge left out.
- **One odd line in a transcript no longer costs the whole session.** A line that is not
  an object, an empty text, or a byte that is not UTF-8 made recall leave out the
  session, say `ERROR` once, and pass over the file from then on. Now only that line is
  left out, for Claude Code and for Codex sessions. Half an emoji, as a program leaves
  that cuts a text to length, stopped the build of every session; it no longer does. A
  transcript that was copied but still fails while it is read is named by every build and
  tried again; a Codex file like that used to count as read, with nothing said. If an
  earlier build said `ERROR` beside a transcript, or a Codex session lacks turns, run
  `synapt recall build --full` once.
  Codex files whose lines end in CR LF are now read at the right place too.
- **`synapt recall import --merge` keeps your search history and your earlier index.**
  Your own recorded searches, their counts and your packed transcripts stay in use after
  a merge. The earlier index is kept beside the new one as `index.before-import-<time>`,
  and the import prints where it is and how large. Nothing removes it but you:
  it holds your earlier memory in full, `synapt recall redact` does not change it, and
  each merge keeps one more. Topic groups are made again by `synapt recall build`.
  The archive's own search history and packed transcripts are not merged in; the import says so.
- An open contradiction keeps its dates and its proposed fact in a merge, so it can be
  resolved afterwards. When both sides have the same one, yours wins, and the archive's
  fills only what yours leaves empty.
- A saved fact that is in the archive's file of facts but not in its index comes along in a merge.
- **`synapt recall redact` can take the old bytes out of the index file.** It took a value
  out of the rows of the fact named by `--id`, out of the queue of contradictions and out of
  the word index, and answered that nothing was left, while the
  file itself could still hold it, for example in small letters. With `--clean-file` it then
  rewrites the file and says whether the value is still in it. Stop your agents first: the
  step gives up when another program uses the index, needs free space of two and a quarter
  times the file and 32 MiB more (split between two disks when SQLite's temporary folder is
  on another), and writes the whole file twice. Without the flag the
  command now says that old bytes can stay. If you ran `synapt recall redact` before, run
  the same command again with `--clean-file` added. It also names what it does not touch:
  the transcript text in the index, journals, saved transcripts, channel messages,
  compaction summaries, reminders, past searches in `access.db`, shards, the `recall.db`
  that `synapt recall split` keeps (it says not to delete that file when recall still reads
  your transcripts from it), a folder
  left by a split that was stopped, any earlier store or index kept from an import, and
  any store that a load set aside as damaged.
- `synapt recall redact` says so when another program holds the index, where it ended in a
  traceback.

### Tests

- **The four source rows that count real o200k tokens skip on a machine that cannot
  fetch tiktoken's o200k_base file,** and say so, instead of failing every run there.
  They ask tiktoken once per run and stop waiting after 20 seconds. Any other error
  still fails them, and in CI (`CI=true`) the missing file fails them too.
- **Six tests no longer leave files outside their own folders.** Two left a store
  (`.synapt/recall/knowledge.jsonl`) at the root of the temp folder, where tests run later
  under that folder could find it; one wrote a direct message from "a" to "b" under the
  home folder's `.synapt/channels`; two took the build lock `recall-build.lock` in the home
  folder's `.synapt`; one left a `build.lock` in the folder that all tests of a run share.
  Files that earlier runs left there stay until they are removed by hand; nothing here
  removes them.

## [0.31.0] - 2026-12-24

Minor release. Recall takes keys and passwords out of more of what it saves:
every text of a Claude, Codex or ChatGPT session, channel messages on their way
into the index, new saved facts, and the copies of transcripts it keeps, with
about forty more key forms known. An export, an import and an upload that are
stopped no longer cost you an archive, your index or the list of what was sent,
and a full build keeps the sessions it cannot read again. Sessions that recall
used to miss are found: those of a project with a dot, a space or an underscore
in its path, and Codex sessions begun within about a minute of each other. Setup
no longer edits anything outside your project unless you ask, and an import into
a store that holds data asks whether to add or to replace. Those two changes
to what a command does by default are why this is a minor release rather than a
patch.

After updating, run `synapt recall build --full --rescrub` once in each project.
It cleans the copies of transcripts that recall keeps and reads every transcript
again. Where the text of a session was cleaned, its old bytes can stay in the
database file, so renew a key that may have been saved. A store that is split into
several files also keeps the index from before the build until the next build that
has something to read, or until you run the command again. The limits of the
cleaning are listed below.

After the full build, a saved fact can name the wrong turn as its source: an
earlier one from the same talk. This happens in talks with long turns that used a
tool. The fact itself is not changed.

Did you once run `synapt recall split`? It kept your old index,
`.synapt/recall/index/recall.db`, and this build does not clean that file. After
it, close your agents, move the file out of that folder, with `recall.db-wal` and
`recall.db-shm` if they lie beside it, and use `synapt recall search` to look for
something from before the split. If it is found, delete what you moved. If not,
move it back: the file still holds those sessions, and a key in them too.

### Added

- `synapt recall why FILE:LINE` (or `FILE:START-END`) prints the commits that last wrote
  those lines, and for each the recorded sessions that touched the file within 48 hours
  of it. `--window-hours` changes the 48.
- `synapt recall redact --id NODE --value-file FILE` takes one value out of every stored
  version of a saved fact. It prints counts and never the value, and exits 3 when the
  value is still held somewhere it checked. It covers one store: transcripts in the
  index and other copies of the store, such as the old `recall.db` that `synapt recall
  split` keeps, are not touched. Run it while nothing is saving.
  It keeps a copy of the saved facts with the value masked, in `redact-backups`. Renew a
  real key all the same: old bytes can stay in the database file.
- `synapt recall channel latest ID` prints the newest channel messages that name a post id
  or a card number, across rooms.
- `synapt resume` and the `recall_resume` tool say first what changed since your previous
  session: saved facts that were corrected, messages to you, and news on the ids you named.
- `recall_save` names the closest earlier fact of the same category, or the one that the
  new fact repeats, and how to flag or update it.
- `recall_contradict` with action `correct` takes `successor_node_id`, the saved fact that
  replaces the wrong one, so that no second copy is made.

### Changed

- **`synapt recall setup` (and `synapt init`) no longer edits anything outside the
  project by default.** It builds the project index and adds `.synapt/` to
  `.gitignore`, and its summary lists what it left undone with the command for
  each. The three edits it used to make unasked are now opt-in:
  `--register-mcp` runs `claude mcp add`, and `--install-hooks` writes the
  session hooks into `~/.claude/settings.json`. `--no-hook` is accepted and does
  nothing, since hooks are off unless asked. The `recall_setup` tool follows the
  same defaults: it takes `install_hooks=True` for the hooks and never registers
  the MCP server.
- **Hook commands installed by `--install-hooks` call the absolute path of
  `synapt`** instead of the bare name, so they still run when Claude Code starts
  without the virtualenv on `PATH`. `synapt recall install-hook` still writes the
  bare name. Re-running `--install-hooks` from another install replaces the entries
  it wrote earlier rather than adding a second set, and a hook that names the old
  bare command is rewritten.
- **`synapt recall import` asks how when the store already holds data.** With no
  mode it refuses and changes nothing; pass `--merge` or `--replace`. A replace
  keeps your earlier store beside the new one and prints its path, so it takes the
  room of both until you delete the earlier one. The `recall_import` tool does the
  same.
- **`synapt recall import --merge` carries the full text of every chunk** from
  both stores into the merged index. A chunk that holds no text in your store and
  does in the archive takes the archive's, so merging an archive again fills in
  what an earlier merge left empty. A merge is refused while a build is running,
  as a replace is.
- **`synapt recall export` reads the store in the folder you set or name.** With
  `SYNAPT_RECALL_ROOT` set it reads the store in that folder. With `--path` it
  refuses, and writes nothing, when recall run in that folder uses another store;
  name that store's folder instead. With neither, a folder that holds its own
  store inside a workspace now exports that store, the one recall uses there, and
  not the workspace's. A store with nothing to export is an error, not an empty
  archive.
- `synapt recall consolidate` keeps the groups it could not read, says how many failed and
  why, and exits 1. The next plain run tries them again; after three failed runs a group
  is set aside until `--force`. When no model could run at all it says so and exits 1.
  Before, both looked like a run that found nothing, and failed groups could be passed over
  for good. `--dry-run` prints every entry whole, with where it is stored.
- The `unread` action of `recall_channel` says how many older messages it left out and how
  to read them. A plain read marks messages as read only when it showed every unread one.
- `recall_quick` answers within 2 seconds. When the lookup needs longer it says `PARTIAL`
  and why; the work goes on, and asking again gets the answer. `RECALL_QUICK_BUDGET_S`
  changes the limit.
- A server no longer reloads its index each time another program writes to the store. It
  takes in such changes when its copy is five minutes old, or at once with
  `recall_quick(fresh=True)`. Its own writes and a finished full build count at once.

### Fixed

- A full build and a rescrub keep every session that is in the index and that they do not read again, or whose file gave no turn: the talks of a ChatGPT export, which recall never copies, sessions that came with a merged index, and sessions whose transcript is gone. `synapt recall build --full`, `build --rescrub`, `synapt recall rescrub` and the `recall_build` tool with `incremental` off dropped them without a word. They stay now, are scrubbed for secrets on the way, and the build says how many it kept. A session that is read again replaces the stored one. An index that cannot be read stops such a build before anything is replaced. Deleting a transcript is therefore no longer enough to forget it, and recall has no command yet that forgets one session. The journal keeps a short entry for each session, with its first question; that stays until you remove it from `journal.jsonl`.
- An upload to a remote store records each file as soon as it is sent, so one that is stopped sends only the rest next time. Its scrubbed copies are made inside the store, and one left by a killed upload is removed by a later one.
- Secret scrubbing now covers every text in a transcript line, whichever program wrote it, before a build puts it into the index: Claude, Codex and ChatGPT sessions, and channel messages. Saved facts, corrections and reminders are scrubbed before they are saved, and the reply says so when something was taken out. The extra files of a sync are scrubbed too, and one that is not text is not sent. Archived transcript copies are scrubbed as they are made, and an older copy is scrubbed the next time its original is looked at. A build does this for every file; a hook takes about 20 seconds for it, says how many copies still wait, and the next run goes on. A copy whose original is gone stays as it is until a rescrub. The journal file and the channel files on disk are still written as they come.
- `synapt recall rescrub` rebuilds the index from scrubbed transcripts. It does not yet clean topic groups, saved facts, journals or channel files written earlier, nor the memory files it indexes. An archived transcript it has cleaned stays clean. When two versions of one transcript part from each other, after an import for example, the archive keeps both.
- An index taken in with `synapt recall import` is not cleaned yet. When the archive holds its transcripts too, `synapt recall rescrub` afterwards cleans the turns that came in. Turns that came without a transcript stay, and are scrubbed on the way.
- Scrubbing leaves a line with nothing to take out byte for byte as it was, keeps ids, signatures and pictures whole, and replaces a file in one step.
- `synapt recall setup --sync` says that rebuilds upload by themselves from then on, and where to turn that off.
- Text is cleaned of more kinds of keys before it is saved: about forty more key forms with a fixed prefix, a quoted value under a name such as `"api_key"` or `password`, and the password in `https://user:password@host`. A quoted value goes and its name and quotes stay, so a JSON line stays valid. In a transcript a value is also known by the name of its field, and the texts of one Codex message are scrubbed together. Ordinary words with `ak-` inside, such as `speak-to-...`, are no longer taken for a key. What the index already holds is not changed by an ordinary build.
- A topic group is found by the words of its talks again. The step that adds the tags wrote them in the place of the group's text, so when one group matched by a tag or its title, the others that only talked about the word were left out of the short search. An index built before this gets the text back with the next build that has something new to read, or with `synapt recall build --full`.
- A build stopped part way for memory now says which case you are in: the old index is untouched, the new one is saved and only the later steps are missing, or no index was saved yet. It used to say nothing was recorded, then that no chunks were found. The next build does not read finished files again, a half-written copy of the index is removed, and `synapt resume` counts the stops. After a stopped `synapt recall rescrub` the message says to run rescrub again, since an ordinary build keeps the old text in the index.
- Sessions whose ids share their first 8 characters all stay in the index. Codex ids
  begin with the clock, so sessions started within about a minute share them, and the
  index kept only one turn of each number between them. A turn keeps the name it has;
  a further session gets its whole id in front of its turns. The next plain
  `synapt recall build` reads the sessions it finds that way once more, and says so.
- New turns added to a transcript while a build is running are picked up by the next build; they used to stay out until the file changed again.
- `recall_search` also finds a word that ends a sentence, while the result list has room. The full stop was kept as part of the word, so "release" did not find "after the release." in transcripts, saved facts, topic clusters or indexed memory files. These lines come after the ones found before, which stay as they were. The plain plural and singular are found there too; other word forms at the end of a sentence, such as "released.", still are not.
- A question that names an entity and holds a word the search has to quote, such as `notes.md`, no longer loses its entity search: the word was quoted twice, which the search engine refused, and the step was skipped without a word.
- `recall_stats` and `synapt recall stats` count from the store and no longer load the whole index, which kept a copy of it in the server's memory.
- A chunk-embedding build embeds only the chunks that have no embedding, so an interrupted build resumes, and it copies each changed shard to the flat layout once at the end instead of every shard after every batch.
- An index rebuild of a sharded store keeps the chunk embeddings of chunks whose text did not change; it used to drop them all. A chunk whose text changed under the same id no longer keeps its old embedding.
- A folder whose `.grip` holds only gr1's machine cache is not taken for a workspace, wherever it is. That was so only at `$HOME`, so a process with `HOME` pointed at a folder below the real one read and wrote the store in the real home.
- Installing the hooks no longer replaces `~/.claude/settings.json` when that
  file is not valid JSON (a trailing comma left by a hand edit): it leaves the file
  byte for byte as it was and says why. It used to treat the file as empty and
  write back only the hooks, losing every other setting.
- On Windows, the session-start hook gives an agent its context again. Where the
  machine's code page has no arrow, as the common 1252 has not, the hook ended with
  an error and printed nothing; 0.30.2 does so too. `synapt recall hook` and
  `synapt recall startup` now write UTF-8 on every system.
- One transcript line that is nested too deep for Python to read, about a thousand
  levels on 3.10 and 3.11, no longer stops a build. The line is left out and the
  rest of the session is read.
- The MCP server no longer holds two copies of its index while it reloads. After
  a write to the store, the next search reloads the index, and the old copy used
  to stay in memory until the new one was ready, so a server that wrote and
  searched often grew far past the size of one index. It now drops the old copy
  first. The semantic retry in `recall_quick` does the same. While an embedding
  build is running, its thread keeps the old copy until it ends, so two are still
  held in that window.
- Recall needs less memory, and less time for its first search, on a large store. A
  search that uses keywords only no longer loads the stored vectors. Opening a store
  reads the turns said since the last build without their text, as it already did for
  the rest, and the text comes when a result is shown. When the vectors are needed,
  they are read straight into one array instead of being held several times over. A turn
  said since the last build is no longer shown as the line before another agent's result.
  A server that is open when another process finishes a full build loads that build at
  its next call instead of within five minutes.
- A server that starts on a store with new turns no longer computes vectors for them
  and throws them away. The turns said since the last build are kept in a side table,
  which has no place for a vector, so this work was repeated at every start, and on
  some stores the vector build could not finish. They get their vectors after the next
  build, and `recall_stats` says how many are waiting.
- An export is whole, or it is not written. It takes its name only when it is done, so
  one that stops leaves the earlier archive as it was; each database is copied by SQLite
  and checked, and a damaged one is named; and it waits up to a minute for a running
  build, since a build removes files it would pack. `synapt recall import` refuses an
  archive that is cut off or lacks index files it names, and changes nothing. Before,
  an export could leave a cut or damaged archive, and an import could take it.
  An archive you made private is private while it is written too; one that is write-protected
  is left alone; and an index whose files are gone is named, not exported as an empty one.
- `synapt recall import --merge` that is stopped part way, or runs out of disk space,
  no longer costs you your own index. The merged index is copied beside yours and
  swapped in at the end; after a stop, the next `synapt recall` command or the same
  import puts yours back. Saved facts that are in `knowledge.jsonl` and not in the
  index are kept, and when your index was missing the import tells you to run `synapt
  recall build`. An index folder that is a link is refused before anything changes.
- `synapt recall export` and `import` carry a fixed list of known files. Settings
  and sync state stay with the store they are in: an import never changes either,
  and says so when the archive held settings.
- `synapt recall import --path FOLDER` never writes to a store above that folder.
  When recall run there uses another store, the import is refused, nothing is
  changed, and both paths are printed.
- `synapt init` and `recall_setup` put `.synapt/` into `.gitignore` before any transcript
  is copied there. It was the last step, so a stop in the first build left the
  transcripts open to `git add`. Your own lines in that file are never rewritten in
  place, and its line ends and bytes that are not UTF-8 stay as they are.
- `.synapt/` holds a `.gitignore` of its own now, which leaves out the store in it. So
  transcripts stay out of git also where the project's own file does not reach: from a
  linked worktree, whose store lies in the main checkout, and when the project's
  `.gitignore` is a link, which git does not read. Setup asks git at the end and says so
  when the folder is still not ignored.
- A hook, a build or an archive in a project where `synapt init` never ran leaves its
  `.synapt/recall` out of git. Before, git could take in the transcripts it copied. If
  you once committed them, git goes on taking them in: run `synapt init`, then
  `git rm -r --cached .synapt/recall`, and commit. They stay in your history all the
  same, so renew a key that stands there.
- A search with a date that names no zone, such as `after="2026-08-01"`, finds registered source results. Such a date hid every one of them; it is now read as UTC. An empty date is no limit.
- A project whose path holds a space, a dot, an underscore or any other sign than a
  letter, a digit or `-` has its Claude Code sessions and memory files found. Before,
  `synapt init` said "No transcripts found yet" for it and ended in "setup complete!".
  The same holds for a path longer than 200 characters, whose folder name Claude Code cuts.
  Run `synapt recall build` once in such a project. Two projects whose paths differ only
  in such signs share one Claude Code folder; recall leaves it out for the one that none
  of its sessions was started in.
- `recall_quick` finds a phrase that stands only in a transcript. It searched topic groups
  and saved facts, and on a new index, which has no groups yet, it said there was no match.
- A question that names a month, such as "in December", means the latest one that has
  passed. When nothing is dated in that time, the best matches of all dates are shown, with
  a line that says so, in place of an empty answer.
- `after` and `before` bound saved facts too, by the sessions they came from.
- The first vectors of a store that has none are built by themselves, in the background.
- `synapt recall transcript` shows sessions that hold an answer; it stopped with an error on
  them. A session whose original is gone is shown from the archive.
- A new project gets an empty index from `synapt init`, so the first search says that it
  found nothing instead of stopping with an error.
- Compacting the journal keeps every entry that you or your agent wrote in one session. It
  used to keep only the last.
- A channel message that follows a half-written line can be read.
- The server that clients start, `synapt server`, gives the memory of its index back after
  ten minutes with no tool call and loads it again at the next search. 0.30.0 brought this,
  but the timer did not start in that server.
- **A channel read no longer marks messages as read without a word.** With more
  than 20 unread, `recall_channel(action="unread")` showed the newest 20 and marked
  all of them read. It now says first how many older ones it left out, and which
  read shows them. A plain read moves the mark only when it showed every unread
  message, so one with a small `limit`, a `msg_type` or a `since` leaves it.
- **The first search no longer reads every text in the store.** Listing the chunks
  read each row to its end, texts included, and threw the texts away. It reads two
  indexes that the store has already. On a made-up store of 1 GB the load read
  10 MB where it read 663 MB before. A store that lacks an index is read as before.
- **`synapt recall consolidate` keeps the groups it could not read.** When some
  groups of journal entries failed and others gave knowledge, the failed ones were
  passed over for good and the command said "Done!". It names how many failed and
  why, exits 1, and the next plain run tries them again. After three failed runs a
  group is set aside, which the command says, and only `--force` tries it. Entries
  written while a run works are read by the next one; they were passed over too.
  What an earlier version passed over is taken up by one run with `--force`.

### Removed

- `synapt init` no longer copies the `dev-loop` Codex skill into `~/.codex`, and
  the package no longer ships it.

### Known issues

Both were in earlier versions too. This version does not mend them; the README now says them.

- Anthropic memory tool: a later session lists saved text under a new name, and
  `delete`, `rename` or `str_replace` there leaves the earlier text in recall,
  though `delete` answers that it succeeded.
- CrewAI: the search of `SynaptMemory` does not rank by meaning; with CrewAI
  1.15.17 every record gets the same similarity.

## [0.30.2] - 2026-12-22

Patch release with one change: Hugging Face sync uploads only to a private
dataset repo. A sync repo that does not exist yet is created as private. Before
every upload the repo's setting is read, and when it does not read private
nothing is sent and the command says why; `synapt recall sync` then exits 1. If
a background sync is refused, session start says so until a later check passes.
An existing repo's setting is never changed; its owner does that on the repo's
settings page. Nothing else changed from 0.30.1.

## [0.30.1] - 2026-12-07

Patch release with one fix. `tree-sitter-language-pack` 2.0.0 removed
`get_parser`, which the code index imports, so a fresh install of the
`code-index`, `all` or `full` extra resolved 2.0.0 and built an empty code
index. Those extras, and the `test` extra, now ask for
`tree-sitter-language-pack>=0.7,<2`. Nothing else changed from 0.30.0.

## [0.30.0] - 2026-10-23

Minor release. A new command, `synapt recall channel watch`, follows one or
more rooms and prints each new post as it lands, and a room map lets several
gripspaces on one machine share one room. An idle MCP server now gives its
memory back: it embeds through a child process that exits when idle, and it
drops its cached index after ten minutes with no tool call. Knowledge nodes
are stored whole instead of cut to 300 characters, `recall_contradict` lists
five pending rows at a time, and recall no longer deletes a `recall.db` it
cannot open. The new command and the new arguments on `recall_save`,
`recall_search`, `recall_quick`, `recall_contradict` and `recall_channel` are
why this is a minor release rather than a patch.

Seventy-eight files changed across `v0.29.0..dev`, excluding this entry: 10329
insertions, 391 deletions, carrying the 47 pull requests cited below plus the
version bump. As in earlier entries, the figure includes the version files and
excludes this changelog entry.

### Added

- **`synapt recall channel watch <room>...` follows rooms as they grow.** It
  prints each new post as `from [id]: body`, flushed per line, until SIGINT or
  SIGTERM (both exit 0). It resolves each room's log the same way `post` and
  `read` do and writes nothing while it watches: no cursor, membership or
  presence. It skips your own posts unless `--include-mine`, `--all` adds every
  room in the store and the room map, and bodies are capped at 300 characters
  with control characters escaped so a post cannot forge a second output line.
  `--since` is compared as an instant, so an offset, a sub-second stamp or a
  naive (UTC) value orders correctly, and a value that is not a timestamp is
  refused with exit 2 before any file is opened. A log rewritten in place past
  the read position, or rewritten at the same size, is read again from the
  start instead of dropping the new post. A watched room name is held to the
  same containment check as post and read. (#1302, #1304, #1305, #1307, #1312,
  #1313, #1316, #1317)
- **A room map places a shared room in one store.** `~/.synapt/channels/rooms.toml`
  (or the file named by `SYNAPT_ROOM_MAP`) maps a room to a store under
  `~/.synapt/channels/`, and that room's log is then read and written there from
  every gripspace. Only the log moves; presence, cursors and pins stay local. A
  mapping that cannot be honoured (a missing store, a malformed value, a room
  mapped twice, a map that does not parse) is refused by name and never falls
  back to the caller's store. `SYNAPT_SHARED_CHANNELS_DIR` still pins every
  room. (#1291)
- **`recall_search`, `recall_quick` and `synapt search` can skip contradiction
  detection.** A new `detect_contradictions` argument (default true) and
  `--no-detect-contradictions` flag let background callers search without
  queueing pending contradictions for review. Existing callers are unchanged.
  (#1293)
- **Channel search results carry `cited_by`.** It counts how many posts cite
  that post by id, across all channels; an id that cannot be resolved to one
  post is never counted. A `set_search_ranker` hook may reorder or drop results,
  never add; no ranker ships. (#1295)
- **The wake card names where each line came from.** GOAL, NEXT, RULED OUT and
  CONSTRAINTS lines name their journal entry or memory file, and a line the card
  cannot trace says `[source: unknown]`. (#1297)
- **The wake card and the session-start text name a newer journal written from
  another directory.** When a sibling store under the same recall root holds a
  newer journal entry than the one shown, both add one line:
  `newer journal at <path> (<timestamp>)`. The read is bounded at 8 MiB and says
  so when it stops early. (#1318)

### Changed

- **The MCP server embeds through a child process and releases its index when
  idle.** The server never imports torch; the child exits after
  `RECALL_EMBED_IDLE_S` seconds with no request (default 600), or at once when
  the server goes away, and the next search starts a new one. After
  `RECALL_IDLE_RELEASE_S` seconds (default 600) with no tool call, the cached
  index is dropped and the next search reloads it. Measured on Linux with a
  10,000-chunk synthetic store: server memory after one search went from
  667 MB to 212 MB, and to 53 MB after the release. (#1301, #1303)
- **Knowledge nodes are stored whole.** They were cut to their first 300
  characters with no notice. Content up to 4,000 characters is now kept, and
  anything longer is refused with nothing written, by `recall_save`,
  `recall_contradict`, `recall_correct` and the ADK memory service (which now
  drops an over-limit event with a warning instead of cutting it).
  Consolidation keeps facts up to 1,500 characters. Existing node ids do not
  move. (#1292)
- **`recall_save` updates keep what you did not pass.** An update now keeps the
  node's existing tags, sources, confidence, status, successor and
  contradiction note when they are omitted, instead of resetting them. An update
  to a contradicted or superseded node is refused and names the successor;
  `restore=true` revives it on purpose. An explicit value, such as `tags=[]`,
  still wins. (#1292, #1309)
- **`recall_contradict(action="list")` shows 5 rows, oldest first.** New `limit`
  (default 5, `0` for all) and `order` (`oldest` or `newest`) arguments; each
  side prints on one line, and a footer says how many rows were withheld. The
  reference page and the tool's docstring now list every action and argument,
  and which action uses and requires each one. (#1320, #1321, #1324, #1325)
- **Channel reads are bounded by size.** A rendered body is capped at 8,000
  characters with a marker naming the offset to resume from, and a whole read
  at 32,000, with older messages dropping to a one-line reference.
  `read_message` returns one chunk, with `offset` and `length` on the MCP tool
  and a new `synapt recall channel read_message <channel> <id>` CLI verb.
  (#1288)
- **`recall_channel` says its store preamble and each mention once.** The store
  line prints on the first call of a session and again only when the store
  changes; an unread @mention prints in full once, then as one count line. A
  mention clears once the session reads it with `read_message` or posts a reply
  naming its id. (#1287, #1315)
- **A leading `#` on a channel name is dropped everywhere.** `#dev` and `dev`
  now name the same room at every entry point. Existing `#`-prefixed logs are
  not migrated. (#1287)
- **The channel CLI refuses inputs an action does not use.** `post --name`
  exits 1 and posts nothing (use `join --name`), and any flag or positional an
  action ignores is refused with exit 1. `search` filters by its channel
  argument, `chat` takes `--name`, and `broadcast "message"` works. `who`,
  `list`, `unread` and `heartbeat` given a channel now exit 1. (#1287)
- **recall finds Claude Code transcripts under `~/.claude-accounts/*/projects`.**
  Each account directory is read after `~/.claude/projects`, so a session kept
  under an account is found without `--source`. (#1323)
- **The cross-encoder reranker loads on cpu unless told otherwise.**
  `SYNAPT_RERANKER_DEVICE` can name `cpu`, `mps` or `cuda`. On one Apple-silicon
  host the default model's load took 21 MB on cpu against 1058 MB on MPS.
  (#1299)
- **Search access records live in their own `access.db`.** The access tables
  move out of `index.db` into `access.db` beside it, and opening a store moves
  any existing rows there, so an access write no longer makes another server
  reload its index. (#1311)

### Fixed

- **recall never deletes a `recall.db` it cannot open.** A locked store was
  deleted at load and an empty index started. Now a lock waits and then raises,
  a file that is not SQLite at all is moved aside to
  `recall.db.corrupt-<UTC stamp>` with its `-wal` and `-shm`, and a damaged
  sharded store raises with nothing moved. The MCP server answers with an error
  naming the path instead of an empty index. `synapt recall build` on a non-SQLite
  `recall.db` stops with a named error and exit 2 and leaves the file as it
  was. (#1329, #1330)
- **`build` and `init` say keyword-only when the store has no embeddings.**
  They printed "Computing embeddings" for a store that never computes them. The
  check is read-only. (#1327)
- **A server's own writes no longer reload its index.** Its access writes, and
  the empty WAL its own load creates, made the next call reload the whole index,
  which took 9 to 50 seconds on a 275,000-chunk index. A change by another
  writer still reloads. (#1298, #1306)
- **A channel post that landed reports success.** When the state store was
  locked after the post was written, the post came back as `database is locked`
  and callers posted again. It now returns its id with a note that channel state
  was not updated, and a pin that was not recorded is not reported as pinned.
  (#1294, #1296)
- **A posted body is stored as given.** Literal backslash-n and backslash-t
  pairs were rewritten to a newline and a tab before writing. (#1288, #1319)
- **A room name cannot reach outside the store.** A room named `../x` wrote one
  directory above the store; `/`, NUL and a backslash are now refused too, by
  post, read and watch alike, with exit 2 from the CLI. Names such as `a..b`
  that post accepts are no longer refused by watch. (#1308)
- **Channel time comparisons use instants.** `--since` on reads and unread
  counts, and the check for unread @mentions, compared timestamps as text, so an
  offset or a sub-second stamp misordered posts. A `--since` that is not a
  timestamp is refused with exit 2; a stored cursor that does not parse reads as
  the epoch. (#1310, #1314)
- **`recall_contradict(action="forget")` stops the node being served.** It
  archived the node only in `knowledge.jsonl`, so search kept returning it.
  (#1322)
- **Sharded stores read their chunks from the shards.** The timeline, turn
  context, consolidation's source resolver and sample, and cluster text, search
  fallback and promotion read `index.db`'s empty or frozen copy, so sessions
  added since the split were missing. (#1285, #1286)
- **The flat shard mirror opens read-only and stays current.** The `data_NNN.db`
  copies kept for older recall versions failed a read-only open, and could hold
  old rows after `save_embeddings` or a failed copy; a mirror that cannot be
  trusted is now removed with a warning. (#1290, #1326, #1328)

### Tests

- **Test and CI changes.** The two packaging tests that reach PyPI run in their
  own `network-tests` job, and a failed command in that helper names its output;
  a lock-wait row counts lock cycles instead of wall time; startup test
  docstrings describe behaviour. (#1284, #1289, #1300)

## [0.29.0] - 2026-10-12

Minor release. A new command, `synapt orient`, prints a short wake card from
the user's own journal and memory, so an agent starting a session knows where
it is before it acts. `recall_sync_memory` now syncs only this project's own
memory and names every file it could not sync. Two things a first-time user
hit are fixed: the printed install lines use `uv tool install`, and `resume` no
longer tells a caught-up reader to build. The new command is why this
is a minor release rather than a patch.

Nineteen files changed across `v0.28.0..dev`, excluding this entry: 1035
insertions, 91 deletions, carrying #1275, #1276, #1277, #1278 and #1279 plus the
version bump. As in earlier entries, the figure includes the version files and
excludes this changelog entry.

### Added

- **`synapt orient` (also `synapt recall orient`): a wake card from your own
  records.** It prints GOAL (the newest meaningful journal entry's focus, with
  its age), NEXT (that entry's first next step), CARRIED (next steps still open
  across recent entries), RULED OUT (that entry's decisions) and CONSTRAINTS
  (the user's feedback memories from the session project's Claude Code memory
  directory). `--json` prints the same card with `fields_filled` and
  `tokens_est`. Every source fails soft: a missing journal or memory directory
  is one named NOT READ line. STALE says when a finished session transcript is
  more than an hour newer than the journal; the running session is skipped by
  its runtime id (`CLAUDE_CODE_SESSION_ID`, `CODEX_THREAD_ID` or
  `SYNAPT_SESSION_ID`), and by a two-minute window only when no id is set. The
  card stays under a 4,000-token estimate, and every capped list says how many
  it withheld. (#1275)

### Changed

- **`recall_sync_memory` syncs this project's own memory directory.** It read
  `*/memory` under every Claude Code root, so one project's sync wrote every
  other project's memory into its store. It now reads
  `<root>/<slug>/memory` under each Claude Code root, where the slug is the
  directory the session runs in, not a shared `GRIPSPACE_ROOT`.
  `memory_dirs` syncs exactly the directories it names. (#1276)
- **Printed install lines use `uv tool install synapt`.** `pip install --user`
  is refused on a system Python that marks itself externally managed (PEP 668).
  A hint for a missing extra names `uv tool install 'synapt[<extra>]'` first and
  pip in a virtualenv second; the integration sections keep pip, since they
  install synapt as a library.
  (#1277)
- **`synapt resume` no longer tells a caught-up reader to build.** When the
  store's chunks carry byte offsets, its build note compares them with the
  transcripts by bytes, and a caught-up reader sees no note; the turn-timestamp
  test remains the fallback. Session ids print
  whole unless they are UUIDs. (#1277)

### Fixed

- **`recall_sync_memory` names every file it could not sync.** A failed file
  was a bare error count, and the run still said "complete". The good files are
  synced first; then, if any failed, the call raises with the counts and one
  line per file (path and reason), so an MCP caller sees an error. (#1276)
- **A cold read no longer starts an unchecked background
  build.** The detached refresh a cold `synapt resume` queues now checks host
  memory first (a refusal is recorded in `build-deferrals.jsonl`), takes the
  host-wide build lock, and records which process started it. (#1278)

## [0.28.0] - 2026-10-11

Minor release. An agent that wakes after an unclean end now sees what was typed
to it before it acts: `synapt resume` and the session-start context read the gap
from the live transcripts, which the index can lag by hours. recall now finds
Claude Code transcripts wherever Claude Code writes them (`CLAUDE_CONFIG_DIR`,
including a comma-separated list, and `~/.config/claude`), MCP servers embed on
cpu by default, and `recall_code` answers from a gripspace root. The new
resume and build flags are why this is a minor release rather than a patch.

Forty-four files changed across `v0.27.0..dev`, excluding this entry: 4415
insertions, 179 deletions, carrying #1255, #1256, #1258, #1259, #1260, #1261,
#1262, #1263, #1264, #1265, #1266, #1267, #1268, #1269, #1270, #1271 and #1272
plus the version bump. As in earlier entries, the figure includes the version files
and excludes this changelog entry.

### Added

- **The transcript gap, in `synapt resume` and in the session-start wake.**
  `synapt resume` ends with a TRANSCRIPT GAP block: every message typed to this
  agent in each session written since the newest authored journal (or
  `--since`, an ISO time or `Nh`), read from the live transcript files, with the
  files each session wrote. The live session is excluded by identity
  (`--live-session`, else `$CLAUDE_CODE_SESSION_ID`); with neither, nothing is
  excluded and the header says so. `SYNAPT_GAP_HIDE` takes the reader's own
  pattern for machine-written pastes. The session-start wake carries the same
  gap when the hook names the starting session and something was typed in the
  gap: newest session first, six messages per session, inside its own
  2,500-byte share of the wake. The read is proportional to the size of the
  sessions in the gap. Codex rollouts are not read for it. (#1270, #1271)
- **`recall_code` searches each declared member of a gripspace root.** Asked
  from a root whose manifest declares its members, it indexes and searches each
  cloned member under its own tag instead of refusing; a repository the
  manifest does not declare is not searched. (#1265)
- **`synapt build --check-floor`** runs only the build's host-memory check and
  answers with an exit code and one line: 0 when the floor is met, 2 when the
  build would refuse, and 3 when it cannot measure the host. (#1266)
- **Build progress after the clustering line.** The steps after clustering
  print time-based progress, so a long build no longer goes silent. (#1256)

- **`synapt recall consolidate` says how many nodes its content filters turned away.**
  A run printed `3 created` whether the model had returned three nodes or seven. It now
  also prints, on stderr, how many nodes the model returned, how many the content filters
  rejected, and the first words of each rejected node (at most five, 48 characters each).
  The preview is one printable line. What is kept is decided exactly as before.
  (#1264)

### Changed

- **recall reads Claude Code transcripts and memory under every root.** Transcripts are found under
  `$CLAUDE_CONFIG_DIR` (a comma-separated list is read in order) and
  `~/.config/claude` (when it holds `projects`) as well as `~/.claude`, so sessions written under a
  configured directory are no longer invisible to `resume`, `build` and
  `transcript`. The bulk transcript discovery, `recall_sync_memory` and the
  memory-file source read the same roots. A listed directory that is not
  absolute is relative to the project Claude Code ran in: commands that read
  one project resolve it there, and the walkers over every project skip it.
  (#1267, #1269, #1272)
- **MCP servers embed on cpu by default, and the embedding device and torch
  load at first use.** A long-lived server no longer holds about 1 GB of
  graphics memory on Apple Silicon; `SYNAPT_EMBED_DEVICE` still overrides it,
  and batch builds keep the device the probe picks. A sentence-transformers
  that is installed but fails to import now surfaces at the first embed
  instead of falling back to Ollama. (#1268)
- **`recall_channel` read bounds its pins by `limit`, and search honours
  `limit` and `detail`.** A search that names no limit returns up to 20 hits
  instead of 10. (#1261, #1262)
- **The low-specificity filter reads a named-rule identifier such as `STAMP-PARITY-91`
  (two or more ALLCAPS words, then a number) as a project-specific signal**, as it already
  does a path, a version or a CamelCase name, so a short node naming one is no longer
  dropped as generic advice. Standard identifiers (`UTF-8`, `SHA-256`, `HTTP-2`, `CI-CD`),
  a bare ticket number (`ABC-123`), hyphenated lowercase words and numbers with units are
  not signals, because generic advice carries all of them. (#1264)

### Fixed

- `synapt recall journal` honours `--path` in every mode and refuses `--write`
  beside another mode or the repair-only flags, instead of writing to the live
  journal. (#1258)
- The journal's carry-forward line counts this write's own retirements, not
  the session's. (#1259)
- `synapt recall build` prints the store it wrote, not the one the environment
  names. (#1260)
- The dashboard's pane output keeps streaming across log rotation. (#1263)

### Removed

- The GitHub Pages deploy workflow, which could not succeed because Pages is
  not enabled for the repository. (#1255)

## [0.27.0] - 2026-10-01

Minor release. Index builds now ask the kernel whether the host is under memory
pressure, and keep asking while they run; the build's free-memory floor becomes a
config key that `synapt maintenance status` explains; and a journal step retired
earlier in a session stays retired when `recall_journal action=pending` reads it.
The new config key and status command are why this is a minor release rather than
a patch.

Thirty-two files changed across `v0.26.0..dev`, excluding this entry: 3898
insertions, 191 deletions, carrying #1238, #1240, #1241, #1242, #1243, #1244,
#1245, #1247, #1248, #1249, #1250 and #1251 plus the version bump. As in the
0.26.0 entry, the figure includes the version files and excludes this changelog
entry.

### Added

- **`memory.build_min_free_gb`, and `synapt maintenance status`.** The build's
  free-memory floor was a constant behind one environment variable. It is now a
  key in the global config, resolved environment, then global config, then the
  default, and `synapt maintenance status` prints the floor beside its live
  reading, where its value came from, and the decision. A project config is not
  consulted for `memory.*`, and a project file that sets one is named as ignored:
  the floor is a property of the host, not of the directory a build starts in. A
  value the gate cannot use falls back to the default and says what was asked
  for and what was used; a boolean is refused, and a value below 0.5 GB is
  clamped to it with a note (#1247).

### Changed

- **The build gate asks the kernel, and keeps watching while the build runs.**
  On macOS, where the gate applies, it used to read free and inactive pages once,
  at admission. It now also reads the kernel's own memory-pressure level and
  refuses above normal, and it keeps checking while a build runs. Each refusal
  prints the free-memory reading beside its floor and the kernel's pressure
  level. On a loaded host this means builds defer more often, by design: heavy
  maintenance belongs in a quiet window. A pressure reading that cannot be taken does not stop a build (#1251).

### Fixed

- **A journal step retired earlier in the session stays retired.**
  `recall_journal action=pending` built its retirement set from a view that kept
  only the newest entry per session, so a step retired by an earlier write in the
  same session came back on the next read. The retirement set now comes from
  every entry of the sessions in view (#1249).
- **A memory-floor refusal of an automatic build leaves a trace.** A refused
  catchup or precompact rebuild used to be printed to a stream its own spawn
  discarded, so days without a build looked like a build never attempted. Each
  refusal is now one line in `build-deferrals.jsonl` beside the index, and
  `synapt resume` and the session-start banner print "index last built <date>;
  automatic build deferred <n> times (memory floor); run synapt build" once
  refusals have piled up since the last build. The default floor is unchanged
  (#1243).
- **A `built` row names the caller who started the build.** Each row now carries
  the build's `argv`, `pid`, `ppid`, and its parent's command line (read from
  `ps`), so a build can be attributed after the fact instead of only while its
  parent process is alive. A build whose parent has already exited has been
  reparented, so its row records `ppid` 1 and a parent command line naming the
  init process rather than the caller; the `pid` and `argv` are still the
  build's own. The background cold-refresh build now records a row too. Because
  a row carries two unbounded command lines, `build-deferrals.jsonl` is written
  owner-only (0600), on creation and on any file an earlier version left
  world-readable (#1245). The mode is tightened before each append rather than
  after it, so a ledger an operator set read-only is repaired instead of
  silently ending the record (#1248).
- **`resume` reads only the query-tail rows it was asked for.** Two loaders that
  promised a bounded set of sessions read the whole query-tail overlay and
  filtered afterwards; on a large store that was most of a `resume` that ran
  well past its budget. Both now bound the read in SQL (#1242).
- **Query tails retire on content, not on the source file's key.** A transcript
  rewritten in place by a compaction got a new inode, so its overlay's stored key
  never matched again and the overlay grew without draining. An overlay now
  retires when every one of its turns is present in the base index, compared by
  a digest of the turn's text and timestamp; an empty overlay never counts as
  covered (#1244).
- **A healthy save heals knowledge vectors a failed save left empty.** A save
  whose embedding provider was briefly unreachable lands without a vector, and on
  a store with no chunk embeddings nothing refilled it. A later save whose
  provider call succeeds now backfills up to 32 such rows, oldest first, after
  its own write (#1241).
- **One cosine for the package, refusing a width mismatch.** Three copies of the
  cosine computed the dot product over the shorter of two vectors and the norms
  over both, so a mismatched pair returned a plausible number with no meaning.
  There is now one implementation, and it refuses vectors of different widths
  (#1240).
- **`recall stats` no longer advertises `SYNAPT_EMBEDDING_MODEL`.** The variable
  changed the model `stats` displayed but not the model recall loads, so the
  display was wrong whenever it was set. It is no longer read (#1238).

### Tests

- The guard that keeps a test run from taking the real host build lock now
  refuses any call that resolves the real `~/.synapt` directory, not only a
  write to one named lock file (#1250).

## [0.26.0] - 2026-09-28

Minor release. A new user whose machine runs Ollama with a local embedding model
can install and save knowledge: recall refuses an embedding provider whose
vector width is not the store's, and a save never leaves a half-written node. One
new command, `comms send`, is why this is a minor release rather than a patch.

Sixteen files changed across `v0.25.4..dev`, excluding this entry: 1276
insertions, 32 deletions, carrying #1229, #1230, #1231, #1232, #1233, #1234,
#1235 and #1236 plus the version bump. As in the 0.25.4 entry, the figure
includes the version files and excludes this changelog entry.

### Added

- **`comms send`, a declared-pane communication proof.** It records what one
  declared tmux-pane transport observed next to the durable direct-message
  ledger, rather than guessing delivery. A guessed time label and an empty body
  are refused before anything is written. A missing pane is recorded as
  undeliverable, and a capture that cannot be read is recorded as unknown
  rather than raising (#1231).

### Fixed

- **An embedding provider whose width is not the store's is refused.** On a
  machine where a local Ollama embedding model is present, recall could pick a
  1024-wide model for a 384-wide store, and every knowledge save then failed.
  The mismatch is now refused visibly and recall stays on the store's width
  (#1233).

- **A knowledge save computes its embedding before the node is committed.** A
  failed embedding used to leave the node written but unsearchable by vector.
  The vector is now packed before the write, so a failing pack leaves nothing
  behind (#1234).

- **One `pack_embedding()` serves every write path.** The store's vector format
  is packed in one place, with a named width error, so no write path can pack a
  vector of the wrong width by a side door (#1235).

- **A transient provider failure keeps the fact.** When the embedding provider
  errors for a moment, the node is saved and reported as saved without its
  search vector, instead of the fact being lost. A wrong-width vector still
  refuses the whole save (#1236).

- **Session start defers the incremental index build.** Session-start catchup
  still archives transcripts and compacts the journal, but no longer launches
  the build; explicit maintenance commands still run it (#1230).

- **The overview cache prune survives a file that is not a database.** The
  prune caught `sqlite3.OperationalError`, but a non-database file raises its
  parent, `sqlite3.DatabaseError`; both the prune and the write accessor now
  catch that (#1232).

- **Release binaries build on macOS again.** The macOS release build's lookup
  of the bundled Python distribution was unauthenticated and hit the shared
  anonymous rate limit, so v0.25.1 and v0.25.2 carry no binary assets, and
  v0.25.4's were attached only by a later run. The lookup is now authenticated
  (#1229).

## [0.25.4] - 2026-09-25

Patch release. Six fixes, all in the paths a session start, a compaction and a
knowledge write run through. A session-start catchup build on a low-memory host
now defers instead of running, and only one build runs per host.

Sixteen files changed across `v0.25.3..dev`, excluding this entry: 916
insertions, 64 deletions, carrying #1221, #1222, #1223, #1224, #1225 and #1226
plus the version bump. The figure covers the whole range including the version
files' own two-line change, and excludes this changelog entry on purpose, the
same way the 0.25.2 entry does: a count that includes its own document changes
every time the document is edited.

### Fixed

- **A step retired under `done` no longer returns on the session's own second
  journal write.** The previous-entry lookup skipped the session's own writes;
  `session_done_items` unions the session's own retirements into the one
  predicate, on both write paths (#1221).

- **The consolidation model override reaches inference.** `get_model
  ("consolidation")` returned the configured value while the pipeline handed a
  hardcoded constant to the client, so `SYNAPT_CONSOLIDATION_MODEL` and the
  config file changed what was reported and nothing that ran. The model is
  resolved where it is consumed, and the CLI's `--model` default is no longer a
  caller that always chooses (#1222).

- **MCP guidance is kept within the delivery cap.** The instruction text
  measured past the 2,048-character default cap Claude Code applies, so the tail
  of it was not delivered. It is now 1,954 characters, with the budget and pin
  guidance moved onto the `detail` and `pin` parameters they describe (#1223).

- **A session start's catchup build is gated on host memory, and there is one
  per host.** The build ran unconditionally on every session start on every
  desk, and one was measured at 1.52 GB in two and a half minutes. It now defers on
  a refusal from the free+inactive gate (6 GB floor for a build,
  `SYNAPT_BUILD_MIN_FREE_GB` to override) and takes a lock in `~/.synapt/`, so a
  second session start joins or skips instead of spawning its own. Swap
  percentage is deliberately not a gate: measured the same morning, free+inactive
  rose 4.89 to 6.50 GB while swap also rose 80.1 to 84.3 percent, so a swap rule
  would have refused a host that had just become usable. The override is
  validated in the same release: `0`, `-1` and `nan` no longer become the floor,
  and the test seam a suite injects through carries this repository's name so the
  host gate's own variable cannot force a pass on a real build (#1224, #1225).

- **A compaction's rebuild is gated on host memory, and shares the one build per
  host.** The PreCompact hook rebuilt the index in-process on every compaction
  with no memory gate and no host-wide limit; its per-project lock bounded
  concurrency within one project and waited up to 60 seconds, which is the wrong
  instrument for a host running several desks. One such rebuild was measured at
  1.58 GB in two and a half minutes, taking free+inactive to 3.63 GB. The hook
  now consults the same free+inactive gate and takes the same host-wide lock, so
  one build runs across both hooks rather than one per hook; a refusal skips the
  rebuild and the sync, and an unreadable instrument rebuilds with a line saying
  so. The journal write and the heartbeat stay outside both gates, because
  crash-recovery state is why the hook exists (#1226).

## [0.25.3] - 2026-09-23

Patch release. Four fixes in the storage and resolution paths an agent's memory
runs through, and one documentation change. Fifteen files changed across
`v0.25.2..v0.25.3`: 1,448 insertions, 33 deletions, carrying #1214, #1215,
#1216, #1217 and #1218 plus the version bump.

### Fixed

- A read no longer replaces a live gripspace-root marker: the first binding
  wins, and a rebind is an explicit act (#1214).
- A retraction is written to both stores, so the next sync cannot put the
  retracted node back into search (#1215).
- A supersession is written to both stores, and dedup orders by a per-record
  `revision` rather than a timestamp, so a record stamped in the future can no
  longer revert it (#1218).
- The source-index parser ceiling defaults to 5,000 units and is settable from
  outside the process with `SYNAPT_SOURCE_PARSER_UNITS` (#1216).

### Docs

- Codex MCP config now documents its env block: Codex does not pass
  shell-inherited environment variables to MCP server processes (#1217).

## [0.25.2] - 2026-09-22

Patch release. Two substantive changes, both in the MCP server surface, both
about what an agent is told it can do. Five files of code and tests changed
across `v0.25.1..v0.25.2`: 298 insertions, 10 deletions, carrying #1209 and
#1210 plus the version bump.

That figure excludes this changelog entry on purpose. A count that includes its
own document changes every time the document is edited, so it cannot be made
correct by writing it - only by writing it last and measuring afterwards. The
figure above is stable under any further edit to this entry.

### Changed

- **An unconfigured server no longer advertises the X/Twitter tools.**
  `register_tools` now returns early unless all four X credentials
  (`X_API_KEY`, `X_API_SECRET`, `X_ACCESS_TOKEN`, `X_ACCESS_TOKEN_SECRET`) are
  present, so a server without them lists none of the eight `x_*` tools
  instead of all eight (#1209).

  **This is visible to anyone upgrading.** Before 0.25.2 the tools were
  advertised whether or not they could work, and a listed tool tells an agent
  it has that capability - it would attempt a post and fail at call time.
  After 0.25.2 an unconfigured install does not offer them at all. If your
  agents were seeing the `x_*` tools without credentials configured, they will
  stop seeing them; set the four variables to get them back.

  Known gap, stated rather than left to be found: the design called for gating
  on the `x` extra being installed *and* credentials being present. The
  implementation gates on credentials only, and the `tweepy` import is lazy, so
  the extra half is not enforced. The observable consequence, measured on both
  0.25.1 and 0.25.2: a server with all four credentials set but without the `x`
  extra installed still advertises all eight tools, and every call comes back as
  an ordinary successful result whose text reports the failure, for example
  `Failed to post: tweepy is required for X/Twitter tools: pip install tweepy`.
  The tools catch the exception, so a caller sees no error and no traceback -
  only a result that says it did not work. Install the extra with
  `pip install "synapt[x]"`. This behaviour is unchanged by this release - the
  only thing 0.25.2 changes is that an UNCONFIGURED server no longer advertises
  the tools at all.

### Features

- **Server text for a first-time agent:** the MCP server's tool instructions
  now name the knowledge lifecycle explicitly - save a durable fact and keep
  the returned node id, update in place with that id rather than saving a
  second node for the same fact, and retract on request so the node is hidden
  from retrieval (#1209). Until now the text described how to *search* memory
  and said nothing about maintaining it, so an agent reading only the tool
  instructions would save a second node for a fact it already held, and had no
  way to learn that retraction exists. A contract test asserts the text names
  each operation, so the instructions cannot silently drift from the tools they
  describe.

### Fixes

- The 0.25.1 changelog count now states the measured final state (#1210).

## [0.25.1] — 2026-09-21

Patch release. 47 commits across 19 first-parent merges since 0.25.0 (counted
with `git log --first-parent --merges 2ece8b3..dev` at the final dev tip:
18 pull-request merges, #1186 through #1206 less #1194 and #1197, which never
landed on dev, and #1202, which landed on main directly, plus the
version-bump merge #1207). The headline is search quality: saved knowledge
searches semantically (#1203), `recall_code` ranks by module path (#1200) and
stems inflected queries (#1191), and the co-retrieval contradiction detector
gates its queue on a measured similarity floor (#1206). Several fixes make
first-run behavior honest on Windows and on a bare install.

### Features

- **Semantic knowledge search:** a knowledge-only store searches its saved
  knowledge semantically when a provider resolves; base installs stay BM25-only
  and say so (#1203).
- **`synapt pack`:** seal closed transcript sessions into a content-addressed
  pack (#1189), with push/fetch to a directory remote (#1192).
- **Agent quickstart:** the README names when to save, update, correct, and
  forget (#1201).

### Fixes

- **Windows:** drive separators normalize while deriving project slugs
  (`C:\Code\fp-loom` resolves to `C--Code-fp-loom`, not the nonexistent
  `C:-Code-fp-loom`, #1204); the CURRENT-pointer replace retries on Windows
  PermissionError instead of failing (#1186).
- **Co-retrieval contradictions:** one similarity floor (embedding cosine
  ≥ 0.40) gates both the pending queue and the banner, so unrelated
  low-overlap pairs stop flagging; within-batch dedup keeps overlapping nodes
  from queueing one contradiction twice (#1206).
- **Silent un-retract refused:** updating a retracted knowledge node answers
  with the restore path instead of silently reviving a buried fact; `stats`
  lists only models whose stack resolves in this process; the README names all
  eleven knowledge categories plus the silent default (#1205).
- **Code search:** module-path matches outrank shallower hits (#1200); the
  stemmer strips a trailing silent "e" so inflected query words meet a
  symbol's bare form (#1191); the ambiguity guard checks any depth, not just
  direct children (#1190); an ambiguous multi-repo root is refused in one
  sentence instead of guessing (#1188).
- **Source parsing:** parser-limit refusals name what to do (#1199); source
  render honors its token budget (#1198).
- **Stats performance:** tool and file counts come from SQL aggregates,
  ending the triple full pass over the store (#1196).
- **Schema setup:** setup is serialized and stale schema-lock companions are
  cleaned (#1195).
- **Memory sources:** `claude_memory_source` registers per-root, not on a
  fixed name (#1187).
- **Scrubbing:** bare-value coverage for Supabase, npm, and RunPod token
  prefixes (#1193).
- **Build receipts:** tolerate index objects that predate optional skip and
  warning metadata instead of failing the build after indexing completes
  (#1204).

## [0.25.0] — 2026-09-10

Minor release. 164 commits across 68 first-parent merges since 0.24.2 (66 pull
requests plus a topology-repair sync from main and one direct branch merge).
This is a **minor**, not a patch, because the
range adds new surface a patch would not: the `recall_code` tool — a code-symbol
index and plain-language search (#1150) — and new store-resolution refusals that
change what a call is allowed to do (#1132), alongside candidate-merge
distinctiveness (#1148), a save create-path helper (#1129), and a review-install
hint (#1180). Today's sender-attribution and gripspace-root marker fixes ride in
this range.

### Highlights by area

- **Features:** `recall_code` code index and search (#1150); candidate-merge
  distinctiveness (#1148); resolver refusals for an unpopulated or
  out-of-gripspace root (#1132); a save create-path helper (#1129); a
  review-install hint for gr2 review runs (#1180).
- **Store resolution and identity:** a gripspace-root marker refuses an
  unrelated target; the inverted parent→child marker is neither written nor
  followed, and its dangling/pruned-worktree over-block (write) and under-block
  (read) are split by liveness; a deterministic per-workspace coordinate (#974);
  cwd-inference no longer strands a store; Codex and Google-ADK project
  roots resolve (#1097); channel sender attribution and journal agent-id
  attribution name the calling session.
- **Channels:** sender attribution keyed on the session; UTC timestamps render
  with their zone; bracketed-paste for `speak_to_agent`; the
  knowledge-sync path no longer doubles.
- **Journal:** meaningful auto-stubs (#937); carry-forward "done" matching;
  agent-id attribution; the wake read reports truncation instead of hiding it
  (#856); compaction boilerplate is stripped.
- **Enrich and sleep cycle:** per-entry enrich bound; working-memory
  second-pull boost; recluster maintenance and refusals (#435); signature
  distinctiveness and tiebreak determinism;
  candidate-side containment and merge-image floors; sharded save-clusters
  receipts.
- **Code index and search:** grammar-hash refresh on change; path and definition
  preference in ranking; batch chunk hydrate; chunk-header date text.
- **CI and tests:** extras-matrix smoke coverage; pytest-asyncio dependency;
  Windows path normalization and assertions (#1136); crewai skipped without an
  LLM (#1137); test isolation; cold-refresh contract-drift coverage.
- **Performance:** Codex cwd and session caches; O(1) session update on
  materialize-all-chunks; a session-overview covering index.

The detailed entries below were authored as changes landed and are grouped under
this release.

### Fixed
- **A session that ended without a handoff is named as such at the next wake.**
  A host crash, kill, or forced shutdown runs no SessionEnd, so no checkpoint
  is written, and nobody journals a session they did not know was ending. The
  session-start hook then rendered whatever `checkpoint.json` held, which can be
  another session's clean SessionEnd (measured after a crash: a subagent's tail
  under "LAST CHECKPOINT", twelve hours of the main session's work with no
  record, and nothing saying so). `synapt.recall.resume.detect_unclean_end`
  judges the newest previous caller transcript against the authored journals
  and a checkpoint bound to that session's id. A handoff is session-bound
  evidence: a journal bound to the session covers it when written within the
  fifteen-minute grace before its last activity or any time after; a legacy
  sessionless journal covers only inside the symmetric window; a journal bound
  to another session never covers, so later work by other sessions cannot erase
  the verdict. Exclusion of the starting
  session is by identity alone: recency is not liveness evidence, since a
  crash followed by a fast restart sits inside any recency window;
  when neither covers it, the wake leads with an `UNCLEAN END` block that names
  the session, the gap, the foreign checkpoint if any, and the session's own
  bounded recovered tail, and `synapt resume` carries the same verdict in its
  header. The starting session is excluded by the hook payload's `session_id`
  (or `CLAUDE_CODE_SESSION_ID` / `CODEX_THREAD_ID` on the generic
  `synapt recall startup` path); a caller that cannot name its own session does
  not publish the verdict, so a wake never reports itself.
- **`LAST CHECKPOINT` names the session it belongs to**, so a checkpoint from
  one session is not read as the bridge for another.
- **The recovered tail skips runtime-authored user lines.** `<task-notification>`,
  `<system-reminder>` and the slash-command echo family are written with the
  user role but are not the operator's words; the checkpoint reader now keeps
  the last human line instead (the crashed session's real last request, not the
  background-task notice that followed it). Prose that merely quotes a tag keeps
  its author.
- **A #dev backlog is read one line per message, up to thirty.** Five messages
  at full detail is the right read after a quiet night and the wrong one after a
  gap: with eleven unread, three rendered inside the channel byte cap and the
  two that mattered were withheld. Above five unread the wake switches to the
  one-line form so it covers what happened rather than the three newest posts.
- **Cross-gripspace direct messages no longer silo.** `send_message` reported
  "Delivered" on a cross-org send while the recipient saw nothing: both the JSONL
  inbox and the SQLite delivery-state store resolve through the gripspace-local
  `_channels_dir(project_dir)`, so a send from gripspace A landed in A's store
  while a read from gripspace B queried B's store and found nothing. The fix adds
  a project-independent, org-canonical cross-org root
  (`~/.synapt/channels/<org>/_cross-org/direct/<recipient>.jsonl`, honoring
  `SYNAPT_SHARED_CHANNELS_DIR`): `send_message` dual-writes the local inbox and
  the canonical inbox, and `read_inbox` unions the local SQLite delivered set
  with the canonical messages, deduped by `message_id`, urgent-then-oldest, with
  a local tracking row written for first-read cross-org messages so re-reads
  dedup and `ack` transitions them. Forward-fix (dual-write + union-read), no
  destructive migration of existing inboxes.
- **Messages the operator queued mid-turn are indexed.** Typing while a turn is
  running does not write a `type: "user"` line: Claude Code emits a
  `queue-operation` line, which the parser skips as unstructured noise, plus an
  `attachment` line whose `attachment.prompt` carries the text. Neither was read,
  so the operator's own words never reached `user_text` and a query for something
  they said mid-turn could return the assistant's later paraphrase and never the
  message itself.

  `origin.kind` is the safety boundary and there are at least three cohorts, so
  it also defines the measurement cohort: `human` (the operator, the only user
  turn), `peer` (another agent's queued message), and entries with no `origin`
  key at all (`commandMode == "task-notification"`, machine background events).
  Presence of an `origin` cannot distinguish authorship, since both `human` and
  `peer` have one; only `origin.kind == "human"` is accepted.

  Measured on one workspace at 2026-08-30T13:44Z, and every count is a property
  of that moment because these files are appended to continuously: of 510
  `queued_command` attachments, 352 were `human` against 1075 ordinary user
  turns — about a quarter of what the operator said — and 349 of the 352 appear
  nowhere else. The remaining 158 are task-notifications, not empty text.

  `prompt` arrives as a string or as a list of content blocks; both are read,
  and only text blocks within a list are the operator's words.

  **A rebuild is required for the fix to reach existing chunks.**
  `--incremental` decides what to re-parse from an mtime-and-size manifest, so
  transcripts that have not changed since their last index are skipped no matter
  what the parser now understands. Run a full build, or invalidate the manifest.

## [0.21.0] — 2026-08-26

**Scope.** This release promotes `v0.20.0..b8f22c4`: 7 commits and 2 first-parent
units, measured with `git rev-list --count` and `git rev-list --first-parent --count`
over that exact range.

### Added
- **Bounded SessionEnd recovery checkpoints.** Claude Code and Codex hooks capture a
  scrubbed continuity checkpoint inside the three-second SessionEnd ceiling without
  importing SQLite, subprocess, or the recall indexing stack.
- **Runtime compaction handoff indexing.** Recall locates trustworthy compaction
  summaries while indexing sessions and can surface the newest handoff on a later
  fresh start.
- **Standalone release binaries.** Release automation now builds hermetic macOS arm64
  and Linux x86_64 executables with checksums for package-manager distribution.

### Changed
- **SessionStart continuity is configurable.** `off`, `explicit`, `automatic`, and
  `always` modes let users choose how much startup recovery they want. Automatic is
  the default.
- **Compaction-triggered starts do no resume work.** Plugin and global SessionStart
  matchers exclude `compact`, with an early CLI guard as a backstop. The active
  conversation already carries its context across compaction.
- **Agent plugin versions advance to 0.3.0.** Both the Claude Code and Codex bundles
  include the SessionEnd checkpoint and compact-start exclusion.

## [0.20.0] — 2026-08-25

**Scope.** This release promotes `v0.19.1..5b891d0`: 7 commits and 2 first-parent
units, measured with `git rev-list --count` and `git rev-list --first-parent --count`
over that exact range.

### Added
- **Automatic bounded session continuity for Codex and Claude Code.** The repository
  plugin bundles now own SessionStart hooks that inject a time-budgeted wake
  without making transcript resume the normal launch path. The bundles are distributed
  from the repository rather than inside the Python sdist or wheel, and their versions
  advance from 0.1.0 to 0.2.0.
- **`synapt recall catchup` runs deferred session maintenance explicitly.** The command
  archives newly available transcripts and rebuilds stale recall state outside the
  synchronous SessionStart hook.

### Changed
- **Session listing and resume hydrate only selected sessions.** Routing metadata is
  read first, then full event payloads are loaded only for the bounded result set.
- **SessionStart defers transcript catchup.** The hook budgets its wake and records the
  outcome. Journal compaction and startup-context generation remain synchronous.

### Fixed
- **Windows build locking.** Windows can read the build-lock stamp while the lock is held.

## [0.19.0] — 2026-08-21

**Counting rule, stated so it can be checked.** Range `ca62880..bc594f3` — from the 0.18.0
promotion merge to the `dev` tip at this release. Over that range: **35 commits total, 17 of
them merge commits and 18 direct. 17 first-parent commits.**

Composition of those 17, by path: **12 touch `src/` when each unit is diffed against its first
parent**; 5 touch only tests, docs, or fixtures; and one of those 5 (`116ffcc`) is a
post-promotion topology-repair merge carrying no content by its own message. "Reviewed units
landed" is therefore 16 if you mean units that changed something, and 17 if you mean merges in
the range.

**The diff method is part of the claim, not pedantry.** A merge commit has no canonical diff.
Against first parent — or `git log --first-parent --diff-merges=first-parent` — the answer is
12. But `git show <merge> --name-only`, which is the command most readers will reach for first,
returns **0**: a combined diff omits everything that was not a conflict resolution, and it does
so silently rather than as an error. A count offered for checking is worth only as much as the
method that reproduces it.

**Why 0.19.0 and not 0.18.1.** 0.18.0 was published to PyPI at `2026-08-07T18:01:21Z`. **Every
one of the 17 units above landed after that instant** — measured against each commit's date,
not inferred. The published 0.18.0 artifact contains none of this work. PyPI forbids
re-uploading a version, so this is a new minor rather than a patch to the existing one.

An earlier draft of this section said "11 of the units above landed after that date." **The
number 11 was real but attached to the wrong category** — it counts units carrying product
changes, which the prose never named, while the sentence was making a claim about *timing*,
where the true answer is all 17. Caught in review before this shipped. Worth recording rather than silently
correcting, because this section's heading invites a reader to check the numbers, and a reader
who finds one that fails has no way to know the other four are exact.

### Fixed
- **Windows test collection, broken on every pull request since 2026-08-07.**
  `tests/recall_store_isolation.py` imported the POSIX-only `pwd` module at module scope, and
  `conftest.py` imports that module at *root* scope. The `ModuleNotFoundError` therefore fired
  before any collection at all — earlier than skip markers exist, so no marker could have
  applied — taking down the entire Windows run rather than one module. The import is now made
  at call time. POSIX behaviour is byte-identical.

  **What is recorded here is the fact, without a theory attached.** Across all 19 pull-request
  runs since 0.18.0 published, three Windows jobs failed in **every single one**, without
  exception. That is measured, not sampled.

  Why it went unaddressed for two weeks is **not something this entry can answer honestly.** An
  earlier draft offered an explanation — that the rest of the matrix stayed green, so a
  partially-red result read as a flaky lane rather than a broken one. Measurement does not
  support it: that pattern holds in 8 of the 19 runs and is false in the other 11, where the
  entire matrix was red for reasons this fix does not address and this entry does not diagnose.
  The explanation was removed rather than softened.

  Deliberately **not** replaced with `Path.home()`: that function reads `$HOME`, which is
  precisely the value a test fixture can move, and the protected boundary must not be
  derivable from the value under test or the guarantee becomes circular. On Windows the
  function still raises, loudly and at the point of use, which is the honest outcome for a
  POSIX-only guarantee.

### Added
- **Incremental builds by default**, with a new `maintain` command and change-detection
  idempotence.

### Changed
- **Summary work moved out of `build` and into `maintain`.** This is a user-visible behaviour
  change, not only an internal one: a `build` that previously produced summaries no longer
  does, and `maintain` is where that work now happens.

### Improved
- **Store and data-root isolation**, including a resolution fix so that membership takes
  precedence over locality.
- **Journal correctness**, and a root-resolution fix across the archive verbs — export and
  import, and also the archive, CLI, and server paths.
- **`code_git` hardening** and a session-start prompt fix.

### Documentation
- Fixture provenance is now declared for the identify test fixtures.

### Note on the changelog gap
**0.15.2, 0.15.3, 0.16.0, 0.17.0, and 0.18.0 shipped without changelog entries** — the gap is
wider than the three versions an earlier draft named. Rather than reconstruct them after the
fact from commit archaeology, it is recorded here honestly.

Their content **is** recoverable from the git history between the corresponding tags. **All five
were checked on the public remote** with `ls-remote` — `v0.15.2`, `v0.15.3`, `v0.16.0`,
`v0.17.0`, and `v0.18.0` — not merely the three an earlier draft vouched for while naming five.
A recovery instruction is worth only as much as the refs it names.

## [0.15.1] — 2026-05-12

### Fixed
- Fixed `recall_search` falsely reporting a missing index after the cached
  embedding-enabled index was loaded. `_get_index()` now correctly updates the
  embedding-cache flag instead of swallowing an `UnboundLocalError` and
  returning `None`.
- Fixed `recall_reload()` for editable installs so it restarts the MCP server
  even when the package version string has not changed.

## [0.11.0] — 2026-04-09

### Added
- **Agent-attributed recall** — `TranscriptChunk` now carries an optional `agent_id` field, auto-populated from `SYNAPT_AGENT_ID` env var. Scoped search via `lookup(agent_id="opus")` returns only that agent's transcripts plus legacy chunks and shared knowledge nodes. Wildcard `agent_id="*"` searches all. (#618)
- **ActionRegistry for plugin-aware channel dispatch** — new `synapt.recall.actions` module replaces the monolithic if/elif dispatcher in `recall_channel()`. OSS registers 13 base actions; premium plugin can register additional actions or override existing ones at import time. Three-tier status model (available/locked/unknown) for action discovery. (#621, #622)
- **Structured channel message types** — messages can carry a `msg_type` field (status, claim, pr, code, message) for filtering on read. (#444)

### Improved
- **Channel dispatch** — `recall_channel()` now routes through the shared ActionRegistry instead of a 150-line hard-coded switch. Net -128 lines in server.py.
- **SQLite schema migration** — `agent_id TEXT` column added transparently to existing databases via `_migrate_chunks_table()`.

## [0.6.1] — 2026-03-13

### Added
- **Secret scrubbing** — API keys, tokens, passwords, JWTs, and connection strings are scrubbed from transcripts at index time with deterministic `[REDACTED:hash]` placeholders. New `synapt recall rescrub` CLI command retroactively cleans existing archives (#65)
- **X/Twitter MCP plugin** — read timelines, search, post, reply, and thread via `synapt.plugins` entry point with prompt injection safeguards (#62)
- **MCP server setup guide** — step-by-step configuration docs for Claude Code, Cursor, and Windsurf (#66)
- **Advanced search/config reference** — documentation for all search parameters, intent types, and configuration options (#66)
- **Windows & cross-platform support** — platform-aware paths, optional MLX/ONNX, graceful fallbacks (#45)

### Improved
- **Content-aware adaptive filtering** — conversations classified as code/personal/mixed; personal content gets relaxed consolidation but `max_knowledge=0` in retrieval (#54)
- **Proactive recall** — `recall_quick` tool for fast, speculative memory checks; improved MCP server instructions (#54)
- **Blog & website** — index page, mobile responsive, cross-links, SEO, OG tags, token efficiency section (#55, #56, #57)

### Benchmarks
- **LOCOMO J-Score: 73.38%** (v0.5.1, Ministral 3B local) — unchanged from v0.6.0; now documented with Full-Context comparison (#56)
- **CodeMemo: 94% J-Score** — new benchmark for code-project memory (50 questions, 1 project)

## [0.6.0] — 2026-03-12

### Added
- **Aggregation-aware entity search** — reduced tier discounts and wider search limits for aggregation queries, plus entity-only knowledge FTS to surface scattered facts about a person across sessions
- **Category-intent alignment** — knowledge nodes whose category matches the query intent get a 1.5x boost (e.g., decision nodes for decision queries)
- **Inferential multi-hop patterns** — aggregation classifier now handles "would X enjoy", "based on the conversation", "who is [Name]" style queries
- **Decision intent** — new intent category for surfacing past decisions, with dedicated patterns and journal decision boost
- **MCP server --dev mode** — auto-reload on source changes via `synapt server --dev` (requires `watchfiles`)
- **Plugin backend registry** — extensible model routing via `synapt.backends` entry points
- **CLI subcommand discovery** — plugins can register CLI commands via `synapt.commands` entry points
- **Tool result enrichment** — enrichment summaries now include tool output content (config values, URLs, command outputs)
- **Entity-anchored FTS** — supplementary FTS search using extracted entities for better multi-hop retrieval
- **Source session IDs** — knowledge nodes display their source session for provenance tracking

### Improved
- **Embedding-based inline dedup** — cosine similarity (≥0.80) fallback after Jaccard for knowledge node deduplication
- **Generic knowledge filter** — tool-tautology patterns and specificity signals remove low-value knowledge nodes
- **Cluster summary hallucination detection** — novel entity check prevents fabricated summaries
- **Word-aware truncation** — prevents mid-word corruption in knowledge node content
- **Garbled knowledge rejection** — filters corrupt nodes with section prefixes or malformed content
- **3B model robustness** — improved handling of smaller model outputs (JSON repair, truncated dict repair, text fallback parser)
- **Intent classification expanded** — broader factual, decision, and aggregation pattern coverage with tightened patterns to reduce false positives
- **Aggregation knowledge_boost** — increased from 1.5 to 2.5 after A/B testing showed higher boost improves retrieval
- **Default decoder model** — switched from Llama-3.2-3B to Ministral-3-3B-Instruct-2512-4bit

### Fixed
- **Intent threading** — intent parameter now threaded through both global and progressive lookup paths
- **Chunk ID collision** — fixed for short session IDs
- **Consolidation** — fixed producing 0 knowledge nodes for non-code data
- **Timestamp truncation** — preserve full timestamp for free-text date formats
- **Knowledge interleaving** — interleave by relevance instead of always prepending

### Benchmarks
- **LOCOMO J-Score: 73.38%** (Ministral 3B local enrichment) — beats Full-Context upper bound (72.90%), Mem0+Graph (68.44%), Mem0 (66.88%), Zep (65.99%)
- Open-domain 80.14% — best of all systems tested
- Multi-hop 70.21% — best of all systems tested

## [0.5.0] — 2026-03-10

### Added
- **Hybrid RRF search** — reciprocal rank fusion combining FTS5, BM25, and semantic embeddings
- **Intent classification** — routes queries to adjust embedding weight, recency decay, and knowledge boost
- **Knowledge graph** — LLM-powered enrichment and consolidation pipeline
- **Cross-encoder reranking** — ms-marco-MiniLM-L-6-v2 for result re-ranking
- **ONNX Runtime inference** — 6.6x faster T5 enrichment on CPU
- **Configurable model selection** — global and project-level config with env var overrides
- **Result deduplication** — Jaccard-based near-duplicate filtering
- **Confidence-weighted knowledge boost** — higher-confidence nodes rank higher
- **Query result cache** — repeated lookups return cached results
- **Temporal date extraction** — parse date ranges from search queries
- **Source expansion** — knowledge nodes include source_turns for chunk-level provenance
- **Proactive MCP instructions** — server instructions tell Claude to search before answering
- **GitHub Pages site** — landing page at synapt.dev
- **CLA bot** — contributor license agreement enforcement

### Fixed
- **Consolidation model routing** — fixed T5 being used instead of decoder-only
- **Markdown response parser** — handle markdown-wrapped JSON from LLMs
- **Non-project path filtering** — filter irrelevant paths from journal file lists
- **Enrichment prompt** — generalized for non-code sessions

## [0.3.0] — 2026-03-08

Initial public release with core recall functionality:
- Session transcript indexing and search
- BM25 + semantic embedding retrieval
- Journal entries and cross-session reminders
- MCP server with 13 tools
- Timeline and session listing
- Plugin architecture
