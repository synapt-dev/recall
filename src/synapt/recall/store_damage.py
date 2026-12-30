"""The lines of the store files that recall's own readers cannot read, named per file for stats and build.

Each file is asked of through its own reader's numbering: the journal through
the journal's reader, a fact file through the fact reader, and so on, so a line
counted here is a line that reader passes over. No line's content is ever said,
only its number: a damaged line may hold anything.
"""

from __future__ import annotations

from pathlib import Path

# Line numbers named in one sentence; past this many, the rest are a count.
SHOWN_NUMBERS = 3

ALL_READ = "store files: all lines read"


def store_files(project_dir: Path | None = None) -> list[tuple[Path, object]]:
    """Each store file there is, with the function that numbers the lines its reader cannot read.

    Every worktree's journal, the facts, those set aside, the corrections, every channel log and
    every cross-org inbox. A folder that cannot be resolved, or that the store-path
    policy refuses, is left out; none is made.
    """
    from synapt.recall import channel, corrections, direct, journal, knowledge
    from synapt.recall.core import project_data_dir

    def rooms_folder() -> Path:
        # Asked of the policy as opening a room asks it, though only read here.
        return channel._guard_store_path("resolve_channels_dir", channel._named_channels_dir(project_dir)[0])

    data_dir = project_data_dir(project_dir)
    files: list[tuple[Path, object]] = []
    journals = sorted((data_dir / "worktrees").glob("*/journal.jsonl"))
    if (data_dir / "journal.jsonl").is_file():
        journals.insert(0, data_dir / "journal.jsonl")  # the layout before worktrees
    files += [(p, journal.damaged_line_numbers) for p in journals]
    facts = knowledge._knowledge_path(project_dir)
    files.append((facts, knowledge.damaged_line_numbers))
    files.append((knowledge.set_aside_path(facts), knowledge.set_aside_damaged_line_numbers))
    files.append((corrections._corrections_path(project_dir), corrections.damaged_line_numbers))
    for folder, numbers in ((rooms_folder, channel.damaged_line_numbers),
                            (lambda: direct._cross_org_root(project_dir), direct.damaged_line_numbers)):
        try:
            found = sorted(folder().glob("*.jsonl"))
        except Exception:
            continue
        files += [(p, numbers) for p in found]
    return files


def damaged_lines(project_dir: Path | None = None) -> list[tuple[Path, list[int] | None]]:
    """Each store file there is, with the numbers of its damaged lines; None for a file that could not be read."""
    found: list[tuple[Path, list[int] | None]] = []
    for path, numbers in store_files(project_dir):
        if not path.is_file():
            continue
        try:
            found.append((path, numbers(path)))
        except Exception:
            found.append((path, None))
    return found


def said_for_index(index_dir: Path) -> list[str]:
    """What stats says of the store whose index is *index_dir*: a sentence per damaged file, else :data:`ALL_READ`.

    Nothing when no store is known for the index (it is not ``<root>/.synapt/recall/index``, or that root resolves to
    another store), or when the count fails: a count must never cost the rest of the stats.
    """
    index_dir = Path(index_dir).resolve()
    data_dir = index_dir.parent
    if index_dir.name != "index" or data_dir.name != "recall" or data_dir.parent.name != ".synapt":
        return []
    root = data_dir.parent.parent
    try:
        from synapt.recall.core import project_data_dir

        if project_data_dir(root).resolve() != data_dir:
            return []
        found = damaged_lines(root)
    except Exception:
        return []
    return damage_sentences(found) or [ALL_READ]


def said_after_build(project_dir: Path) -> list[str]:
    """What a build's closing lines say of its store: a sentence per damaged file, nothing when clean or the count fails."""
    try:
        return damage_sentences(damaged_lines(project_dir))
    except Exception:
        return []


def damage_sentences(found: list[tuple[Path, list[int] | None]]) -> list[str]:
    """One sentence per file with damage or that could not be read; a file is named by the path when two share a name."""
    names = [path.name for path, _ in found]
    said = []
    for path, numbers in found:
        name = path.name if names.count(path.name) == 1 else str(path)
        if numbers is None:
            said.append(f"{name}: can't be read, so its lines were not counted")
        elif numbers:
            said.append(f"{name}: {_count(numbers)}")
    return said


def _count(numbers: list[int]) -> str:
    n = len(numbers)
    if n == 1:
        return f"1 line can't be read (line {numbers[0]}); it is skipped, not deleted"
    shown = [str(x) for x in numbers[:SHOWN_NUMBERS]]
    if n > SHOWN_NUMBERS:
        which = f"{', '.join(shown)} and {n - SHOWN_NUMBERS} more"
    else:
        which = f"{', '.join(shown[:-1])} and {shown[-1]}"
    return f"{n} lines can't be read (lines {which}); they are skipped, not deleted"
