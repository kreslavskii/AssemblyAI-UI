"""Lightweight session library built from folder names and step files.

Session files can be several megabytes because they keep raw provider
responses, so listing sessions does not parse them. The recognised file name
is read from the first bytes of ``session.json`` (``audio_file`` is written near
the top); the folder name provides the date and a fallback title; the
``postprocess`` folder provides the status.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

_FOLDER_RE = re.compile(
    r"^(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<micro>\d{6}))?(?:_(?P<stem>.+))?$"
)
_COPY_RE = re.compile(r"_copy_\d+$")
_AUDIO_FILE_RE = re.compile(rb'"audio_file"\s*:\s*("(?:[^"\\]|\\.)*")')
_HEAD_BYTES = 8192
_MONTHS = (
    "янв.",
    "февр.",
    "мар.",
    "апр.",
    "мая",
    "июня",
    "июля",
    "авг.",
    "сент.",
    "окт.",
    "нояб.",
    "дек.",
)


@dataclass(frozen=True)
class SessionEntry:
    """One saved session as shown in the library.

    Attributes:
        path: Path to ``session.json``.
        title: Human-readable source file name.
        created: Session creation time from the folder name, if present.
        updated: Modification time of ``session.json``.
        edit_steps: Number of saved post-processing edit steps.
        has_artifact: Whether a summary was extracted.
        legacy: Whether the session belongs to the main application.
    """

    path: Path
    title: str
    created: datetime | None
    updated: datetime
    edit_steps: int
    has_artifact: bool
    legacy: bool

    @property
    def group_key(self) -> str:
        """Return the key that groups repeated runs of one source file."""
        return " ".join(self.title.casefold().split())

    @property
    def when(self) -> datetime:
        """Return the moment used for display and sorting."""
        return self.created or self.updated


@dataclass
class SessionGroup:
    """Runs of the same source file, newest first."""

    title: str
    entries: list[SessionEntry] = field(default_factory=list)

    @property
    def latest(self) -> SessionEntry:
        """Return the newest run by its displayed creation time."""
        return max(self.entries, key=lambda entry: entry.when)


def plural(count: int, forms: tuple[str, str, str]) -> str:
    """Return a Russian noun form for a number, e.g. ``2 шага``.

    Args:
        count: The number.
        forms: Forms for 1, 2–4 and 5+ items.

    Returns:
        The number followed by the matching form.
    """
    tail = count % 100
    if 11 <= tail <= 14:
        form = forms[2]
    elif count % 10 == 1:
        form = forms[0]
    elif 2 <= count % 10 <= 4:
        form = forms[1]
    else:
        form = forms[2]
    return f"{count} {form}"


def human_datetime(moment: datetime, now: datetime | None = None) -> str:
    """Format a moment the way people say it: «сегодня, 16:42», «30 окт., 16:42».

    Args:
        moment: Time to format.
        now: Reference time; defaults to the current time.

    Returns:
        Short Russian date and time.
    """
    now = now or datetime.now()
    clock = f"{moment:%H:%M}"
    if moment.date() == now.date():
        return f"сегодня, {clock}"
    if moment.date() == (now - timedelta(days=1)).date():
        return f"вчера, {clock}"
    month = _MONTHS[moment.month - 1]
    if moment.year == now.year:
        return f"{moment.day} {month}, {clock}"
    return f"{moment.day} {month} {moment.year}, {clock}"


def parse_folder_name(name: str) -> tuple[str, datetime | None]:
    """Extract the source title and the creation time from a session folder.

    Args:
        name: Folder name such as ``20260512_234316_интервью_с_гостем``.

    Returns:
        The file stem kept in the folder name, unchanged, and the creation time.
    """
    match = _FOLDER_RE.match(_COPY_RE.sub("", name))
    if not match:
        return name, None
    try:
        created = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S")
    except ValueError:
        created = None
    return match["stem"] or "Без названия", created


def file_name(path: str | None) -> str | None:
    """Return the last component of a Windows or POSIX path."""
    if not path:
        return None
    name = re.split(r"[\\/]", path.strip())[-1].strip()
    return name or None


def recognised_file_name(session_file: Path) -> str | None:
    """Read the recognised file name from the beginning of ``session.json``."""
    try:
        with session_file.open("rb") as handle:
            head = handle.read(_HEAD_BYTES)
    except OSError:
        return None
    match = _AUDIO_FILE_RE.search(head)
    if not match:
        return None
    try:
        value = json.loads(match.group(1).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return file_name(value) if isinstance(value, str) else None


def status_text(entry: SessionEntry) -> str:
    """Describe how far the session was processed."""
    if not entry.edit_steps and not entry.has_artifact:
        return "распознано"
    parts = []
    if entry.edit_steps:
        parts.append("обработка: " + plural(entry.edit_steps, ("шаг", "шага", "шагов")))
    if entry.has_artifact:
        parts.append("реферат")
    return " · ".join(parts)


def session_filters(session_file: Path) -> list[str]:
    """Read the actual applied filters only when a library group is expanded."""
    payload = json.loads(session_file.read_text(encoding="utf-8-sig"))
    filters = []
    precompression = payload.get("precompression") or {}
    if precompression.get("applied"):
        preset = precompression.get("preset")
        filters.append("Предкомпрессия" + (f" {preset}" if preset else ""))
    filters.extend(
        item["task_label"]
        for item in payload.get("history", [])
        if item.get("task_label")
    )
    return filters


def _read_entry(session_file: Path, *, legacy: bool) -> SessionEntry | None:
    try:
        updated = datetime.fromtimestamp(session_file.stat().st_mtime)
    except OSError:
        return None
    folder = session_file.parent
    stem, created = parse_folder_name(folder.name)
    title = recognised_file_name(session_file) or stem
    steps = folder / "postprocess" / "steps"
    step_names = [path.name for path in steps.glob("*.txt")] if steps.is_dir() else []
    artifacts = folder / "postprocess" / "artifacts"
    has_artifact = any("_artifact_" in name for name in step_names) or (
        artifacts.is_dir() and any(artifacts.glob("*.txt"))
    )
    return SessionEntry(
        path=session_file,
        title=title,
        created=created,
        updated=updated,
        edit_steps=sum("_artifact_" not in name for name in step_names),
        has_artifact=has_artifact,
        legacy=legacy,
    )


def scan_sessions(roots: list[tuple[Path, bool]]) -> list[SessionEntry]:
    """List sessions below the given roots, newest displayed date first.

    Args:
        roots: Pairs of a sessions directory and its ``legacy`` flag.

    Returns:
        Session entries without parsing any session file.
    """
    entries: list[SessionEntry] = []
    for root, legacy in roots:
        if not root.is_dir():
            continue
        for session_file in root.glob("*/session.json"):
            entry = _read_entry(session_file, legacy=legacy)
            if entry is not None:
                entries.append(entry)
    entries.sort(key=lambda entry: entry.when, reverse=True)
    return entries


def group_sessions(entries: list[SessionEntry], query: str = "") -> list[SessionGroup]:
    """Group runs of a file on the same day and filter by title.

    Args:
        entries: Entries from :func:`scan_sessions`.
        query: Case-insensitive substring of the title; empty keeps all.

    Returns:
        Groups ordered by their newest displayed date; runs inside a group are ordered
        from newest to oldest.
    """
    needle = " ".join(query.casefold().split())
    groups: dict[tuple[str, str], SessionGroup] = {}
    for entry in entries:
        if needle and needle not in entry.group_key:
            continue
        key = (entry.when.strftime("%Y-%m-%d"), entry.group_key)
        group = groups.setdefault(key, SessionGroup(entry.title))
        group.entries.append(entry)
    for group in groups.values():
        group.entries.sort(key=lambda entry: entry.when, reverse=True)
    return sorted(groups.values(), key=lambda group: group.latest.when, reverse=True)
