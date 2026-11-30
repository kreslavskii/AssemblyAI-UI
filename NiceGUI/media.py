"""Local media handling: native file choice, cache cleanup and playback URLs.

The application runs on the same computer as the browser, so the server can
show the operating system's file dialog and use the original recording in
place.  Only files dropped into the browser, and formats the browser cannot
play, are copied into a local cache outside synced folders; the cache is
cleaned by age and total size.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path

# FastAPI resolves endpoint annotations by name, so they must be module globals.
from fastapi import HTTPException, Request, Response

from src.transcriber import _KNOWN_MEDIA_SUFFIXES

logger = logging.getLogger(__name__)

MEDIA_SUFFIXES = frozenset(_KNOWN_MEDIA_SUFFIXES)
# Formats Chromium-based browsers play directly in an <audio> element.
BROWSER_PLAYABLE_SUFFIXES = frozenset(
    {
        ".aac",
        ".flac",
        ".m4a",
        ".m4b",
        ".m4v",
        ".mp3",
        ".mp4",
        ".oga",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
    }
)
UPLOAD_ACCEPT = "audio/*,video/*," + ",".join(sorted(MEDIA_SUFFIXES))
CACHE_MAX_AGE = timedelta(days=30)
CACHE_MAX_BYTES = 5 * 1024**3
_TRANSCODE_TIMEOUT_SECONDS = 1800
_dialog_lock = threading.Lock()


class MediaError(RuntimeError):
    """A media problem that can be shown to the user as is."""


class NativeDialogUnavailableError(MediaError):
    """The operating system file dialog cannot be shown."""


def media_cache_dir() -> Path:
    """Return the per-user media cache outside the project folder."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "AssemblyAI-NiceGUI" / "media"


def upload_target(cache_dir: Path, client_name: str) -> Path:
    """Return a fresh path for a browser upload, keeping the original name.

    Args:
        cache_dir: Media cache directory.
        client_name: File name reported by the browser.

    Returns:
        Path inside a new unique folder of ``cache_dir / "uploads"``.
    """
    name = client_name.replace("\\", "/").rsplit("/", 1)[-1].strip() or "audio"
    folder = cache_dir / "uploads" / secrets.token_hex(8)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def remove_upload(path: str | Path | None, cache_dir: Path) -> None:
    """Delete an uploaded copy together with its unique folder.

    Args:
        path: File returned by :func:`upload_target`; other paths are ignored.
        cache_dir: Media cache directory.
    """
    if not path:
        return
    folder = Path(path).resolve().parent
    uploads = (cache_dir / "uploads").resolve()
    if folder.parent == uploads:
        shutil.rmtree(folder, ignore_errors=True)


def is_cached(path: str | Path | None, cache_dir: Path) -> bool:
    """Return whether a path lies inside the media cache."""
    if not path:
        return False
    return Path(path).resolve().is_relative_to(cache_dir.resolve())


def _entries(cache_dir: Path) -> list[Path]:
    entries: list[Path] = []
    for group in ("uploads", "playback"):
        folder = cache_dir / group
        if folder.is_dir():
            entries.extend(folder.iterdir())
    return entries


def _entry_stats(entry: Path) -> tuple[float, int]:
    files = [entry] if entry.is_file() else [p for p in entry.rglob("*") if p.is_file()]
    if not files:
        return entry.stat().st_mtime, 0
    stats = [file.stat() for file in files]
    return max(s.st_mtime for s in stats), sum(s.st_size for s in stats)


def cleanup_cache(
    cache_dir: Path,
    *,
    keep: Iterable[str | Path] = (),
    now: datetime | None = None,
    max_age: timedelta = CACHE_MAX_AGE,
    max_bytes: int = CACHE_MAX_BYTES,
) -> list[Path]:
    """Remove cached media unused for too long or beyond the size limit.

    Args:
        cache_dir: Media cache directory.
        keep: Files that must stay, e.g. media of open sessions.
        now: Reference time; defaults to the current time.
        max_age: Entries not modified for longer are removed.
        max_bytes: Oldest entries are removed until the cache fits.

    Returns:
        Removed entries.
    """
    now = now or datetime.now()
    protected = {Path(path).resolve() for path in keep}
    candidates = []
    for entry in _entries(cache_dir):
        resolved = entry.resolve()
        if any(p == resolved or p.is_relative_to(resolved) for p in protected):
            continue
        modified, size = _entry_stats(entry)
        candidates.append((modified, size, entry))
    candidates.sort(key=lambda item: item[0])
    total = sum(size for _modified, size, _entry in candidates)
    removed: list[Path] = []
    for modified, size, entry in candidates:
        too_old = now - datetime.fromtimestamp(modified) > max_age
        if not too_old and total <= max_bytes:
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
        total -= size
        removed.append(entry)
    return removed


def touch(path: str | Path) -> None:
    """Mark a cached file as recently used so that cleanup keeps it."""
    try:
        os.utime(path)
    except OSError:
        logger.debug("Could not update media timestamp", exc_info=True)


def needs_transcode(path: str | Path) -> bool:
    """Return whether the browser needs a converted copy of the recording."""
    return Path(path).suffix.lower() not in BROWSER_PLAYABLE_SUFFIXES


def playable_path(path: str | Path, cache_dir: Path, *, force: bool = False) -> Path:
    """Return a file the browser can play, converting it once if necessary.

    Args:
        path: Original or cached recording.
        cache_dir: Media cache directory for converted copies.
        force: Convert even a usually playable format, e.g. after the browser
            reported a decoding error.

    Returns:
        ``path`` itself, or a cached AAC copy.

    Raises:
        MediaError: If the recording is missing or FFmpeg cannot convert it.
    """
    source = Path(path)
    if not source.is_file():
        raise MediaError("Файл записи не найден.")
    if not force and not needs_transcode(source):
        return source
    stat = source.stat()
    digest = hashlib.sha256(
        f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    ).hexdigest()[:24]
    target = cache_dir / "playback" / f"{digest}.m4a"
    if target.is_file():
        touch(target)
        return target
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MediaError("Для прослушивания этого формата нужен FFmpeg.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Different tabs and app instances may convert the same recording at once.
    # Close our handle before FFmpeg opens the file on Windows.
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f"{digest}.", suffix=".partial.m4a", delete=False
    ) as temporary:
        partial = Path(temporary.name)
    command = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            timeout=_TRANSCODE_TIMEOUT_SECONDS,
        )
        try:
            # Publish the completed file without replacing another worker's copy,
            # which may already be open in the browser. Both paths are on one disk.
            os.link(partial, target)
        except FileExistsError:
            if not target.is_file():
                raise
    except (OSError, subprocess.SubprocessError) as exc:
        logger.exception("Could not prepare playback copy for %s", source.name)
        raise MediaError("Не удалось подготовить запись для прослушивания.") from exc
    finally:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove temporary playback file %s", partial)
    touch(target)
    return target


def _filetypes() -> list[tuple[str, str]]:
    patterns = " ".join(f"*{suffix}" for suffix in sorted(MEDIA_SUFFIXES))
    return [("Аудио и видео", patterns), ("Все файлы", "*.*")]


def ask_open_media_file(initial_dir: str | None = None) -> str | None:
    """Show the operating system dialog for choosing a recording.

    The call blocks until the dialog closes, so run it in a worker thread.

    Args:
        initial_dir: Folder to open first.

    Returns:
        The chosen path, or ``None`` if the dialog was cancelled.

    Raises:
        MediaError: If another file dialog is already open.
        NativeDialogUnavailableError: If the dialog cannot be shown at all.
    """
    if not _dialog_lock.acquire(blocking=False):
        raise MediaError("Окно выбора файла уже открыто.")
    try:
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
        except Exception as exc:  # tkinter missing or no desktop session
            raise NativeDialogUnavailableError(
                "Системное окно выбора файла недоступно."
            ) from exc
        try:
            root.withdraw()
            root.attributes("-topmost", True)
            root.update_idletasks()
            chosen = filedialog.askopenfilename(
                parent=root,
                title="Выберите запись",
                initialdir=initial_dir or None,
                filetypes=_filetypes(),
            )
        finally:
            root.destroy()
    finally:
        _dialog_lock.release()
    return str(Path(chosen)) if chosen else None


class PlaybackRegistry:
    """Unguessable URLs for the recordings of open sessions."""

    prefix = "/_playback"

    def __init__(self) -> None:
        self._paths: dict[str, Path] = {}
        self._lock = threading.Lock()

    def register(self, path: Path) -> str:
        """Expose one file and return its URL path."""
        token = secrets.token_urlsafe(18)
        with self._lock:
            self._paths[token] = path
        return f"{self.prefix}/{token}/{urllib.parse.quote(path.name)}"

    def resolve(self, token: str) -> Path | None:
        """Return the registered file for a token."""
        with self._lock:
            return self._paths.get(token)


PLAYBACK = PlaybackRegistry()
_route_installed = False


def install_playback_route() -> None:
    """Serve registered recordings with range requests for seeking."""
    global _route_installed
    if _route_installed:
        return
    from nicegui import app
    from nicegui.app.range_response import get_range_response

    @app.get(PlaybackRegistry.prefix + "/{token}/{name}", include_in_schema=False)
    def playback(request: Request, token: str, name: str) -> Response:
        """Stream one registered recording; ``name`` only labels the URL."""
        del name
        path = PLAYBACK.resolve(token)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Not Found")
        return get_range_response(path, request, chunk_size=64 * 1024)

    _route_installed = True
