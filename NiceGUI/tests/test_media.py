"""Local media cache, playback copies and the native dialog guard."""

from __future__ import annotations

import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from NiceGUI import media


def test_upload_keeps_name_in_unique_folder_and_removal_stays_in_cache(
    tmp_path: Path,
) -> None:
    """Dropped files keep their names; only cache folders can be removed."""
    cache = tmp_path / "cache"
    first = media.upload_target(cache, r"C:\fakepath\Интервью.m4a")
    second = media.upload_target(cache, "Интервью.m4a")
    first.write_bytes(b"a")
    outside = tmp_path / "outside" / "own.wav"
    outside.parent.mkdir()
    outside.write_bytes(b"b")

    assert first.name == second.name == "Интервью.m4a"
    assert first.parent != second.parent
    assert media.is_cached(first, cache)
    media.remove_upload(first, cache)
    media.remove_upload(outside, cache)
    assert not first.parent.exists()
    assert outside.exists()


def _entry(folder: Path, name: str, size: int, age_days: float, now: datetime) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = (now - timedelta(days=age_days)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


def test_cleanup_removes_old_and_oversized_entries_but_keeps_protected(
    tmp_path: Path,
) -> None:
    """Old copies go first; linked recordings are never removed."""
    now = datetime(2026, 11, 3, 12, 0)
    cache = tmp_path / "cache"
    old = _entry(cache / "playback", "old.m4a", 10, 45, now)
    kept_old = _entry(cache / "uploads" / "keep", "rec.wav", 10, 60, now)
    middle = _entry(cache / "uploads" / "mid", "rec.wav", 60, 5, now)
    fresh = _entry(cache / "playback", "fresh.m4a", 60, 1, now)

    removed = media.cleanup_cache(cache, keep=[kept_old], now=now, max_bytes=100)

    assert set(removed) == {old, middle.parent}
    assert kept_old.exists()
    assert fresh.exists()


def test_playable_formats_are_used_in_place(tmp_path: Path) -> None:
    """Browser-friendly recordings are played without any copy."""
    source = tmp_path / "rec.mp3"
    source.write_bytes(b"mp3")

    assert media.playable_path(source, tmp_path / "cache") == source
    with pytest.raises(media.MediaError, match="не найден"):
        media.playable_path(tmp_path / "missing.mp3", tmp_path / "cache")


def test_other_formats_are_converted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A WMA recording gets one cached AAC copy, reused afterwards."""
    source = tmp_path / "rec.wma"
    source.write_bytes(b"wma")
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        Path(command[-1]).write_bytes(b"aac")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", fake_run)

    first = media.playable_path(source, tmp_path / "cache")
    second = media.playable_path(source, tmp_path / "cache")

    assert first == second
    assert first.suffix == ".m4a"
    assert first.read_bytes() == b"aac"
    assert len(calls) == 1


def test_conversion_without_ffmpeg_is_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing FFmpeg is reported in words, not as a crash."""
    source = tmp_path / "rec.amr"
    source.write_bytes(b"amr")
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)

    with pytest.raises(media.MediaError, match="FFmpeg"):
        media.playable_path(source, tmp_path / "cache")


def test_simultaneous_conversions_use_separate_files(tmp_path, monkeypatch):
    """Parallel workers publish one complete copy without touching each other's work."""
    source = tmp_path / "rec.wma"
    source.write_bytes(b"wma")
    barrier = threading.Barrier(2)
    outputs = []

    def convert(command, **_kwargs):
        output = Path(command[-1])
        outputs.append(output)
        output.write_bytes(output.name.encode())
        barrier.wait(timeout=5)

    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", convert)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(media.playable_path, source, tmp_path / "cache")
            for _ in range(2)
        ]
        paths = [job.result(timeout=10) for job in jobs]
    assert paths[0] == paths[1]
    assert len(set(outputs)) == 2
    assert paths[0].read_bytes() in [path.name.encode() for path in outputs]
    assert not any(path.exists() for path in outputs)
    assert list(paths[0].parent.iterdir()) == [paths[0]]


def test_another_worker_can_publish_a_copy_while_conversion_runs(tmp_path, monkeypatch):
    """An already opened winning copy must not be replaced on Windows."""
    source = tmp_path / "rec.wma"
    source.write_bytes(b"wma")
    opened = []
    targets = []

    def convert(command, **_kwargs):
        output = Path(command[-1])
        output.write_bytes(b"second conversion")
        target = output.parent / (output.name.split(".")[0] + ".m4a")
        target.write_bytes(b"first conversion")
        targets.append(target)
        opened.append(target.open("rb"))

    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", convert)
    try:
        path = media.playable_path(source, tmp_path / "cache")
        assert path == targets[0]
        assert opened[0].read() == b"first conversion"
        assert path.read_bytes() == b"first conversion"
        assert list(path.parent.iterdir()) == [path]
    finally:
        for handle in opened:
            handle.close()


@pytest.mark.parametrize("stage", ["convert", "publish"])
def test_failed_conversion_cleans_only_its_own_temporary_file(
    tmp_path, monkeypatch, stage
):
    """FFmpeg and publication errors remain understandable and do not leak partials."""
    source = tmp_path / "rec.wma"
    source.write_bytes(b"wma")
    cache = tmp_path / "cache"
    other = cache / "playback" / "another.partial.m4a"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"another worker")

    def convert(command, **_kwargs):
        Path(command[-1]).write_bytes(b"unfinished")
        if stage == "convert":
            raise subprocess.CalledProcessError(1, command)

    def blocked(*_args):
        raise PermissionError("Sharing violation")

    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(media.subprocess, "run", convert)
    if stage == "publish":
        monkeypatch.setattr(media.os, "link", blocked)
    with pytest.raises(media.MediaError, match="подготовить запись"):
        media.playable_path(source, cache)
    assert list(other.parent.iterdir()) == [other]
    assert other.read_bytes() == b"another worker"


def test_second_dialog_is_refused_while_one_is_open() -> None:
    """Only one system file dialog can be open at a time."""
    assert media._dialog_lock.acquire(blocking=False)
    try:
        with pytest.raises(media.MediaError, match="уже открыто"):
            media.ask_open_media_file()
    finally:
        media._dialog_lock.release()


def test_playback_registry_uses_unguessable_tokens(tmp_path: Path) -> None:
    """Only registered recordings are reachable."""
    registry = media.PlaybackRegistry()
    path = tmp_path / "Интервью.wav"

    url = registry.register(path)
    token = url.split("/")[2]

    assert url.startswith("/_playback/")
    assert registry.resolve(token) == path
    assert registry.resolve("guess") is None
    assert registry.register(path) != url
