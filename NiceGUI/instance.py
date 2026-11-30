"""Single-instance handling for the local server.

A double-click on ``run.bat`` must always open the current code.  A running
instance answers with a build fingerprint: the same build is simply opened in
the browser, an older build of this application is stopped through a token
known only to local processes, and anything else keeps its port while the new
instance starts on the next free one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

APP_NAME = "assemblyai-nicegui-trial"
BUILD_PATH = "/_trial/build"
SHUTDOWN_PATH = "/_trial/shutdown"
TOKEN_HEADER = "X-Trial-Token"
_NETSTAT_LINE = re.compile(
    r"^\s*TCP\s+(?:127\.0\.0\.1|0\.0\.0\.0|\[::1?\]):(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$"
)


def build_id(files: Iterable[Path]) -> str:
    """Fingerprint the code by file names, sizes and modification times.

    Args:
        files: Source files that make up the running application.

    Returns:
        A short hexadecimal fingerprint.
    """
    digest = hashlib.sha256()
    for path in sorted(files):
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(f"{path.as_posix()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:16]


def port_in_use(port: int) -> bool:
    """Return whether something already listens on the loopback port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def free_port(start: int, attempts: int = 20) -> int:
    """Return the first loopback port from ``start`` that can be bound.

    Raises:
        OSError: If no port in the range is free.
    """
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise OSError(f"Нет свободного порта в диапазоне {start}–{start + attempts - 1}.")


def listening_pid(port: int) -> int | None:
    """Return the process listening on a port, if the system can tell (Windows)."""
    if sys.platform != "win32":
        return None
    try:
        output = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in output.splitlines():
        match = _NETSTAT_LINE.match(line)
        if match and int(match.group(1)) == port:
            return int(match.group(2))
    return None


def running_build(port: int, timeout: float = 1.5) -> str | None:
    """Return the build of this application running on the port, if any.

    Older versions and other programs return ``None``.
    """
    url = f"http://127.0.0.1:{port}{BUILD_PATH}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    if not isinstance(payload, dict) or payload.get("app") != APP_NAME:
        return None
    build = payload.get("build")
    return build if isinstance(build, str) else None


def instance_file(run_dir: Path, port: int) -> Path:
    """Return the file holding the shutdown token of the instance on a port."""
    return run_dir / f"instance-{port}.json"


def register_instance(run_dir: Path, port: int, build: str) -> str:
    """Create a shutdown token for this process and store it locally.

    Returns:
        The token expected by the shutdown endpoint.
    """
    token = secrets.token_urlsafe(24)
    run_dir.mkdir(parents=True, exist_ok=True)
    instance_file(run_dir, port).write_text(
        json.dumps({"pid": os.getpid(), "build": build, "token": token}),
        encoding="utf-8",
    )
    return token


def unregister_instance(run_dir: Path, port: int) -> None:
    """Remove this process's token file if it still belongs to this process."""
    path = instance_file(run_dir, port)
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        return


def request_shutdown(run_dir: Path, port: int, timeout: float = 2.0) -> bool:
    """Ask an older build of this application on the port to stop.

    Returns:
        Whether the request was accepted.
    """
    try:
        token = json.loads(instance_file(run_dir, port).read_text(encoding="utf-8"))[
            "token"
        ]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{SHUTDOWN_PATH}",
        method="POST",
        headers={TOKEN_HEADER: str(token)},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def wait_until_free(port: int, timeout: float = 10.0) -> bool:
    """Wait until nothing listens on the port; return whether it became free."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_in_use(port):
            return True
        time.sleep(0.2)
    return not port_in_use(port)
