"""A double-click always opens the current code, never a stale instance."""

from __future__ import annotations

import json
import os
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from NiceGUI import app, instance


def test_port_check_detects_a_listening_socket() -> None:
    """A listening loopback port is busy; the same port is free after closing."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert instance.port_in_use(port)
        assert instance.free_port(port) != port
    assert not instance.port_in_use(port)


def test_build_id_changes_when_the_code_changes(tmp_path: Path) -> None:
    """Editing a source file makes a running instance outdated."""
    source = tmp_path / "module.py"
    source.write_text("a = 1\n", encoding="utf-8")
    before = instance.build_id([source])

    assert instance.build_id([source]) == before
    source.write_text("a = 22\n", encoding="utf-8")
    assert instance.build_id([source]) != before


class _FakeInstance(BaseHTTPRequestHandler):
    """Answers like a running build of the application."""

    build = "old-build"
    token = "secret"
    shutdowns: ClassVar[list[str]] = []

    def do_GET(self) -> None:
        """Report the build, or plain HTML like an unrelated page."""
        if self.path != instance.BUILD_PATH:
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"app": instance.APP_NAME, "build": self.build}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        """Accept a shutdown only with the right token."""
        offered = self.headers.get(instance.TOKEN_HEADER, "")
        self.shutdowns.append(offered)
        self.send_response(200 if offered == self.token else 403)
        self.end_headers()

    def log_message(self, *_args: object) -> None:
        """Keep test output quiet."""


@pytest.fixture
def fake_instance() -> Iterator[int]:
    """Run a fake instance on a free loopback port."""
    _FakeInstance.shutdowns = []
    server = HTTPServer(("127.0.0.1", 0), _FakeInstance)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def test_running_build_and_token_shutdown(fake_instance: int, tmp_path: Path) -> None:
    """The build is read over HTTP; shutdown needs the locally stored token."""
    port = fake_instance

    assert instance.running_build(port) == "old-build"
    assert not instance.request_shutdown(tmp_path, port)
    instance.instance_file(tmp_path, port).write_text(
        json.dumps({"pid": 1, "build": "old-build", "token": "wrong"}), encoding="utf-8"
    )
    assert not instance.request_shutdown(tmp_path, port)
    instance.instance_file(tmp_path, port).write_text(
        json.dumps({"pid": 1, "build": "old-build", "token": "secret"}),
        encoding="utf-8",
    )
    assert instance.request_shutdown(tmp_path, port)
    assert _FakeInstance.shutdowns == ["wrong", "secret"]


def test_unrelated_program_has_no_build(tmp_path: Path) -> None:
    """A port without the build endpoint is not treated as this application."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert instance.running_build(port, timeout=0.3) is None


def test_instance_file_belongs_to_its_process(tmp_path: Path) -> None:
    """Only the process that created the token file removes it."""
    token = instance.register_instance(tmp_path, 7861, "build")
    path = instance.instance_file(tmp_path, 7861)
    stored = json.loads(path.read_text(encoding="utf-8"))

    assert stored == {"pid": os.getpid(), "build": "build", "token": token}
    path.write_text(json.dumps({"pid": -1, "token": "x"}), encoding="utf-8")
    instance.unregister_instance(tmp_path, 7861)
    assert path.exists()
    instance.register_instance(tmp_path, 7861, "build")
    instance.unregister_instance(tmp_path, 7861)
    assert not path.exists()


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Run ``main()`` with the server start and the browser recorded."""
    started: list[int] = []
    opened: list[str] = []
    monkeypatch.setattr(app, "_configure_runtime", lambda: None)
    monkeypatch.setattr(app, "_RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(app.webbrowser, "open", opened.append)
    monkeypatch.setattr(app, "_install_instance_routes", lambda _build, _token: None)
    monkeypatch.setattr(app.media, "install_playback_route", lambda: None)
    monkeypatch.setattr(app.nicegui_app, "on_shutdown", lambda _handler: None)
    monkeypatch.setattr(
        app.ui, "run", lambda **options: started.append(options["port"])
    )
    monkeypatch.setattr(app.instance, "build_id", lambda _files: "current")

    def start(*extra: str) -> tuple[list[int], list[str]]:
        monkeypatch.setattr(app.sys, "argv", ["NiceGUI", "--port", "7861", *extra])
        app.main()
        return started, opened

    return start


def test_free_port_starts_normally(launch, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without another instance the requested port is used."""
    monkeypatch.setattr(app.instance, "port_in_use", lambda _port: False)

    started, opened = launch()

    assert started == [7861]
    assert opened == []


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_server_loop_is_configured_directly(launch, monkeypatch, platform):
    """Uvicorn chooses its loop factory independently of asyncio's policy."""
    from uvicorn import Config

    options = {}
    monkeypatch.setattr(app.sys, "platform", platform)
    monkeypatch.setattr(app.instance, "port_in_use", lambda _port: False)
    monkeypatch.setattr(app.ui, "run", lambda **kwargs: options.update(kwargs))
    launch("--no-browser")
    if platform == "win32":
        factory = Config("unused", loop=options["loop"]).get_loop_factory()
        assert factory is app.asyncio.SelectorEventLoop
    else:
        assert options["loop"] == "auto"


def test_same_build_is_opened_instead_of_starting_twice(
    launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second double-click opens the running current version."""
    monkeypatch.setattr(app.instance, "port_in_use", lambda _port: True)
    monkeypatch.setattr(app.instance, "running_build", lambda _port: "current")

    started, opened = launch()

    assert started == []
    assert opened == ["http://127.0.0.1:7861"]


def test_outdated_build_is_stopped_and_replaced(
    launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older build of this application gives way to the current one."""
    busy = {7861}
    monkeypatch.setattr(app.instance, "port_in_use", lambda port: port in busy)
    monkeypatch.setattr(app.instance, "running_build", lambda _port: "previous")

    def stop(_run_dir: Path, port: int) -> bool:
        busy.discard(port)
        return True

    monkeypatch.setattr(app.instance, "request_shutdown", stop)

    started, opened = launch("--no-browser")

    assert started == [7861]
    assert opened == []


def test_unknown_owner_keeps_its_port_and_is_named(
    launch,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stale old version is not opened; the current one starts elsewhere."""
    monkeypatch.setattr(app.instance, "port_in_use", lambda port: port == 7861)
    monkeypatch.setattr(app.instance, "running_build", lambda _port: None)
    monkeypatch.setattr(app.instance, "listening_pid", lambda _port: 72208)
    monkeypatch.setattr(app.instance, "free_port", lambda start: start)

    with caplog.at_level("WARNING"):
        started, opened = launch()

    assert started == [7862]
    assert opened == []
    assert "Порт 7861 занят" in caplog.text
    assert "PID 72208" in caplog.text
    assert "http://127.0.0.1:7862" in caplog.text
