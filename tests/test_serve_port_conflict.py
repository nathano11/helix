"""A port conflict must end `serve()` with one clear message and exit 75, never a traceback loop."""
from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from qwen_learning import service

ROOT = Path(__file__).resolve().parents[1]


def _hold_port() -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s


# On Windows the second bind fails with WSAEACCES (10013), not EADDRINUSE, so the real-socket
# conflict is only reproducible on POSIX (the Spark); the simulated-errno tests cover Windows.
@pytest.mark.skipif(sys.platform == "win32", reason="Windows port-sharing semantics differ")
def test_serve_on_occupied_port_exits_75_with_one_actionable_line(tmp_path, capsys, monkeypatch):
    notified: list[str] = []
    import qwen_learning.webhooks as webhooks

    monkeypatch.setattr(webhooks, "notify", lambda *a, **k: notified.append(a[0]))
    holder = _hold_port()
    try:
        port = holder.getsockname()[1]
        with pytest.raises(SystemExit) as ei:
            service.serve(str(tmp_path), host="127.0.0.1", port=port)
    finally:
        holder.close()
    assert ei.value.code == 75
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1
    assert f"127.0.0.1:{port}" in err[0] and "already in use" in err[0]
    assert (f"findstr :{port}" in err[0]) if sys.platform == "win32" else (f"sport = :{port}" in err[0])
    assert notified == []  # no false "service_started" announcement on a failed bind


@pytest.mark.parametrize("code", [98, 48, 10048])
def test_simulated_addr_in_use_exits_75_on_any_platform(tmp_path, capsys, monkeypatch, code):
    def boom(*_a, **_k):
        raise OSError(code, "Address already in use")

    monkeypatch.setattr(service, "ThreadingHTTPServer", boom)
    with pytest.raises(SystemExit) as ei:
        service.serve(str(tmp_path), host="127.0.0.1", port=18998)
    assert ei.value.code == 75
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "127.0.0.1:18998" in err[0] and "already in use" in err[0]


def test_other_oserrors_are_reraised_unchanged(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(service, "ThreadingHTTPServer", boom)
    with pytest.raises(OSError) as ei:
        service.serve(str(tmp_path), host="127.0.0.1", port=18999)
    assert ei.value.errno == 13


def test_windows_wsaeaddrinuse_is_recognised():
    assert 10048 in service._ADDR_IN_USE_ERRNOS and 98 in service._ADDR_IN_USE_ERRNOS


def test_helix_unit_backs_off_instead_of_tight_looping():
    unit = (ROOT / "helix.service").read_text(encoding="utf-8")
    assert "Restart=always" in unit and "RestartSec=3" in unit
    assert "RestartSteps=8" in unit and "RestartMaxDelaySec=120" in unit
    # the installer must be the one that ships this exact unit file
    assert 'install_unit "$ROOT/helix.service" helix.service' in (ROOT / "scripts" / "spark_deploy.sh").read_text(encoding="utf-8")
