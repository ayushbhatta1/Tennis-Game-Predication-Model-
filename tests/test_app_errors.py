import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("torch")
import app  # noqa: E402


def test_api_check_rechecks_after_ttl(monkeypatch):
    results = iter([False, True])
    clock = {"t": 1000.0}
    monkeypatch.setattr(app, "api_available", lambda: next(results))
    monkeypatch.setattr(app.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(app, "_api_live", None)
    monkeypatch.setattr(app, "_api_checked_at", 0.0)
    assert app.is_api_live() is False
    clock["t"] += app.API_CHECK_TTL - 1
    assert app.is_api_live() is False  # still cached
    clock["t"] += 1
    assert app.is_api_live() is True  # failure re-checked after TTL


def test_api_available_logs_failure(monkeypatch, caplog):
    def boom(*a, **k):
        raise app.requests.ConnectionError("down")

    monkeypatch.setattr(app, "API_KEY", "dummy")
    monkeypatch.setattr(app.requests, "get", boom)
    assert app.api_available() is False
    assert "availability check failed" in caplog.text


@pytest.mark.parametrize("period, target", [("all", "run_full_backtest"), ("1week", "run_backtest")])
def test_backtest_error_is_generic_and_logged(monkeypatch, caplog, period, target):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(app, target, boom)
    resp = app.app.test_client().get(f"/api/backtest?period={period}")
    assert resp.status_code == 500
    assert resp.get_json() == {"success": False, "error": "Backtest failed"}
    assert "secret internal detail" in caplog.text


def _boom(exc):
    def raise_(*a, **k):
        raise exc("secret internal detail")
    return raise_


def test_live_error_is_generic_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(app, "is_api_live", lambda: True)
    monkeypatch.setattr(app.requests, "get", _boom(app.requests.ConnectionError))
    resp = app.app.test_client().get("/api/live")
    assert resp.status_code == 502
    assert resp.get_json() == {"success": False, "error": "Live data unavailable"}
    assert "secret internal detail" in caplog.text


def test_mega_parlay_error_is_generic_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(app, "find_todays_parlays", _boom(RuntimeError))
    resp = app.app.test_client().get("/api/mega-parlays")
    assert resp.status_code == 500
    assert resp.get_json() == {"success": False, "error": "Parlay search failed"}
    assert "secret internal detail" in caplog.text


@pytest.mark.parametrize("exc, status, message", [
    (FileNotFoundError, 404, "Props model not available"),
    (RuntimeError, 500, "Props prediction failed"),
])
def test_props_error_is_generic_and_logged(monkeypatch, caplog, exc, status, message):
    monkeypatch.setattr(app, "props_predict_slate", _boom(exc))
    resp = app.app.test_client().post("/api/props-parlay", json={"matches": []})
    assert resp.status_code == status
    assert resp.get_json() == {"success": False, "error": message}
    assert "secret internal detail" in caplog.text
