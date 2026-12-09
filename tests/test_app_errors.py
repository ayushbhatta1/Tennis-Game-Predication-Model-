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


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": self._data}


def _snapshots(monkeypatch, tmp_path):
    for name in ("SNAPSHOT_UPCOMING", "SNAPSHOT_PREDICTIONS", "SNAPSHOT_PARLAYS"):
        monkeypatch.setattr(app, name, str(tmp_path / f"{name}.json"))


def test_live_fetch_saves_all_leagues_and_filters_in_memory(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    seen = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        seen.update(params)
        return _Resp(events)

    monkeypatch.setattr(app, "is_api_live", lambda: True)
    monkeypatch.setattr(app.requests, "get", fake_get)
    got, live = app.fetch_upcoming_events(league="WTA")
    assert live is True
    assert [e["eventID"] for e in got] == ["w"]
    assert "leagueID" not in seen
    with open(app.SNAPSHOT_UPCOMING) as f:
        assert [e["eventID"] for e in app.json.load(f)] == ["a", "w"]


def test_failed_live_fetch_is_offline_and_keeps_snapshot(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    old = [{"eventID": "old", "leagueID": "ATP"}]
    with open(app.SNAPSHOT_UPCOMING, "w") as f:
        app.json.dump(old, f)
    monkeypatch.setattr(app, "is_api_live", lambda: True)
    monkeypatch.setattr(app.requests, "get", _boom(app.requests.ConnectionError))
    got, live = app.fetch_upcoming_events(league="ALL")
    assert live is False
    assert got == old
    with open(app.SNAPSHOT_UPCOMING) as f:
        assert app.json.load(f) == old


def test_predictions_fallback_is_offline_and_not_saved(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    monkeypatch.setattr(app, "fetch_upcoming_events", lambda **k: (events, False))
    monkeypatch.setattr(app, "calculate_prediction",
                        lambda e: {"league": e["leagueID"], "has_odds": False})
    monkeypatch.setattr(app, "nn_predict_event", lambda e: None)
    monkeypatch.setattr(app, "mega_predict_match", None)
    body = app.app.test_client().get("/api/predictions?league=ATP").get_json()
    assert body["offline"] is True
    assert [p["league"] for p in body["predictions"]] == ["ATP"]
    assert not os.path.exists(app.SNAPSHOT_PREDICTIONS)


def test_live_predictions_snapshot_holds_all_leagues(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    calls = {}

    def fake_fetch(**k):
        calls.update(k)
        return events, True

    monkeypatch.setattr(app, "fetch_upcoming_events", fake_fetch)
    monkeypatch.setattr(app, "calculate_prediction",
                        lambda e: {"league": e["leagueID"], "has_odds": False})
    monkeypatch.setattr(app, "nn_predict_event", lambda e: None)
    monkeypatch.setattr(app, "mega_predict_match", None)
    body = app.app.test_client().get("/api/predictions?league=WTA").get_json()
    assert calls["league"] is None
    assert body["offline"] is False
    assert [p["league"] for p in body["predictions"]] == ["WTA"]
    with open(app.SNAPSHOT_PREDICTIONS) as f:
        assert [p["league"] for p in app.json.load(f)["predictions"]] == ["ATP", "WTA"]


def test_api_check_runs_once_under_lock(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "api_available", lambda: calls.append(1) or True)
    monkeypatch.setattr(app, "_api_live", None)
    monkeypatch.setattr(app, "_api_checked_at", 0.0)
    assert app.is_api_live() is True
    assert app.is_api_live() is True
    assert len(calls) == 1
