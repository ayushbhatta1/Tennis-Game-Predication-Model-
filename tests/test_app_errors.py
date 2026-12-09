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
    monkeypatch.setattr(app, "_events_cache", {"at": None, "events": None})
    monkeypatch.setattr(app, "_predictions_cache", {"key": None, "result": None})
    monkeypatch.setattr(app, "_parlay_snapshot", {"key": None})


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
    monkeypatch.setattr(app, "_all_events", lambda: (events, False, ("snapshot", 1.0)))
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
    monkeypatch.setattr(app, "_all_events", lambda: (events, True, ("live", 1.0)))
    monkeypatch.setattr(app, "calculate_prediction",
                        lambda e: {"league": e["leagueID"], "has_odds": False})
    monkeypatch.setattr(app, "nn_predict_event", lambda e: None)
    monkeypatch.setattr(app, "mega_predict_match", None)
    body = app.app.test_client().get("/api/predictions?league=WTA").get_json()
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


def _live_upstream(monkeypatch, events):
    calls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        calls.append(params)
        return _Resp(events)

    monkeypatch.setattr(app, "is_api_live", lambda: True)
    monkeypatch.setattr(app.requests, "get", fake_get)
    monkeypatch.setattr(app, "calculate_prediction",
                        lambda e: {"league": e["leagueID"], "has_odds": False})
    monkeypatch.setattr(app, "nn_predict_event", lambda e: None)
    monkeypatch.setattr(app, "mega_predict_match", None)
    return calls


def test_requests_within_ttl_share_one_upstream_call(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    calls = _live_upstream(monkeypatch, events)
    clock = {"t": 1000.0}
    monkeypatch.setattr(app.time, "monotonic", lambda: clock["t"])
    client = app.app.test_client()
    assert client.get("/api/predictions?league=ATP").get_json()["offline"] is False
    clock["t"] += app.EVENTS_TTL - 1
    assert client.get("/api/parlays?league=WTA").get_json()["offline"] is False
    assert len(calls) == 1
    clock["t"] += 1
    client.get("/api/predictions")
    assert len(calls) == 2  # refetched after the TTL


def test_league_clicks_reuse_cached_predictions(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    _live_upstream(monkeypatch, events)
    runs = []
    monkeypatch.setattr(app, "nn_predict_event", lambda e: runs.append(e["eventID"]))
    client = app.app.test_client()
    atp = client.get("/api/predictions?league=ATP").get_json()
    wta = client.get("/api/predictions?league=WTA").get_json()
    assert [p["league"] for p in atp["predictions"]] == ["ATP"]
    assert [p["league"] for p in wta["predictions"]] == ["WTA"]
    assert runs == ["a", "w"]


def test_parlay_snapshot_is_all_leagues_and_rebuilt_on_read(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    preds = [{"league": "ATP", "has_odds": True}, {"league": "WTA", "has_odds": True}]
    with open(app.SNAPSHOT_PARLAYS, "w") as f:
        app.json.dump({"predictions": preds}, f)
    monkeypatch.setattr(app, "_all_events", lambda: ([], False, None))
    seen = {}

    def fake_parlays(picks, max_legs, bankroll, top_n):
        seen.update(picks=picks, bankroll=bankroll)
        return {"bankroll": bankroll, "top_parlays": []}

    monkeypatch.setattr(app, "find_best_parlays", fake_parlays)
    body = app.app.test_client().get("/api/parlays?league=WTA&bankroll=500").get_json()
    assert body["offline"] is True
    assert body["bankroll"] == 500
    assert seen["picks"] == [preds[1]]


def test_live_parlays_snapshot_holds_all_leagues(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    events = [{"eventID": "a", "leagueID": "ATP"}, {"eventID": "w", "leagueID": "WTA"}]
    _live_upstream(monkeypatch, events)
    monkeypatch.setattr(app, "calculate_prediction",
                        lambda e: {"league": e["leagueID"], "has_odds": True})
    monkeypatch.setattr(app, "find_best_parlays", lambda picks, **k: {"n": len(picks)})
    body = app.app.test_client().get("/api/parlays?league=ATP").get_json()
    assert body["n"] == 1
    with open(app.SNAPSHOT_PARLAYS) as f:
        assert [p["league"] for p in app.json.load(f)["predictions"]] == ["ATP", "WTA"]


def test_atomic_write_leaves_no_temp_file(tmp_path):
    path = tmp_path / "snap.json"
    app._write_json_atomic(str(path), {"a": 1})
    app._write_json_atomic(str(path), {"a": 2})
    assert app.json.loads(path.read_text()) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["snap.json"]


def test_live_empty_fetch_is_live_and_not_saved(monkeypatch, tmp_path):
    _snapshots(monkeypatch, tmp_path)
    old = {"predictions": [{"league": "ATP", "has_odds": True}]}
    for path in (app.SNAPSHOT_PREDICTIONS, app.SNAPSHOT_PARLAYS):
        with open(path, "w") as f:
            app.json.dump(old, f)
    monkeypatch.setattr(app, "is_api_live", lambda: True)
    monkeypatch.setattr(app.requests, "get", lambda *a, **k: _Resp([]))
    client = app.app.test_client()
    preds = client.get("/api/predictions").get_json()
    assert preds["offline"] is False and preds["predictions"] == []
    parlays = client.get("/api/parlays").get_json()
    assert parlays["offline"] is False and parlays["top_parlays"] == []
    for path in (app.SNAPSHOT_PREDICTIONS, app.SNAPSHOT_PARLAYS):
        with open(path) as f:
            assert app.json.load(f) == old
