import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("torch")
import app  # noqa: E402

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"


@pytest.fixture
def client():
    return app.app.test_client()


def _offline(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "is_api_live", lambda: False)
    for name in ("SNAPSHOT_UPCOMING", "SNAPSHOT_PREDICTIONS", "SNAPSHOT_PARLAYS"):
        monkeypatch.setattr(app, name, str(tmp_path / f"{name}.json"))
    monkeypatch.setattr(app, "_events_cache", {"at": None, "events": None})
    monkeypatch.setattr(app, "_predictions_cache", {"key": None, "result": None})


def _assert_security_headers(resp):
    csp = resp.headers["Content-Security-Policy"]
    for directive in ("default-src 'self'", "script-src 'self'", "frame-ancestors 'none'",
                      "connect-src 'self'", "base-uri 'self'", "form-action 'self'"):
        assert directive in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert resp.headers["X-Frame-Options"] == "DENY"


@pytest.mark.parametrize("path", ["/", "/backtest", "/parlays", "/research"])
def test_pages_have_security_headers(client, path):
    resp = client.get(path)
    assert resp.status_code == 200
    _assert_security_headers(resp)


def test_api_has_security_headers(client, monkeypatch, tmp_path):
    _offline(monkeypatch, tmp_path)
    _assert_security_headers(client.get("/api/predictions"))
    _assert_security_headers(client.get("/api/nope"))


class _ScriptScan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.problems = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name in attrs:
            if re.fullmatch(r"on[a-z]+", name):
                self.problems.append(f"{tag} {name}=")
        if tag == "script":
            self._in_script = True
            if not attrs.get("src") and attrs.get("type") != "application/json":
                self.problems.append("inline <script>")

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False


@pytest.mark.parametrize("template", sorted(TEMPLATES.glob("*.html")), ids=lambda p: p.name)
def test_no_inline_scripts_or_handlers(template):
    text = template.read_text()
    scan = _ScriptScan()
    scan.feed(text)
    assert scan.problems == []
    assert not re.search(r"\son[a-z]+\s*=", text)


def test_static_js_has_no_inline_handlers():
    for js in (TEMPLATES.parent / "static").glob("*.js"):
        assert not re.search(r"\son[a-z]+=\"", js.read_text()), js.name


@pytest.mark.parametrize("path", ["/api/predictions", "/api/parlays"])
def test_offline_without_snapshot_is_503(client, monkeypatch, tmp_path, path):
    _offline(monkeypatch, tmp_path)
    resp = client.get(path)
    assert resp.status_code == 503
    assert resp.get_json()["error"] == app.NO_DATA_MESSAGE


def test_mega_parlays_no_data_is_503(client, monkeypatch):
    monkeypatch.setattr(app, "find_todays_parlays", lambda **k: None)
    resp = client.get("/api/mega-parlays")
    assert resp.status_code == 503
    assert resp.get_json() == {"success": False, "error": "No data available"}


def test_backtest_bad_period_is_400(client, monkeypatch):
    monkeypatch.setattr(app, "run_backtest", lambda *a, **k: pytest.fail("should not run"))
    resp = client.get("/api/backtest?period=10years")
    assert resp.status_code == 400
    err = resp.get_json()["error"]
    for p in ("all", *app.BACKTEST_PERIODS):
        assert p in err


@pytest.mark.parametrize("period, target", [("all", "run_full_backtest"), ("1week", "run_backtest")])
def test_backtest_empty_result(client, monkeypatch, period, target):
    monkeypatch.setattr(app, target, lambda *a, **k: {"summary": {"total_matches": 0, "accuracy": 0}})
    resp = client.get(f"/api/backtest?period={period}")
    assert resp.status_code == 200
    assert resp.get_json() == {"success": True, "empty": True,
                               "message": "No completed matches to test yet"}


def test_backtest_ui_handles_empty():
    js = (TEMPLATES.parent / "static" / "backtest.js").read_text()
    assert "data.empty" in js


def test_api_404_is_json(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert resp.is_json and resp.get_json()["success"] is False


def test_api_405_is_json(client):
    resp = client.post("/api/predictions")
    assert resp.status_code == 405
    assert resp.is_json and resp.get_json()["success"] is False
    assert "GET" in resp.headers["Allow"]


def test_page_404_stays_html(client):
    resp = client.get("/no-such-page")
    assert resp.status_code == 404
    assert not resp.is_json


def test_props_parlay_requires_json(client, monkeypatch):
    monkeypatch.setattr(app, "props_predict_slate", lambda m: pytest.fail("should not run"))
    resp = client.post("/api/props-parlay", data='{"matches": []}', content_type="text/plain")
    assert resp.status_code == 415


@pytest.mark.parametrize("body", [
    [], {"matches": "x"}, {"matches": {"a": 1}}, {"other": []}, {"matches": [1, 2]},
])
def test_props_parlay_validates_types(client, monkeypatch, body):
    monkeypatch.setattr(app, "props_predict_slate", lambda m: pytest.fail("should not run"))
    resp = client.post("/api/props-parlay", json=body)
    assert resp.status_code == 400


def test_props_parlay_accepts_list_of_objects(client, monkeypatch):
    monkeypatch.setattr(app, "props_predict_slate", lambda m: {"count": len(m)})
    resp = client.post("/api/props-parlay", json={"matches": [{"player": "A"}]})
    assert resp.status_code == 200
    assert resp.get_json() == {"success": True, "count": 1}
