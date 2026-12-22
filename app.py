"""
Tennis Match Prediction Tool
Flask app with offline fallback — works with or without API key.
"""

import json
import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone

import requests
from dateutil.relativedelta import relativedelta
from flask import Flask, jsonify, render_template
from flask import request as req

from backtester import run_backtest, run_full_backtest
from config import LOG_LEVEL, SPORTSGAMEODDS_API_KEY
from nn_predict import nn_predict_event
from parlay import find_best_parlays
from predictor import calculate_prediction, extract_odds_data, find_value_bets

# Import mega predict (with fallback if not yet trained)
try:
    from mega_predict import is_available as mega_available
    from mega_predict import predict_match as mega_predict_match
except ImportError:
    mega_predict_match = None
    def mega_available():
        return False

# Import mega parlay
try:
    from mega_parlay import backtest_parlays, find_todays_parlays
except ImportError:
    find_todays_parlays = None
    backtest_parlays = None

# Import props predictor
try:
    from props_predictor import predict_slate as props_predict_slate
except ImportError:
    props_predict_slate = None


logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
    "base-uri 'self'; form-action 'self'"
)
NO_DATA_MESSAGE = "No live data and no saved data yet. Try again later."


@app.after_request
def security_headers(resp):
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    resp.headers["X-Frame-Options"] = "DENY"
    return resp


@app.errorhandler(404)
@app.errorhandler(405)
def api_http_error(err):
    if not req.path.startswith("/api/"):
        return err
    resp = err.get_response()  # keeps the Allow header on 405
    resp.set_data(json.dumps({"success": False, "error": err.description}))
    resp.mimetype = "application/json"
    return resp

API_BASE = "https://api.sportsgameodds.com/v2"
API_KEY = SPORTSGAMEODDS_API_KEY
HEADERS = {"X-Api-Key": API_KEY}

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
SNAPSHOT_PREDICTIONS = os.path.join(CACHE_DIR, "predictions_snapshot.json")
SNAPSHOT_UPCOMING = os.path.join(CACHE_DIR, "upcoming_snapshot.json")
SNAPSHOT_PARLAYS = os.path.join(CACHE_DIR, "parlays_snapshot.json")


def _arg(name, cast, default, lo, hi):
    """Read a numeric query parameter; bad or out-of-range input falls back
    to the default / nearest bound instead of a 500 error."""
    try:
        val = cast(req.args.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def api_available():
    """Quick check if API key works."""
    if not API_KEY:
        return False
    try:
        resp = requests.get(
            f"{API_BASE}/sports", headers=HEADERS, params={"limit": 1}, timeout=5
        )
        return resp.status_code == 200
    except Exception:
        logger.exception("SportsGameOdds availability check failed")
        return False


# Result of the last API check and when it ran; re-checked after API_CHECK_TTL
# seconds so a transient failure (or a revoked key) does not stick forever.
API_CHECK_TTL = 300
_api_live = None
_api_checked_at = 0.0
_api_lock = threading.Lock()


def _api_check_due(now):
    return _api_live is None or now - _api_checked_at >= API_CHECK_TTL


def is_api_live():
    global _api_live, _api_checked_at
    if not _api_check_due(time.monotonic()):
        return _api_live
    with _api_lock:
        # Another request may have re-checked while this one waited.
        now = time.monotonic()
        if _api_check_due(now):
            _api_live = api_available()
            _api_checked_at = now
            if _api_live:
                logger.info("SportsGameOdds key accepted: live mode")
            else:
                logger.warning("SportsGameOdds key missing or rejected: offline mode (cached data)")
        return _api_live


# Live fetches pull every league at once so the snapshots cover all of them;
# the league filter is applied in memory.
UPCOMING_FETCH_LIMIT = 100

# Each upstream /events call is billed per event, so the all-league list is
# kept in memory for EVENTS_TTL seconds and shared by every endpoint.
EVENTS_TTL = 180
_events_cache = {"at": None, "events": None}
_events_lock = threading.Lock()

# Model output for the event list above, keyed by the list's cache key so a
# league click reuses it instead of re-running the models.
_predictions_cache = {"key": None, "result": None}
_predictions_lock = threading.Lock()


def _write_json_atomic(path, obj):
    """Write JSON via a temp file + os.replace so readers never see half a file."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _filter_league(items, league, key):
    if league and league != "ALL":
        return [i for i in items if i.get(key) == league]
    return items


def _events_fresh(now):
    at = _events_cache["at"]
    return at is not None and now - at < EVENTS_TTL


def _fetch_live_events():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    params = {
        "sportID": "TENNIS",
        "startsAfter": now,
        "limit": UPCOMING_FETCH_LIMIT,
        "includeOdds": "true",
    }
    resp = requests.get(f"{API_BASE}/events", headers=HEADERS, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json().get("data", [])


def _all_events():
    """All-league upcoming events as (events, live, key).

    Live data is cached for EVENTS_TTL seconds; key identifies the list
    (fetch time, or the snapshot's mtime offline) for derived caches.
    """
    if is_api_live():
        if not _events_fresh(time.monotonic()):
            with _events_lock:
                # Another request may have fetched while this one waited.
                if not _events_fresh(time.monotonic()):
                    try:
                        events = _fetch_live_events()
                        _events_cache.update(at=time.monotonic(), events=events)
                        _write_json_atomic(SNAPSHOT_UPCOMING, events)
                    except Exception:
                        logger.exception("Live events fetch failed; falling back to cached snapshot")
        if _events_fresh(time.monotonic()):
            return _events_cache["events"], True, ("live", _events_cache["at"])

    # Offline: use cached snapshot (only ever written with live data)
    if os.path.exists(SNAPSHOT_UPCOMING):
        with open(SNAPSHOT_UPCOMING) as f:
            events = json.load(f)
        return events, False, ("snapshot", os.path.getmtime(SNAPSHOT_UPCOMING))

    return [], False, None


def fetch_upcoming_events(league=None, limit=30):
    """Upcoming tennis events for one league (or all), as (events, live)."""
    events, live, _ = _all_events()
    return _filter_league(events, league, "leagueID")[:limit], live


def _predict_all(events):
    predictions = []
    for event in events:
        pred = calculate_prediction(event)
        nn_pred = nn_predict_event(event)
        if nn_pred:
            pred.update(nn_pred)
        # Mega ensemble prediction
        if mega_predict_match and mega_available():
            try:
                mega_pred = mega_predict_match(event)
                if mega_pred:
                    pred.update(mega_pred)
            except Exception:
                logger.exception("Mega ensemble prediction failed for event %s", event.get("eventID"))
        # Recalculate value bets with ML model data
        if pred["has_odds"]:
            odds_data = extract_odds_data(event)
            if odds_data:
                home_prob = pred["home"]["win_prob"] / 100
                away_prob = pred["away"]["win_prob"] / 100
                pred["value_bets"] = find_value_bets(
                    odds_data, home_prob, away_prob, pred
                )
        predictions.append(pred)

    with_odds = [p for p in predictions if p["has_odds"]]
    without_odds = [p for p in predictions if not p["has_odds"]]
    with_odds.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    return {"success": True, "predictions": with_odds + without_odds}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predictions")
def get_predictions():
    """Return predictions. Falls back to cached snapshot if API is down."""
    league = req.args.get("league", "ALL")

    try:
        events, live, key = _all_events()
        if live or events:
            with _predictions_lock:
                if key is None or _predictions_cache["key"] != key:
                    result = _predict_all(events)
                    # Snapshot holds live, all-league predictions only.
                    if live and events:
                        _write_json_atomic(SNAPSHOT_PREDICTIONS, result)
                    _predictions_cache.update(key=key, result=result)
                result = _predictions_cache["result"]
            return jsonify({
                **result,
                "predictions": _filter_league(result["predictions"], league, "league"),
                "offline": not live,
            })
    except Exception:
        logger.exception("Building live predictions failed; falling back to cached predictions")

    # Fallback: cached predictions
    if os.path.exists(SNAPSHOT_PREDICTIONS):
        with open(SNAPSHOT_PREDICTIONS) as f:
            result = json.load(f)
        result["offline"] = True
        result["predictions"] = _filter_league(result.get("predictions", []), league, "league")
        return jsonify(result)

    return jsonify({"success": False, "error": NO_DATA_MESSAGE, "offline": True}), 503


@app.route("/api/live")
def get_live():
    """Return live match data."""
    if not is_api_live():
        return jsonify({"success": True, "predictions": [], "offline": True})
    try:
        params = {
            "sportID": "TENNIS",
            "status": "live",
            "includeOdds": "true",
            "limit": 20,
        }
        resp = requests.get(f"{API_BASE}/events", headers=HEADERS, params=params, timeout=15)
        resp.raise_for_status()
        events = resp.json().get("data", [])
        predictions = [calculate_prediction(e) for e in events]
        return jsonify({"success": True, "predictions": predictions})
    except requests.RequestException:
        logger.exception("Live events fetch failed")
        return jsonify({"success": False, "error": "Live data unavailable"}), 502


@app.route("/api/backtest")
def get_backtest():
    """Run backtest — works fully offline using cached historical data."""
    period = req.args.get("period", "1month")

    now = datetime.now(timezone.utc)
    starts_before = now.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    if period != "all" and period not in BACKTEST_PERIODS:
        valid = ", ".join(["all", *BACKTEST_PERIODS])
        return jsonify({"success": False, "error": f"Unknown period. Valid periods: {valid}"}), 400

    if period == "all":
        try:
            return _backtest_response(run_full_backtest())
        except Exception:
            logger.exception("Full backtest failed")
            return jsonify({"success": False, "error": "Backtest failed"}), 500

    duration, max_pages = BACKTEST_PERIODS[period]
    starts_after = (now - duration).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    try:
        return _backtest_response(run_backtest(starts_after, starts_before, max_pages=max_pages))
    except Exception:
        logger.exception("Backtest failed for period %s", period)
        return jsonify({"success": False, "error": "Backtest failed"}), 500


def _backtest_response(results):
    if not results.get("summary", {}).get("total_matches"):
        return jsonify({"success": True, "empty": True, "message": "No completed matches to test yet"})
    return jsonify({"success": True, **results})


BACKTEST_PERIODS = {
    "1week": (relativedelta(weeks=1), 5),
    "2weeks": (relativedelta(weeks=2), 8),
    "1month": (relativedelta(months=1), 15),
    "3months": (relativedelta(months=3), 30),
    "6months": (relativedelta(months=6), 30),
    "1year": (relativedelta(years=1), 30),
    "2years": (relativedelta(years=2), 30),
}


@app.route("/api/parlays")
def get_parlays():
    """Find best parlays. Falls back to cached snapshot."""
    bankroll = _arg("bankroll", float, 120, 1, 1_000_000)
    max_legs = _arg("max_legs", int, 4, 2, 8)
    league = req.args.get("league", "ALL")

    try:
        events, live, key = _all_events()
        if live or events:
            with_odds = [p for p in map(calculate_prediction, events) if p["has_odds"]]
            # Snapshot holds live, all-league inputs; parlays are rebuilt per
            # league and bankroll on read.
            if live and events and _parlay_snapshot["key"] != key:
                _write_json_atomic(SNAPSHOT_PARLAYS, {"predictions": with_odds})
                _parlay_snapshot["key"] = key
            return jsonify(_build_parlays(with_odds, league, max_legs, bankroll, offline=not live))
    except Exception:
        logger.exception("Building live parlays failed; falling back to cached parlays")

    # Fallback
    if os.path.exists(SNAPSHOT_PARLAYS):
        with open(SNAPSHOT_PARLAYS) as f:
            snap = json.load(f)
        if "predictions" in snap:
            return jsonify(_build_parlays(snap["predictions"], league, max_legs, bankroll, offline=True))
        # Older snapshot of finished parlays: stakes were sized for its own
        # bankroll and league, which the response reports as-is.
        snap["offline"] = True
        snap["stakes_bankroll"] = snap.get("bankroll")
        return jsonify(snap)

    return jsonify({"success": False, "error": NO_DATA_MESSAGE}), 503


_parlay_snapshot = {"key": None}
PARLAY_EVENT_LIMIT = 40


def _build_parlays(with_odds, league, max_legs, bankroll, offline):
    picks = _filter_league(with_odds, league, "league")[:PARLAY_EVENT_LIMIT]
    result = find_best_parlays(picks, max_legs=max_legs, bankroll=bankroll, top_n=15)
    return {"success": True, **result, "offline": offline}


@app.route("/api/status")
def get_status():
    """Return system status — API connectivity, cached data, model info."""
    cache_files = [f for f in os.listdir(CACHE_DIR) if f.startswith("events_")]
    total_events = 0
    for cf in cache_files:
        with open(os.path.join(CACHE_DIR, cf)) as f:
            total_events += len(json.load(f))

    model_exists = os.path.exists(os.path.join(os.path.dirname(__file__), "model", "tennis_nn.pt"))
    mega_exists = mega_available()

    return jsonify({
        "api_live": is_api_live(),
        "cached_months": len(cache_files),
        "cached_events": total_events,
        "nn_model_loaded": model_exists,
        "mega_model_loaded": mega_exists,
        "has_predictions_snapshot": os.path.exists(SNAPSHOT_PREDICTIONS),
        "has_parlays_snapshot": os.path.exists(SNAPSHOT_PARLAYS),
    })


@app.route("/api/mega-parlays")
def get_mega_parlays():
    """Return mega-model-powered 3-leg parlays."""
    if find_todays_parlays is None:
        return jsonify({"success": False, "error": "Mega parlay not available"}), 501

    bankroll = _arg("bankroll", float, 120, 1, 1_000_000)
    min_conf = _arg("min_confidence", int, 60, 0, 100)
    num_legs = _arg("legs", int, 3, 2, 8)

    try:
        result = find_todays_parlays(
            num_legs=num_legs, min_confidence=min_conf, bankroll=bankroll
        )
        if result:
            return jsonify({"success": True, **result})
        return jsonify({"success": False, "error": "No data available"}), 503
    except Exception:
        logger.exception("Mega parlay search failed")
        return jsonify({"success": False, "error": "Parlay search failed"}), 500


@app.route("/api/parlay-backtest")
def get_parlay_backtest():
    """Return cached parlay backtest results."""
    report_path = os.path.join(os.path.dirname(__file__), "model", "parlay_backtest.json")
    try:
        with open(report_path) as f:
            report = json.load(f)
        if isinstance(report, dict) and isinstance(report.get("config"), dict):
            if report["config"].get("odds_basis") == "observed_paired_opening_v1":
                return jsonify({"success": True, **report})
    except (OSError, ValueError):
        pass
    return jsonify({"success": False, "error": "Generate a new replay with timestamped opening quotes"}), 404


@app.route("/api/props-parlay", methods=["POST"])
def get_props_parlay():
    """Predict Underdog Fantasy player props and return optimal parlay.

    Expects JSON body:
    {
        "matches": [
            {
                "player": "Iga Swiatek",
                "opponent": "Magda Linette",
                "surface": "Hard",
                "props": {"aces": 2.5, "total_games": 17.5, ...}
            },
            ...
        ]
    }
    """
    if props_predict_slate is None:
        return jsonify({"success": False, "error": "Props predictor not available"}), 501

    if not req.is_json:
        return jsonify({"success": False, "error": "Send the body as application/json"}), 415
    data = req.get_json(silent=True)
    if (not isinstance(data, dict) or not isinstance(data.get("matches"), list)
            or not all(isinstance(m, dict) for m in data["matches"])):
        return jsonify({"success": False, "error": "POST JSON with 'matches' array of objects"}), 400

    try:
        results = props_predict_slate(data["matches"])
        return jsonify({"success": True, **results})
    except FileNotFoundError:
        logger.exception("Props model files missing")
        return jsonify({"success": False, "error": "Props model not available"}), 404
    except Exception:
        logger.exception("Props prediction failed")
        return jsonify({"success": False, "error": "Props prediction failed"}), 500


@app.get("/research")
def tournament_research():
    """Render a local research artifact or an explicitly selected synthetic fixture."""
    from pathlib import Path

    from jinja2 import UndefinedError

    from tournament_replay import DEFAULT_REPORT, SCHEMA, evaluate, read_archive

    example = req.args.get("source") == "example"
    report, error = None, None
    if example:
        fixture = Path(__file__).parent / "examples" / "synthetic-observations.jsonl"
        report = evaluate(*read_archive(fixture))
    elif DEFAULT_REPORT.exists():
        try:
            with DEFAULT_REPORT.open() as f:
                report = json.load(f)
            if not isinstance(report, dict) or report.get("schema_version") != SCHEMA:
                raise ValueError("Unsupported report version")
            for key in ("pooled", "folds", "input_sha256", "input_rows", "cold_start_folds", "fold_bootstrap_95", "calibration"):
                if key not in report:
                    raise ValueError("Incomplete report")
            return render_template("research.html", report=report, example=example, error=None)
        except (OSError, TypeError, KeyError, ValueError, UndefinedError):
            report, error = None, "The saved report could not be read. Regenerate it with the replay command."
    return render_template("research.html", report=report, example=example, error=error)


@app.route("/backtest")
def backtest_page():
    return render_template("backtest.html")


@app.route("/parlays")
def parlays_page():
    return render_template("parlays.html")


if __name__ == "__main__":
    # The Werkzeug debugger runs arbitrary code from the browser, so it is
    # opt-in (FLASK_DEBUG=1) and the app only listens on this machine.
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5050, debug=debug)
