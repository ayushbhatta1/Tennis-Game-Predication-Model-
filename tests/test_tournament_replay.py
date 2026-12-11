import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

import tournament_replay as tr

FIXTURE = Path(__file__).resolve().parents[1] / "examples/synthetic-observations.jsonl"


def event_for(match):
    return {
        "eventID": match.event_id, "leagueID": "ATP",
        "status": {"startsAt": match.start.isoformat(), "completed": True},
        "teams": {side: {"teamID": pid, "names": {"long": pid}, "score": score}
                  for side, pid, score in [("home", match.home, 2 * match.home_won),
                                           ("away", match.away, 2 * int(not match.home_won))]},
        "odds": {f"points-{side}-game-ml-{side}": {"openBookOdds": price, "fairOdds": "+900"}
                 for side, price in (("home", match.home_odds), ("away", match.away_odds))},
    }


def test_tournament_boundaries_order_and_reproducibility():
    rows, digest = tr.read_archive(FIXTURE)
    report = tr.evaluate(rows, digest)
    assert report == tr.evaluate(rows[::-1], digest)
    assert len(report["folds"]) == 3
    assert report["pooled"]["elo"]["n"] == report["pooled"]["market"]["n"] == 12
    for fold in report["folds"]:
        cutoff = tr.timestamp(fold["cutoff"])
        assert fold["earlier_results"] == sum(row.settled < cutoff for row in rows)
    boundary = rows[4].quoted
    first = replace(rows[0], settled=boundary)
    assert next(tr.states_at([first], [(boundary, "same instant")]))[1].n == 0
    assert tr.evaluate([first], digest)["pooled"] == {}


@pytest.mark.parametrize("patch", [
    {"opening_observed_at": "2026-01-01T08:00:00"}, {"opening_home_odds": 0},
    {"winner": "pending"}, {"result_observed_at": "2025-12-31T00:00:00Z"},
    {"opening_observed_at": "2026-01-01T16:00:00Z"}, {"away_id": "demo-a"},
])
def test_reject_bad_observations(patch, tmp_path):
    row = json.loads(FIXTURE.read_text().splitlines()[0])
    path = tmp_path / "archive.jsonl"
    path.write_text(json.dumps({**row, **patch}) + "\n")
    with pytest.raises(ValueError, match=r"archive.jsonl:1"):
        tr.read_archive(path)
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        tr.read_archive(path)


def test_features_bind_identity_prices_times_and_never_read_future(monkeypatch):
    rows, _ = tr.read_archive(FIXTURE)
    match = rows[5]
    archive = tr.FeatureArchive(rows)
    event = event_for(match)
    monkeypatch.setattr(tr, "local_archive", lambda: archive)
    assert archive.observation(event) == match
    assert tr.event_times(event) == (match.quoted, match.settled)
    assert tr.FeatureArchive([r for r in rows if r.quoted <= match.quoted]).joined(event) == archive.joined(event)
    event["odds"]["points-home-game-ml-home"]["byBookmaker"] = {"other": {"openOdds": "+999"}}
    snapshot = tr.observed_event(event)
    assert set(snapshot["odds"]["points-home-game-ml-home"]) == {"openBookOdds", "openFairOdds"}
    for key in ("opening_observed_at", "result_observed_at"):
        assert tr.observed_event({**event, key: "2030-01-01T12:00:00Z"}) is None
    wrong = deepcopy(event)
    wrong["teams"]["away"]["teamID"] = "another-player"
    assert archive.joined(wrong) == ({}, {})
    wrong = deepcopy(event)
    wrong["odds"]["points-home-game-ml-home"]["openBookOdds"] = 999
    assert tr.observed_event(wrong) is None


def test_checkpoint_must_predate_match_quote(monkeypatch):
    rows, _ = tr.read_archive(FIXTURE)
    monkeypatch.setattr(tr, "local_archive", lambda: tr.FeatureArchive(rows))
    event = event_for(rows[1])
    meta = tr.artifact_metadata([{"opening_observed_at": rows[0].quoted.isoformat(),
                                  "result_observed_at": rows[0].settled.isoformat()}])
    assert tr.eligible_artifact(meta, event)
    assert not tr.eligible_artifact({**meta, "last_result_observed_at": rows[1].quoted.isoformat()}, event)
    assert not tr.eligible_artifact({**meta, "manifest_sha256": ""}, event)
    assert not tr.eligible_artifact(tr.artifact_metadata([{}]), event)
    assert not tr.eligible_artifact(None, event)


def test_flask_research_sources_and_invalid_saved_report(tmp_path, monkeypatch):
    from app import app

    path = tmp_path / "report.json"
    monkeypatch.setattr(tr, "DEFAULT_REPORT", path)
    client = app.test_client()
    assert b"No local replay yet" in client.get("/research").data
    assert b"Synthetic fixture" in client.get("/research?source=example").data
    report = tr.evaluate(*tr.read_archive(FIXTURE))
    path.write_text(json.dumps(report))
    assert b"Local input" in client.get("/research").data
    report["folds"][0]["elo"]["brier"] = {}
    path.write_text(json.dumps(report))
    response = client.get("/research")
    assert response.status_code == 200
    assert b"Report unavailable" in response.data


def test_simulated_parlay_uses_one_instant_and_unique_events(monkeypatch):
    from mega_parlay import opening_slate

    rows, _ = tr.read_archive(FIXTURE)
    rows = [rows[0], replace(rows[1], quoted=rows[0].quoted), rows[2]]
    monkeypatch.setattr(tr, "local_archive", lambda: tr.FeatureArchive(rows))
    events = [event_for(m) for m in rows]
    slate = opening_slate([*events, events[0]])
    assert [e["eventID"] for e in slate] == [rows[0].event_id, rows[1].event_id]
    assert not any("fairOdds" in m for e in slate for m in e["odds"].values())


def test_month_replay_rejects_undated_inputs_and_conflicting_results(monkeypatch):
    from backtester import analyze_events

    rows, _ = tr.read_archive(FIXTURE)
    event = event_for(rows[0])
    monkeypatch.setattr(tr, "local_archive", lambda: None)
    assert analyze_events([event])["summary"]["excluded_unverified_observations"] == 1
    with_quote = {**event, "opening_observed_at": rows[0].quoted.isoformat()}
    assert analyze_events([with_quote])["summary"]["total_matches"] == 0
    monkeypatch.setattr(tr, "local_archive", lambda: tr.FeatureArchive(rows))
    assert analyze_events([event, event])["summary"]["total_matches"] == 1
    event["teams"]["home"]["score"], event["teams"]["away"]["score"] = 2, 0
    assert analyze_events([event])["summary"]["total_matches"] == 0


def test_api_training_reads_frozen_features_and_ignores_mutable_store(monkeypatch, tmp_path):
    import build_training_data as builder

    rows, _ = tr.read_archive(FIXTURE)
    archive = tr.FeatureArchive(rows)
    monkeypatch.setattr(builder, "local_archive", lambda: archive)
    monkeypatch.setattr(tr, "local_archive", lambda: archive)
    monkeypatch.setattr(builder, "CACHE_DIR", str(tmp_path))
    event = event_for(rows[5])
    path = tmp_path / "events_fixture.json"
    path.write_text(json.dumps([event, event]))
    x, y, meta = builder.build_api_samples(object())
    assert len(x) == len(y) == len(meta) == 1
    assert meta[0]["result_observed_at"] == rows[5].settled.isoformat()
    event["odds"]["points-home-game-ml-home"]["openFairOdds"] = 950
    path.write_text(json.dumps([event]))
    changed, _, _ = builder.build_api_samples(object())
    assert changed[0].tolist() == x[0].tolist()


def test_training_purges_outcomes_and_quotes_across_boundaries():
    from nn_model import chronological_split

    def row(day, quote=None, settled=None):
        return {"event_id": day, "has_opening": True, "date": day,
                "opening_observed_at": (quote or day) + "T08:00:00Z",
                "result_observed_at": (settled or day) + "T18:00:00Z"}
    records = [row("2026-01-28"), row("2026-01-31", settled="2026-02-01"),
               row("2026-02-04"), row("2026-02-06", quote="2026-01-31"),
               row("2026-02-28", settled="2026-03-01"), row("2026-03-03"),
               row("2026-03-04", quote="2026-02-28")]
    assert chronological_split(records, observed_only=True) == ([0], [2], [5])


def test_xgb_selection_uses_only_labels_observed_before_validation_opened():
    import numpy as np

    pytest.importorskip("xgboost")
    from mega_xgb_trainer import _temporal_val_split

    data = np.arange(3)
    meta = [{"date": d, "opening_observed_at": d + "T08:00:00Z",
             "result_observed_at": end + "T18:00:00Z"}
            for d, end in [("2026-01-01", "2026-01-02"), ("2026-01-03", "2026-01-08"),
                           ("2026-01-08", "2026-01-09")]]
    fit, _, val, _ = _temporal_val_split(data, data, meta)
    assert fit.tolist() == [0]
    assert val.tolist() == [2]


def test_reject_obsolete_saved_parlay_report(tmp_path, monkeypatch):
    import app as web

    monkeypatch.setattr(web, "__file__", str(tmp_path / "app.py"))
    report = tmp_path / "model" / "parlay_backtest.json"
    report.parent.mkdir()
    client = web.app.test_client()
    for record in ('{"config":{"odds_basis":"opening"}}', 'null', 'corrupt'):
        report.write_text(record)
        assert client.get("/api/parlay-backtest").status_code == 404
    report.write_text(json.dumps({"config": {"odds_basis": "observed_paired_opening_v1"}}))
    assert client.get("/api/parlay-backtest").get_json()["success"] is True
