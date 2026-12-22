import pickle

import numpy as np
import pytest

from nn_model import chronological_split
from safe_load import record_model_hash


def test_split_ignores_future_closing_quotes_and_undated_matches():
    dates = [
        ("2026-01-31", False), ("2026-02-01", True),
        ("2026-02-28", True), ("2026-03-01", True),
        ("2026-03-02", False), ("", True), ("2026-02-15", False),
    ]
    meta = [{"date": d, "has_opening": has_opening} for d, has_opening in dates]
    assert chronological_split(meta) == ([0], [1, 2], [3])
    with pytest.raises(ValueError, match="opening quotes"):
        chronological_split(meta[:3])


def test_fit_and_reload_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import nn_model
    import nn_predict

    features = np.random.default_rng(10).random((8, 18), dtype=np.float32)
    labels = np.array([0, 1] * 4)
    dates = ["2026-01-11"] * 4 + ["2026-02-04"] * 2 + ["2026-03-04"] * 2
    meta = [{"date": d, "has_opening": True, "event_id": str(i),
             "opening_observed_at": d + "T08:00:00Z", "result_observed_at": d + "T18:00:00Z"}
            for i, d in enumerate(dates)]
    monkeypatch.setattr(nn_model, "load_dataset", lambda: (features, labels, meta))
    results, fitted, mean, std = nn_model.train_model(model_dir=tmp_path, epochs=2, observed_only=True)
    assert (results["train_size"], results["validation_size"], results["test_size"]) == (4, 2, 2)
    np.testing.assert_allclose(mean, features[:4].mean(axis=0))
    monkeypatch.setattr(nn_predict, "MODEL_DIR", str(tmp_path))
    for name in ("_model", "_mean", "_std", "_holdout_start"):
        monkeypatch.setattr(nn_predict, name, None)
    model, restored_mean, restored_std = nn_predict.load_nn_model()
    np.testing.assert_array_equal(restored_mean, mean)
    np.testing.assert_array_equal(restored_std, std)
    with torch.no_grad():
        sample = torch.from_numpy(features)
        torch.testing.assert_close(fitted(sample), model(sample))
    monkeypatch.setattr(nn_predict, "extract_features", lambda event, use_opening: features[0])
    assert nn_predict.nn_predict_event({"status": {"startsAt": "2026-02-03"}}, use_opening=True) is None
    march = {"eventID": "fixture", "status": {"startsAt": "2026-03-01T12:00:00Z"},
             "opening_observed_at": "2026-03-01T08:00:00Z",
             "teams": {"home": {"teamID": "a"}, "away": {"teamID": "b"}},
             "odds": {f"points-{side}-game-ml-{side}": {"openBookOdds": -110}
                      for side in ("home", "away")}}
    assert nn_predict.nn_predict_event(march, use_opening=True) is not None

    # Legacy artifacts support live inference but cannot establish a holdout.
    monkeypatch.setattr(nn_predict, "_model", None)
    old = nn_predict.TennisNet(18, (48, 24))
    torch.save(old.state_dict(), tmp_path / "tennis_nn.pt")
    with (tmp_path / "norm_params.pkl").open("wb") as f:
        pickle.dump({"mean": mean, "std": std, "input_size": 18}, f)
    record_model_hash(tmp_path / "norm_params.pkl", tmp_path)
    assert nn_predict.nn_predict_event(march) is not None
    assert nn_predict.nn_predict_event(march, use_opening=True) is None


def test_calendar_month_window(monkeypatch):
    pytest.importorskip("torch")
    from datetime import datetime, timezone

    import app

    class FrozenDate(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2028, 3, 31, 12, tzinfo=timezone.utc)

    monkeypatch.setattr(app, "datetime", FrozenDate)
    monkeypatch.setattr(app, "run_backtest", lambda start, end, max_pages: {
        "start": start, "end": end, "summary": {"total_matches": 1}})
    data = app.app.test_client().get("/api/backtest?period=1month").get_json()
    assert data["start"] == "2028-02-29T12:00:00.000Z"
    assert data["end"] == "2028-03-31T12:00:00.000Z"


def test_failed_or_incomplete_fetch_cannot_poison_month_cache(monkeypatch, tmp_path):
    import backtester

    class Page:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [], "nextCursor": "more"}

    monkeypatch.setattr(backtester, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(backtester, "API_KEY", "")
    assert backtester.fetch_month_events(2026, 1) == []
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(backtester, "API_KEY", "synthetic-test-placeholder")
    monkeypatch.setattr(backtester.requests, "get", lambda *a, **kw: Page())
    monkeypatch.setattr(backtester.time, "sleep", lambda seconds: None)
    with pytest.raises(ValueError, match="Page limit"):
        backtester.fetch_month_events(2026, 1, max_pages=1)
    assert list(tmp_path.iterdir()) == []
