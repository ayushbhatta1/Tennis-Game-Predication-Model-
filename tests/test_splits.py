import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from build_feature_store import FeatureStoreBuilder  # noqa: E402
from evaluate import baseline_predictions, score  # noqa: E402
from feature_engine import FEATURE_NAMES  # noqa: E402
from splits import chronological_order, is_holdout, temporal_validation_split  # noqa: E402


def test_chronological_order_is_stable():
    assert chronological_order(["20250103", "20250101", "20250103", "20250102"]) == [1, 3, 0, 2]


def test_validation_rows_come_after_fit_rows_and_never_share_a_day():
    dates = ["20250105", "20250101", "20250108", "20250108", "20250102",
             "20250103", "20250104", "20250106", "20250107", "20250108"]
    fit, val = temporal_validation_split(dates, val_frac=0.2)  # cut lands mid-day
    assert max(dates[i] for i in fit) < min(dates[i] for i in val)
    assert sorted(list(fit) + list(val)) == list(range(len(dates)))
    assert [dates[i] for i in val] == ["20250108"] * 3


def test_validation_split_needs_earlier_rows():
    with pytest.raises(ValueError):
        temporal_validation_split(["20250101", "20250101"])


def test_holdout_requires_opening_odds_for_api_rows():
    assert not is_holdout({"date": "20260228", "source": "api", "has_opening": True})
    assert is_holdout({"date": "20260301", "source": "api", "has_opening": True})
    assert not is_holdout({"date": "20260301", "source": "api", "has_opening": False})
    assert is_holdout({"date": "20260301", "source": "historical"})


def test_player_sequence_for_date_d_uses_only_earlier_matches():
    pytest.importorskip("torch")
    from deep_model import get_player_sequence

    def row(day, won):
        return {"date": day, "won": won, "my_prob": 0.6, "was_favorite": 1.0, "margin": 0.2}

    history = {"p": [row("2026-01-01", 1.0), row("2026-01-02", 0.0),
                     row("2026-01-03", 1.0), row("2026-01-04", 1.0)]}
    seq = get_player_sequence(history, "p", "2026-01-03", seq_len=4)
    assert list(seq[:, 0]) == [0.0, 0.0, 1.0, 0.0]  # padding, then Jan 1 and Jan 2 only


def test_feature_store_snapshots_before_updating_with_the_result():
    builder = FeatureStoreBuilder(players={}, rankings={})
    match = {"winner_id": "a", "loser_id": "b", "tourney_date": "20250101", "surface": "Hard"}
    first = builder.process_match(match)
    second = builder.process_match({**match, "tourney_date": "20250108"})
    assert first["winner_stats"]["elo"] == first["loser_stats"]["elo"] == 1500.0
    assert second["winner_stats"]["elo"] > second["loser_stats"]["elo"]


def test_score_reports_brier_and_log_loss():
    r = score([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.6])
    assert r["accuracy"] == 50.0
    assert r["brier"] == pytest.approx((0.01 + 0.01 + 0.36 + 0.36) / 4, abs=1e-4)
    assert r["correct"] == 2 and r["total"] == 4


def test_baselines_fit_on_training_rows_only():
    names = list(FEATURE_NAMES)
    rank, odds, fair = (names.index(n) for n in ("log_rank_diff", "has_odds", "fair_prob_home"))
    rng = np.random.default_rng(0)
    X_train = np.zeros((200, len(names)))
    X_train[:, rank] = rng.normal(size=200)
    y_train = (X_train[:, rank] > 0).astype(float)
    X_test = np.zeros((2, len(names)))
    X_test[:, rank] = [2.0, -2.0]
    X_test[0, odds], X_test[0, fair] = 1.0, 0.7
    out = baseline_predictions(X_train, y_train, X_test, names)
    probs, _ = out["baseline:higher_ranked"]
    assert probs[0] > 0.5 > probs[1]
    market, mask = out["baseline:market_opening"]
    assert list(mask) == [True, False] and market[0] == 0.7
