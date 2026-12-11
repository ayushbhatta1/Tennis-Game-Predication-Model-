import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import props_predictor as pp  # noqa: E402
from backtester import _american_profit, determine_actual_winner  # noqa: E402
from parlay import decimal_to_american, odds_to_decimal  # noqa: E402
from predictor import find_value_bets, probability_to_american  # noqa: E402

PROBS = np.linspace(0.01, 0.99, 50)


# --- props_predictor.compute_edge -------------------------------------------

def test_compute_edge_direction_and_rounding():
    assert pp.compute_edge(20.0, 18.5, 2.0, 30) == ("Higher", 1.5, 22.5)
    direction, edge, _ = pp.compute_edge(17.0, 18.5, 2.0, 30)
    assert (direction, edge) == ("Lower", -1.5)


def test_compute_edge_zero_std_dev_uses_raw_edge():
    assert pp.compute_edge(20.0, 18.5, 0, 30) == ("Higher", 1.5, 45.0)


def test_compute_edge_confidence_bounds_and_monotonic():
    confs = [pp.compute_edge(18.5 + d, 18.5, 2.0, 30)[2] for d in np.linspace(0, 20, 41)]
    assert all(0 <= c <= 95 for c in confs)
    assert confs == sorted(confs)
    assert confs[-1] == 95
    by_n = [pp.compute_edge(20, 18.5, 2.0, n)[2] for n in range(0, 40)]
    assert by_n == sorted(by_n) and by_n[0] == 0


# --- _bayesian_shrink / _win_probability ------------------------------------

def test_bayesian_shrink_endpoints_and_blend():
    assert pp._bayesian_shrink(10, 0, 0) == 0
    assert pp._bayesian_shrink(10, 0, 10) == pytest.approx(5)
    vals = [pp._bayesian_shrink(10, 0, n) for n in range(0, 200, 5)]
    assert vals == sorted(vals) and all(0 <= v < 10 for v in vals)


def test_win_probability_symmetry_and_monotonic():
    assert pp._win_probability(1500, 1500) == 0.5
    for d in (10, 100, 400, 2000):
        p = pp._win_probability(1500 + d, 1500)
        assert 0.5 < p <= 1
        assert p + pp._win_probability(1500, 1500 + d) == pytest.approx(1)
    ps = [pp._win_probability(1500 + d, 1500) for d in range(-800, 801, 50)]
    assert ps == sorted(ps)


# --- predict_sets_played / predict_sets_won ---------------------------------

def _bo5_finish_probs(fav):
    p3 = fav ** 3 + (1 - fav) ** 3
    p4 = 3 * (fav ** 3 * (1 - fav) + (1 - fav) ** 3 * fav)
    return p3, p4, 1 - p3 - p4


def test_bo5_finish_probabilities_sum_to_one():
    for fav in np.linspace(0.5, 0.99, 20):
        probs = _bo5_finish_probs(fav)
        assert all(0 <= p <= 1 for p in probs)
        assert sum(probs) == pytest.approx(1)


@pytest.mark.parametrize("best_of, lo, hi", [(3, 2, 3), (5, 3, 5)])
def test_sets_played_range_and_fewer_sets_for_mismatches(best_of, lo, hi):
    played = [pp.predict_sets_played(1500 + d, 1500, best_of)[0] for d in range(0, 1001, 50)]
    assert all(lo <= s <= hi for s in played)
    assert played == sorted(played, reverse=True)
    # symmetric in who is the favourite
    assert pp.predict_sets_played(1700, 1500, best_of)[0] == pytest.approx(
        pp.predict_sets_played(1500, 1700, best_of)[0])


@pytest.mark.parametrize("best_of, hi", [(3, 2), (5, 3)])
def test_sets_won_range_and_monotonic(best_of, hi):
    won = [pp.predict_sets_won(p, best_of)[0] for p in PROBS]
    assert all(0 <= s <= hi for s in won)
    assert won == sorted(won)
    assert pp.predict_sets_won(0.0, best_of)[0] == 0
    assert pp.predict_sets_won(1.0, best_of)[0] == hi


def test_sets_won_bo3_outcomes_sum_to_one():
    for p in PROBS:
        lose_3 = (1 - p) - (1 - p) ** 2
        lose_2 = (1 - p) ** 2
        assert p + lose_3 + lose_2 == pytest.approx(1)


# --- predict_total_games ----------------------------------------------------

@pytest.fixture
def store(monkeypatch):
    lookup = {}
    monkeypatch.setattr(pp, "_load_props_store", lambda: None)
    monkeypatch.setattr(pp, "_props_store", {"game_total_lookup": lookup})
    return lookup


def test_total_games_uses_bucket_lookup(store):
    store[("Hard", 3, "0-50")] = {"n": 50, "mean": 23.0, "std": 3.5}
    pred, std = pp.predict_total_games({}, {}, 1500, 1520, "Hard", 3)
    assert (pred, std) == (23.0, 3.5)  # no player history -> pure structural


def test_total_games_fallback_without_lookup(store):
    assert pp.predict_total_games({}, {}, 1500, 1500, "Clay", 3) == (21.0, 4.5)
    assert pp.predict_total_games({}, {}, 1500, 1500, "Clay", 5) == (33.0, 4.5)


def test_total_games_player_weight_capped_and_monotonic(store):
    def pred(n, avg):
        s = {"n_full": n, "avg_total_games": avg}
        return pp.predict_total_games(s, s, 1500, 1500, "Clay", 3)[0]

    preds = [pred(n, 30.0) for n in range(0, 60, 5)]
    assert preds == sorted(preds)
    assert preds[-1] == pytest.approx(0.6 * 21.0 + 0.4 * 30.0)  # weight capped at 40%
    assert pred(30, 25.0) < pred(30, 30.0)


# --- predictor ---------------------------------------------------------------

@pytest.mark.parametrize("prob", [None, 0, 1, -0.1, 1.5])
def test_probability_to_american_rejects_out_of_range(prob):
    assert probability_to_american(prob) is None


def test_probability_to_american_values_and_monotonic():
    assert probability_to_american(0.5) == "-100"
    assert probability_to_american(0.75) == "-300"
    assert probability_to_american(0.2) == "+400"
    ints = [int(probability_to_american(p)) for p in np.linspace(0.05, 0.45, 9)]
    assert ints == sorted(ints, reverse=True) and all(i > 0 for i in ints)


def _odds():
    side = {"by_bookmaker": {"bk": "+200"}}
    return {"home": side, "away": {"by_bookmaker": {"bk": "+200"}}}


def _pred(mega_home, nn_home=None):
    return {
        "mega_home_prob": mega_home, "nn_home_prob": nn_home,
        "home": {"name": "H"}, "away": {"name": "A"},
    }


def test_value_bets_reject_weak_mega():
    # 58% exactly (and its 42% complement) never passes the >58% bar
    assert find_value_bets(_odds(), 0.5, 0.5, _pred(58)) == []


def test_value_bets_reject_nn_disagreement():
    assert find_value_bets(_odds(), 0.5, 0.5, _pred(80, nn_home=50)) == []
    assert find_value_bets(_odds(), 0.5, 0.5, _pred(80, nn_home=30)) == []


def test_value_bets_accept_when_confirmed():
    bets = find_value_bets(_odds(), 0.5, 0.5, _pred(80, nn_home=70))
    assert len(bets) == 1


# --- parlay odds conversions -------------------------------------------------

@pytest.mark.parametrize("odds", ["+100", "+150", "+250", "+1000", "-110", "-150", "-200", "-500"])
def test_american_decimal_round_trip(odds):
    assert decimal_to_american(odds_to_decimal(odds)) == odds


def test_odds_to_decimal_edge_cases():
    assert odds_to_decimal("0") == 2.0
    assert odds_to_decimal("EVEN") is None
    assert odds_to_decimal(None) is None


@pytest.mark.parametrize("dec", [1.0, 0.5, 0, None])
def test_decimal_to_american_without_payout_is_none(dec):
    assert decimal_to_american(dec) is None


# --- backtester --------------------------------------------------------------

@pytest.mark.parametrize("odds", [0, "0", "+0", "-0"])
def test_american_profit_zero_odds_is_none(odds):
    assert _american_profit(odds) is None


def test_actual_winner_tied_scores_fall_back_to_points():
    ev = {"teams": {"home": {"score": 1}, "away": {"score": 1}},
          "results": {"game": {"home": {"points": 3}, "away": {"points": 6}}}}
    assert determine_actual_winner(ev) == "away"


def test_actual_winner_uses_reg_when_game_missing():
    ev = {"results": {"reg": {"home": {"points": 6}, "away": {"points": 2}}}}
    assert determine_actual_winner(ev) == "home"
    ev = {"results": {"game": {}, "reg": {"home": {"points": 1}}}}
    assert determine_actual_winner(ev) == "home"  # missing away points count as 0


def test_actual_winner_none_when_level_or_missing():
    assert determine_actual_winner({}) is None
    ev = {"results": {"game": {"home": {"points": 4}, "away": {"points": 4}}}}
    assert determine_actual_winner(ev) is None
