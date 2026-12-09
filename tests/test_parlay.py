import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import parlay  # noqa: E402


def _parlay(ev, prob):
    return {"ev_per_dollar": ev, "true_prob": prob, "potential_profit": 10}


def test_best_ev_is_max_not_first(monkeypatch):
    combos = [_parlay(-0.2, 40), _parlay(0.35, 20), _parlay(0.1, 30)]
    monkeypatch.setattr(parlay, "extract_parlay_legs", lambda preds: [{"model_prob": 60}])
    monkeypatch.setattr(parlay, "build_parlays", lambda legs, **kw: list(combos))
    result = parlay.find_best_parlays([{}])
    assert result["stats"]["best_ev"] == 0.35


def test_best_ev_zero_when_no_parlays(monkeypatch):
    monkeypatch.setattr(parlay, "extract_parlay_legs", lambda preds: [{"model_prob": 60}])
    monkeypatch.setattr(parlay, "build_parlays", lambda legs, **kw: [])
    assert parlay.find_best_parlays([{}])["stats"]["best_ev"] == 0
