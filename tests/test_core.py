import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backtester import _american_profit, determine_actual_winner  # noqa: E402
from predictor import american_to_probability, find_value_bets  # noqa: E402


def test_american_to_probability():
    assert american_to_probability("-200") == 200 / 300
    assert american_to_probability("+150") == 100 / 250
    assert american_to_probability("EVEN") is None


def test_american_profit():
    assert _american_profit("+150") == 1.5
    assert _american_profit("-200") == 0.5
    assert _american_profit("EVEN") is None
    assert _american_profit(None) is None


def test_actual_winner_from_scores():
    ev = {"teams": {"home": {"score": 2}, "away": {"score": 1}}}
    assert determine_actual_winner(ev) == "home"
    assert determine_actual_winner({"teams": {}}) is None


def _odds(home, away):
    return {"home": {"by_bookmaker": {"bk": home}, "book_odds": home},
            "away": {"by_bookmaker": {"bk": away}, "book_odds": away}}


def test_value_bets_need_model_probability():
    pred = {"home": {"name": "A"}, "away": {"name": "B"}}
    assert find_value_bets(_odds("+120", "-140"), 0.45, 0.55, pred) == []
    pred["mega_home_prob"] = 70.0  # model 70% on a +120 (45%) home side
    bets = find_value_bets(_odds("+120", "-140"), 0.45, 0.55, pred)
    assert [b["side"] for b in bets] == ["home"]


def test_api_samples_skip_matches_already_in_store_history():
    import build_training_data as btd

    store = {"records": [{"date": "20250105"}, {"date": "20241230"}]}
    end = btd.store_last_date(store)
    assert end == "20250105"
    assert btd.stats_include_match(end, "20250105")      # same tournament week
    assert btd.stats_include_match(end, "20241201")      # inside history
    assert not btd.stats_include_match(end, "20250110")  # after history: fine
    assert not btd.stats_include_match("", "20250110")


def _previous_checkpoint():
    from tournament_replay import artifact_metadata

    return artifact_metadata([{"opening_observed_at": "2026-01-01T07:00:00Z",
                               "result_observed_at": "2026-01-01T12:00:00Z"}])


def _historical_event():
    return {
        "eventID": "match-1",
        "opening_observed_at": "2026-03-01T08:00:00Z",
        "result_observed_at": "2026-03-01T18:00:00Z",
        "leagueID": "ATP",
        "status": {"startsAt": "2026-03-01T15:00:00Z", "completed": True},
        "teams": {
            "home": {"teamID": "a", "names": {"long": "A"}, "score": 2},
            "away": {"teamID": "b", "names": {"long": "B"}, "score": 0},
        },
        "odds": {
            "points-home-game-ml-home": {
                "openFairOdds": "+110",
                "openBookOdds": "+120",
                "fairOdds": "-250",
                "byBookmaker": {"late": {"odds": "+400"}},
            },
            "points-away-game-ml-away": {
                "openFairOdds": "-110",
                "openBookOdds": "-130",
                "fairOdds": "+225",
            },
        },
    }


def test_opening_features_ignore_later_bookmaker_data():

    from feature_engine import extract_odds_features_from_event
    from nn_model import extract_features

    event = _historical_event()
    with_later_odds = extract_features(event, use_opening=True)
    mega_with_later_odds = extract_odds_features_from_event(event, use_opening=True)
    del event["odds"]["points-home-game-ml-home"]["byBookmaker"]

    np.testing.assert_array_equal(with_later_odds, extract_features(event, use_opening=True))
    assert mega_with_later_odds == extract_odds_features_from_event(event, use_opening=True)


def test_parlay_replay_books_only_opening_prices():
    from mega_parlay import score_match_for_parlay

    class HomeFavorite:
        def predict_proba(self, features):
            return np.array([[0.2, 0.8]])

    event = _historical_event()
    models = {"full": HomeFavorite(), "replay_metadata": _previous_checkpoint()}
    assert score_match_for_parlay(event, models)["book_odds"] == "+400"
    assert score_match_for_parlay(event, models, opening_only=True)["book_odds"] == "+120"

    del event["odds"]["points-home-game-ml-home"]["openBookOdds"]
    assert score_match_for_parlay(event, models, opening_only=True) is None


def test_match_backtest_uses_opening_odds_and_avoids_final_store(monkeypatch):
    import mega_predict
    from backtester import analyze_events

    class HomeFavorite:
        def predict_proba(self, features):
            return np.array([[0.02, 0.98]])

    def reject_final_store(*args):
        raise AssertionError("Backtest attempted a final-state player lookup")

    monkeypatch.setattr(mega_predict, "is_available", lambda: True)
    monkeypatch.setattr(mega_predict, "_load_models", lambda: None)
    monkeypatch.setattr(mega_predict, "_xgb_models", {"full": HomeFavorite(), "replay_metadata": _previous_checkpoint()})
    monkeypatch.setattr(mega_predict, "_get_player_stats", reject_final_store)
    event = _historical_event()
    missing_opening = _historical_event()
    del missing_opening["odds"]["points-away-game-ml-away"]["openBookOdds"]

    report = analyze_events([event, missing_opening])

    assert report["summary"]["total_matches"] == 1
    assert report["summary"]["total_value_bets"] == 1
    assert report["value_bets"][0]["odds"] == "+120"


def test_replay_scores_each_settled_dated_event_once():
    from backtester import analyze_events

    unfinished, cancelled, undated, settled = [_historical_event() for _ in range(4)]
    unfinished["status"]["completed"] = False
    cancelled["status"]["cancelled"] = True
    undated["status"]["startsAt"] = None

    report = analyze_events([unfinished, cancelled, undated, settled, settled])
    assert report["summary"]["total_matches"] == 1
