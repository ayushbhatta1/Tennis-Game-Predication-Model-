"""
Build Training Data — combine historical + API matches into training arrays.

- Historical matches (2000-2024): full history features, has_odds=0, odds zeroed
- API matches (2024-2026): full features with odds, resolved via player_resolver
- Temporal split: train < 2026-03-01, test >= 2026-03-01
- Random home/away assignment with deterministic hash
"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta

import numpy as np

from build_feature_store import get_ranking_at_date
from feature_engine import (
    FEATURE_NAMES,
    NUM_FEATURES,
    build_feature_vector,
    extract_odds_features_from_event,
)
from nn_model import determine_winner
from safe_load import load_trusted_pickle
from splits import chronological_order, is_holdout
from tournament_replay import event_times, local_archive, observed_event, timestamp

BASE_DIR = os.path.dirname(__file__)
CACHE_DIR = os.path.join(BASE_DIR, "cache")
MODEL_DIR = os.path.join(BASE_DIR, "model")
STORE_FILE = os.path.join(MODEL_DIR, "feature_store.pkl")


def deterministic_flip(key_str):
    """Deterministic coin flip based on hash of a string."""
    h = hashlib.md5(key_str.encode()).hexdigest()
    return int(h, 16) % 2 == 0


def known_ranking(store, player_id, as_of):
    history = store.get("rankings", {}).get(player_id, [])
    if not history or history[0][0] > as_of:
        return {}
    rank, points = get_ranking_at_date(history, as_of)
    return {"player_id": player_id, "ranking": {"rank": rank, "points": points}}


def build_historical_samples(store):
    """Build training samples from historical match records."""
    records = store["records"]
    print(f"  Processing {len(records)} historical match records...")

    X, y, meta = [], [], []
    skipped = 0

    for record in records:
        date = record["date"]
        # Only use matches from 2000+
        if date < "20000101":
            continue

        # A tournament start date alone cannot order its results. Only use
        # rankings published on an earlier calendar day for these coarse rows.
        prior_day = (datetime.strptime(date, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        home_id, away_id = record["winner_id"], record["loser_id"]
        key = f"{record['league']}_{record['tourney_id']}_{record['match_num']}"
        home_won = deterministic_flip(key)
        if not home_won:
            home_id, away_id = away_id, home_id
        home_stats = known_ranking(store, home_id, prior_day)
        away_stats = known_ranking(store, away_id, prior_day)
        surface = record["surface"]
        round_val = record["round"]
        level = record["tourney_level"]
        best_of = record["best_of"]
        league = record["league"]

        # The label orientation matches the assigned home player.
        vec = build_feature_vector(
            odds_features=None,
            home_stats=home_stats,
            away_stats=away_stats,
            surface=surface,
            round_val=round_val,
            tourney_level=level,
            best_of=best_of,
            league=league,
            has_odds=False,
            has_history=bool(home_stats and away_stats),
        )

        if np.isnan(vec).any():
            skipped += 1
            continue

        X.append(vec)
        y.append(int(home_won))

        meta.append({
            "date": date,
            "league": league,
            "surface": surface,
            "source": "historical",
            "winner": record.get("winner_name", ""),
            "loser": record.get("loser_name", ""),
        })

    print(f"  Historical: {len(X)} samples ({skipped} skipped)")
    return X, y, meta


def store_last_date(store):
    """Latest match date (YYYYMMDD) folded into the store's rolling stats."""
    return max((r.get("date", "") for r in store.get("records", [])), default="")


def stats_include_match(store_end, date_compact):
    """True when end-of-store stats were built from data on or after this match.

    API samples look players up in the store's FINAL state (Elo, form, H2H,
    serve). If the historical files run past the API match date, that state
    already contains the match result, which leaks the label into the
    features. Sackmann dates are tournament start dates, so a match on the
    same day as the store's last tournament is treated as overlapping too.
    """
    return bool(store_end) and bool(date_compact) and date_compact <= store_end


def build_api_samples(store):
    """Build training samples from API cached events."""
    import glob as globmod

    archive = local_archive()
    seen = set()
    files = sorted(globmod.glob(os.path.join(CACHE_DIR, "events_*.json")))

    print(f"  Processing {len(files)} API cache files...")

    X, y, meta = [], [], []
    matched = 0
    unmatched = 0
    no_winner = 0
    opening_skipped = 0

    for filepath in files:
        with open(filepath) as f:
            events = json.load(f)

        for event in events:
            status = event.get("status", {})
            if not status.get("completed") or status.get("cancelled"):
                continue

            winner = determine_winner(event)
            if winner is None:
                no_winner += 1
                continue

            # Get team IDs
            home_tid = event["teams"]["home"].get("teamID", "")
            away_tid = event["teams"]["away"].get("teamID", "")
            if not home_tid or not away_tid:
                continue

            event_id = event.get("eventID")
            if not event_id or event_id in seen:
                continue
            snapshot = observed_event(event)
            quoted, settled = event_times(event) if snapshot else (None, None)
            odds_features = extract_odds_features_from_event(snapshot or event, use_opening=True)
            if odds_features is None:
                opening_skipped += 1
                continue
            try:
                day = timestamp(status["startsAt"])
            except (KeyError, ValueError, AttributeError):
                continue
            date_compact = day.strftime("%Y%m%d")
            league = event.get("leagueID", "ATP")
            home_stats, away_stats = archive.joined(event) if archive else ({}, {})
            has_history = bool(home_stats and away_stats)
            if has_history:
                matched += 1
            else:
                unmatched += 1
                home_stats, away_stats = {}, {}
            if archive and (source := archive.observation(event)) and source.home_won != bool(winner):
                raise ValueError(f"Contradictory archived winner for {event_id}")
            seen.add(event_id)

            # Build feature vector (home perspective)
            vec = build_feature_vector(
                odds_features=odds_features,
                home_stats=home_stats,
                away_stats=away_stats,
                surface="Hard",  # API doesn't always expose surface
                round_val="R32",
                tourney_level="A",
                best_of=3,
                league=league,
                has_odds=odds_features is not None,
                has_history=has_history,
            )

            if np.isnan(vec).any():
                continue

            # Label: winner == 1 means home won
            label = winner  # 1 = home, 0 = away

            X.append(vec)
            y.append(label)
            meta.append({
                "date": date_compact,
                "league": league,
                "surface": "Hard",
                "source": "api",
                "winner": label,
                "features_sha256": hashlib.sha256(np.asarray(vec, dtype="<f4").tobytes()).hexdigest(),
                "has_opening": True,
                "opening_observed_at": quoted.isoformat() if quoted else None,
                "result_observed_at": settled.isoformat() if settled else None,
                "home": event["teams"]["home"]["names"]["long"],
                "away": event["teams"]["away"]["names"]["long"],
                "event_id": event.get("eventID", ""),
            })

    print(f"  API: {len(X)} samples (matched={matched}, unmatched={unmatched}, "
          f"no_winner={no_winner}, skipped_without_opening={opening_skipped})")
    return X, y, meta


def _lookup_player_stats(store, player_id, opponent_id, date_str, surface):
    """Look up player stats from stored rolling state."""
    elo = store["elo"].get(player_id, 1500.0)
    surface_elo_dict = store["surface_elo"].get(player_id, {})

    # Serve stats from history
    serve_history = store["serve_history"].get(player_id, [])
    serve_stats = _compute_serve_from_history(serve_history)

    # Form from history
    form_history = store["form_history"].get(player_id, [])
    form_stats = _compute_form_from_history(form_history, surface)

    # H2H
    h2h_key = tuple(sorted([player_id, opponent_id]))
    h2h_data = store["h2h"].get(h2h_key, {"wins": {}, "surface_wins": {}})
    h2h = {
        "wins": h2h_data.get("wins", {}).get(player_id, 0),
        "losses": h2h_data.get("wins", {}).get(opponent_id, 0),
        "surface_wins": dict(h2h_data.get("surface_wins", {}).get(player_id, {})),
        "surface_losses": dict(h2h_data.get("surface_wins", {}).get(opponent_id, {})),
    }

    # Physical
    player_info = store["players"].get(player_id, {})
    height = player_info.get("height", 0)
    if height == 0:
        height = 180.0
    hand = player_info.get("hand", "R")

    # Age
    dob = player_info.get("dob", "")
    age = 25.0
    if dob and len(dob) >= 8:
        try:
            from datetime import datetime
            dob_dt = datetime.strptime(dob[:8], "%Y%m%d")
            match_dt = datetime.strptime(date_str[:8], "%Y%m%d")
            age = (match_dt - dob_dt).days / 365.25
        except (ValueError, TypeError):
            pass

    # Rankings
    rankings_list = store["rankings"].get(player_id, [])
    from build_feature_store import get_peak_rank, get_rank_momentum, get_ranking_at_date
    rank, points = get_ranking_at_date(rankings_list, date_str)
    momentum = get_rank_momentum(rankings_list, date_str)
    peak = get_peak_rank(rankings_list, date_str)

    # Fatigue
    schedule = store["schedule"].get(player_id, [])
    fatigue = _compute_fatigue(schedule, date_str)

    return {
        "player_id": player_id,
        "elo": elo,
        "surface_elo": surface_elo_dict,
        "serve": serve_stats,
        "form": form_stats,
        "h2h": {opponent_id: h2h},
        "physical": {"height": height, "age": age, "hand": hand},
        "ranking": {"rank": rank, "points": points, "momentum": momentum, "peak": peak},
        "fatigue": fatigue,
    }


def _compute_serve_from_history(serve_history):
    """Compute serve stats from stored history list."""
    if not serve_history:
        return {
            "ace_rate": 0.05, "first_serve_pct": 0.60,
            "first_serve_won": 0.70, "second_serve_won": 0.50,
            "bp_save_rate": 0.60, "df_rate": 0.03,
            "serve_dominance": 0.0,
        }
    from collections import defaultdict
    total_weight = 0.0
    stats = defaultdict(float)
    for i, s in enumerate(reversed(serve_history[-20:])):
        w = 0.95 ** i
        total_weight += w
        for key in ["ace_rate", "first_serve_pct", "first_serve_won",
                    "second_serve_won", "bp_save_rate", "df_rate"]:
            stats[key] += s.get(key, 0.0) * w
    if total_weight > 0:
        for key in stats:
            stats[key] /= total_weight
    stats["serve_dominance"] = (
        stats["first_serve_won"] * 0.4 + stats["ace_rate"] * 0.3 - stats["df_rate"] * 0.3
    )
    return dict(stats)


def _compute_form_from_history(form_history, surface):
    """Compute form from stored history list."""
    if not form_history:
        return {"last_10": 0.5, "last_20": 0.5, "surface": {}, "weighted": 0.5,
                "upset_rate": 0.0, "momentum": 0.0}

    recent_10 = form_history[-10:]
    recent_20 = form_history[-20:]
    last_10 = sum(h[1] for h in recent_10) / len(recent_10)
    last_20 = sum(h[1] for h in recent_20) / len(recent_20)

    surface_form = {}
    for surf in ["Hard", "Clay", "Grass", "Carpet"]:
        s_matches = [h for h in form_history if h[2] == surf][-20:]
        surface_form[surf] = sum(h[1] for h in s_matches) / len(s_matches) if s_matches else 0.5

    weighted = 0.0
    tw = 0.0
    for i, h in enumerate(reversed(recent_20)):
        w = 0.95 ** i
        weighted += h[1] * w
        tw += w
    weighted = weighted / tw if tw > 0 else 0.5

    upsets = [h for h in recent_20 if h[3]]
    upset_rate = len(upsets) / max(len(recent_20), 1)

    momentum = 0.0
    if len(form_history) >= 10:
        last5 = sum(h[1] for h in form_history[-5:]) / 5
        prev5 = sum(h[1] for h in form_history[-10:-5]) / 5
        momentum = last5 - prev5

    return {"last_10": last_10, "last_20": last_20, "surface": surface_form,
            "weighted": weighted, "upset_rate": upset_rate, "momentum": momentum}


def _compute_fatigue(schedule, date_str):
    """Compute fatigue from schedule list."""
    from datetime import datetime, timedelta
    if not schedule or not date_str:
        return {"days_since_last": 14, "matches_14d": 3}
    try:
        dt = datetime.strptime(date_str[:8], "%Y%m%d")
    except ValueError:
        return {"days_since_last": 14, "matches_14d": 3}

    last_dates = []
    for d in schedule:
        if d < date_str[:8]:
            try:
                last_dates.append(datetime.strptime(d[:8], "%Y%m%d"))
            except ValueError:
                pass

    if last_dates:
        days_since = (dt - last_dates[-1]).days
    else:
        days_since = 30

    cutoff = dt - timedelta(days=14)
    matches_14d = sum(1 for d in last_dates if d >= cutoff)

    return {"days_since_last": days_since, "matches_14d": matches_14d}


def build_training_data(*, observed_only=False):
    """Build and save training/test datasets."""
    print("Loading feature store...")
    if observed_only:
        store = {}
        hist_X, hist_y, hist_meta = [], [], []
    else:
        store = load_trusted_pickle(STORE_FILE, MODEL_DIR)
        hist_X, hist_y, hist_meta = build_historical_samples(store)

    # Build API samples
    print("\nBuilding API samples...")
    api_X, api_y, api_meta = build_api_samples(store)

    # Combine in date order so positional splits downstream stay chronological
    all_X = hist_X + api_X
    all_y = hist_y + api_y
    all_meta = hist_meta + api_meta
    order = chronological_order([m["date"] for m in all_meta])
    all_X = [all_X[i] for i in order]
    all_y = [all_y[i] for i in order]
    all_meta = [all_meta[i] for i in order]

    print(f"\nTotal samples: {len(all_X)}")

    # Temporal split
    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.float32)

    # Test rows need opening odds; holdout-period rows without them are dropped
    # (a closing quote carries information from after the open).
    dates = [m["date"] for m in all_meta]
    train_mask = np.array([d < "20260301" for d in dates], dtype=bool)
    test_mask = np.array([is_holdout(m) for m in all_meta], dtype=bool)
    if observed_only:
        cutoff = timestamp("2026-03-01T00:00:00Z")
        train_mask &= np.array([bool(m.get("opening_observed_at") and m.get("result_observed_at")
                                     and timestamp(m["result_observed_at"]) < cutoff)
                                for m in all_meta], dtype=bool)
        test_mask &= np.array([bool(m.get("opening_observed_at") and m.get("result_observed_at")
                                    and timestamp(m["opening_observed_at"]) >= cutoff)
                               for m in all_meta], dtype=bool)
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Need eligible observations in both the training and holdout windows")

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"Train: {len(X_train)} (< 2026-03-01)")
    print(f"Test:  {len(X_test)} (>= 2026-03-01, opening odds only)")
    print(f"Home win rate (train): {y_train.mean():.3f}")
    print(f"Home win rate (test):  {y_test.mean():.3f}")

    # Check for NaN
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"WARNING: {nan_count} NaN values in features, replacing with 0")
        X_train = np.nan_to_num(X_train, 0.0)
        X_test = np.nan_to_num(X_test, 0.0)

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.save(os.path.join(MODEL_DIR, "train_X.npy"), X_train)
    np.save(os.path.join(MODEL_DIR, "train_y.npy"), y_train)
    np.save(os.path.join(MODEL_DIR, "test_X.npy"), X_test)
    np.save(os.path.join(MODEL_DIR, "test_y.npy"), y_test)

    # Save meta
    train_meta = [m for m, mask in zip(all_meta, train_mask) if mask]
    test_meta = [m for m, mask in zip(all_meta, test_mask) if mask]
    with open(os.path.join(MODEL_DIR, "train_meta.json"), "w") as f:
        json.dump(train_meta, f)
    with open(os.path.join(MODEL_DIR, "test_meta.json"), "w") as f:
        json.dump(test_meta, f)

    # Save feature names
    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w") as f:
        json.dump(FEATURE_NAMES, f)

    print("\nSaved to model/train_X.npy, train_y.npy, test_X.npy, test_y.npy")
    print(f"Feature names: model/feature_names.json ({NUM_FEATURES} features)")

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observed-only", action="store_true", help="require timestamped quotes and results")
    build_training_data(observed_only=parser.parse_args().observed_only)
