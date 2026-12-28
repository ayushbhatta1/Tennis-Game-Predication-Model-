"""
Neural Network Tennis Match Predictor

Trains a neural network on historical match data with features extracted
from odds markets, then predicts upcoming matches.
"""

import argparse
import glob
import json
import os
import tempfile
from datetime import date

import numpy as np

from tournament_replay import artifact_metadata, event_times, observed_event, result_label, timestamp


# Feature extraction
def american_to_prob(odds_str):
    try:
        odds = int(odds_str)
    except (ValueError, TypeError):
        return None
    if odds < 0:
        return abs(odds) / (abs(odds) + 100)
    elif odds > 0:
        return 100 / (odds + 100)
    return 0.5


def extract_features(event, use_opening=False):
    """
    Extract feature vector from a single event.

    Args:
        use_opening: If True, use openFairOdds/openBookOdds (pre-match).
    """
    odds = event.get("odds", {})
    if not odds:
        return None

    hml = odds.get("points-home-game-ml-home", {})
    aml = odds.get("points-away-game-ml-away", {})

    if not hml or not aml:
        return None

    # Core moneyline features - use opening or closing
    if use_opening:
        home_fair = american_to_prob(hml.get("openFairOdds"))
        away_fair = american_to_prob(aml.get("openFairOdds"))
        home_book = american_to_prob(hml.get("openBookOdds"))
        away_book = american_to_prob(aml.get("openBookOdds"))
    else:
        home_fair = american_to_prob(hml.get("fairOdds"))
        away_fair = american_to_prob(aml.get("fairOdds"))
        home_book = american_to_prob(hml.get("bookOdds"))
        away_book = american_to_prob(aml.get("bookOdds"))

    if home_fair is None or away_fair is None:
        return None

    # Normalize fair probs
    total_fair = home_fair + away_fair
    if total_fair > 0:
        home_fair_norm = home_fair / total_fair
        away_fair_norm = away_fair / total_fair
    else:
        return None

    # Vig
    home_book_safe = home_book if home_book else home_fair_norm
    away_book_safe = away_book if away_book else away_fair_norm
    vig_home = home_book_safe - home_fair_norm

    # Opening odds
    open_home_fair = american_to_prob(hml.get("openFairOdds"))
    if open_home_fair is not None:
        open_total = open_home_fair + (american_to_prob(aml.get("openFairOdds")) or (1 - open_home_fair))
        open_home_norm = open_home_fair / open_total if open_total > 0 else home_fair_norm
        movement = home_fair_norm - open_home_norm
    else:
        open_home_norm = home_fair_norm
        movement = 0.0

    # Bookmaker data
    bk_data = hml.get("byBookmaker", {})
    bookmaker_odds_field = "openOdds" if use_opening else "odds"
    bk_probs = []
    for bd in bk_data.values():
        p = american_to_prob(bd.get(bookmaker_odds_field))
        if p:
            bk_probs.append(p)
    num_bookmakers = len(bk_probs) if use_opening else len(bk_data)

    if bk_probs:
        bk_spread = max(bk_probs) - min(bk_probs)
    else:
        bk_spread = 0.0

    # League
    league = 1.0 if event.get("leagueID") == "ATP" else 0.0

    # Favorite margin
    fav_margin = abs(home_fair_norm - away_fair_norm)

    # Helper: pick opening or closing odds for secondary markets
    def get_odds_val(market_key):
        mkt = odds.get(market_key, {})
        if use_opening:
            # Strict: only use opening odds, no fallback to closing
            return american_to_prob(mkt.get("openFairOdds"))
        return american_to_prob(mkt.get("fairOdds"))

    # Spread (games)
    games_sp_prob = get_odds_val("games-home-game-sp-home")
    if games_sp_prob is None:
        games_sp_prob = 0.5

    # Total games over/under
    total_ou_prob = get_odds_val("games-all-game-ou-over")
    if total_ou_prob is None:
        total_ou_prob = 0.5

    # 1st set moneyline
    set1_home_prob = get_odds_val("points-home-1s-ml-home")
    set1_away_prob = get_odds_val("points-away-1s-ml-away")
    if set1_home_prob is None:
        set1_home_prob = home_fair_norm
    if set1_away_prob is None:
        set1_away_prob = away_fair_norm
    s1_total = set1_home_prob + set1_away_prob
    if s1_total > 0:
        set1_home_prob /= s1_total
        set1_away_prob /= s1_total

    # Sets over/under
    sets_ou_prob = get_odds_val("points-all-game-ou-over")
    if sets_ou_prob is None:
        sets_ou_prob = 0.5

    # Player games
    home_games_prob = get_odds_val("games-home-game-ou-over")
    away_games_prob = get_odds_val("games-away-game-ou-over")
    if home_games_prob is None:
        home_games_prob = 0.5
    if away_games_prob is None:
        away_games_prob = 0.5
    player_games_diff = home_games_prob - away_games_prob

    features = np.array([
        home_fair_norm,         # 0
        away_fair_norm,         # 1
        home_book_safe,         # 2
        away_book_safe,         # 3
        vig_home,               # 4
        games_sp_prob,          # 5
        total_ou_prob,          # 6
        set1_home_prob,         # 7
        set1_away_prob,         # 8
        min(num_bookmakers / 30, 1.0),  # 9 normalized
        bk_spread,              # 10
        league,                 # 11
        fav_margin,             # 12
        open_home_norm,         # 13
        movement,               # 14
        games_sp_prob,          # 15
        total_ou_prob,          # 16
        player_games_diff,      # 17
    ], dtype=np.float32)

    return features


def determine_winner(event):
    """Return 1 if home won, 0 if away won, None if unknown."""
    return result_label(event)


def load_dataset():
    """Load all cached events and extract features + labels."""
    cache_dir = os.path.join(os.path.dirname(__file__), "cache")
    files = sorted(glob.glob(os.path.join(cache_dir, "events_*.json")))

    X = []
    y = []
    meta = []

    seen_ids = set()

    # Two datasets: one with opening odds (honest), one with all data
    for filepath in files:
        with open(filepath) as f:
            events = json.load(f)

        for event in events:
            status = event.get("status", {})
            if not status.get("completed") or status.get("cancelled"):
                continue

            winner = determine_winner(event)
            if winner is None:
                continue

            odds_obj = event.get("odds", {})
            hml = odds_obj.get("points-home-game-ml-home", {})
            has_opening = bool(hml.get("openFairOdds"))

            # Use opening odds where available, closing otherwise
            snapshot = observed_event(event)
            if snapshot is not None:
                has_opening = True
            features = extract_features(snapshot or event, use_opening=has_opening)
            if features is None:
                continue

            event_id = event.get("eventID")
            if event_id and event_id in seen_ids:
                continue
            quoted, settled = event_times(event) if snapshot else (None, None)
            try:
                event_day = timestamp(status["startsAt"]).date().isoformat()
            except (KeyError, TypeError, ValueError):
                continue
            if event_id:
                seen_ids.add(event_id)
            X.append(features)
            y.append(winner)
            meta.append({
                "home": event["teams"]["home"]["names"]["long"],
                "away": event["teams"]["away"]["names"]["long"],
                "league": event.get("leagueID"),
                "date": event_day,
                "event_id": event_id,
                "winner": winner,
                "features": features.tolist() if snapshot is not None else None,
                "opening_observed_at": quoted.isoformat() if has_opening and quoted else None,
                "result_observed_at": settled.isoformat() if settled else None,
                "has_opening": has_opening,
            })

    return np.array(X), np.array(y), meta


VALIDATION_START = "2026-02-01"
HOLDOUT_START = "2026-03-01"


def served_probability(raw):
    """Apply the same temperature and bounds used by the prediction service."""
    logit = np.log((raw + 1e-6) / (1 - raw + 1e-6))
    return np.clip(1 / (1 + np.exp(-logit / 2.0)), 0.05, 0.95)


def chronological_split(meta, *, observed_only=False):
    """Require dated matches and reserve opening quotes for forward evaluation."""
    train, validation, holdout = [], [], []
    for i, match in enumerate(meta):
        try:
            day = date.fromisoformat(match["date"]).isoformat()
        except (KeyError, ValueError, TypeError):
            continue
        if observed_only:
            try:
                opening = timestamp(match["opening_observed_at"])
                result = timestamp(match["result_observed_at"])
            except (ValueError, KeyError, TypeError):
                continue
            if not match.get("event_id") or not match["has_opening"] or result <= opening:
                continue
            validation_at = timestamp(VALIDATION_START + "T00:00:00Z")
            holdout_at = timestamp(HOLDOUT_START + "T00:00:00Z")
            if day < VALIDATION_START and result >= validation_at:
                continue
            if VALIDATION_START <= day < HOLDOUT_START and (opening < validation_at or result >= holdout_at):
                continue
            if day >= HOLDOUT_START and opening < holdout_at:
                continue
        if day < VALIDATION_START:
            train.append(i)
        elif match["has_opening"]:
            (validation if day < HOLDOUT_START else holdout).append(i)
    if not train or not validation or not holdout:
        raise ValueError("Need dated training matches before February 2026, "
                         "opening quotes in February, and opening quotes from March onward.")
    return train, validation, holdout


def train_model(*, model_dir=None, epochs=200, observed_only=False):
    """Select an epoch on February validation loss, then evaluate the March holdout."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from nn_predict import TennisNet

    torch.manual_seed(42)
    X, y, meta = load_dataset()
    train, validation, holdout = chronological_split(meta, observed_only=observed_only)
    scope = "observed opening and settlement" if observed_only else "exploratory date-only split"
    print(f"Evaluation scope: {scope}")
    X_train, y_train = X[train], y[train]
    X_valid, y_valid = X[validation], y[validation]
    X_test, y_test = X[holdout], y[holdout]
    print(f"Training {len(train)} | validation {len(validation)} | holdout {len(holdout)}")

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    X_train_norm = (X_train - mean) / std
    X_valid_norm = torch.FloatTensor((X_valid - mean) / std)
    valid_targets = torch.FloatTensor(y_valid).unsqueeze(1)
    X_test_norm = (X_test - mean) / std

    model = TennisNet(X_train_norm.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.BCELoss()

    # Convert to tensors
    X_t = torch.FloatTensor(X_train_norm)
    y_t = torch.FloatTensor(y_train).unsqueeze(1)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Train
    print("\nTraining neural network...")
    best_loss = float("inf")
    patience = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(X_valid_norm), valid_targets).item()
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: train loss {avg_loss:.4f}, validation loss {validation_loss:.4f}")

        if validation_loss < best_loss - 0.001:
            best_loss = validation_loss
            patience = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 20:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Load best model
    model.load_state_dict(best_state)
    model.eval()

    # Final evaluation
    with torch.no_grad():
        # Holdout, first accessed after checkpoint selection
        test_probs = served_probability(model(torch.FloatTensor(X_test_norm)).numpy().flatten())
        test_preds = test_probs > 0.5
        test_acc = (test_preds == y_test).mean()

        # Train accuracy
        train_probs = model(torch.FloatTensor(X_train_norm)).numpy().flatten()
        train_acc = ((train_probs > 0.5) == y_train).mean()

    # Baseline comparison (just using fair odds prob > 0.5)
    baseline_test = (X_test[:, 0] > 0.5) == y_test
    baseline_acc = baseline_test.mean()
    # Calibration
    calibration = {}
    for bucket_name, lo, hi in [("50-60", 0.5, 0.6), ("60-70", 0.6, 0.7),
                                  ("70-80", 0.7, 0.8), ("80-90", 0.8, 0.9),
                                  ("90-100", 0.9, 1.01)]:
        # Use winner prob (max of home/away prob)
        winner_probs = np.maximum(test_probs, 1 - test_probs)
        mask = (winner_probs >= lo) & (winner_probs < hi)
        if mask.sum() > 0:
            # Did the predicted winner actually win?
            predicted_home = test_probs > 0.5
            correct = predicted_home == y_test
            calibration[bucket_name] = {
                "total": int(mask.sum()),
                "correct": int(correct[mask].sum()),
                "actual_pct": round(correct[mask].mean() * 100, 1),
                "avg_predicted_pct": round(winner_probs[mask].mean() * 100, 1),
            }
        else:
            calibration[bucket_name] = {"total": 0, "correct": 0, "actual_pct": 0, "avg_predicted_pct": 0}

    results = {
        "scope": scope,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "honest_test_size": len(X_test),
        "validation_size": len(X_valid),
        "train_acc": round(train_acc * 100, 1),
        "test_acc": round(test_acc * 100, 1),
        "honest_acc": round(test_acc * 100, 1),
        "baseline_acc": round(baseline_acc * 100, 1),
        "baseline_honest_acc": round(baseline_acc * 100, 1),
        "improvement": round((test_acc - baseline_acc) * 100, 1),
        "calibration": calibration,
        "num_features": X_train.shape[1],
    }

    # Publish weights, normalization and the holdout boundary together.
    model_dir = model_dir or os.path.join(os.path.dirname(__file__), "model")
    os.makedirs(model_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=model_dir, delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save({"state_dict": model.state_dict(), "mean": torch.tensor(mean),
                    "std": torch.tensor(std), "holdout_start": HOLDOUT_START,
                    "replay_metadata": artifact_metadata([meta[i] for i in train + validation]) if observed_only else None}, tmp_path)
        os.replace(tmp_path, os.path.join(model_dir, "tennis_nn.pt"))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    print(f"Holdout accuracy: {test_acc:.1%}; matched opening-favorite baseline: {baseline_acc:.1%}")

    return results, model, mean, std


def predict_match(event, model=None, mean=None, std=None):
    """Predict a single match using the trained NN."""
    import torch
    if model is None:
        from nn_predict import load_nn_model
        model, mean, std = load_nn_model()
        if model is None:
            return None

    features = extract_features(event)
    if features is None:
        return None

    features_norm = (features - mean) / std
    with torch.no_grad():
        prob = model(torch.FloatTensor(features_norm).unsqueeze(0)).item()

    return {
        "home_win_prob": round(prob * 100, 1),
        "away_win_prob": round((1 - prob) * 100, 1),
        "predicted_winner": "home" if prob > 0.5 else "away",
        "confidence": round(abs(prob - 0.5) * 200, 1),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--observed-only", action="store_true", help="require and purge by quote and outcome observations")
    train_model(observed_only=cli.parse_args().observed_only)
