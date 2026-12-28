"""
Neural Network prediction interface for live matches.
Loads the trained model and predicts upcoming events.
"""

import os
from datetime import date

import torch
import torch.nn as nn

from nn_model import extract_features, served_probability
from safe_load import load_trusted_pickle
from tournament_replay import eligible_artifact, observed_event

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

_model = None
_mean = None
_std = None
_holdout_start = None


class TennisNet(nn.Module):
    def __init__(self, input_size=18, widths=(64, 32, 16)):
        super().__init__()
        layers = []
        for i, width in enumerate(widths):
            layers.extend([nn.Linear(input_size, width), nn.ReLU()])
            if i < 2:
                layers.append(nn.Dropout((0.3, 0.2)[i]))
            input_size = width
        self.net = nn.Sequential(*layers, nn.Linear(input_size, 1), nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


def load_nn_model():
    """Load the trained model (cached in memory)."""
    global _model, _mean, _std, _holdout_start

    if _model is not None:
        return _model, _mean, _std

    pt_path = os.path.join(MODEL_DIR, "tennis_nn.pt")
    params_path = os.path.join(MODEL_DIR, "norm_params.pkl")

    if not os.path.exists(pt_path):
        return None, None, None
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        weights = checkpoint["state_dict"]
        mean, std = checkpoint["mean"].numpy(), checkpoint["std"].numpy()
        holdout_start = checkpoint["holdout_start"]
    else:
        # Legacy pairs remain usable for live predictions from trusted artifacts.
        if not os.path.exists(params_path):
            return None, None, None
        params = load_trusted_pickle(params_path, MODEL_DIR)
        weights = checkpoint
        mean, std = params["mean"], params["std"]
        holdout_start = None

    widths = (48, 24) if weights["net.0.weight"].shape[0] == 48 else (64, 32, 16)
    model = TennisNet(len(mean), widths)
    model.load_state_dict(weights)
    model.eval()
    model.replay_metadata = checkpoint.get("replay_metadata")
    _model, _mean, _std, _holdout_start = model, mean, std, holdout_start
    return _model, _mean, _std


def nn_predict_event(event, *, use_opening=False):
    """
    Run NN prediction on a single event.
    Returns dict with home/away win probabilities, or None if can't predict.
    """
    model, mean, std = load_nn_model()
    if model is None:
        return None

    if use_opening:
        match_date = (event.get("status", {}).get("startsAt") or "")[:10]
        if not _holdout_start or not eligible_artifact(model.replay_metadata, event):
            return None
        event = observed_event(event)
        if event is None:
            return None
        try:
            if date.fromisoformat(match_date) < date.fromisoformat(_holdout_start):
                return None
        except (TypeError, ValueError):
            return None
    features = extract_features(event, use_opening=use_opening)
    if features is None:
        return None

    features_norm = (features - mean) / std
    with torch.no_grad():
        raw_prob = model(torch.FloatTensor(features_norm).unsqueeze(0)).item()

    home_prob = float(served_probability(raw_prob))

    return {
        "nn_home_prob": round(home_prob * 100, 1),
        "nn_away_prob": round((1 - home_prob) * 100, 1),
        "nn_winner": "home" if home_prob > 0.5 else "away",
        "nn_confidence": round(abs(home_prob - 0.5) * 200, 1),
    }
