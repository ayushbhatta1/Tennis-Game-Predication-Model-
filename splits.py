"""Chronological split helpers shared by the trainers and the evaluator.

Every split here orders rows by match date so that validation and test rows
always come after the rows a model is fitted on.
"""

import random

import numpy as np

SEED = 42
HOLDOUT_START = "20260301"  # compact YYYYMMDD, matches training meta


def seed_everything(seed=SEED):
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def chronological_order(dates):
    """Indices that sort rows by date; ties keep their original order."""
    return sorted(range(len(dates)), key=lambda i: dates[i])


def is_holdout(meta, start=HOLDOUT_START):
    """Holdout rows are on/after `start`; API rows also need opening odds,
    because a closing quote already reflects information from after the open."""
    if meta.get("date", "") < start:
        return False
    return meta.get("source") != "api" or bool(meta.get("has_opening"))


def temporal_validation_split(dates, val_frac=0.10):
    """Return (fit_idx, val_idx): the latest `val_frac` of rows by date form
    validation. Rows sharing the boundary date all go to validation so that
    no validation day is also seen in fitting."""
    order = chronological_order(dates)
    if len(order) < 2:
        raise ValueError("Need at least two dated rows for a validation split.")
    cut = max(1, min(len(order) - 1, int(len(order) * (1.0 - val_frac))))
    boundary = dates[order[cut]]
    fit_idx = [i for i in order if dates[i] < boundary]
    val_idx = [i for i in order if dates[i] >= boundary]
    if not fit_idx:
        raise ValueError("Validation split left no earlier rows to fit on.")
    return np.array(fit_idx), np.array(val_idx)
