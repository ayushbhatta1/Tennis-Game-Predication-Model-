# Tennis match research

This Flask application compares opening-market predictions with optional trained models for ATP and WTA matches. Use the backtest page to inspect settled matches, calibration, the odds model on the same matches each model scored, and simulated book returns.

## Run locally

Use Python 3.12. The basic app and replay tests use Flask, requests, python-dotenv, python-dateutil, NumPy and CPU PyTorch. The full requirements also install the optional model trainers.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
python app.py
```

Open http://127.0.0.1:5050/backtest. The read-only JSON endpoint accepts a range such as `/api/backtest?period=1month`. Month and year windows are relative to the request date. With no usable SportsGameOdds key, the backtester reads available local monthly caches; an empty period displays an empty state. Cached coverage can be sparse.

## Configuration and data

Copy `.env.example` to `.env` and set `SGO_API_KEY` locally for authenticated event downloads. `ODDS_API_KEY` belongs to the separate odds scraper. Both templates use the placeholder `API_ key`. Historical events under `cache/` and model artifacts under `model/` are local. Load only trusted checkpoints and pickle files. Rotate previously exposed credentials at the issuer.

The backtester reads monthly event snapshots, selects completed, noncancelled matches with opening fair odds for both sides, and scores a match once per known event ID. New monthly fetches reach the last page before publishing a cache. Validate the coverage of caches produced by older versions. Unavailable opening book quotes cannot contribute a later price to a replay.

## Model evaluation

Run `python nn_model.py` with dated ATP/WTA event files in `cache/events_*.json`. Training uses matches before February 2026, including closing quotes where opening data is unavailable. February opening quotes determine checkpoint selection; matches from March 1 onward with opening quotes form the holdout. Normalization is fitted only on training records. A run needs observations in every partition. The checkpoint bundles weights, normalization and its holdout boundary. Legacy checkpoints can still serve live predictions.

The NN trainer reports a matched opening-favorite baseline and calibration using the served probability transform. The backtest also reports an odds-model comparator on each model's scored matches. Mega replay uses opening-market features and omits final-state player history. Parlay returns are simulated from available opening quotes. Multi-book timestamps, executable fills, limits, fees, and settlement differences can all change realized returns. Records without a stable event ID cannot be deduplicated by ID. The repository contains no production training set or trained models.

## Verification and next steps

The offline tests include late sportsbook quotes, incomplete month downloads, chronological boundaries, a synthetic two-epoch fit/reload, live and duplicate events, and a leap-year date window. These fixtures verify program behavior. Measuring predictive performance requires a licensed, timestamped data set and independently validated training artifacts. A next step is a series of walk-forward evaluations with uncertainty estimates across multiple tournaments.

See LICENSE for the project license.
