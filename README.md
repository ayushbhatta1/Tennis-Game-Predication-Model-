# Tennis match research

A personal research project that compares opening-market probabilities for ATP and WTA
matches with trained models (neural networks, XGBoost/CatBoost/LightGBM, a sequence model
and a stacked ensemble). A small Flask app shows upcoming matches, a historical backtest
page and a parlay explorer. Every percentage it shows is a **model estimate**, not a
prediction you can rely on.

## Setup

Python 3.11+ (CI uses 3.13).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt   # add --extra-index-url https://download.pytorch.org/whl/cpu for CPU-only torch
python -m pip install pytest ruff
cp .env.example .env                        # then fill in keys locally; .env is git-ignored
```

Configuration is read from environment variables (or `.env`) by `config.py`:

| Variable | Used by | Notes |
| --- | --- | --- |
| `SPORTSGAMEODDS_API_KEY` | `app.py`, `backtester.py`, `fetch_everything.py` | `SGO_API_KEY` is still accepted. Without a key the app runs offline from `cache/`. |
| `ODDS_API_KEY` | `scrape_matches.py` | Optional. |
| `LOG_LEVEL` | app and parlay backtest | `INFO` by default. |

Never commit real keys. A SportsGameOdds key was committed to this repository's history
in the past; it must be treated as exposed and rotated at the provider.

## Data sources

Nothing below is bundled with the repository; all data lives in git-ignored folders.

- **SportsGameOdds API** — monthly event snapshots with opening and closing odds, cached
  as `cache/events_*.json` (`python fetch_everything.py`, or automatically by the backtester).
- **Jeff Sackmann's `tennis_atp` / `tennis_wta` CSVs** — match results, rankings and player
  data in `historical/` (download them yourself; respect their licence).
  `download_extra_data.py` clones the point-by-point repos into `data/`.
- **ESPN / The Odds API** — used only by the standalone `scrape_matches.py`.

## Train and evaluate

```sh
python build_feature_store.py     # rolling Elo/form/serve stats, snapshotted before each match
python build_training_data.py     # model/train_*.npy and model/test_*.npy
python mega_xgb_trainer.py        # and/or mega_gbm_trainer.py, mega_nn_trainer.py, mega_deep_trainer.py
python mega_ensemble.py
python evaluate.py                # all models vs. baselines on the holdout
```

How evaluation avoids leakage:

- Features for a match are computed only from matches before it (the feature store
  snapshots stats, then updates them; player sequences use earlier dates only).
- Rows are stored in date order. Training is everything before 2026-03-01; the holdout is
  2026-03-01 onward and only includes API matches with **opening** odds, because a closing
  quote already contains later information.
- Early stopping, checkpoint choice, ensemble weights and the stacking-vs-averaging choice
  use the latest ~10–15% of training dates, never the holdout. Seeds are fixed.
- `evaluate.py` prints accuracy, log loss and Brier score for every model next to three
  baselines: a coin flip, a higher-ranked-player model fitted on training rows only, and
  the opening market's no-vig probability (on matches that have odds).
- `nn_model.py` has its own chronological split (train before February 2026, validate on
  February opening odds, test from March) and reports a matched opening-favourite baseline.

Known limitation: trainers refit some base models on all training rows before saving, so
the ensemble's stacking slice can contain in-sample base predictions. Treat the ensemble's
holdout numbers as the honest ones, not its stacking-slice numbers.

## Results

No metrics are published here. On 2026-12-09, `python evaluate.py` could not run because
the repository contains no data or trained models (`model/test_X.npy` does not exist), and
no earlier figures could be reproduced. Run the pipeline above on your own licensed data to
produce numbers, and report them together with the baselines and the date range.

## Run the app

```sh
python app.py          # http://127.0.0.1:5050
```

Pages: `/` (upcoming matches), `/backtest` (settled matches with opening odds, read-only
JSON at `/api/backtest?period=1month`), `/parlays`. The UI follows your system light/dark
setting and has a toggle. Load only checkpoints and pickle files you trust.

## Tests and lint

```sh
python -m pytest -q
ruff check .
```

Tests are offline and use synthetic fixtures. They check program behaviour (chronological
splits, no future data in features, opening-odds replay, cache handling), not predictive
performance. GitHub Actions runs ruff and pytest on pushes to `main` and on pull requests.

## Limitations

- Odds data is sparse in places, and replays assume opening prices could actually be bet;
  real fills, limits, fees and settlement rules differ.
- Live API matches get `Hard` surface and generic round/level values because the feed does
  not always expose them.
- Backtests and parlay simulations are on historical data and say nothing certain about
  future matches.

## Responsible gambling

This is a research tool, not betting advice. Markets are hard to beat after the
bookmaker's margin, and parlays compound that margin. If you bet, only stake money you can
afford to lose. If gambling stops being fun, help is available at 1-800-GAMBLER (US) or
[ncpgambling.org](https://www.ncpgambling.org/).

See LICENSE for the project licence.
