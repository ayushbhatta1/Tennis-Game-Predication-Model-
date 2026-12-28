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
| `TENNIS_TRUST_UNLISTED_MODELS` | `safe_load.py` (every `.pkl` loader) | Set to `1` to load a `model/*.pkl` file that has no hash in `model/MANIFEST.sha256.json`, such as one trained before the manifest existed. Files outside `model/` and files whose hash changed are always refused. |

Never commit real keys. A SportsGameOdds key was committed to this repository's history
in the past; it must be treated as exposed and rotated at the provider.

## Data sources

External research data lives in git-ignored folders. The example directory contains only fictional observations.

- **SportsGameOdds API** — monthly event snapshots with opening and closing odds, cached
  as `cache/events_*.json` (`python fetch_everything.py`, or automatically by the backtester).
- **Jeff Sackmann's `tennis_atp` / `tennis_wta` CSVs** — match results, rankings and player
  data in `historical/` (download them yourself; respect their licence).
  `download_extra_data.py` clones the point-by-point repos into `data/`.
- **ESPN / The Odds API** — used only by the standalone `scrape_matches.py`.

## Reproduce a tournament replay

The tournament analysis needs only the Python standard library. Start with the bundled fictional exhibitions to verify the pipeline.

```sh
python tournament_replay.py examples/synthetic-observations.jsonl --output /tmp/example-replay.json
python app.py
# Visit http://127.0.0.1:5050/research?source=example
```

For real research, put licensed observations in `cache/observations.jsonl` and run `python tournament_replay.py cache/observations.jsonl`. The command atomically writes `model/tournament_replay.json`. The app reads it at `/research`. A generated report records the input SHA-256 and method version. Each JSONL row needs a unique event ID, tournament **edition**, two stable player IDs, zoned observation/start/result times, both opening American book prices and the settled winner. The example file is the field-level schema. Preserve actual quote capture and result availability times. Calendar dates and a field named “open” alone cannot establish when a forecaster saw a price.

```mermaid
flowchart TD
    A[Timestamped observations] --> B[Validate identities and times]
    B --> C[Opening-time player features]
    B --> D[Tournament-frozen Elo]
    C --> E[Eligible model replay]
    D --> F[Paired evaluation report]
    B --> G[Opening market probabilities]
    G --> F
    F --> H[Research dashboard]
```

For each tournament, ratings freeze at the earliest captured opening quote. Earlier results enter the ratings only after they were observed. The paired market comparator uses each match’s own opening price, which can occur later than the tournament cutoff. Tournaments without prior observations supply warm-up history. The JSON report contains pooled and per-tournament Brier score, log loss and accuracy, probability calibration and a seeded tournament-level bootstrap of the mean paired Brier difference. Overlapping or few tournaments limit the uncertainty estimate.

## Train optional models

```sh
python build_training_data.py --observed-only
python mega_xgb_trainer.py
python nn_model.py --observed-only
```

Training needs licensed event files in `cache/events_*.json`. Each certified sample needs a witnessed paired opening quote before start and a witnessed result after start. A matching ledger row or explicit observation timestamps on the cache record establish availability. Keep provenance for those timestamps. Historical model inputs use the two dated book prices. Provider fair estimates, per-book quotes and side markets can have different observation times. Historical player features come from strict identity, start and price joins or remain neutral. For coarse tournament-date historical records, the general training-data builder uses previously published rankings. The final mutable player store remains available to live prediction.

Historical parlay simulation groups only distinct matches whose paired prices were observed at the same first decision instant for the day. Settlement-only archives still have selection and execution limitations.

Opening-price NN and Mega XGBoost replay require schema-versioned metadata, a sample manifest fingerprint and a latest training/selection outcome that predates the replay quote. Earlier checkpoints remain usable for supported live flows. The other neural, boosted-tree, sequence and stacking experiments use legacy array/date workflows. Interpretation requires their own verified feature and artifact provenance, including out-of-fold base predictions for the stacker.

## Evidence and limitations

The repository contains no licensed timestamped tennis archive or trained production weights. The 16 invented records in the example produce one warm-up tournament and three scored tournaments with 12 matches. Eight warm parse-and-evaluate runs on this fixture took a median 11.1 ms on the development machine, including 1,000 tournament resamples. This demonstrates reproducibility and runtime on a small example. Accuracy, profitability and scalable serving with real data remain unverified.

[Desktop before](docs/screenshots/before-1280.png) · [Desktop research view](docs/screenshots/after-1280.png) · [Mobile before](docs/screenshots/before-390.png) · [Mobile research view](docs/screenshots/after-390.png)

## Run the app

```sh
python app.py          # http://127.0.0.1:5050
```

Pages: `/` (upcoming matches), `/backtest` (settled matches with opening odds, read-only
JSON at `/api/backtest?period=1month`), `/parlays`. The UI follows your system light/dark
setting. The backtest navigation also links to the tournament dashboard at `/research`. Load only checkpoints and pickle files you trust. Training scripts record each pickle's SHA-256 in `model/MANIFEST.sha256.json`, and loaders refuse pickles outside `model/` or missing from or not matching that manifest.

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

## Operating the research app

Bind the development server to loopback. Keep model uploads and observation files outside the web root, and install only trusted checkpoints because several legacy formats use pickle. The example environment uses the literal placeholder `"API_ key"`, which provider configuration treats as missing. PR checks scan added history with redaction and check resolved runtime packages against published PyPI advisories. Monthly scans inspect the current checkout. To reproduce or roll back a research result, retain the original input privately, record the Git revision and compare the input hash when regenerating. A failed validation does not overwrite an existing report. A deployment still needs authentication, bounded upstream work and a production WSGI server.

## Next research milestones

Collect forward-dated licensed quotes and independently timestamped settlements across multiple tournament editions. Freeze a dataset manifest, evaluate a locked model against the same opening market, then assess calibration on previously untouched events. Expand artifact provenance to additional model families before enabling them in historical comparisons.

## Responsible gambling

This is a research tool, not betting advice. Markets are hard to beat after the
bookmaker's margin, and parlays compound that margin. If you bet, only stake money you can
afford to lose. If gambling stops being fun, help is available at 1-800-GAMBLER (US) or
[ncpgambling.org](https://www.ncpgambling.org/).

See LICENSE for the project licence.
