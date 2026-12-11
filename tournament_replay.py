"""Walk forward by tournament using only outcomes observable at the fold boundary."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import mean

SCHEMA = 1
DEFAULT_LEDGER = Path(__file__).parent / "cache" / "observations.jsonl"
DEFAULT_REPORT = Path(__file__).parent / "model" / "tournament_replay.json"


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("expected a timestamp with a UTC offset")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps require a UTC offset")
    return parsed.astimezone(timezone.utc)


def implied(odds):
    if type(odds) is not int or abs(odds) < 100:
        raise ValueError("opening book quotes must be integer American odds")
    return 100 / (odds + 100) if odds > 0 else -odds / (100 - odds)


@dataclass(frozen=True)
class Match:
    event_id: str
    tournament: str
    home: str
    away: str
    quoted: datetime
    start: datetime
    settled: datetime
    home_won: bool
    market: float
    home_odds: int
    away_odds: int


def read_archive(path):
    rows, seen = [], set()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                ids = [row[k] for k in ("event_id", "tournament", "home_id", "away_id")]
                if not all(isinstance(s, str) and s.strip() and s.strip() == s for s in ids):
                    raise ValueError("event, tournament edition and player IDs must be nonempty strings")
                if ids[0] in seen or ids[2] == ids[3]:
                    raise ValueError("duplicate event or identical players")
                quote, start, settled = (timestamp(row[k]) for k in
                                        ("opening_observed_at", "starts_at", "result_observed_at"))
                if not quote < start <= settled:
                    raise ValueError("expected opening observation before start, and result at or after start")
                if row["winner"] not in ("home", "away"):
                    raise ValueError("expected home or away winner")
                a, b = row["opening_home_odds"], row["opening_away_odds"]
                home, away = implied(a), implied(b)
                rows.append(Match(*ids, quote, start, settled, row["winner"] == "home",
                                  home / (home + away), a, b))
                seen.add(ids[0])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError("the observation archive is empty")
    return rows, digest.hexdigest()


class Ratings:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(lambda: deque(maxlen=20))
        self.n = 0

    def probability(self, home, away):
        return 1 / (1 + 10 ** ((self.elo[away] - self.elo[home]) / 400))

    def record(self, match):
        delta = 32 * (match.home_won - self.probability(match.home, match.away))
        self.elo[match.home] += delta
        self.elo[match.away] -= delta
        self.form[match.home].append(int(match.home_won))
        self.form[match.away].append(int(not match.home_won))
        self.n += 1

    def features(self, player):
        form = list(self.form[player])
        if not form:
            return {}
        return {"player_id": player, "elo": self.elo[player],
                "form": {"last_10": mean(form[-10:]), "last_20": mean(form)}}


def states_at(rows, boundaries):
    """Yield mutable state at increasing cutoffs. Copy features before advancing."""
    outcomes = iter(sorted(rows, key=lambda m: (m.settled, m.event_id)))
    next_result = next(outcomes, None)
    history = Ratings()
    for cutoff, key in sorted(boundaries):
        while next_result is not None and next_result.settled < cutoff:
            history.record(next_result)
            next_result = next(outcomes, None)
        yield key, history


class FeatureArchive:
    """Frozen player features at each specific opening snapshot."""
    def __init__(self, rows):
        self.matches = {m.event_id: m for m in rows}
        self.snapshots = {}
        for key, state in states_at(rows, [(m.quoted, m.event_id) for m in rows]):
            match = self.matches[key]
            self.snapshots[key] = state.features(match.home), state.features(match.away)

    def observation(self, event):
        """Reject a stale or mismatched event/market join before reusing history."""
        match = self.matches.get(event.get("eventID"))
        if not match:
            return None
        try:
            teams, odds = event["teams"], event["odds"]
            if (teams["home"]["teamID"], teams["away"]["teamID"]) != (match.home, match.away):
                return None
            if timestamp(event["status"]["startsAt"]) != match.start:
                return None
            if event.get("opening_observed_at") and timestamp(event["opening_observed_at"]) != match.quoted:
                return None
            if event.get("result_observed_at") and timestamp(event["result_observed_at"]) != match.settled:
                return None
            for side, price in (("home", match.home_odds), ("away", match.away_odds)):
                raw = odds[f"points-{side}-game-ml-{side}"]["openBookOdds"]
                if int(str(raw)) != price:
                    return None
        except (KeyError, ValueError, TypeError):
            return None
        return match

    def joined(self, event):
        match = self.observation(event)
        return self.snapshots[match.event_id] if match else ({}, {})


@lru_cache(maxsize=1)
def _cached_archive(path, mtime_ns, size):
    return FeatureArchive(read_archive(path)[0])


def local_archive(path=DEFAULT_LEDGER):
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return None
    return _cached_archive(path, stat.st_mtime_ns, stat.st_size)


def event_times(event):
    """Read explicit collection timestamps or use a matching observation from disk."""
    archive = local_archive()
    match = archive.observation(event) if archive else None
    if match:
        return match.quoted, match.settled
    if archive and event.get("eventID") in archive.matches:
        return None, None
    try:
        start = timestamp(event["status"]["startsAt"])
        quoted = timestamp(event["opening_observed_at"])
        if quoted >= start:
            return None, None
        settled = timestamp(event["result_observed_at"]) if event.get("result_observed_at") else None
        return quoted, settled if settled and settled >= start else None
    except (KeyError, TypeError, ValueError):
        return None, None


def result_label(event):
    """Read a complete, nonnegative pair of scores from the settled feed."""
    teams, results = event.get("teams") or {}, event.get("results") or {}
    for record, field in [(teams, "score"), (results.get("game") or {}, "points"),
                          (results.get("reg") or {}, "points")]:
        try:
            scores = [int(str(record[side][field])) for side in ("home", "away")]
        except (TypeError, ValueError, KeyError):
            continue
        if min(scores) >= 0 and scores[0] != scores[1]:
            return int(scores[0] > scores[1])
    return None


def observed_event(event):
    """Project a dated paired opening quote onto the two moneyline inputs.

    The archive does not date individual bookmaker, provider fair or prop signals.
    Existing feature extractors normalize the raw two-sided input to remove vig.
    """
    quote, _ = event_times(event)
    if quote is None:
        return None
    odds = {}
    try:
        ids = [event["eventID"], event["teams"]["home"]["teamID"], event["teams"]["away"]["teamID"]]
        if not all(isinstance(i, str) and i.strip() for i in ids) or ids[1] == ids[2]:
            return None
        archive = local_archive()
        observation = archive.observation(event) if archive else None
        winner = result_label(event)
        if observation and winner is not None and winner != observation.home_won:
            return None
        for side in ("home", "away"):
            key = f"points-{side}-game-ml-{side}"
            price = event["odds"][key]["openBookOdds"]
            implied(int(str(price)))
            odds[key] = {"openBookOdds": price, "openFairOdds": price}
    except (KeyError, ValueError, TypeError):
        return None
    return {**event, "odds": odds}


def artifact_metadata(meta):
    """Fingerprint the exact sample manifest and its latest observed label."""
    encoded = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    complete = bool(meta) and all(m.get("result_observed_at") and m.get("opening_observed_at") for m in meta)
    last = max(timestamp(m["result_observed_at"]) for m in meta) if complete else None
    return {"schema_version": SCHEMA, "sample_count": len(meta),
            "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
            "last_result_observed_at": last.isoformat() if last else None}


def eligible_artifact(metadata, event):
    if (not isinstance(metadata, dict) or metadata.get("schema_version") != SCHEMA
            or type(metadata.get("sample_count")) is not int or metadata["sample_count"] <= 0
            or not isinstance(metadata.get("manifest_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", metadata["manifest_sha256"])):
        return False
    observed, _ = event_times(event)
    try:
        return observed is not None and timestamp(metadata.get("last_result_observed_at")) < observed
    except (ValueError, TypeError):
        return False


def metrics(cases):
    ys, ps = zip(*cases, strict=True)
    return {"n": len(ps), "brier": mean((p-y)**2 for y,p in cases),
            "log_loss": -mean(math.log(max(1e-15, p if y else 1-p)) for y,p in cases),
            "accuracy": mean((p > .5) == y for y,p in cases),
            "mean_home_probability": mean(ps), "home_win_fraction": mean(ys)}


def evaluate(rows, digest):
    tournaments = defaultdict(list)
    for m in rows:
        tournaments[m.tournament].append(m)
    starts = [(min(m.quoted for m in matches), name) for name, matches in tournaments.items()]
    folds, cold, paired, pooled = [], [], [], {"elo": [], "market": []}
    for name, state in states_at(rows, starts):
        matches = tournaments[name]
        if state.n == 0:
            cold.append(name)
            continue
        elo, market = [], []
        for m in matches:
            elo.append((m.home_won, state.probability(m.home, m.away)))
            market.append((m.home_won, m.market))
        scores = {"elo": metrics(elo), "market": metrics(market)}
        paired.append(scores["elo"]["brier"] - scores["market"]["brier"])
        for key, cases in (("elo", elo), ("market", market)):
            pooled[key].extend(cases)
        folds.append({"tournament": name, "cutoff": min(m.quoted for m in matches).isoformat(),
                      "earlier_results": state.n, **scores})
    # Resample tournaments so multiple matches from the same event stay together.
    interval = None
    if len(paired) >= 2:
        rng = random.Random(42)
        draws = sorted(mean(rng.choices(paired, k=len(paired))) for _ in range(1000))
        interval = [draws[24], draws[974]]
    return {"schema_version": SCHEMA, "method": "tournament-frozen-elo-k32-v1",
            "input_sha256": digest, "input_rows": len(rows), "cold_start_folds": cold,
            "folds": folds, "pooled": {k: metrics(v) for k,v in pooled.items() if v},
            "calibration": {k: [{"bin": i, **metrics(group)} for i in range(5)
                                 if (group := [(y,p) for y,p in v if min(4, int(p*5)) == i])]
                            for k,v in pooled.items()},
            "mean_fold_brier_difference": mean(paired) if paired else None,
            "fold_bootstrap_95": interval}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="one dated observation per JSONL row")
    cli.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = cli.parse_args()
    if args.archive.resolve() == args.output.resolve():
        cli.error("choose an output separate from the input archive")
    try:
        report = evaluate(*read_archive(args.archive))
    except (ValueError, OSError) as exc:
        cli.exit(2, f"{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, mode="w", delete=False) as tmp:
        try:
            json.dump(report, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.close()
            os.replace(tmp.name, args.output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(f"Saved {len(report['folds'])} scored tournament folds to {args.output}")


if __name__ == "__main__":
    main()
