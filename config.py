"""Environment-based configuration. Secrets are never stored in the repo:
copy .env.example to .env (git-ignored) or export the variables."""

import os

from dotenv import load_dotenv

load_dotenv()

_PLACEHOLDERS = {"", "API_ key", "your-sportsgameodds-api-key", "your-the-odds-api-key"}


def _secret(*names):
    """First non-placeholder value among the given env vars, else None."""
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value not in _PLACEHOLDERS:
            return value
    return None


# SportsGameOdds (https://sportsgameodds.com). SGO_API_KEY is the older name.
SPORTSGAMEODDS_API_KEY = _secret("SPORTSGAMEODDS_API_KEY", "SGO_API_KEY")
# The Odds API (https://the-odds-api.com), used only by scrape_matches.py.
ODDS_API_KEY = _secret("ODDS_API_KEY")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
