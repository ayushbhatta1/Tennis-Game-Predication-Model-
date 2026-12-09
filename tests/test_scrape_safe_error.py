import os
import sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import scrape_matches  # noqa: E402

URL = "https://api.the-odds-api.com/v4/sports/tennis_atp/odds?apiKey=SECRETKEY&regions=us"


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    resp.url = URL
    return requests.HTTPError(f"{status} Client Error for url: {URL}", response=resp)


def test_safe_error_drops_query():
    msg = scrape_matches._safe_error(_http_error(500))
    assert msg == "HTTP 500 /v4/sports/tennis_atp/odds"
    assert "SECRETKEY" not in msg


def test_odds_fetch_failure_does_not_print_key(monkeypatch, capsys):
    class Session:
        def get(self, *a, **k):
            raise requests.ConnectionError(f"Max retries exceeded with url: {URL}",
                                           request=requests.Request("GET", URL).prepare())

    monkeypatch.setattr(scrape_matches, "ODDS_API_KEY", "SECRETKEY")
    monkeypatch.setattr(scrape_matches, "_get_session", lambda: Session())
    assert scrape_matches._fetch_odds_for_sport("tennis_atp") == []
    assert scrape_matches._fetch_odds_api_sports() == []
    out = capsys.readouterr().out
    assert "SECRETKEY" not in out
    assert "ConnectionError /v4/sports/tennis_atp/odds" in out
