import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config  # noqa: E402


def test_placeholder_keys_count_as_unset(monkeypatch):
    monkeypatch.setenv("SPORTSGAMEODDS_API_KEY", "your-sportsgameodds-api-key")
    monkeypatch.setenv("SGO_API_KEY", "API_ key")
    assert config._secret("SPORTSGAMEODDS_API_KEY", "SGO_API_KEY") is None


def test_new_variable_name_wins_and_old_name_still_works(monkeypatch):
    monkeypatch.delenv("SPORTSGAMEODDS_API_KEY", raising=False)
    monkeypatch.setenv("SGO_API_KEY", "legacy-test-value")
    assert config._secret("SPORTSGAMEODDS_API_KEY", "SGO_API_KEY") == "legacy-test-value"
    monkeypatch.setenv("SPORTSGAMEODDS_API_KEY", "new-test-value")
    assert config._secret("SPORTSGAMEODDS_API_KEY", "SGO_API_KEY") == "new-test-value"
