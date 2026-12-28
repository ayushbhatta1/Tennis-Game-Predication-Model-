import pickle

import pytest

from safe_load import TRUST_UNLISTED_ENV, UntrustedModelError, load_trusted_pickle, record_model_hash


def _write(path, obj):
    path.write_bytes(pickle.dumps(obj))
    return path


@pytest.fixture(autouse=True)
def _no_trust_override(monkeypatch):
    monkeypatch.delenv(TRUST_UNLISTED_ENV, raising=False)


def test_listed_artifact_loads(tmp_path):
    path = _write(tmp_path / "toy.pkl", {"weights": [1, 2, 3]})
    record_model_hash(path, tmp_path)
    assert load_trusted_pickle(path, tmp_path) == {"weights": [1, 2, 3]}


def test_tampered_artifact_is_refused_even_with_override(tmp_path, monkeypatch):
    path = _write(tmp_path / "toy.pkl", {"weights": [1]})
    record_model_hash(path, tmp_path)
    _write(path, {"weights": [999]})
    with pytest.raises(UntrustedModelError, match="does not match"):
        load_trusted_pickle(path, tmp_path)
    monkeypatch.setenv(TRUST_UNLISTED_ENV, "1")
    with pytest.raises(UntrustedModelError, match="does not match"):
        load_trusted_pickle(path, tmp_path)


def test_path_outside_model_dir_is_refused(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    outside = _write(tmp_path / "elsewhere.pkl", {"x": 1})
    with pytest.raises(UntrustedModelError, match="outside"):
        load_trusted_pickle(outside, root)
    with pytest.raises(UntrustedModelError, match="outside"):
        load_trusted_pickle(root / ".." / "elsewhere.pkl", root)
    with pytest.raises(UntrustedModelError, match="outside"):
        record_model_hash(outside, root)


def test_unlisted_artifact_needs_explicit_override(tmp_path, monkeypatch):
    path = _write(tmp_path / "legacy.pkl", [0.5])
    with pytest.raises(UntrustedModelError, match=TRUST_UNLISTED_ENV):
        load_trusted_pickle(path, tmp_path)
    monkeypatch.setenv(TRUST_UNLISTED_ENV, "1")
    assert load_trusted_pickle(path, tmp_path) == [0.5]
