"""Load pickled model artifacts only from the model directory and only when their hash is known.

Unpickling runs code, so a swapped .pkl file could run anything. Training scripts call
record_model_hash() after each pickle.dump, which writes the file's SHA-256 to
model/MANIFEST.sha256.json. load_trusted_pickle() refuses files outside the model directory,
files whose hash differs from the manifest, and files missing from it. Set
TENNIS_TRUST_UNLISTED_MODELS=1 to load a file that is missing from the manifest (for example an
artifact trained before the manifest existed). A hash mismatch is always refused.
"""

import hashlib
import json
import os
import pickle
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "model"
MANIFEST_NAME = "MANIFEST.sha256.json"
TRUST_UNLISTED_ENV = "TENNIS_TRUST_UNLISTED_MODELS"


class UntrustedModelError(RuntimeError):
    """Raised when a pickle file is outside the model directory or fails the hash check."""


def _resolve(path, root):
    root, target = Path(root).resolve(), Path(path).resolve()
    if not target.is_relative_to(root) or target == root:
        raise UntrustedModelError(f"Refusing to unpickle {target}: it is outside {root}")
    return root, target, target.relative_to(root).as_posix()


def _read_manifest(root):
    manifest = root / MANIFEST_NAME
    if not manifest.exists():
        return {}
    try:
        entries = json.loads(manifest.read_text())
    except (OSError, ValueError) as exc:
        raise UntrustedModelError(f"Model manifest {manifest} is unreadable: {exc}") from exc
    if not isinstance(entries, dict):
        raise UntrustedModelError(f"Model manifest {manifest} must be a JSON object")
    return entries


def record_model_hash(path, root=MODEL_DIR):
    """Record the SHA-256 of a freshly written artifact in the model manifest."""
    root, target, key = _resolve(path, root)
    entries = _read_manifest(root)
    entries[key] = hashlib.sha256(target.read_bytes()).hexdigest()
    tmp = root / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, root / MANIFEST_NAME)


def load_trusted_pickle(path, root=MODEL_DIR):
    """Unpickle path only if it lies under root and matches the manifest hash."""
    root, target, key = _resolve(path, root)
    data = target.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    expected = _read_manifest(root).get(key)
    if expected is None:
        if os.environ.get(TRUST_UNLISTED_ENV) != "1":
            raise UntrustedModelError(
                f"Refusing to unpickle {key}: no hash in {root / MANIFEST_NAME}. Retrain it, or set "
                f"{TRUST_UNLISTED_ENV}=1 if you trust this file."
            )
    elif expected != actual:
        raise UntrustedModelError(f"Refusing to unpickle {key}: SHA-256 does not match the manifest")
    return pickle.loads(data)
