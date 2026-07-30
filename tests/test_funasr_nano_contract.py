import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads(
    (ROOT / "tests/fixtures/funasr_nano/baseline.json").read_text(encoding="utf-8")
)
EXPECTED_FUNASR = os.environ.get("PRAASPER_EXPECTED_FUNASR", BASELINE["baseline_funasr"])
# Use the E: ModelScope cache only. Never fall back to C:\Users\...\ .cache\modelscope.
MODELSCOPE_CACHE = Path(BASELINE.get("model_cache_root", r"E:/modelscope_cache"))
MODEL_DIR = MODELSCOPE_CACHE / "models/FunAudioLLM/Fun-ASR-Nano-2512"
MODEL_PT = MODEL_DIR / "model.pt"
MODEL_MSC = MODEL_DIR / ".msc"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_expected_funasr_version_is_installed():
    assert importlib.metadata.version("funasr") == EXPECTED_FUNASR


@pytest.mark.gpu
def test_model_checkpoint_matches_validated_artifact():
    if not MODEL_PT.exists():
        pytest.skip(f"checkpoint not cached: {MODEL_PT}")
    assert _sha256(MODEL_PT) == BASELINE["model_sha256"]
    if MODEL_MSC.exists():
        import pickle

        entries = pickle.loads(MODEL_MSC.read_bytes())
        model_entry = next(item for item in entries if item.get("Path") == "model.pt")
        assert model_entry["Revision"] == BASELINE["model_file_revision"]
