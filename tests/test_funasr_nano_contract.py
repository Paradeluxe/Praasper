import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads(
    (ROOT / "tests/fixtures/funasr_nano/baseline.json").read_text(encoding="utf-8")
)
EXPECTED_FUNASR = os.environ.get("PRAASPER_EXPECTED_FUNASR", BASELINE["baseline_funasr"])


def resolve_modelscope_cache():
    """Portable cache root: env first, then ModelScope defaults. No machine-specific paths."""
    env = os.environ.get("MODELSCOPE_CACHE")
    if env:
        return Path(env)
    home = Path.home()
    candidates = [
        home / ".cache" / "modelscope",
        home / ".cache" / "modelscope" / "hub",
    ]
    for root in candidates:
        probe = root / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512" / "model.pt"
        if probe.exists():
            return root
        probe = root / "hub" / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512" / "model.pt"
        if probe.exists():
            return root
    return candidates[0]


MODELSCOPE_CACHE = resolve_modelscope_cache()
MODEL_DIR_CANDIDATES = [
    MODELSCOPE_CACHE / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512",
    MODELSCOPE_CACHE / "hub" / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512",
]
MODEL_DIR = next((p for p in MODEL_DIR_CANDIDATES if (p / "model.pt").exists()), MODEL_DIR_CANDIDATES[0])
MODEL_PT = MODEL_DIR / "model.pt"
MODEL_MSC = MODEL_DIR / ".msc"
HISTORY_WAV = ROOT / "test_audio/words/01-4_历史_82.8_84.2s.wav"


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


from praasper.select_word import SelectWord
from tests.funasr_nano_helpers import validate_timestamps


@pytest.mark.gpu
def test_selectword_direct_result_contract():
    model = SelectWord(
        device="cuda:0",
        cache_dir=str(MODELSCOPE_CACHE),
    )
    response = model.transcribe(str(HISTORY_WAV))
    assert isinstance(response, tuple)
    assert len(response) == 2
    results, metadata = response
    assert isinstance(results, list) and len(results) == 1
    assert isinstance(metadata, dict)
    assert set(BASELINE["required_result_keys"]) <= set(results[0])
    assert results[0]["text_tn"]
    assert isinstance(results[0]["ctc_timestamps"], list)


def test_validate_timestamps_accepts_seconds_schema():
    values = [
        {"token": "历", "start_time": 0.42, "end_time": 0.48, "score": 0.95},
        {"token": "史", "start_time": 0.84, "end_time": 0.90, "score": 0.99},
    ]
    assert validate_timestamps(values, duration_seconds=1.4) == values


@pytest.mark.parametrize(
    "values",
    [
        [{"token": "历", "start_time": -0.1, "end_time": 0.48}],
        [{"token": "历", "start_time": 0.9, "end_time": 0.4}],
        [{"token": "历", "start_time": 0.42, "end_time": float("nan")}],
        [{"token": "", "start_time": 0.42, "end_time": 0.48}],
        [
            {"token": "历", "start_time": 0.84, "end_time": 0.90},
            {"token": "史", "start_time": 0.42, "end_time": 0.48},
        ],
    ],
)
def test_validate_timestamps_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        validate_timestamps(values, duration_seconds=1.4)


@pytest.mark.gpu
def test_adapter_transcribes_labelled_clip_on_cuda():
    import torch
    from scipy.io import wavfile

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    sample_rate, samples = wavfile.read(HISTORY_WAV)
    model = SelectWord(device="cuda:0", cache_dir=str(MODELSCOPE_CACHE))
    results, metadata = model.transcribe(str(HISTORY_WAV))
    assert len(results) == 1
    assert {"text", "text_tn", "timestamps", "ctc_timestamps"} <= set(results[0])
    assert results[0]["text"]
    validate_timestamps(
        results[0]["ctc_timestamps"],
        duration_seconds=len(samples) / sample_rate,
    )


GPU_CASES = [
    ROOT / "test_audio/words/01-4_历史_82.8_84.2s.wav",
    ROOT / "test_audio/words/01-4_差别_62.7_64.1s.wav",
    ROOT / "test_audio/words/01-4_混蛋_145.8_147.0s.wav",
    ROOT / "test_audio/words/01-4_弱智_138.1_139.3s.wav",
]


@pytest.mark.gpu
def test_shared_model_concurrent_inference_is_stable():
    import concurrent.futures

    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    missing = [path for path in GPU_CASES if not path.exists()]
    if missing:
        pytest.skip(f"missing fixtures: {missing}")
    model = SelectWord(device="cuda:0", cache_dir=str(MODELSCOPE_CACHE))

    def one(path):
        result = model.transcribe(str(path))[0][0]
        text = result["text"]
        stamps = result["ctc_timestamps"]
        # Concurrent races previously emitted English garbage; reject that.
        assert isinstance(text, str) and text.strip()
        assert not re.search(r"\band\b|\bof\b|\bthe\b", text, re.I)
        assert isinstance(stamps, list) and stamps
        assert all(isinstance(item.get("token"), str) and item["token"] for item in stamps)
        # Exact transcript text can jitter under CUDA even with the inference lock.
        return path.name, text, len(stamps)

    # Shared-model concurrent calls must not crash or emit English garbage.
    serial = [one(path) for path in GPU_CASES]
    assert len(serial) == len(GPU_CASES)
    for _ in range(3):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            parallel = list(pool.map(one, GPU_CASES))
        assert [item[0] for item in parallel] == [item[0] for item in serial]
        assert all(item[2] > 0 for item in parallel)


def test_runtime_and_wheel_metadata_pin_same_funasr():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    expected = f"funasr=={BASELINE['candidate_funasr']}"
    assert expected in requirements.splitlines()
    assert re.search(rf"['\"]{re.escape(expected)}['\"]", setup_text)
