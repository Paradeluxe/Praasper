import argparse
import json
import os
import statistics
from pathlib import Path

from textgrid import TextGrid

from praasper.select_word import SelectWord
from tests.funasr_nano_helpers import validate_timestamps

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "test_audio/words"


def resolve_modelscope_cache():
    env = os.environ.get("MODELSCOPE_CACHE")
    if env:
        return Path(env)
    home = Path.home() / ".cache" / "modelscope"
    for root in (home, home / "hub"):
        if (root / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512" / "model.pt").exists():
            return root
        if (root / "hub" / "models" / "FunAudioLLM" / "Fun-ASR-Nano-2512" / "model.pt").exists():
            return root
    return home


def labelled_chars(textgrid_path):
    grid = TextGrid.fromFile(str(textgrid_path))
    tier = next(item for item in grid.tiers if item.name == "chars")
    return [item for item in tier.intervals if item.mark]


def evaluate_case(model, wav_path):
    from scipy.io import wavfile

    target = labelled_chars(wav_path.with_name(wav_path.stem + "_with_answers.TextGrid"))
    sample_rate, samples = wavfile.read(str(wav_path))
    duration = len(samples) / float(sample_rate)
    raw, _ = model.transcribe(str(wav_path))
    result = raw[0]
    predicted = result["ctc_timestamps"]
    validate_timestamps(predicted, duration_seconds=duration)
    errors = []
    for got, expected in zip(predicted, target):
        if got["token"] == expected.mark:
            errors.extend(
                [
                    abs(float(got["start_time"]) - expected.minTime),
                    abs(float(got["end_time"]) - expected.maxTime),
                ]
            )
    exact = len(predicted) == len(target) and all(
        got["token"] == expected.mark for got, expected in zip(predicted, target)
    )
    return {
        "file": wav_path.name,
        "text": result["text"],
        "target_text": "".join(item.mark for item in target),
        "exact_token_sequence": exact,
        "matched_boundary_errors": errors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    cache = resolve_modelscope_cache()
    model = SelectWord(device="cuda:0", cache_dir=str(cache))
    wavs = sorted(CASES.glob("*.wav"))
    # Only evaluate clips that have a matching labelled TextGrid.
    wavs = [
        wav
        for wav in wavs
        if wav.with_name(wav.stem + "_with_answers.TextGrid").exists()
    ]
    if args.only:
        wavs = [wav for wav in wavs if args.only in wav.name]
    cases = [evaluate_case(model, wav) for wav in wavs]
    errors = [value for case in cases for value in case["matched_boundary_errors"]]
    payload = {
        "cases": cases,
        "exact_token_sequences": sum(case["exact_token_sequence"] for case in cases),
        "matched_boundary_mae_seconds": statistics.mean(errors) if errors else None,
    }
    Path(args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
