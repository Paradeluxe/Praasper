# Praasper VAD performance port from Praditor (2026-07-27)

## Goal

Speed up Praasper `autoPraditor()` / `segment_audio()` / `get_vad()` **without changing any VAD result**.

Acceptance gate: frozen golden from pre-change Praasper — **0 sample / 0 ULP** on:

- raw `autoPraditor` onset/offset
- sorted `autoPraditorWithTimeRange` onset/offset
- `segment_audio` endpoint pairs

## Not a wholesale Praditor copy

Praasper-specific semantics **kept**:

| Item | Praasper (retained) |
|------|---------------------|
| downsample | `frame_rate // 40` |
| win_size | `int(50/44100 * frame_rate)` |
| offset reverse | existing `len - (F + len % ds)` formula |
| EOF skip | paired-slice `ValueError → continue/break` |
| raw uniqueness | `list(set(...))` |
| public API | `pre_filtered=` still works |
| auto-tuning cache | dirty `praasper/__init__.py` **not touched** |

## What shipped

1. **`9279cae`** — batch exact fine-scan  
   - `np.abs(np.diff(...))` once  
   - 4096-chunk `sliding_window_view` + row sort  
   - `_left_to_right_row_mean` = `np.add.accumulate` (not `np.sum`)  
   - same countValid/penalty/numValid state machine + early stop  

2. **`4fa75cc`** — segmenting plumbing  
   - `segment_audio` no longer re-`ReadSound` from disk  
   - memory audio + dict params OK  
   - `autoPraditorBoth`: one bandpass when onset/offset cutoffs match  
   - `get_vad` / `segment_audio` call `autoPraditorBoth`

## Speed (median wall, no tracemalloc)

Fixture audio under `test_audio/` (untracked local only).

| Case | Before | After | Speedup |
|------|--------|-------|---------|
| word onset+offset | 0.141 s | 0.063 s | **2.3×** |
| ma01 first 15s onset+offset | 1.927 s | 0.204 s | **9.4×** |
| ma01 full segment_audio | 23.83 s | 2.22 s | **10.7×** |
| ma04 full segment_audio | 16.23 s | 2.27 s | **7.1×** |

Exact: **True** on every timed run.

## Correctness harness

All under `%TEMP%\praasper-vad-opt\` (not in repo):

- `praasper-vad-golden.json` — create-once freeze  
- `test_golden.py` — 8 characterization locks  
- `test_row_reduce.py` / `test_fine_scan_chunks.py`  
- `test_no_reopen.py` / `test_detect_both.py`  
- Final suite: **21 passed**

## YAGNI leftovers (rejected)

- Change `// 40` or dynamic win_size  
- DBSCAN replacement / parallel files  
- float32 filter  
- `np.sum` / `.mean(axis=1)` (ULP drift)  
- EOF/#9 semantic “fix”  
- Version bump / PyPI / tag / release  

Post-profile residual cost is inherent sort/accumulate of the exact path — no further safe ≥10% stage without risking results.

## Files changed

```text
praasper/VAD/core_auto.py
praasper/process.py
docs/vad-performance-port-from-praditor.md
```

User dirty worktree files left alone:

```text
praasper/__init__.py
praasper/select_word.py
praasper/char_tier.py
praasper/landmark_boundary.py
test_audio/
```

## How to re-verify

```bash
cd D:/projects/Praasper
PYTHONPATH=D:/projects/Praasper \
  .venv/Scripts/python.exe -m pytest -q \
  "$LOCALAPPDATA/Temp/praasper-vad-opt" -v
```
