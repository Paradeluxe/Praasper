import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "praasper/__init__.py"


def _annote_source():
    text = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(text)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "init_model"
    )
    fn = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "annote"
    )
    return ast.get_source_segment(text, fn)


def test_annote_consumes_ctc_timestamps_in_seconds():
    source = _annote_source()
    assert 'audio_clip_result[0][0]["ctc_timestamps"]' in source
    assert 'word["start_time"]' in source
    assert 'word["end_time"]' in source
    assert "start/1000" in source


def test_annote_keeps_overlap_then_nearest_assignment():
    source = _annote_source()
    assert "overlap = max(0, overlap_end - overlap_start)" in source
    assert "if overlap > max_overlap:" in source
    assert "if distance < min_distance:" in source
