from pathlib import Path

FORBIDDEN = ["taxi", "borough", "tpep_", "PULocationID", "DOLocationID"]


def test_src_has_no_dataset_specific_strings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[2] / "src" / "analyst"
    files = [
        p
        for pattern in ("*.py", "*.md", "*.yaml")
        for p in root.rglob(pattern)
    ]
    assert len(files) > 0
    assert any(p.suffix == ".md" for p in files), "expected skill/rubric .md files under src/analyst"
    hits = [
        (p, w)
        for p in files
        for w in FORBIDDEN
        if w.lower() in p.read_text().lower()
    ]
    assert hits == []
