import io
import zipfile

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def serve(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["serve.py"])
    import serve as srv
    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path)
    return srv


def _job(tmp_path):
    d = tmp_path / "abc123"
    stems = d / "sep" / "htdemucs_6s" / "mix"
    stems.mkdir(parents=True)
    (stems / "bass.wav").write_bytes(b"RIFFbass")
    (stems / "vocals.wav").write_bytes(b"RIFFvox")
    (d / "job.json").write_text("{}")
    return d


RESULT = {"title": "Demo", "tempo": 96.0, "key": "D minor", "meter": {"label": "3/4"},
          "sections": [{"label": "A", "t": 0.3}, {"label": "B", "t": 20.0}]}


def test_zip_has_midi_stems_readme(serve, tmp_path):
    z = zipfile.ZipFile(io.BytesIO(serve.build_export_zip(_job(tmp_path), b"MThd...", RESULT)))
    assert sorted(z.namelist()) == ["README.txt", "song.mid", "stems/bass.wav", "stems/vocals.wav"]
    assert z.read("song.mid") == b"MThd..."
    readme = z.read("README.txt").decode()
    for want in ("96.0 BPM", "D minor", "3/4", "A @ 0.3s", "bar 1", "GarageBand"):
        assert want in readme


def test_get_style_zip_without_midi(serve, tmp_path):
    z = zipfile.ZipFile(io.BytesIO(serve.build_export_zip(_job(tmp_path), b"", RESULT)))
    assert "song.mid" not in z.namelist() and "stems/bass.wav" in z.namelist()


def test_job_id_validation_blocks_traversal(serve, tmp_path):
    _job(tmp_path)
    assert serve.export_job_dir("abc123") is not None
    for bad in ("../x", "..", "abc/../abc123", "ABC123", "", "abc123/", "zz"):
        assert serve.export_job_dir(bad) is None
    assert serve.export_job_dir("beef") is None  # hex but no such job
