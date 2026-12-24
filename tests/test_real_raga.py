"""Sa on real recordings with a known tonic (needs the Saraga subset and Demucs)."""
import numpy as np
import pytest


@pytest.mark.real
def test_sa_on_recordings(tmp_path):
    import librosa
    import soundfile as sf
    import indian
    import listen
    import pipeline
    from pathlib import Path
    from tests import datasets
    try:
        items = [i for i in datasets.all_items() if i["id"] in ("Raag Chandrakauns", "Nera Nammiti")]
    except Exception:
        items = []
    if not items:
        pytest.skip("no recordings with a known Sa fetched")
    for i in items:
        y, sr = librosa.load(i["audio"], sr=44100, offset=0.3 * librosa.get_duration(path=i["audio"]), duration=75)
        wav = tmp_path / f"{i['id'].split()[-1]}.wav"
        sf.write(wav, y, sr)
        stems = {k: librosa.load(p, sr=sr)[0] for k, p in pipeline.separate(Path(wav), tmp_path).items()}
        rest = sum(stems[k] for k in ("bass", "guitar", "piano", "other"))
        sa = indian.find_sa(listen.sung_line(stems["vocals"], y, sr)["pitch"], rest, sr)["midi"]
        true = 69 + 12 * np.log2(i["truth"]["tonic_hz"] / 440)
        assert abs((sa - true + 6) % 12 - 6) < 0.6, i["id"]
