"""
End to end with the REAL models : slow (CPU : about a minute) and needs network the first time
(~450 MB model + 2 small audio files from librosa's example data).

    KARAFAN_RUN_SLOW=1 pytest tests/test_real_models.py -s

KARAFAN_MODELS_DIR chooses where models are cached (default : the per-user cache folder).

Method : mix a clean speech recording with an instrumental at 0 dB, separate, and measure how close each
output is to the known source (SDR). The mixture itself scores 0 dB, a working separation scores much higher.
This proves the pipeline separates ; it does NOT say how singing voices sound (the speech is not a song).
"""

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("KARAFAN_RUN_SLOW") != "1", reason="set KARAFAN_RUN_SLOW=1 to run the real models"),
]

SR = 44100
SECONDS = 8


def sdr(reference, estimate):
    return 10 * np.log10((reference ** 2).sum() / (((reference - estimate) ** 2).sum() + 1e-12))


def best_gain(reference, estimate):
    """Outputs are at the level of the normalised input : compare after the best single gain."""
    return estimate * ((reference * estimate).sum() / (estimate ** 2).sum())


@pytest.fixture(scope="module")
def mixture():
    librosa = pytest.importorskip("librosa")
    try:
        speech_path, music_path = librosa.example("libri1"), librosa.example("vibeace")
    except Exception as e:  # offline
        pytest.skip(f"example audio not available : {e}")

    speech, _ = librosa.load(speech_path, sr=SR, mono=True, duration=SECONDS)
    music, _ = librosa.load(music_path, sr=SR, mono=True, offset=20, duration=SECONDS)
    n = min(len(speech), len(music))
    speech = np.stack([speech[:n]] * 2)
    music = np.stack([music[:n]] * 2)
    music *= np.sqrt((speech ** 2).mean() / (music ** 2).mean())
    return speech, music, (speech + music).astype(np.float32)


def test_separates_speech_from_music(mixture):
    from karafan.api import separate_audio

    speech, music, mix = mixture
    assert sdr(speech, mix) == pytest.approx(0, abs=0.5)  # before : the mixture is no better than 0 dB

    result = separate_audio(mix, SR, config={'OPTIONS': {'speed': 'Fastest'}})

    assert result['vocals'].shape == result['music'].shape == mix.shape
    vocals_sdr = sdr(speech, best_gain(speech, result['vocals']))
    music_sdr = sdr(music, best_gain(music, result['music']))
    print(f"\nSDR vocals {vocals_sdr:.1f} dB, music {music_sdr:.1f} dB (mixture : 0 dB)")
    assert vocals_sdr > 6 and music_sdr > 6
