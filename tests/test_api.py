"""
Behaviour of karafan.api WITHOUT the real models (fast, no network) :
the AI part is replaced, everything around it (input handling, config, recipe, outputs, side effects) is real.
Tests with the real models are in test_real_models.py.
"""

import logging, os

import numpy as np
import pytest
import soundfile as sf

from karafan import api
from karafan.App import inference

SR = api.SAMPLE_RATE


def tone(seconds=3.0, sr=SR, freq=440.0, channels=2):
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    return x if channels == 1 else np.stack([x, 0.5 * x])


# --------------------------------------------------------------------------------------------
#  Inputs
# --------------------------------------------------------------------------------------------

class TestInputConversion:
    def test_mono_becomes_stereo_float32(self):
        out = api._to_stereo_44k(tone(channels=1), SR)
        assert out.shape == (2, 3 * SR) and out.dtype == np.float32
        np.testing.assert_array_equal(out[0], out[1])

    def test_accepts_samples_first_layout(self):
        stereo = tone()
        np.testing.assert_allclose(api._to_stereo_44k(stereo.T, SR), stereo)

    def test_resamples_to_44100_keeping_duration(self):
        out = api._to_stereo_44k(tone(2.0, sr=16000, channels=1), 16000)
        assert out.shape == (2, 2 * SR)

    def test_int16_is_scaled_to_float(self):
        out = api._to_stereo_44k((tone(channels=1) * 32767).astype(np.int16), SR)
        assert 0.25 < np.abs(out).max() < 0.35

    def test_never_modifies_the_callers_array(self):
        original = tone();  copy = original.copy()
        api._to_stereo_44k(original, SR)
        np.testing.assert_array_equal(original, copy)

    @pytest.mark.parametrize("bad", [np.zeros((2, 0)), np.zeros((5, 1000, 2)), np.zeros((4, 100)),
                                     np.array([[0.0, np.nan], [0.0, 0.0]])])
    def test_rejects_bad_arrays(self, bad):
        with pytest.raises(ValueError):
            api._to_stereo_44k(bad, SR)

    def test_wrong_types_and_missing_file(self, tmp_path):
        with pytest.raises(TypeError):
            api.separate_audio(12345)
        with pytest.raises(FileNotFoundError):
            api.separate_audio(str(tmp_path / "nope.wav"))

    def test_unreadable_file_is_a_clear_error(self, tmp_path):
        bad = tmp_path / "bad.wav";  bad.write_bytes(b"this is not audio")
        with pytest.raises(ValueError, match="Can't read audio file"):
            api._load_file(str(bad))

    def test_loads_mono_22k_file(self, tmp_path):
        path = tmp_path / "a.wav";  sf.write(path, tone(1.0, 22050, channels=1), 22050)
        out = api._load_file(str(path))
        assert out.shape == (2, SR) and out.dtype == np.float32


# --------------------------------------------------------------------------------------------
#  Config
# --------------------------------------------------------------------------------------------

class TestConfig:
    def test_defaults_are_a_working_recipe_without_side_effects(self):
        cfg = api._build_config(None, None)
        assert cfg['PROCESS']['vocal_1'] == "MDX23C 8K FFT"
        assert cfg['BONUS']['DEBUG'] is False and cfg['BONUS']['GOD_MODE'] is False  # GUI defaults write files !
        assert cfg['BONUS']['KILL_on_END'] is False

    def test_defaults_dict_is_not_mutated(self):
        from karafan.App import settings
        api._build_config({'OPTIONS': {'speed': 'Slowest'}}, 1)
        assert settings.Defaults['OPTIONS']['speed'] == "Medium"
        assert settings.Defaults['PROCESS']['bleed_1'] == "----"

    def test_overrides_and_presets(self):
        cfg = api._build_config({'OPTIONS': {'speed': 'Fast'}, 'PROCESS': {'vocal_1': 'Kim Vocal 2'}}, 1)
        assert cfg['OPTIONS']['speed'] == 'Fast'
        assert cfg['PROCESS']['vocal_1'] == 'Kim Vocal 2'   # config wins over preset
        assert cfg['PROCESS']['bleed_1'] == 'Instrum 3'     # from preset 1

    @pytest.mark.parametrize("config, preset", [
        ({'NOPE': {}}, None), ({'AUDIO': {'nope': 1}}, None), ({'OPTIONS': {'speed': 'Warp'}}, None),
        ({'PROCESS': {'vocal_1': 'Typo Model'}}, None), ({'PROCESS': {'vocal_1': '----'}}, None), (None, 9),
    ])
    def test_invalid_config_raises_value_error(self, config, preset):
        with pytest.raises(ValueError):
            api._build_config(config, preset)

    def test_available_models_lists_the_default(self):
        assert "MDX23C 8K FFT" in api.available_models()

    def test_models_dir_default_and_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("KARAFAN_MODELS_DIR", str(tmp_path))
        assert api.default_models_dir() == str(tmp_path)
        monkeypatch.delenv("KARAFAN_MODELS_DIR")
        assert api.default_models_dir().replace("\\", "/").endswith("karafan/models")


# --------------------------------------------------------------------------------------------
#  separate_audio, with the AI replaced by a trivial "model" (vocals = half of the signal)
# --------------------------------------------------------------------------------------------

@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    """Real MusicSeparationModel + real recipe, but nothing is downloaded and Extract_with_Model is trivial."""
    calls = {'downloads': [], 'extract': []}

    def fake_download(model, models_path, progress=None):
        calls['downloads'].append((model['Name'], models_path))
        return os.path.join(models_path, "fake.ckpt")

    def fake_extract(self, type, audio, model):
        calls['extract'].append((type, model['Name'], audio.shape))
        return audio * 0.5

    monkeypatch.setattr(inference, "Download_Model", fake_download)
    monkeypatch.setattr(inference.MusicSeparationModel, "Extract_with_Model", fake_extract)
    monkeypatch.chdir(tmp_path)  # to check that nothing is written in the current folder
    return calls


class TestSeparateAudio:
    def test_returns_vocals_and_music_for_an_array(self, fake_models, tmp_path):
        result = api.separate_audio(tone(2.0), SR, models_dir=str(tmp_path / "m"))

        assert set(result) == {'vocals', 'music', 'normalized', 'sample_rate'}
        assert result['sample_rate'] == SR
        for key in ('vocals', 'music', 'normalized'):
            assert result[key].shape == (2, 2 * SR) and result[key].dtype == np.float32
        assert fake_models['extract'] == [("Vocal", "MDX23C 8K FFT", (2, 2 * SR))]

    def test_music_is_what_vocals_are_not(self, fake_models, tmp_path):
        r = api.separate_audio(tone(2.0), SR, models_dir=str(tmp_path / "m"))
        np.testing.assert_allclose(r['vocals'] + r['music'], r['normalized'], atol=1e-5)
        assert np.abs(r['vocals']).max() > 0.05 and np.abs(r['music']).max() > 0.05

    def test_input_is_normalised_to_minus_1_db_peak_by_default(self, fake_models, tmp_path):
        r = api.separate_audio(tone(2.0), SR, models_dir=str(tmp_path / "m"))
        assert np.abs(r['normalized']).max() == pytest.approx(10 ** (-1 / 20), rel=1e-3)

        r = api.separate_audio(tone(2.0), SR, config={'AUDIO': {'normalize': "0"}}, models_dir=str(tmp_path / "m"))
        assert np.abs(r['normalized']).max() == pytest.approx(0.3, rel=1e-3)  # untouched

    def test_vocals_are_band_passed_like_the_gui_does(self, fake_models, tmp_path):
        """default high_pass=14 (70 Hz) and low_pass=5 (16.5 kHz) : a 20 Hz rumble must not stay in the vocals."""
        rumble = tone(3.0, freq=20.0)
        r = api.separate_audio(rumble, SR, models_dir=str(tmp_path / "m"))
        assert np.abs(r['vocals'][:, SR:]).max() < 0.1 * np.abs(r['music'][:, SR:]).max()

    def test_file_input_mono_22k(self, fake_models, tmp_path):
        path = tmp_path / "song.wav";  sf.write(path, tone(2.0, 22050, channels=1), 22050)
        r = api.separate_audio(path, models_dir=str(tmp_path / "m"))  # pathlib.Path works too
        assert r['vocals'].shape == (2, 2 * SR)

    def test_nothing_is_written_next_to_the_user(self, fake_models, tmp_path):
        # WAV + DEBUG would save every intermediate step if the in-memory mode leaked into the file based one
        config = {'AUDIO': {'output_format': 'FLOAT'}, 'BONUS': {'DEBUG': True}}
        api.separate_audio(tone(1.0), SR, config, models_dir=str(tmp_path / "m"))
        written = {p.name for p in tmp_path.iterdir()}
        assert written == {"m"}  # only the models folder (empty here : downloads are faked)
        assert not os.path.exists(tmp_path / "KaraFan_user") and not os.path.exists(tmp_path / "Music")

    def test_models_dir_is_used_for_downloads(self, fake_models, tmp_path):
        api.separate_audio(tone(1.0), SR, models_dir=str(tmp_path / "my_models"))
        assert fake_models['downloads'] == [("MDX23C 8K FFT", str(tmp_path / "my_models"))]
        assert os.path.isdir(tmp_path / "my_models")

    def test_preset_runs_the_extra_stages(self, fake_models, tmp_path):
        api.separate_audio(tone(2.0), SR, preset=1, models_dir=str(tmp_path / "m"))
        types = [(t, n) for t, n, _ in fake_models['extract']]
        assert types == [("Vocal", "MDX23C 8K FFT"), ("Bleed_Music", "Instrum 3"), ("Bleed_Music", "Instrum Main")]

    def test_extract_helpers(self, fake_models, tmp_path):
        v = api.extract_vocals(tone(1.0), SR, models_dir=str(tmp_path / "m"))
        m = api.extract_music(tone(1.0), SR, models_dir=str(tmp_path / "m"))
        assert v.shape == m.shape == (2, SR)
        assert api.separate is not api.separate_audio and api.separate(tone(1.0), SR, models_dir=str(tmp_path / "m"))

    def test_progress_callback_and_log_cleaning(self, fake_models, tmp_path, caplog):
        seen = []
        with caplog.at_level(logging.INFO, logger="karafan"):
            api.separate_audio(tone(1.0), SR, models_dir=str(tmp_path / "m"), progress=lambda d, t, u: seen.append((d, t, u)))
        assert seen and seen[0][0] == 0                      # reset() was reported
        messages = " ".join(r.getMessage() for r in caplog.records)
        assert "Normalizing audio" in messages
        assert "<" not in messages and "&nbsp;" not in messages  # HTML of the GUI console is stripped

    def test_stdout_is_restored(self, fake_models, tmp_path, capsys):
        api.separate_audio(tone(1.0), SR, models_dir=str(tmp_path / "m"))
        print("after")
        assert capsys.readouterr().out == "after\n"

    def test_errors_propagate_and_do_not_leave_the_lock_held(self, fake_models, tmp_path, monkeypatch):
        def boom(self, *a, **k): raise inference.KaraFanError("model exploded")
        monkeypatch.setattr(inference.MusicSeparationModel, "Extract_with_Model", boom)
        with pytest.raises(api.KaraFanError, match="model exploded"):
            api.separate_audio(tone(1.0), SR, models_dir=str(tmp_path / "m"))
        assert api._lock.acquire(blocking=False); api._lock.release()


# --------------------------------------------------------------------------------------------
#  Model download
# --------------------------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, chunks, fail_at=None):
        self.chunks, self.fail_at = chunks, fail_at
        self.headers = {'content-length': str(sum(len(c) for c in chunks))}
    def raise_for_status(self): pass
    def iter_content(self, chunk_size):
        for i, c in enumerate(self.chunks):
            if i == self.fail_at:  raise inference.requests.exceptions.ConnectionError("connection reset")
            yield c


MODEL = {'Name': "Fake", 'Repo_FileName': "UVR-MDX-NET-Fake.onnx"}


class TestDownload:
    def test_downloads_once(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(inference.requests, "get", lambda *a, **k: calls.append(a) or _FakeResponse([b"abc", b"def"]))
        path = inference.Download_Model(MODEL, str(tmp_path))
        assert open(path, "rb").read() == b"abcdef" and os.path.basename(path) == "Fake.onnx"
        assert inference.Download_Model(MODEL, str(tmp_path)) == path and len(calls) == 1  # cached
        assert os.listdir(tmp_path) == ["Fake.onnx"]  # no .part left

    def test_interrupted_download_raises_and_leaves_no_partial_model(self, tmp_path, monkeypatch):
        monkeypatch.setattr(inference.requests, "get", lambda *a, **k: _FakeResponse([b"abc", b"def"], fail_at=1))
        with pytest.raises(inference.KaraFanError, match="Fake"):
            inference.Download_Model(MODEL, str(tmp_path))
        assert os.listdir(tmp_path) == []  # a truncated file would be loaded as a model next time !
