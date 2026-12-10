"""
KaraFan API

Separate a song (or any audio) into vocals and music, from Python, without GUI :

	from karafan.api import separate_audio

	result = separate_audio("song.mp3")
	result["vocals"]   # numpy float32, shape (2, samples) @ 44100 Hz
	result["music"]    # numpy float32, shape (2, samples) @ 44100 Hz

Nothing is written next to your audio : results are returned in memory.
The AI models (MDX23C by default, ~450 MB) are downloaded the first time they are needed,
in "models_dir" (see below).

MIT License - Copyright (c) 2023 - Captain FLAM & Jarredou
https://github.com/Captain-FLAM/KaraFan
"""

import copy, csv, gc, logging, os, re, threading, contextlib
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from .App import DATA_DIR, settings
from .App import audio_utils, inference
from .App.inference import KaraFanError

__all__ = [
	'separate_audio', 'separate', 'extract_vocals', 'extract_music',
	'available_models', 'default_models_dir', 'SAMPLE_RATE', 'KaraFanError',
]

logger = logging.getLogger("karafan")

# All KaraFan models work at this sample rate : inputs are resampled, outputs are returned at this rate.
SAMPLE_RATE = 44100

_lock = threading.Lock()  # GPU / stdout are process-wide : one separation at a time


def default_models_dir() -> str:
	"""
	Where models are downloaded : $KARAFAN_MODELS_DIR if set, else a per-user cache folder.
	"""
	env = os.environ.get("KARAFAN_MODELS_DIR")
	if env:  return env

	if os.name == "nt":
		base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
	else:
		base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")

	return os.path.join(base, "karafan", "models")


def available_models() -> List[str]:
	"""Names of the models you can use in "config['PROCESS']" (see Data/Models.csv)."""
	with open(os.path.join(DATA_DIR, "Models.csv")) as csvfile:
		return [row['Name'] for row in csv.DictReader(csvfile) if row['Name'] not in ("", "Name") and row['Use'] == "x"]


def _build_config(config: Optional[Dict], preset: Optional[int]) -> Dict:
	"""
	Defaults of the GUI (see App/settings.py), but with NO file side effects, + your overrides.
	Same sections / keys as the GUI config : AUDIO, PROCESS, OPTIONS, BONUS.
	"""
	cfg = copy.deepcopy(settings.Defaults)

	# This is a library : never write intermediate files, never kill the process
	cfg['BONUS'].update({'DEBUG': False, 'GOD_MODE': False, 'KILL_on_END': False, 'large_gpu': False})

	if preset is not None:
		if not 0 <= preset < len(settings.Presets):
			raise ValueError(f"preset must be between 0 and {len(settings.Presets) - 1}")
		cfg['PROCESS'].update(settings.Presets[preset])

	for section, values in (config or {}).items():
		if section not in cfg:
			raise ValueError(f"Unknown config section '{section}' (valid : {', '.join(cfg)})")
		for key, value in values.items():
			if key not in cfg[section]:
				raise ValueError(f"Unknown config key '{section}.{key}' (valid : {', '.join(cfg[section])})")
			cfg[section][key] = value

	if cfg['OPTIONS']['speed'] not in settings.Options['Speed']:
		raise ValueError(f"OPTIONS.speed must be one of {settings.Options['Speed']}")

	# Models are chosen by name : a typo would otherwise silently remove a step of the recipe
	known = set(available_models()) | {"----"}
	for key, name in cfg['PROCESS'].items():
		if key.startswith(('music_', 'vocal_', 'bleed_')) and name not in known:
			raise ValueError(f"Unknown model '{name}' for PROCESS.{key} (available : {', '.join(sorted(known))})")
	if cfg['PROCESS']['vocal_1'] == "----" and cfg['PROCESS']['vocal_2'] == "----":
		raise ValueError("At least one vocal model is needed (PROCESS.vocal_1 or PROCESS.vocal_2)")

	return cfg


def _to_stereo_44k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
	"""
	Any (samples,) / (channels, samples) / (samples, channels) float array -> (2, samples) float32 @ 44100 Hz.
	Always returns a NEW array (the models work in place).
	"""
	audio = np.asarray(audio)
	if audio.dtype.kind in "iu":
		audio = audio.astype(np.float32) / float(np.iinfo(audio.dtype).max + 1)
	audio = np.array(audio, dtype=np.float32)  # copy

	if audio.ndim == 1:
		audio = audio[None, :]
	elif audio.ndim == 2:
		# soundfile gives (samples, channels), librosa / torch give (channels, samples)
		if audio.shape[0] > 2 and audio.shape[1] <= 2:
			audio = audio.T
		elif audio.shape[0] > 2:
			raise ValueError(f"Expected mono or stereo audio, got shape {audio.shape}")
	else:
		raise ValueError(f"Expected a 1D or 2D array, got {audio.ndim}D")

	if audio.shape[1] == 0:
		raise ValueError("Audio is empty")
	if not np.isfinite(audio).all():
		raise ValueError("Audio contains NaN or infinite values")

	if audio.shape[0] == 1:
		audio = np.concatenate([audio, audio], axis=0)

	if sample_rate != SAMPLE_RATE:
		import librosa
		audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type='kaiser_best', axis=1, fix=True)

	return np.ascontiguousarray(audio, dtype=np.float32)


def _load_file(path: str) -> np.ndarray:
	import soundfile as sf
	try:
		audio, sr = sf.read(path, dtype='float32', always_2d=True)  # (samples, channels)
		audio = audio.T
	except Exception as first_error:
		# Formats that libsndfile can't read (m4a, aac, ...) : let librosa try (needs ffmpeg for these)
		try:
			import librosa
			audio, sr = librosa.load(path, sr=None, mono=False)
		except Exception:
			raise ValueError(f"Can't read audio file '{path}' : {first_error}") from first_error

	return _to_stereo_44k(audio, int(sr))


class _LogStream:
	"""KaraFan prints HTML for its GUI : strip it and send it to the "karafan" logger."""

	def write(self, text):
		text = re.sub(r"<br\s*/?>", "\n", str(text))
		text = re.sub(r"<.*?>", "", text).replace("&nbsp;", " ").strip()
		if text:  logger.info(text)
		return len(text)

	def flush(self):
		pass


class _CallbackProgress:
	"""Adapter : KaraFan progress bar -> callback(done, total, unit)."""

	def __init__(self, callback: Callable[[int, int, str], None]):
		self.callback = callback;  self.value = 0;  self.total = 0;  self.unit = "Pass"

	def reset(self, total, unit="Pass"):
		self.value = 0;  self.total = total;  self.unit = unit
		self.callback(0, total, unit)

	def update(self, increment=1):
		self.value = min(self.value + increment, self.total) if self.total else self.value + increment
		self.callback(self.value, self.total, self.unit)


def separate_audio(
	audio_input: Union[str, "os.PathLike[str]", np.ndarray],
	sample_rate: int = SAMPLE_RATE,
	config: Optional[Dict] = None,
	*,
	preset: Optional[int] = None,
	models_dir: Optional[str] = None,
	progress: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
	"""
	Separate audio into vocals and music.

	Args:
		audio_input: path of an audio file (wav, flac, mp3, ogg ... mono or stereo, any sample rate),
			or a numpy array : (samples,), or (channels, samples) / (samples, channels) with 1 or 2 channels.
		sample_rate: sample rate of the numpy array (ignored for files, which are read at their own rate).
		config: optional overrides of the GUI settings, nested like the GUI config, e.g.
			{'OPTIONS': {'speed': 'Fast'}, 'PROCESS': {'vocal_1': 'Kim Vocal 2'}}.
			Sections : AUDIO (normalize, silent, infra_bass), PROCESS (models, high_pass, low_pass),
			OPTIONS (speed, chunk_size). See karafan/App/settings.py and `available_models()`.
			Default = the GUI defaults : MDX23C model, "Medium" speed.
		preset: 0 to 4 : one of the 5 GUI presets for the models (see settings.Presets). Applied before `config`.
		models_dir: folder where models are downloaded (and found afterwards).
			Default : $KARAFAN_MODELS_DIR or `default_models_dir()`.
		progress: optional callback(done, total, unit) called during processing and model downloads.

	Returns:
		dict with
			"vocals":      float32 array, shape (2, samples)
			"music":       float32 array, shape (2, samples)
			"normalized":  the input after normalisation (AUDIO.normalize, default : peak at -1 dB), same shape
			"sample_rate": 44100  (inputs are resampled to it, mono is duplicated to stereo)
		All 3 arrays have the same length as the (resampled) input.
		NOTE : vocals + music ~= normalized, not the raw input : the normalisation changes the level.

	Raises:
		FileNotFoundError, ValueError (bad input / config), TypeError, KaraFanError (model download / processing).

	Example:
		>>> result = separate_audio("song.mp3")
		>>> import soundfile as sf
		>>> sf.write("vocals.wav", result["vocals"].T, result["sample_rate"])
	"""
	if isinstance(audio_input, (str, os.PathLike)):
		path = os.fspath(audio_input)
		if not os.path.isfile(path):
			raise FileNotFoundError(f"Audio file not found: {path}")
		audio = _load_file(path)
	elif isinstance(audio_input, np.ndarray):
		audio = _to_stereo_44k(audio_input, int(sample_rate))
	else:
		raise TypeError("audio_input must be a file path or a numpy array")

	cfg = _build_config(config, preset)

	params = {
		'Gdrive': os.getcwd(),  # Not used to write anything in API mode
		'Project': os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
		'isColab': False,
		'CONSOLE': None,
		'models_path': os.path.abspath(models_dir or default_models_dir()),
	}
	if progress is not None:
		params['Progress'] = _CallbackProgress(progress)

	with _lock, contextlib.redirect_stdout(_LogStream()):
		model = inference.MusicSeparationModel(params, cfg, None)
		try:
			normalized, vocals, music = model.Separate_Audio(audio, SAMPLE_RATE)
		finally:
			del model;  gc.collect()
			try:
				import torch
				if torch.cuda.is_available():  torch.cuda.empty_cache()
			except Exception:
				pass

	return {
		'vocals': np.ascontiguousarray(vocals, dtype=np.float32),
		'music': np.ascontiguousarray(music, dtype=np.float32),
		'normalized': np.ascontiguousarray(normalized, dtype=np.float32),
		'sample_rate': SAMPLE_RATE,
	}


def separate(audio_input, *args, **kwargs) -> Dict[str, Any]:
	"""Alias for separate_audio()"""
	return separate_audio(audio_input, *args, **kwargs)


def extract_vocals(audio_input, *args, **kwargs) -> np.ndarray:
	"""Only the vocals : float32 array, shape (2, samples) @ 44100 Hz. Same arguments as separate_audio()."""
	return separate_audio(audio_input, *args, **kwargs)['vocals']


def extract_music(audio_input, *args, **kwargs) -> np.ndarray:
	"""Only the music : float32 array, shape (2, samples) @ 44100 Hz. Same arguments as separate_audio()."""
	return separate_audio(audio_input, *args, **kwargs)['music']
