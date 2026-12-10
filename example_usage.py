#!/usr/bin/env python3
"""
Example usage of the KaraFan API.

    python example_usage.py  path/to/song.mp3

Writes  <song>_vocals.wav  and  <song>_music.wav  next to the current folder.
The first run downloads the AI model (~450 MB) into the user cache folder (or $KARAFAN_MODELS_DIR).
A GPU is strongly recommended : on CPU, expect several times the duration of the song.
"""

import os, sys, logging

import numpy as np
import soundfile as sf

from karafan.api import separate_audio, extract_vocals, available_models


def main(path):
    # See what KaraFan does (model download, steps ...) : it logs to the "karafan" logger
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    name = os.path.splitext(os.path.basename(path))[0]

    # 1 - From a file : any sample rate, mono or stereo
    result = separate_audio(
        path,
        progress=lambda done, total, unit: None,   # optional : callback(done, total, unit)
    )
    print("sample rate :", result["sample_rate"], "- vocals :", result["vocals"].shape)  # (2, samples), float32

    # Arrays are (channels, samples) : soundfile wants (samples, channels)
    sf.write(f"{name}_vocals.wav", result["vocals"].T, result["sample_rate"])
    sf.write(f"{name}_music.wav", result["music"].T, result["sample_rate"])

    # 2 - From a numpy array (here : 1 second of noise at 22.05 kHz, mono)
    noise = np.random.randn(22050).astype(np.float32) * 0.1
    vocals = extract_vocals(noise, sample_rate=22050)
    print("from array :", vocals.shape)

    # 3 - Faster / slower, other models. Same sections & keys as the GUI settings.
    print("models :", available_models())
    fast = separate_audio(path, config={"OPTIONS": {"speed": "Fastest"}})
    best = separate_audio(path, preset=3)   # 0 to 4 : the 5 presets of the GUI (more models = slower, cleaner)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
