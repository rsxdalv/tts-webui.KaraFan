# Installation Guide

## Installing KaraFan as a Python Package

KaraFan can now be installed as a standard Python package using pip.

### Prerequisites

- Python 3.9 or higher
- pip (Python package installer)
- A CUDA-capable GPU (recommended) or CPU

### Installation Steps

#### 1. Install from source (editable mode)

```bash
# Clone the repository
git clone https://github.com/Captain-FLAM/KaraFan.git
cd KaraFan

# Install in editable mode with all dependencies
pip install -e .
```

#### 2. Install with GUI support

```bash
pip install -e ".[gui]"
```

This will install additional dependencies required for the graphical user interface (wxPython, ipywidgets, etc.).

#### 3. Install for development

```bash
pip install -e ".[dev]"
```

This will install testing dependencies (pytest, pytest-cov).

### Using the API

Once installed, you can import and use KaraFan in your Python code:

```python
from api import separate_audio, extract_vocals, extract_music

# Separate audio from a file
result = separate_audio("path/to/audio.mp3")

# Access the separated tracks
vocals = result["vocals"]  # numpy array with vocal track
music = result["music"]    # numpy array with instrumental track

# Or use convenience functions
vocals = extract_vocals("path/to/audio.mp3")
music = extract_music("path/to/audio.mp3")
```

### API Reference

#### `separate_audio(audio_input, sample_rate=44100, output_format="wav", config=None)`

Separate audio into vocals and instrumental tracks.

**Parameters:**
- `audio_input` (str or numpy.ndarray): Either a file path or audio data as numpy array (shape: [2, samples])
- `sample_rate` (int, optional): Sample rate of the audio (default: 44100 Hz)
- `output_format` (str, optional): Output format for temporary files (default: "wav")
- `config` (dict, optional): Configuration dictionary. If None, default configuration is used.

**Returns:**
- `dict`: Dictionary with the following keys:
  - `"vocals"`: numpy array with vocal track (shape: [2, samples])
  - `"music"`: numpy array with instrumental track (shape: [2, samples])
  - `"normalized"`: numpy array with normalized original audio (shape: [2, samples])

**Example:**
```python
from api import separate_audio

# From file
result = separate_audio("song.mp3")
vocals = result["vocals"]
music = result["music"]

# From numpy array
import numpy as np
audio_data = np.random.randn(2, 44100)  # 1 second of stereo audio
result = separate_audio(audio_data, sample_rate=44100)
```

#### `extract_vocals(audio_input, **kwargs)`

Extract only the vocal track from audio.

**Returns:**
- `numpy.ndarray`: Vocal track (shape: [2, samples])

#### `extract_music(audio_input, **kwargs)`

Extract only the instrumental/music track from audio.

**Returns:**
- `numpy.ndarray`: Music track (shape: [2, samples])

### Troubleshooting

#### CUDA/GPU Issues

If you have a CUDA-capable GPU, make sure you have the correct PyTorch version installed:

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Missing Dependencies

If you encounter missing dependencies, you can install them manually:

```bash
pip install numpy scipy librosa soundfile onnxruntime-gpu ml_collections PyYAML regex requests
```

#### CPU-only Installation

If you don't have a GPU, you can use the CPU version of onnxruntime:

```bash
pip uninstall onnxruntime-gpu
pip install onnxruntime
```

Note: CPU processing will be significantly slower than GPU processing.

### Additional Notes

- The first time you run the separation, models will be downloaded automatically (approximately 200MB)
- GPU with at least 4GB VRAM is recommended for optimal performance
- Processing time depends on audio length and your hardware

For more information, visit the [KaraFan GitHub repository](https://github.com/Captain-FLAM/KaraFan).
