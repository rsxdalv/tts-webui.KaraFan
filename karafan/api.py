"""
KaraFan API

This module provides a simple API for separating audio tracks into vocals and music.

MIT License - Copyright (c) 2023 - Captain FLAM & Jarredou
https://github.com/Captain-FLAM/KaraFan
"""

import os
import sys
import tempfile
import numpy as np
from typing import Dict, Union, Optional

# Import the core modules
from . import App
from .App import audio_utils
from .App import inference
from .App import settings


def separate_audio(
    audio_input: Union[str, np.ndarray],
    sample_rate: int = 44100,
    output_format: str = "wav",
    config: Optional[Dict] = None,
) -> Dict[str, np.ndarray]:
    """
    Separate audio into vocals and instrumental tracks.
    
    Args:
        audio_input: Either a file path (str) or audio data as numpy array (shape: [2, samples])
        sample_rate: Sample rate of the audio (default: 44100 Hz)
        output_format: Output format for temporary files (default: "wav")
        config: Optional configuration dictionary. If None, default configuration is used.
    
    Returns:
        Dictionary with the following keys:
            - "vocals": numpy array with vocal track (shape: [2, samples])
            - "music": numpy array with instrumental track (shape: [2, samples])
            - "normalized": numpy array with normalized original audio (shape: [2, samples])
    
    Example:
        >>> # From file
        >>> result = separate_audio("song.mp3")
        >>> vocals = result["vocals"]
        >>> music = result["music"]
        
        >>> # From numpy array
        >>> audio_data = np.random.randn(2, 44100)  # 1 second of stereo audio
        >>> result = separate_audio(audio_data, sample_rate=44100)
    """
    
    # Handle audio input
    if isinstance(audio_input, str):
        # Load audio from file
        if not os.path.exists(audio_input):
            raise FileNotFoundError(f"Audio file not found: {audio_input}")
        audio_file = audio_input
        audio_data, sr = audio_utils.Load_Audio(audio_file, sample_rate)
    elif isinstance(audio_input, np.ndarray):
        # Use provided numpy array
        audio_data = audio_input
        sr = sample_rate
        
        # Create temporary file for the audio
        with tempfile.NamedTemporaryFile(suffix=f".{output_format}", delete=False) as tmp:
            audio_file = tmp.name
            # Save the audio data to temporary file
            import soundfile as sf
            sf.write(audio_file, audio_data.T, sr)
    else:
        raise TypeError("audio_input must be either a file path (str) or numpy array")
    
    # Ensure audio data is in correct shape [channels, samples]
    if audio_data.ndim == 1:
        audio_data = np.asfortranarray([audio_data, audio_data])
    elif audio_data.shape[0] > audio_data.shape[1]:
        audio_data = audio_data.T
    
    # Load default configuration if not provided
    if config is None:
        # Create minimal default config
        config = {
            'AUDIO': {
                'input': '',
                'output': tempfile.gettempdir(),
                'output_format': output_format,
                'infra_bass': False,
            },
            'PROCESS': {
                'normalize': -1.0,
                'silent': -1,
                'high_pass': 0,
                'low_pass': 0,  # Will be 14 KHz
                'music_1': '',
                'music_2': '',
                'vocal_1': '',
                'vocal_2': '',
                'bleed_1': '',
                'bleed_2': '',
                'bleed_3': '',
                'bleed_4': '',
                'bleed_5': '',
                'bleed_6': '',
            },
            'OPTIONS': {
                'speed': 'Medium',
                'chunk_size': 500000,
            },
            'BONUS': {
                'DEBUG': False,
                'GOD_MODE': False,
                'KILL_on_END': False,
                'large_gpu': False,
            }
        }
    
    # Create minimal params
    current_dir = os.getcwd()
    project_dir = os.path.dirname(os.path.abspath(__file__))
    
    params = {
        'Gdrive': current_dir,
        'Project': project_dir,
        'isColab': False,
        'CONSOLE': None,
    }
    
    # Create a dummy wxForm for the API (None indicates non-GUI mode)
    wxForm = None
    
    # Initialize the separation model
    try:
        model = inference.MusicSeparationModel(params, config, wxForm)
        
        # Run separation
        model.SEPARATE(audio_file, BATCH_MODE=False)
        
        # Load the separated audio files
        song_name = os.path.splitext(os.path.basename(audio_file))[0]
        output_dir = os.path.join(config['AUDIO']['output'], song_name)
        
        # Find the output files
        vocal_file = None
        music_file = None
        normalized_file = None
        
        if os.path.exists(output_dir):
            for filename in os.listdir(output_dir):
                if 'Vocal FINAL' in filename or 'vocals' in filename.lower():
                    vocal_file = os.path.join(output_dir, filename)
                elif 'Music FINAL' in filename or 'instrumental' in filename.lower():
                    music_file = os.path.join(output_dir, filename)
                elif 'NORMALIZED' in filename:
                    normalized_file = os.path.join(output_dir, filename)
        
        # Load the separated tracks
        result = {}
        
        if vocal_file and os.path.exists(vocal_file):
            vocals, _ = audio_utils.Load_Audio(vocal_file, sample_rate)
            result['vocals'] = vocals
        
        if music_file and os.path.exists(music_file):
            music, _ = audio_utils.Load_Audio(music_file, sample_rate)
            result['music'] = music
        
        if normalized_file and os.path.exists(normalized_file):
            normalized, _ = audio_utils.Load_Audio(normalized_file, sample_rate)
            result['normalized'] = normalized
        else:
            # If normalized file doesn't exist, use the original audio data
            result['normalized'] = audio_data
        
        # If separation failed or files not found, return original audio
        if 'vocals' not in result or 'music' not in result:
            raise RuntimeError("Separation failed: output files not found")
        
        return result
        
    except Exception as e:
        raise RuntimeError(f"Audio separation failed: {str(e)}") from e
    
    finally:
        # Clean up temporary file if we created one
        if isinstance(audio_input, np.ndarray) and os.path.exists(audio_file):
            try:
                os.remove(audio_file)
            except:
                pass


# Convenience function aliases
def separate(audio_input: Union[str, np.ndarray], **kwargs) -> Dict[str, np.ndarray]:
    """Alias for separate_audio()"""
    return separate_audio(audio_input, **kwargs)


def extract_vocals(audio_input: Union[str, np.ndarray], **kwargs) -> np.ndarray:
    """
    Extract only the vocal track from audio.
    
    Returns:
        numpy array with vocal track (shape: [2, samples])
    """
    result = separate_audio(audio_input, **kwargs)
    return result['vocals']


def extract_music(audio_input: Union[str, np.ndarray], **kwargs) -> np.ndarray:
    """
    Extract only the instrumental/music track from audio.
    
    Returns:
        numpy array with music track (shape: [2, samples])
    """
    result = separate_audio(audio_input, **kwargs)
    return result['music']
