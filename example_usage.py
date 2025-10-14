#!/usr/bin/env python3
"""
Example usage of the KaraFan API

This script demonstrates how to use the KaraFan API to separate audio into
vocals and instrumental tracks.
"""

from karafan.api import separate_audio, extract_vocals, extract_music
import numpy as np

def example_from_file():
    """Example: Separate audio from a file"""
    print("Example 1: Separating audio from a file")
    print("-" * 50)
    
    # Separate audio file
    result = separate_audio("path/to/your/audio.mp3")
    
    # Access the separated tracks
    vocals = result["vocals"]
    music = result["music"]
    
    print(f"Vocals shape: {vocals.shape}")
    print(f"Music shape: {music.shape}")
    print()

def example_from_numpy():
    """Example: Separate audio from numpy array"""
    print("Example 2: Separating audio from numpy array")
    print("-" * 50)
    
    # Create sample audio data (1 second of stereo audio at 44.1kHz)
    sample_rate = 44100
    duration = 1.0
    audio_data = np.random.randn(2, int(sample_rate * duration))
    
    # Separate the audio
    result = separate_audio(audio_data, sample_rate=sample_rate)
    
    print(f"Input shape: {audio_data.shape}")
    print(f"Vocals shape: {result['vocals'].shape}")
    print(f"Music shape: {result['music'].shape}")
    print()

def example_convenience_functions():
    """Example: Using convenience functions"""
    print("Example 3: Using convenience functions")
    print("-" * 50)
    
    # Extract only vocals
    vocals = extract_vocals("path/to/your/audio.mp3")
    print(f"Extracted vocals shape: {vocals.shape}")
    
    # Extract only music
    music = extract_music("path/to/your/audio.mp3")
    print(f"Extracted music shape: {music.shape}")
    print()

def example_with_custom_config():
    """Example: Using custom configuration"""
    print("Example 4: Using custom configuration")
    print("-" * 50)
    
    # Define custom configuration
    config = {
        'AUDIO': {
            'output_format': 'flac',
            'infra_bass': True,
        },
        'OPTIONS': {
            'speed': 'Fast',  # Options: 'Fastest', 'Fast', 'Medium', 'Slow', 'Slowest'
        },
    }
    
    # Separate with custom config
    result = separate_audio(
        "path/to/your/audio.mp3",
        config=config
    )
    
    print(f"Separated with custom config")
    print(f"Vocals shape: {result['vocals'].shape}")
    print()

def example_save_to_file():
    """Example: Save separated audio to files"""
    print("Example 5: Saving separated audio to files")
    print("-" * 50)
    
    import soundfile as sf
    
    # Separate audio
    result = separate_audio("path/to/your/audio.mp3")
    
    # Save vocals to file
    sf.write("vocals.wav", result["vocals"].T, 44100)
    print("Saved vocals to vocals.wav")
    
    # Save music to file
    sf.write("music.wav", result["music"].T, 44100)
    print("Saved music to music.wav")
    print()

if __name__ == "__main__":
    print("=" * 50)
    print("KaraFan API Examples")
    print("=" * 50)
    print()
    
    # Note: These examples require actual audio files to work
    # Uncomment and modify the examples below to test with your audio files
    
    # example_from_file()
    # example_from_numpy()
    # example_convenience_functions()
    # example_with_custom_config()
    # example_save_to_file()
    
    print("Note: Uncomment the examples above and provide valid audio file paths to test.")
    print()
    print("Quick start:")
    print("  from karafan.api import separate_audio")
    print("  result = separate_audio('your_audio.mp3')")
    print("  vocals = result['vocals']")
    print("  music = result['music']")
