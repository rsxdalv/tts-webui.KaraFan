"""
KaraFan - The BEST music separation software with help of A.I.

MIT License - Copyright (c) 2023 - Captain FLAM & Jarredou
https://github.com/Captain-FLAM/KaraFan
"""

__version__ = "5.4.0"

# Import the API functions for easy access
from .api import (
    separate_audio,
    separate,
    extract_vocals,
    extract_music,
)

__all__ = [
    'separate_audio',
    'separate',
    'extract_vocals',
    'extract_music',
    '__version__',
]
