"""
KaraFan - The BEST music separation software with help of A.I.

MIT License - Copyright (c) 2023 - Captain FLAM & Jarredou
https://github.com/Captain-FLAM/KaraFan
"""

__version__ = "5.4.0"

# Expose api module for: from karafan.api import separate_audio
from . import api

__all__ = ['__version__', 'api']
