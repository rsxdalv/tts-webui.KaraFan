# Version 5.4

# NOTE : keep this module light (no torch / onnxruntime import here) :
# the first line is parsed by the GUI & Colab updater to get the version.

import os

__version__ = "5.4.0"

# Static data shipped inside the package (Models.csv, MDX23C yaml config)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data")
