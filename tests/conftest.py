import os, sys

# Run the tests against the checkout, even if karafan is not pip-installed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
