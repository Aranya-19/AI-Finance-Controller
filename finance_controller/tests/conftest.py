import os
import sys

# Make the project modules importable, and keep every test on the legacy
# data folder unless a test explicitly says otherwise.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("FC_DATA_DIR", None)
os.environ["ANTHROPIC_API_KEY"] = ""      # force the offline, deterministic agent
