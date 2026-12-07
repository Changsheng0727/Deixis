"""Pytest helpers for the bench lane.

The tests run from the repository root with any venv that has the bench
requirements, so the repository root is put on sys.path for `from data.hf_job import SCHEMA`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
