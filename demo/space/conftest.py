import os
import sys
from pathlib import Path

# Tests run the Space with recorded answers on CPU.
os.environ.setdefault("FAKE_MODEL", "1")
sys.path.insert(0, str(Path(__file__).parent))
