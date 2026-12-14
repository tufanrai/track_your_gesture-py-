import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the gesture_slides package
sys.path.insert(0, str(HERE))         # synthetic.py
