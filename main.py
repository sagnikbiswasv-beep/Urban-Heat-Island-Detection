"""Convenience launcher for the Streamlit app (optional)."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
app = ROOT / "app.py"
raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)]))
