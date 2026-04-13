from pathlib import Path
import os

# project root = where pyproject.toml lives
ROOT = Path(__file__).resolve().parent.parent

if not (ROOT / "pyproject.toml").exists():
    raise RuntimeError(
        "Please run commands from the project root "
        "(the directory containing pyproject.toml)."
    )

# allow override via environment variable
DATA = Path(os.environ.get("CHATBOT_DATA_DIR", ROOT / "data")).resolve()