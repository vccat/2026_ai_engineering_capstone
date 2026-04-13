from pathlib import Path

def get_project_root() -> Path:
    """
    Returns the project root directory by searching upward
    for a pyproject.toml file.
    """
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists() or (parent / "README.md").exists():
            return parent
    raise RuntimeError("Project root not found (pyproject.toml missing?)")