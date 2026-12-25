"""Configuration loader and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict, Union
import yaml


def get_project_root() -> Path:
    """Return the repository root directory (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Load YAML configuration from config.yaml."""
    if config_path is None:
        path = get_project_root() / "config.yaml"
    else:
        path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: Union[str, Path]) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return get_project_root() / p
