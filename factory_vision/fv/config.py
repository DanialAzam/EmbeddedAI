"""Config loading. All paths are resolved relative to the factory_vision/ folder."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"

_ENV = re.compile(r"\$\{(\w+)\}")


_WARNED: set[str] = set()


def _expand_env(text: str) -> str:
    """Replace ${VAR} with the environment variable. Warns once when it is not set (e.g. DAHUA_PASS)."""
    def sub(m):
        if m.group(1) not in os.environ and m.group(1) not in _WARNED:
            _WARNED.add(m.group(1))
            print(f"WARNING: environment variable {m.group(1)} is not set (used in config)")
        return os.environ.get(m.group(1), "")
    return _ENV.sub(sub, text)


def _expand(obj):
    """Expand ${VAR} inside parsed values (never in the YAML text, where a backslash or quote in a
    password would be read as YAML syntax)."""
    if isinstance(obj, str):
        return _expand_env(obj)
    if isinstance(obj, list):
        return [_expand(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    return obj


def load_settings(path: str | Path | None = None) -> dict:
    path = Path(path) if path else CONFIG_DIR / "settings.yaml"
    return _expand(yaml.safe_load(path.read_text()))


def load_cameras(path: str | Path | None = None, only_enabled: bool = True) -> list[dict]:
    path = Path(path) if path else CONFIG_DIR / "cameras.yaml"
    cams = _expand(yaml.safe_load(path.read_text()))["cameras"]
    return [c for c in cams if c.get("enabled", True) or not only_enabled]


def zones_path() -> Path:
    return CONFIG_DIR / "zones.json"


def load_zones() -> dict:
    """{camera_id: {"_size": [w, h], "zones": [{"name", "type", "points": [[x, y], ...]}]}}.
    Points are pixels of a frame of size _size; they are rescaled to the live frame size."""
    p = zones_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save_zones(zones: dict) -> None:
    zones_path().write_text(json.dumps(zones, indent=2))


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def db_url(settings: dict) -> str:
    """Make relative sqlite paths relative to factory_vision/."""
    url = os.environ.get("FV_DATABASE_URL") or settings["database"]["url"]
    prefix = "sqlite:///"
    if url.startswith(prefix) and not url[len(prefix):].startswith("/"):
        target = ROOT / url[len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        url = prefix + str(target)
    return url
