from __future__ import annotations

import os
from pathlib import Path


def load_dotenv_file(path: str | Path = ".env") -> dict[str, str]:
    """Minimal zero-dependency `.env` loader that populates unset os.environ keys."""
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            if key not in os.environ or not os.environ[key]:
                os.environ[key] = val
    return loaded
