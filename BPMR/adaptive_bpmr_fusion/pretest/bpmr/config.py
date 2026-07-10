from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def load_config(path: str | Path = "config.json") -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)
