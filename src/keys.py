"""API keys, read by variable name from an env file.

The file is the one named by CERTID_ENV_FILE, or `.env` at the repo root if that
variable is unset. Lines are KEY=VALUE; blank lines and lines starting with # are
skipped. Values from the file replace any already in the environment, so the file
is the single source. Values are never printed or logged.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY")


def env_file() -> Path:
    p = os.environ.get("CERTID_ENV_FILE")
    return Path(p) if p else ROOT / ".env"


def parse(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name.startswith("export "):
            name = name[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and value:
            out[name] = value
    return out


def load_keys() -> list[str]:
    """Put the known keys found in the env file into os.environ; return their names."""
    path = env_file()
    if not path.exists():
        return []
    found = parse(path)
    loaded = []
    for name in NAMES:
        if name in found:
            os.environ[name] = found[name]
            loaded.append(name)
    return loaded


def get_key(name: str) -> str:
    load_keys()
    k = os.environ.get(name)
    if not k:
        raise RuntimeError(f"{name} is not set; put it in the file named by CERTID_ENV_FILE")
    return k
