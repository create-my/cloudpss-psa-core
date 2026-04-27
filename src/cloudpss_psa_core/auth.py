from __future__ import annotations

from pathlib import Path

from cloudpss import setToken


def load_token(token_path: str = ".cloudpss_token") -> str:
    path = Path(token_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing token file: {path}")
    return path.read_text(encoding="utf-8").strip()


def configure_token(token_path: str = ".cloudpss_token") -> str:
    token = load_token(token_path)
    setToken(token)
    return token
