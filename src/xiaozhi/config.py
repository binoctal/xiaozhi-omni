"""Settings: non-secret YAML in the repo + secrets from the .env outside the repo."""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
# Outside-the-repo home for state, caches and artifacts; movable via env.
BOT_HOME = pathlib.Path(os.environ.get("XIAOZHI_HOME",
                                    str(pathlib.Path.home() / "xiaozhi-home")))
ENV_PATH = BOT_HOME / ".env"
CONFIG_PATH = ROOT / "config" / "bot.yaml"
STATE_PATH = BOT_HOME / "state.json"
BREAKER_PATH = BOT_HOME / "BREAKER"
CHIME_STATE = BOT_HOME / "chime-state.json"
LOG_DIR = BOT_HOME / "logs"


def load_env(path: pathlib.Path = ENV_PATH) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


@dataclass
class Settings:
    raw: dict[str, Any]
    env: dict[str, str]

    @property
    def display(self) -> str:
        return self.raw["display"]

    @property
    def target_groups(self) -> list[str]:
        groups = self.raw.get("target_groups")
        if groups:
            return [str(g) for g in groups]
        return [str(self.raw["target_group"])]  # legacy single-group key

    @property
    def target_group(self) -> str:
        return self.target_groups[0]

    @property
    def self_names(self) -> list[str]:
        return list(self.raw["self_names"])

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})


def load(config_path: pathlib.Path = CONFIG_PATH, env_path: pathlib.Path = ENV_PATH) -> Settings:
    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Settings(raw=raw, env=load_env(env_path))
