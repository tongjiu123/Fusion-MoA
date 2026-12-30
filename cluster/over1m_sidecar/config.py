"""Startup policy. All non-native paths are opt-in beyond Tier 1."""
import math
import os
from typing import Any
from dataclasses import dataclass, fields


class Over1MRescueError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = self.status_code = status


@dataclass(frozen=True)
class Config:
    rescue_tiers: tuple = ("T1",)
    upstream_base_url: str = ""
    max_concurrent: int = 4
    max_fanout: int = 6
    deadline_seconds: float = 180
    target_max_tokens: int = 850000
    cache_max_items: int = 32
    cache_ttl_seconds: float = 1800
    keepalive_seconds: float = 10

    disable_moa: bool = False
    upstream_api_key_file: str = ""
    universal_mode: bool = False
    enable_specialized_plugins: bool | None = None

    def __post_init__(self):
        if self.enable_specialized_plugins is None:
            object.__setattr__(self, "enable_specialized_plugins", not self.universal_mode)
        if not self.enable_specialized_plugins:
            object.__setattr__(self, "universal_mode", True)
        if self.rescue_tiers not in ((), ("T1",), ("T1", "T2"), ("T1", "T2", "T3")):
            raise ValueError("Invalid rescue tier sequence")
        for field in fields(self):
            if field.type in (int, float):
                v = getattr(self, field.name)
                if not math.isfinite(v) or v <= 0:
                    raise ValueError(field.name)
        if self.max_fanout > 6 or self.deadline_seconds > 300:
            raise ValueError("Fanout or deadline exceeds safety limit")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        values: dict[str, Any] = {}
        for field in fields(cls):
            raw = env.get("OVER1M_" + field.name.upper())
            if field.name in ("universal_mode", "enable_specialized_plugins", "disable_moa"):
                if field.name == "enable_specialized_plugins":
                    raw = env.get("OVER1M_ENABLE_PLUGINS")
                if raw is not None:
                    if raw not in ("0", "1"):
                        raise ValueError(field.name)
                    values[field.name] = raw == "1"
                continue
            if raw is not None and isinstance(field.type, type):
                values[field.name] = (tuple(x.strip() for x in raw.split(",") if x.strip())
                                      if field.type is tuple else field.type(raw))
        if "OVER1M_ENABLE_PLUGINS" in env:
            values.setdefault("universal_mode", True)
        return cls(**values)
