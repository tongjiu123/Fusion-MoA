"""Standalone overlength chat rescue. No upstream is contacted on import."""
from .config import Config, Over1MRescueError

__all__ = ["Config", "Over1MRescueError"]
