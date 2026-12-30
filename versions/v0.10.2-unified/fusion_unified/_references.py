"""Load repository-local Python sources without adding anything to sys.path."""
from importlib import import_module
from importlib.machinery import FileFinder, SourceFileLoader
from pathlib import Path
import sys
from types import ModuleType

_V0102_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]


class _ReadOnlySource(SourceFileLoader):
    def set_data(self, path, data, **kwargs):
        # No __pycache__ writes even when the embedding process enables them.
        pass


def _namespace(name, directory):
    # A private path entry gives relative imports the same read-only loader.
    package = ModuleType(f"{__package__}._{name}")
    entry = f"<{package.__name__}>"
    package.__path__ = [entry]
    sys.path_importer_cache[entry] = FileFinder(str(directory), (_ReadOnlySource, [".py"]))
    sys.modules[package.__name__] = package
    return package.__name__


_context = _namespace("context", _V0102_ROOT / "collective_context")
_legacy = _namespace("legacy", _REPO_ROOT / "cluster" / "gateway" / "v0948_next")
_sidecar = _namespace("sidecar", _REPO_ROOT / "cluster" / "over1m_sidecar")


def native_module(name):
    # The v0.10 independent candidate packet is separate from Gateway memo review.
    package = _context if name in {"ledger", "shards", "views", "proposal_review"} else _legacy
    return import_module("." + name, package)


def sidecar_module(name):
    return import_module("." + name, _sidecar)
