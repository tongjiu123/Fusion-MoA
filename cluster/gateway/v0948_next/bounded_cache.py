"""Process-local LRU stores with per-entry expiry."""

from collections import OrderedDict
from collections.abc import Iterable, Iterator, MutableMapping
import time
from typing import Generic, TypeVar


K = TypeVar("K")
V = TypeVar("V")


class BoundedTTLDict(MutableMapping[K, V]):
    """Reads update LRU order. Writes renew the TTL."""

    def __init__(self, *, max_entries: int = 4096, ttl_seconds: float = 7200.0):
        if max_entries <= 0 or ttl_seconds <= 0:
            raise ValueError("cache capacity and TTL must be positive")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[K, V] = OrderedDict()
        # Expiry order stays independent of read order so pruning is amortized O(1).
        self._expiry: OrderedDict[K, float] = OrderedDict()

    def _prune(self, now: float) -> None:
        while self._expiry:
            key, expires_at = next(iter(self._expiry.items()))
            if expires_at > now:
                break
            del self[key]

    def __getitem__(self, key: K) -> V:
        self._prune(time.monotonic())
        value = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key: K, value: V) -> None:
        now = time.monotonic()
        self._prune(now)
        self._entries[key] = value
        self._entries.move_to_end(key)
        self._expiry[key] = now + self._ttl_seconds
        self._expiry.move_to_end(key)
        if len(self._entries) > self._max_entries:
            oldest, _ = self._entries.popitem(last=False)
            del self._expiry[oldest]

    def __delitem__(self, key: K) -> None:
        del self._entries[key]
        del self._expiry[key]

    def __iter__(self) -> Iterator[K]:
        self._prune(time.monotonic())
        return iter(tuple(self._entries))

    def __len__(self) -> int:
        self._prune(time.monotonic())
        return len(self._entries)


class BoundedTTLSet(Generic[K]):
    def __init__(
        self, values: Iterable[K] = (), *, max_entries: int = 4096, ttl_seconds: float = 7200.0,
    ):
        self._entries = BoundedTTLDict[K, None](
            max_entries=max_entries, ttl_seconds=ttl_seconds,
        )
        for value in values:
            self.add(value)

    def __contains__(self, value: object) -> bool:
        return value in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, value: K) -> None:
        self._entries[value] = None
