"""Stratified reservoir sampling (feature 07): a simple random sample of each label's actions.

Strata = the shown label. In each stratum, Algorithm R (J. S. Vitter, "Random sampling with a
reservoir", ACM TOMS 11(1), 1985): the first k items are kept; item number n > k replaces a
random kept item with probability k / n. At every moment each stratum holds a simple random
sample of the items offered so far, without knowing their number in advance.
"""

from __future__ import annotations

import random
import time
from typing import Generic, NamedTuple, TypeVar

T = TypeVar("T")


class Offer(NamedTuple, Generic[T]):
    kept: bool  # the item is in the sample now
    slot: int | None  # its place in the stratum's sample, 1..k
    replaced: T | None  # the item it pushed out, or None


class StratifiedReservoir(Generic[T]):
    def __init__(self, k: int, seed: int | None = None) -> None:
        self.k = k
        # None = a new seed from the clock; it is written in the report to redraw the sample.
        self.seed = seed if seed is not None else time.time_ns() % 2**32
        self._rng = random.Random(self.seed)
        self._kept: dict[str, list[T]] = {}
        self._seen: dict[str, int] = {}

    def offer(self, label: str, item: T) -> Offer[T]:
        seen = self._seen.get(label, 0) + 1
        self._seen[label] = seen
        kept = self._kept.setdefault(label, [])
        if len(kept) < self.k:
            kept.append(item)
            return Offer(True, len(kept), None)
        index = self._rng.randrange(seen)  # 0 .. seen-1: chance k / seen to be < k
        if index < self.k:
            replaced = kept[index]
            kept[index] = item
            return Offer(True, index + 1, replaced)
        return Offer(False, None, None)

    def samples(self) -> dict[str, list[T]]:
        return {label: list(items) for label, items in self._kept.items()}

    def counts(self) -> dict[str, int]:
        """Items offered per label (the size of each stratum)."""
        return dict(self._seen)
