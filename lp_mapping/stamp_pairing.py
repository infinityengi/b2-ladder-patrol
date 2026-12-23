"""Pair RGB and depth frames by header stamp from short buffers.

The explorer's callbacks run seconds late and depth and colour arrive on separate topics, so
"the latest RGB with the latest depth" can be several tenths of a second apart (job 200510:
101 of 116 frames were rejected by that rule).  Keeping the last few frames of each stream and
pairing the newest RGB with the *nearest-in-time* depth removes that artificial skew without
loosening the freshness limit: a pair still has to be within ``max_gap_s``.
"""
from __future__ import annotations

from collections import deque


class StampBuffer:
    """Bounded (stamp, item) buffer; stamps are header times in seconds."""

    def __init__(self, maxlen: int = 8):
        self._items: deque = deque(maxlen=int(maxlen))

    def add(self, stamp: float, item) -> None:
        stamp = float(stamp)
        if self._items and stamp <= self._items[-1][0]:
            return  # duplicate or out-of-order frame
        self._items.append((stamp, item))

    def __len__(self) -> int:
        return len(self._items)

    def latest(self):
        return self._items[-1] if self._items else None

    def nearest(self, stamp: float):
        if not self._items:
            return None
        return min(self._items, key=lambda entry: abs(entry[0] - float(stamp)))


def pair_nearest(rgb_buffer: StampBuffer, depth_buffer: StampBuffer, max_gap_s: float):
    """Newest RGB with the nearest depth: ``(rgb, depth, gap_s, ok)`` or ``None`` if empty.

    ``rgb`` and ``depth`` are the ``(stamp, item)`` entries; ``ok`` is ``gap_s <= max_gap_s``.
    """

    rgb = rgb_buffer.latest()
    if rgb is None:
        return None
    depth = depth_buffer.nearest(rgb[0])
    if depth is None:
        return None
    gap = abs(depth[0] - rgb[0])
    return rgb, depth, gap, gap <= max_gap_s
