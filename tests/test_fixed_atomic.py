# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The Metal int64 atomic-add emulation matches a native two's-complement add.

Apple GPUs cannot atomic-add a 64-bit integer. ``atomicAddFixed`` splits the addend
into little-endian halves and adds them with 32-bit atomics, carrying from the low
word's returned old value. This checks that identity, including interleaved updates.
"""

from __future__ import annotations

from random import Random

MASK32 = 0xFFFFFFFF
MASK64 = (1 << 64) - 1


def _split(delta: int) -> tuple[int, int]:
    bits = delta & ((1 << 64) - 1)
    return bits & MASK32, bits >> 32


def _apply(lo: int, hi: int, delta: int) -> tuple[int, int]:
    add_lo, add_hi = _split(delta)
    old = lo
    lo = (lo + add_lo) & MASK32
    carry = 1 if (old + add_lo) > MASK32 else 0
    hi = (hi + add_hi + carry) & MASK32
    return lo, hi


def _as_signed(lo: int, hi: int) -> int:
    bits = (hi << 32) | lo
    if bits >= (1 << 63):
        bits -= 1 << 64
    return bits


def test_split_add_matches_int64_including_negatives() -> None:
    values = [0, 1, -1, 65536, -65536, 2**31 - 1, -(2**31), 2**40, -(2**50), 2**62, -(2**62)]
    for start in values:
        lo, hi = _split(start)
        total = start
        for delta in values:
            lo, hi = _apply(lo, hi, delta)
            total += delta
            assert _as_signed(lo, hi) == total


def test_interleaved_carries_match_the_sum() -> None:
    """Low halves commit immediately; high halves may land later, in any order."""
    adds = [0xFFFFFFFF, 2, -3, 0x100000000, -(1 << 33) + 5, 7, -1]
    lo = hi = 0
    pending: list[int] = []
    for delta in adds:
        add_lo, add_hi = _split(delta)
        old = lo
        lo = (lo + add_lo) & MASK32
        carry = 1 if (old + add_lo) > MASK32 else 0
        pending.append((add_hi + carry) & MASK32)
    for high in reversed(pending):
        hi = (hi + high) & MASK32
    assert _as_signed(lo, hi) == sum(adds)


def _sparse_atomic_schedule(start: int, adds: list[int], seed: int) -> tuple[int, int]:
    """Only nonzero word updates are atomic; high updates may land in any order.

    The independent reference is the full 64-bit modular sum. Randomly delaying
    high-word writes exercises the actual contract: readers run after the whole
    accumulation dispatch, not between the two words of one contribution.
    """
    rng = Random(seed)
    lo, hi = _split(start)
    pending: list[int] = []
    operations = 0
    for delta in adds:
        low_delta, high_delta = _split(delta)
        carry = 0
        if low_delta:
            old = lo
            lo = (lo + low_delta) & MASK32
            carry = int(lo < old)
            operations += 1
        high_delta = (high_delta + carry) & MASK32
        if high_delta:
            pending.append(high_delta)
            operations += 1
        if pending and rng.randrange(2):
            hi = (hi + pending.pop(rng.randrange(len(pending)))) & MASK32
    rng.shuffle(pending)
    for high_delta in pending:
        hi = (hi + high_delta) & MASK32
    return (hi << 32) | lo, operations


def test_sparse_word_updates_preserve_full_int64_sum() -> None:
    """Exercise zero words, carries, negative increments and 64-bit wraparound."""
    boundaries = [0, 1, -1, 2**32 - 1, 2**32, -(2**32), 2**63 - 1, -(2**63)]
    rng = Random(42)
    for start in boundaries:
        deltas = boundaries + [rng.randrange(-(2**63), 2**63) for _ in range(512)]
        actual, _ = _sparse_atomic_schedule(start, deltas, seed=42)
        assert actual == (start + sum(deltas)) & MASK64


def test_sparse_updates_omit_noop_atomics_without_changing_the_sum() -> None:
    cases = [
        (0, [0] * 100, 0),
        (0, [1] * 100, 100),
        (100, [-1] * 100, 100),
        (0, [2**32] * 100, 100),
        (0, [-1], 2),  # Low word underflows; the high word must change too.
        (2**32 - 1, [1], 2),  # Low word overflows; carry must not be dropped.
    ]
    for start, deltas, expected_operations in cases:
        actual, operations = _sparse_atomic_schedule(start, deltas, seed=7)
        assert actual == (start + sum(deltas)) & MASK64
        assert operations == expected_operations
