# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fixed-point arithmetic and the optional upstream-compatible int32 path.

Apple GPUs cannot atomic-add a 64-bit integer. ``atomicAddFixed`` splits the addend
into little-endian halves and adds them with 32-bit atomics, carrying from the low
word's returned old value. This checks that identity, including interleaved updates.
CPU shader tests execute the production conversions and verify the independent
scales. GPU tests execute the atomic-add and removal-score helpers in both modes,
including saturation under concurrent updates; they skip unavailable backends.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.memory.ndbuffer import make_ndbuffer

MASK32 = 0xFFFFFFFF
SHADERS = Path(__file__).resolve().parents[1] / "shaders"

_CONVERSION_SHADER = """
#include "common/fixed_point.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void fixedRoundTrip(uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> values, RWStructuredBuffer<fixed_t> encoded,
    RWStructuredBuffer<float> decoded, RWStructuredBuffer<float> constants, uniform uint count)
{
    if (tid.x >= count) return;
    encoded[tid.x] = toFixed(values[tid.x]);
    decoded[tid.x] = fromFixed(encoded[tid.x]);
    if (tid.x == 0u)
    {
        constants[0] = float(sizeof(fixed_t));
        constants[1] = FIXED_SCALE;
        constants[2] = REMOVAL_COST_SCALE;
        constants[3] = ETA_FIXED_SCALE;
    }
}
"""

_ATOMIC_SHADER = """
#include "densify/removal_cost.slang"
[shader("compute")]
[numthreads(64, 1, 1)]
void fixedAccumulate(uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> values, RWStructuredBuffer<fixed_t> sums, uniform uint count)
{
    if (tid.x >= count) return;
    atomicAddFixed(sums, tid.x % 4u, toFixed(values[tid.x]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void removalAccumulate(uint3 tid : SV_DispatchThreadID,
    StructuredBuffer<float> energies, StructuredBuffer<uint> indices,
    RWStructuredBuffer<fixed_t> scores, uniform uint count)
{
    if (tid.x >= count) return;
    addRemovalScore(scores, indices[tid.x], energies[tid.x] * REMOVAL_COST_SCALE);
}
"""


@pytest.fixture(scope="module", params=["int64", "int32"])
def fixed_shader(request, tmp_path_factory):
    precision = request.param
    defines = {"FIXED_POINT_INT32": "1"} if precision == "int32" else {}
    try:
        device = spy.Device(type=spy.DeviceType.cpu, compiler_options={
            "include_paths": [spy.SHADER_PATH, str(SHADERS)], "defines": defines,
        })
    except RuntimeError as exc:
        pytest.skip(f"Slang CPU target unavailable: {exc}")
    try:
        path = tmp_path_factory.mktemp(f"fixed-{precision}") / "arithmetic.slang"
        path.write_text(_CONVERSION_SHADER, encoding="utf-8")
        kernels = {"fixedRoundTrip": device.create_compute_kernel(
            device.load_program(str(path), ["fixedRoundTrip"]))}
        yield device, kernels, precision
    finally:
        device.close()


@pytest.fixture(scope="module", params=[(backend, precision)
                for backend in ("vulkan", "d3d12", "metal")
                for precision in ("int64", "int32")])
def fixed_atomic_shader(request, tmp_path_factory):
    backend, precision = request.param
    try:
        device = create_device(backend=backend, fixed_point=precision)
    except RuntimeError as exc:
        pytest.skip(f"{backend}/{precision} unavailable: {exc}")
    try:
        path = tmp_path_factory.mktemp(f"fixed-{backend}-{precision}") / "atomics.slang"
        path.write_text(_ATOMIC_SHADER, encoding="utf-8")
        kernels = {entry: device.create_compute_kernel(device.load_program(str(path), [entry]))
                   for entry in ("fixedAccumulate", "removalAccumulate")}
        yield device, kernels, precision
    finally:
        device.close()


def _buffer(device, dtype: str, data: np.ndarray):
    buffer = make_ndbuffer(device, dtype, data.shape)
    buffer.copy_from_numpy(np.ascontiguousarray(data))
    return buffer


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


def test_production_fixed_conversion_and_independent_scales(fixed_shader) -> None:
    device, kernels, precision = fixed_shader
    is_int32 = precision == "int32"
    dtype, numpy_type = ("int", np.int32) if is_int32 else ("int64_t", np.int64)
    scale = 4096 if is_int32 else 65536
    removal_scale = 16384 if is_int32 else 1073741824
    # 1/8192 survives int64 quantization but becomes zero in the optional int32 mode.
    values = np.array([0, 1, -1, 1 / 8192, -1 / 8192, 1.125, -1.125,
                       262144, -262144], dtype=np.float32)
    encoded = _buffer(device, dtype, np.zeros(len(values), dtype=numpy_type))
    decoded = _buffer(device, "float", np.zeros(len(values), dtype=np.float32))
    constants = _buffer(device, "float", np.zeros(4, dtype=np.float32))
    inputs = _buffer(device, "float", values)
    kernels["fixedRoundTrip"].dispatch(
        thread_count=[len(values), 1, 1], count=len(values), values=inputs.storage,
        encoded=encoded.storage, decoded=decoded.storage, constants=constants.storage)
    device.wait_for_idle()
    expected = np.trunc(values.astype(np.float64) * scale).astype(numpy_type)
    np.testing.assert_array_equal(encoded.to_numpy(), expected)
    np.testing.assert_array_equal(decoded.to_numpy(), expected / scale)
    np.testing.assert_array_equal(constants.to_numpy(),
                                  [4 if is_int32 else 8, scale, removal_scale, 65536])


def test_production_signed_atomic_accumulation(fixed_atomic_shader) -> None:
    device, kernels, precision = fixed_atomic_shader
    dtype, numpy_type, scale = ("int", np.int32, 4096) if precision == "int32" else (
        "int64_t", np.int64, 65536)
    values = np.random.default_rng(42).uniform(-16, 16, 4096).astype(np.float32)
    inputs = _buffer(device, "float", values)
    sums = _buffer(device, dtype, np.zeros(4, dtype=numpy_type))
    kernels["fixedAccumulate"].dispatch(thread_count=[len(values), 1, 1],
                                       count=len(values), values=inputs.storage, sums=sums.storage)
    device.wait_for_idle()
    quantized = np.trunc(values.astype(np.float64) * scale).astype(np.int64)
    expected = [quantized[index::4].sum() for index in range(4)]
    np.testing.assert_array_equal(sums.to_numpy(), expected)


def test_production_removal_scores_keep_zero_evidence_and_saturate(fixed_atomic_shader) -> None:
    device, kernels, precision = fixed_atomic_shader
    is_int32 = precision == "int32"
    dtype, numpy_type = ("int", np.int32) if is_int32 else ("int64_t", np.int64)
    scale = 16384 if is_int32 else 1073741824
    # The first three slots cover the measured-zero marker and fractional energy.
    # Slot 3 receives 1024 writers; its unbounded sum exceeds int32 capacity.
    energies = np.array([0, 0.5 / scale, 2.75 / scale] + [1024.0] * 1024,
                        dtype=np.float32)
    indices = np.array([0, 1, 2] + [3] * 1024, dtype=np.uint32)
    inputs = _buffer(device, "float", energies)
    ids = _buffer(device, "uint", indices)
    scores = _buffer(device, dtype, np.zeros(5, dtype=numpy_type))
    kernels["removalAccumulate"].dispatch(
        thread_count=[len(energies), 1, 1], count=len(energies),
        energies=inputs.storage, indices=ids.storage, scores=scores.storage)
    device.wait_for_idle()
    expected_large = (1 << 31) - 1 if is_int32 else 1024 * 1024 * scale
    np.testing.assert_array_equal(scores.to_numpy(), [1, 1, 2, expected_large, 0])


@pytest.mark.parametrize("fixed_atomic_shader", [(backend, "int32")
                         for backend in ("vulkan", "d3d12", "metal")], indirect=True)
def test_production_int32_removal_handles_float_boundary_and_existing_max(fixed_atomic_shader) -> None:
    device, kernels, _precision = fixed_atomic_shader
    maximum = (1 << 31) - 1
    # Includes the largest safe float32 conversion boundary and an already saturated score.
    energies = np.array([2147483520.0 / 16384, np.inf, 8 / 16384, 1.0], dtype=np.float32)
    indices = np.arange(4, dtype=np.uint32)
    inputs = _buffer(device, "float", energies)
    ids = _buffer(device, "uint", indices)
    scores = _buffer(device, "int", np.array([0, 0, maximum - 5, maximum], dtype=np.int32))
    kernels["removalAccumulate"].dispatch(
        thread_count=[len(energies), 1, 1], count=len(energies),
        energies=inputs.storage, indices=ids.storage, scores=scores.storage)
    device.wait_for_idle()
    np.testing.assert_array_equal(scores.to_numpy(), [maximum] * 4)
