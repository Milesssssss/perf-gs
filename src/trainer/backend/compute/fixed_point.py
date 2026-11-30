# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fixed-point formats shared by shader specialization, storage, and CPU readback.

The session's macros are authoritative: a buffer must match the shaders using it,
even when the device could also execute another accumulator format.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import slangpy as spy

FixedPointMode = Literal["auto", "int32", "int64"]
ETA_FIXED_SCALE = 65536.0
INT32_DEFINE = "FIXED_POINT_INT32"


@dataclass(frozen=True)
class FixedPointFormat:
    name: Literal["int32", "int64"]
    dtype: type[np.int32 | np.int64]
    buffer_dtype: str
    scale: float
    removal_cost_scale: float


FIXED_POINT_INT64 = FixedPointFormat(
    name="int64", dtype=np.int64, buffer_dtype="int64_t", scale=65536.0,
    removal_cost_scale=1073741824.0,
)
FIXED_POINT_INT32 = FixedPointFormat(
    name="int32", dtype=np.int32, buffer_dtype="int", scale=4096.0,
    removal_cost_scale=16384.0,
)


def supports_int64_atomics(device: spy.Device) -> bool:
    """Whether native 64-bit integer buffer atomics are available.

    Metal's split-word implementation does not need this feature. D3D12's RHI
    omits atomic_int64 even on devices whose SM 6.6 shaders support it.
    """
    if device.has_feature(spy.Feature.atomic_int64):
        return True
    return (
        device.info.api_name == "D3D12"
        and device.has_feature(spy.Feature.sm_6_6)
        and device.has_feature(spy.Feature.int64)
    )


def _session_defines(source: Any) -> dict[str, str] | None:
    session = getattr(source, "session", None)
    if session is None:
        session = getattr(source, "slang_session", source)
    desc = getattr(session, "desc", None)
    options = getattr(desc, "compiler_options", None)
    defines = getattr(options, "defines", None)
    return dict(defines) if defines is not None else None


def fixed_point_format(source: Any) -> FixedPointFormat:
    """Resolve the compiled format of a device, session, or module.

    Without the int32 macro, the shaders use int64. Capability-based selection
    belongs in create_device(), which opens a session with matching defines;
    inferring a different dtype here would silently corrupt buffer layouts.
    """
    defines = _session_defines(source)
    if defines is not None and INT32_DEFINE in defines:
        if defines[INT32_DEFINE] != "1":
            raise ValueError(f"{INT32_DEFINE} must be '1' when supplied; use fixed_point='int64' instead")
        return FIXED_POINT_INT32
    return FIXED_POINT_INT64


def fixed_point_shader_defines(source: Any) -> dict[str, str]:
    """Return the precision macro already selected for this device/session."""
    return {INT32_DEFINE: "1"} if fixed_point_format(source) is FIXED_POINT_INT32 else {}
