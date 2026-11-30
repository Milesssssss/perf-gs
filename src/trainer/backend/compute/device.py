# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Device creation: a SlangPy device (Vulkan primary, D3D12 cross-check, Metal on
Apple Silicon) with the packaged or source ``shaders/`` directory on the Slang include path."""

from __future__ import annotations

import platform
import sys
from importlib.resources import files
from pathlib import Path
from typing import Literal

import slangpy as spy

from trainer.backend.compute.fixed_point import (
    INT32_DEFINE,
    FixedPointMode,
    supports_int64_atomics,
)
from trainer.backend.compute.metal_support import probe_metal_indirect

Backend = Literal["vulkan", "d3d12", "metal"]

_REPO_ROOT = Path(__file__).resolve().parents[4]
SHADERS_DIR = Path(str(files("trainer").joinpath("shaders")))
if not SHADERS_DIR.is_dir():
    SHADERS_DIR = _REPO_ROOT / "shaders"  # editable/source checkout

_BACKEND_MAP: dict[Backend, spy.DeviceType] = {
    "vulkan": spy.DeviceType.vulkan,
    "d3d12": spy.DeviceType.d3d12,
    "metal": spy.DeviceType.metal,
}


def apple_silicon() -> bool:
    """True on Apple Silicon macOS, where the trainer's default device is Metal."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def default_backend() -> Backend:
    """Metal on Apple Silicon; Vulkan everywhere else, including Intel Macs."""
    return "metal" if apple_silicon() else "vulkan"


def _open_device(
    backend: Backend,
    enable_debug: bool,
    shader_debug_info: bool,
    defines: dict[str, str],
) -> spy.Device:
    if not shader_debug_info and not defines:
        return spy.create_device(
            type=_BACKEND_MAP[backend],
            enable_debug_layers=enable_debug,
            include_paths=[SHADERS_DIR],
        )

    # spy.create_device() hides compiler_options; replicate its include paths and hot reload.
    compiler_options: dict = {
        "include_paths": [spy.SHADER_PATH, str(SHADERS_DIR)],
    }
    if shader_debug_info:
        compiler_options["debug_info"] = spy.SlangDebugInfoLevel.standard
    if defines:
        compiler_options["defines"] = dict(defines)
    return spy.Device(
        type=_BACKEND_MAP[backend],
        enable_debug_layers=enable_debug,
        enable_hot_reload=True,
        compiler_options=compiler_options,
    )


def create_device(
    backend: Backend | None = None,
    enable_debug: bool = False,
    shader_debug_info: bool = False,
    defines: dict[str, str] | None = None,
    fixed_point: FixedPointMode = "auto",
) -> spy.Device:
    """Create a device whose shader macros and accumulator storage agree.

    ``auto`` preserves int64 on Metal (using the split-word atomic helper), and
    chooses by native int64 atomic support on Vulkan/D3D12. Explicit int32 uses
    the upstream's lower-precision format for controlled comparisons. Explicit
    int64 fails on non-Metal devices without native 64-bit atomics.
    Metal devices must pass the GPU indirect-dispatch probe before returning.
    """
    if backend is None:
        backend = default_backend()
    if backend not in _BACKEND_MAP:
        raise ValueError(f"unknown backend {backend!r}; expected one of {list(_BACKEND_MAP)}")
    if fixed_point not in ("auto", "int32", "int64"):
        raise ValueError(f"unknown fixed-point mode {fixed_point!r}; expected auto, int32, or int64")
    merged = dict(defines or {})
    if INT32_DEFINE in merged:
        if fixed_point == "int64":
            raise ValueError(f"fixed_point='int64' conflicts with {INT32_DEFINE}")
        if merged[INT32_DEFINE] != "1":
            raise ValueError(
                f"{INT32_DEFINE} must be '1'; omit the macro and select fixed_point='int64' for int64"
            )
    if fixed_point == "int32":
        merged[INT32_DEFINE] = "1"

    device = _open_device(backend, enable_debug, shader_debug_info, merged)
    try:
        if backend != "metal" and INT32_DEFINE not in merged and not supports_int64_atomics(device):
            if fixed_point == "int64":
                raise RuntimeError(
                    f"{backend} device does not support 64-bit integer buffer atomics; "
                    "use --fixed-point int32 or auto"
                )
            device.close()
            device = None
            merged[INT32_DEFINE] = "1"
            device = _open_device(backend, enable_debug, shader_debug_info, merged)
        if backend == "metal":
            probe_metal_indirect(device, SHADERS_DIR)
    except BaseException:
        if device is not None:
            device.close()
        raise
    return device


def create_slang_session(device: spy.Device, defines: dict[str, str] | None) -> spy.SlangSession:
    """Specialize a device's session while preserving its accumulator format."""
    # Copied field by field: desc.compiler_options is the device's live object, not a copy.
    own = device.slang_session.desc.compiler_options
    inherited = dict(own.defines)
    overrides = dict(defines or {})
    if INT32_DEFINE in overrides and overrides[INT32_DEFINE] != inherited.get(INT32_DEFINE):
        raise ValueError(
            f"cannot change {INT32_DEFINE} in a child session; "
            "select fixed_point when creating the device"
        )
    # Other specialization macros may intentionally disappear between hub runs.
    # The storage precision alone is a device-wide invariant.
    precision = {INT32_DEFINE: inherited[INT32_DEFINE]} if INT32_DEFINE in inherited else {}
    merged = {**precision, **overrides}
    if merged == inherited:
        return device.slang_session
    return device.create_slang_session(compiler_options=spy.SlangCompilerOptions({
        "include_paths": own.include_paths,
        "debug_info": own.debug_info,
        "defines": merged,
    }))
