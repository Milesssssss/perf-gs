# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Verify Metal GPU-driven dispatch once, before a scene starts training.

A version number or an exported method cannot show that a Metal backend actually
executes indirect commands. This probe records GPU argument generation followed
by two dependent indirect kernels into one command buffer and checks its result.
The single startup readback is never used to schedule training work.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import GpuRuntime
from trainer.backend.memory.ndbuffer import make_ndbuffer

_REPORTS: WeakKeyDictionary = WeakKeyDictionary()
_FIRST_WORDS = 24
_SECOND_WORDS = 16


class MetalIndirectDispatchError(RuntimeError):
    """The selected Metal backend did not execute the required GPU dispatches."""


def metal_probe_report(device: spy.Device) -> dict | None:
    """Return a successful startup result without probing or touching the GPU."""
    try:
        report = _REPORTS.get(device)
    except TypeError:
        # Reporting also accepts test doubles/unknown devices without weakrefs or hashes.
        return None
    return dict(report) if report is not None else None


def _expected_probe_output() -> np.ndarray:
    first = np.arange(_FIRST_WORDS, dtype=np.uint32) * 17 + 0x1357
    second = first[:_SECOND_WORDS] ^ np.uint32(0x5A5A)
    return np.concatenate((first, second))


def _execute_indirect_probe(device: spy.Device, shaders_dir: Path) -> np.ndarray:
    path = str(shaders_dir / "diagnostics" / "metal_indirect.slang")
    kernels = [device.create_compute_kernel(device.load_program(path, [entry]))
               for entry in ("prepareIndirectProbe", "writeIndirectProbe", "finishIndirectProbe")]
    args = make_ndbuffer(
        device, "uint", (9,), usage=spy.BufferUsage.shader_resource
        | spy.BufferUsage.unordered_access | spy.BufferUsage.indirect_argument,
    )
    output = make_ndbuffer(device, "uint", (_FIRST_WORDS + _SECOND_WORDS,))
    runtime = GpuRuntime(device)
    batch = runtime.command_batch("metal_indirect_probe")
    batch.dispatch(kernels[0], "probe_prepare", thread_count=[1, 1, 1],
                   dispatch_args=args.storage, result=output.storage)
    # Offset zero deliberately contains a zero grid. Ignoring either offset must fail.
    batch.dispatch_indirect(kernels[1], "probe_write", args, offset=12,
                            result=output.storage)
    batch.dispatch_indirect(kernels[2], "probe_finish", args, offset=24,
                            result=output.storage)
    runtime.wait_for_submit(runtime.submit(batch))
    return output.to_numpy().view(np.uint32).reshape(-1)


def _failure(detail: str) -> MetalIndirectDispatchError:
    return MetalIndirectDispatchError(
        "Metal GPU indirect-dispatch startup probe failed: " + detail
        + ". This SlangPy/slang-rhi build cannot run the required GPU dispatch path. "
        "Install the pinned backend with `python scripts/setup_metal.py`, activate "
        "`.venv-metal-fast`, then rerun `python -m trainer.backend.compute.metal_support --json`. "
        "Training was not started; CPU replay is disabled."
    )


def probe_metal_indirect(device: spy.Device, shaders_dir: Path) -> dict:
    """Require working native dispatch, caching only successful results per device.

    This checks execution, including GPU-written arguments, nonzero byte offsets,
    two-dimensional grids, and a dependent pipeline switch in one submission.
    No package version is used to decide whether a device passes.
    """
    if device.info.type != spy.DeviceType.metal:
        raise ValueError("The Metal indirect-dispatch probe requires a Metal device")
    existing = metal_probe_report(device)
    if existing is not None:
        return existing
    try:
        actual = _execute_indirect_probe(device, shaders_dir)
    except Exception as error:
        raise _failure(str(error)) from error
    expected = _expected_probe_output()
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        matches = int(np.count_nonzero(actual == expected)) if actual.shape == expected.shape else 0
        raise _failure(f"GPU result mismatch ({matches}/{expected.size} expected words matched)")
    try:
        package_version = version("slangpy")
    except PackageNotFoundError:
        package_version = "unknown"
    report = {
        "native_verified": True,
        "cpu_replay_enabled": False,
        "probe_passed": True,
        "probe": "gpu_written_args_chained_indirect",
        "indirect_dispatches": 2,
        "probe_submissions": 1,
        "host_readbacks": 1,
        "backend": "metal",
        "adapter": device.info.adapter_name,
        "slangpy_version": package_version,
    }
    _REPORTS[device] = report
    return dict(report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify native Metal GPU indirect dispatch.")
    parser.add_argument("--json", action="store_true", help="print the verified result as JSON")
    args = parser.parse_args(argv)
    # Import the canonical module's accessor even when this file runs as __main__.
    from trainer.backend.compute.device import create_device
    from trainer.backend.compute.metal_support import metal_probe_report as get_report

    device = None
    try:
        device = create_device(backend="metal")
        report = get_report(device)
        if report is None:
            raise RuntimeError("Metal startup returned without a verified indirect-dispatch result")
    except Exception as error:  # noqa: BLE001 - CLI boundary for driver and compiler failures.
        print(str(error), file=sys.stderr)
        return 1
    finally:
        if device is not None:
            device.close()
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"Metal GPU indirect dispatch verified on {report['adapter']}; CPU replay is disabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
