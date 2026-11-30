# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Compile the trainer's Slang entry points to Metal and SPIR-V without a GPU.

slangc (Slang 2026.5.2, the compiler in slangpy 0.42.0) emits Metal source on any
host. Apple's metal compiler is not required for this check and is not run here.
Set SLANGC to the compiler binary, or put slangc on PATH. The test skips otherwise.
Both the default int64 and the explicit int32 accumulator modes are compiled.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "shaders"
ENTRY = re.compile(r'\[shader\([^\)]*\)\](?:\s*\[[^\]]*\])*\s*void\s+(\w+)', re.DOTALL)

# Official presets compile with bf16 Adam moments and an alpha-over compositor.
# Ultrafast also defines STBN_ENABLED. The third set is the non-default kernel
# and the strided backward, which the CLI can still select.
DEFINE_SETS = [
    ["-DCOMPOSITOR_HARDNESS_ONE=1", "-DADAM_MOMENTS_BF16=1"],
    ["-DCOMPOSITOR_HARDNESS_ONE=1", "-DADAM_MOMENTS_BF16=1", "-DSTBN_ENABLED=1"],
    ["-DCOMPOSITOR_HARDNESS_ONE=1", "-DADAM_MOMENTS_BF16=1", "-DSPLAT_KERNEL=3",
     "-DBACKWARD_PIXEL_STRIDE=4u"],
]
PRECISION_DEFINES = [[], ["-DFIXED_POINT_INT32=1"]]


def _slangc() -> str | None:
    override = os.environ.get("SLANGC")
    if override and Path(override).is_file():
        return override
    return shutil.which("slangc")


@pytest.fixture(scope="module")
def slangc() -> str:
    path = _slangc()
    if path is None:
        pytest.skip("slangc not on PATH (set SLANGC). Metal/SPIR-V source check skipped.")
    return path


def _entries() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for path in sorted(SHADERS.rglob("*.slang")):
        text = path.read_text(encoding="utf-8")
        found.extend((path, name) for name in ENTRY.findall(text))
    assert found, "no compute entry points under shaders/"
    return found


def _compile(slangc: str, path: Path, entry: str, target: str, defines: list[str]) -> str:
    dest = Path(os.environ.get("TMPDIR", "/tmp")) / f"perfgs-{path.stem}-{entry}-{target}.out"
    cmd = [slangc, str(path), "-target", target, "-I", str(SHADERS),
           "-entry", entry, "-stage", "compute", "-o", str(dest), *defines]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"{path.relative_to(ROOT)}:{entry} -target {target} {' '.join(defines)}\n"
        f"{proc.stderr or proc.stdout}"
    )
    return dest.read_text(encoding="utf-8", errors="replace") if target == "metal" else ""


@pytest.mark.parametrize("precision_defines", PRECISION_DEFINES, ids=["int64", "int32"])
def test_metal_sources_have_no_64bit_atomics_or_oversize_bindings(
    slangc: str, precision_defines: list[str],
) -> None:
    for path, entry in _entries():
        for defines in DEFINE_SETS:
            metal = _compile(slangc, path, entry, "metal", defines + precision_defines)
            assert "atomic_long" not in metal and "atomic_ulong" not in metal, (
                f"{path.name}:{entry} emitted a 64-bit Metal atomic"
            )
            if precision_defines:
                # Typed fixed-point bindings must all narrow together. Morton keys
                # still use ulong arithmetic; they are unrelated to accumulator width.
                assert not re.search(
                    r"\b(?:device\s+(?:const\s+)?long|(?:const\s+)?long\s+device)\s*\*", metal,
                ), (
                    f"{path.name}:{entry} retained a signed 64-bit buffer in int32 mode"
                )
                assert "device atomic_uint* p =" not in metal, (
                    f"{path.name}:{entry} retained split-int64 emulation in int32 mode"
                )
            for part in metal.split("[[kernel]]")[1:]:
                signature = part.split("{", 1)[0]
                slots = [int(n) for n in re.findall(r"buffer\((\d+)\)", signature)]
                assert not slots or max(slots) <= 30, (
                    f"{path.name}:{entry} uses Metal buffer({max(slots)}); the limit is 30"
                )
                # Slang 2026.5.2 passes loose uniforms by value on wave kernels. Apple's
                # metal compiler rejects that (`uint` inside a resource parameter list).
                by_value = re.findall(
                    r"EntryPointParams_\d+\s+entryPointParams_\d+(?!\s*\*)", signature)
                assert not by_value, (
                    f"{path.name}:{entry} passes uniforms by value: {by_value}"
                )


@pytest.mark.parametrize("precision_defines", PRECISION_DEFINES, ids=["int64", "int32"])
def test_spirv_entries_still_compile(slangc: str, precision_defines: list[str]) -> None:
    """The Vulkan target accepts every entry with either accumulator width."""
    for path, entry in _entries():
        _compile(slangc, path, entry, "spirv", DEFINE_SETS[0] + precision_defines)


@pytest.mark.parametrize("precision_defines", PRECISION_DEFINES, ids=["int64", "int32"])
def test_structure_decision_reaches_simd_ops(slangc: str, precision_defines: list[str]) -> None:
    metal = _compile(
        slangc,
        SHADERS / "densify" / "decide_actions_structure.slang",
        "decideActionsStructure",
        "metal",
        DEFINE_SETS[0] + precision_defines,
    )
    kernel = metal.split("[[kernel]]", 1)[1]
    assert kernel.find("simd_") < kernel.find("return")


def test_int32_removal_uses_atomic_read_and_checks_weak_cas_success(slangc: str) -> None:
    """A weak CAS with an unchanged comparand can still fail spuriously.

    Slang 2026.5.2's ordinary InterlockedCompareExchange lowering loses that
    distinction. Check the emitted Metal, not only the source or a CPU model.
    """
    metal = _compile(slangc, SHADERS / "densify" / "removal_cost.slang",
                     "accumulateRemovalCost", "metal", DEFINE_SETS[0] + PRECISION_DEFINES[1])
    kernel = metal.split("[[kernel]]", 1)[1]
    assert "atomic_load_explicit(" in kernel
    calls = list(re.finditer(r"atomic_compare_exchange_weak_explicit\s*\(", kernel))
    assert calls
    for call in calls:
        assert re.search(r"\bif\s*\(\s*$", kernel[:call.start()]), (
            "Metal weak-CAS return value is discarded; a spurious failure could lose a score"
        )
