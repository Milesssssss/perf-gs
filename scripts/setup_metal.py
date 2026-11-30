#!/usr/bin/env python3
# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Build a pinned SlangPy/Metal runtime in a new, isolated environment.

Run ``python scripts/setup_metal.py --dry-run`` to review the commands. The
installer never overwrites an existing environment or installs system tools.
Source compilation and the final native-indirect GPU probe require an Apple
Silicon Mac, macOS 15+, Python 3.10+, and Xcode 16+ with the Metal toolchain.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "requirements" / "metal-runtime.json"
REPOSITORY = "https://github.com/shader-slang/slangpy.git"
SUBMODULES = (
    "external/fmt",
    "external/glfw",
    "external/nanobind",
    "external/nanothread",
    "external/slang-rhi",
    "external/tevclient",
    "external/vcpkg",
)


class SetupError(RuntimeError):
    """An actionable setup failure, without changing an existing environment."""


@dataclass(frozen=True)
class RuntimePin:
    slangpy_commit: str
    slang_rhi_commit: str
    slang_compiler_version: str
    required_rhi_commits: tuple[str, ...]


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    cwd: Path


def load_pin(path: Path = LOCK_PATH) -> RuntimePin:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("slangpy_repository") != REPOSITORY:
        raise SetupError(f"Unsupported runtime lock: {path}")
    required = data.get("required_rhi_commits", {})
    if set(required) != {"metal_indirect_dispatch_pr_800", "metal_compute_encoder_reuse_pr_966"}:
        raise SetupError("The runtime lock must identify both Metal fixes.")
    hashes = [data.get("slangpy_commit"), data.get("slang_rhi_commit"), *required.values()]
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None
           for value in hashes):
        raise SetupError("Runtime revisions must be full, immutable 40-character commit hashes.")
    compiler = data.get("slang_compiler_version", "")
    if not isinstance(compiler, str) or re.fullmatch(r"\d{4}\.\d+(?:\.\d+)?", compiler) is None:
        raise SetupError("The Slang compiler must have a pinned numeric version.")
    return RuntimePin(hashes[0], hashes[1], compiler, tuple(required.values()))


def check_platform(system: str, machine: str, macos_version: str,
                   python_version: tuple[int, ...]) -> None:
    if system != "Darwin" or machine.lower() not in {"arm64", "aarch64"}:
        raise SetupError("Run this installer with an arm64 Python on an Apple Silicon Mac; "
                         "Rosetta/x86_64 and non-macOS hosts are not supported. "
                         "--dry-run can be used on any host.")
    if python_version < (3, 10):
        raise SetupError("PERF-GS requires Python 3.10 or newer; Python 3.11 is recommended.")
    match = re.match(r"(\d+)", macos_version)
    if match is None or int(match.group(1)) < 15:
        raise SetupError("This pinned Metal build requires macOS 15 or newer.")


def check_target(target: Path) -> None:
    if target.exists() or target.is_symlink():
        raise SetupError(f"Environment path already exists: {target}\n"
                         "Use --venv with a new path. Existing environments and build files "
                         "are never removed or overwritten.")


def build_environment(original: Mapping[str, str], pin: RuntimePin, jobs: int) -> dict[str, str]:
    env = dict(original)
    # Do not allow a shell's unrelated build settings to skip the native build,
    # change its version, or import packages from the previous environment.
    for name in ("NO_CMAKE_BUILD", "BUILD_RELEASE_WHEEL", "SLANGPY_VERSION_OVERRIDE",
                 "SLANGPY_VERSION_SUFFIX", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(jobs)
    env["CMAKE_ARGS"] = ("-DSGL_SLANG_DEBUG_INFO=OFF -DSGL_ENABLE_GLFW=ON "
                         f"-DSGL_SLANG_VERSION={pin.slang_compiler_version}")
    return env


def build_plan(root: Path, target: Path, pin: RuntimePin, python: str) -> list[Step]:
    executable = str(target / "bin" / "python")
    source = target / "sources" / "slangpy"
    return [
        Step("Create isolated environment", (python, "-m", "venv", str(target)), root),
        Step("Prepare pip", (executable, "-m", "pip", "install", "--upgrade", "pip"), root),
        Step("Clone SlangPy", ("git", "clone", "--filter=blob:none", "--no-checkout",
                               REPOSITORY, str(source)), root),
        Step("Fetch pinned commit", ("git", "-C", str(source), "fetch", "--depth", "1",
                                     "origin", pin.slangpy_commit), root),
        Step("Check out pinned commit", ("git", "-C", str(source), "checkout", "--detach",
                                          pin.slangpy_commit), root),
        # The data/samples submodules are for upstream examples and release assets,
        # not this native extension build. Avoid downloading those large datasets.
        Step("Initialize build submodules", ("git", "-C", str(source), "submodule", "update",
                                             "--init", "--recursive", "--depth", "1", "--",
                                             *SUBMODULES), root),
        Step("Build and install pinned SlangPy", (executable, "-m", "pip", "install",
                                                  "--no-cache-dir", str(source)), root),
        Step("Install PERF-GS", (executable, "-m", "pip", "install", "-e", f"{root}[dev]"), root),
        Step("Check installed dependencies", (executable, "-m", "pip", "check"), root),
        Step("Verify native Metal indirect dispatch", (executable, "-m",
                                                        "trainer.backend.compute.metal_support",
                                                        "--json"), root),
    ]


def run_capture(argv: Sequence[str], *, cwd: Path, env: Mapping[str, str]) -> str:
    completed = subprocess.run(list(argv), cwd=cwd, env=dict(env), check=True,
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return completed.stdout.strip()


def check_build_tools(root: Path, env: Mapping[str, str]) -> None:
    for tool in ("git", "xcodebuild", "xcrun"):
        if shutil.which(tool) is None:
            raise SetupError(f"Required tool is missing: {tool}. Install Xcode 16+ with "
                             "its command line tools and Metal toolchain, then retry.")
    try:
        version = run_capture(["xcodebuild", "-version"], cwd=root, env=env)
        match = re.search(r"Xcode (\d+)(?:\.(\d+))?", version)
        if match is None or int(match.group(1)) < 16:
            raise SetupError("Xcode 16 or newer is required; upstream recommends Xcode 16.4+.")
        run_capture(["xcrun", "--find", "clang++"], cwd=root, env=env)
        run_capture(["xcrun", "--find", "metal"], cwd=root, env=env)
        # `--find metal` alone may locate a stub whose toolchain is not downloaded.
        run_capture(["xcrun", "metal", "--version"], cwd=root, env=env)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise SetupError("Xcode/Metal toolchain check failed. Select a full Xcode installation "
                         "and install its Metal Toolchain (xcodebuild -downloadComponent "
                         f"MetalToolchain) before retrying.\n{detail}") from exc


def verify_source(source: Path, pin: RuntimePin, env: Mapping[str, str]) -> None:
    expected = ((source, pin.slangpy_commit),
                (source / "external" / "slang-rhi", pin.slang_rhi_commit))
    for directory, commit in expected:
        actual = run_capture(["git", "-C", str(directory), "rev-parse", "HEAD"],
                             cwd=source, env=env)
        if actual != commit:
            raise SetupError(f"Source pin mismatch in {directory}: expected {commit}, got {actual}")
    # Also verify the parent project's gitlink: never silently substitute an RHI
    # revision into a SlangPy tree that was built against a different API.
    gitlink = run_capture(["git", "-C", str(source), "ls-tree", "HEAD", "external/slang-rhi"],
                          cwd=source, env=env)
    if not gitlink.startswith(f"160000 commit {pin.slang_rhi_commit}\t"):
        raise SetupError("Pinned SlangPy does not declare the expected slang-rhi submodule.")


def validate_probe(output: str) -> dict:
    try:
        report = json.loads(output)
    except json.JSONDecodeError as exc:
        raise SetupError("The native Metal probe did not return a JSON report.") from exc
    if (not isinstance(report, dict) or report.get("native_verified") is not True
            or report.get("probe_passed") is not True
            or report.get("cpu_replay_enabled") is not False):
        raise SetupError(f"The installed runtime failed native Metal verification: {report}")
    return report


def install(root: Path, target: Path, pin: RuntimePin, jobs: int, *, dry_run: bool) -> None:
    check_target(target)
    env = build_environment(os.environ, pin, jobs)
    plan = build_plan(root, target, pin, sys.executable)
    print(f"SlangPy: {pin.slangpy_commit}\nslang-rhi: {pin.slang_rhi_commit}\n"
          f"Slang compiler: {pin.slang_compiler_version}\nEnvironment: {target}")
    print(f"CMAKE_BUILD_PARALLEL_LEVEL={jobs}\nCMAKE_ARGS={env['CMAKE_ARGS']}")
    if dry_run:
        print("Dry run: no commands executed; Xcode/Metal checks run during actual installation.")
        for step in plan:
            print(f"\n# {step.name}\n{shlex.join(step.argv)}")
        print("\n# Verify both checkout hashes and the slang-rhi gitlink before compiling.")
        return

    check_platform(platform.system(), platform.machine(), platform.mac_ver()[0], sys.version_info[:2])
    check_build_tools(root, env)
    source = target / "sources" / "slangpy"
    for step in plan:
        print(f"\n{step.name}\n{shlex.join(step.argv)}", flush=True)
        if step.name == "Build and install pinned SlangPy":
            verify_source(source, pin, env)
        if step.name == "Verify native Metal indirect dispatch":
            output = run_capture(step.argv, cwd=step.cwd, env=env)
            report = validate_probe(output)
            print(json.dumps(report, indent=2))
        else:
            subprocess.run(list(step.argv), cwd=step.cwd, env=env, check=True)
    manifest = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    manifest["native_probe"] = report
    (target / "perf-gs-metal-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                      encoding="utf-8")
    print(f"\nReady. Use {target / 'bin' / 'python'} for PERF-GS.\n"
          "Your previous environment was left unchanged.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=PROJECT_ROOT / ".venv-metal-fast",
                        help="New environment directory; an existing path is never overwritten.")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                        help="Maximum native build jobs (default: up to 4).")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without making changes.")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        # Preserve the leaf symlink check instead of resolving it away.
        target = Path(os.path.abspath(args.venv.expanduser()))
        install(PROJECT_ROOT, target, load_pin(), args.jobs, dry_run=args.dry_run)
    except (SetupError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Metal setup failed: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or exc.stdout or "").strip()
            if detail:
                print(detail, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
