# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Pinned Metal installation plans, target safety, and fail-closed validation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("perfgs_setup_metal", ROOT / "scripts" / "setup_metal.py")
assert SPEC is not None and SPEC.loader is not None
setup = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = setup
SPEC.loader.exec_module(setup)


def test_pin_uses_the_matching_upstream_parent_and_submodule() -> None:
    pin = setup.load_pin()
    assert pin.slangpy_commit == "a405fcb6b8f6162c1f6983250eb1f8b20e1e8032"
    assert pin.slang_rhi_commit == "0653505e34335e80871338756e0ae3a370df16fd"
    assert pin.slang_compiler_version == "2026.20"
    assert set(pin.required_rhi_commits) == {
        "d8c609ef95e617ee68cb16f48c2850ee1d07c941",  # Native Metal indirect dispatch.
        "8051d900507997a74bb5a4e706f1f90b35bf4654",  # Compute encoder reuse.
    }


@pytest.mark.parametrize("value", ["main", "v0.43.1", "a405fcb", "$(touch unsafe)"])
def test_runtime_lock_rejects_mutable_or_malformed_revisions(tmp_path: Path, value: str) -> None:
    data = json.loads(setup.LOCK_PATH.read_text())
    data["slangpy_commit"] = value
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(data))
    with pytest.raises(setup.SetupError, match="immutable"):
        setup.load_pin(path)


@pytest.mark.parametrize("system,machine,macos,version", [
    ("Linux", "aarch64", "", (3, 11)),
    ("Darwin", "x86_64", "15.5", (3, 11)),
    ("Darwin", "arm64", "14.7", (3, 11)),
    ("Darwin", "arm64", "15.5", (3, 9)),
])
def test_unsupported_hosts_are_rejected(system, machine, macos, version) -> None:
    with pytest.raises(setup.SetupError):
        setup.check_platform(system, machine, macos, version)


def test_apple_silicon_host_is_allowed() -> None:
    setup.check_platform("Darwin", "arm64", "15.5", (3, 11))


@pytest.mark.parametrize("kind", ["directory", "file", "dangling_symlink"])
def test_existing_targets_are_never_reused(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "environment"
    if kind == "directory":
        target.mkdir()
        (target / "important.txt").write_text("untouched")
    elif kind == "file":
        target.write_text("untouched")
    else:
        target.symlink_to(tmp_path / "absent")
    with pytest.raises(setup.SetupError, match="never removed or overwritten"):
        setup.check_target(target)
    if kind == "directory":
        assert (target / "important.txt").read_text() == "untouched"
    elif kind == "file":
        assert target.read_text() == "untouched"
    else:
        assert target.is_symlink()


def test_plan_builds_the_pinned_source_in_the_new_environment(tmp_path: Path) -> None:
    root = tmp_path / "project with spaces"
    target = tmp_path / "new environment"
    pin = setup.load_pin()
    plan = setup.build_plan(root, target, pin, "/path to/python3")
    commands = [step.argv for step in plan]
    source = target / "sources" / "slangpy"
    assert ("git", "-C", str(source), "checkout", "--detach", pin.slangpy_commit) in commands
    assert (str(target / "bin" / "python"), "-m", "pip", "install", "--no-cache-dir",
            str(source)) in commands
    # Every install is inside the new venv, not the invoking Python environment.
    for command in commands:
        if "pip" in command:
            assert command[0] == str(target / "bin" / "python")
            assert "slangpy" not in command  # Never resolve an unpinned PyPI runtime.
    assert commands[-1][-3:] == ("-m", "trainer.backend.compute.metal_support", "--json")
    submodules = next(step.argv for step in plan if "submodule" in step.argv)
    assert "data" not in submodules and "samples" not in submodules


def test_unrelated_shell_settings_cannot_skip_or_relabel_the_native_build() -> None:
    original = {
        "NO_CMAKE_BUILD": "1", "BUILD_RELEASE_WHEEL": "1", "SLANGPY_VERSION_OVERRIDE": "99.0",
        "SLANGPY_VERSION_SUFFIX": "+fake", "CMAKE_ARGS": "-DSGL_LOCAL_RHI=ON",
        "PYTHONPATH": "/old/environment", "PATH": "/usr/bin",
    }
    env = setup.build_environment(original, setup.load_pin(), 3)
    assert original["NO_CMAKE_BUILD"] == "1"
    assert not {"NO_CMAKE_BUILD", "BUILD_RELEASE_WHEEL", "SLANGPY_VERSION_OVERRIDE",
                "SLANGPY_VERSION_SUFFIX", "PYTHONPATH"}.intersection(env)
    assert "SGL_LOCAL_RHI" not in env["CMAKE_ARGS"]
    assert "SGL_SLANG_VERSION=2026.20" in env["CMAKE_ARGS"]
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == "3"


def test_dry_run_executes_nothing_and_creates_nothing(tmp_path: Path, monkeypatch, capsys) -> None:
    target = tmp_path / "new environment"

    def forbidden(*args, **kwargs):
        pytest.fail("dry run must not execute a subprocess or inspect the native toolchain")

    monkeypatch.setattr(setup.subprocess, "run", forbidden)
    monkeypatch.setattr(setup, "check_build_tools", forbidden)
    assert setup.main(["--dry-run", "--venv", str(target)]) == 0
    output = capsys.readouterr().out
    assert "a405fcb6b8f6162c1f6983250eb1f8b20e1e8032" in output
    assert "metal_support --json" in output
    assert "Dry run" in output
    assert not target.exists()


def test_mismatched_rhi_checkout_stops_before_building(tmp_path: Path, monkeypatch) -> None:
    pin = setup.load_pin()
    responses = iter([pin.slangpy_commit, "f" * 40])
    monkeypatch.setattr(setup, "run_capture", lambda *args, **kwargs: next(responses))
    with pytest.raises(setup.SetupError, match="Source pin mismatch"):
        setup.verify_source(tmp_path, pin, {})


def test_replacing_the_submodule_independently_is_rejected(tmp_path: Path, monkeypatch) -> None:
    pin = setup.load_pin()
    responses = iter([pin.slangpy_commit, pin.slang_rhi_commit,
                      "160000 commit " + "f" * 40 + "\texternal/slang-rhi"])
    monkeypatch.setattr(setup, "run_capture", lambda *args, **kwargs: next(responses))
    with pytest.raises(setup.SetupError, match="does not declare"):
        setup.verify_source(tmp_path, pin, {})


@pytest.mark.parametrize("output", [
    "not json", "[]", "{}",
    '{"native_verified":true,"probe_passed":false,"cpu_replay_enabled":false}',
    '{"native_verified":true,"probe_passed":true,"cpu_replay_enabled":true}',
])
def test_installer_does_not_accept_an_unverified_runtime(output: str) -> None:
    with pytest.raises(setup.SetupError):
        setup.validate_probe(output)


def test_native_probe_success_is_preserved() -> None:
    report = {"native_verified": True, "probe_passed": True, "cpu_replay_enabled": False,
              "adapter": "Apple M5"}
    assert setup.validate_probe(json.dumps(report)) == report


def test_toolchain_stub_is_detected_before_creating_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(setup.shutil, "which", lambda tool: "/usr/bin/" + tool)

    def command(argv, **kwargs):
        if argv == ["xcodebuild", "-version"]:
            return "Xcode 16.4\nBuild version 16F6"
        if argv == ["xcrun", "metal", "--version"]:
            raise subprocess.CalledProcessError(1, argv, stderr="Metal Toolchain is not installed")
        return "/some/tool"

    monkeypatch.setattr(setup, "run_capture", command)
    with pytest.raises(setup.SetupError, match="downloadComponent MetalToolchain"):
        setup.check_build_tools(tmp_path, {})
