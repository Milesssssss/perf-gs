# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Backend selection: Metal on Apple Silicon, Vulkan otherwise, explicit flags win."""

from __future__ import annotations

import platform
import sys
from types import SimpleNamespace

import pytest

from trainer.backend.compute import device as device_module
from trainer.backend.compute.device import apple_silicon, default_backend
from trainer.frontend.cli import build_parser


def _host(monkeypatch: pytest.MonkeyPatch, system: str, machine: str) -> None:
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)


def test_apple_silicon_defaults_to_metal(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, "darwin", "arm64")
    assert apple_silicon()
    assert default_backend() == "metal"
    args = build_parser().parse_args(["--preset", "quality+", "--iters", "0", "--no-viewer", "--save-ply"])
    assert args.backend == "metal"
    assert args.preset == "quality+"
    assert args.iters == 0
    assert args.no_viewer is True
    assert args.save_ply is True


def test_explicit_vulkan_wins_on_apple_silicon(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, "darwin", "arm64")
    assert build_parser().parse_args(["--backend", "vulkan"]).backend == "vulkan"


def test_intel_mac_and_linux_stay_on_vulkan(monkeypatch: pytest.MonkeyPatch) -> None:
    _host(monkeypatch, "darwin", "x86_64")
    assert not apple_silicon()
    assert build_parser().parse_args([]).backend == "vulkan"
    _host(monkeypatch, "linux", "x86_64")
    assert build_parser().parse_args(["--preset", "balanced"]).backend == "vulkan"
    assert build_parser().parse_args(["--preset", "ultrafast"]).preset == "ultrafast"


@pytest.mark.parametrize("defines", [None, {"ADAM_MOMENTS_BF16": "1"}])
def test_metal_device_is_verified_before_it_is_returned(monkeypatch, defines) -> None:
    events = []
    device = SimpleNamespace(close=lambda: events.append("close"))

    def open_device(**_kwargs):
        events.append("open")
        return device

    monkeypatch.setattr(device_module, "spy", SimpleNamespace(
        create_device=open_device, Device=open_device, SHADER_PATH="slangpy/shaders"))
    monkeypatch.setattr(device_module, "probe_metal_indirect",
                        lambda actual, _path: events.append(("probe", actual)))
    assert device_module.create_device(backend="metal", defines=defines) is device
    assert events == ["open", ("probe", device)]


def test_failed_metal_probe_closes_device_and_prevents_training(monkeypatch) -> None:
    events = []
    device = SimpleNamespace(close=lambda: events.append("close"))
    monkeypatch.setattr(device_module, "spy", SimpleNamespace(create_device=lambda **_kwargs: device))

    def fail(*_args):
        raise RuntimeError("GPU indirect-dispatch startup probe failed")

    monkeypatch.setattr(device_module, "probe_metal_indirect", fail)
    with pytest.raises(RuntimeError, match="startup probe failed"):
        device_module.create_device(backend="metal")
    assert events == ["close"]


@pytest.mark.parametrize("backend", ["vulkan", "d3d12"])
def test_other_backends_do_not_run_the_metal_probe(monkeypatch, backend) -> None:
    device = SimpleNamespace(has_feature=lambda _feature: True, close=lambda: None)
    monkeypatch.setattr(device_module, "spy", SimpleNamespace(create_device=lambda **_kwargs: device))
    monkeypatch.setattr(device_module, "probe_metal_indirect",
                        lambda *_args: pytest.fail("non-Metal device was probed"))
    assert device_module.create_device(backend=backend) is device
