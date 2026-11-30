# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Metal must execute indirect work on the GPU, without per-dispatch CPU replay."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute import gpu, metal_support
from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.compute.gpu import GpuRuntime
from trainer.backend.compute.metal_support import (
    MetalIndirectDispatchError,
    metal_probe_report,
    probe_metal_indirect,
)


class _Device:
    def __init__(self):
        self.info = SimpleNamespace(type=spy.DeviceType.metal, adapter_name="test Metal GPU")
        self.queue_events = []
        self.encoders = []

    def create_command_encoder(self):
        encoder = _Encoder()
        self.encoders.append(encoder)
        return encoder

    def submit_command_buffer(self, command):
        self.queue_events.append(("submit", command))
        return 1

    def wait_for_submit(self, submit_id):
        self.queue_events.append(("wait", submit_id))


class _Encoder:
    def __init__(self):
        self.commands = []

    def insert_debug_marker(self, *_args):
        pass

    def begin_compute_pass(self):
        return _ComputePass(self)

    def finish(self):
        return tuple(self.commands)


class _ComputePass:
    def __init__(self, encoder):
        self.encoder = encoder
        self.bindings = {}

    def bind_pipeline(self, pipeline):
        self.pipeline = pipeline
        return self

    def dispatch_compute_indirect(self, buffer_offset):
        self.encoder.commands.append(("indirect", self.pipeline, buffer_offset, self.bindings))

    def end(self):
        pass


class _Cursor:
    def __init__(self, obj):
        self.obj = obj

    def find_entry_point(self, _index):
        return self

    def write(self, bindings):
        self.obj.bindings = dict(bindings)


class _Kernel:
    def __init__(self, name):
        self.pipeline = name

    def dispatch(self, *, command_encoder, **kwargs):
        command_encoder.commands.append(("direct", self.pipeline, kwargs))


class _Arguments:
    storage = object()

    def to_numpy(self):
        pytest.fail("Indirect arguments were read back while recording a GPU batch")


def test_native_batch_keeps_indirect_arguments_on_gpu_until_one_submit(monkeypatch) -> None:
    """The hot path must neither split a batch nor wait/read counts between dispatches."""
    monkeypatch.setattr(gpu.spy, "ShaderCursor", _Cursor)
    monkeypatch.setattr(gpu.spy, "BufferOffsetPair", lambda storage, offset: (storage, offset))
    device = _Device()
    runtime = GpuRuntime(device)
    args = _Arguments()
    batch = runtime.command_batch("train_step")
    encoder = batch.encoder
    batch.dispatch(_Kernel("prepare"), "prepare", thread_count=[1, 1, 1])
    batch.dispatch_indirect(_Kernel("sort"), "sort", args, offset=12, count=7)
    batch.dispatch(_Kernel("update_args"), "update_args", thread_count=[1, 1, 1])
    batch.dispatch_indirect(_Kernel("backward"), "backward", args, offset=24, count=9)

    assert device.queue_events == []
    assert device.encoders == [encoder]
    assert batch.encoder is encoder
    assert encoder.commands == [
        ("direct", "prepare", {"thread_count": [1, 1, 1]}),
        ("indirect", "sort", (args.storage, 12), {"count": 7}),
        ("direct", "update_args", {"thread_count": [1, 1, 1]}),
        ("indirect", "backward", (args.storage, 24), {"count": 9}),
    ]
    runtime.submit(batch)
    assert device.queue_events == [("submit", tuple(encoder.commands))]


@pytest.mark.parametrize("partial", [False, True])
def test_probe_rejects_silently_dropped_indirect_commands(monkeypatch, partial) -> None:
    """A backend can accept dispatch_compute_indirect and do nothing: output must prove it ran."""
    output = np.zeros(40, np.uint32)
    if partial:
        output[:24] = np.arange(24, dtype=np.uint32) * 17 + 0x1357
    calls = []

    def execute(*_args):
        calls.append(True)
        return output

    monkeypatch.setattr(metal_support, "_execute_indirect_probe", execute)
    device = _Device()
    with pytest.raises(MetalIndirectDispatchError, match="GPU result mismatch.*setup_metal.py"):
        probe_metal_indirect(device, SHADERS_DIR)
    assert metal_probe_report(device) is None
    assert calls == [True]


def test_probe_caches_execution_evidence_and_does_not_infer_support_from_version(monkeypatch) -> None:
    first = np.arange(24, dtype=np.uint32) * 17 + 0x1357
    output = np.concatenate((first, first[:16] ^ np.uint32(0x5A5A)))
    calls = []

    def execute(*_args):
        calls.append(True)
        return output

    monkeypatch.setattr(metal_support, "_execute_indirect_probe", execute)
    monkeypatch.setattr(metal_support, "version", lambda _package: "0.42.0")
    device = _Device()
    report = probe_metal_indirect(device, SHADERS_DIR)
    assert report["native_verified"] and report["probe_passed"]
    assert report["cpu_replay_enabled"] is False
    assert report["slangpy_version"] == "0.42.0"  # Metadata alone neither accepts nor rejects a build.
    assert probe_metal_indirect(device, SHADERS_DIR) == report
    assert metal_probe_report(device) == report
    report["native_verified"] = False
    assert metal_probe_report(device)["native_verified"] is True
    assert calls == [True]


def test_probe_reports_dispatch_or_compilation_failure_with_install_command(monkeypatch) -> None:
    cause = RuntimeError("dispatchComputeIndirect is not supported")

    def fail(*_args):
        raise cause

    monkeypatch.setattr(metal_support, "_execute_indirect_probe", fail)
    device = _Device()
    with pytest.raises(MetalIndirectDispatchError, match="setup_metal.py") as caught:
        probe_metal_indirect(device, SHADERS_DIR)
    assert caught.value.__cause__ is cause
    assert metal_probe_report(device) is None


def test_probe_does_not_label_another_backend_as_verified_metal() -> None:
    device = _Device()
    device.info.type = spy.DeviceType.vulkan
    with pytest.raises(ValueError, match="requires a Metal device"):
        probe_metal_indirect(device, SHADERS_DIR)


@pytest.mark.parametrize("device", [None, {}, SimpleNamespace(), object()])
def test_reporting_an_unknown_device_never_probes_or_requires_weakrefs(device) -> None:
    assert metal_probe_report(device) is None


@pytest.mark.skipif(sys.platform != "darwin", reason="A real Metal runtime requires macOS")
def test_real_metal_executes_the_gpu_written_indirect_probe() -> None:
    """A created Metal device must pass; only a missing device is skipped."""
    try:
        device = spy.create_device(type=spy.DeviceType.metal, include_paths=[SHADERS_DIR])
    except RuntimeError as error:
        pytest.skip(f"Metal device unavailable: {error}")
    try:
        report = probe_metal_indirect(device, SHADERS_DIR)
        assert report["native_verified"] and report["probe_passed"]
        assert report["cpu_replay_enabled"] is False
    finally:
        device.close()
