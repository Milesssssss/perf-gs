# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A run report records observed Metal support without doing extra GPU work."""

from types import SimpleNamespace

from trainer.backend.compute import metal_support
from trainer.frontend.evaluation.run_report import device_info


class _Device:
    info = SimpleNamespace(adapter_name="test adapter", type="metal")
    features = []

    def create_command_encoder(self):
        raise AssertionError("Building a run report must not submit or probe GPU work")


def test_run_report_records_the_cached_device_probe() -> None:
    device = _Device()
    observed = {"native_verified": True, "cpu_replay_enabled": False,
                "probe_passed": True, "probe": "gpu_written_args_chained_indirect"}
    metal_support._REPORTS[device] = observed
    report = device_info(SimpleNamespace(device=device))
    assert report["metal_indirect"] == observed
    report["metal_indirect"]["native_verified"] = False
    assert metal_support.metal_probe_report(device)["native_verified"] is True


def test_run_report_does_not_infer_support_from_backend_name() -> None:
    report = device_info(SimpleNamespace(device=_Device()))
    assert report["type"] == "metal"
    assert report["metal_indirect"] is None
