# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A run report records observed Metal support without doing extra GPU work."""

from types import SimpleNamespace

import pytest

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
    assert report["fixed_point"] is None


def test_report_records_compiled_precision_instead_of_guessing_from_auto() -> None:
    for defines, dtype, scale, size, removal_scale in (
        ({"FIXED_POINT_INT32": "1"}, "int32", 4096.0, 4, 16384.0),
        ({}, "int64", 65536.0, 8, 1073741824.0),
    ):
        session = SimpleNamespace(desc=SimpleNamespace(
            compiler_options=SimpleNamespace(defines=defines)))
        pipeline = SimpleNamespace(device=_Device(), slang_session=session)
        report = device_info(pipeline, requested_fixed_point="auto")
        assert report["fixed_point"] == {
            "requested": "auto", "dtype": dtype,
            "buffer_dtype": "int" if dtype == "int32" else "int64_t",
            "scale": scale, "bytes": size, "removal_cost_scale": removal_scale,
            "source": "compiled_shader_session",
        }


@pytest.mark.parametrize("session", [
    SimpleNamespace(),
    SimpleNamespace(desc=SimpleNamespace()),
    SimpleNamespace(desc=SimpleNamespace(compiler_options=SimpleNamespace())),
    SimpleNamespace(desc=SimpleNamespace(compiler_options=SimpleNamespace(defines=None))),
])
def test_report_keeps_missing_compiled_precision_unknown(session) -> None:
    report = device_info(SimpleNamespace(device=_Device(), slang_session=session),
                         requested_fixed_point="int32")
    assert report["fixed_point"] is None
    assert "does not expose compiler defines" in report["fixed_point_error"]
