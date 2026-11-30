# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Host-side contract: selected shaders, allocation, budgets, and readback agree."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute import device as device_module
from trainer.backend.compute.fixed_point import (
    ETA_FIXED_SCALE,
    FIXED_POINT_INT32,
    FIXED_POINT_INT64,
    INT32_DEFINE,
    fixed_point_format,
    fixed_point_shader_defines,
    supports_int64_atomics,
)
from trainer.backend.densify.removal import prune_by_removal_cost
from trainer.backend.densify.statistics import DensifyStatistics
from trainer.backend.densify.structure_densifier import StructureDensifier
from trainer.backend.memory import buffers
from trainer.config.config import StructureConfig


def _session(defines=None):
    options = spy.SlangCompilerOptions({
        "include_paths": ["test-shaders"], "defines": dict(defines or {}),
    })
    return SimpleNamespace(desc=SimpleNamespace(compiler_options=options))


class _Device:
    def __init__(self, backend="vulkan", defines=None, features=()):
        self.info = SimpleNamespace(api_name={
            "vulkan": "Vulkan", "d3d12": "D3D12", "metal": "Metal",
        }[backend])
        self.slang_session = _session(defines)
        self.features = set(features)
        self.closed = 0
        self.child_sessions = []

    def has_feature(self, feature):
        return feature in self.features

    def close(self):
        self.closed += 1

    def create_slang_session(self, *, compiler_options):
        session = SimpleNamespace(desc=SimpleNamespace(compiler_options=compiler_options))
        self.child_sessions.append(session)
        return session


@pytest.mark.parametrize(("backend", "features", "expected"), [
    ("vulkan", (spy.Feature.atomic_int64,), True),
    ("vulkan", (), False),
    ("d3d12", (spy.Feature.sm_6_6, spy.Feature.int64), True),
    ("d3d12", (spy.Feature.sm_6_6,), False),
    ("vulkan", (spy.Feature.sm_6_6, spy.Feature.int64), False),
    ("metal", (), False),
])
def test_native_int64_feature_selection(backend, features, expected):
    assert supports_int64_atomics(_Device(backend, features=features)) is expected


@pytest.mark.parametrize(("backend", "mode", "features", "expected", "opens"), [
    ("metal", "auto", (), FIXED_POINT_INT64, 1),
    ("metal", "int64", (), FIXED_POINT_INT64, 1),
    ("metal", "int32", (), FIXED_POINT_INT32, 1),
    ("vulkan", "auto", (), FIXED_POINT_INT32, 2),
    ("vulkan", "auto", (spy.Feature.atomic_int64,), FIXED_POINT_INT64, 1),
    ("vulkan", "int64", (spy.Feature.atomic_int64,), FIXED_POINT_INT64, 1),
    ("vulkan", "int32", (spy.Feature.atomic_int64,), FIXED_POINT_INT32, 1),
    ("d3d12", "auto", (), FIXED_POINT_INT32, 2),
    ("d3d12", "auto", (spy.Feature.sm_6_6, spy.Feature.int64), FIXED_POINT_INT64, 1),
    ("d3d12", "int32", (), FIXED_POINT_INT32, 1),
])
def test_device_selection_keeps_metal_default_and_compiles_matching_format(
        monkeypatch, backend, mode, features, expected, opens):
    created, probed = [], []

    def open_device(selected, _debug, _shader_debug, defines):
        device = _Device(selected, defines, features)
        created.append(device)
        return device

    monkeypatch.setattr(device_module, "_open_device", open_device)
    monkeypatch.setattr(device_module, "probe_metal_indirect", lambda device, _path: probed.append(device))
    original_defines = {"ADAM_MOMENTS_BF16": "1"}
    device = device_module.create_device(backend=backend, fixed_point=mode, defines=original_defines)
    assert fixed_point_format(device) is expected
    assert len(created) == opens
    assert device is created[-1] and device.closed == 0
    assert all(previous.closed == 1 for previous in created[:-1])
    assert dict(device.slang_session.desc.compiler_options.defines) == {
        **original_defines, **({INT32_DEFINE: "1"} if expected is FIXED_POINT_INT32 else {}),
    }
    assert original_defines == {"ADAM_MOMENTS_BF16": "1"}
    assert probed == ([device] if backend == "metal" else [])


@pytest.mark.parametrize("backend", ["vulkan", "d3d12"])
def test_explicit_int64_is_rejected_and_device_closed_without_native_support(monkeypatch, backend):
    device = _Device(backend)
    monkeypatch.setattr(device_module, "_open_device", lambda *_args: device)
    with pytest.raises(RuntimeError, match="does not support 64-bit.*--fixed-point int32"):
        device_module.create_device(backend=backend, fixed_point="int64")
    assert device.closed == 1


@pytest.mark.parametrize(("mode", "macro"), [
    ("auto", "0"), ("int32", "0"), ("int64", "0"), ("int64", "1"),
])
def test_conflicting_precision_macros_fail_before_opening_device(monkeypatch, mode, macro):
    monkeypatch.setattr(device_module, "_open_device", lambda *_args: pytest.fail("device opened"))
    with pytest.raises(ValueError, match=INT32_DEFINE):
        device_module.create_device(backend="metal", fixed_point=mode, defines={INT32_DEFINE: macro})


@pytest.mark.parametrize("format", [FIXED_POINT_INT32, FIXED_POINT_INT64])
def test_compiled_macro_is_authoritative_for_device_session_and_module(format):
    defines = {INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {}
    device = _Device(defines=defines)  # No native atomic capability; no dtype guessing here.
    for source in (device, device.slang_session, SimpleNamespace(session=device.slang_session)):
        assert fixed_point_format(source) is format
        assert fixed_point_shader_defines(source) == defines
    assert fixed_point_format(None) is FIXED_POINT_INT64


def test_raw_session_with_ambiguous_precision_macro_is_rejected():
    with pytest.raises(ValueError, match="FIXED_POINT_INT32 must be '1'"):
        fixed_point_format(_session({INT32_DEFINE: "0"}))


@pytest.mark.parametrize("format", [FIXED_POINT_INT32, FIXED_POINT_INT64])
def test_child_session_preserves_precision_but_drops_previous_stbn_and_bf16(format):
    precision = {INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {}
    device = _Device(defines={**precision, "STBN_ENABLED": "1", "ADAM_MOMENTS_BF16": "1"})
    child = device_module.create_slang_session(device, {"COMPOSITOR_HARDNESS_ONE": "1"})
    assert dict(child.desc.compiler_options.defines) == {**precision, "COMPOSITOR_HARDNESS_ONE": "1"}
    assert fixed_point_format(child) is format
    assert dict(device.slang_session.desc.compiler_options.defines) == {
        **precision, "STBN_ENABLED": "1", "ADAM_MOMENTS_BF16": "1",
    }


@pytest.mark.parametrize(("device_defines", "overrides"), [
    ({}, {INT32_DEFINE: "1"}),
    ({}, {INT32_DEFINE: "0"}),
    ({INT32_DEFINE: "1"}, {INT32_DEFINE: "0"}),
])
def test_child_session_cannot_change_buffer_precision(device_defines, overrides):
    device = _Device(defines=device_defines)
    with pytest.raises(ValueError, match="cannot change FIXED_POINT_INT32"):
        device_module.create_slang_session(device, overrides)
    assert device.child_sessions == []


def test_identical_child_specialization_reuses_device_session():
    device = _Device(defines={INT32_DEFINE: "1"})
    assert device_module.create_slang_session(device, None) is device.slang_session
    assert device.child_sessions == []


def _shader_types():
    def layout(stride):
        return SimpleNamespace(buffer_layout=SimpleNamespace(reflection=SimpleNamespace(stride=stride)))
    return SimpleNamespace(gaussian=layout(56), projected=layout(28), blend=layout(40),
                           adam=layout(112), sh_moments=layout(8), gaussian_layout=None)


def test_allocator_and_budget_change_only_the_24_fixed_point_planes(monkeypatch):
    types = _shader_types()
    monkeypatch.setattr(buffers, "_reflect_types", lambda _module: types)
    allocations = {}
    created_sizes = []

    def make_buffer(_device, dtype, shape, label, _usage):
        stride = ({"uint": 4, "int": 4, "int64_t": 8, "float": 4, "uint2": 8, "float4": 16}[dtype]
                  if isinstance(dtype, str) else dtype.buffer_layout.reflection.stride)
        size = int(np.prod(shape)) * stride
        allocations[label] = (dtype, size)
        created_sizes.append(size)
        return SimpleNamespace(storage=SimpleNamespace(size=size), copy_from_numpy=lambda _values: None)

    def make_texture(**kwargs):
        texel_bytes = {spy.Format.rgba32_float: 16, spy.Format.rgba8_unorm: 4, spy.Format.r32_uint: 4}
        created_sizes.append(kwargs["width"] * kwargs["height"] * texel_bytes[kwargs["format"]])
        return object()

    # Exercise the production _Alloc methods and its NDBuffer/Tensor compatibility
    # entry point; only actual GPU resource creation is replaced.
    monkeypatch.setattr(buffers, "_make_labeled_ndbuffer", make_buffer)
    device = SimpleNamespace(create_texture=make_texture)
    sizes = {"max_splats": 73, "width": 16, "height": 16, "max_sort_pairs": 128,
             "sh_rest_floats": 9, "structure_aware": True}
    totals, layouts = {}, {}
    for format in (FIXED_POINT_INT64, FIXED_POINT_INT32):
        module = SimpleNamespace(session=_session(
            {INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {}))
        allocations.clear()
        created_sizes.clear()
        buffers.allocate(device=device, shared_data_module=module, **sizes)
        layouts[format.name] = dict(allocations)
        totals[format.name] = buffers.estimate_allocation_bytes(module, **sizes)
        assert totals[format.name] == sum(created_sizes)

    expected_fixed = {
        *(f"grad_buffers[{name}]" for name in buffers.GRAD_SCALAR_COMPONENTS),
        *(f"grad_2d_seed_buffers[{name}]" for name in buffers.GRAD_2D_SEED_COMPONENTS),
        "grad_2d_x_iter", "grad_2d_y_iter", "densification.grad_mean_2d_mag",
        "densification.blend_weight",
    }
    changed = {label for label in layouts["int64"]
               if layouts["int64"][label] != layouts["int32"][label]}
    assert changed == expected_fixed and len(changed) == 24
    for label in changed:
        assert layouts["int32"][label] == ("int", 73 * 4)
        assert layouts["int64"][label] == ("int64_t", 73 * 8)
    assert all(dtype == "uint" for label, (dtype, _size) in layouts["int32"].items()
               if label.startswith("eta."))
    assert totals["int64"] - totals["int32"] == 24 * 73 * 4


def _buffer(values, dtype):
    data = np.asarray(values, dtype=dtype).view(np.uint8)
    storage = SimpleNamespace(to_numpy=lambda: data)
    return SimpleNamespace(storage=storage, to_numpy=lambda: data)


@pytest.mark.parametrize("format", [FIXED_POINT_INT32, FIXED_POINT_INT64])
def test_densify_statistics_decodes_selected_width_and_scale(format):
    session = _session({INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {})
    resources = SimpleNamespace(
        grad_mean_2d_mag=_buffer([0, format.scale, 2 * format.scale], format.dtype),
        visibility_count=_buffer([1, 2, 3], np.uint32),
    )
    stats = DensifyStatistics(
        None, SimpleNamespace(session=session, load=lambda _spec: None),
        primitive=None, resources=resources, gradients=None, cluster_visible=None,
        capacity=3, width=1, height=1,
    )
    read = stats.read()
    np.testing.assert_array_equal(read["grad_mean_2d_mag"], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(read["visibility_count"], [1, 2, 3])


@pytest.mark.parametrize("format", [FIXED_POINT_INT32, FIXED_POINT_INT64])
def test_removal_pruning_reads_selected_integer_width(format):
    masks = []
    session = _session({INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {})
    pipeline = SimpleNamespace(
        slang_session=session, max_splats=3,
        primitives=SimpleNamespace(count=lambda: 3),
        buffers=SimpleNamespace(densification=SimpleNamespace(blend_weight=_buffer([8, 2, 0], format.dtype))),
        simple_densifier=SimpleNamespace(compact_mask=masks.append),
    )
    result = prune_by_removal_cost(pipeline, 2 / 3)
    assert result == {"pre_count": 3, "target_count": 2, "final_count": 2, "unobserved_count": 1}
    np.testing.assert_array_equal(masks[0], [1, 0, 1])


@pytest.mark.parametrize("format", [FIXED_POINT_INT32, FIXED_POINT_INT64])
def test_eta_diagnostics_keep_uint_scale_separate_from_gradient_scale(format, capsys):
    session = _session({INT32_DEFINE: "1"} if format is FIXED_POINT_INT32 else {})
    resources = SimpleNamespace(
        grad_mean_2d_mag=_buffer([format.scale] * 3, format.dtype),
        visibility_count=_buffer([1] * 3, np.uint32),
    )
    eta = SimpleNamespace(n_total=_buffer([3] * 3, np.uint32), components={
        "n_high": _buffer([2] * 3, np.uint32),
        **{axis: _buffer([2 * ETA_FIXED_SCALE] * 3, np.uint32)
           for axis in ("max_x", "max_y", "max_z")},
    })
    densifier = StructureDensifier(
        None, SimpleNamespace(session=session, load=lambda _spec: None),
        primitive=None, adam=None, resources=resources, eta=eta, split=None,
        gradients=None, raster=None, sh=None, scan=None, arena=None, opacity=None,
        width=1, height=1, capacity=3,
    )
    densifier._print_gate_breakdown(StructureConfig(grad_threshold=0.1), 3)
    output = capsys.readouterr().out
    assert "eta_max p50=2.00 p90=2.00" in output
    assert "grad>thresh: 100%" in output
