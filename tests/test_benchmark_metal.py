# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""CPU-only contracts for the single-scene backend/precision acceptance runner."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import benchmark_metal as bench
import pytest


@pytest.fixture
def report(tmp_path):
    return {
        "schema": 3,
        "scene_path": str(tmp_path / "room"),
        "iters_requested": 300,
        "iters_completed": 300,
        "cli_args": {"preset": "balanced", "seed": 42, "max_splats": 2_600_000,
                     "backend": "metal", "fixed_point": "auto", "stage_timing_every": 0},
        "scene": {"width": 1557, "height": 1038, "downsample": 2, "eval_holdout": True,
                  "holdout_stride": 8, "test_indices": [0, 8], "n_test": 2},
        "timing": {"train_wall_s": 30.0, "train_active_s": 29.9,
                   "observation_s": 0.1, "process_wall_s": 120.0},
        "quality": {"psnr_srgb": 20.5, "ssim_srgb": 0.7, "lpips": None,
                    "n_test_views": 2, "n_lpips_views": 0,
                    "per_view": [{"cam_idx": 0, "psnr_srgb": 20.0, "ssim_srgb": 0.6, "lpips": None},
                                 {"cam_idx": 8, "psnr_srgb": 21.0, "ssim_srgb": 0.8, "lpips": None}]},
        "model": {"n_gaussians": 1234, "sh_degree": 2, "max_splats": 2_600_000},
        "device": {"adapter_name": "Apple M5", "api_name": "Metal",
                   "fixed_point": {"requested": "auto", "dtype": "int64", "buffer_dtype": "int64_t",
                                   "scale": 65536.0, "bytes": 8, "removal_cost_scale": 1073741824.0,
                                   "source": "compiled_shader_session"},
                   "metal_indirect": {"native_verified": True, "probe_passed": True,
                                      "cpu_replay_enabled": False,
                                      "probe": "gpu_written_args_chained_indirect"}},
    }


def test_summary_uses_frozen_loop_clock_and_does_not_turn_missing_lpips_into_zero(report):
    result = bench.summarize(report)
    assert result["timing"]["train_wall_s"] == 30.0
    assert result["timing"]["ms_per_step"] == 100.0
    assert result["purpose"] == "smoke"
    assert "do not represent" in result["quality_interpretation"]
    assert result["metrics"]["psnr_srgb"]["measured"] is True
    assert result["metrics"]["lpips"]["value"] is None
    assert result["metrics"]["lpips"]["measured"] is False
    assert result["metal_indirect"]["native_verified"] is True
    assert result["backend"]["effective"] == "metal"
    assert result["fixed_point"]["dtype"] == "int64"
    assert result["fixed_point"]["scale"] == 65536.0
    assert result["fixed_point"]["source"] == "compiled_shader_session"


def test_missing_compiled_metadata_leaves_auto_precision_unknown(report):
    report["device"]["fixed_point"] = None
    result = bench.summarize(report)
    assert result["fixed_point"]["requested"] == "auto"
    assert result["fixed_point"]["status"] == "unknown"
    assert result["fixed_point"]["dtype"] is None
    assert result["fixed_point"]["scale"] is None
    assert result["fixed_point"]["bytes"] is None
    comparison = bench.compare_reports(report, deepcopy(report))
    assert "baseline.fixed_point.dtype" in comparison["variable_unknowns"]
    assert "current.fixed_point.dtype" in comparison["variable_unknowns"]


@pytest.mark.parametrize("backend,requested", [("metal", "int32"), ("vulkan", "int32"), ("metal", "auto")])
def test_backend_and_actual_precision_changes_are_explicit_experiment_variables(report, backend, requested):
    baseline = deepcopy(report)
    report["cli_args"].update(backend=backend, fixed_point=requested)
    report["device"]["api_name"] = backend.capitalize()
    report["device"]["fixed_point"].update(requested=requested, dtype="int32", buffer_dtype="int",
                                         scale=4096.0, bytes=4, removal_cost_scale=16384.0)
    result = bench.compare_reports(report, baseline)
    changes = {change["variable"]: change for change in result["variable_changes"]}
    assert result["identity_match"] is True
    assert ("backend" in changes) is (backend != "metal")
    assert changes["fixed_point"]["baseline"]["requested"] == "auto"
    assert changes["fixed_point"]["baseline"]["effective"]["dtype"] == "int64"
    assert changes["fixed_point"]["current"]["requested"] == requested
    assert changes["fixed_point"]["current"]["effective"] == {
        "dtype": "int32", "buffer_dtype": "int", "scale": 4096.0, "bytes": 4, "removal_cost_scale": 16384.0}
    assert "does not establish a backend-only speedup" in result["variable_note"]
    assert not result["variable_unknowns"]
    assert bench.performance_assessment(result)["validated"] is False


def test_zero_lpips_is_measured_only_when_views_actually_contain_it(report):
    report["quality"]["lpips"] = 0.0
    assert bench.measured_metrics(report)["lpips"]["measured"] is False
    for view in report["quality"]["per_view"]:
        view["lpips"] = 0.0
    assert bench.measured_metrics(report)["lpips"]["value"] == 0.0
    assert bench.measured_metrics(report)["lpips"]["complete"] is True


@pytest.mark.parametrize("diagnostic", [None, {}, {"native_verified": True},
    {"native_verified": True, "probe_passed": True, "cpu_replay_enabled": True}])
def test_version_or_incomplete_diagnostic_never_proves_native_indirect(report, diagnostic):
    report["device"]["metal_indirect"] = diagnostic
    report["environment"] = {"packages": {"slangpy": "9.9.9"}}
    assert bench.indirect_status(report)["native_verified"] is False


def test_baseline_comparison_uses_same_recipe_and_reports_measured_deltas(report):
    baseline = deepcopy(report)
    baseline["timing"]["train_wall_s"] = 60.0
    baseline["quality"]["psnr_srgb"] = 20.0
    baseline["device"].pop("metal_indirect")  # Older reports can be a baseline.
    result = bench.compare_reports(report, baseline)
    assert result["loop_time_ratio_baseline_over_current"] == 2.0
    assert result["ms_per_step_ratio_baseline_over_current"] == 2.0
    assert result["metrics_delta_current_minus_baseline"]["psnr_srgb"] == 0.5
    assert "lpips" not in result["metrics_delta_current_minus_baseline"]
    assert result["baseline_metal_indirect"]["status"] == "unverified"


@pytest.mark.parametrize("section,key,value", [
    (None, "scene_path", "/different/room"),
    ("cli_args", "preset", "quality"),
    ("cli_args", "seed", 43),
    ("scene", "width", 1280),
    ("scene", "downsample", 4),
    ("scene", "test_indices", [1, 9]),
    ("cli_args", "max_splats", 4_000_000),
    ("cli_args", "stage_timing_every", 25),
])
def test_baseline_rejects_scene_resolution_seed_recipe_and_instrumentation_changes(report, section, key, value):
    baseline = deepcopy(report)
    (baseline if section is None else baseline[section])[key] = value
    with pytest.raises(ValueError, match="not comparable"):
        bench.compare_reports(report, baseline)


def test_incomplete_fixed_run_cannot_be_a_faster_baseline(report):
    report["iters_completed"] = 299
    with pytest.raises(ValueError, match="Incomplete fixed-budget"):
        bench.summarize(report)


def test_automatic_quality_plus_requires_plateau_and_preserves_different_step_counts(report):
    report["cli_args"]["preset"] = "quality+"
    report["iters_requested"] = 0
    report["iters_completed"] = 10_000
    with pytest.raises(ValueError, match="plateau"):
        bench.summarize(report)
    report["stop_reason"] = "plateau"
    baseline = deepcopy(report)
    baseline["iters_completed"] = 12_000
    result = bench.compare_reports(report, baseline)
    assert result["baseline_iters_completed"] == 12_000
    assert result["current_iters_completed"] == 10_000
    assert "do not isolate backend speed" in result["note"]
    assessment = bench.performance_assessment(result)
    assert assessment["status"] == "not_validated"
    assert assessment["validated"] is False


def test_dry_run_does_not_load_a_gpu_or_spawn_a_process(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: pytest.fail("dry-run spawned a process"))
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: pytest.fail("dry-run trained"))
    assert bench.main(["--scene", str(tmp_path / "not downloaded"), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "--backend metal" in printed
    assert "--fixed-point auto" in printed
    assert "--iters 300" in printed
    assert "--profile-run" not in printed
    assert "--render-fps-frames 0" in printed
    assert "--save-test-renders" not in printed


@pytest.mark.parametrize("backend,fixed_point,save_renders", [
    ("metal", "auto", False), ("metal", "int64", True), ("metal", "int32", True), ("vulkan", "int32", True)])
def test_generated_command_uses_real_trainer_backend_and_precision_flags(tmp_path, backend, fixed_point, save_renders):
    from trainer.frontend.cli import parse_args

    args = bench.parser().parse_args(["--scene", str(tmp_path), "--preset", "quality+", "--iters", "0",
                                      "--backend", backend, "--fixed-point", fixed_point]
                                     + (["--save-test-renders"] if save_renders else []))
    parsed = parse_args(bench.trainer_command(args, "dry_contract")[3:])
    assert parsed.backend == backend
    assert parsed.fixed_point == fixed_point
    assert parsed.save_test_renders is save_renders
    assert parsed.preset == "quality+" and parsed.iters == 0
    assert parsed.run_report and parsed.evaluation and parsed.no_viewer
    assert parsed.eval_every == 0 and parsed.render_fps_frames == 0
    assert not parsed.profile_run


@pytest.mark.parametrize("state", ["present", "missing", "invalid"])
def test_environment_records_interpreter_prefix_manifest_as_a_declaration_only(tmp_path, monkeypatch, capsys, state):
    import hashlib
    import importlib.metadata
    import importlib.util
    import sys

    prefix = tmp_path / "selected_python_environment"
    prefix.mkdir()
    path = prefix / "perf-gs-metal-runtime.json"
    content = {"slangpy_commit": "a" * 40, "slang_rhi_commit": "b" * 40,
               "native_probe": {"native_verified": True}}
    if state != "missing":
        path.write_text(json.dumps(content) if state == "present" else "invalid JSON", encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    distribution = SimpleNamespace(
        version="0.43.0", locate_file=lambda name: prefix / "site-packages" / name,
        read_text=lambda name: ('{"url":"file:///local/slangpy"}' if name == "direct_url.json" else "pip"))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(origin=f"/{name}/__init__.py"))

    # Execute only the module's fixed literal, as sent to the actual --python process.
    exec(compile(bench._ENVIRONMENT_CODE, "<benchmark environment metadata>", "exec"), {})  # noqa: S102
    environment = json.loads(capsys.readouterr().out)
    manifest = environment["metal_runtime_manifest"]
    assert manifest["path"] == str(path)
    assert manifest["record_type"] == "declared_installation_manifest"
    assert "does not replace" in manifest["note"]
    assert "native_verified" not in manifest
    assert manifest["present"] is (state != "missing")
    if state == "present":
        assert manifest["content"] == content
        assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        assert manifest["content"] is None
        assert ("error" in manifest) is (state == "invalid")


def test_runner_preserves_raw_report_and_package_provenance_without_using_process_time(report, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    scene = tmp_path / "room"
    scene.mkdir()
    provenance = {"slangpy": {"version": "0.43.0", "module_path": "/venv/slangpy/__init__.py",
                             "direct_url": {"vcs_info": {"commit_id": "source-commit"}}}}
    monkeypatch.setattr(bench, "collect_environment", lambda *args: provenance)
    monkeypatch.setattr(bench, "git_state", lambda: {"sha": "trainer-commit", "dirty": False})

    def fake_training(command, env, console):
        assert isinstance(command, list)
        assert env["PYTHONPATH"].split(bench.os.pathsep)[0] == str(tmp_path / "src")
        (console.parent / "run_report.json").write_text(json.dumps(report))
        console.write_text("verified native Metal\n")
        return 0, 999.0

    monkeypatch.setattr(bench, "run_training", fake_training)
    assert bench.main(["--scene", str(scene), "--run-name", "acceptance"]) == 0
    path = tmp_path / "outputs/train/acceptance/metal_benchmark.json"
    saved = json.loads(path.read_text())
    assert saved["summary"]["timing"]["train_wall_s"] == 30.0
    assert saved["summary"]["timing"]["ms_per_step"] == 100.0
    assert saved["process_elapsed_s"] == 999.0
    assert saved["run_report"] == report
    assert saved["environment"] == provenance
    assert saved["schema"] == "perf-gs.metal-benchmark.v2"
    assert saved["functional_acceptance_passed"] is True
    assert "acceptance_passed" not in saved
    assert saved["performance_acceptance"]["status"] == "not_evaluated"
    assert saved["performance_acceptance"]["validated"] is False


@pytest.mark.parametrize("wall_s,status", [(460.37, "observed_regression"), (400.0, "not_validated")])
def test_single_pair_never_passes_performance_acceptance(report, tmp_path, monkeypatch, capsys, wall_s, status):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "room").mkdir()
    report["iters_requested"] = report["iters_completed"] = 3000
    baseline = deepcopy(report)
    baseline["timing"]["train_wall_s"] = 410.64
    baseline_path = tmp_path / "baseline_v1.json"
    baseline_path.write_text(json.dumps({"schema": "perf-gs.metal-benchmark.v1",
                                        "acceptance_passed": True, "run_report": baseline}))
    report["timing"]["train_wall_s"] = wall_s
    monkeypatch.setattr(bench, "collect_environment", lambda *a: {})
    monkeypatch.setattr(bench, "git_state", dict)

    def fake_training(command, env, console):
        (console.parent / "run_report.json").write_text(json.dumps(report))
        return 0, 999.0

    monkeypatch.setattr(bench, "run_training", fake_training)
    assert bench.main(["--scene", str(tmp_path / "room"), "--run-name", "paired",
                       "--iters", "3000", "--baseline", str(baseline_path)]) == 0
    saved = json.loads((tmp_path / "outputs/train/paired/metal_benchmark.json").read_text())
    assert saved["functional_acceptance_passed"] is True
    assert "acceptance_passed" not in saved
    performance = saved["performance_acceptance"]
    assert performance["status"] == status
    assert performance["validated"] is False
    assert performance["train_wall_change_percent"] == pytest.approx(100 * (wall_s / 410.64 - 1))
    if status == "observed_regression":
        assert performance["train_wall_change_percent"] == pytest.approx(12.1103643094)
    assert "does not verify identical runtimes" in performance["note"]
    assert f"Performance acceptance: {status} (validated: false)" in capsys.readouterr().out


@pytest.mark.parametrize("backend,exit_code", [("metal", 1), ("vulkan", 0)])
def test_missing_metal_probe_fails_only_metal_acceptance(report, tmp_path, monkeypatch, backend, exit_code):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "room").mkdir()
    report["device"].pop("metal_indirect")
    report["cli_args"]["backend"] = backend
    report["device"]["api_name"] = backend.capitalize()
    monkeypatch.setattr(bench, "collect_environment", lambda *a: {})
    monkeypatch.setattr(bench, "git_state", dict)

    def fake_training(command, env, console):
        (console.parent / "run_report.json").write_text(json.dumps(report))
        return 0, 10.0

    monkeypatch.setattr(bench, "run_training", fake_training)
    assert bench.main(["--scene", str(tmp_path / "room"), "--run-name", "unverified", "--backend", backend]) == exit_code
    result = json.loads((tmp_path / "outputs/train/unverified/metal_benchmark.json").read_text())
    assert result["functional_acceptance_passed"] is (exit_code == 0)
    assert result["performance_acceptance"]["validated"] is False
    assert result["summary"]["metal_indirect"]["status"] == ("unverified" if backend == "metal" else "not_applicable")


@pytest.mark.parametrize("metadata", [None, {"dtype": "int64"}])
def test_explicit_precision_is_not_functionally_accepted_without_matching_compiled_metadata(report, tmp_path, monkeypatch, metadata):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "room").mkdir()
    report["cli_args"]["fixed_point"] = "int32"
    report["device"]["fixed_point"] = metadata
    monkeypatch.setattr(bench, "collect_environment", lambda *a: {})
    monkeypatch.setattr(bench, "git_state", dict)

    def fake_training(command, env, console):
        (console.parent / "run_report.json").write_text(json.dumps(report))
        return 0, 10.0

    monkeypatch.setattr(bench, "run_training", fake_training)
    assert bench.main(["--scene", str(tmp_path / "room"), "--run-name", "wrong_precision",
                       "--fixed-point", "int32"]) == 1
    result = json.loads((tmp_path / "outputs/train/wrong_precision/metal_benchmark.json").read_text())
    assert result["functional_acceptance_passed"] is False
    assert "Requested fixed-point int32" in result["error"]


def test_invalid_budget_and_existing_output_are_rejected_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "room").mkdir()
    monkeypatch.setattr(bench, "run_training", lambda *a: pytest.fail("should not train"))
    with pytest.raises(SystemExit):
        bench.main(["--scene", str(tmp_path / "room"), "--iters", "0"])
    old = tmp_path / "outputs/train/old"
    old.mkdir(parents=True)
    with pytest.raises(SystemExit):
        bench.main(["--scene", str(tmp_path / "room"), "--run-name", "old"])
