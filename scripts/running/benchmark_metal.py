# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Run one reproducible Metal or Vulkan smoke test or training benchmark.

Examples (use an environment that supports the selected backend):
  python scripts/running/benchmark_metal.py --scene datasets/tandt/truck
  python scripts/running/benchmark_metal.py --scene /data/room --preset quality --iters 3500 --downsample 2
  python scripts/running/benchmark_metal.py --scene /data/room --preset quality+ --iters 0 --downsample 2
  python scripts/running/benchmark_metal.py --scene /data/room --baseline /path/to/run_report.json --dry-run
  python scripts/running/benchmark_metal.py --scene /data/garden --backend metal --fixed-point int64
  python scripts/running/benchmark_metal.py --scene /data/garden --backend metal --fixed-point int32
  python scripts/running/benchmark_metal.py --scene /data/garden --backend vulkan --fixed-point int32

The default is a 300-step Balanced smoke test, not a full-quality result. Timing
comes from the trainer's frozen train_wall_s, never from package installation or
the subprocess clock. The original run_report.json and console log are retained.

Schema v2 replaces v1's acceptance_passed with functional_acceptance_passed;
the exit code still reports functional checks, never a validated speedup. Raw
run reports and v1 benchmark records remain accepted as baselines. Backend and
fixed-point precision are explicit comparison variables, not matched recipe
constraints; their changes cannot establish a backend-only speedup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "perf-gs.metal-benchmark.v2"
PRESETS = ("ultrafast", "balanced", "quality", "quality+")

# Output, observation and experiment variables are recorded separately. Remaining
# shared CLI fields describe the training recipe and must match for an A/B.
NON_RECIPE_ARGS = {
    "scene", "run_name", "backend", "fixed_point", "seed", "preset", "iters", "downsample", "width", "height",
    "hub", "no_viewer", "wait_for_viewer", "save_ply", "run_report", "save_test_renders",
    "final_test_psnr", "compute_final_metrics", "eval_lpips", "render_fps_frames",
    "write_ground_truths", "nsight_debug_names", "profile_run", "capture_external",
    "capture_iter", "capture_frames", "viewer_height", "viewer_width",
}


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--scene", type=Path, required=True)
    result.add_argument("--backend", choices=("metal", "vulkan"), default="metal")
    result.add_argument("--fixed-point", choices=("auto", "int32", "int64"), default="auto",
                        help="accumulator mode; effective precision is read from the compiled-session run report")
    result.add_argument("--preset", choices=PRESETS, default="balanced")
    result.add_argument("--iters", type=int, default=300,
                        help="300 by default (smoke); 0 requires quality+ and runs until plateau")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--downsample", type=_positive,
                        help="explicit image scale; omitted uses the trainer default, recorded after loading")
    result.add_argument("--python", default=sys.executable, help="Python interpreter used for training")
    result.add_argument("--run-name", help="new name under outputs/train; existing runs are never overwritten")
    result.add_argument("--baseline", type=Path, help="existing run_report.json or metal_benchmark.json")
    result.add_argument("--output", type=Path, help="new summary JSON; default: run directory/metal_benchmark.json")
    result.add_argument("--eval-lpips", action="store_true", help="request optional LPIPS after the timed loop")
    result.add_argument("--save-test-renders", action="store_true",
                        help="save held-out PNGs after the timed loop for external RGB8 scoring")
    result.add_argument("--stage-timing-every", type=int, default=0,
                        help="off by default; sampled timings require working RHI timestamp queries "
                             "(currently unavailable on Metal) and perturb the measured run")
    result.add_argument("--dry-run", action="store_true", help="print the command; do not import SlangPy or train")
    return result


def trainer_command(args: argparse.Namespace, run_name: str) -> list[str]:
    command = [args.python, "-m", "trainer.frontend.app", "--scene", str(args.scene.resolve()),
               "--backend", args.backend, "--fixed-point", args.fixed_point,
               "--preset", args.preset, "--iters", str(args.iters),
               "--seed", str(args.seed), "--run-name", run_name, "--no-viewer", "--run-report",
               "--eval", "1", "--eval-holdout-stride", "8", "--eval-every", "0",
               "--preview-every", "0", "--log-every", "0", "--render-all-every", "0",
               "--render-fps-frames", "0", "--no-write-ground-truths",
               "--stage-timing-every", str(args.stage_timing_every)]
    if args.downsample is not None:
        command += ["--downsample", str(args.downsample)]
    if args.eval_lpips:
        command.append("--eval-lpips")
    if args.save_test_renders:
        command.append("--save-test-renders")
    return command


def _mapping(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"Missing or invalid {name} in run report")
    return value


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def report_identity(report: dict) -> dict:
    cli = _mapping(report.get("cli_args"), "cli_args")
    scene = _mapping(report.get("scene"), "scene")
    identity = {
        "scene_path": str((ROOT / report["scene_path"]).resolve()),
        "preset": cli.get("preset"), "seed": cli.get("seed"),
        "iters_requested": report.get("iters_requested"),
        "downsample": scene.get("downsample"), "width": scene.get("width"), "height": scene.get("height"),
        "eval_holdout": scene.get("eval_holdout"), "holdout_stride": scene.get("holdout_stride"),
        "test_indices": scene.get("test_indices"),
    }
    for key, value in identity.items():
        if value is None:
            raise ValueError(f"Cannot verify comparison: run report lacks {key}")
    return identity


def check_completion(report: dict) -> None:
    identity = report_identity(report)
    actual, requested = report.get("iters_completed"), identity["iters_requested"]
    if not isinstance(actual, int) or actual <= 0:
        raise ValueError("Run has no completed training steps")
    if not isinstance(requested, int) or requested < 0:
        raise ValueError("Run has an invalid requested iteration budget")
    reason = report.get("stop_reason")
    if identity["preset"] == "quality+":
        if requested == 0 and reason != "plateau":
            raise ValueError("Automatic Quality+ did not finish at a measured plateau")
        if requested > 0 and (actual > requested or (actual < requested and reason != "plateau")):
            raise ValueError("Quality+ stopped before its budget without reaching a plateau")
    elif actual != requested:
        raise ValueError(f"Incomplete fixed-budget run: {actual} of {requested} iterations")
    if reason == "interrupted":
        raise ValueError("Training was interrupted")
    wall = _mapping(report.get("timing"), "timing").get("train_wall_s")
    if not _finite(wall) or wall <= 0:
        raise ValueError("Missing positive measured timing.train_wall_s")


def measured_metrics(report: dict) -> dict:
    quality = _mapping(report.get("quality"), "quality")
    views = quality.get("per_view") or []
    result = {}
    for name in ("psnr_srgb", "ssim_srgb", "lpips"):
        count = sum(_finite(view.get(name)) for view in views)
        value = quality.get(name)
        measured = bool(count and _finite(value))
        result[name] = {"value": value if measured else None, "measured": measured,
                        "measured_views": count, "expected_views": report["scene"].get("n_test"),
                        "complete": bool(measured and count == report["scene"].get("n_test")),
                        "source": f"run_report.quality.{name}"}
    return result


def execution_modes(report: dict) -> dict:
    """Keep requests separate from actual device/session metadata, including unknowns."""
    cli, device = report.get("cli_args") or {}, report.get("device") or {}
    backend, backend_source = None, None
    for field in ("type", "api_name"):
        value = str(device.get(field, "")).lower().rsplit(".", 1)[-1]
        if value in ("metal", "vulkan", "d3d12"):
            backend, backend_source = value, f"run_report.device.{field}"
            break
    raw = device.get("fixed_point")
    raw = raw if isinstance(raw, dict) else {}
    fixed = {key: raw.get(key) for key in
             ("dtype", "buffer_dtype", "scale", "bytes", "removal_cost_scale", "source")}
    fixed["requested"] = raw.get("requested") or cli.get("fixed_point")
    fixed["status"] = "reported" if fixed["dtype"] in ("int32", "int64") else "unknown"
    return {"backend": {"requested": cli.get("backend"), "effective": backend, "source": backend_source},
            "fixed_point": fixed}


def comparison_variables(now: dict, before: dict) -> dict:
    """Describe backend/precision changes without treating missing metadata as equal precision."""
    variables, unknowns = {}, []
    for label, summary in (("baseline", before), ("current", now)):
        fixed = summary["fixed_point"]
        variables[label] = {
            "backend": {key: summary["backend"][key] for key in ("requested", "effective")},
            "fixed_point": {"requested": fixed["requested"], "effective": {
                key: fixed[key] for key in ("dtype", "buffer_dtype", "scale", "bytes", "removal_cost_scale")}},
        }
        if summary["backend"]["effective"] is None:
            unknowns.append(f"{label}.backend.effective")
        for key, value in variables[label]["fixed_point"]["effective"].items():
            if value is None:
                unknowns.append(f"{label}.fixed_point.{key}")
    return {"variable_changes": [
                {"variable": key, "baseline": variables["baseline"][key], "current": variables["current"][key]}
                for key in ("backend", "fixed_point") if variables["baseline"][key] != variables["current"][key]],
            "variable_unknowns": unknowns,
            "variable_note": "Backend and fixed-point precision are explicit variables. This pair does not establish a backend-only speedup."}


def indirect_status(report: dict) -> dict:
    diagnostic = (report.get("device") or {}).get("metal_indirect")
    diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
    if execution_modes(report)["backend"]["effective"] == "vulkan":
        return {"status": "not_applicable", "native_verified": None, "cpu_replay_enabled": None,
                "diagnostic": diagnostic, "note": "The Metal-only startup probe is not required for Vulkan."}
    verified = (diagnostic.get("native_verified") is True
                and diagnostic.get("probe_passed") is True
                and diagnostic.get("cpu_replay_enabled") is False)
    return {"status": "verified_native" if verified else (
                "cpu_replay" if diagnostic.get("cpu_replay_enabled") is True else "unverified"),
            "native_verified": verified, "cpu_replay_enabled": diagnostic.get("cpu_replay_enabled"),
            "diagnostic": diagnostic,
            "note": "Unknown is not inferred from a version string; native requires the device's startup probe."}


def summarize(report: dict) -> dict:
    check_completion(report)
    identity = report_identity(report)
    completed = report["iters_completed"]
    preset = identity["preset"]
    full_budget = 3500 if preset in ("quality", "quality+") else 3000
    smoke = completed < full_budget
    timing = report["timing"]
    return {
        "identity": identity, "iters_completed": completed, "stop_reason": report.get("stop_reason"),
        "purpose": "smoke" if smoke else ("convergence" if preset == "quality+" else "fixed_budget"),
        "quality_interpretation": ("Short smoke test; scores do not represent full-preset reconstruction quality."
                                   if smoke else "One scene and one seed; not a nine-scene quality benchmark."),
        "timing": {"train_wall_s": timing["train_wall_s"],
                   "ms_per_step": timing["train_wall_s"] * 1000 / completed,
                   "train_active_s": timing.get("train_active_s"),
                   "observation_s": timing.get("observation_s"),
                   "source": "run_report.timing.train_wall_s",
                   "note": "Frozen training-loop wall clock, including Quality+ convergence checks; excludes final scoring and setup."},
        "n_gaussians": (report.get("model") or {}).get("n_gaussians"),
        "metrics": measured_metrics(report),
        "metric_protocol": "Native float-render sRGB PSNR/SSIM, mean across held-out views; not Graphdeco RGB8 scoring.",
        **execution_modes(report),
        "metal_indirect": indirect_status(report),
    }


def unwrap_report(document: dict) -> dict:
    document = _mapping(document, "JSON object")
    return _mapping(document.get("run_report", document), "run_report")


def compare_reports(current: dict, baseline: dict) -> dict:
    now, before = summarize(current), summarize(baseline)
    mismatches = [key for key, value in now["identity"].items() if value != before["identity"][key]]
    current_args, baseline_args = current["cli_args"], baseline["cli_args"]
    # A different effective recipe can hide behind the same preset name. Retain
    # unknown/new fields in the report, but do not silently compare shared changes.
    for key in sorted((current_args.keys() & baseline_args.keys()) - NON_RECIPE_ARGS):
        if current_args[key] != baseline_args[key]:
            mismatches.append(f"cli_args.{key}")
    if mismatches:
        raise ValueError("Baseline is not comparable; mismatched " + ", ".join(mismatches))
    convergence = now["identity"]["preset"] == "quality+"
    if not convergence and now["iters_completed"] != before["iters_completed"]:
        raise ValueError("Fixed-budget baseline has a different completed iteration count")
    deltas = {}
    for name, metric in now["metrics"].items():
        old = before["metrics"][name]
        if metric["complete"] and old["complete"]:
            deltas[name] = metric["value"] - old["value"]
    return {
        "identity_match": True,
        **comparison_variables(now, before),
        "baseline_iters_completed": before["iters_completed"], "current_iters_completed": now["iters_completed"],
        "baseline_train_wall_s": before["timing"]["train_wall_s"],
        "current_train_wall_s": now["timing"]["train_wall_s"],
        "loop_time_ratio_baseline_over_current": before["timing"]["train_wall_s"] / now["timing"]["train_wall_s"],
        "baseline_ms_per_step": before["timing"]["ms_per_step"],
        "current_ms_per_step": now["timing"]["ms_per_step"],
        "ms_per_step_ratio_baseline_over_current": before["timing"]["ms_per_step"] / now["timing"]["ms_per_step"],
        "metrics_delta_current_minus_baseline": deltas,
        "baseline_metal_indirect": before["metal_indirect"],
        "current_metal_indirect": now["metal_indirect"],
        "baseline_device": baseline.get("device"), "current_device": current.get("device"),
        "note": ("Quality+ can stop at different steps; total time and average step time do not isolate backend speed."
                 if convergence else "A single paired run; changing hardware, thermal state or scene content can also change timings."),
    }


def performance_assessment(comparison: dict | None) -> dict:
    """Describe one observed pair without certifying performance or its cause."""
    if comparison is None:
        return {"status": "not_evaluated", "validated": False,
                "note": "No comparable baseline was evaluated. Functional acceptance does not validate performance."}
    change_pct = 100 * (comparison["current_train_wall_s"] / comparison["baseline_train_wall_s"] - 1)
    same_steps = comparison["current_iters_completed"] == comparison["baseline_iters_completed"]
    return {
        "status": "observed_regression" if same_steps and change_pct > 0 else "not_validated",
        "validated": False,
        "train_wall_change_percent": change_pct,
        "note": ("Single paired observation only; no speedup or causal explanation is validated. "
                 "Recipe matching does not verify identical runtimes or hardware. "
                 "Backend and fixed-point changes cannot be attributed to the backend alone. "
                 + ("Positive change means the measured training loop was slower."
                    if same_steps else "Completed step counts differ, so total times do not isolate backend speed.")),
    }


_ENVIRONMENT_CODE = r'''
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

dist = metadata.distribution("slangpy")
source = dist.read_text("direct_url.json")
spec = importlib.util.find_spec("slangpy")
trainer = importlib.util.find_spec("trainer")
manifest_path = Path(sys.prefix) / "perf-gs-metal-runtime.json"
manifest = {"path": str(manifest_path), "present": False, "content": None, "sha256": None,
    "record_type": "declared_installation_manifest",
    "note": "Installer declaration only; does not replace this run's real GPU startup probe."}
try:
    raw = manifest_path.read_bytes()
    manifest["present"] = True
    manifest["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["content"] = json.loads(raw)
except FileNotFoundError:
    pass
except (OSError, ValueError) as error:
    manifest["error"] = f"{type(error).__name__}: {error}"
print(json.dumps({"python": sys.version, "executable": sys.executable,
    "platform": platform.platform(), "machine": platform.machine(),
    "trainer_module_path": trainer.origin if trainer else None,
    "metal_runtime_manifest": manifest,
    "slangpy": {"version": dist.version, "module_path": spec.origin if spec else None,
        "distribution_path": str(dist.locate_file("")),
        "installer": (dist.read_text("INSTALLER") or "").strip(),
        "direct_url": json.loads(source) if source else None,
        "origin_note": "No direct_url.json means the installation source is not recorded."}}))
'''


def collect_environment(python: str, env: dict[str, str]) -> dict:
    result = subprocess.run([python, "-c", _ENVIRONMENT_CODE], cwd=ROOT, env=env,
                            check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def git_state() -> dict:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL)
    try:
        sha = git("rev-parse", "HEAD").decode().strip()
        status = git("status", "--porcelain").decode().strip()
        names = git("ls-files", "-co", "--exclude-standard", "-z", "--", "src/trainer", "shaders")
        digest = hashlib.sha256()
        for name in sorted(set(filter(None, names.split(b"\0")))):
            path = ROOT / os.fsdecode(name)
            if path.is_file():
                digest.update(name + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        return {"sha": sha, "dirty": bool(status), "status": status,
                "trainer_shader_source_sha256": digest.hexdigest()}
    except (OSError, subprocess.CalledProcessError) as error:
        return {"sha": None, "error": str(error)}


def run_training(command: list[str], env: dict[str, str], console_path: Path) -> tuple[int, float]:
    started = time.perf_counter()
    with console_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    return code, time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.iters < 0 or (args.iters == 0 and args.preset != "quality+"):
        cli.error("--iters must be positive, or 0 with --preset quality+")
    if args.stage_timing_every < 0:
        cli.error("--stage-timing-every cannot be negative")
    name = args.run_name or (f"{args.backend}_{args.fixed_point}_{args.preset}_{args.seed}_"
                            f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+.\-]*", name):
        cli.error("--run-name must be a single name containing letters, digits, underscores, dots, + or -")
    command = trainer_command(args, name)
    baseline = None
    if args.baseline:
        baseline = unwrap_report(json.loads(args.baseline.read_text(encoding="utf-8")))
        old = report_identity(baseline)
        requested = {"scene_path": str(args.scene.resolve()), "preset": args.preset,
                     "seed": args.seed, "iters_requested": args.iters}
        if args.downsample is not None:
            requested["downsample"] = args.downsample
        wrong = [key for key, value in requested.items() if value != old[key]]
        if wrong:
            cli.error("baseline differs from requested " + ", ".join(wrong))
        check_completion(baseline)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    if not args.scene.is_dir():
        cli.error(f"scene folder does not exist: {args.scene}")
    run_dir = ROOT / "outputs" / "train" / name
    output = args.output.resolve() if args.output else run_dir / "metal_benchmark.json"
    if run_dir.exists() or output.exists():
        cli.error("run/output already exists; choose a new --run-name or --output")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    provenance = collect_environment(args.python, env)
    source = git_state()
    run_dir.mkdir(parents=True)
    console = run_dir / "benchmark_console.log"
    code, elapsed = run_training(command, env, console)
    report_path = run_dir / "run_report.json"
    result = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
              "git": source, "environment": provenance, "command": command,
              "raw_report_path": str(report_path), "console_log_path": str(console),
              "process_elapsed_s": elapsed, "returncode": code,
              "performance_acceptance": performance_assessment(None)}
    try:
        if code:
            raise ValueError(f"Trainer exited with status {code}; see {console}")
        report = _mapping(json.loads(report_path.read_text(encoding="utf-8")), "run_report")
        result["run_report"] = report
        result["summary"] = summarize(report)
        if baseline is not None:
            result["comparison"] = compare_reports(report, baseline)
            result["comparison"]["baseline_path"] = str(args.baseline.resolve())
            result["performance_acceptance"] = performance_assessment(result["comparison"])
        effective_backend = result["summary"]["backend"]["effective"]
        if effective_backend is not None and effective_backend != args.backend:
            raise ValueError(f"Requested backend {args.backend}, but the device report identifies {effective_backend}")
        effective_fixed = result["summary"]["fixed_point"]["dtype"]
        if args.fixed_point != "auto" and effective_fixed != args.fixed_point:
            raise ValueError(f"Requested fixed-point {args.fixed_point}, but compiled-session report identifies {effective_fixed or 'unknown'}")
        if (args.backend == "metal" or effective_backend == "metal") and not result["summary"]["metal_indirect"]["native_verified"]:
            raise ValueError("Native Metal indirect was not verified in the run report; functional acceptance failed")
        result["functional_acceptance_passed"] = True
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["functional_acceptance_passed"] = False
        result["error"] = str(error)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Benchmark record: {output}")
    performance = result["performance_acceptance"]
    print(f"Performance acceptance: {performance['status']} (validated: false)")
    print(performance["note"])
    if result["functional_acceptance_passed"]:
        summary = result["summary"]
        fixed = summary["fixed_point"]
        print(f"Backend: {summary['backend']['effective'] or 'unknown'} (requested: {args.backend}); "
              f"fixed-point: {fixed['dtype'] or 'unknown'}, bytes: {fixed['bytes']}, scale: {fixed['scale']} "
              f"(requested: {fixed['requested'] or 'unknown'})")
        if "comparison" in result:
            print("Comparison variables: " + json.dumps(result["comparison"]["variable_changes"]))
            print(result["comparison"]["variable_note"])
            if result["comparison"]["variable_unknowns"]:
                print("Unknown comparison metadata: " + ", ".join(result["comparison"]["variable_unknowns"]))
        print(f"{summary['purpose']}: {summary['timing']['train_wall_s']:.3f} s / "
              f"{summary['iters_completed']} steps = {summary['timing']['ms_per_step']:.3f} ms/step")
        print(summary["quality_interpretation"])
        return 0
    print(result["error"], file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
