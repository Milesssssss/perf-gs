# Apple Silicon (Metal)

Apple Silicon selects native Metal. Training keeps the same presets, loss,
densification, Adam schedule and Quality+ stopping rule as the other backends.
The 64-bit fixed-point accumulators keep their original scale and range.

## Install the GPU-driven runtime

From this fork's checkout, on an Apple Silicon Mac with Python 3.10+ and Xcode:

```sh
python3 scripts/setup_metal.py
```

The installer creates a separate `.venv-metal-fast`, builds a pinned SlangPy
source revision, verifies its Slang-RHI submodule, installs this checkout, and
executes a real Metal indirect-dispatch probe. The previous training environment
is left intact. `--dry-run` shows the exact plan without changing anything.

| Component | Fixed revision |
| --- | --- |
| SlangPy | `a405fcb6b8f6162c1f6983250eb1f8b20e1e8032` |
| Its Slang-RHI submodule | `0653505e34335e80871338756e0ae3a370df16fd` |

This RHI includes native Metal indirect compute dispatch
([#800](https://github.com/shader-slang/slang-rhi/pull/800)) and compute-encoder reuse
across consecutive passes ([#966](https://github.com/shader-slang/slang-rhi/pull/966)).
The compiler is the one selected by the pinned SlangPy build, not the old
Slang 2026.5.2 compiler bundled with SlangPy 0.42.0.

The script checks the local developer tools; it does not install Homebrew or change
system Xcode selection. If Apple's `metal` compiler is missing, install the Metal
toolchain for the selected Xcode before retrying. Compilation and downloads happen
once, outside training measurements.

## Train

Use the new interpreter explicitly:

```sh
.venv-metal-fast/bin/python -m trainer.frontend.app \
  --scene datasets/tandt/truck --backend metal --no-viewer --save-ply
```

Balanced defaults to 3,000 steps and Quality to 3,500. Quality+ continues until its
training-view PSNR plateau unless a positive `--iters` supplies a limit. Custom
captures keep native resolution by default; recognized Mip-NeRF 360 scenes keep
the benchmark resolutions. Set `--downsample` explicitly for a performance comparison.

Explicit `--backend` wins over automatic selection. Windows and Linux still default
to Vulkan. This native Metal fork is separate from the upstream MoltenVK/int32 port;
passing `--backend vulkan` on a Mac does not install that upstream port.

## Why the old compatibility path was slow

SlangPy 0.42.0 accepted Metal indirect commands but did not execute them. The old
compatibility code submitted the partial command buffer, waited for the GPU, read
three dispatch counts to the CPU, and then issued a direct dispatch. The default
Mip-NeRF 360 path could do this roughly 17 times per ordinary training step, with
additional waits during growth and evaluation.

That CPU-replay path is removed. Training indirect dispatches stay in their original
command buffer. Device initialization runs one probe: the GPU writes arguments,
two chained indirect kernels consume them, and one final readback checks the output.
The probe covers nonzero argument offsets and pipeline changes. Unsupported runtimes
fail before scene loading with a setup command. A package version or an exported
symbol is not treated as proof that dispatch actually works.

```sh
.venv-metal-fast/bin/python -m trainer.backend.compute.metal_support --json
```

The successful result is cached per device and recorded in
`run_report.json` under `device.metal_indirect`. Reporting it does no GPU work.
The probe's single submission/readback is outside training. It verifies functionality,
not scene-level speed or quality.

The 64-bit atomic emulation also skips no-op word updates. A zero low word cannot
carry; a zero high-word increment need not be atomically added. Nonzero carries,
negative values, fixed-point precision and the final integer sum are preserved.
This reduces unnecessary atomics without switching to a lower-precision accumulator.

## Measure the same workload

Start with a short headless check:

```sh
.venv-metal-fast/bin/python scripts/running/benchmark_metal.py \
  --scene datasets/tandt/truck --preset balanced --iters 300 --downsample 2
```

A 300-step run is a smoke check, not a full-quality benchmark. Use `--iters 3000` for
Balanced, `--preset quality --iters 3500` for Quality, or `--preset quality+ --iters 0`
for automatic Quality+. The latter can stop at different step counts across runs.

The tool records the training-loop time from `run_report.json`, actual steps,
resolution and split, model size, quality fields, dependency provenance, and the
executed Metal probe result. Missing quality measurements remain missing. Installation,
loading, final scoring and export are not reported as training time. `--baseline`
accepts an earlier benchmark JSON or run report; incompatible scene, preset, seed,
iteration policy or resolution is rejected instead of publishing a misleading speedup.

For diagnosis, the trainer's `--stage-timing-every` can collect GPU stage timings
when the runtime supports timestamp queries. `--profile-run` forces the Nsight/Vulkan
path and must not be used to profile native Metal.

## Evidence and limits

The owner reported an M5 / Metal, seed-42, nine-scene Mip-NeRF 360 baseline at
`3988f0c`: Ultrafast 239.02 s / 27.208 dB, Balanced 433.23 s / 27.447 dB,
Quality 506.51 s / 27.889 dB, and Quality+ 1842.36 s / 28.223 dB (18,163 mean steps).
These are per-scene means from the supplied table. Its runtime build and stage
timings were not supplied, so the table alone does not establish whether CPU replay
was active. This patch claims no measured after-change M5 speedup.

CPU tests cover indirect-command loss, recording without mid-step readback, probe
caching and reporting, setup plans, benchmark comparison contracts, and signed/carry
arithmetic. Shader-source checks can run without a Mac:

```sh
python -m pytest -q tests/test_fixed_atomic.py tests/test_metal_indirect.py
SLANGC=/path/to/slangc python -m pytest -q tests/test_metal_shaders.py
```

These do not replace Apple's Metal compilation or same-machine scene-level timing
and held-out quality checks. The installer performs the GPU probe on the target Mac;
the benchmark command performs the scene-level check.
