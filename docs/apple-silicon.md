# Apple Silicon (Metal)

Apple Silicon selects native Metal. Training keeps the same presets, loss,
densification, Adam schedule and Quality+ stopping rule as the other backends.
The default Metal path keeps the original 64-bit fixed-point scale and range.
An explicit `--fixed-point int32` selects the upstream's smaller accumulator
format for performance and quality comparisons; it is not yet validated on M5.

## Performance acceptance: not passed

The owner reported this single Garden / Balanced M5 comparison for PR #3:

| Measurement | `81ec003` | `3988f0c` baseline | Difference |
| --- | ---: | ---: | ---: |
| Training loop | 460.37 s | 410.64 s | +49.73 s (+12.1%) |
| Graphdeco PSNR | 27.315 dB | 27.321 dB | -0.006 dB |
| Graphdeco SSIM | 0.85593 | 0.85588 | +0.00005 |
| VGG LPIPS | 0.13042 | 0.13063 | -0.00021 |
| Reported final splats | 2.32M | 2.32M | +6,897 |
| Reported VRAM | 2.50 GiB | 2.50 GiB | 0 |

This is owner-supplied evidence, not a run performed on this development host.
Both runs used the existing `venv-slangpy-main`; the PR's pinned runtime was not
used. Its native Metal probe passed, but the exact runtime revision and baseline
replay-selection log were not supplied. The result establishes no speedup for the
tested branch. A single pair does not identify the cause of the time difference.

The conditional low/high-word atomic optimization introduced in `81ec003` was
withdrawn in `4b55ac2`. The int64 path retains the baseline's unconditional
two-word update. It was the only existing training shader function changed by
`81ec003`. This rollback isolates an unmeasured
optimization; it does not prove that the optimization caused the reported 12.1%
regression, or that the rollback has recovered the time. PR #3 remains a draft
pending target-machine performance validation.

## Current optimization: reduce accumulator cost

This branch now ports the accumulator format from upstream
[`fa3a42e`](https://github.com/electronicarts/perf-gs/commit/fa3a42eaff92d5e56de728e29ab24528a75f2a66)
while retaining the native Metal backend. The three explicit modes separate the
cost of accumulator precision from the choice of backend:

| Mode | Command options | Accumulator bytes | Gradient scale | Purpose |
| --- | --- | ---: | ---: | --- |
| A | `--backend metal --fixed-point int64` | 8 | 65,536 | Existing full-range Metal path |
| B | `--backend metal --fixed-point int32` | 4 | 4,096 | Native Metal with upstream's int32 arithmetic |
| C | `--backend vulkan --fixed-point int32` | 4 | 4,096 | Same training code through Vulkan/MoltenVK |

A versus B changes precision. B versus C changes backend while holding the
accumulator format constant. C uses this fork's training code, not an unmodified
upstream checkout. An upstream comparison must also use the same M5, scene,
resolution, split and preset. A Vulkan loader and working MoltenVK installation
are required for C; the benchmark does not install them.

The int32 path uses one native 32-bit atomic add for an ordinary fixed-point
update. The int64 Metal helper uses two 32-bit atomic adds and carry handling.
The 24 accumulator arrays shrink by four bytes per capacity slot: at Balanced's
2.6M capacity, that is 249.6 MB (238.04 MiB) less allocated buffer storage. This
is a calculation from the allocation recipe, not a measured total-memory or
training-time reduction. Final splat count is different from allocated capacity.

The format also changes numerical behavior. Gradient quantization becomes
`1/4096` instead of `1/65536`, and signed accumulator range is smaller. Removal
scores use the upstream int32 scale of 16,384 with saturating accumulation to
avoid wraparound; saturation can still change ranking. Eta maxima keep their
separate uint32 scale of 65,536. A loss curve or a successful shader compile
cannot establish held-out image quality.

For native Metal, the removal accumulator checks the actual weak compare-exchange
success flag and retries on failure. This avoids a Slang 2026.5.2 lowering issue
that can discard the flag and mistake a spurious failure for a successful write.
The Vulkan branch retains the upstream compare-exchange implementation.

`--fixed-point auto` preserves int64 on Metal. On Vulkan/D3D12 it selects int32
when native int64 buffer atomics are unavailable. Explicit unsupported int64 on
those backends fails before training. The selected macro is carried into every
training shader session, buffer allocation, memory estimate and CPU readback.
`run_report.json` records the effective dtype, bytes and scales under
`device.fixed_point`; the requested flag alone is not treated as evidence.

### Compare on the existing M5 environment

Use the same checkout and interpreter for all three modes. If the existing
environment passes the native Metal probe, keep it for this first experiment;
changing the runtime at the same time would add another variable. From the
checkout, with that environment active and the actual Garden dataset path:

```sh
python scripts/running/benchmark_metal.py \
  --scene datasets/360_v2/garden --preset balanced --iters 3000 --seed 42 --downsample 4 \
  --backend metal --fixed-point int64 --save-test-renders --run-name m5_garden_metal64

python scripts/running/benchmark_metal.py \
  --scene datasets/360_v2/garden --preset balanced --iters 3000 --seed 42 --downsample 4 \
  --backend metal --fixed-point int32 --save-test-renders --run-name m5_garden_metal32 \
  --baseline outputs/train/m5_garden_metal64/metal_benchmark.json

python scripts/running/benchmark_metal.py \
  --scene datasets/360_v2/garden --preset balanced --iters 3000 --seed 42 --downsample 4 \
  --backend vulkan --fixed-point int32 --save-test-renders --run-name m5_garden_vulkan32 \
  --baseline outputs/train/m5_garden_metal32/metal_benchmark.json
```

For an initial functional check, use 300 steps and distinct run names; do not use
those results as full-quality acceptance. Keep the preset, splat capacity,
sampling, SH degree and training resolution fixed. Check the actual resolution
and held-out camera list in the reports. Compare completed-loop time, not install,
first process startup, scoring or export time. Repeat the most promising pair in
alternating order under comparable machine conditions before choosing a default.

Saved test renders make the same completed runs available to the existing
Graphdeco RGB8 scorer without retraining. For example, score mode B with an
already prepared Graphdeco reference checkout:

```sh
python scripts/running/prepare_graphdeco.py \
  outputs/train/m5_garden_metal32 outputs/graphdeco_input/m5_garden_metal32
python scripts/running/score_graphdeco.py --graphdeco outputs/graphdeco_reference \
  outputs/graphdeco_input/m5_garden_metal32
```

Do the same for the other modes. The benchmark JSON's native float-image metrics
are not the Graphdeco RGB8 metrics in the published table. Do not use
`score_graphdeco.py --preset-csv` for this three-run experiment: that option
validates a complete published Vulkan preset suite. Review held-out PSNR, SSIM,
VGG LPIPS and the rendered fine detail before accepting int32. Only the winning
candidate should advance to the nine-scene suite and representative product data.

If B is faster without an unacceptable quality loss, it is a candidate for the
Mac default. If C is faster at comparable quality, use the upstream backend
strategy as the main Mac route. If neither improves the result, keep int64 and
use a working Metal GPU trace to locate the dominant kernels before more changes.
No M5 time or quality result for B or C is claimed by this patch.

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
to Vulkan. This fork now includes the upstream-style int32 accumulator option for
Vulkan/MoltenVK comparisons; selecting it does not install the Vulkan loader or
MoltenVK, and does not port the upstream GUI changes.

## Why the old compatibility path was slow

SlangPy 0.42.0 accepted Metal indirect commands but did not execute them. The old
compatibility code submitted the partial command buffer, waited for the GPU, read
three dispatch counts to the CPU, and then issued a direct dispatch. The default
Mip-NeRF 360 path could do this roughly 17 times per ordinary training step, with
additional waits during growth and evaluation.

That explanation applies only when the old replay path was actually selected.
On a runtime where `3988f0c` already recorded native indirect dispatches, removing
the replay implementation does not remove 17 GPU waits from each step: those waits
were absent. The startup probe and dependency manifest are capability/provenance
checks, not evidence of a scene-level speed improvement.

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

The 64-bit atomic emulation retains the baseline's unconditional low/high-word
updates. Fewer source-level atomic calls are not by themselves evidence of faster
GPU execution; lane-dependent branches and compiler lowering also need measurement.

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
Backend and accumulator format are explicit experiment variables, recorded in
`comparison.variable_changes`. Missing effective-format metadata remains unknown;
an old baseline without it cannot establish a precision-matched backend comparison.
`--save-test-renders` exports held-out PNGs after the timed loop for Graphdeco scoring.

Benchmark schema v2 names the execution/probe result `functional_acceptance_passed`.
It reports `performance_acceptance` separately: a slower equal-step pair is an
`observed_regression`, while a single faster run remains `not_validated`. Functional
success and the process exit code never certify a speedup. Matching recipe fields
does not establish identical runtimes or hardware. Raw reports and v1 benchmark
records are still accepted as baselines.

`--stage-timing-every` depends on working RHI timestamp queries. The pinned RHI's
Metal timestamp write is a no-op and its query-result methods return unavailable
([command implementation](https://github.com/shader-slang/slang-rhi/blob/0653505e34335e80871338756e0ae3a370df16fd/src/metal/metal-command.cpp),
[query implementation](https://github.com/shader-slang/slang-rhi/blob/0653505e34335e80871338756e0ae3a370df16fd/src/metal/metal-query.cpp)).
Do not use that flag to claim GPU-stage attribution on this runtime: it can add
queue drains and then fail to read timings. The indirect-dispatch probe does not
validate timestamp support. `--profile-run` forces the Nsight/Vulkan path and must
not be used to profile native Metal.

## Evidence and limits

The owner reported an M5 / Metal, seed-42, nine-scene Mip-NeRF 360 baseline at
`3988f0c`: Ultrafast 239.02 s / 27.208 dB, Balanced 433.23 s / 27.447 dB,
Quality 506.51 s / 27.889 dB, and Quality+ 1842.36 s / 28.223 dB (18,163 mean steps).
These are per-scene means from the supplied table. Its runtime build and stage
timings were not supplied, so the table alone does not establish whether CPU replay
was active. The later Garden comparison above reports a regression for `81ec003`;
the rollback and the new int32 candidate have not yet been timed on M5. No
after-change M5 speedup is claimed.

CPU tests cover indirect-command loss, recording without mid-step readback, probe
caching and reporting, setup plans, benchmark comparison contracts, and signed/carry
arithmetic. The int32 experiment adds format/session/allocation/readback contracts
and real Slang CPU execution of conversion and scale checks. Every compute entry
has compiled to Metal and SPIR-V in both formats. The default int64 bucket-backward
and removal kernels generate the same normalized Metal source as `3988f0c` with
Slang 2026.5.2. These are compiler observations, not GPU speed measurements.
Shader-source checks can run without a Mac:

```sh
python -m pytest -q tests/test_fixed_atomic.py tests/test_metal_indirect.py
SLANGC=/path/to/slangc python -m pytest -q tests/test_metal_shaders.py
```

These do not replace Apple's Metal compilation or same-machine scene-level timing
and held-out quality checks. The installer performs the GPU probe on the target Mac;
the benchmark command performs the scene-level check.
