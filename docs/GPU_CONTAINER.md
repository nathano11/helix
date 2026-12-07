# GPU / torch tuning container on the Spark

## Why a container

The Spark is an aarch64 GB10 (NVIDIA Blackwell, driver 580.196.07, host CUDA 13.0).
Measured on 2026-12-07:

- the HELIX venv (`~/helix/.venv`) has **no torch** (`ModuleNotFoundError`), so in-place
  torch/CUDA tuning is not possible without changing the host environment;
- Docker 29.6.2 and the `nvidia` container runtime are installed, and `nvidia-ctk` is present;
- the model server (`llama-server`) already holds ~57.5 GB of unified GPU memory, so GPU
  workloads must be small and scheduled away from inference peaks.

A container gives a reproducible, version-pinned torch/CUDA stack without touching the
host venv or the llama server. HELIX stays the harness; the container is its GPU lab.

## Image optimization (lean lab image)

The image is deliberately not a second copy of the full HELIX runtime. It adds only
the package initializer, `gpu_cli.py`, `gpu_tuner.py`, `gpu_autotune.py` and
`torch_int2.py` on top of the validated NGC base:

- **no pip install**, no package metadata, no build toolchain, no extra layers;
- **build is seconds after the base is present** (base layer pull is the only slow step);
- **unprivileged** numeric user `1000:1000`;
- all writable state goes to `/state` or `/tmp` (`HOME`, inductor/triton/CUDA caches are
  redirected to `/tmp`), so the container root can be `--read-only`;
- standard `--network none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`,
  memory/CPU/PID caps;
- OCI labels and an overridable `BASE_IMAGE` ARG (pin by digest for byte-identical rebuilds).

Measured: the previous image was **18.1 GB**; the base is the 18 GB floor for this
validated arm64 CUDA 13 / torch 2.9 stack. The HELIX layer is now a few hundred
kilobytes instead of a pip-installed full dependency set. A smaller-than-base image
would require validating a different CUDA runtime + torch wheel combination; not done
because the current base is the verified GB10 stack.

## Build and run (on the Spark)

    cd ~/helix
    docker build -f deploy/gpu/Dockerfile -t helix-gpu:local .
    docker run --rm --runtime nvidia --network host \
      -v $HOME/helix-state:/state helix-gpu:local \
      --state /state gpu-tune --suite small --repeats 3

Note: `--state` is a global HELIX option and must precede the subcommand.
A default run refuses to measure when the GPU is already busy: utilization above
`--max-util` (default 25%) produces an honest abstention receipt. Use
`--max-util 100` only for a diagnostic; it is flagged `contended: true` and
`measurement_valid: false`, and nothing is adoptable.

or:

    docker compose -f deploy/gpu/docker-compose.yml run --rm helix-gpu

The NGC base tag is an ARG: override it if a newer arm64 CUDA 13 / Blackwell image is
available (`--build-arg BASE_IMAGE=...`).

## What gets measured

`qwen_learning/gpu_tuner.py` runs a fixed suite of matmul shapes and configurations:
eager fp32 baseline, TF32, bf16 autocast, and `torch.compile` when available. For every
result it records:

- baseline and candidate mean/p50/min/max latency (CUDA events),
- speedup versus the fp32 baseline,
- correctness: max absolute error versus the fp64 reference and an explicit `correct` flag,
- `adoptable = correct and speedup >= threshold` (default 1.05),
- environment fingerprint (torch/CUDA/device/container/arm64) and GPU telemetry.

Receipts go to `<state>/gpu-tuning/receipt-*.json`; an append-only `history.jsonl` keeps
one summary line per run so speedups can be tracked over time. Nothing is auto-applied:
promotion is advisory and requires a measured win under correctness.

## Autonomous search (sandboxed)

`qwen_learning/gpu_autotune.py` (+ CLI `gpu-autotune`) is the autonomous layer. Each
bounded pass:

- waits for an idle GPU (up to `--wait-idle`, default 300 s) and abstains if still busy;
- measures the fp32 baseline, then samples up to four configs with a simple explore/exploit
  bandit: TF32, bf16 autocast, and `torch.compile` (default / reduce-overhead / max-autotune);
- checks relative error against a double-precision product (bf16 tolerance 0.1,
  TF32 0.001, fp32 0.0001) and restores the caller's precision setting;
- measures the packed learner-weight operation below with the same promotion gate.
  Missing utilization telemetry and contended runs contribute no qualifying samples;
- persists `gpu-tuning/autotune-state.json`, `autotune-history.jsonl` and an advisory
  `gpu-tuning/plan.json` (config only after >=2 correct uncontended wins >= 1.05x);
- never changes torch globals for the harness, never upgrades packages, never applies the plan.

Sandbox: the systemd service runs the container with `--network none`, `--read-only`,
`--tmpfs /tmp` (noexec; Triton/Inductor caches are redirected to `/state` so compiled
artifacts live on an executable filesystem),
`--cap-drop=ALL`, `no-new-privileges`, 12 GB memory, 8 CPUs, 256 PIDs.
Only `/state` is writable; the plan is a measured recommendation, not a silent change.

## Packed learner weights

`dequantize_int2(payload, device="cuda")` restores a HELIX int2 learner artifact
directly to a float64 tensor. For a batch of rows already on the device, use
`qwen_learning.torch_int2.decode_int2(packed, levels, count)`. Each byte selects
four values from a 256-row table. This applies the byte lookup technique from
the Homonculus Rust GF(2) kernel to the learner's existing four-centroid layout.
CPU callers can use `device="cpu"`.

Run `python -m qwen_learning.gpu_cli int2-bench --device cpu --repeats 9` for
a CPU measurement or `int2-bench --device cuda --repeats 9` through the GPU
container's entrypoint. The operation compares 64 rows of 4,095 values against
shift-and-mask expansion, checks exact parity and reports median elapsed time
for both on resident inputs, including codebook lookup table construction.
Transfer and model generation time are outside this measurement.

## Continuous schedule (systemd)

After the image exists, `scripts/spark_deploy.sh` installs and enables:

- `deploy/helix-gpu-tune.service` - one bounded `gpu-tune --suite small --repeats 3` container run,
- `deploy/helix-gpu-tune.timer` - first run 20 min after boot, then every 2 h (randomized);
  the service waits up to 300 s for an idle GPU before abstaining.

The timer is enabled **only if `helix-gpu:local` exists**, so a failed/missing image never
produces wasted runs. Each pass appends a history line; promotion stays advisory.

## Monitoring

- `gpu-tuning/history.jsonl` - per-run best speedup, adoptable count, failure reason.
- `contended` / `measurement_valid` - set from GPU utilization at start; contended
  runs are diagnostic only and can never mark a config adoptable.
- `small_shape` - matmuls below 1024^3 are too noisy for adoption; they are reported
  but never marked adoptable. The eager duplicate is not a candidate (it is baseline).
- `--wait-idle SECONDS` - wait for utilization to drop before measuring (timer uses 300).
- Receipt `env` block - proves whether a run was inside the container and on which
  torch/CUDA/driver; do not compare cross-environment numbers without this.
- `gpu_before`/`gpu_after` - device, utilization, memory used, temperature.
- Compare against the llama-server workload: run during idle windows; the tuner uses only
  small matmuls, but unified memory is shared with inference.

## Limits

- The container cannot upgrade the host driver or the llama-server build.
- `torch.compile`/CUDA-graph tuning is configuration-level, not CUDA kernel generation.
- No automatic dependency upgrades or nightly-package churn; every image change is explicit
  and its speedup must be measured before adoption.
- GB10 has unified memory; `nvidia-smi` reports memory as N/A, so use process memory and
  measured latency, not fake VRAM numbers.


## Measured results (2026-12-07, exclusive GPU window)

Measured on the Spark GB10 with the llama/helix/autonomy services stopped by the
operator (GPU util 0-4%, no contention), inside the same base image the media
stack uses, with the container capped at 24 GiB and 8 CPUs; all fused-backend
cells stayed under 2.4 GiB peak CUDA allocation, and the only large allocation
was the deliberately-included math-SDPA 768px cell at 11.8 GiB (bounded by the
container cap; the 1024px math cell is excluded for memory safety). Every cell is a CUDA-event p50 over 10 timed calls
after 3 warmups and an explicit synchronize; correctness is relative error against
an fp64/fp32 reference. These are characterization numbers, not adoption: the
adoption channel stays the repeated uncontended gate in `qwen_learning.gpu_autotune`.

### Environment facts

| Item | Value |
| --- | --- |
| Device | NVIDIA GB10, compute capability 12.1 (sm_121), 48 SMs, 121.69 GiB unified, 24 MiB L2 |
| Driver / CUDA | 580.196.07 / CUDA 13.0 (build 13.0.88) |
| torch | 2.9.0a0+50eac811a6.nv25.09 (NGC 25.09), cuDNN 9.13.0, cuBLAS 13.0.2.14, NCCL 2.27.7 |
| Triton / Inductor | Triton 3.4.0, inductor importable |
| dtypes | bf16 yes; fp16, TF32 yes; fp8 e4m3/e5m2 available and `torch._scaled_mm` runs |
| torch defaults here | `float32_matmul_precision='high'` (the NGC image sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, so TF32 is ON for fp32 matmul/conv), `cudnn.benchmark=False`, allocator native (plain container; ComfyUI opts into cudaMallocAsync itself) |
| SDPA | flash / mem-efficient / cudnn / math all enabled by default |
| Driver knobs | persistence mode disabled, power/clock limits not available (SoC), ECC/MPS N/A; clocks 2411 MHz idle, 3003 MHz max. No driver state was changed. |

### Square matmul (p50 ms; rel err vs fp64)

| Shape | fp32 ieee | TF32 | bf16 autocast | fp16 autocast | fp16 tensors | bf16 tensors | fp16 accum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024^3 | 0.137 | 0.066 | 0.057 | 0.056 | 0.042 | 0.042 | 0.041 (2.4e-3) |
| 2048^3 | 0.990 | 0.471 | 0.492 | 0.495 | 0.261 | 0.261 | 0.230 (2.3e-3) |
| 4096^3 | 7.270 | 3.319 | 3.214 | 3.068 | 2.189 | 2.149 | 1.512 (5.4e-3, over 5e-3 tol) |

TF32 is 2.1x fp32; fp16/bf16 tensor ops are 3.5-3.8x fp32. `--fast fp16_accumulation`
(ComfyUI flag) is 1.02x / 1.14x / 1.45x over normal fp16 matmul at 1024/2048/4096, but at 4096^3 the relative
error exceeds the 5e-3 tolerance, so it is a real accuracy/perf tradeoff, not free.

`torch.compile` (bf16 2048^3) is not a win on this 48-SM part: default 0.269 ms
vs eager 0.261 ms (0.97x), reduce-overhead 0.427 ms, max-autotune 0.421 ms - and
inductor logs `Not enough SMs to use max_autotune_gemm mode`. Compile time was
1.8 s for default, so the overhead is not the issue; there is simply no headroom.

### SD1.5-shaped attention (fp16, 8 heads x 40 dim, p50 ms)

| Shape | default SDPA | ComfyUI priority | forced flash | mem-efficient | cudnn | math | bf16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attn512 (2x8x4096) | 0.752 | 0.779 | 0.776 | 1.591 | 0.781 | 49.16 (2382 MiB) | 0.755 |
| attn768 (2x8x9216) | 3.687 | 3.725 | 3.886 | 7.962 | 3.747 | 248.74 (11.8 GiB) | 3.680 |
| attn1024 (1x8x16384) | 6.022 | 6.035 | 6.272 | 12.697 | 6.342 | skipped (memory) | 6.211 |
| cross-attn 512 (q4096, kv77) | 0.048 | 0.058 | 0.052 | 0.072 | 0.057 | 1.133 | 0.046 |
| batch8 (8x8x1024) | 0.212 | 0.219 | 0.213 | 0.447 | 0.243 | 12.70 | 0.208 |

Eligibility: flash/cudnn/efficient are all usable for the self-attention shapes
(flash is not eligible for the kv=77 cross-attention). Conclusion: the default
dispatcher already picks flash; forcing any backend is equal-or-slower, and
mem-efficient/math are catastrophically slower. bf16 attention is within +/-2%
(one +8.9% batch8 outlier) - not a consistent win. **No attention-backend change
is justified.**

### Conv 3x3 320->320 fp16 (p50 ms)

| Shape | NCHW fp16 | channels_last fp16 | bf16 NCHW | bf16 NHWC | fp32 TF32 | cudnn.benchmark steady state |
| --- | --- | --- | --- | --- | --- | --- |
| 64x64 (512 px) | 0.426 | 0.320 (+33%) | 0.425 | 0.334 (+27%) | 0.678 (0.63x) | 0.425 (1.00x) |
| 96x96 (768 px) | 0.960 | 0.748 (+28%) | 0.958 | 0.776 (+24%) | 1.625 (0.59x) | 0.965 (0.99x) |
| 128x128 (1024 px) | 1.737 | 1.365 (+27%) | 1.767 | 1.355 (+28%) | 2.500 (0.70x) | 1.773 (0.98x) |
| 4->320 input conv 64x64 | 0.080 | 0.033 (+145%) | 0.067 | 0.057 (+42%) | 0.115 (0.70x) | 0.080 (1.01x) |

channels_last is a real per-conv win for fp16 cuDNN on this GPU, but ComfyUI does
not expose a channels-last mode (no flag, no env var), so adopting it needs a code
change in the media stack; on a composite conv+GN+SiLU+SDPA(4096)+conv block the
gain collapsed to +1.5% (below the 5% gate), so it is not worth a fork on its own.

### Composite block, CUDA graphs, allocator, fp8

- SD1.5-style block (conv+GroupNorm+SiLU+SDPA(4096)+conv), fp16: eager 1.93 ms;
  channels_last 1.90 ms (+1.5%); bf16 1.94 ms (-0.7%); captured/replayed CUDA
  graph 1.89 ms (+2.7% vs eager). Kernel launch overhead is not a bottleneck at
  this size, so CUDA graphs would only pay off at larger batch graphs.
- Allocator churn A/B (model-weight sized interleaved alloc/free, 3 cycles):
  native 2.500 s / 4460 MiB peak; `expandable_segments:True` 2.505 s / 4460 MiB;
  `backend:cudaMallocAsync` 2.527 s / 4576 MiB. No measured win; ComfyUI's
  default cudaMallocAsync is fine and switching it is not worth a maintenance risk.
- fp8 `torch._scaled_mm` (lossy, per-tensor scales): 0.107 ms at 2048^3
  (2.40x bf16, 160 TFLOPS) and 0.684 ms at 4096^3 (3.14x bf16, 201 TFLOPS),
  relative error ~3.6-3.8% on random data. Relevant only for fp8-quantized
  models/workflows, where ComfyUI already routes through its fp8 ops; do not
  silently downcast fp16/bf16 checkpoints.

### What ComfyUI v0.47 does with this stack (read from the installed image)

- Allocator: `cuda_malloc.py` sets `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`
  by default for torch>=2.0 with CUDA>=13.0, and **disables it** when
  `--fast autotune` is on (cudnn autotune has issues with cudaMallocAsync).
- Attention: `comfy/ops.py` forces SDPA priority
  `[FLASH, CUDNN, EFFICIENT, MATH]` via `sdpa_kernel(..., set_priority=True)` for
  tensors >= 128K elements - which the measurements above show is already optimal.
- `--fast` features: fp16_accumulation, fp8_matrix_mult, cublas_ops, autotune
  (cudnn.benchmark=True). None of the individual components measured a clean win
  for SD1.5 fp16; the flag is documented upstream as "untested and potentially
  quality deteriorating" and is compound (also changes allocator), so it needs a
  clean end-to-end A/B before adoption.
- No core `torch.compile`; CUDA graphs only in specific model code paths
  (`model_prefetch.py`, MiniMax music, etc.), not the generic SD1.5 UNet.
- `--use-ck-attention` routes to comfy-kitchen int8 attention; the package is
  installed but its end-to-end win is unproven (a concurrent A/B round came back
  inconclusive due to caching), so it remains an open experiment.

**Recommendation: no ComfyUI configuration change is justified by these
measurements.** The shipped defaults (cudaMallocAsync, SDPA priority, fp16,
no compile/cudnn-benchmark) are the measured optima for SD1.5 on this box.
The only measured wins require code changes (channels_last conv, fp8 for fp8
models, CUDA graphs at larger graphs) and stay documented future options.

## Diffusion/attention task registry and the torch-tuning ledger

`qwen_learning/gpu_tuner.py` now carries a task registry for the SD1.5 shapes
(no model weights needed): `attn512`, `attn768`, `attn1024`,
`attn_xattn512`, `attn_batch8`, `conv512`, `conv768`, `conv1024`,
`conv_in512`. Each task measures a baseline that matches the production path
(fp16 SDPA / fp16 cuDNN NCHW conv) against candidate dispatch/precision/layout
alternatives, with a bounded fp32 reference and a per-dtype tolerance.

- `run_suite(suite="diffusion")` (new) writes the same honest receipt+history
  as the existing small/medium suites.
- `gpu_autotune.run_autotune(tasks=tuple(DIFFUSION_TASKS), ledger=...)` runs the
  same UCB explore/exploit gate and the same >=1.05x / >=2-win adoption rule.
  Task keys can also be appended from inside the container without a CLI change:
  `HELIX_GPU_TASKS="attn512 attn768 conv512"` and the ledger directory with
  `HELIX_GPU_LEDGER=torch-tuning` (default stays `gpu-tuning`, so the systemd
  timer is unchanged; it still runs `--shapes 1024 2048` only).
- `scripts/gpu_torch_lab.py` is the exploratory characterization runner
  (env/matmul/attn/conv/block/graph/alloc sections). It is not an adoption path:
  its receipts say `adopted: false` and only the autotune gate can promote.

Measured gate result on 2026-12-07 (3 passes, repeats=5, uncontended): the
torch-tuning plan stayed **empty** - correctly. No candidate reached 1.05x with
two wins; the two near-wins (batch8 attention bf16 +8.9%, flash +7.1%) each had
a single sample, and the repeated arm means were 0.95-1.02x. Adoption evidence:

    ~/helix-state/torch-tuning/plan.json              # empty plan, adopted=false
    ~/helix-state/torch-tuning/autotune-state.json    # per-arm attempts/wins/mean
    ~/helix-state/torch-tuning/autotune-*.json        # 3 full receipts
    ~/helix-state/torch-tuning/raw/                   # lab characterization JSON
    ~/helix-state/torch-tuning/ledger.guarded.json    # CRC32-guarded ledger snapshot

The ledger snapshot is written through `qwen_learning.learner_artifacts.RollingArtifactGuard`
(verified True), and the run was recorded in the self-improvement loop
(`qwen_learning.self_improve.run_cycle`: cycle 23, gpu domain mode `exploit`).
Engine fingerprints are honest and versioned: the deployed host checkout is
`f28a0e661b9800ba`; the staged lab modules measured in the window recorded
`7631d994c483014a` in their receipts; the final working tree here is
`ef072dae8db0375d` with SHA-256 `7fcbe701327e...` (gpu_tuner.py),
`4e977d24dd74...` (gpu_autotune.py) and `c0e04278a033...`
(scripts/gpu_torch_lab.py). The differences are docstring/CLI-default cleanup
only - no measured code path changed after the window. Deploying these patches
changes the engine fingerprint, which is exactly the co-evolution marker
`self_improve` watches on its next cycle.

### Optional CLI patch (not applied; `qwen_learning/gpu_cli.py` is outside this
change's write scope and the timer must stay byte-identical)

To expose the new suite/tasks from the container entrypoint, apply:

    # gpu-tune: allow the diffusion suite
    -    tune.add_argument("--suite", choices=("small", "medium"), default="small")
    +    tune.add_argument("--suite", choices=("small", "medium", "diffusion"), default="small")
    # gpu-autotune: accept diffusion task keys + explicit ledger
    -    auto.add_argument("--shapes", nargs="+", choices=("1024", "2048"),
    -                      default=["1024"], help="matmul shapes to sample")
    +    from .gpu_autotune import DIFFUSION_TASKS, SHAPES
    +    auto.add_argument("--shapes", nargs="+", choices=tuple(SHAPES) + tuple(DIFFUSION_TASKS),
    +                      default=["1024"], help="matmul/diffusion task keys to sample")
    +    auto.add_argument("--tasks", nargs="+", choices=tuple(DIFFUSION_TASKS), default=None)
    +    auto.add_argument("--ledger", default=None, help="ledger dir under --state (default gpu-tuning)")
    # dispatch
    -        result = run_autotune(budget_s=args.budget_s, state_dir=Path(args.state),
    -                              max_util=args.max_util, wait_idle_s=args.wait_idle,
    -                              repeats=args.repeats, shapes=tuple(args.shapes))
    +        result = run_autotune(budget_s=args.budget_s, state_dir=Path(args.state),
    +                              max_util=args.max_util, wait_idle_s=args.wait_idle,
    +                              repeats=args.repeats, shapes=tuple(args.shapes),
    +                              tasks=tuple(args.tasks) if args.tasks else None,
    +                              ledger=args.ledger)
    # and route suite="diffusion" to gpu_tuner.run_diffusion_suite(...)

## Reproducing the characterization run

The runner used for the window is a throwaway bash script (not versioned) that
mounts `/tmp/cuda-lab` read-only, `$HOME/helix-state` at `/state`, and the
staged `qwen_learning` package on `PYTHONPATH`:

    docker run --rm --runtime nvidia --network none --read-only \
      --tmpfs /tmp:rw,exec,nosuid,size=4g --cap-drop=ALL \
      --security-opt=no-new-privileges --memory=24g --cpus=8 --pids-limit=256 \
      -e HOME=/tmp -e PYTHONPATH=/lab/src \
      -e TORCHINDUCTOR_CACHE_DIR=/state/inductor-cache \
      -e TRITON_CACHE_DIR=/state/triton-cache \
      -v /tmp/cuda-lab:/lab:ro -v $HOME/helix-state:/state \
      -w /lab --entrypoint python3 helix-gpu:local -B /lab/gpu_torch_lab.py \
      --state /state --sections env,matmul,attn,conv,block,graph

Only run this in an operator-coordinated idle window (llama/helix/autonomy
stopped): the measured numbers are only meaningful uncontended, and the autotune
gate abstains unless GPU utilization is <=25%. The window was granted and
restored by the operator; no service was restarted by the measurement itself.

## Caveats

- One window, one thermal state; medians of a single session. Treat deltas below
  ~5% as noise (the gate's threshold) and re-measure before adopting.
- `torch.compile` max-autotune is unavailable on 48 SMs (inductor declines the
  autotune GEMM mode); that is a property of the part, not of the config.
- No end-to-end ComfyUI workflow A/B was run in this pass (the media owner's
  concurrent --fast A/B was inconclusive due to cache contamination); any
  ComfyUI change would need that clean end-to-end measurement first.
- GB10 reports memory as N/A in nvidia-smi and has no settable power/clock limits;
  the safe levers left are configuration-level (dtype, layout, backend, allocator)
  and the measured ones are already at their default-optimal values.

## Foreground lease around the timer

The systemd GPU timer writes `inference/foreground.json` before the container starts so
autonomy, company workers and research stop starting new model turns while the bounded
GPU pass measures; `ExecStopPost` removes it. This keeps the timer from starving behind
background inference on the single shared model slot. The container is named
`helix-gpu-tune` and the unit force-removes that name before/after, so stopping a
pass cannot leave an orphaned autotune container consuming the GPU.