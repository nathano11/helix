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


## Foreground lease around the timer

The systemd GPU timer writes `inference/foreground.json` before the container starts so
autonomy, company workers and research stop starting new model turns while the bounded
GPU pass measures; `ExecStopPost` removes it. This keeps the timer from starving behind
background inference on the single shared model slot. The container is named
`helix-gpu-tune` and the unit force-removes that name before/after, so stopping a
pass cannot leave an orphaned autotune container consuming the GPU.
