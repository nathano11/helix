# Fine-tune plan - the honest version

## What exists and is verified
- `export-dataset` writes `state-live/dataset.jsonl`: verified records
  (study winners, champion chains, learned orders) - every record is a
  harness-proven fact, never a guess.
- `scripts/finetune_pipeline.py` is a guarded pipeline: it checks for
  torch/transformers/peft via importlib; with all three present it runs a
  REAL measured LoRA fine-tune (tiny config: r=8, 20 steps, train/val
  split of the verified dataset) into `finetune-out/`; with any
  dependency missing it prints an honest blocklist and exits 0.

## Status on this Windows box (verified this session)
- torch: installed (CPU-only build), transformers: installed,
  peft: NOT installed. The pipeline therefore blocks honestly - **no
  model was trained here, and none will be claimed.**

## What "trained on the verified dataset" would actually mean
The dataset teaches the model to map (n, bucket, features) to the
strategy the harness PROVED fastest - a behavioral cloning of the
router, not new math. It cannot make the model invent faster algorithms;
it can make the model's first guess match the measured winner more
often, which the partial-factor/pattern gates then verify exactly.

## What fine-tuning is NOT
- `ollama modelfile` is prompt/parameter templating, not training.
- Loading a LoRA adapter is not training a base model.

## The Spark-side plan (real hardware, 1M context)
1. Install peft on the Spark venv: `pip install peft`.
2. Run: `python scripts/finetune_pipeline.py` with a larger config
   (Qwen2.5-1.5B/3B base, more steps) - the verified dataset is small
   and clean, so a tiny LoRA is the honest first move.
3. Serve the adapter alongside qwen4-spark; the harness's verified
   gates evaluate the fine-tuned model's proposals before anything
   ships - a fine-tuned model gets measured exactly like every other
   learner in the room.
4. tensorrt_llm paths exist on the Spark for production inference;
   the LoRA weights convert through the same tools the user's
   qwen4-spark deployment already uses.

## Honesty contract
Never claim a model was trained unless the pipeline actually ran to
completion with a saved adapter + eval metrics. The harness records
what it proves; this pipeline records what it trains.


## 2026-12-05: the door, measured

Attempted to close this door on the live Spark. Facts:
- The Spark serves Qwen4-35B-A3B as GGUF shards (UD-Q8_K_XL) through
  llama.cpp only; the HuggingFace-format weights are NOT on the disk.
- scripts/finetune_pipeline.py requires transformers+peft+torch, which
  expect HF safetensors - GGUF cannot be trained directly.
- Downloading the HF base (~35 GB) onto the Spark is possible but is an
  owner decision (bandwidth/disk), not something the harness can decide.
VERDICT: the door stays open ONLY on the download decision. The moment
the HF weights exist at ~/models/Qwen4-35B-A3B (or HF_HOME points at a
cache), the guarded pipeline runs as-is: python scripts/finetune_pipeline.py.
Nothing was trained and nothing was claimed - recorded honestly.

## 2026-12-06: the HF weights landed; the loader is now the door

Facts from the live Spark (113.6 GB BF16 checkpoint at
`~/models/Qwen4-35B-A3B-HF`, 33 shards, 1466 tensors; venv `~/ft-venv`:
torch 2.11.0+cu128, transformers 5.26.0, peft, accelerate, datasets):

- **Failure 1 (fixed): Triton needs CPython headers.** Triton's CUDA
  backend JIT-compiles `cuda_utils.c`, which includes `<Python.h>`; the
  image has no python3.12-dev and sudo needs a password. Fixed rootlessly:
  `apt-get download libpython3.12-dev python3.12-dev` into /tmp,
  `dpkg-deb -x` into `~/python-dev`, and export C_INCLUDE_PATH with THREE
  roots (`usr/include`, `usr/include/python3.12`,
  `usr/include/aarch64-linux-gnu/python3.12`) plus
  `TRITON_CACHE_DIR=~/ft-triton-cache`. Verified with a minimal Triton
  vector-add on the GB10 and a tiny-model LoRA Trainer loop.
- **Failure 2 (open): model load, not training.** transformers 5.26 loads
  the fused Qwen4 ngram embedding
  (`layers.*.ple.ple_embedding.ngram_embedding.shard_*.weight`, 128
  shards, 38.1 GiB) through a `WeightConverter("embedding_colwise")` with
  `force_cpu=True`, materializing it on CPU while the rest of the model is
  resident: peak ~144 GiB on the 127.6 GB unified box -> OOM-kill (journal
  `global_oom: task=python` at 10:00:37, 10:03:24, 10:07:08) or a D-state
  swap livelock (`wchan folio_wait_bit_common`, read rate == swap-in
  rate).
- **Tried and insufficient:** CPU-first load (swap livelock),
  `device_map={"": "cuda:0"}` (died at ~58/975 tensors),
  `HF_DEACTIVATE_ASYNC_LOAD=1`,
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, a 2400 s timeout.
- **Next step:** a custom loader (`scripts/ngram_loader.py`) that
  preallocates the fused parameter on the GPU and copies the 128 shard
  tensors into slices before `from_pretrained`, avoiding the CPU concat;
  or a checkpoint variant without the fused ngram embedding. No run has
  completed, no `finetune-out/summary.json` exists, nothing is claimed.
- **Runner hardening (landed):** `scripts/spark_finetune_run.sh` exports
  the header env, pauses llama, runs the training command under
  `timeout`, and resumes `serve-1m-vision.sh` on ANY catchable exit
  (EXIT trap plus `trap 'exit 143' TERM INT HUP`), waiting for health 200
  and n_ctx 1048576; verified twice on real failures (status 137 -> llama
  back to 200).

## 2026-12-06: the real LoRA run landed (20 steps, adapter saved, NOT activated)

Same day, after the two loader failures above were fixed: a real measured
LoRA fine-tune of Qwen4-35B-A3B ran to completion on the Spark.

- **Root cause of the host-anon shadow (fixed):** the HuggingFace loader
  opened the safetensors shards through the default **mmap** backend, whose
  checkpoint pages were accounted as host anonymous memory while the tensors
  were copied to the GPU - so host anon grew ~1:1 with the 105.8 GiB device
  copy and the box OOM-killed at ~42% of params. `scripts/ngram_loader.py`
  now forces the safetensors reader backend to **pread** (plus its earlier
  fixes: the fused PLE n-gram embedding streams straight to cuda:0, and
  `caching_allocator_warmup` is disabled). Peak process RSS during the whole
  load+train was **4.8 GiB**; host available stayed above ~10 GiB.
- **Load:** 113.6 GiB BF16 model to cuda:0 in **109.1 s**; the fused
  embedding was verified bit-identical against 4 re-read checkpoint shards
  (NGRAM_VERIFY_OK).
- **Train:** LoRA r=8 on q_proj/v_proj = **1,024,000 trainable params**;
  24 train / 6 val records; **20/20 steps in 169.5 s** (~8.5 s/step);
  train_loss 5.812 (logs 6.263 -> 5.213 -> 5.871 -> 5.903, the expected
  small-sample tail), eval_loss **3.729**.
- **Artifacts (on the Spark, not in this checkout):**
  `~/helix/finetune-out/adapter_model.safetensors` (4.1 MB),
  `adapter_config.json`, `checkpoint-20/`, and `summary.json` with the
  config, losses, split sizes and peak-memory telemetry.
- **Not activated.** The adapter is a peft directory; converting it to a
  llama.cpp LoRA GGUF, registering it, evaluating it behind the measured
  gate and rolling it back is the next, separate link in the chain
  (docs/LEARNERS_AUDIT.md R4-R6). No serving-model weight was changed.
- Reproduce: `bash scripts/spark_finetune_run.sh` (it stops
  `llama.service` + `helix-autonomy.service` through the NOPASSWD
  sudoers drop-in for memory, trains under a timeout, and restores both
  services on every exit path), or `FINETUNE_PHASE=step` / `load` for a
  bounded check.

## 2026-12-06: the code half of conversion/activation/rollback (R4-R6)

The adapter lifecycle now has a tested code path next to the training run:
qwen_learning/adapters.py (persistent GGUF registry, evaluation report store,
activation/rollback history), qwen_learning/adapter_trial.py full-scale mode
(per-request baseline scale 0.0 vs candidate scale <= 1.0, staged-activation
report contract), the operator CLI
`python -m qwen_learning --state DIR adapter register|list|status|record-report|evaluate|mark-activated|mark-rolledback`,
read-only GET /api/adapters + the harness_adapters tool + a dashboard card, and
scripts/adapter_lifecycle.sh (operator-run conversion with the pinned
llama.cpp-b12994 convert_lora_to_gguf.py --base, staging at scale 0.0,
evaluation, instant /lora-adapters apply, post-activation confirmation, recorded
rollback). docs/ADAPTERS.md is the full contract. Honest status: nothing was
converted, activated or claimed in this checkout; the live Spark run is the
operator's next step and only a stored candidate_for_staged_retest report
permits it.

## 2026-12-06: the lifecycle measured live (routing adapter: rejected)

The original 20-step adapter went through the real R4-R6 chain on the Spark:

- **Converted** with the pinned llama.cpp-b12994 converter
  (`convert_lora_to_gguf.py finetune-out --base ~/models/Qwen4-35B-A3B-HF
  --outtype f16`): a 2,051,360-byte LoRA GGUF, sha256
  `ea45be5d565f93721692d3bf0b08abcef2c332b114fa895a287a76be1115ced4`,
  registered as `lora-ea45be5d565f9372` in `~/helix-state/adapters/`.
- **Staged** through `scripts/adapter_lifecycle.sh stage`: the live server
  restarted with `--lora-scaled <gguf>:0.0`, /lora-adapters reported scale
  0.0, /health 200, n_ctx 1048576 - base behaviour, no output change.
- **Evaluated** with `adapter evaluate --full-scale --repeats 3`: two-case
  calibration selected scale 1.0 (both candidates quality 1.0); the frozen
  benchmark suite measured quality [1.0, 0.0, 1.0] for both baseline and
  candidate, median wall-time ratio 1.027, PromotionGate reasons
  `no_repeatable_quality_or_cost_gain` -> **rejected**. Report
  `1796592626186187139-57c531f288116596`, deployed=false.
- **No activation was recorded.** A rejected gate permits none; the registry
  status shows no active artifact and the server stayed at base behaviour.
  This is the honest first measured answer: routing behavioural cloning did not
  improve this frozen suite.

## 2026-12-06: a verified response-capability dataset

Because the routing adapter had no measured effect on response quality, a
second, response-focused dataset was generated with
`scripts/export_verified_responses.py`: 96 records whose answers are computed
by the Python interpreter (integer arithmetic, exhaustive small-domain
minimization, literal squares arrays) and rendered as chat messages through
the base model's own chat template. The frozen benchmark suite in
`qwen_learning/benchmark.py` is explicitly held out (no frozen expression,
coefficient set or range is generated), so its holdout interpretation stands.
Dataset: `~/helix-state/dataset-responses.jsonl`, 51,984 bytes, sha256
`55474ca3cad8fdccaad86adbc619c4fec80ba88040584ddc823bedfb8573c19b`,
96 records; it trains the model to answer directly in the same task formats
instead of a long chain of thought. Training used the same guarded pipeline
(`FINETUNE_DATASET` + `FINETUNE_OUT_DIR=finetune-responses`), so the routing
adapter in `finetune-out/` is untouched.

**Measured result (80 steps, 2026-12-06 15:43-15:56):** 77 train / 19 val
records, 1,024,000 trainable params, train_loss 7.981, eval_loss **7.635**,
80/80 steps in 562 s, peak process RSS 4.8 GiB, services restored
(SERVICES_RESTORED_OK). Converted to a GGUF (artifact
`lora-e8795ea4c1344918`) and staged at scale 0.0 on the live server.

The gate found a real frontier:

| scale | frozen quality vs baseline | median wall-time ratio | gate |
|---|---|---|---|
| 1.0 | fails `frozen_short_arithmetic` (baseline passes) | **0.394 (2.54x faster)** | **rejected**: previous_pass_regression, quality_regression |
| 0.25 | identical (all pass/fail unchanged) | 1.02 | **rejected**: no_repeatable_quality_or_cost_gain |
| 0.5 | calibration trials not complete/eligible | - | rejected without a gate |

So the direct-answer style did make the model much faster at full scale, but it
changed exact answers; at a scale that preserved the answers it showed no
speed gain. No activation was recorded and the serving model was returned to
base behaviour (unstaged; `/lora-adapters` empty). The next training target is
explicit: preserve every frozen/protected case while winning the paired
wall-time majority. Six evaluation reports (both adapters) are stored under
`<state>/adapters/reports/`; docs/ADAPTERS.md has the full live evidence.

## 2026-12-06: prompt-masked candidates (still rejected - the gate is doing its job)

The pipeline now supports prompt-masked SFT (labels -100 on the user prompt, only
the assistant answer is trained) plus FINETUNE_LEARNING_RATE and
FINETUNE_LORA_RANK. Two more candidates were trained and measured:

| run | config | train/val | eval_loss | frozen quality at best scale | median cost ratio | gate |
|---|---|---|---|---|---|---|
| `finetune-masked-r8-lr5e5` (artifact `lora-15a657ad5529d002`) | 80 steps, masked, lr 5e-5, rank 8 | 77/19 | 0.242 | identical on all frozen cases | 1.061 (slower) | rejected: per_case_cost_regression + no_repeatable_quality_or_cost_gain |
| `finetune-masked-r8-lr2e4` (artifact `lora-c29e94ad007759f6`) | 80 steps, masked, lr 2e-4, rank 8 | 77/19 | 0.039 | **regressed** frozen_short_arithmetic (`1955` instead of `3955`) | **0.393 (2.54x faster)** | rejected: previous_pass_regression + quality_regression |

Both were returned to base behaviour after evaluation (unstaged); the registry
now holds four rejected adapter artifacts and nine evaluation reports, zero
candidates and zero active. The measured frontier is consistent across four
adapter variants: direct-answer style buys ~2.5x speed but changes exact
answers; correctness-preserving scales show no repeatable cost gain. The next
training target is explicit: supervise *short but complete* reasoning traces
(not answer-only targets) or add arithmetic coverage that preserves carries,
then re-measure the same frozen suite.
