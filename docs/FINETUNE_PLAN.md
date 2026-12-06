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
