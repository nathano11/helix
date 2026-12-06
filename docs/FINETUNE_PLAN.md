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
