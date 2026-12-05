# HELIX 0.3 handoff

Working folder: `C:\Users\natha\OneDrive\Documents\ChatGPT\Learning`.

Move the completed `HELIX-Geometry-Learning-v0.3.zip` and unpack its `HELIX-Geometry-Learning` folder. `GEOMETRY_RELEASE_REPORT.md` contains the executed results; `RELEASE.json` binds every packaged file. The previous `HELIX-Learning-Harness.zip` is the preserved 0.2 release.

## Run

Python 3.10+ and its standard library suffice for the harness. From the unpacked folder:

```powershell
python -B -m qwen_learning serve
```

Main UI: `http://127.0.0.1:8092/`; geometry lab: `http://127.0.0.1:8092/geometry`. The default model endpoint is `http://127.0.0.1:8091`. Use `python -B -m qwen_learning --base-url URL --model MODEL serve` to match the actual running model. The harness does not start or stop the model server.

Offline mechanics checks:

```powershell
python -B -m qwen_learning job examples/factor.json --no-learn
python -B -m qwen_learning geometry 10403 --rotation 7
python -B -m qwen_learning geometry 10403 --run
python -B -m qwen_learning batch examples/batch.json
python -B -m qwen_learning organism examples/factor.json --generations 3
```

To measure a new consolidation plan, use separate representative job lists:

```powershell
python -B -m qwen_learning tune-batches examples/tuning-training.json examples/tuning-validation.json
python -B -m qwen_learning batch-policy
python -B -m qwen_learning batch examples/tuning-training.json --batch-size auto
python -B -m qwen_learning batch-rollback
```

The bundled examples are mechanics cases, not fresh performance evidence. Automatic batching uses only a plan whose source/runtime/workload contract matches; otherwise it uses eight. Calibration and validation use disposable states and retain only the admitted batch-size setting. Retuning is explicit and bounded.

## State and model integration

The archive contains source, examples and synthetic test evidence. Existing personal notes, credentials, model shards and live `state` are not bundled. If moving an existing live state, stop its harness and move the complete state directory before restarting, or use a consistent SQLite backup. Keep the intended `--state` path explicit.

The local RTX 5090 was visible, but this Work Mode session received `WinError 10013` for the model health, model listing and adapter endpoints. No live Qwen generation speed or GPU learning result is claimed. Run `python -B -m qwen_learning preflight` from the normal destination terminal and complete the separately documented model/adapter validation there. No adapter was activated and base-model tensors were not changed.

Eight factor strategies and eleven residue experiment views are installed. Exact factor checking remains in every successful path. The normal organism strategy gene can select `residue_wheel`; the geometry lab's int16 controller selects residue views. Batch tuning controls synchronous consolidation size. It does not rewrite the verifier, expand job budgets, or provide unrestricted self-modifying code.

## Evidence boundaries

`runs/geometry-evaluation-v1` contains a consumed, once-only experiment when the final report is present. Inspect the saved evidence rather than rerunning that directory. A new experiment requires a new directory and new disjoint inputs. `GEOMETRY_SOURCE_AUDIT.md` records the read-only Reimann sources and distinguishes original tower arithmetic from the new modular applications. No Reimann theorem, arbitrary-factorization bridge, or mathematical complexity breakthrough is claimed.
