# Coding benchmark

Open-book coding tasks with executable tests. Reads are allowed anywhere; writes are
confined to the task sandbox; network, subprocess and ctypes are denied by an audit hook.
Tasks are self-contained with unambiguous prompts and reference solutions.

    helix coding-bench status
    helix coding-bench selftest
    helix coding-bench check --task fib --solution solution.py

Scores persist under state/coding-bench/ (receipts + history.jsonl) for self-improvement
evidence. This is a measurement harness, not a kernel sandbox: the audit hook enforces the
write/network policy in-process, with temp-dir isolation, time/memory rlimits and timeouts.

## Evaluate HELIX with an external runner

Use model ID `helix` on the HELIX service. The Windows launcher defaults to
`http://127.0.0.1:8092/v1`. The Spark systemd service uses port 8094.
Supply the HELIX inference bearer credential in the runner's `OPENAI_API_KEY`
environment variable. On the server, `HELIX_INFERENCE_API_KEY` sets a dedicated
credential. A container needs an endpoint address reachable inside that
container. Port 8091 belongs to the underlying model server.

For a separate retrieval-assisted trial, use model ID `helix-research`
(`openai/helix-research` in the runners). Freeze the research notebook across
trials and record its revision. Keep benchmark task materials and solutions
out of the notebook used for evaluation.

From this repository, run the same preflight with the URL and key that the
benchmark client will use. It checks the model list and makes one completion.

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8092/v1
python scripts/benchmark_smoke.py
```

The following POSIX shell examples each select one public task. They require
a machine with the runner installed, Docker access and the evaluation images.

### DeepSWE v1.1

Datacurve's Pier runs mini-swe-agent inside the task environment and evaluates
its patch in a fresh verifier container. Set `OPENAI_BASE_URL` to the HELIX
service's container-reachable URL for this run. Pier automatically selects
the Responses API for `openai/` model names. The explicit model class below
selects LiteLLM chat completions. The pinned task fixes PromQL label sorting.

```sh
uv tool install 'datacurve-pier>0.3.0'
git clone https://github.com/datacurve-ai/deep-swe
git -C deep-swe checkout --detach 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
export OPENAI_API_BASE="${OPENAI_BASE_URL:?set the container-reachable HELIX /v1 URL}"
pier run -p deep-swe/tasks/prometheus-typed-label-sorting --env docker \
  --agent mini-swe-agent --model openai/helix --agent-kwarg model_class=litellm
```

Inspect the trial's `verifier/reward.json` and `verifier/ctrf.json`. [DeepSWE runner](https://deepswe.datacurve.ai/run) · [Pier model configuration](https://github.com/datacurve-ai/pier)

### Terminal-Bench 4.1

The release contains a music harmony task. Harbor's Terminus-2 calls HELIX
from the runner host and operates the task terminal in Docker. Use a
host-reachable URL and a Harbor CLI with the model connection options below.

```sh
uv tool install harbor
harbor run -d terminal-bench/terminal-bench@4.1.0 --include-task-name '*music-harmony' \
  --agent terminus-2 --model openai/helix --base-url "$OPENAI_BASE_URL" \
  --api-key-name OPENAI_API_KEY --api-format openai_chat_completions --n-concurrent 1
```

Record the task list, agent and runner versions, model route, quantization,
sampling settings, execution limits and verifier rewards with each trial.
Use the number of tasks attempted as the denominator for a subset pass rate.
The model card attributes its Terminal Bench score to Artificial Analysis.
[Terminal-Bench release](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0) · [Harbor CLI](https://github.com/harbor-framework/harbor/blob/main/src/harbor/cli/jobs.py)

### Work360 and the rest of the model card

Qwen describes Work360 as its in-house industrial and professional workflow
evaluation. As of December 7, 2026, the model card offers no public Work360
tasks or grader. An official local result requires that evaluation package.
The card also covers FrontierCode-AA 2.0, NL2Repo, APEX-Agents v1.1,
AA-Briefcase v1.1, AutomationBench-AA, HealthBench Professional, GPQA,
ChartoGraphy and VideoIndex. Each uses its publisher's own tasks, metric and
scoring protocol. The two recipes above cover DeepSWE and Terminal-Bench.
[Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)


## Exclusive benchmark runs (single-GPU box)

HELIX, autonomy, company workers and research share one llama-server slot.
Use the helper to pause new background work, wait for the GPU to drain, run a
benchmark, and restore the previous settings/research state:

```bash
HELIX_URL=http://127.0.0.1:8094 HELIX_TOKEN=... \
HELIX_USER=operator HELIX_PASSWORD=... \
python scripts/benchmark_exclusive.py --timeout 180 -- \
  python scripts/benchmark_smoke.py
```

It prints a JSON receipt. Restoration happens in a finally block even when the
benchmark fails. The drain is best-effort: an already-running model generation
cannot be preempted; --timeout bounds the wait (default 180 s) and the script
still restores autonomy, company workers and continuous research afterward.
