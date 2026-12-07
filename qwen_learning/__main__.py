"""Dependency-free command line entry point."""

import argparse
import json
import os
from pathlib import Path


# The measured hint ON/OFF A/B lives in scripts/tool_policy_ab.py (a standalone
# script, also usable from the Spark checkout). This module name lets tests
# inject a stub module instead of executing the real measurement.
TOOL_POLICY_AB_MODULE = "helix_tool_policy_ab_script"


def output(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def build_parser():
    """The complete CLI parser, testable without executing a command."""
    parser = argparse.ArgumentParser(description="Local Qwen verified learning sidecar")
    parser.add_argument("--state", default="state")
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("job", help="Execute a typed job without model overhead")
    job.add_argument("file", type=Path)
    job.add_argument("--strategy")
    job.add_argument("--explore", action="store_true")
    job.add_argument("--no-learn", action="store_true")
    batch = sub.add_parser("batch", help="Execute a bounded JSON list with synchronous block consolidation")
    batch.add_argument("file", type=Path)
    batch.add_argument("--phase", choices=("learn", "holdout"), default="learn")
    batch.add_argument("--batch-size", default="auto", help="auto uses an admitted plan, otherwise 8; or choose 1 through 32")
    tuning = sub.add_parser("tune-batches", help="Measure and validate bounded consolidation choices on separate job lists")
    tuning.add_argument("training", type=Path)
    tuning.add_argument("validation", type=Path)
    tuning.add_argument("--timeout-ms", type=int, default=120000)
    sub.add_parser("batch-policy", help="Inspect the admitted consolidation plan")
    sub.add_parser("batch-rollback", help="Restore the previous consolidation plan")
    geometry = sub.add_parser("geometry", help="Inspect exact cube/residue views and optionally run checked learning")
    geometry.add_argument("n", type=int)
    geometry.add_argument("--moduli", nargs="+", type=int, default=[8, 16, 24])
    geometry.add_argument("--rotation", type=int, default=0)
    geometry.add_argument("--projection", choices=("xy", "xz", "yz", "diagonal"), default="diagonal")
    geometry.add_argument("--run", action="store_true")
    geometry.add_argument("--no-learn", action="store_true")
    geometry.add_argument("--max-positions", type=int, default=128)
    geometry.add_argument("--max-evaluations", type=int, default=100000)
    geometry.add_argument("--timeout-ms", type=int, default=1000)
    factor = sub.add_parser("factor", help="Factor one integer of any size through the verified offline arms")
    factor.add_argument("n", type=int)
    factor.add_argument("--strategy", default=None, help="registered strategy; default tries the exact wheel")
    factor.add_argument("--all", action="store_true", help="run every registered factor strategy")
    factor.add_argument("--max-evaluations", type=int, default=8_000_000)
    factor.add_argument("--timeout-ms", type=int, default=600_000)
    factor.add_argument("--no-baseline", action="store_true")
    factor.add_argument("--workers", type=int, default=1,
                        help="parallel arm processes for --all (1-32)")
    factor.add_argument("--router", default=None,
                        help="contribution study report: order --all attempts by the learned router")
    gpu_tune = sub.add_parser("gpu-tune", help="Measure GPU/torch matmul strategies (eager, TF32, bf16, torch.compile) and write an honest speedup receipt")
    gpu_tune.add_argument("--suite", choices=("small", "medium"), default="small")
    gpu_tune.add_argument("--repeats", type=int, default=3)
    gpu_tune.add_argument("--max-util", type=float, default=25.0, help="abort when GPU utilization exceeds this (percent); use 100 for a contended diagnostic")
    gpu_tune.add_argument("--wait-idle", type=float, default=120.0, help="wait up to this many seconds for an idle GPU before abstaining")
    coding = sub.add_parser("coding-bench", help="Coding benchmark: fixed tasks with executable tests (selftest/check/status)")
    coding.add_argument("cb_op", choices=("selftest", "check", "status"))
    coding.add_argument("--task", default=None)
    coding.add_argument("--solution", type=Path, default=None)
    self_imp = sub.add_parser("self-improve", help="Recursive self-improvement cycle: meta-policy adaptation + preserved explore/branch modes per domain")
    self_imp.add_argument("self_op", choices=("status", "cycle"))
    gpu_auto = sub.add_parser("gpu-autotune", help="Autonomous sandboxed GPU/torch config search (bandit, correctness-gated, advisory plan only)")
    gpu_auto.add_argument("--budget-s", type=float, default=120.0)
    gpu_auto.add_argument("--max-util", type=float, default=25.0)
    gpu_auto.add_argument("--wait-idle", type=float, default=300.0)
    gpu_auto.add_argument("--repeats", type=int, default=3)
    mersenne = sub.add_parser("mersenne", help="Native exact HELIX IBDWT Lucas-Lehmer proof for M_p = 2^p - 1")
    mersenne.add_argument("--exponent", type=int, required=True)
    frontier = sub.add_parser("frontier", help="Optional external frontier math engines (242-discriminant Weber ECPP, Mersenne LL, Rust SIQS)")
    frontier.add_argument("frontier_op", choices=("status", "prove", "mersenne", "mersenne_gpu", "factor", "spsc_factor", "mersenne_watched"))
    frontier.add_argument("--n", default=None, help="integer for prove/factor")
    frontier.add_argument("--exponent", type=int, default=None, help="Mersenne exponent for mersenne")
    frontier.add_argument("--budget-s", type=float, default=30.0, help="bounded time budget (1..1800 s)")
    frontier.add_argument("--threads", type=int, default=None, help="SPSC worker threads (1..64)")
    frontier.add_argument("--no-gpu", action="store_true",
                          help="disable provider GPU acceleration for spsc_factor")
    contribution = sub.add_parser("contribution",
                                  help="Measure when each factor strategy wins and save routing priors")
    contribution.add_argument("--output", default=None, help="write the full study report JSON here")
    contribution.add_argument("--cases", type=int, default=32)
    contribution.add_argument("--seed", type=int, default=0)
    contribution.add_argument("--max-evaluations", type=int, default=4_000_000)
    contribution.add_argument("--timeout-ms", type=int, default=60_000)
    contribution.add_argument("--workers", type=int, default=1,
                              help="parallel case workers (1-32)")
    omni = sub.add_parser("omni",
                           help="The single coherent learner harness: every layer, one brain")
    omni.add_argument("file", type=Path)
    omni.add_argument("--cases", type=int, default=28)
    omni.add_argument("--max-evaluations", type=int, default=4_000_000)
    omni.add_argument("--timeout-ms", type=int, default=60_000)
    omni.add_argument("--workers", type=int, default=1)
    omni.add_argument("--episodes", type=int, default=1)
    omni.add_argument("--generations", type=int, default=3)
    omni.add_argument("--max-nodes", type=int, default=16)
    omni.add_argument("--allow-model-weight-writes", action="store_true",
                      help="let the served model propose learned-weight changes through the verified gate")
    bench = sub.add_parser("bench",
                            help="Benchmark the service API: latency percentiles and throughput, local or remote")
    bench.add_argument("--url", default="http://127.0.0.1:8092",
                        help="harness base URL (any host running the service)")
    bench.add_argument("--token", default="", help="session token (embedded in the served UI)")
    bench.add_argument("--requests", type=int, default=60)
    bench.add_argument("--concurrency", type=int, default=1)
    bench.add_argument("--jobs", default="health,status,factor,sat,tower")
    export = sub.add_parser("export-dataset",
                             help="Export verified learning records as fine-tuning-ready JSONL")
    combo = sub.add_parser("combo",
                            help="Giant combo learner: constants + contributions + organism episodes + weight rebalancing")
    combo.add_argument("file", type=Path)
    combo.add_argument("--cases", type=int, default=28)
    combo.add_argument("--max-evaluations", type=int, default=4_000_000)
    combo.add_argument("--timeout-ms", type=int, default=60_000)
    combo.add_argument("--workers", type=int, default=1)
    combo.add_argument("--episodes", type=int, default=1)
    combo.add_argument("--generations", type=int, default=3)
    combo.add_argument("--max-nodes", type=int, default=16)
    learn = sub.add_parser("learn",
                           help="Re-measure constants and strategy contributions, refresh both reports")
    learn.add_argument("--cases", type=int, default=28)
    learn.add_argument("--max-evaluations", type=int, default=4_000_000)
    learn.add_argument("--timeout-ms", type=int, default=60_000)
    learn.add_argument("--workers", type=int, default=1,
                        help="parallel case workers for the contribution study (1-32)")
    campaign = sub.add_parser("campaign",
                              help="Advance a sealed resumable classical attack chunk by chunk")
    campaign.add_argument("n", type=int)
    campaign.add_argument("--arm", required=True, choices=["pminus1", "rho"])
    campaign.add_argument("--state", required=True, help="campaign state JSON path (created if absent)")
    campaign.add_argument("--chunks", type=int, default=1)
    campaign.add_argument("--budget", type=int, default=1_000_000)
    campaign.add_argument("--timeout-ms", type=int, default=30_000)
    campaign.add_argument("--b1", type=int, default=1 << 22)
    campaign.add_argument("--b2", type=int, default=1 << 24)
    nfs = sub.add_parser('nfs', help='Run the small-scale GNFS scaffold pipeline (honest demo)')
    nfs.add_argument('n', type=int)
    nfs.add_argument('--degree', type=int, default=3)
    nfs.add_argument('--rational-limit', type=int, default=200)
    nfs.add_argument('--algebraic-limit', type=int, default=500)
    nfs.add_argument('--a-bound', type=int, default=24000)
    nfs.add_argument('--b-bound', type=int, default=1000)
    solve = sub.add_parser("solve", help="Ask local Qwen for one typed math job")
    solve.add_argument("prompt")
    solve.add_argument("--explore", action="store_true")
    auto = sub.add_parser("auto", help="Let Qwen deploy a useful checked arm or answer normally")
    auto.add_argument("prompt")
    auto.add_argument("--explore", action="store_true")
    auto.add_argument("--no-memory", action="store_true")
    organism = sub.add_parser("organism", help="Run bounded heritable recipes and reconsolidate verified results")
    organism.add_argument("file", type=Path)
    organism.add_argument("--generations", type=int, default=3)
    organism.add_argument("--branching", type=int, default=2)
    organism.add_argument("--max-nodes", type=int, default=16)
    organism.add_argument("--seed", type=int, default=0)
    organism.add_argument("--timeout-ms", type=int, default=5000)
    organism.add_argument("--resume", action="store_true")
    organism.add_argument("--workers", type=int, default=1, help="parallel node evaluation, 1 through 32")
    organism.add_argument("--priors", default=None,
                          help="contribution study report: prefer each bucket's winner for unseen strategies")
    organism.add_argument("--episode-priors", action="store_true",
                          help="record verified wins per bucket and prefer them in later episodes")
    sweep = sub.add_parser("sweep", help="Run several independent organism episodes with distinct seeds on one shared learner")
    sweep.add_argument("file", type=Path)
    sweep.add_argument("--seeds", type=int, default=4)
    sweep.add_argument("--swarm-workers", type=int, default=1,
                        help="run seeds concurrently in separate processes, 1 through 32")
    sweep.add_argument("--generations", type=int, default=3)
    sweep.add_argument("--branching", type=int, default=2)
    sweep.add_argument("--max-nodes", type=int, default=16)
    sweep.add_argument("--timeout-ms", type=int, default=30_000)
    sweep.add_argument("--workers", type=int, default=1, help="parallel node evaluation inside each episode")
    remember = sub.add_parser("remember", help="Save an explicit personal note")
    remember.add_argument("text")
    recall = sub.add_parser("recall", help="Search local vector memory")
    recall.add_argument("query")
    forget = sub.add_parser("forget", help="Remove a memory by its returned identifier")
    forget.add_argument("id")
    evaluate = sub.add_parser("test-all", help="Run the full validation protocol and write an honest report")
    evaluate.add_argument("--output", type=Path, default=Path("runs/evaluation"))
    evaluate.add_argument("--offline", action="store_true")
    evaluate.add_argument("--probe", type=Path)
    evaluate.add_argument("--adapter-id", type=int)
    evaluate.add_argument("--decoding-mode", default="unverified-current")
    sub.add_parser("status")
    sub.add_parser("rollback")
    sub.add_parser("demo", help="Offline verified strategy-learning demonstration")
    sub.add_parser("preflight", help="Read model health and available capabilities")
    server = sub.add_parser("serve", help="Start optional local UI on a separate port")
    server.add_argument("--port", type=int, default=8092)
    server.add_argument("--host", default="127.0.0.1",
                        help="bind address: 127.0.0.1 (default) or 0.0.0.0 for remote access")
    server.add_argument("--token", default=None,
                        help="pre-shared session token for remote use; also read from HELIX_UI_TOKEN")
    server.add_argument("--allow-model-weight-writes", action="store_true",
                        help="let model-proposed learned-weight changes through the "
                             "decision-invariant verified gate (off by default)")
    wallet = sub.add_parser("wallet",
                            help="Operator wallet: status, pending, balance, request, approve "
                                 "(OFF unless HELIX_WALLET_ENABLED=on; testnet by default)")
    wallet_sub = wallet.add_subparsers(dest="wallet_op", required=True)
    wallet_sub.add_parser("status", help="Enabled/network/address; never touches the network")
    wallet_sub.add_parser("pending", help="Spend requests awaiting approval, read-only")
    wallet_sub.add_parser("balance", help="Confirmed balance from the Blockstream API (network call)")
    wallet_request = wallet_sub.add_parser("request", help="Queue a spend inside the dust/cap bounds")
    wallet_request.add_argument("to", help="native segwit destination (bc1.../tb1...)")
    wallet_request.add_argument("satoshis", type=int, help="integer satoshis, dust <= amount <= cap")
    wallet_request.add_argument("memo", nargs="?", default="", help="optional memo, at most 200 characters")
    wallet_approve = wallet_sub.add_parser("approve",
                                           help="Sign one pending request; ask mode only returns signed_hex")
    wallet_approve.add_argument("request_id")
    inspect = sub.add_parser("router-inspect", help="Inspect source GGUF router shapes without loading weights")
    inspect.add_argument("models", nargs="+", type=Path)
    inspect.add_argument("--layer", type=int, default=0)
    stage = sub.add_parser("router-stage", help="Create a bounded isolated router candidate; never activates it")
    stage.add_argument("models", nargs="+", type=Path)
    stage.add_argument("--output", type=Path, default=Path("candidates"))
    stage.add_argument("--layer", type=int, default=0)
    stage.add_argument("--seed", type=int, default=0)
    stage.add_argument("--step-norm", type=float, default=0.01)
    check = sub.add_parser("router-check", help="Verify candidate bytes and bounded tensor content")
    check.add_argument("manifest", type=Path)
    settings = sub.add_parser("settings",
                              help="Inspect and toggle runtime feature switches "
                                   "(list, set, reset, toggle)")
    settings_sub = settings.add_subparsers(dest="settings_op", required=True)
    settings_sub.add_parser("list",
                            help="Every registered switch with its effective value and source")
    settings_set = settings_sub.add_parser("set",
                                           help="Persist a validated override in <state>/settings.json")
    settings_set.add_argument("name", help="settings key, e.g. company_mode")
    settings_set.add_argument("value", help="on/off, a number, or text (coerced by kind)")
    settings_reset = settings_sub.add_parser("reset",
                                             help="Remove one persisted override")
    settings_reset.add_argument("name")
    settings_toggle = settings_sub.add_parser("toggle",
                                              help="Flip one boolean setting's effective value")
    settings_toggle.add_argument("name")

    users = sub.add_parser("users",
                           help="Local accounts (state-scoped): add, list, passwd, delete")
    users_sub = users.add_subparsers(dest="users_op", required=True)
    users_add = users_sub.add_parser("add", help="Create a local account")
    users_add.add_argument("name")
    users_add.add_argument("--role", choices=["operator", "member"], default="member")
    users_add.add_argument("--password-stdin", action="store_true",
                           help="Read the password from stdin (automation; otherwise prompt)")
    users_sub.add_parser("list", help="List accounts (never passwords or hashes)")
    users_passwd = users_sub.add_parser("passwd", help="Change an account password")
    users_passwd.add_argument("name")
    users_passwd.add_argument("--password-stdin", action="store_true")
    users_del = users_sub.add_parser("delete", help="Delete an account and its saved chats")
    users_del.add_argument("name")
    users_audit = users_sub.add_parser(
        "audit", help="Recent local login events (time, name, remote; never credentials)")
    users_audit.add_argument("--limit", type=int, default=20,
                             help="events to show, newest first (1-1024)")

    company = sub.add_parser("company",
                             help="Company-mode coordination: boss + distributed hierarchy")
    company_sub = company.add_subparsers(dest="company_op", required=True)
    company_sub.add_parser("status")
    company_sub.add_parser("tick")
    company_sub.add_parser("mode")
    company_mode = company_sub.add_parser("set-mode")
    company_mode.add_argument("mode", choices=["company", "flat"])
    company_conf = company_sub.add_parser("configure")
    company_conf.add_argument("--boss", default="helix")
    company_conf.add_argument("--tiers", type=int, default=2)
    company_conf.add_argument("--fanout", type=int, default=2)
    company_spawn = company_sub.add_parser("spawn")
    company_spawn.add_argument("--name")
    company_spawn.add_argument("--parent")
    company_spawn.add_argument("--tier", type=int)
    company_assign = company_sub.add_parser("assign")
    company_assign.add_argument("to")
    company_assign.add_argument("task")

    instances = sub.add_parser("instances",
                               help="Named raw (unlearned) instances: create and list")
    instances_sub = instances.add_subparsers(dest="instances_op", required=True)
    instances_create = instances_sub.add_parser("create")
    instances_create.add_argument("name", nargs="?",
                                  help="optional; a readable unique name is generated")
    instances_create.add_argument("--access-mode", choices=["ask", "full"], default="ask")
    instances_sub.add_parser("list")

    tool_policy = sub.add_parser("tool-policy",
                                 help="Learned tool-selection policy: summary, reset or a measured hint A/B")
    tool_policy_sub = tool_policy.add_subparsers(dest="tool_policy_op", required=True)
    tool_policy_sub.add_parser("summary")
    tool_policy_sub.add_parser("reset")
    tool_policy_ab = tool_policy_sub.add_parser(
        "ab", help="Measure the harness-loop hint ON vs OFF on the fixed prompt set")
    tool_policy_ab.add_argument("--dry-run", action="store_true",
                                help="plan and print the frozen seed without calling the model")
    tool_policy_ab.add_argument("--repeats", type=int, default=3,
                                help="repeats per prompt per arm (1-8)")

    autonomy = sub.add_parser("autonomy",
                              help="Full autonomy driver switches: status or set")
    autonomy_sub = autonomy.add_subparsers(dest="autonomy_op", required=True)
    autonomy_sub.add_parser("status")
    autonomy_set = autonomy_sub.add_parser("set")
    autonomy_set.add_argument("--enabled", choices=["on", "off"])
    autonomy_set.add_argument("--mode", choices=["full", "menu"])
    autonomy_set.add_argument("--cycles", type=int)
    autonomy_set.add_argument("--sleep", type=int)
    adapter = sub.add_parser("adapter",
                              help="LoRA adapter lifecycle: register a GGUF, evaluate behind the measured PromotionGate, record operator activation/rollback (never deploys)")
    adapter_sub = adapter.add_subparsers(dest="adapter_op", required=True)
    adapter_sub.add_parser("list", help="Registered adapter artifacts (bounded; never contacts the model)")
    adapter_sub.add_parser("status", help="Registry + latest evaluation gate + activation record")
    adapter_register = adapter_sub.add_parser("register",
                                              help="Register a converted llama.cpp LoRA GGUF (real file, sha256)")
    adapter_register.add_argument("--gguf", required=True)
    adapter_register.add_argument("--label", required=True)
    adapter_register.add_argument("--source", help="provenance: training output directory")
    adapter_register.add_argument("--base-model", help="provenance: base model directory")
    adapter_register.add_argument("--training-summary", type=Path,
                                  help="provenance: finetune summary JSON copied (bounded)")
    adapter_record = adapter_sub.add_parser("record-report",
                                            help="File one bounded evaluation report JSON against an artifact")
    adapter_record.add_argument("--artifact", required=True)
    adapter_record.add_argument("--file", type=Path, required=True)
    adapter_evaluate = adapter_sub.add_parser("evaluate",
                                              help="Run the paired baseline(0.0)/candidate evaluation, record the report; never deploys")
    adapter_evaluate.add_argument("--artifact", required=True)
    adapter_evaluate.add_argument("--base-url", default=argparse.SUPPRESS)
    adapter_evaluate.add_argument("--model", default=argparse.SUPPRESS)
    adapter_evaluate.add_argument("--experiment-label", default=None)
    adapter_evaluate.add_argument("--decoding-mode", default=None)
    adapter_evaluate.add_argument("--full-scale", action="store_true",
                                  help="Staged-activation scale band: candidates with abs <= 1.0 (baseline 0.0)")
    adapter_evaluate.add_argument("--scales", type=float, nargs="+", default=None,
                                  help="Explicit candidate scales; wins over the mode defaults")
    adapter_evaluate.add_argument("--repeats", type=int, default=3)
    adapter_evaluate.add_argument("--output", type=Path, default=None,
                                  help="also write the full report JSON here")
    adapter_activated = adapter_sub.add_parser("mark-activated",
                                               help="Record an operator-run activation (refuses without a candidate_for_staged_retest latest report)")
    adapter_activated.add_argument("--artifact", required=True)
    adapter_activated.add_argument("--record", type=Path, required=True)
    adapter_rolled = adapter_sub.add_parser("mark-rolledback",
                                            help="Record an operator-run rollback of the active artifact")
    adapter_rolled.add_argument("--artifact", required=True)
    adapter_rolled.add_argument("--record", type=Path, required=True)
    return parser


def wallet_command(state, op, to=None, satoshis=None, memo="", request_id=None):
    """The operator wallet's single CLI entry point. Returns the wallet's own
    honest dict (JSON-safe, never the WIF). Deliberately not reachable from the
    model loop: the operator CLI and the token-gated /api/wallet are the only
    surfaces, and approval stays an operator action."""
    from .wallet import Wallet
    wallet = Wallet(Path(state))
    if op == "status":
        return wallet.address()
    if op == "pending":
        return wallet.pending()
    if op == "balance":
        return wallet.balance()
    if op == "request":
        return wallet.request_spend(to, satoshis, memo)
    if op == "approve":
        return wallet.approve_spend(request_id)
    raise ValueError("wallet op must be status, pending, balance, request or approve")


def settings_command(state, op, name=None, value=None):
    """The operator settings CLI: list / set / reset / toggle. Returns the
    settings module's own honest dicts (JSON-safe; secrets stay redacted)."""
    from .settings import list_settings, reset, set as set_setting, toggle
    if op == "list":
        return list_settings(state)
    if op == "set":
        return set_setting(name, value, state, actor="operator")
    if op == "reset":
        return reset(name, state, actor="operator")
    if op == "toggle":
        return toggle(name, state, actor="operator")
    raise ValueError("settings op must be list, set, reset or toggle")


def users_command(state, op, name=None, role="member", password=None, limit=None):
    """Local account administration (operator CLI). Returns JSON-safe dicts;
    passwords are never echoed or stored in the result."""
    from . import users
    if op == "list":
        return {"users": users.list_users(state_dir=state)}
    if op == "add":
        if not password:
            raise ValueError("a password is required (prompt or --password-stdin)")
        if role == "operator":
            # Bootstrap path: create-or-keep the operator account (never
            # silently resets an existing password).
            return users.ensure_operator(name, password, state_dir=state)
        return users.create_user(name, password, role=role, state_dir=state,
                                 actor="operator")
    if op == "passwd":
        if not password:
            raise ValueError("a password is required (prompt or --password-stdin)")
        return users.change_password(name, password, state_dir=state, actor="operator")
    if op == "delete":
        return users.delete_user(name, state_dir=state, actor="operator")
    if op == "audit":
        return {"events": users.login_audit(state, limit=20 if limit is None else limit)}
    raise ValueError("users op must be list, add, passwd, delete or audit")


def company_command(state, op, *, mode=None, boss="helix", tiers=2, fanout=2,
                    name=None, parent=None, tier=None, to=None, task=None):
    from . import company
    if op == "status":
        return company.status(state)
    if op == "tick":
        return company.tick(state)
    if op == "mode":
        return {"mode": company.mode(state)}
    if op == "set-mode":
        return company.set_mode(state, mode, actor="operator")
    if op == "configure":
        return company.configure(state, boss=boss, tiers=tiers, fanout=fanout,
                                 actor="operator")
    if op == "spawn":
        return company.spawn_worker(state, name=name, parent=parent, tier=tier,
                                    actor="operator")
    if op == "assign":
        return company.assign(state, to=to, task=task, actor="operator")
    raise ValueError("company op must be status, tick, mode, set-mode, configure, "
                     "spawn or assign")


def instances_command(state, op, name=None, access_mode="ask"):
    from .instances import create_instance, list_instances
    if op == "list":
        return {"instances": list_instances()}
    if op == "create":
        return {"instance": create_instance(name, access_mode=access_mode,
                                            raw=True, created_by="operator"),
                "note": "a named raw (unlearned) instance; the name is optional"}
    raise ValueError("instances op must be create or list")


def tool_policy_command(state, op):
    from . import tool_policy
    if op == "summary":
        return tool_policy.summary(state)
    if op == "reset":
        if not hasattr(tool_policy, "reset"):
            raise ValueError("this build has no tool-policy reset")
        return tool_policy.reset(state)
    raise ValueError("tool-policy op must be summary, reset or ab")


def _load_tool_policy_ab():
    """Load scripts/tool_policy_ab.py from the checkout (cached), or an injected
    stub under TOOL_POLICY_AB_MODULE. A packaged install without scripts/ says so
    honestly instead of pretending the A/B exists."""
    import sys
    module = sys.modules.get(TOOL_POLICY_AB_MODULE)
    if module is not None:
        return module
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts" / "tool_policy_ab.py"
    if not path.is_file():
        raise ValueError("scripts/tool_policy_ab.py is not available in this install; "
                         "run the A/B from a repository checkout")
    spec = importlib.util.spec_from_file_location(TOOL_POLICY_AB_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[TOOL_POLICY_AB_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(TOOL_POLICY_AB_MODULE, None)
        raise
    return module


def tool_policy_ab_command(state, *, dry_run=False, repeats=None,
                           base_url=None, model=None):
    """The measured tool-policy hint ON/OFF A/B (bounded; one JSON-facing dict)."""
    module = _load_tool_policy_ab()
    return module.run(state,
                      dry_run=bool(dry_run),
                      repeats=3 if repeats is None else int(repeats),
                      base_url=base_url, model=model)


def autonomy_command(state, op, *, enabled=None, mode=None, cycles=None, sleep=None):
    from .settings import get, set as set_setting, summary
    if op == "status":
        return {"enabled": bool(get("autonomy_enabled", state)),
                "mode": str(get("autonomy_mode", state)),
                "cycles": int(get("autonomy_cycles", state)),
                "sleep": int(get("autonomy_sleep", state))}
    if op != "set":
        raise ValueError("autonomy op must be status or set")
    mapping = {"autonomy_enabled": enabled, "autonomy_mode": mode,
               "autonomy_cycles": cycles, "autonomy_sleep": sleep}
    changed = {name: set_setting(name, value, state, actor="operator")
               for name, value in mapping.items() if value is not None}
    if not changed:
        raise ValueError("set needs at least one of --enabled, --mode, --cycles, --sleep")
    return {"updated": changed, "settings": summary(state)["settings"] and None} if False else {"updated": changed}


def _read_operator_json(path, what, max_bytes=4_194_304):
    """Read one bounded, strict JSON object for an adapter CLI record file."""
    try:
        target = Path(path)
    except (TypeError, ValueError):
        raise ValueError(f"{what} path is invalid") from None
    try:
        if not target.is_file():
            raise ValueError(f"{what} file not found: {target}")
        if target.stat().st_size > max_bytes:
            raise ValueError(f"{what} file exceeds the bounded size")
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{what} file cannot be read: {exc}") from None

    def reject(value):
        raise ValueError("non-finite JSON numbers are not supported")

    try:
        payload = json.loads(raw, parse_constant=reject)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{what} is not valid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"{what} must be a JSON object")
    return payload


def _write_operator_json(path, payload):
    """Atomically write the operator-facing report copy (mkstemp + os.replace)."""
    import os
    import tempfile
    target = Path(path)
    try:
        encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"output is not JSON-safe: {exc}") from None
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="." + target.name + "-",
                                         suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError:
            pass


def adapter_command(state, op, *, gguf=None, label=None, source=None,
                    base_model=None, training_summary=None, artifact=None,
                    report_file=None, record_file=None, base_url=None,
                    model=None, experiment_label=None, decoding_mode=None,
                    full_scale=False, scales=None, repeats=3, output_path=None,
                    client=None, clock=None):
    """Operator adapter lifecycle. Returns (json_result, exit_code).

    Evaluation and registration never deploy or change global adapter
    settings; activation/rollback only *record* an operator-run restart after
    its stored evidence is checked. Nothing here touches the model process.
    """
    from . import adapters
    if op == "list":
        data = adapters.list_artifacts(state)
        return {"ok": bool(data.get("ok", True)),
                "artifacts": data["artifacts"], "count": data["count"],
                "corrupt": data["corrupt"], "deployed": False}, 0
    if op == "status":
        return adapters.status(state), 0
    if op == "register":
        summary = None
        if training_summary is not None:
            summary = _read_operator_json(Path(training_summary),
                                          "training summary", max_bytes=262_144)
        entry = adapters.register_artifact(
            state, gguf, label, source_dir=source, base_model=base_model,
            training_summary=summary, created_by="operator")
        duplicate = bool(entry.pop("duplicate", False))
        return {"ok": True, "artifact": entry, "duplicate": duplicate}, 0
    if op == "record-report":
        report = _read_operator_json(report_file, "evaluation report")
        summary = adapters.record_report(state, artifact, report, kind="evaluation")
        return {"ok": True, "artifact_id": artifact,
                "report_path": str(Path(summary["path"]).resolve()),
                "report_id": summary["report_id"], "status": summary["status"],
                "deployed": False,
                "gate": {"promote": summary["gate"]["promote"]}}, 0
    if op == "evaluate":
        art = adapters.get_artifact(state, artifact)
        if art is None:
            raise ValueError(f"unknown adapter artifact {artifact!r}; register it first")
        if client is None:
            from .client import LocalClient
            base_url = base_url or "http://127.0.0.1:8091"
            client = LocalClient(base_url, model or "qwen4-35b-a3b")
        server_id = adapters.find_preloaded(client.request("/lora-adapters"), art)
        from .adapter_trial import evaluate_adapter
        timer = {} if clock is None else {"clock": clock}
        report = evaluate_adapter(
            client, adapter_id=server_id,
            experiment_label=experiment_label or "adapter-evaluation",
            decoding_mode=decoding_mode or "stock", scales=scales,
            repeats=repeats, allow_full_scale=full_scale, **timer)
        report["artifact"] = {"id": art["id"], "label": art["label"],
                              "gguf_path": art["gguf_path"],
                              "gguf_sha256": art["gguf_sha256"],
                              "size_bytes": art["size_bytes"],
                              "path_match": True}
        summary = adapters.record_report(state, art["id"], report)
        if output_path is not None:
            _write_operator_json(output_path, report)
        result = {"ok": True, "artifact_id": art["id"],
                  "report_path": str(Path(summary["path"]).resolve()),
                  "report_id": summary["report_id"],
                  "status": report["status"], "deployed": False,
                  "gate": {"promote": summary["gate"]["promote"]}}
        if output_path is not None:
            result["output"] = str(Path(output_path).resolve())
        return result, (2 if report["status"] == "blocked" else 0)
    if op in ("mark-activated", "mark-rolledback"):
        bundle = _read_operator_json(
            record_file,
            "activation record" if op == "mark-activated" else "rollback record")
        reported_artifact = bundle.get("artifact_id")
        if reported_artifact is not None and reported_artifact != artifact:
            raise ValueError("record file artifact_id does not match --artifact")
        bundle["artifact_id"] = artifact
        if op == "mark-activated":
            record = adapters.record_activation(state, bundle, actor="operator")
            return {"ok": True,
                    "activation": {"active_artifact": record["artifact_id"],
                                   "scale": record.get("scale"),
                                   "at": record["at"], "record": record}}, 0
        record = adapters.record_rollback(state, bundle, actor="operator")
        return {"ok": True,
                "activation": {"active_artifact": record.get("restored_artifact"),
                               "at": record["at"],
                               "report_id": record.get("report_id"),
                               "record": record}}, 0
    raise ValueError("adapter op must be list, status, register, record-report, "
                     "evaluate, mark-activated or mark-rolledback")


def _read_password(stdin_flag):
    """Password input for the CLI: stdin in automation, hidden prompt otherwise."""
    import sys
    if stdin_flag:
        return sys.stdin.readline().rstrip("\n")
    import getpass
    return getpass.getpass("password: ")


def _apply_settings_to_environment(state):
    """Best-effort: persisted settings overrides reach this process's env.

    Never raises - a corrupt or missing settings file must not break a
    command. Code that read its environment at import time still needs a
    restart to see a changed value (documented in docs/SETTINGS.md)."""
    try:
        from .settings import apply_to_environ
        apply_to_environ(state)
    except Exception:  # noqa: BLE001 - startup must survive a bad settings file
        return


def main():
    args = build_parser().parse_args()
    _apply_settings_to_environment(args.state)
    if args.command == "adapter":
        import sys
        try:
            result, code = adapter_command(
                args.state, args.adapter_op,
                gguf=getattr(args, "gguf", None),
                label=getattr(args, "label", None),
                source=getattr(args, "source", None),
                base_model=getattr(args, "base_model", None),
                training_summary=getattr(args, "training_summary", None),
                artifact=getattr(args, "artifact", None),
                report_file=getattr(args, "file", None),
                record_file=getattr(args, "record", None),
                base_url=getattr(args, "base_url", None),
                model=getattr(args, "model", None),
                experiment_label=getattr(args, "experiment_label", None),
                decoding_mode=getattr(args, "decoding_mode", None),
                full_scale=getattr(args, "full_scale", False),
                scales=getattr(args, "scales", None),
                repeats=getattr(args, "repeats", 3),
                output_path=getattr(args, "output", None))
        except (ValueError, OSError, TypeError) as exc:
            print(f"adapter {args.adapter_op}: {exc}", file=sys.stderr)
            output({"ok": False, "error": str(exc),
                    "command": "adapter " + str(args.adapter_op)})
            raise SystemExit(1) from None
        output(result)
        if code:
            raise SystemExit(code)
        return
    if args.command == "coding-bench":
        from .coding_bench import REFERENCE, RULES, TASKS, check_solution, selftest as coding_selftest
        if args.cb_op == "status":
            output({"rules": RULES, "tasks": [{"id": tid, "prompt": TASKS[tid]["prompt"]} for tid in TASKS]})
        elif args.cb_op == "selftest":
            output(coding_selftest(state_dir=Path(args.state)))
        else:
            if not args.task or args.solution is None:
                output({"error": "coding-bench check requires --task and --solution"})
                raise SystemExit(2)
            code = args.solution.read_text(encoding="utf-8")
            output(check_solution(args.task, code))
        return

    if args.command == "self-improve":
        from .self_improve import run_cycle, status as improve_status
        output(improve_status(Path(args.state)) if args.self_op == "status"
               else run_cycle(Path(args.state)))
        return

    if args.command == "gpu-autotune":
        from .gpu_autotune import run_autotune
        output(run_autotune(budget_s=args.budget_s, state_dir=Path(args.state),
                            max_util=args.max_util, wait_idle_s=args.wait_idle,
                            repeats=args.repeats))
        return

    if args.command == "gpu-tune":
        from .gpu_tuner import run_suite
        output(run_suite(suite=args.suite, repeats=args.repeats, state_dir=Path(args.state),
                         max_util=args.max_util, wait_idle_s=args.wait_idle))
        return

    if args.command == "mersenne":
        from .frontier_engines import _mersenne_safety_cap
        from .mersenne_ll import prove_mersenne
        try:
            cap = _mersenne_safety_cap()
            if args.exponent < 2:
                raise ValueError("exponent must be an exact integer >= 2")
            if args.exponent > cap:
                raise ValueError(f"exponent exceeds safety cap {cap}; set HELIX_FRONTIER_MAX_MERSENNE_EXPONENT to override")
            output(prove_mersenne(args.exponent))
        except ValueError as exc:
            output({"ok": False, "error": str(exc)})
            raise SystemExit(1) from None
        return

    if args.command == "frontier":
        from .frontier_engines import (
            FrontierUnavailable,
            factor as frontier_factor,
            factor_spsc as frontier_factor_spsc,
            mersenne_watched as frontier_mersenne_watched,
            frontier_status,
            mersenne_certificate as frontier_mersenne,
            mersenne_gpu as frontier_mersenne_gpu,
            prove_prime as frontier_prove,
        )
        try:
            op = args.frontier_op
            if op == "status":
                result = frontier_status()
            elif op == "prove":
                if args.n is None:
                    raise ValueError("frontier prove requires --n")
                result = frontier_prove(int(args.n), args.budget_s)
            elif op == "mersenne":
                if args.exponent is None:
                    raise ValueError("frontier mersenne requires --exponent")
                result = frontier_mersenne(args.exponent)
            elif op == "mersenne_gpu":
                if args.exponent is None:
                    raise ValueError("frontier mersenne_gpu requires --exponent")
                result = frontier_mersenne_gpu(args.exponent)
            elif op == "spsc_factor":
                if args.n is None:
                    raise ValueError("frontier spsc_factor requires --n")
                result = frontier_factor_spsc(int(args.n), args.budget_s, args.threads,
                                              use_gpu=not args.no_gpu)
            elif op == "mersenne_watched":
                if args.exponent is None:
                    raise ValueError("frontier mersenne_watched requires --exponent")
                result = frontier_mersenne_watched(args.exponent)
            else:
                if args.n is None:
                    raise ValueError("frontier factor requires --n")
                result = frontier_factor(int(args.n), args.budget_s)
        except (ValueError, FrontierUnavailable) as exc:
            output({"ok": False, "error": str(exc)})
            raise SystemExit(1) from None
        output(result)
        return

    if args.command == "settings":
        try:
            output(settings_command(args.state, args.settings_op,
                                    name=getattr(args, "name", None),
                                    value=getattr(args, "value", None)))
        except ValueError as exc:
            output({"error": str(exc)})
            raise SystemExit(1) from None
        return
    if args.command in ("users", "company", "instances", "tool-policy", "autonomy"):
        try:
            if args.command == "users":
                result = users_command(args.state, args.users_op,
                                       name=getattr(args, "name", None),
                                       role=getattr(args, "role", "member"),
                                       password=_read_password(
                                           getattr(args, "password_stdin", False))
                                       if getattr(args, "users_op", "") in ("add", "passwd")
                                       else None,
                                       limit=getattr(args, "limit", None))
            elif args.command == "company":
                result = company_command(
                    args.state, args.company_op,
                    mode=getattr(args, "mode", None),
                    boss=getattr(args, "boss", "helix"),
                    tiers=getattr(args, "tiers", 2),
                    fanout=getattr(args, "fanout", 2),
                    name=getattr(args, "name", None),
                    parent=getattr(args, "parent", None),
                    tier=getattr(args, "tier", None),
                    to=getattr(args, "to", None),
                    task=getattr(args, "task", None))
            elif args.command == "instances":
                result = instances_command(args.state, args.instances_op,
                                           name=getattr(args, "name", None),
                                           access_mode=getattr(args, "access_mode", "ask"))
            elif args.command == "tool-policy":
                if args.tool_policy_op == "ab":
                    result = tool_policy_ab_command(
                        args.state,
                        dry_run=getattr(args, "dry_run", False),
                        repeats=getattr(args, "repeats", None),
                        base_url=args.base_url, model=args.model)
                else:
                    result = tool_policy_command(args.state, args.tool_policy_op)
            else:
                result = autonomy_command(
                    args.state, args.autonomy_op,
                    enabled=getattr(args, "enabled", None),
                    mode=getattr(args, "mode", None),
                    cycles=getattr(args, "cycles", None),
                    sleep=getattr(args, "sleep", None))
            output(result)
            if (args.command == "tool-policy"
                    and args.tool_policy_op == "ab"
                    and isinstance(result, dict)):
                # Honest exit codes: the JSON status is authoritative.
                if result.get("status") == "blocked":
                    raise SystemExit(2)
                if result.get("status") == "failed":
                    raise SystemExit(1)
        except ValueError as exc:
            output({"error": str(exc)})
            raise SystemExit(1) from None
        return
    if args.command == "wallet":
        output(wallet_command(args.state, args.wallet_op,
                              to=getattr(args, "to", None),
                              satoshis=getattr(args, "satoshis", None),
                              memo=getattr(args, "memo", ""),
                              request_id=getattr(args, "request_id", None)))
        return
    if args.command in ("tune-batches", "batch-policy", "batch-rollback"):
        from .bottleneck_learning import BottleneckTuner
        tuner = BottleneckTuner(Path(args.state) / "bottlenecks")
        if args.command == "tune-batches":
            if any(path.stat().st_size > 1048576 for path in (args.training, args.validation)):
                parser.error("Each tuning input file must be at most 1 MiB")
            output(tuner.tune(json.loads(args.training.read_text(encoding="utf-8")),
                              json.loads(args.validation.read_text(encoding="utf-8")),
                              timeout_ms=args.timeout_ms))
        else:
            output(tuner.snapshot() if args.command == "batch-policy" else tuner.rollback())
        return
    if args.command == "geometry":
        from .geometry_engine import GeometryEngine
        output(GeometryEngine(Path(args.state) / "geometry").evaluate(
            args.n, moduli=args.moduli, rotation=args.rotation, projection=args.projection,
            run=args.run, learn=not args.no_learn, max_positions=args.max_positions,
            max_evaluations=args.max_evaluations, timeout_ms=args.timeout_ms))
        return
    if args.command == 'nfs':
        from .nfs_scaffold import nfs as run_nfs
        import time
        started = time.perf_counter()
        divisor = run_nfs(args.n, d=args.degree, rational_lim=args.rational_limit,
                          algebraic_lim=args.algebraic_limit, a_bound=args.a_bound,
                          b_bound=args.b_bound)
        output({'n': args.n, 'divisor': divisor,
                'elapsed_ms': (time.perf_counter() - started) * 1000,
                'scope': 'small-scale GNFS pipeline: polynomial selection, sieving, GF(2) kernel, Montgomery algebraic square root'})
        return
    if args.command == 'factor':
        from .arms import dispatch, strategies_for
        job = {"kind": "integer_factorization", "problem": {"n": args.n},
               "budget": {"max_evaluations": args.max_evaluations, "timeout_ms": args.timeout_ms},
               "verify": "independent_prime_product"}
        if args.all:
            if not 1 <= args.workers <= 32:
                parser.error("workers must be from 1 through 32")
            import time
            strategies = list(strategies_for("integer_factorization"))
            route = None
            if args.router:
                from .strategy_router import load_router, route_strategies
                strategies = route_strategies(args.n, load_router(args.router))
                route = strategies
            compare = not args.no_baseline
            receipts = None
            used_parallel = False
            wall = time.perf_counter()
            if args.workers > 1:
                import concurrent.futures
                from .arms import dispatch_for_pool, _RECEIPT_KEY
                from .organism import _pool_initializer
                try:
                    with concurrent.futures.ProcessPoolExecutor(
                            max_workers=min(args.workers, len(strategies)),
                            initializer=_pool_initializer, initargs=(_RECEIPT_KEY,)) as pool:
                        futures = [pool.submit(dispatch_for_pool, job, strategy, compare)
                                   for strategy in strategies]
                        receipts = [future.result() for future in futures]
                        used_parallel = True
                except (concurrent.futures.process.BrokenProcessPool, OSError,
                        RuntimeError, ValueError):
                    receipts = None  # confined runtime: identical serial fallback
            if receipts is None:
                receipts = [dispatch(job, strategy=strategy, compare_baseline=compare)
                            for strategy in strategies]
            rows = []
            for strategy, receipt in zip(strategies, receipts):
                cost = receipt.get("cost", {})
                rows.append({"strategy": strategy, "status": receipt["status"],
                             "candidate": receipt.get("candidate"),
                             "solver_evaluations": cost.get("evaluations"),
                             "probes": cost.get("pattern_probes", 0),
                             "elapsed_ms": cost.get("elapsed_ms"),
                             "errors": receipt["errors"]})
            output({"n": args.n, "wall_ms": (time.perf_counter() - wall) * 1000,
                    "workers_used": args.workers if used_parallel else 1,
                    "route": route, "runs": rows})
        else:
            output(dispatch(job, strategy=args.strategy, compare_baseline=not args.no_baseline))
        return
    if args.command == "contribution":
        from .contribution import run_study
        output(run_study(cases=args.cases, seed=args.seed,
                         max_evaluations=args.max_evaluations, timeout_ms=args.timeout_ms,
                         output=args.output, workers=args.workers))
        return
    if args.command == "bench":
        from .bench import bench
        if not args.token:
            parser.error("bench requires --token (read it from the served page)")
        output(bench(args.url, args.token, requests=args.requests,
                     concurrency=args.concurrency, jobs=args.jobs))
        return
    if args.command == "export-dataset":
        from .export_dataset import export_dataset
        output(export_dataset(Path(args.state)))
        return
    if args.command == "omni":
        if args.file.stat().st_size > 32768:
            parser.error("Job file exceeds 32 KiB")
        job = json.loads(args.file.read_text(encoding="utf-8"))
        from .omni import run_omni
        output(run_omni(Path(args.state), job, cases=args.cases, workers=args.workers,
                        episodes=args.episodes, generations=args.generations,
                        max_nodes=args.max_nodes, timeout_ms=args.timeout_ms,
                        max_evaluations=args.max_evaluations,
                        allow_model_weight_writes=args.allow_model_weight_writes))
        return
    if args.command == "combo":
        if args.file.stat().st_size > 32768:
            parser.error("Job file exceeds 32 KiB")
        from .combo import (fresh_combo, load_combo, merge_order, observe_bucket,
                            save_combo, update_weights)
        from .constants_study import run_constants_study
        from .chains import evolve_chains, save_chains
        from .contribution import bucket_key, detect_features, run_study
        from .organism import OrganismRunner, _load_episode_priors
        from .strategy_router import learn_router
        from .genome_learning import StrategyGeneMemory
        state_path = Path(args.state)
        state_path.mkdir(parents=True, exist_ok=True)
        combo_path = state_path / "combo-policy.json"
        combo_state = load_combo(str(combo_path)) if combo_path.is_file() else fresh_combo()
        constants = run_constants_study(output=str(state_path / "constants.json"))
        contribution = run_study(cases=args.cases, seed=0,
                                 max_evaluations=args.max_evaluations,
                                 timeout_ms=args.timeout_ms,
                                 output=str(state_path / "contribution.json"),
                                 workers=args.workers)
        table = learn_router(contribution["rows"])
        for bucket, order in table.items():
            combo_state["layers"]["study"][bucket] = order
        job = json.loads(args.file.read_text(encoding="utf-8"))
        bucket = bucket_key(detect_features(job["problem"]["n"]))
        # L5: evolve the best chain for this bucket (which methods, in
        # what order, with what budget split) and store its first stage
        # as the chain layer's prediction.
        evolved = evolve_chains(job, generations=2, population=6, seed=0,
                                max_evaluations=args.max_evaluations,
                                timeout_ms=args.timeout_ms)
        chain_selection = None
        chains_table = {}
        if evolved["champion"] is not None:
            best_chain = evolved["champion"]["chain"]
            chain_selection = {"strategy": best_chain[0][0]}
            combo_state["layers"]["chain"][bucket] = [best_chain[0][0]]
            chains_table[bucket] = {
                "chain": best_chain, "evaluations": evolved["champion"]["evaluations"],
                "generations": evolved["generations"]}
            save_chains(str(state_path / "chains.json"), chains_table)
        runner = OrganismRunner(state_path / "combo-organism",
                                gene_memory=StrategyGeneMemory(state_path / "learner"))
        episodes = []
        for episode_no in range(max(1, args.episodes)):
            episode_priors = _load_episode_priors(state_path / "combo-organism")
            merged_priors = {}
            for prior_bucket in table:
                merged_priors[prior_bucket] = merge_order(
                    table, episode_priors, {}, prior_bucket, combo_state["weights"],
                    chain_selection=chain_selection)
            report = runner.run(job, generations=args.generations, branching=2,
                                max_nodes=args.max_nodes, seed=episode_no,
                                timeout_ms=4 * args.timeout_ms, workers=1,
                                priors=merged_priors, record_episode_priors=True)
            winners = [node["strategy"] for node in report["nodes"]
                       if node.get("status") == "verified"]
            for winner in winners:
                combo_state = observe_bucket(combo_state, bucket, winner)
            episode_priors = _load_episode_priors(state_path / "combo-organism")
            counts = episode_priors.get(bucket, {})
            if counts:
                top = max(counts, key=lambda name: (counts[name], name))
                combo_state["layers"]["episode"][bucket] = [top]
            gene = report.get("gene_selection", {})
            if isinstance(gene.get("strategy"), str):
                combo_state["layers"]["gene"][bucket] = [gene["strategy"]]
            episodes.append({"episode": episode_no, "status": report["status"],
                             "verified_winners": sorted(set(winners)),
                             "nodes": len(report["nodes"])})
        combo_state["weights"] = update_weights(combo_state["weights"], combo_state["hits"])
        save_combo(str(combo_path), combo_state)
        output({"combo": combo_state, "episodes": episodes,
                "next": "the merged policy now prefers what every layer has verified winning"})
        return
    if args.command == "learn":
        from .constants_study import run_constants_study
        from .contribution import run_study
        state_path = Path(args.state)
        state_path.mkdir(parents=True, exist_ok=True)
        constants = run_constants_study(output=str(state_path / "constants.json"))
        contribution = run_study(cases=args.cases, seed=0,
                                 max_evaluations=args.max_evaluations,
                                 timeout_ms=args.timeout_ms,
                                 output=str(state_path / "contribution.json"),
                                 workers=args.workers)
        top = sorted(((value["wins"], name) for name, value in
                      contribution["contribution"].items()), reverse=True)
        output({"constants": {name: {"default": entry["default"],
                                     "measured_best": entry["measured_best"]}
                              for name, entry in constants["constants"].items()},
                "contribution": {"cases": contribution["study"]["cases"],
                                  "elapsed_ms": contribution["study"]["elapsed_ms"],
                                  "top_wins": top[:6]},
                "next": "organism --priors <state>/contribution.json and factor --all --router <state>/contribution.json consume this report"})
        return
    if args.command == "campaign":
        import time
        from .campaign import (advance, load_campaign, save_campaign, start_campaign)
        state_path = Path(args.state)
        if state_path.exists():
            state = load_campaign(str(state_path))
            if state["n"] != args.n:
                parser.error("state holds a different n; use a fresh --state path")
        else:
            state = start_campaign(args.n, args.arm, b1_target=args.b1, b2_target=args.b2)
        chunk_reports = []
        divisor = None
        for _ in range(max(1, args.chunks)):
            started = time.perf_counter()
            result = advance(state, args.budget, time.perf_counter() + args.timeout_ms / 1000)
            state = result["state"]
            chunk_reports.append({"evaluations": result["evaluations"],
                                  "operations": result["operations"],
                                  "exhausted": result["exhausted"],
                                  "phase": state["phase"],
                                  "elapsed_ms": (time.perf_counter() - started) * 1000})
            if result["divisor"]:
                divisor = result["divisor"]
                break
            if state["phase"] == "done":
                break
        save_campaign(str(state_path), state)
        output({"n": state["n"], "arm": state["arm"], "phase": state["phase"],
                "divisor": divisor, "evaluations_total": state["evaluations_total"],
                "operations_total": state["operations"],
                "chunks": chunk_reports, "state_path": str(state_path.resolve())})
        return
    if args.command == "test-all":
        from .evaluation import run_all
        report = run_all(args.output, live=not args.offline, base_url=args.base_url,
                       model=args.model, probe_path=args.probe, adapter_id=args.adapter_id,
                       decoding_mode=args.decoding_mode)
        output(report)
        if report["status"] == "failed":
            raise SystemExit(1)
        return
    if args.command.startswith("router-"):
        from .router import inspect_base, stage_router_candidate, validate_candidate
        if args.command == "router-inspect":
            output(inspect_base(args.models, layer=args.layer))
        elif args.command == "router-stage":
            output(stage_router_candidate(args.models, args.output, layer=args.layer,
                                          seed=args.seed, step_norm=args.step_norm))
        else:
            output(validate_candidate(args.manifest))
        return
    if args.command == "preflight":
        from .benchmark import preflight
        output(preflight(args.base_url))
        return
    if args.command == "serve":
        from .service import serve
        serve(args.state, port=args.port, base_url=args.base_url, model=args.model,
              host=args.host, token=args.token or os.environ.get("HELIX_UI_TOKEN") or None,
              allow_model_weight_writes=getattr(args, "allow_model_weight_writes", False))
        return
    if args.command == "demo":
        from .demo import run_demo
        output(run_demo(Path(args.state)))
        return
    from .client import LocalClient
    from .workflow import Workflow
    work = Workflow(args.state, LocalClient(args.base_url, args.model))
    if args.command == "status":
        output(work.learner.snapshot())
    elif args.command == "rollback":
        output(work.learner.rollback())
    elif args.command == "job":
        if args.file.stat().st_size > 32768:
            parser.error("Job file exceeds 32 KiB")
        output(work.run_job(json.loads(args.file.read_text(encoding="utf-8")),
                            strategy=args.strategy, explore=args.explore, learn=not args.no_learn))
    elif args.command == "batch":
        if args.file.stat().st_size > 1048576:
            parser.error("Batch file exceeds 1 MiB")
        jobs = json.loads(args.file.read_text(encoding="utf-8"))
        if args.batch_size == "auto":
            from .bottleneck_learning import BottleneckTuner
            output(BottleneckTuner(Path(args.state) / "bottlenecks").run_batch(work, jobs, phase=args.phase))
        else:
            try:
                size = int(args.batch_size)
            except ValueError:
                parser.error("Batch size must be auto or an integer from 1 through 32")
            output(work.run_batch(jobs, phase=args.phase, batch_size=size))
    elif args.command == "solve":
        output(work.run_prompt(args.prompt, explore=args.explore))
    elif args.command == "auto":
        output(work.run_auto(args.prompt, explore=args.explore, use_memory=not args.no_memory))
    elif args.command == "remember":
        output(work.memory.remember(args.text))
    elif args.command == "recall":
        output(work.memory.search(args.query))
    elif args.command == "forget":
        output({"forgotten": work.memory.forget(args.id)})
    elif args.command == "sweep":
        if args.file.stat().st_size > 32768:
            parser.error("Job file exceeds 32 KiB")
        if not 1 <= args.seeds <= 512:
            parser.error("seeds must be from 1 through 512")
        if not 1 <= args.swarm_workers <= 32:
            parser.error("swarm-workers must be from 1 through 32")
        from .organism import OrganismRunner
        from .genome_learning import StrategyGeneMemory
        job = json.loads(args.file.read_text(encoding="utf-8"))
        if args.swarm_workers > 1 and args.seeds > 1:
            import concurrent.futures
            from .organism import sweep_episode
            tasks = [(str(Path(args.state)), job, seed, args.generations,
                      args.branching, args.max_nodes, args.timeout_ms, args.workers)
                     for seed in range(args.seeds)]
            with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(args.swarm_workers, args.seeds)) as pool:
                episodes = list(pool.map(sweep_episode, tasks))
            output({"swarm": {"seeds": args.seeds, "swarm_workers": args.swarm_workers,
                               "shared_learner": "state/learner",
                               "memory_recording": "disabled_in_parallel_seeds",
                               "episodes": sorted(episodes, key=lambda e: e["seed"])}})
        else:
            runner = OrganismRunner(Path(args.state) / "organism", memory=work.memory,
                                    gene_memory=StrategyGeneMemory(Path(args.state) / "learner"))
            episodes = [runner.run(job, generations=args.generations, branching=args.branching,
                                   max_nodes=args.max_nodes, seed=seed, timeout_ms=args.timeout_ms,
                                   workers=args.workers)
                        for seed in range(args.seeds)]
            output({"swarm": {"seeds": args.seeds, "shared_learner": "state/" + "learner",
                               "episodes": [{"seed": e["config"]["seed"], "status": e["status"],
                                             "nodes": len(e["nodes"]), "run_id": e["run_id"],
                                             "champion_strategy": (e["champion"] or {}).get("strategy"),
                                             "champion_candidate": e["champion_candidate"],
                                             "dispatch_calls": e["cost"]["dispatch_calls"]}
                                            for e in episodes]}})
    elif args.command == "organism":
        if args.file.stat().st_size > 32768:
            parser.error("Job file exceeds 32 KiB")
        from .organism import OrganismRunner
        from .genome_learning import StrategyGeneMemory
        priors = None
        if args.priors:
            from .contribution import load_priors
            priors = load_priors(args.priors)
        output(OrganismRunner(Path(args.state) / "organism", memory=work.memory,
                             gene_memory=StrategyGeneMemory(Path(args.state) / "learner")).run(
            json.loads(args.file.read_text(encoding="utf-8")), generations=args.generations,
            branching=args.branching, max_nodes=args.max_nodes, seed=args.seed,
            timeout_ms=args.timeout_ms, resume=args.resume, workers=args.workers,
            priors=priors, record_episode_priors=args.episode_priors))


if __name__ == "__main__":
    main()
