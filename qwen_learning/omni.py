"""The omni learner harness: one command runs the whole brain.

Layers stitched into a single coherent loop: measured constants (L1),
measured strategy contributions (L2), organism episode wins (L3), the
gene policy (L4), evolved chains (L5), the meta weight rebalance, and an
int8-quantized copy of the four combo weights (decision-invariance gated,
report-only). The model hook only records whether model weight writes are
enabled - run_omni itself never proposes a weight change.

The consumed artifact is combo-policy.json (read by the next omni/combo
run and by /brain; it orders exploration inside omni/combo runs only,
never ordinary dispatch). brain.json is an aggregate report of the run and
the .int8.json sibling is a quantized report copy; nothing loads either to
make a dispatch or weight decision.
"""
from __future__ import annotations

import json
from pathlib import Path

import random

from .chains import evolve_chains, save_chains
from .combo import (fresh_combo, load_combo, merge_order, observe_bucket,
                    save_combo, update_weights)
from .constants_study import run_constants_study
from .contribution import bucket_key, detect_features, run_study
from .organism import OrganismRunner, _load_episode_priors
from .quantize import write_quantized_combo
from .strategy_router import learn_router

VERSION = "omni-brain-v1"


def run_omni(state_path: Path, job: dict, *, cases: int = 28, workers: int = 1,
             episodes: int = 1, generations: int = 3, max_nodes: int = 16,
             timeout_ms: int = 60_000, max_evaluations: int = 4_000_000,
             allow_model_weight_writes: bool = False,
             gene_memory=None) -> dict:
    """The single coherent learner: every layer, one invocation."""
    from .genome_learning import StrategyGeneMemory
    state_path.mkdir(parents=True, exist_ok=True)
    combo_path = state_path / "combo-policy.json"
    combo_state = load_combo(str(combo_path)) if combo_path.is_file() else fresh_combo()
    constants = run_constants_study(output=str(state_path / "constants.json"))
    contribution = run_study(cases=cases, seed=0,
                             max_evaluations=max_evaluations,
                             timeout_ms=timeout_ms,
                             output=str(state_path / "contribution.json"),
                             workers=workers)
    rows = contribution["rows"]
    # Cross-validation gate: learn the router on 80% of the rows and adopt
    # it only when the held-out 20% is no worse than no learning at all.
    rng = random.Random(20261205)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    holdout = set(indices[: max(1, len(indices) // 5)])
    train_rows = [row for i, row in enumerate(rows) if i not in holdout]
    table = learn_router(train_rows)
    learned_wins, default_wins = 0, 0
    for i in sorted(holdout):
        row = rows[i]
        learned_top = table.get(row["bucket"], [None])[0]
        learned_wins += 1 if learned_top == row["winner"] else 0
        default_wins += 1 if row["winner"] == "odd_trial" else 0
    cv_report = {"holdout_size": len(holdout),
                 "learned_holdout_wins": learned_wins,
                 "default_holdout_wins": default_wins,
                 "adopted": learned_wins >= default_wins}
    if not cv_report["adopted"]:
        table = {}
    for bucket, order in table.items():
        combo_state["layers"]["study"][bucket] = order
    bucket = bucket_key(detect_features(job["problem"]["n"]))
    evolved = evolve_chains(job, generations=2, population=6, seed=0,
                            max_evaluations=max_evaluations,
                            timeout_ms=timeout_ms)
    chain_selection = None
    chains_table = {}
    if evolved["champion"] is not None:
        best_chain = evolved["champion"]["chain"]
        chain_selection = {"strategy": best_chain[0][0]}
        combo_state["layers"]["chain"][bucket] = [best_chain[0][0]]
        chains_table[bucket] = {"chain": best_chain,
                                "evaluations": evolved["champion"]["evaluations"],
                                "generations": evolved["generations"]}
        save_chains(str(state_path / "chains.json"), chains_table)
    if gene_memory is None:
        gene_memory = StrategyGeneMemory(state_path / "learner")
    runner = OrganismRunner(state_path / "omni-organism", gene_memory=gene_memory)
    episode_reports = []
    for episode_no in range(max(1, episodes)):
        episode_priors = _load_episode_priors(state_path / "omni-organism")
        merged_priors = {}
        for prior_bucket in table:
            merged_priors[prior_bucket] = merge_order(
                table, episode_priors, {}, prior_bucket, combo_state["weights"],
                chain_selection=chain_selection)
        report = runner.run(job, generations=generations, branching=2,
                            max_nodes=max_nodes, seed=episode_no,
                            timeout_ms=4 * timeout_ms, workers=1,
                            priors=merged_priors or None,
                            record_episode_priors=True)
        winners = [node["strategy"] for node in report["nodes"]
                   if node.get("status") == "verified"]
        for winner in winners:
            combo_state = observe_bucket(combo_state, bucket, winner)
        episode_priors = _load_episode_priors(state_path / "omni-organism")
        counts = episode_priors.get(bucket, {})
        if counts:
            top = max(counts, key=lambda name: (counts[name], name))
            combo_state["layers"]["episode"][bucket] = [top]
        gene = report.get("gene_selection", {})
        if isinstance(gene.get("strategy"), str):
            combo_state["layers"]["gene"][bucket] = [gene["strategy"]]
        episode_reports.append({"episode": episode_no, "status": report["status"],
                                "verified_winners": sorted(set(winners)),
                                "nodes": len(report["nodes"])})
    combo_state["weights"] = update_weights(combo_state["weights"], combo_state["hits"])
    save_combo(str(combo_path), combo_state)
    try:
        from .ecpp import DISCRIMINANT_ORDER
        ecpp_order = list(DISCRIMINANT_ORDER)
    except ImportError:
        ecpp_order = []
    brain = {"version": VERSION, "combo": combo_state,
             "chain_champions": chains_table,
             "cross_validation": cv_report,
             "ecpp_discriminant_order": ecpp_order,
             "constants": {name: entry["measured_best"]
                           for name, entry in constants["constants"].items()},
             "model_hook": {
                 "pattern_fit": "the served model may propose numeric patterns for this job",
                 "weight_writes": "enabled" if allow_model_weight_writes else "disabled",
                 "gate": "proposals pass through the verified weight gate only"}}
    (state_path / "brain.json").write_text(json.dumps(brain, indent=2,
                                                       sort_keys=True),
                                            encoding="utf-8")
    try:
        from .audit import append_audit
        append_audit(state_path, "brain_policy_written",
                     {"constants": len(brain.get("constants", {})),
                      "weight_writes": brain.get("model_hook", {}).get("weight_writes")})
    except ImportError:
        pass  # the audit trail is optional for the brain writer
    quant_report = write_quantized_combo(str(combo_path), combo_state)
    return {"brain": brain, "episodes": episode_reports,
            "quantization": quant_report,
            "next": "report artifacts written (brain.json, combo-policy.json, "
                    "combo-policy.json.int8.json); the consumed policy is combo-policy.json"},

