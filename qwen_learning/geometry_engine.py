"""Connect exact geometric views to bounded residue experiments and integer learning.

Rendering, search, selection and persistence have separate measured scopes. A
rotation transports labels; it never authorizes deleting an arithmetic candidate.
Policies are isolated by experiment version and work contract. Their weights do
not modify the underlying language model.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

from .geometry import geometry_snapshot
from .residue_factor import VERSION, WorkBudget, build_mask, fixed_views, run_experiment
from .residue_learning import ResiduePolicy


def _bounded(value, lower, upper, name):
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        bound = f" in [{lower}, {upper}]" if upper is not None else f" >= {lower}"
        raise ValueError(f"{name} must be an integer{bound}")
    return value


class GeometryEngine:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)

    def evaluate(self, n, *, moduli=(8, 16, 24), rotation=0,
                 projection="diagonal", run=False, max_positions=128,
                 max_evaluations=100000, timeout_ms=1000, learn=True):
        started = time.perf_counter()
        _bounded(n, 2, None, "n")
        _bounded(max_positions, 1, 4096, "max_positions")
        _bounded(max_evaluations, 1, 4_000_000, "max_evaluations")
        _bounded(timeout_ms, 1, 600_000, "timeout_ms")
        if type(run) is not bool or type(learn) is not bool:
            raise ValueError("run and learn must be boolean")
        geometry = geometry_snapshot(n, moduli, rotation, projection)
        preview_started = time.perf_counter()
        preview_budget = WorkBudget(100000, preview_started + 1)
        mask = build_mask(n, moduli, preview_budget, use_cache=False)
        start = math.isqrt(n)
        start += start * start < n
        shared = 0
        for index in range(max_positions):
            preview_budget.tick("window_mask_test")
            if mask.permits(start + index):
                shared |= 1 << index
        cost = preview_budget.cost()
        cost["sensor_evaluations"] = cost["work"].get("input_residue_sensor", 0)
        cost["scope"] = "uncached diagnostic mask construction and finite window expansion; not solver work"
        preview = {
            "domain": "Fermat center a: a*a-n must be an exact square",
            "moduli": list(mask.moduli), "start": start,
            "candidate_count": max_positions, "survivor_count": shared.bit_count(),
            "shared_mask_hex": hex(shared), "window_bit_index": "a = start + bit index",
            "period": mask.period, "periodic_mask_hex": hex(mask.bits),
            "periodic_bit_index": "a modulo period",
            "sensors": [{"modulus": modulus, "allowed_residues":
                         [a for a in range(modulus) if bits & (1 << a)]}
                        for modulus, bits in mask.component_masks],
            "cost": cost,
            "limitation": "Necessary residue filter only. Even inputs use exact factor extraction; the displayed Fermat window is diagnostic.",
        }
        # An interactive short deadline must never inherit evidence gathered
        # under a longer deadline, or under a different work/cache contract.
        contract = {"max_positions": max_positions, "max_evaluations": max_evaluations,
                    "timeout_ms": timeout_ms, "cache_mode": "off"}
        namespace = f"v{VERSION}-span{max_positions}-work{max_evaluations}-ms{timeout_ms}-off"
        learner = ResiduePolicy(self.state_dir / namespace)
        policy_state = learner.snapshot()
        policy = {"scope": "residue view selection; Qwen tensors unchanged",
                  "integer_format": "signed_int16_Q14", "contract": contract,
                  "timeout_ms": timeout_ms, "experiment_version": VERSION,
                  "revision": policy_state["revision"], "selection": None,
                  "update": {"updated": False, "reason": "preview_only"},
                  "views": policy_state["views"]}
        search = None
        if run:
            selection = learner.choose(n, fixed_views(), explore=False)
            # Discovery continues while no view is admitted. Once a checked view
            # is useful, exploit it and reserve one in eight revisions for a
            # bounded scout. Learning enabled must not mean permanent exploration.
            if learn and (selection["mode"] == "plain_baseline" or selection["revision"] % 8 == 0):
                selection = learner.choose(n, fixed_views(), explore=True)
            matched = (selection["measurement_budget"] in (None, contract)
                       and policy_state["experiment_version"] in (None, VERSION))
            if not matched:
                # An imported or edited policy with a mismatching contract has no
                # authority to route this search. Observe also rejects it.
                selection = dict(selection, view="plain", mode="contract_mismatch_baseline")
            policy["selection"] = selection
            policy["contract_matched"] = matched
            search = run_experiment(
                n, view=selection["view"], max_positions=max_positions,
                max_evaluations=max_evaluations, timeout_ms=timeout_ms,
                compare_baseline=learn, cache_mode="off",
                split="training" if learn else "evaluation")
            policy["update"] = (learner.observe(search, timeout_ms=timeout_ms)
                                if learn and matched else
                                {"updated": False, "reason": "learning_disabled_or_contract_mismatch"})
            after = learner.snapshot()
            policy.update(revision=after["revision"], views=after["views"])
        return {
            "geometry": geometry,
            "fermat": {"view": preview, "search": search,
                       "status": "not_run" if search is None else search["status"],
                       "preview_is_requested_moduli": True,
                       "search_view_is_reported_separately": True},
            "policy": policy,
            "cost": {"request_elapsed_ms": (time.perf_counter() - started) * 1000,
                     "scope": "geometry, preview, policy selection, search, verification and synchronous learning; excludes HTTP/JSON/rendering",
                     "timeout_scope": "search deadline; learning has its own equal bounded deadline; OS file flush may overrun"},
        }
