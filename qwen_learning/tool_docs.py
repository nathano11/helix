"""On-demand tool documentation: one line by default, deep only when
asked. The model pulls /tool KIND exactly when a job needs it, so the
system prompt and chat context stay free of doc bloat."""

TOOL_SUMMARIES = {
    "integer_factorization":
        "Factor an integer of ANY size (no cap) with independent verification; budgets bound runs.",
    "bounded_integer_minimization":
        "Exact bounded minimization of an integer objective; every answer independently checked.",
    "numeric_pattern_fit":
        "Bounded offline pattern fit with held-out verification; you supply train/validation data.",
    "inverse_tower":
        "Recover exact corner pairs from partial 4-strand parity observations (bit-sliced tower).",
    "partial_factor":
        "Coppersmith shortcut: factor n exactly when a factor lies within n**(1/4) of your guess.",
    "sat":
        "Bounded deterministic SAT with independent clause re-checking of every assignment.",
    "game_episode":
        "Play one bounded deterministic game episode; scores are exactly recomputed, never estimated.",
}

TOOL_DOCS = {
    "integer_factorization": """FACTORIZATION - the exact frontier.
Input: problem.n (integer of ANY size; there is no 32-bit cap and no upper bound).
budget.max_evaluations and budget.timeout_ms bound the run; exhaustion is reported
as budget_exhausted, never as a rejection of the input.
Strategy arsenal (choose via job.strategy or let the router pick): odd_trial,
wheel_trial, fermat_wheel, rho_wheel, compact_gcd/uniform/weighted, residue_wheel,
pminus1, pplus1, ecm, mpqs, squfof, lehman, siqs (80-144 bits, double-large-prime),
tiered_compact. Perfect powers are recognized exactly before any splitter runs.
Primality is CERTIFIED, never probable: deterministic strong Miller-Rabin (exact
below 2^64) -> BLS75 Theorem 1 -> BLS75 Theorems 2/3 (factoring bound) ->
Pocklington -> Morrison -> ECPP (class polynomials h=1 and self-computed h=2:
D=-15,-20,-24,-35,-40) -> wheel-210 trial division as the final rung.
Every receipt is HMAC-sealed and verified independently of the solver
(independent_prime_product or stronger). The 617-digit/2048-bit-class targets are
honestly unfactorable by classical methods and are reported as such - never faked.""",

    "bounded_integer_minimization": """MINIMIZATION - exact, bounded, offline.
Input: problem.n (the integer search value), an exact objective and constraints
as JSON, and a budget. Every candidate evaluation happens inside the harness;
the returned minimum is independently re-checked against the objective. No
probabilistic shortcuts: if the budget ends before the optimum is proven, the
result reports budget_exhausted honestly instead of a guess.""",

    "numeric_pattern_fit": """PATTERN FIT - held-out-verified fitting, no code.
The job must carry: training observations, validation observations (independent
hold-out), predict_x (where to extrapolate), and max_degree. Copy those fields
EXACTLY from the user; never invent observations or labels, never substitute an
easier problem. The fit is scored on the hold-out; the extrapolation at
predict_x is returned only with its measured fit quality. A possible pattern
alone is never verification; a poor hold-out fit must be reported as such.
Kinds available include linear, polynomial (bounded degree), periodic, and
decay families - check /tool numeric_pattern_fit with your specific job shape
in mind before calling.""",

    "inverse_tower": """INVERSE TOWER - exact corner recovery.
Input: partial 4-strand parity observations. The bit-sliced tower (homonculus
Theorems A-I) recovers ALL canonical unordered corner pairs consistent with the
observations: Theorem H dynamically strips both_ones/u&v bits, Theorem F uses
disjunctive bit-unions, Theorem I branches on any constrained bit. Every
returned pair is re-verified independently against the original parity
observations. Bounded: one step per bit slice, per branch; exhaustion is
reported honestly.""",

    "partial_factor": """PARTIAL FACTOR - the informed-guess-to-proof bridge.
Input: problem.n and problem.p_guess. Coppersmith's method recovers a factor
exactly when it lies within n**(1/4) of the guess; the lattice is built with
exact rational arithmetic (LLL) and the candidate factors go through the normal
independent exact checker, so the lattice/scan can never produce a false
factor. If no factor lies within range, the arm says so honestly instead of
returning a wrong one.""",

    "sat": """SAT - bounded deterministic solving.
Input: problem.n_vars and problem.clauses. Strategies: dpll (bounded
deterministic DPLL, no randomness) and multipath (vendored cube-and-conquer
engine; import-guarded, needs pycosat). Every returned assignment is
re-evaluated against every clause by the independent checker; an assignment
that fails re-checking is discarded. completeness=true means the search space
was fully covered under the budget; otherwise partial results are labeled.""",

    "game_episode": """GAME EPISODE - learn-to-play with exact scores.
Input: a bounded deterministic game (hidden target, one guess per step). The
harness recomputes the score exactly after every guess - never estimated - and
returns the verified episode. game_study() replays candidate learner strategies
(noise-following, gradient, grid-probe, learned priors) and keeps only
measured wins. Useful when the organism wants to learn a strategy by playing,
with every outcome independently verified.""",
}

KNOWN_KINDS = tuple(TOOL_SUMMARIES)


def tool_summary(kind: str) -> str:
    """One-line summary; raises KeyError for unknown kinds."""
    return TOOL_SUMMARIES[kind]


def tool_doc(kind: str) -> str:
    """The deep documentation for one tool kind."""
    return TOOL_DOCS[kind]


def tool_index() -> dict:
    """Every kind with its one-line summary - the cheap catalog."""
    return dict(TOOL_SUMMARIES)
