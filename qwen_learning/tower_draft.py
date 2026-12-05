"""Bounded exact suffix tower, for shadow evaluation of greedy token drafts.

Distances of 1, 2, 4 and 8 tokens are views of the same history. Tokens are
never emitted to clients by this module; only the model may verify a draft.
"""
from collections import Counter
from time import perf_counter

DEPTHS = (1, 2, 4, 8)
MAX_WINDOW = 4096
MAX_DRAFT = 4


def _tokens(values, cap):
    seq = tuple(values)
    if len(seq) > cap or any(type(i) is not int or not 0 <= i < 2**31 for i in seq):
        raise ValueError("Expected a bounded sequence of nonnegative integer token IDs")
    return seq


def draft(history, depths=DEPTHS):
    history = list(_tokens(history, MAX_WINDOW))
    if not depths or len(set(depths)) != len(depths) or any(d not in DEPTHS for d in depths):
        raise ValueError("Invalid tower-depth order")
    result = []
    for _ in range(MAX_DRAFT):
        proposal = None
        for depth in depths:
            if len(history) <= depth:
                continue
            key = history[-depth:]
            # Recency is a deterministic tie-breaker.
            counts = Counter(history[i+depth] for i in range(len(history)-depth-1, -1, -1)
                             if history[i:i+depth] == key)
            if counts:
                proposal = counts.most_common(1)[0][0]
                break
        if proposal is None:
            break
        result.append(proposal)
        history.append(proposal)
    return tuple(result)


def measure(prefix, target, depths=DEPTHS):
    """Offline oracle: stop at first mismatch, then consume one actual token."""
    prefix = _tokens(prefix, MAX_WINDOW)
    target = _tokens(target, 512)
    pos = accepted = proposed = checks = 0
    start = perf_counter()
    while pos < len(target):
        history = (prefix + target[:pos])[-MAX_WINDOW:]
        candidate = draft(history, depths)[:len(target)-pos]
        matches = 0
        for guess, actual in zip(candidate, target[pos:]):
            if guess != actual:
                break
            matches += 1
        proposed += len(candidate)
        accepted += matches
        checks += 1
        pos += matches + int(pos + matches < len(target))
    return {"target_tokens":len(target),"accepted":accepted,"proposed":proposed,
            "verification_steps_simulated":checks,"proposer_ms":(perf_counter()-start)*1000}


def train(cases):
    # Lock rank on calibration only. Stock most-specific-first is a comparison.
    # One-, two-, four- and eight-token views can lead; ties prefer more context.
    candidates = [(d,)+tuple(x for x in reversed(DEPTHS) if x != d) for d in DEPTHS]
    return min(candidates, key=lambda ds: (
        sum(measure(p,t,ds)["verification_steps_simulated"] for p,t in cases),-ds[0]))

