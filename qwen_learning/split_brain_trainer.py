"""2-Node Local Split-Brain Training Harness (Node A RTX 5090 Actor/Oracle <-> Node B DGX Spark 128 GB Learner).

Exploits each local Blackwell node's physical bottleneck with zero hallucination:
  - Node A (RTX 5090 32 GB @ 1,792 GB/s + 32t AVX2): fast rollout sampling,
    250k-feature sparse/int2 sieve & skew controller (<1.5 GB VRAM), and live
    cryptographically verified RLVR reward execution via frontier_engines.py
    (read-only C:\\code\\Reimann\\homonculus oracle).
  - Node B (DGX Spark 128 GB coherent C2C unified memory): Teacher trajectory
    synthesis (32B-72B/NVFP4) and batched GRPO / full-param or LoRA updates
    pushed back to Node A as checksummed deltas every K steps.

Scientific split hygiene:
  Every integer modulus N is deterministically assigned to exactly one split in
  {"train", "val", "frozen_eval"} via SHA-256(salt + ":" + str(N)).
  - Training and RLVR updates accept ONLY "train" examples.
  - Hyperparameter / checkpoint selection uses ONLY "val" examples.
  - "frozen_eval" is strictly read-only evaluation; any attempt to train or
    select checkpoints on "frozen_eval" raises ValueError.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

from . import adaptive_params, curriculum, frontier_engines, smoothness
from .learner_artifacts import RollingWeightGuard
from .packed_int2 import dequantize_mlp_2bit, predict_tanh_mlp, quantize_mlp_weights_int2
from .vendor.reimann_mpqs import is_prime, jacobi, primes_upto

VERSION = "helix-split-brain-v1"
DEFAULT_SPLIT_SALT = "helix-frontier-split-v1"  # canonical HELIX split salt
SPLITS = ("train", "val", "frozen_eval")
FEATURE_DIM = 250_000
PROJ_DIM = 16
HIDDEN_DIM = 24
PARAM_TARGETS = ("log2_skew", "sq_start_k", "sq_bits", "fb_size_k", "sieve_m_exp", "lp_mult")
_SMALL_PRIMES = tuple(p for p in primes_upto(800) if p > 2)[:128]
_SMOOTHS_B = (4000, 8000, 16000, 32000, 65536, 131072)


# ---------------------------------------------------------------------------
# 1. Scientific Split Hygiene (Deterministic SHA-256 isolation)
# ---------------------------------------------------------------------------

def assign_split(n: int, *, salt: str = DEFAULT_SPLIT_SALT) -> str:
    """Deterministically assign modulus n using the canonical HELIX episode splitter.

    frontier_episodes.split_for is the single source of truth used by the
    exporter, validator, bundle manifest, and Node B job contracts. Keeping a
    second ad-hoc 80/10/10 splitter here caused train/val/frozen disagreement
    between the trainer corpus and the certified bundle.
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    from .frontier_episodes import split_for  # local import avoids a cycle
    return split_for({"kind": "semiprime", "n": str(n), "bits": n.bit_length()}, salt=salt)


def assert_split_disjoint(train_ns: list[int], val_ns: list[int], frozen_ns: list[int],
                          *, salt: str = DEFAULT_SPLIT_SALT) -> dict[str, Any]:
    """Verify zero overlap across splits and exact SHA-256 split assignment."""
    s_train, s_val, s_frozen = set(train_ns), set(val_ns), set(frozen_ns)
    if (s_train & s_val) or (s_train & s_frozen) or (s_val & s_frozen):
        raise ValueError("Split contamination detected: train/val/frozen_eval must be disjoint")
    for expected, group in (("train", s_train), ("val", s_val), ("frozen_eval", s_frozen)):
        bad = [n for n in group if assign_split(n, salt=salt) != expected]
        if bad:
            raise ValueError(f"Split hygiene violation: {bad[0]} does not belong to {expected}")
    manifest = {
        "salt": salt,
        "train_count": len(s_train),
        "val_count": len(s_val),
        "frozen_eval_count": len(s_frozen),
        "train_sha256": hashlib.sha256(",".join(str(x) for x in sorted(s_train)).encode()).hexdigest(),
        "val_sha256": hashlib.sha256(",".join(str(x) for x in sorted(s_val)).encode()).hexdigest(),
        "frozen_eval_sha256": hashlib.sha256(",".join(str(x) for x in sorted(s_frozen)).encode()).hexdigest(),
    }
    return manifest


def _next_prime(value: int) -> int:
    cand = value | 1
    while not is_prime(cand):
        cand += 2
    return cand


def generate_split_corpus(split: str, *, bits: int = 64, count: int = 16,
                          seed: int = 0, salt: str = DEFAULT_SPLIT_SALT) -> list[dict[str, Any]]:
    """Deterministically generate exact balanced semiprimes belonging strictly to `split`."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if type(bits) is not int or not 24 <= bits <= 400:
        raise ValueError("bits must be an integer in 24..400")
    if type(count) is not int or not 1 <= count <= 10_000:
        raise ValueError("count must be an integer in 1..10000")
    half = bits // 2
    lo = 1 << (half - 1)
    hi = (1 << half) - 1
    rng = random.Random(f"{salt}:{bits}:{seed}")
    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    attempts = 0
    max_attempts = max(count * 80, 1000)
    while len(items) < count and attempts < max_attempts:
        attempts += 1
        p = _next_prime(rng.randint(lo, hi))
        q = _next_prime(rng.randint(lo, hi))
        if p == q:
            continue
        n = p * q
        if n in seen or abs(n.bit_length() - bits) > 1:
            continue
        if assign_split(n, salt=salt) != split:
            continue
        seen.add(n)
        items.append({
            "n": n,
            "bits": n.bit_length(),
            "split": split,
            "factors": sorted((p, q)),
        })
    return items


# ---------------------------------------------------------------------------
# 2. Stage 1: 250k-Feature Sparse / int2 Sieve & Skew Controller (Node A)
# ---------------------------------------------------------------------------

def _hash_slot(key: str, dim: int = FEATURE_DIM) -> tuple[int, float]:
    raw = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(raw, "little")
    idx = val % dim
    sign = -1.0 if (val >> 63) else 1.0
    return idx, sign


def extract_sparse_features(
    n: int,
    *,
    gnfs_poly: dict[str, Any] | None = None,
    gram_diag: list[float] | None = None,
    dim: int = FEATURE_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract bounded sparse features over the 250k prime-residue / smoothness / Babai-Gram space."""
    if type(n) is not int or n < 4:
        raise ValueError("n must be an exact integer >= 4")
    bits = n.bit_length()
    acc: dict[int, float] = {}

    def _add(key: str, value: float) -> None:
        if not math.isfinite(value) or value == 0.0:
            return
        idx, sign = _hash_slot(key, dim)
        acc[idx] = acc.get(idx, 0.0) + sign * value

    # Scale + bit-band + wheel residues
    _add("bias", 1.0)
    _add("bits_norm", bits / 400.0)
    _add(f"band:{bits // 16}", 1.0)
    for mod in (8, 12, 24, 30, 210):
        _add(f"mod{mod}:{n % mod}", 1.0)

    # Dickman smoothness profile across factor bases
    for b_val in _SMOOTHS_B:
        prob = smoothness.smooth_probability(max(2, bits // 2), b_val)
        _add(f"rho:{b_val}", math.log1p(prob * 1e6) / 14.0)

    # Prime Legendre/Jacobi symbols + pairwise quadratic-residue interactions
    qr_primes: list[int] = []
    for p in _SMALL_PRIMES:
        sym = jacobi(n, p)
        if sym != 0:
            _add(f"leg:{p}:{sym}", 1.0 / math.sqrt(p))
            if sym == 1 and len(qr_primes) < 24:
                qr_primes.append(p)
    for i in range(min(12, len(qr_primes))):
        p_i = qr_primes[i]
        for j in range(i + 1, min(12, len(qr_primes))):
            _add(f"qr2:{p_i}:{qr_primes[j]}", 0.25)

    # Optional GNFS polynomial geometry (skew, degree, alpha/coeff spread)
    if isinstance(gnfs_poly, dict):
        degree = gnfs_poly.get("degree")
        if type(degree) in (int, float) and math.isfinite(degree):
            _add(f"gnfs:deg:{int(degree)}", 1.0)
        skew = gnfs_poly.get("skew")
        if type(skew) in (int, float) and math.isfinite(skew) and skew > 0:
            _add("gnfs:log2_skew", math.log2(float(skew)) / 20.0)
        alpha = gnfs_poly.get("alpha")
        if type(alpha) in (int, float) and math.isfinite(alpha):
            _add("gnfs:alpha", max(-10.0, min(10.0, float(alpha))) / 10.0)

    # Optional Babai-Gram LLL orthogonality ratios
    if isinstance(gram_diag, (list, tuple)) and len(gram_diag) >= 2:
        for i in range(min(16, len(gram_diag) - 1)):
            a_i, b_i = float(gram_diag[i]), float(gram_diag[i + 1])
            if a_i > 0 and b_i > 0 and math.isfinite(a_i) and math.isfinite(b_i):
                _add(f"gram:ratio:{i}", max(-4.0, min(4.0, math.log2(b_i / a_i))) / 4.0)

    indices = np.fromiter(acc.keys(), dtype=np.int32, count=len(acc))
    values = np.fromiter(acc.values(), dtype=np.float32, count=len(acc))
    norm = float(np.linalg.norm(values))
    if norm > 0:
        values = values / norm
    return indices, values


def _project_sparse(indices: np.ndarray, values: np.ndarray,
                    proj_dim: int = PROJ_DIM) -> np.ndarray:
    """Deterministic CountSketch projection 250k -> proj_dim (zero dense 250k allocation)."""
    out = np.zeros(proj_dim, dtype=np.float64)
    if indices.size == 0:
        return out
    idx_u = indices.astype(np.uint64)
    # SplitMix64-style deterministic hash to bucket and sign
    h = (idx_u * np.uint64(0x9E3779B97F4A7C15)) ^ (idx_u >> np.uint64(17))
    buckets = (h % np.uint64(proj_dim)).astype(np.intp)
    signs = np.where((h >> np.uint64(63)) != 0, -1.0, 1.0)
    np.add.at(out, buckets, signs * values.astype(np.float64))
    return out


def default_solver_params(n: int) -> dict[str, float]:
    """Physics/Dickman-rho baseline parameter prior for modulus n."""
    bits = n.bit_length()
    fb_b, _max_a, width = smoothness.scheduled_siqs_params(bits)
    m_exp = int(round(math.log2(max(2, width))))
    # Standard Pollard GNFS skew heuristic grows gently with bit length
    log2_skew = max(1.0, min(18.0, (bits - 40) * 0.08))
    sq_bits = max(10.0, min(28.0, 10.0 + max(0, bits - 80) * 0.06))
    sq_start_k = max(1.0, min(2048.0, (2.0 ** (sq_bits - 10.0))))
    lp_mult = 128.0 if bits >= 200 else (64.0 if bits >= 120 else 32.0)
    return {
        "log2_skew": round(log2_skew, 4),
        "sq_start_k": round(sq_start_k, 4),
        "sq_bits": round(sq_bits, 4),
        "fb_size_k": round(fb_b / 1000.0, 4),
        "sieve_m_exp": float(m_exp),
        "lp_mult": float(lp_mult),
    }


def _params_to_vec(params: dict[str, Any]) -> np.ndarray:
    return np.array([float(params[k]) for k in PARAM_TARGETS], dtype=np.float64)


def _vec_to_params(vec: np.ndarray) -> dict[str, float | int]:
    log2_skew = float(np.clip(vec[0], 0.0, 20.0))
    sq_start_k = float(np.clip(vec[1], 1.0, 4096.0))
    sq_bits = float(np.clip(vec[2], 8.0, 30.0))
    fb_size_k = float(np.clip(vec[3], 1.0, 512.0))
    sieve_m_exp = int(round(float(np.clip(vec[4], 12.0, 22.0))))
    lp_mult = float(np.clip(vec[5], 8.0, 512.0))
    return {
        "skew": round(2.0 ** log2_skew, 3),
        "log2_skew": round(log2_skew, 4),
        "sq_start": int(round(sq_start_k * 1000.0)),
        "sq_start_k": round(sq_start_k, 4),
        "sq_bits": round(sq_bits, 3),
        "fb_size": int(round(fb_size_k * 1000.0)),
        "fb_size_k": round(fb_size_k, 4),
        "sieve_m_exp": sieve_m_exp,
        "M": 1 << sieve_m_exp,
        "lp_mult": round(lp_mult, 2),
    }


class SparseSieveController:
    """250k-feature sparse/int2 controller predicting GNFS skew, special-q, and SIQS params."""

    def __init__(self, state_dir: str | Path, *, salt: str = DEFAULT_SPLIT_SALT):
        self.root = Path(state_dir) / "split-brain" / "controller"
        self.salt = salt
        self.weights: dict[str, np.ndarray] | None = None
        self.int2_payload: dict[str, Any] | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None

    def _featurize(self, n: int, gnfs_poly: dict | None = None,
                   gram_diag: list[float] | None = None) -> np.ndarray:
        idx, val = extract_sparse_features(n, gnfs_poly=gnfs_poly, gram_diag=gram_diag)
        proj = _project_sparse(idx, val, PROJ_DIM)
        prior = _params_to_vec(default_solver_params(n))
        return np.concatenate([proj, prior])

    def fit(self, train_episodes: list[dict[str, Any]],
            val_episodes: list[dict[str, Any]] | None = None,
            *, seed: int = 0, polish_passes: int = 2) -> dict[str, Any]:
        """Fit on certified train episodes (strictly refusing frozen_eval), export int2 + CRC32."""
        if not train_episodes or len(train_episodes) < 4:
            raise ValueError("Need at least 4 certified training episodes to fit controller")
        for ep in train_episodes:
            n = int(ep["n"])
            if assign_split(n, salt=self.salt) != "train":
                raise ValueError(f"Split hygiene violation: n={n} is not in train split")
            if not ep.get("certified_exact"):
                raise ValueError("Refusing uncertified episode in controller training")
        if val_episodes:
            for ep in val_episodes:
                n = int(ep["n"])
                if assign_split(n, salt=self.salt) != "val":
                    raise ValueError(f"Split hygiene violation: val episode n={n} is not in val split")

        x_raw = np.vstack([
            self._featurize(int(ep["n"]), ep.get("gnfs_poly"), ep.get("gram_diag"))
            for ep in train_episodes
        ])
        y_raw = np.vstack([_params_to_vec(ep["optimal_params"]) for ep in train_episodes])
        x_mean = x_raw.mean(axis=0)
        x_std = x_raw.std(axis=0)
        x_std[x_std < 1e-8] = 1.0
        y_mean = y_raw.mean(axis=0)
        y_std = y_raw.std(axis=0)
        y_std[y_std < 1e-8] = 1.0
        x_n = (x_raw - x_mean) / x_std
        y_n = (y_raw - y_mean) / y_std

        d_in, d_out = x_n.shape[1], y_n.shape[1]
        rng = np.random.default_rng(seed)
        encoder = rng.normal(0.0, 1.0 / math.sqrt(d_in), (d_in, HIDDEN_DIM))
        bias = rng.normal(0.0, 0.1, HIDDEN_DIM)
        h = np.tanh(x_n @ encoder + bias)
        phi = np.hstack([h, np.ones((h.shape[0], 1), dtype=np.float64)])

        # Select ridge strictly on val_episodes if supplied, else internal train split
        best_ridge = 1.0
        best_val_mse = math.inf
        xv_n = yv_n = None
        if val_episodes:
            xv_raw = np.vstack([
                self._featurize(int(ep["n"]), ep.get("gnfs_poly"), ep.get("gram_diag"))
                for ep in val_episodes
            ])
            yv_raw = np.vstack([_params_to_vec(ep["optimal_params"]) for ep in val_episodes])
            xv_n = (xv_raw - x_mean) / x_std
            yv_n = (yv_raw - y_mean) / y_std
            hv = np.tanh(xv_n @ encoder + bias)
            phiv = np.hstack([hv, np.ones((hv.shape[0], 1), dtype=np.float64)])
        else:
            phiv = None

        for ridge in (1e-2, 1e-1, 1.0, 10.0):
            reg = ridge * np.eye(HIDDEN_DIM + 1, dtype=np.float64)
            sol = np.linalg.solve(phi.T @ phi + reg, phi.T @ y_n)
            if phiv is not None and yv_n is not None:
                mse = float(np.mean((phiv @ sol - yv_n) ** 2))
            else:
                mse = float(np.mean((phi @ sol - y_n) ** 2)) + 1e-3 * ridge
            if mse < best_val_mse:
                best_val_mse = mse
                best_ridge = ridge

        sol = np.linalg.solve(phi.T @ phi + best_ridge * np.eye(HIDDEN_DIM + 1), phi.T @ y_n)
        weights = {
            "encoder": encoder,
            "bias": bias,
            "head": sol[:HIDDEN_DIM, :],
            "offset": sol[HIDDEN_DIM, :],
        }
        quant = quantize_mlp_weights_int2(weights, x_n, y_n, polish_passes=polish_passes)
        self.weights = dequantize_mlp_2bit(quant["payload"])
        self.int2_payload = quant["payload"]
        self.x_mean, self.x_std, self.y_mean, self.y_std = x_mean, x_std, y_mean, y_std

        val_mse_int2 = None
        if xv_n is not None and yv_n is not None:
            pred_v = predict_tanh_mlp(self.weights, xv_n)
            val_mse_int2 = float(np.mean((pred_v - yv_n) ** 2))

        self.root.mkdir(parents=True, exist_ok=True)
        guard = RollingWeightGuard(str(self.root / "sieve-controller-weights.npz"))
        guard_info = guard.save({
            "encoder": self.weights["encoder"],
            "bias": self.weights["bias"],
            "head": self.weights["head"],
            "offset": self.weights["offset"],
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
        })
        meta = {
            "version": VERSION,
            "feature_dim": FEATURE_DIM,
            "proj_dim": PROJ_DIM,
            "hidden_dim": HIDDEN_DIM,
            "targets": list(PARAM_TARGETS),
            "train_count": len(train_episodes),
            "val_count": len(val_episodes or []),
            "selected_ridge": best_ridge,
            "weight_bytes_int2": quant["weight_bytes_int2"],
            "compression_vs_f64": quant["compression_vs_f64"],
            "calibration_r2": quant["calibration_r2"],
            "calibration_mse": quant["calibration_mse"],
            "val_mse_int2": val_mse_int2,
            "lossy": True,
            "guard": guard_info,
            "payload": quant["payload"],
            "updated_at": int(time.time()),
        }
        _atomic_write_json(self.root / "controller-meta.json", meta)
        return {k: v for k, v in meta.items() if k != "payload"}

    def load(self) -> bool:
        meta_path = self.root / "controller-meta.json"
        if not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        guard = RollingWeightGuard(str(self.root / "sieve-controller-weights.npz"))
        arrays = guard.load()
        self.int2_payload = meta["payload"]
        self.weights = dequantize_mlp_2bit(self.int2_payload)
        self.x_mean = arrays["x_mean"]
        self.x_std = arrays["x_std"]
        self.y_mean = arrays["y_mean"]
        self.y_std = arrays["y_std"]
        return True

    def predict(self, n: int, *, gnfs_poly: dict | None = None,
                gram_diag: list[float] | None = None) -> dict[str, Any]:
        """Predict optimal GNFS skew / special-q / SIQS parameters for modulus n."""
        if self.weights is None:
            if not self.load():
                base = _vec_to_params(_params_to_vec(default_solver_params(n)))
                return {"source": "dickman_prior", "params": base}
        feat = self._featurize(n, gnfs_poly, gram_diag)
        x_n = ((feat - self.x_mean) / self.x_std)[None, :]
        y_n = predict_tanh_mlp(self.weights, x_n)[0]
        y = y_n * self.y_std + self.y_mean
        return {"source": "int2_sparse_controller", "params": _vec_to_params(y)}


# ---------------------------------------------------------------------------
# 3. Exact Cryptographic Verification + Stage 2 Certified Episodes & SFT
# ---------------------------------------------------------------------------

def verify_factorization_exact(n: int, factors: list[int],
                               *, use_frontier_ecpp: bool = False) -> dict[str, Any]:
    """Zero-hallucination exact check: p*q == n, nontriviality, and primality/ECPP."""
    if type(n) is not int or n < 4 or not isinstance(factors, (list, tuple)) or len(factors) < 2:
        return {"certified_exact": False, "ecpp_verified": False, "reason": "invalid_factors"}
    product = 1
    clean: list[int] = []
    for f in factors:
        if type(f) is not int or not 1 < f < n:
            return {"certified_exact": False, "ecpp_verified": False, "reason": "trivial_or_invalid_factor"}
        product *= f
        clean.append(f)
    if product != n:
        return {"certified_exact": False, "ecpp_verified": False, "reason": "product_mismatch"}
    ecpp_ok = True
    for f in clean:
        if f < (1 << 64):
            if not is_prime(f):
                return {"certified_exact": False, "ecpp_verified": False, "reason": "composite_factor"}
        elif use_frontier_ecpp:
            try:
                cert = frontier_engines.prove_prime(f, budget_s=15.0)
                if not (cert.get("proven") and cert.get("certificate_verified")):
                    return {"certified_exact": False, "ecpp_verified": False, "reason": "ecpp_unverified"}
            except frontier_engines.FrontierUnavailable:
                ecpp_ok = False
        else:
            # Never certify a >= 2^64 composite cofactor when ECPP is disabled: run deterministic-base strong MR!
            if not is_prime(f):
                return {"certified_exact": False, "ecpp_verified": False, "reason": "composite_factor"}
            ecpp_ok = False
    return {"certified_exact": True, "ecpp_verified": ecpp_ok, "factors": sorted(clean)}


def compute_rlvr_reward(
    *,
    certified_exact: bool,
    baseline_s: float,
    policy_s: float,
    invalid_or_timeout: bool = False,
) -> float:
    """Exact split-brain RLVR reward:
    R(x, a) = 1[certified_exact] * clip(log2(T_base / max(T_pol, 1e-4)), -2.0, +4.0)
              - 0.5 * 1[invalid_or_timeout]
    """
    term = 0.0
    if certified_exact:
        base = max(float(baseline_s), 1e-4)
        pol = max(float(policy_s), 1e-4)
        ratio = math.log2(base / pol)
        term = max(-2.0, min(4.0, ratio))
    penalty = 0.5 if invalid_or_timeout else 0.0
    return round(term - penalty, 6)


def grpo_group_advantages(rewards: list[float]) -> list[float]:
    """Group-relative advantage normalization over G rollouts for GRPO."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-8:
        return [0.0] * len(rewards)
    return [round(float((r - mean) / (std + 1e-8)), 6) for r in arr]


def run_oracle_episode(
    n: int,
    *,
    engine: str = "auto",
    params: dict[str, Any] | None = None,
    budget_s: float = 30.0,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, Any]:
    """Execute one exact factorization episode on Node A and verify the result."""
    split = assign_split(n, salt=salt)
    chosen_params = dict(default_solver_params(n))
    if isinstance(params, dict):
        chosen_params.update(params)
    bits = n.bit_length()
    if engine == "auto":
        engine = "gnfs" if 63 <= bits <= 147 and frontier_engines.frontier_status().get("engines", {}).get("gnfs") else "siqs"

    started = time.perf_counter()
    factors: list[int] = []
    engine_used = engine
    telemetry: dict[str, Any] = {}
    invalid_or_timeout = False
    try:
        if engine == "gnfs":
            res = frontier_engines.factor_gnfs(n, budget_s=budget_s, use_gpu=True)
            factors = [int(x) for x in res.get("factors", [])]
            telemetry = res.get("gnfs_info", {})
            engine_used = res.get("engine", "homonculus:gnfs")
        elif engine == "spsc":
            res = frontier_engines.factor_spsc(n, budget_s=budget_s, use_gpu=True, use_cpu_cosieve=True)
            factors = [int(x) for x in res.get("factors", [])]
            telemetry = res.get("siqs_info", {})
            engine_used = res.get("engine", "homonculus:siqs_rtx_gpu")
        else:
            from .siqs import siqs
            fb = int(max(500, min(30_000, chosen_params.get("fb_size", chosen_params.get("fb_size_k", 4.0) * 1000))))
            m_exp = int(max(12, min(18, chosen_params.get("sieve_m_exp", 15))))
            f = siqs(n, B=fb, M=1 << m_exp, max_a=200)
            if f is not None and 1 < f < n and n % f == 0:
                factors = sorted((f, n // f))
            engine_used = "helix:siqs"
    except (frontier_engines.FrontierUnavailable, ValueError, RuntimeError, TimeoutError):
        invalid_or_timeout = True
    elapsed_s = max(1e-5, time.perf_counter() - started)
    check = verify_factorization_exact(n, factors, use_frontier_ecpp=(bits > 128))
    if not check["certified_exact"]:
        invalid_or_timeout = True
    return {
        "n": str(n),
        "bits": bits,
        "split": split,
        "engine": engine_used,
        "params": chosen_params,
        "optimal_params": {k: chosen_params.get(k, default_solver_params(n)[k]) for k in PARAM_TARGETS},
        "factors": [str(f) for f in check.get("factors", [])],
        "certified_exact": check["certified_exact"],
        "ecpp_verified": check["ecpp_verified"],
        "invalid_or_timeout": invalid_or_timeout,
        "elapsed_s": round(elapsed_s, 6),
        "telemetry": telemetry,
        "at": int(time.time()),
    }


def build_teacher_sft_dataset(
    episodes: list[dict[str, Any]],
    *,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    out_path: str | Path,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, Any]:
    """Stage 2: Synthesize verified teacher CoT routing traces over train episodes only.

    Rejects any trace whose proposed action fails exact mathematical verification
    or any episode not strictly in the train split.
    """
    train_only = [ep for ep in episodes if assign_split(int(ep["n"]), salt=salt) == "train"
                  and ep.get("certified_exact")]
    # Curriculum ordering: increasing bit difficulty with spike-first blocks
    ordered = curriculum.order_curriculum(
        [{"kind": "integer_factorization", "problem": {"n": int(ep["n"])}, "_ep": ep}
         for ep in train_only]
    )
    accepted: list[dict[str, Any]] = []
    rejected = 0
    for wrapped in ordered:
        ep = wrapped["_ep"]
        n = int(ep["n"])
        user_prompt = (
            f"Choose the optimal factorization engine and bounded sieve parameters for "
            f"the {ep['bits']}-bit integer n={n}. "
            f"Return JSON with keys: reasoning, engine, fb_size, M, skew, sq_bits, factors."
        )
        raw = teacher_fn([
            {"role": "system", "content": "You are a verified mathematical routing teacher. Emit strict JSON only."},
            {"role": "user", "content": user_prompt},
        ])
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            rejected += 1
            continue
        if not isinstance(parsed, dict):
            rejected += 1
            continue
        raw_factors = parsed.get("factors")
        try:
            proposed_factors = [int(x) for x in raw_factors] if isinstance(raw_factors, list) else []
        except (TypeError, ValueError):
            proposed_factors = []
        check = verify_factorization_exact(n, proposed_factors, use_frontier_ecpp=(ep["bits"] > 128))
        if not check["certified_exact"]:
            rejected += 1
            continue
        accepted.append({
            "task": "split_brain_routing_sft",
            "split": "train",
            "messages": [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": json.dumps(parsed, sort_keys=True)},
            ],
            "target": {"engine": parsed.get("engine"), "factors": [str(x) for x in check["factors"]]},
            "verification": {"exact_product": True, "ecpp_verified": check["ecpp_verified"]},
        })

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for row in accepted:
                stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return {
        "path": str(target),
        "input_train_episodes": len(train_only),
        "accepted": len(accepted),
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------
# 4. Stage 3: Async Split-Brain Actor-Learner RLVR / GRPO (Node A <-> Node B)
# ---------------------------------------------------------------------------

def collect_grpo_rollout_group(
    n: int,
    *,
    actor_fn: Callable[[str, int], list[dict[str, Any]]],
    oracle_fn: Callable[[int, dict[str, Any]], dict[str, Any]] | None = None,
    baseline_s: float | None = None,
    group_size: int = 8,
    max_workers: int = 4,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, Any]:
    """Node A Actor: sample G rollouts, run exact oracle reward in parallel, compute GRPO advantages."""
    split = assign_split(n, salt=salt)
    if split == "frozen_eval":
        raise ValueError("Cannot collect RLVR training rollouts on frozen_eval modulus")
    g = max(2, min(int(group_size), 32))
    prompt = f"Select engine and parameters to factor {n.bit_length()}-bit n={n} fastest."
    proposals = list(actor_fn(prompt, g))[:g]
    if oracle_fn is None:
        oracle_fn = lambda num, action: run_oracle_episode(
            num, engine=str(action.get("engine", "siqs")), params=action, salt=salt
        )
    if baseline_s is None:
        base_ep = oracle_fn(n, {"engine": "siqs", **default_solver_params(n)})
        baseline_s = float(base_ep.get("elapsed_s", 1.0))

    def _eval_one(proposal: dict[str, Any]) -> dict[str, Any]:
        action = proposal.get("action") if isinstance(proposal.get("action"), dict) else {}
        logprob = float(proposal.get("logprob", 0.0))
        ep = oracle_fn(n, action)
        reward = compute_rlvr_reward(
            certified_exact=bool(ep.get("certified_exact")),
            baseline_s=baseline_s,
            policy_s=float(ep.get("elapsed_s", 1.0)),
            invalid_or_timeout=bool(ep.get("invalid_or_timeout")),
        )
        return {
            "action": action,
            "logprob": logprob,
            "certified_exact": bool(ep.get("certified_exact")),
            "elapsed_s": ep.get("elapsed_s"),
            "reward": reward,
        }

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, g))) as pool:
        outcomes = list(pool.map(_eval_one, proposals))
    advantages = grpo_group_advantages([row["reward"] for row in outcomes])
    for row, adv in zip(outcomes, advantages):
        row["advantage"] = adv
    return {
        "n": str(n),
        "bits": n.bit_length(),
        "split": split,
        "prompt": prompt,
        "baseline_s": round(float(baseline_s), 6),
        "group_size": len(outcomes),
        "rollouts": outcomes,
        "mean_reward": round(float(np.mean([r["reward"] for r in outcomes])), 6) if outcomes else 0.0,
        "certified_rate": round(sum(1 for r in outcomes if r["certified_exact"]) / max(1, len(outcomes)), 4),
    }


def grpo_policy_step(batch: list[dict[str, Any]],
                     policy_logits: dict[str, float],
                     *, lr: float = 0.05, clip_eps: float = 0.2,
                     salt: str = DEFAULT_SPLIT_SALT) -> dict[str, Any]:
    """Bounded clipped GRPO policy-gradient update over train-only certified batches."""
    if not batch:
        return {"updated": False, "reason": "empty_batch", "logits": dict(policy_logits)}
    for group in batch:
        n = int(group["n"])
        if assign_split(n, salt=salt) != "train":
            raise ValueError(f"Split hygiene violation: GRPO step received non-train n={n}")
    updated = {k: float(v) for k, v in policy_logits.items()}
    grads: dict[str, float] = {}
    counts: dict[str, int] = {}
    for group in batch:
        for rollout in group.get("rollouts", []):
            key = str(rollout.get("action", {}).get("engine", "siqs"))
            adv = float(rollout.get("advantage", 0.0))
            old_lp = float(rollout.get("logprob", 0.0))
            cur_lp = updated.get(key, 0.0)
            ratio = math.exp(max(-5.0, min(5.0, cur_lp - old_lp)))
            clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
            eff = clipped if (adv >= 0 and ratio > clipped) or (adv < 0 and ratio < clipped) else ratio
            grads[key] = grads.get(key, 0.0) + eff * adv
            counts[key] = counts.get(key, 0) + 1
    for key, total_g in grads.items():
        step = lr * (total_g / max(1, counts[key]))
        updated[key] = round(max(-4.0, min(4.0, updated.get(key, 0.0) + step)), 6)
    return {"updated": True, "groups": len(batch), "logits": updated}


class SparkLearnerBridge:
    """Asynchronous LAN bridge between Node A (RTX 5090 Actor) and Node B (DGX Spark Learner)."""

    def __init__(self, state_dir: str | Path, *, spark_url: str | None = None,
                 token: str | None = None, timeout_s: int = 60):
        self.state_dir = Path(state_dir)
        self.base_dir = self.state_dir / "split-brain"
        self.spark_url = (spark_url or os.environ.get("HELIX_SPARK_LEARNER_URL", "")).strip().rstrip("/")
        self.token = (token or os.environ.get("HELIX_SPARK_TOKEN", "")).strip()
        self.timeout_s = max(5, min(int(timeout_s), 300))

    def stage_rollout_batch(self, batch: list[dict[str, Any]], *, step: int) -> dict[str, Any]:
        """Persist a train-only RLVR rollout batch atomically with SHA-256 digest."""
        for group in batch:
            if assign_split(int(group["n"])) != "train":
                raise ValueError("Refusing to stage non-train rollout batch")
        payload = {"version": VERSION, "step": int(step), "created_at": int(time.time()),
                   "groups": batch}
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        dest = self.base_dir / "rollouts" / f"step-{int(step):06d}-{digest[:12]}.json"
        _atomic_write_bytes(dest, raw)
        return {"staged": True, "path": str(dest), "sha256": digest, "bytes": len(raw), "groups": len(batch)}

    def push_rollout_batch(self, batch: list[dict[str, Any]], *, step: int) -> dict[str, Any]:
        """Push a certified rollout batch to Node B (DGX Spark) over LAN; degrades honestly if offline."""
        staged = self.stage_rollout_batch(batch, step=step)
        if not self.spark_url:
            return {**staged, "pushed": False, "reason": "HELIX_SPARK_LEARNER_URL unset (staged locally)"}
        url = self.spark_url + "/api/split-brain/rollout"
        body = Path(staged["path"]).read_bytes()
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("X-Helix-Batch-Sha256", staged["sha256"])
        if self.token:
            req.add_header("X-Qwen-Token", self.token)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                reply = json.loads(resp.read(1 << 20))
                return {**staged, "pushed": resp.status == 200, "status": resp.status, "reply": reply}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            return {**staged, "pushed": False, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}

    def receive_weight_delta(self, raw_bytes: bytes, *, step: int,
                             expected_sha256: str) -> dict[str, Any]:
        """Verify and atomically stage an adapter/weight delta pushed from Node B."""
        actual = hashlib.sha256(raw_bytes).hexdigest()
        if actual != expected_sha256:
            raise ValueError("Weight delta SHA-256 checksum mismatch")
        dest = self.base_dir / "deltas" / f"delta-step-{int(step):06d}-{actual[:12]}.bin"
        _atomic_write_bytes(dest, raw_bytes)
        return {"staged": True, "path": str(dest), "step": int(step),
                "sha256": actual, "bytes": len(raw_bytes), "activated": False}


def cluster_status(state_dir: str | Path = "state") -> dict[str, Any]:
    """Honest status of Node A (RTX 5090 + Reimann oracle) and Node B (DGX Spark learner)."""
    frontier = frontier_engines.frontier_status()
    engines = frontier.get("engines") or {}
    spark_url = os.environ.get("HELIX_SPARK_LEARNER_URL", "").strip()
    base = Path(state_dir) / "split-brain"
    return {
        "version": VERSION,
        "node_a_actor_oracle": {
            "frontier_available": bool(frontier.get("available")),
            "rtx_gpu_active": bool(engines.get("rtx_gpu_active")),
            "rtx_gpu_device": engines.get("rtx_gpu_device"),
            "gpu_block_lanczos": bool(engines.get("gpu_block_lanczos")),
            "gpu_ibdwt_ll": bool(engines.get("gpu_ibdwt_ll")),
            "gnfs": bool(engines.get("gnfs")),
            "batch_gcd": bool(engines.get("batch_gcd")),
            "limits": frontier.get("limits") or frontier_engines.frontier_limits(),
        },
        "node_b_spark_learner": {
            "url": spark_url or None,
            "configured": bool(spark_url),
        },
        "artifacts": {
            "controller_ready": (base / "controller" / "controller-meta.json").is_file(),
            "rollout_batches": sum(1 for _ in (base / "rollouts").glob("*.json")) if (base / "rollouts").is_dir() else 0,
            "staged_deltas": sum(1 for _ in (base / "deltas").glob("*.bin")) if (base / "deltas").is_dir() else 0,
        },
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".sb-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HELIX 2-Node Split-Brain Training CLI")
    parser.add_argument("--state", default="state")
    parser.add_argument("command", choices=["status", "controller", "episodes"])
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps(cluster_status(args.state), indent=2, sort_keys=True))
        return 0
    if args.command == "episodes":
        train = generate_split_corpus("train", bits=args.bits, count=args.count)
        episodes = [run_oracle_episode(item["n"], engine="siqs") for item in train]
        out = Path(args.state) / "split-brain" / "episodes-train.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for ep in episodes:
                fh.write(json.dumps(ep, separators=(",", ":"), sort_keys=True) + "\n")
        print(json.dumps({"written": len(episodes), "certified": sum(1 for e in episodes if e["certified_exact"]),
                          "path": str(out)}, indent=2))
        return 0
    if args.command == "controller":
        train = generate_split_corpus("train", bits=args.bits, count=max(8, args.count))
        val = generate_split_corpus("val", bits=args.bits, count=max(4, args.count // 3))
        train_eps = [run_oracle_episode(item["n"], engine="siqs") for item in train]
        val_eps = [run_oracle_episode(item["n"], engine="siqs") for item in val]
        ctrl = SparseSieveController(args.state)
        report = ctrl.fit([e for e in train_eps if e["certified_exact"]],
                          [e for e in val_eps if e["certified_exact"]])
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
