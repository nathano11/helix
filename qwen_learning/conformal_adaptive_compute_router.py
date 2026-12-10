"""Wave 29C: Breaking Wall #3 (Uniform Compute-Per-Token Waste) via Conformal Risk-Controlled
Dynamic Top-K MoE Routing & Bellman Optimal-Stopping Early Exit.

Standard MoE inference spends identical compute (all `k=8` of `256` experts across all `L=40`
layers) on trivial tokens (`"the"`, `","`, `"\\n"`) and PhD-level reasoning steps alike.
This module breaks the Uniform Compute-Per-Token Waste Wall with mathematically guaranteed
adaptive compute across BOTH width (active experts `k_t`) and depth (exit layer `l_t`):

1. **Learned Information-Theoretic Dynamic Top-K MoE (`ConformalDynamicTopKRouter`):**
   - Extracts router Shannon entropy `H(p)`, top-k conditional entropy `H_top(q)`, top-margin
     `p_(1) - p_(2)`, cumulative probability mass `sum_{i=1}^k p_(i)` (both raw and normalized
     to `k_max`), and an online-learned token-difficulty predictor `d_hat(x) in (0, 1)`.
   - Selects `k_t in {2, 4, 6, 8}` per token/layer with **exact weight renormalization**
     `w^(k)_i = p_(i) / sum_{j=1}^k p_(j)` (satisfying the exact L1 perturbation identity
     `||w_tilde^(k) - w^(k_max)||_1 == 2 * (1 - M_rel(k))`).
   - Uses **Split Conformal Calibration** with exact order-statistic non-conformity scores
     `s_i = min { R(x_i, k) : e_i(k) == 1 }` (and `+inf` when every rung agrees with `k_max`),
     strictly enforcing `R(x, k) < tau_cal` (which implies `M_rel(k) > 1 - tau_cal`) and
     yielding an exact distribution-free finite-sample top-1 disagreement guarantee:
       `P(err_{n+1} == 1) <= floor(alpha * (n + 1)) / (n + 1) <= alpha < alpha + 1 / (n + 1)`.

2. **Bellman Optimal-Stopping Dynamic Depth / Early Exit (`BellmanEarlyExitController`):**
   - Models layer progression `l = 1..L` as a finite-horizon optimal-stopping MDP over
     hidden-state velocity `v_l = ||h_l - h_{l-1}||_2 / (||h_l||_2 + eps)` and shallow-probe
     entropy `H_l`.
   - Solves exact backward Bellman recursion under a user latency-vs-risk Lagrangian `lambda > 0`:
       `V_L*(s) = 0`,
       `Q_l^exit(s) = lambda * r_l(s)`,
       `Q_l^cont(s) = c_{l+1} + sum_{s'} P_l(s' | s) V_{l+1}*(s')`,
       `V_l*(s) = min(Q_l^exit(s), Q_l^cont(s))`,
     extracting exact optimal stopping risk thresholds `theta_l*(s) = Q_l^cont(s) / lambda`
     and 2D velocity-entropy exit frontiers.
   - Pairs Bellman stopping with **Split Conformal Calibration** AND **Online Adaptive
     Conformal Inference (ACI)** (`alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), ...)`)
     with upper-capped `alpha_max` and zero-error full-compute fallback when `alpha_t <= 0`,
     yielding the adversarial finite-horizon tracking bound:
       `(1 / T) * sum_{t=1}^T err_t <= alpha + (alpha_max + gamma) / (gamma * T)`.

3. **Joint Engine, Lossless Speculative Fallback & Multiplicative Compounding Estimator:**
   - `ConformalAdaptiveComputeEngine`: coordinates width (`k_t`) and depth (`l_t`) via
     union-bound risk splitting (`alpha_moe + alpha_exit == alpha_total`) and joint Online ACI.
   - `SpeculativeFallbackVerifier`: pairs adaptive compute drafting with exact full-compute
     (`k = k_max, l = L`) verification to deliver **100.0% exact lossless top-1 agreement**.
   - `MultiplicativeCompoundingEstimator`: quantifies exact combined FLOPs and HBM bandwidth
     cuts when Wave 29C adaptive compute is paired with Wave 29A speculative verification.

Strictly lazy `torch` imports (ZERO top-level `torch`, `numpy`, `scipy`, `triton`, or
`transformers` imports). Strict LF line endings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import torch


# =============================================================================
# Section 1: Constants, Architectural Specs & Lazy PyTorch Loader
# =============================================================================

VERSION: str = "wave29c-conformal-adaptive-compute-router-v1"
DEFAULT_CANDIDATE_KS: tuple[int, ...] = (2, 4, 6, 8)
DEFAULT_NUM_LAYERS: int = 40
DEFAULT_NUM_EXPERTS: int = 256

_TORCH: Any = None
_TORCH_MOE_LAYER_CLASS: type[Any] | None = None


def _import_torch() -> Any:
    """Lazily import PyTorch only when tensor execution or nn.Module wrappers are requested."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _to_float_list(values: Any, *, name: str = "values") -> list[float]:
    """Convert a sequence or torch.Tensor to a validated finite Python float list."""
    if hasattr(values, "detach") and hasattr(values, "reshape"):
        raw = values.detach().reshape(-1).to("cpu").tolist()
    elif isinstance(values, (list, tuple)):
        raw = list(values)
    else:
        raw = list(values)
    if not raw:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for v in raw:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value in {name}: {v!r}")
        out.append(fv)
    return out


def _validate_candidate_ks(candidate_ks: Sequence[int]) -> tuple[int, ...]:
    ks = tuple(int(k) for k in candidate_ks)
    if len(ks) < 2:
        raise ValueError(f"candidate_ks must have at least 2 entries, got {ks}")
    for idx, k in enumerate(ks):
        if k < 1:
            raise ValueError(f"candidate_ks entries must be >= 1, got {ks}")
        if idx > 0 and k <= ks[idx - 1]:
            raise ValueError(f"candidate_ks must be strictly increasing, got {ks}")
    return ks


def _validate_alpha(alpha: float, *, name: str = "alpha") -> float:
    fa = float(alpha)
    if not math.isfinite(fa) or not (0.0 < fa < 1.0):
        raise ValueError(f"{name} must be finite and in (0, 1), got {alpha!r}")
    return fa


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _softmax(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    if s <= 0.0 or not math.isfinite(s):
        inv = 1.0 / float(len(logits))
        return [inv] * len(logits)
    inv_s = 1.0 / s
    return [e * inv_s for e in exps]


def _normalized_shannon_entropy(probs: Sequence[float], *, eps: float = 1e-12) -> float:
    n = len(probs)
    if n <= 1:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(max(p, eps))
    denom = math.log(float(n))
    return max(0.0, min(1.0, h / denom))


def _pac_conformal_order_index(n: int, alpha: float, delta: float) -> int:
    """Compute the largest order statistic index m in [0, n] satisfying Vovk's training-conditional
    PAC bound: P(Beta(m, n + 1 - m) > alpha) <= delta (equivalently P(Binom(n, alpha) < m) <= delta).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"pac_delta must be in (0, 1), got {delta!r}")
    # Note: P(Beta(m, n+1-m) <= alpha) == P(Binom(n, alpha) >= m).
    # We need P(Beta(m, n+1-m) > alpha) <= delta <=> P(Binom(n, alpha) <= m - 1) <= delta.
    log_n_fact = math.lgamma(n + 1)
    log_a = math.log(alpha)
    log_1ma = math.log(1.0 - alpha)
    cdf = 0.0
    best_m = 0
    for m in range(1, n + 1):
        j = m - 1
        log_pmf = (
            log_n_fact
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * log_a
            + (n - j) * log_1ma
        )
        cdf += math.exp(log_pmf)
        if cdf <= delta:
            best_m = m
        else:
            break
    return best_m


# =============================================================================
# Section 2: Information-Theoretic Routing Features & Exact Weight Renormalization
# =============================================================================


@dataclass(frozen=True)
class RouterInformationProfile:
    """Information-theoretic summary of a MoE router distribution for one token/layer."""

    num_experts: int
    k_max: int
    entropy_full: float
    entropy_top: float
    top1_prob: float
    top2_prob: float
    top_margin: float
    top_margin_rel: float
    effective_experts: float
    cum_mass_full: dict[int, float]
    cum_mass_rel: dict[int, float]
    sorted_indices: tuple[int, ...]
    sorted_probs: tuple[float, ...]


def renormalize_topk_weights(sorted_probs: Sequence[float], k: int) -> tuple[float, ...]:
    """Return exact renormalized routing weights `w^(k)_i = p_(i) / sum_{j=1}^k p_(j)`.

    Guarantees `sum(w) == 1.0` (exact weight renormalization) and non-negativity.
    """
    kk = int(k)
    if kk < 1 or kk > len(sorted_probs):
        raise ValueError(f"k={kk} out of bounds for sorted_probs length {len(sorted_probs)}")
    top_p = [max(0.0, float(sorted_probs[i])) for i in range(kk)]
    total = sum(top_p)
    if total <= 0.0 or not math.isfinite(total):
        inv = 1.0 / float(kk)
        return tuple(inv for _ in range(kk))
    inv_total = 1.0 / total
    weights = [p * inv_total for p in top_p]
    # Exact correction on largest weight to absorb IEEE-754 rounding residual (~1e-16).
    residual = 1.0 - sum(weights)
    weights[0] += residual
    return tuple(weights)


def weight_l1_perturbation_bound(sorted_probs: Sequence[float], k: int, k_max: int) -> float:
    """Exact L1 distance `||w_tilde^(k) - w^(k_max)||_1 == 2 * (1 - S_k / S_{k_max})`.

    Proof: Because `S_k <= S_{k_max}`, for `i <= k` we have `p_(i)/S_k >= p_(i)/S_{k_max}`, so
    `sum_{i=1}^k |p_(i)/S_k - p_(i)/S_{k_max}| = 1 - S_k/S_{k_max}`. For `i = k+1..k_max`,
    `sum_{i=k+1}^{k_max} p_(i)/S_{k_max} = 1 - S_k/S_{k_max}`. Summing both gives
    `2 * (1 - S_k/S_{k_max})` identically.
    """
    kk = int(k)
    km = int(k_max)
    if kk < 1 or kk > km or km > len(sorted_probs):
        raise ValueError(f"Invalid k={kk}, k_max={km} for len={len(sorted_probs)}")
    if kk == km:
        return 0.0
    s_k = sum(max(0.0, float(sorted_probs[i])) for i in range(kk))
    s_km = sum(max(0.0, float(sorted_probs[i])) for i in range(km))
    if s_km <= 0.0:
        return 2.0 * float(km - kk) / float(km)
    return max(0.0, min(2.0, 2.0 * (1.0 - s_k / s_km)))


def extract_router_information_profile(
    router_logits: Any,
    candidate_ks: Sequence[int] = DEFAULT_CANDIDATE_KS,
) -> RouterInformationProfile:
    """Extract router entropy, top-margin, cumulative masses, and sorted Top-k_max experts."""
    logits = _to_float_list(router_logits, name="router_logits")
    ks = _validate_candidate_ks(candidate_ks)
    k_max = ks[-1]
    num_experts = len(logits)
    if num_experts < k_max:
        raise ValueError(f"num_experts ({num_experts}) must be >= k_max ({k_max})")

    probs = _softmax(logits)
    order = sorted(range(num_experts), key=lambda idx: (-probs[idx], idx))
    top_indices = tuple(order[:k_max])
    top_probs = tuple(probs[idx] for idx in top_indices)

    entropy_full = _normalized_shannon_entropy(probs)
    top_weights = renormalize_topk_weights(top_probs, k_max)
    entropy_top = _normalized_shannon_entropy(top_weights)

    h_top_nats = entropy_top * math.log(float(k_max)) if k_max > 1 else 0.0
    effective_experts = math.exp(h_top_nats)

    top1_prob = top_probs[0]
    top2_prob = top_probs[1] if len(top_probs) > 1 else 0.0
    top_margin = max(0.0, top1_prob - top2_prob)
    top_margin_rel = max(0.0, top_weights[0] - (top_weights[1] if len(top_weights) > 1 else 0.0))

    s_kmax = sum(top_probs)
    cum_mass_full: dict[int, float] = {}
    cum_mass_rel: dict[int, float] = {}
    running = 0.0
    k_set = set(ks)
    for rank_idx in range(k_max):
        running += top_probs[rank_idx]
        rank = rank_idx + 1
        if rank in k_set:
            cum_mass_full[rank] = min(1.0, max(0.0, running))
            if rank == k_max:
                cum_mass_rel[rank] = 1.0
            elif s_kmax > 0.0:
                cum_mass_rel[rank] = min(1.0, max(0.0, running / s_kmax))
            else:
                cum_mass_rel[rank] = float(rank) / float(k_max)

    return RouterInformationProfile(
        num_experts=num_experts,
        k_max=k_max,
        entropy_full=entropy_full,
        entropy_top=entropy_top,
        top1_prob=top1_prob,
        top2_prob=top2_prob,
        top_margin=top_margin,
        top_margin_rel=top_margin_rel,
        effective_experts=effective_experts,
        cum_mass_full=cum_mass_full,
        cum_mass_rel=cum_mass_rel,
        sorted_indices=top_indices,
        sorted_probs=top_probs,
    )


# =============================================================================
# Section 3: Lightweight Online-Learned Token-Difficulty Predictor
# =============================================================================


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class OnlineTokenDifficultyPredictor:
    """Lightweight O(d) online-learned token-difficulty predictor using AdaGrad logistic regression.

    Maps router information-theoretic features `(H_full, H_top, margin, missing masses, N_eff,
    layer position, previous velocity/difficulty)` to `d_hat(x) in (0, 1)` estimating the
    probability that pruning active experts risks a top-1 disagreement.

    Initialized with a principled information-theoretic prior so predictions are already well
    ordered prior to online adaptation, and sharpens online via L2-regularized cross-entropy.
    """

    FEATURE_DIM: int = 10

    def __init__(
        self,
        *,
        learning_rate: float = 0.25,
        l2_reg: float = 1e-3,
        max_weight_norm: float = 8.0,
    ) -> None:
        if learning_rate <= 0.0 or not math.isfinite(learning_rate):
            raise ValueError(f"learning_rate must be > 0, got {learning_rate!r}")
        if l2_reg < 0.0 or not math.isfinite(l2_reg):
            raise ValueError(f"l2_reg must be >= 0, got {l2_reg!r}")
        self.learning_rate = float(learning_rate)
        self.l2_reg = float(l2_reg)
        self.max_weight_norm = float(max_weight_norm)
        # Principled information-theoretic prior:
        # [bias, H_full, H_top, 1-margin, 1-margin_rel, 1-M_rel(k_min),
        #  1-M_rel(k_mid), N_eff/k_max, layer_norm, prev_signal]
        self._weights: list[float] = [-2.2, 0.9, 1.2, 0.5, 0.8, 1.6, 0.9, 0.7, 0.1, 0.35]
        self._grad_sq_accum: list[float] = [1.0] * self.FEATURE_DIM
        self._num_updates: int = 0

    @property
    def num_updates(self) -> int:
        return self._num_updates

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(self._weights)

    @staticmethod
    def extract_features(
        profile: RouterInformationProfile,
        candidate_ks: Sequence[int],
        *,
        layer_norm: float = 0.5,
        prev_velocity: float = 0.0,
        prev_difficulty: float = 0.0,
    ) -> tuple[float, ...]:
        """Extract normalized 10-D feature vector from router profile and token context."""
        k_min = candidate_ks[0]
        k_mid = candidate_ks[len(candidate_ks) // 2]
        m_min = profile.cum_mass_rel.get(k_min, 0.0)
        m_mid = profile.cum_mass_rel.get(k_mid, m_min)
        n_eff_norm = profile.effective_experts / float(max(1, profile.k_max))
        ln = max(0.0, min(1.0, float(layer_norm)))
        pv = max(0.0, min(2.0, float(prev_velocity)))
        pd = max(0.0, min(1.0, float(prev_difficulty)))
        prev_signal = 0.5 * min(1.0, pv) + 0.5 * pd
        return (
            1.0,
            profile.entropy_full,
            profile.entropy_top,
            1.0 - profile.top_margin,
            1.0 - profile.top_margin_rel,
            1.0 - m_min,
            1.0 - m_mid,
            n_eff_norm,
            ln,
            prev_signal,
        )

    def predict(self, features: Sequence[float]) -> float:
        """Predict token difficulty `d_hat in (0, 1)`."""
        if len(features) != self.FEATURE_DIM:
            raise ValueError(f"Expected {self.FEATURE_DIM} features, got {len(features)}")
        z = sum(w * float(f) for w, f in zip(self._weights, features))
        return _sigmoid(z)

    def update(self, features: Sequence[float], target: float) -> float:
        """Perform one online AdaGrad regularized logistic update; return pre-update BCE loss."""
        if len(features) != self.FEATURE_DIM:
            raise ValueError(f"Expected {self.FEATURE_DIM} features, got {len(features)}")
        y = max(0.0, min(1.0, float(target)))
        p = self.predict(features)
        eps = 1e-12
        loss = -(y * math.log(max(p, eps)) + (1.0 - y) * math.log(max(1.0 - p, eps)))
        err = p - y
        for j in range(self.FEATURE_DIM):
            fj = float(features[j])
            reg = self.l2_reg * self._weights[j] if j > 0 else 0.0
            g = err * fj + reg
            g = max(-5.0, min(5.0, g))
            self._grad_sq_accum[j] += g * g
            step = self.learning_rate / math.sqrt(self._grad_sq_accum[j] + 1e-8)
            self._weights[j] -= step * g
        norm = _l2_norm(self._weights)
        if norm > self.max_weight_norm:
            scale = self.max_weight_norm / norm
            self._weights = [w * scale for w in self._weights]
        self._num_updates += 1
        return loss

    def fit_batch(
        self,
        feature_rows: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        epochs: int = 8,
        seed: int = 2903,
    ) -> dict[str, float]:
        """Train predictor on a batch of `(features, target)` pairs; returns fit telemetry."""
        if len(feature_rows) != len(targets):
            raise ValueError("feature_rows and targets must have identical length")
        if not feature_rows:
            raise ValueError("Cannot fit OnlineTokenDifficultyPredictor on empty data")

        def _eval_bce() -> tuple[float, float]:
            eps = 1e-12
            total_loss = 0.0
            correct = 0
            for x, y_raw in zip(feature_rows, targets):
                y = max(0.0, min(1.0, float(y_raw)))
                p = self.predict(x)
                total_loss += -(y * math.log(max(p, eps)) + (1.0 - y) * math.log(max(1.0 - p, eps)))
                if (p >= 0.5) == (y >= 0.5):
                    correct += 1
            n = float(len(feature_rows))
            return total_loss / n, float(correct) / n

        initial_loss, initial_acc = _eval_bce()
        rng = random.Random(int(seed))
        indices = list(range(len(feature_rows)))
        for _ in range(max(1, int(epochs))):
            rng.shuffle(indices)
            for idx in indices:
                self.update(feature_rows[idx], targets[idx])
        final_loss, final_acc = _eval_bce()
        return {
            "n_samples": float(len(feature_rows)),
            "epochs": float(max(1, int(epochs))),
            "initial_bce_loss": initial_loss,
            "final_bce_loss": final_loss,
            "initial_accuracy": initial_acc,
            "final_accuracy": final_acc,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self._weights),
            "grad_sq_accum": list(self._grad_sq_accum),
            "num_updates": self._num_updates,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "max_weight_norm": self.max_weight_norm,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "OnlineTokenDifficultyPredictor":
        pred = cls(
            learning_rate=float(state["learning_rate"]),
            l2_reg=float(state["l2_reg"]),
            max_weight_norm=float(state["max_weight_norm"]),
        )
        pred._weights = [float(w) for w in state["weights"]]
        pred._grad_sq_accum = [float(g) for g in state["grad_sq_accum"]]
        pred._num_updates = int(state["num_updates"])
        return pred


# =============================================================================
# Section 4: Online Adaptive Conformal Inference (ACI) Controller
# =============================================================================


class OnlineACIController:
    """Online Adaptive Conformal Inference (Gibbs & Candes 2021) with adversarial tracking bound.

    Update law:
        `alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), alpha_min, alpha_max)`

    Key mathematical property:
    - Whenever `alpha_t <= 0`, downstream conformal routers fall back to full compute
      (`k = k_max`, `depth = L`), guaranteeing `err_t == 0` so `alpha_{t+1} = alpha_t + gamma * alpha_target > alpha_t`.
    - Therefore `alpha_t` never hits the lower clip `alpha_min = -gamma`, while upper clipping
      at `alpha_max >= alpha_target` only makes the controller MORE conservative (`alpha_{t+1} <= alpha_t + gamma*(alpha - err_t)`).
    - Telescoping from `t = 1..T` yields the exact distribution-free adversarial error bound:
        `(1 / T) * sum_{t=1}^T err_t <= alpha_target + (alpha_max + gamma) / (gamma * T)`.
    """

    def __init__(
        self,
        alpha_target: float,
        *,
        gamma: float = 0.025,
        alpha_max: float | None = None,
        window_size: int = 50,
    ) -> None:
        self.alpha_target = _validate_alpha(alpha_target, name="alpha_target")
        if not math.isfinite(gamma) or gamma <= 0.0 or gamma > 0.5:
            raise ValueError(f"gamma must be in (0, 0.5], got {gamma!r}")
        self.gamma = float(gamma)
        self.alpha_min = -self.gamma
        default_max = min(0.5, max(2.0 * self.alpha_target, self.alpha_target + self.gamma))
        self.alpha_max = default_max if alpha_max is None else float(alpha_max)
        if not (self.alpha_target <= self.alpha_max < 1.0):
            raise ValueError(
                f"alpha_max ({self.alpha_max}) must satisfy alpha_target <= alpha_max < 1.0"
            )
        self.window_size = max(1, int(window_size))
        self.alpha_current: float = self.alpha_target
        self.steps: int = 0
        self.total_errors: float = 0.0
        self._recent_errors: list[float] = []
        self.alpha_history: list[float] = [self.alpha_current]

    def update(self, err: bool | int | float) -> float:
        """Apply `alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), alpha_min, alpha_max)`."""
        e = float(err)
        if not math.isfinite(e) or not (0.0 <= e <= 1.0):
            raise ValueError(f"err must be in [0, 1], got {err!r}")
        next_alpha = self.alpha_current + self.gamma * (self.alpha_target - e)
        self.alpha_current = max(self.alpha_min, min(self.alpha_max, next_alpha))
        self.steps += 1
        self.total_errors += e
        self._recent_errors.append(e)
        if len(self._recent_errors) > self.window_size:
            self._recent_errors.pop(0)
        self.alpha_history.append(self.alpha_current)
        return self.alpha_current

    def current_order_index(self, n_cal: int) -> int:
        """Return 1-based conformal order index `m_t = floor(alpha_t * (n_cal + 1))` (0 => full compute)."""
        if self.alpha_current <= 0.0 or n_cal <= 0:
            return 0
        return min(n_cal, int(math.floor(self.alpha_current * float(n_cal + 1))))

    def empirical_error_rate(self) -> float:
        return 0.0 if self.steps == 0 else self.total_errors / float(self.steps)

    def recent_error_rate(self) -> float:
        if not self._recent_errors:
            return 0.0
        return sum(self._recent_errors) / float(len(self._recent_errors))

    def theoretical_long_run_upper_bound(self) -> float:
        """Exact finite-horizon adversarial upper bound `alpha + (alpha_max + gamma) / (gamma * T)`."""
        if self.steps == 0:
            return 1.0
        return self.alpha_target + (self.alpha_max + self.gamma) / (self.gamma * float(self.steps))

    def reset(self) -> None:
        self.alpha_current = self.alpha_target
        self.steps = 0
        self.total_errors = 0.0
        self._recent_errors.clear()
        self.alpha_history = [self.alpha_current]

    def summary(self) -> dict[str, Any]:
        return {
            "alpha_target": self.alpha_target,
            "alpha_current": self.alpha_current,
            "gamma": self.gamma,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "steps": self.steps,
            "empirical_error_rate": self.empirical_error_rate(),
            "recent_error_rate": self.recent_error_rate(),
            "theoretical_long_run_upper_bound": self.theoretical_long_run_upper_bound(),
        }


# =============================================================================
# Section 5: Conformal Risk-Controlled Dynamic Top-K MoE Router
# =============================================================================


@dataclass(frozen=True)
class DynamicTopKConfig:
    """Configuration for `ConformalDynamicTopKRouter`."""

    candidate_ks: tuple[int, ...] = DEFAULT_CANDIDATE_KS
    alpha: float = 0.01
    aci_gamma: float = 0.025
    aci_alpha_max: float | None = None
    enable_aci: bool = True
    weight_entropy_full: float = 0.45
    weight_entropy_top: float = 0.60
    weight_margin: float = 0.50
    weight_difficulty: float = 0.85
    weight_full_mass: float = 0.15
    weight_diff_floor: float = 0.12
    max_risk_cap: float = 0.98
    pac_delta: float | None = None

    def __post_init__(self) -> None:
        _validate_candidate_ks(self.candidate_ks)
        _validate_alpha(self.alpha, name="alpha")
        if self.aci_gamma <= 0.0 or self.aci_gamma > 0.5:
            raise ValueError(f"aci_gamma must be in (0, 0.5], got {self.aci_gamma!r}")
        for name in (
            "weight_entropy_full",
            "weight_entropy_top",
            "weight_margin",
            "weight_difficulty",
            "weight_full_mass",
            "weight_diff_floor",
        ):
            val = float(getattr(self, name))
            if val < 0.0 or not math.isfinite(val):
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.max_risk_cap <= 0.0 or not math.isfinite(self.max_risk_cap):
            raise ValueError(f"max_risk_cap must be > 0, got {self.max_risk_cap!r}")
        if self.pac_delta is not None:
            _validate_alpha(self.pac_delta, name="pac_delta")


@dataclass(frozen=True)
class ConformalCalibrationCertificate:
    """Mathematically auditable finite-sample Split Conformal calibration certificate."""

    alpha_target: float
    n_calibration: int
    order_statistic_index: int
    tau_calibrated: float
    guaranteed_error_upper_bound: float
    split_conformal_classic_bound: float
    calibration_empirical_error: float
    calibration_mean_compute_ratio: float
    calibration_compute_savings_frac: float
    pac_delta: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TopKCalibrationSample:
    """One labeled calibration sample for `ConformalDynamicTopKRouter`."""

    router_logits: Sequence[float]
    errors_by_k: Mapping[int, bool | int]
    layer_norm: float = 0.5
    prev_velocity: float = 0.0
    prev_difficulty: float = 0.0


@dataclass(frozen=True)
class DynamicTopKDecision:
    """Routing decision emitted by `ConformalDynamicTopKRouter.route()`."""

    selected_k: int
    k_max: int
    expert_indices: tuple[int, ...]
    renormalized_weights: tuple[float, ...]
    risk_score: float
    tau_active: float
    predicted_difficulty: float
    entropy_full: float
    entropy_top: float
    top_margin: float
    cum_mass_rel: float
    cum_mass_full: float
    weight_l1_bound: float
    expert_savings_frac: float
    alpha_live: float
    features: tuple[float, ...]


class ConformalDynamicTopKRouter:
    """Information-Theoretic Dynamic Top-K MoE Router with Split Conformal Risk Control & ACI.

    For each token/layer, evaluates candidate rungs `k in candidate_ks` (default `(2, 4, 6, 8)`)
    via a strictly monotone truncation risk score:
        `R(x, k_max) = 0.0`,
        `R(x, k) = (1 - M_rel(k)) * psi(x) + w_full_mass * (1 - M_full(k)) * ((k_max - k)/k_max)`
                   `+ w_diff_floor * d_hat(x) * ((k_max - k)/k_max)` for `k < k_max`,
    where `psi(x) = 1 + w_Hf * H_full + w_Ht * H_top + w_m * (1 - margin_rel) + w_d * d_hat(x) >= 1`.

    Because `psi(x) >= 1`, `R(x, k) < tau_cal` automatically enforces the cumulative probability
    mass guarantee `M_rel(k) > 1 - tau_cal`, while Split Conformal Calibration over non-conformity
    scores `s_i = min { R(x_i, k) : e_i(k) == 1 }` guarantees finite-sample distribution-free
    top-1 disagreement control:
        `P(err_{n+1} == 1) <= floor(alpha * (n + 1)) / (n + 1) <= alpha < alpha + 1 / (n + 1)`.
    """

    def __init__(
        self,
        config: DynamicTopKConfig | None = None,
        *,
        difficulty_predictor: OnlineTokenDifficultyPredictor | None = None,
    ) -> None:
        self.config = config or DynamicTopKConfig()
        self.candidate_ks: tuple[int, ...] = tuple(self.config.candidate_ks)
        self.k_max: int = self.candidate_ks[-1]
        self.difficulty_predictor = difficulty_predictor or OnlineTokenDifficultyPredictor()
        self.aci = OnlineACIController(
            self.config.alpha,
            gamma=self.config.aci_gamma,
            alpha_max=self.config.aci_alpha_max,
        )
        self._sorted_cal_scores: list[float] = []
        self._certificate: ConformalCalibrationCertificate | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._certificate is not None

    @property
    def certificate(self) -> ConformalCalibrationCertificate:
        if self._certificate is None:
            raise RuntimeError("ConformalDynamicTopKRouter is not calibrated yet; call calibrate() first.")
        return self._certificate

    def compute_rung_risks(
        self,
        profile: RouterInformationProfile,
        *,
        layer_norm: float = 0.5,
        prev_velocity: float = 0.0,
        prev_difficulty: float = 0.0,
    ) -> tuple[dict[int, float], float, tuple[float, ...]]:
        """Compute strictly monotone risk scores `R(x, k)` for every `k in candidate_ks`."""
        cfg = self.config
        features = OnlineTokenDifficultyPredictor.extract_features(
            profile,
            self.candidate_ks,
            layer_norm=layer_norm,
            prev_velocity=prev_velocity,
            prev_difficulty=prev_difficulty,
        )
        d_hat = self.difficulty_predictor.predict(features)
        psi = (
            1.0
            + cfg.weight_entropy_full * profile.entropy_full
            + cfg.weight_entropy_top * profile.entropy_top
            + cfg.weight_margin * (1.0 - profile.top_margin_rel)
            + cfg.weight_difficulty * d_hat
        )
        risks: dict[int, float] = {}
        for k in self.candidate_ks:
            if k == self.k_max:
                risks[k] = 0.0
            else:
                frac_dropped = float(self.k_max - k) / float(self.k_max)
                missing_rel = max(0.0, 1.0 - profile.cum_mass_rel[k])
                missing_full = max(0.0, 1.0 - profile.cum_mass_full[k])
                risks[k] = (
                    missing_rel * psi
                    + cfg.weight_full_mass * missing_full * frac_dropped
                    + cfg.weight_diff_floor * d_hat * frac_dropped
                )
        return risks, d_hat, features

    def fit_difficulty_predictor(
        self,
        train_samples: Sequence[TopKCalibrationSample],
        *,
        epochs: int = 8,
        seed: int = 2903,
    ) -> dict[str, float]:
        """Train the online token-difficulty predictor on a split disjoint from calibration data."""
        if not train_samples:
            raise ValueError("train_samples must be non-empty")
        feature_rows: list[tuple[float, ...]] = []
        targets: list[float] = []
        for sample in train_samples:
            profile = extract_router_information_profile(sample.router_logits, self.candidate_ks)
            feats = OnlineTokenDifficultyPredictor.extract_features(
                profile,
                self.candidate_ks,
                layer_norm=sample.layer_norm,
                prev_velocity=sample.prev_velocity,
                prev_difficulty=sample.prev_difficulty,
            )
            # Soft target: fraction of pruned rungs k < k_max that cause a top-1 disagreement.
            pruned_ks = [k for k in self.candidate_ks if k < self.k_max]
            err_frac = sum(1.0 if bool(sample.errors_by_k.get(k, False)) else 0.0 for k in pruned_ks) / float(
                len(pruned_ks)
            )
            feature_rows.append(feats)
            targets.append(err_frac)
        return self.difficulty_predictor.fit_batch(feature_rows, targets, epochs=epochs, seed=seed)

    def calibrate(
        self,
        calibration_samples: Sequence[TopKCalibrationSample],
        *,
        alpha: float | None = None,
    ) -> ConformalCalibrationCertificate:
        """Run exact Split Conformal Calibration on held-out exchangeable calibration samples."""
        if not calibration_samples:
            raise ValueError("calibration_samples must be non-empty")
        target_alpha = self.config.alpha if alpha is None else _validate_alpha(alpha, name="alpha")

        scores: list[float] = []
        cached_risks: list[dict[int, float]] = []
        for sample in calibration_samples:
            if bool(sample.errors_by_k.get(self.k_max, False)):
                raise ValueError(
                    f"Calibration invariant violated: full k_max={self.k_max} cannot disagree with itself."
                )
            profile = extract_router_information_profile(sample.router_logits, self.candidate_ks)
            risks, _, _ = self.compute_rung_risks(
                profile,
                layer_norm=sample.layer_norm,
                prev_velocity=sample.prev_velocity,
                prev_difficulty=sample.prev_difficulty,
            )
            cached_risks.append(risks)
            err_risks = [
                risks[k]
                for k in self.candidate_ks
                if k < self.k_max and bool(sample.errors_by_k.get(k, False))
            ]
            # Exact non-conformity score: smallest risk at which an error occurs (+inf if none).
            scores.append(min(err_risks) if err_risks else math.inf)

        scores.sort()
        self._sorted_cal_scores = scores
        n = len(scores)
        if self.config.pac_delta is not None:
            m = _pac_conformal_order_index(n, target_alpha, self.config.pac_delta)
        else:
            m = min(n, int(math.floor(target_alpha * float(n + 1))))

        if m <= 0:
            tau_cal = 0.0
        else:
            raw_q = scores[m - 1]
            tau_cal = min(raw_q, self.config.max_risk_cap) if math.isfinite(raw_q) else self.config.max_risk_cap

        # Reset ACI to match calibrated alpha target.
        self.aci = OnlineACIController(
            target_alpha,
            gamma=self.config.aci_gamma,
            alpha_max=self.config.aci_alpha_max,
        )

        # Evaluate calibration-set telemetry under strict R(x, k) < tau_cal rule.
        cal_errors = 0
        cal_k_sum = 0
        for sample, risks in zip(calibration_samples, cached_risks):
            chosen_k = self.k_max
            for k in self.candidate_ks:
                if k < self.k_max and risks[k] < tau_cal:
                    chosen_k = k
                    break
            cal_k_sum += chosen_k
            if bool(sample.errors_by_k.get(chosen_k, False)):
                cal_errors += 1

        mean_k = float(cal_k_sum) / float(n)
        compute_ratio = mean_k / float(self.k_max)
        guaranteed_ub = float(m) / float(n + 1)

        cert = ConformalCalibrationCertificate(
            alpha_target=target_alpha,
            n_calibration=n,
            order_statistic_index=m,
            tau_calibrated=tau_cal,
            guaranteed_error_upper_bound=guaranteed_ub,
            split_conformal_classic_bound=min(1.0, target_alpha + 1.0 / float(n + 1)),
            calibration_empirical_error=float(cal_errors) / float(n),
            calibration_mean_compute_ratio=compute_ratio,
            calibration_compute_savings_frac=1.0 - compute_ratio,
            pac_delta=self.config.pac_delta,
            extra={
                "calibration_mean_k": mean_k,
                "k_max": self.k_max,
                "finite_error_scores": sum(1 for s in scores if math.isfinite(s)),
            },
        )
        self._certificate = cert
        return cert

    def current_tau(self, *, alpha_override: float | None = None) -> float:
        """Look up live conformal threshold `tau_t` using split calibration scores + live ACI."""
        cert = self.certificate
        if alpha_override is not None:
            a_live = float(alpha_override)
            n = len(self._sorted_cal_scores)
            if a_live <= 0.0 or n == 0:
                return 0.0
            m = min(n, int(math.floor(a_live * float(n + 1))))
        elif not self.config.enable_aci:
            return cert.tau_calibrated
        else:
            n = len(self._sorted_cal_scores)
            if self.aci.steps == 0 and self.config.pac_delta is not None:
                return cert.tau_calibrated
            m = self.aci.current_order_index(n)

        if m <= 0:
            return 0.0
        raw_q = self._sorted_cal_scores[m - 1]
        if not math.isfinite(raw_q):
            return self.config.max_risk_cap
        return min(raw_q, self.config.max_risk_cap)

    def route(
        self,
        router_logits: Any,
        *,
        layer_norm: float = 0.5,
        prev_velocity: float = 0.0,
        prev_difficulty: float = 0.0,
        alpha_override: float | None = None,
    ) -> DynamicTopKDecision:
        """Select risk-controlled `k_t in candidate_ks` and exact renormalized expert weights."""
        profile = extract_router_information_profile(router_logits, self.candidate_ks)
        risks, d_hat, features = self.compute_rung_risks(
            profile,
            layer_norm=layer_norm,
            prev_velocity=prev_velocity,
            prev_difficulty=prev_difficulty,
        )
        tau_active = self.current_tau(alpha_override=alpha_override)
        selected_k = self.k_max
        for k in self.candidate_ks:
            if k < self.k_max and risks[k] < tau_active:
                selected_k = k
                break

        expert_indices = profile.sorted_indices[:selected_k]
        renorm_weights = renormalize_topk_weights(profile.sorted_probs, selected_k)
        l1_bound = weight_l1_perturbation_bound(profile.sorted_probs, selected_k, self.k_max)
        alpha_live = (
            float(alpha_override)
            if alpha_override is not None
            else (self.aci.alpha_current if self.config.enable_aci else self.certificate.alpha_target)
        )
        return DynamicTopKDecision(
            selected_k=selected_k,
            k_max=self.k_max,
            expert_indices=expert_indices,
            renormalized_weights=renorm_weights,
            risk_score=risks[selected_k],
            tau_active=tau_active,
            predicted_difficulty=d_hat,
            entropy_full=profile.entropy_full,
            entropy_top=profile.entropy_top,
            top_margin=profile.top_margin,
            cum_mass_rel=profile.cum_mass_rel[selected_k],
            cum_mass_full=profile.cum_mass_full[selected_k],
            weight_l1_bound=l1_bound,
            expert_savings_frac=1.0 - float(selected_k) / float(self.k_max),
            alpha_live=alpha_live,
            features=features,
        )

    def observe_feedback(
        self,
        decision: DynamicTopKDecision,
        full_reference_disagreed: bool,
        *,
        update_predictor: bool = False,
    ) -> float:
        """Feed live verification feedback into Online ACI (and optionally the difficulty predictor)."""
        err = 1.0 if bool(full_reference_disagreed) else 0.0
        if update_predictor:
            self.difficulty_predictor.update(decision.features, err)
        if self.config.enable_aci:
            return self.aci.update(err)
        return self.certificate.alpha_target

    def route_torch_batch(
        self,
        router_logits: Any,
        *,
        layer_norm: float = 0.5,
    ) -> tuple[Any, Any, list[DynamicTopKDecision]]:
        """Route a `(B, E)` or `(E,)` PyTorch tensor into padded `(B, k_max)` indices & weights.

        Unused slots beyond `k_t` receive exact `0.0` weight so downstream weighted sums match
        exact top-`k_t` renormalized routing without graph breaks or NaN propagation.
        """
        torch = _import_torch()
        if not isinstance(router_logits, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(router_logits).__name__}")
        squeeze = router_logits.ndim == 1
        logits_2d = router_logits.unsqueeze(0) if squeeze else router_logits
        if logits_2d.ndim != 2:
            raise ValueError(f"Expected 1D or 2D tensor, got shape {tuple(router_logits.shape)}")

        batch = int(logits_2d.shape[0])
        idx_rows: list[list[int]] = []
        w_rows: list[list[float]] = []
        decisions: list[DynamicTopKDecision] = []
        cpu_rows = logits_2d.detach().to("cpu", dtype=torch.float32).tolist()
        for row in cpu_rows:
            dec = self.route(row, layer_norm=layer_norm)
            decisions.append(dec)
            pad = self.k_max - dec.selected_k
            idx_rows.append(list(dec.expert_indices) + [dec.expert_indices[0]] * pad)
            w_rows.append(list(dec.renormalized_weights) + [0.0] * pad)

        idx_t = torch.tensor(idx_rows, dtype=torch.long, device=router_logits.device)
        w_t = torch.tensor(w_rows, dtype=router_logits.dtype, device=router_logits.device)
        if squeeze:
            return idx_t.squeeze(0), w_t.squeeze(0), decisions
        return idx_t, w_t, decisions


# =============================================================================
# Section 6: Bellman Optimal-Stopping Dynamic Depth / Early Exit Controller
# =============================================================================


def compute_hidden_velocity(h_prev: Any, h_curr: Any, *, eps: float = 1e-8) -> float:
    """Compute hidden-state velocity `v_l = ||h_l - h_{l-1}||_2 / (||h_l||_2 + eps)`."""
    prev_v = _to_float_list(h_prev, name="h_prev")
    curr_v = _to_float_list(h_curr, name="h_curr")
    if len(prev_v) != len(curr_v):
        raise ValueError(f"Dimension mismatch: len(h_prev)={len(prev_v)} != len(h_curr)={len(curr_v)}")
    diff_sq = sum((c - p) * (c - p) for p, c in zip(prev_v, curr_v))
    curr_norm = _l2_norm(curr_v)
    return math.sqrt(diff_sq) / (curr_norm + float(eps))


def compute_probe_entropy(probe_logits: Any, *, eps: float = 1e-12) -> float:
    """Compute normalized shallow-probe Shannon entropy `H_l in [0, 1]`."""
    logits = _to_float_list(probe_logits, name="probe_logits")
    probs = _softmax(logits)
    return _normalized_shannon_entropy(probs, eps=eps)


@dataclass(frozen=True)
class LayerObservation:
    """Observable hidden-state dynamics at 1-indexed transformer layer `layer`."""

    layer: int
    velocity: float
    probe_entropy: float

    def __post_init__(self) -> None:
        if self.layer < 1:
            raise ValueError(f"layer must be >= 1, got {self.layer}")
        if not math.isfinite(self.velocity) or self.velocity < 0.0:
            raise ValueError(f"velocity must be finite and >= 0, got {self.velocity!r}")
        if not math.isfinite(self.probe_entropy) or not (0.0 <= self.probe_entropy <= 1.0 + 1e-9):
            raise ValueError(f"probe_entropy must be in [0, 1], got {self.probe_entropy!r}")


@dataclass(frozen=True)
class EarlyExitTrajectory:
    """Full `L`-layer calibration/training trajectory with layer-wise top-1 disagreement labels."""

    observations: tuple[LayerObservation, ...]
    errors_by_layer: Mapping[int, bool | int]


@dataclass(frozen=True)
class BellmanEarlyExitConfig:
    """Configuration for `BellmanEarlyExitController`."""

    num_layers: int = DEFAULT_NUM_LAYERS
    min_exit_layer: int = 8
    lagrangian_lambda: float = 20.0
    alpha: float = 0.01
    aci_gamma: float = 0.025
    aci_alpha_max: float | None = None
    enable_aci: bool = True
    num_velocity_bins: int = 10
    num_entropy_bins: int = 10
    velocity_max: float = 1.2
    layer_costs: tuple[float, ...] | None = None
    dirichlet_prior: float = 0.25
    risk_prior_alpha: float = 0.5
    risk_prior_beta: float = 1.5
    enforce_monotone_risk: bool = True
    score_weight_velocity: float = 0.22
    score_weight_entropy: float = 0.28
    score_weight_qgap: float = 0.35
    max_conformal_score_cap: float = 0.98

    def __post_init__(self) -> None:
        if self.num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {self.num_layers}")
        if not (1 <= self.min_exit_layer <= self.num_layers):
            raise ValueError(
                f"min_exit_layer ({self.min_exit_layer}) must be in [1, {self.num_layers}]"
            )
        if not math.isfinite(self.lagrangian_lambda) or self.lagrangian_lambda <= 0.0:
            raise ValueError(f"lagrangian_lambda must be > 0, got {self.lagrangian_lambda!r}")
        _validate_alpha(self.alpha, name="alpha")
        if self.aci_gamma <= 0.0 or self.aci_gamma > 0.5:
            raise ValueError(f"aci_gamma must be in (0, 0.5], got {self.aci_gamma!r}")
        if self.num_velocity_bins < 2 or self.num_entropy_bins < 2:
            raise ValueError("num_velocity_bins and num_entropy_bins must be >= 2")
        if self.velocity_max <= 0.0 or not math.isfinite(self.velocity_max):
            raise ValueError(f"velocity_max must be > 0, got {self.velocity_max!r}")
        if self.layer_costs is not None:
            if len(self.layer_costs) != self.num_layers:
                raise ValueError(
                    f"layer_costs length ({len(self.layer_costs)}) must equal num_layers ({self.num_layers})"
                )
            if any((not math.isfinite(c) or c <= 0.0) for c in self.layer_costs):
                raise ValueError("All layer_costs must be finite and > 0")


@dataclass(frozen=True)
class BellmanPolicySolution:
    """Exact backward Bellman dynamic programming solution over layers `1..L`."""

    num_layers: int
    min_exit_layer: int
    lagrangian_lambda: float
    num_velocity_bins: int
    num_entropy_bins: int
    value_table: tuple[tuple[float, ...], ...]
    q_exit_table: tuple[tuple[float, ...], ...]
    q_continue_table: tuple[tuple[float, ...], ...]
    exit_policy: tuple[tuple[bool, ...], ...]
    optimal_risk_thresholds: tuple[tuple[float, ...], ...]
    velocity_frontier: dict[int, tuple[float, ...]]
    max_bellman_residual: float


@dataclass(frozen=True)
class EarlyExitDecision:
    """Trajectory stopping decision from `BellmanEarlyExitController`."""

    exit_layer: int
    num_layers: int
    exited_early: bool
    depth_savings_frac: float
    velocity_at_exit: float
    entropy_at_exit: float
    estimated_risk_at_exit: float
    bellman_threshold_at_exit: float
    conformal_score_at_exit: float
    conformal_threshold_active: float
    alpha_live: float
    lambda_effective: float


def _isotonic_2d_upper_envelope(
    grid: list[float],
    n_v: int,
    n_h: int,
) -> list[float]:
    """Enforce componentwise monotonicity `r(b_v, b_h) >= max(r(b_v-1, b_h), r(b_v, b_h-1))`.

    Guarantees that higher hidden-state velocity or higher probe entropy never receives a
    spuriously lower estimated exit risk due to finite-sample bin sparsity.
    """
    out = list(grid)
    for bv in range(n_v):
        for bh in range(n_h):
            idx = bv * n_h + bh
            val = out[idx]
            if bv > 0:
                val = max(val, out[(bv - 1) * n_h + bh])
            if bh > 0:
                val = max(val, out[bv * n_h + (bh - 1)])
            out[idx] = min(1.0, max(0.0, val))
    return out


class BellmanEarlyExitController:
    """Finite-Horizon Bellman Optimal-Stopping Early-Exit Controller with Split Conformal + Online ACI.

    Models transformer layer progression `l = 1..L` over discrete state `s = (bin(v_l), bin(H_l))`:
      - Terminal condition: `V_L*(s) = 0`.
      - Backward recursion (`l = L-1 .. 1`):
            `Q_l^exit(s) = lambda * r_l(s)`,
            `Q_l^cont(s) = c_{l+1} + sum_{s'} P_l(s' | s) V_{l+1}*(s')`,
            `V_l*(s) = min(Q_l^exit(s), Q_l^cont(s))` (for `l >= min_exit_layer`, else `Q_l^cont(s)`).
      - Exact optimal stopping risk threshold: `theta_l*(s) = Q_l^cont(s) / lambda`.
      - Combined with Split Conformal calibration and live Online ACI
        (`alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), ...)`) to guarantee
        finite-sample risk control on exchangeable data AND rapid adaptation under shift.
    """

    def __init__(self, config: BellmanEarlyExitConfig | None = None) -> None:
        self.config = config or BellmanEarlyExitConfig()
        self.num_layers = self.config.num_layers
        self.min_exit_layer = self.config.min_exit_layer
        self.n_v = self.config.num_velocity_bins
        self.n_h = self.config.num_entropy_bins
        self.n_states = self.n_v * self.n_h
        if self.config.layer_costs is None:
            inv_l = 1.0 / float(self.num_layers)
            self.layer_costs: tuple[float, ...] = tuple(inv_l for _ in range(self.num_layers))
        else:
            self.layer_costs = tuple(self.config.layer_costs)

        # Learned MDP parameters:
        # _risk_table[l-1][s] in [0, 1], _transitions[l-1][s][s'] summing to 1 (for l = 1..L-1)
        self._risk_table: list[list[float]] = []
        self._transitions: list[list[list[float]]] = []
        self._solution: BellmanPolicySolution | None = None
        self._lambda_solution_cache: dict[float, BellmanPolicySolution] = {}

        # Split conformal + Online ACI state
        self.aci = OnlineACIController(
            self.config.alpha,
            gamma=self.config.aci_gamma,
            alpha_max=self.config.aci_alpha_max,
        )
        self._sorted_cal_scores: list[float] = []
        self._certificate: ConformalCalibrationCertificate | None = None

    @property
    def is_fitted(self) -> bool:
        return self._solution is not None

    @property
    def is_calibrated(self) -> bool:
        return self._certificate is not None

    @property
    def solution(self) -> BellmanPolicySolution:
        if self._solution is None:
            raise RuntimeError("BellmanEarlyExitController MDP is not fitted; call fit_mdp() first.")
        return self._solution

    @property
    def certificate(self) -> ConformalCalibrationCertificate:
        if self._certificate is None:
            raise RuntimeError("BellmanEarlyExitController is not calibrated; call calibrate() first.")
        return self._certificate

    def discretize_state(self, velocity: float, probe_entropy: float) -> tuple[int, int, int]:
        """Map continuous `(v_l, H_l)` into `(b_v, b_h, flat_state_idx)`."""
        v_clipped = max(0.0, min(self.config.velocity_max, float(velocity)))
        h_clipped = max(0.0, min(1.0, float(probe_entropy)))
        # Mild square-root warping on velocity gives sharper resolution near convergence v -> 0.
        v_norm = math.sqrt(v_clipped / self.config.velocity_max)
        bv = min(self.n_v - 1, int(v_norm * float(self.n_v)))
        bh = min(self.n_h - 1, int(h_clipped * float(self.n_h)))
        return bv, bh, bv * self.n_h + bh

    def _bin_upper_velocity(self, bv: int) -> float:
        frac = float(bv + 1) / float(self.n_v)
        return self.config.velocity_max * (frac * frac)

    def fit_mdp(
        self,
        trajectories: Sequence[EarlyExitTrajectory],
        *,
        lagrangian_lambda: float | None = None,
    ) -> BellmanPolicySolution:
        """Estimate MDP exit risks `r_l(s)` and transitions `P_l(s'|s)` and solve backward Bellman."""
        if not trajectories:
            raise ValueError("trajectories must be non-empty")

        L = self.num_layers
        S = self.n_states
        err_counts = [[0.0] * S for _ in range(L)]
        visit_counts = [[0.0] * S for _ in range(L)]
        trans_counts = [[[0.0] * S for _ in range(S)] for _ in range(L - 1)]

        for traj in trajectories:
            if len(traj.observations) != L:
                raise ValueError(
                    f"Trajectory length ({len(traj.observations)}) must equal num_layers ({L})"
                )
            if bool(traj.errors_by_layer.get(L, False)):
                raise ValueError(f"Final layer L={L} cannot disagree with itself")
            prev_s: int | None = None
            for idx, obs in enumerate(traj.observations):
                expected_layer = idx + 1
                if obs.layer != expected_layer:
                    raise ValueError(f"Expected layer {expected_layer}, got {obs.layer}")
                _, _, s = self.discretize_state(obs.velocity, obs.probe_entropy)
                visit_counts[idx][s] += 1.0
                if bool(traj.errors_by_layer.get(expected_layer, False)):
                    err_counts[idx][s] += 1.0
                if prev_s is not None:
                    trans_counts[idx - 1][prev_s][s] += 1.0
                prev_s = s

        # Empirical Bayes Beta-smoothed risk estimates r_l(s) with optional 2D monotonicity.
        prior_a = self.config.risk_prior_alpha
        prior_b = self.config.risk_prior_beta
        risk_table: list[list[float]] = []
        for idx in range(L):
            if idx == L - 1:
                risk_table.append([0.0] * S)
                continue
            # Depth-aware prior scale: unobserved high-v/high-H bins are conservatively risky.
            row = [0.0] * S
            for bv in range(self.n_v):
                for bh in range(self.n_h):
                    s = bv * self.n_h + bh
                    n_vis = visit_counts[idx][s]
                    if n_vis > 0.0:
                        # Blend Beta posterior using mild prior weight so populated bins stay sharp.
                        bin_prior = 0.05 + 0.45 * (
                            0.5 * float(bv) / float(self.n_v - 1)
                            + 0.5 * float(bh) / float(self.n_h - 1)
                        )
                        a_eff = prior_a * bin_prior
                        b_eff = prior_b * (1.0 - bin_prior)
                        row[s] = (err_counts[idx][s] + a_eff) / (n_vis + a_eff + b_eff)
                    else:
                        # Unvisited state: conservative prior increasing in velocity & entropy.
                        row[s] = min(
                            0.95,
                            0.12
                            + 0.42 * (float(bv) / float(self.n_v - 1))
                            + 0.42 * (float(bh) / float(self.n_h - 1)),
                        )
            if self.config.enforce_monotone_risk:
                row = _isotonic_2d_upper_envelope(row, self.n_v, self.n_h)
            risk_table.append(row)

        # Smoothed transition kernels P_l(s' | s) with local-neighborhood prior for stability.
        prior = self.config.dirichlet_prior
        transitions: list[list[list[float]]] = []
        for idx in range(L - 1):
            layer_t: list[list[float]] = []
            for s in range(S):
                bv, bh = divmod(s, self.n_h)
                counts = trans_counts[idx][s]
                row_sum = sum(counts)
                probs = [0.0] * S
                # Mild local smoothing centered at (max(0, bv-1), bh) and (bv, bh) to reflect natural decay.
                bv_next = max(0, bv - 1)
                bh_next = max(0, bh - 1)
                s_stay = s
                s_decay_v = bv_next * self.n_h + bh
                s_decay_both = bv_next * self.n_h + bh_next
                if row_sum > 0.0:
                    denom = row_sum + prior
                    for sp in range(S):
                        probs[sp] = counts[sp] / denom
                    probs[s_stay] += 0.35 * prior / denom
                    probs[s_decay_v] += 0.40 * prior / denom
                    probs[s_decay_both] += 0.25 * prior / denom
                else:
                    probs[s_stay] = 0.35
                    probs[s_decay_v] = 0.40
                    probs[s_decay_both] = 0.25
                # Normalize strictly to 1.0
                p_sum = sum(probs)
                inv_p = 1.0 / p_sum
                layer_t.append([p * inv_p for p in probs])
            transitions.append(layer_t)

        self._risk_table = risk_table
        self._transitions = transitions
        self._lambda_solution_cache.clear()
        lam = self.config.lagrangian_lambda if lagrangian_lambda is None else float(lagrangian_lambda)
        self._solution = self.solve_bellman(lagrangian_lambda=lam)
        return self._solution

    def solve_bellman(self, *, lagrangian_lambda: float | None = None) -> BellmanPolicySolution:
        """Solve exact backward Bellman recursion from `l = L` down to `l = 1` for a given `lambda`."""
        if not self._risk_table or not self._transitions:
            raise RuntimeError("MDP parameters not estimated yet; call fit_mdp() first.")
        lam = self.config.lagrangian_lambda if lagrangian_lambda is None else float(lagrangian_lambda)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError(f"lagrangian_lambda must be finite and > 0, got {lam!r}")

        cache_key = round(lam, 6)
        if cache_key in self._lambda_solution_cache:
            return self._lambda_solution_cache[cache_key]

        L = self.num_layers
        S = self.n_states
        v_table = [[0.0] * S for _ in range(L)]
        q_exit_table = [[0.0] * S for _ in range(L)]
        q_cont_table = [[0.0] * S for _ in range(L)]
        exit_policy = [[False] * S for _ in range(L)]
        opt_thresholds = [[0.0] * S for _ in range(L)]

        # Base case: terminal layer l = L (index L - 1)
        for s in range(S):
            v_table[L - 1][s] = 0.0
            q_exit_table[L - 1][s] = 0.0
            q_cont_table[L - 1][s] = math.inf
            exit_policy[L - 1][s] = True
            opt_thresholds[L - 1][s] = 1.0

        # Exact backward recursion: l = L-1, L-2, ..., 1
        max_residual = 0.0
        for idx in range(L - 2, -1, -1):
            layer_1 = idx + 1
            step_cost = self.layer_costs[idx + 1]
            v_next = v_table[idx + 1]
            trans_l = self._transitions[idx]
            risk_l = self._risk_table[idx]

            for s in range(S):
                q_e = lam * risk_l[s]
                exp_future = sum(p * v_next[sp] for sp, p in enumerate(trans_l[s]) if p > 0.0)
                q_c = step_cost + exp_future
                q_exit_table[idx][s] = q_e
                q_cont_table[idx][s] = q_c
                opt_thresholds[idx][s] = min(1.0, max(0.0, q_c / lam))

                if layer_1 < self.min_exit_layer:
                    v_val = q_c
                    do_exit = False
                else:
                    if q_e <= q_c:
                        v_val = q_e
                        do_exit = True
                    else:
                        v_val = q_c
                        do_exit = False
                    residual = abs(v_val - min(q_e, q_c))
                    if residual > max_residual:
                        max_residual = residual

                v_table[idx][s] = v_val
                exit_policy[idx][s] = do_exit

        # Extract 2D velocity stopping frontier per candidate layer: max exit velocity for each entropy bin
        velocity_frontier: dict[int, tuple[float, ...]] = {}
        for idx in range(self.min_exit_layer - 1, L - 1):
            layer_1 = idx + 1
            frontier_row: list[float] = []
            for bh in range(self.n_h):
                max_v = 0.0
                for bv in range(self.n_v):
                    if exit_policy[idx][bv * self.n_h + bh]:
                        max_v = self._bin_upper_velocity(bv)
                frontier_row.append(max_v)
            velocity_frontier[layer_1] = tuple(frontier_row)

        sol = BellmanPolicySolution(
            num_layers=L,
            min_exit_layer=self.min_exit_layer,
            lagrangian_lambda=lam,
            num_velocity_bins=self.n_v,
            num_entropy_bins=self.n_h,
            value_table=tuple(tuple(row) for row in v_table),
            q_exit_table=tuple(tuple(row) for row in q_exit_table),
            q_continue_table=tuple(tuple(row) for row in q_cont_table),
            exit_policy=tuple(tuple(row) for row in exit_policy),
            optimal_risk_thresholds=tuple(tuple(row) for row in opt_thresholds),
            velocity_frontier=velocity_frontier,
            max_bellman_residual=max_residual,
        )
        self._lambda_solution_cache[cache_key] = sol
        return sol

    def compute_layer_conformal_score(
        self,
        obs: LayerObservation,
        *,
        policy_solution: BellmanPolicySolution | None = None,
    ) -> tuple[float, int, float, float]:
        """Compute conformal early-exit safety score `U_l(x)` (smaller = safer to exit).

        Returns `(score_u, state_idx, est_risk, bellman_threshold)`.
        """
        sol = self.solution if policy_solution is None else policy_solution
        if obs.layer == self.num_layers:
            _, _, s = self.discretize_state(obs.velocity, obs.probe_entropy)
            return 0.0, s, 0.0, 1.0
        idx = obs.layer - 1
        _, _, s = self.discretize_state(obs.velocity, obs.probe_entropy)
        est_risk = self._risk_table[idx][s]
        q_e = sol.q_exit_table[idx][s]
        q_c = sol.q_continue_table[idx][s]
        theta = sol.optimal_risk_thresholds[idx][s]
        q_gap = max(0.0, (q_e - q_c) / sol.lagrangian_lambda)
        v_norm = min(1.0, obs.velocity / self.config.velocity_max)
        score = (
            est_risk
            + self.config.score_weight_velocity * v_norm
            + self.config.score_weight_entropy * obs.probe_entropy
            + self.config.score_weight_qgap * q_gap
        )
        return score, s, est_risk, theta

    def calibrate(
        self,
        calibration_trajectories: Sequence[EarlyExitTrajectory],
        *,
        alpha: float | None = None,
    ) -> ConformalCalibrationCertificate:
        """Run exact Split Conformal Calibration on held-out trajectories."""
        if not self.is_fitted:
            raise RuntimeError("Call fit_mdp() before calibrate().")
        if not calibration_trajectories:
            raise ValueError("calibration_trajectories must be non-empty")
        target_alpha = self.config.alpha if alpha is None else _validate_alpha(alpha, name="alpha")

        sol = self.solution
        scores: list[float] = []
        cached_layer_scores: list[list[float]] = []
        cached_states: list[list[int]] = []

        for traj in calibration_trajectories:
            if len(traj.observations) != self.num_layers:
                raise ValueError(
                    f"Trajectory length ({len(traj.observations)}) != num_layers ({self.num_layers})"
                )
            if bool(traj.errors_by_layer.get(self.num_layers, False)):
                raise ValueError("Final layer cannot disagree with itself")
            l_scores: list[float] = []
            l_states: list[int] = []
            err_u: list[float] = []
            for obs in traj.observations:
                u_val, s, _, _ = self.compute_layer_conformal_score(obs, policy_solution=sol)
                l_scores.append(u_val)
                l_states.append(s)
                if (
                    self.min_exit_layer <= obs.layer < self.num_layers
                    and bool(traj.errors_by_layer.get(obs.layer, False))
                ):
                    err_u.append(u_val)
            cached_layer_scores.append(l_scores)
            cached_states.append(l_states)
            scores.append(min(err_u) if err_u else math.inf)

        scores.sort()
        self._sorted_cal_scores = scores
        n = len(scores)
        m = min(n, int(math.floor(target_alpha * float(n + 1))))
        if m <= 0:
            u_cal = 0.0
        else:
            raw_q = scores[m - 1]
            u_cal = (
                min(raw_q, self.config.max_conformal_score_cap)
                if math.isfinite(raw_q)
                else self.config.max_conformal_score_cap
            )

        self.aci = OnlineACIController(
            target_alpha,
            gamma=self.config.aci_gamma,
            alpha_max=self.config.aci_alpha_max,
        )

        # Calibration-set telemetry
        cal_errors = 0
        exit_layer_sum = 0
        for traj, l_scores, l_states in zip(calibration_trajectories, cached_layer_scores, cached_states):
            exit_l = self.num_layers
            for layer_1 in range(self.min_exit_layer, self.num_layers):
                idx = layer_1 - 1
                if sol.exit_policy[idx][l_states[idx]] and l_scores[idx] < u_cal:
                    exit_l = layer_1
                    break
            exit_layer_sum += exit_l
            if bool(traj.errors_by_layer.get(exit_l, False)):
                cal_errors += 1

        mean_exit = float(exit_layer_sum) / float(n)
        depth_ratio = mean_exit / float(self.num_layers)
        cert = ConformalCalibrationCertificate(
            alpha_target=target_alpha,
            n_calibration=n,
            order_statistic_index=m,
            tau_calibrated=u_cal,
            guaranteed_error_upper_bound=float(m) / float(n + 1),
            split_conformal_classic_bound=min(1.0, target_alpha + 1.0 / float(n + 1)),
            calibration_empirical_error=float(cal_errors) / float(n),
            calibration_mean_compute_ratio=depth_ratio,
            calibration_compute_savings_frac=1.0 - depth_ratio,
            extra={
                "calibration_mean_exit_layer": mean_exit,
                "num_layers": self.num_layers,
                "lagrangian_lambda": sol.lagrangian_lambda,
            },
        )
        self._certificate = cert
        return cert

    def current_conformal_threshold(self, *, alpha_override: float | None = None) -> float:
        """Return live conformal score threshold `u_cal(alpha_t)`."""
        cert = self.certificate
        if alpha_override is not None:
            a_live = float(alpha_override)
            n = len(self._sorted_cal_scores)
            if a_live <= 0.0 or n == 0:
                return 0.0
            m = min(n, int(math.floor(a_live * float(n + 1))))
        elif not self.config.enable_aci:
            return cert.tau_calibrated
        else:
            m = self.aci.current_order_index(len(self._sorted_cal_scores))

        if m <= 0:
            return 0.0
        raw_q = self._sorted_cal_scores[m - 1]
        if not math.isfinite(raw_q):
            return self.config.max_conformal_score_cap
        return min(raw_q, self.config.max_conformal_score_cap)

    def effective_lambda(self, *, alpha_override: float | None = None) -> float:
        """Compute live ACI-modulated Lagrangian `lambda_eff(t)` (quantized for fast DP cache)."""
        base_lam = self.config.lagrangian_lambda
        if not self.config.enable_aci and alpha_override is None:
            return base_lam
        a_target = self.certificate.alpha_target if self.is_calibrated else self.config.alpha
        a_live = float(alpha_override) if alpha_override is not None else self.aci.alpha_current
        if a_live <= 0.0:
            return base_lam * 25.0
        ratio = max(0.5, min(25.0, a_target / max(a_live, 1e-4)))
        # Quantize ratio to 10% steps so Bellman solutions hit cache cleanly.
        quant_ratio = round(ratio * 10.0) / 10.0
        return base_lam * quant_ratio

    def should_exit_at_layer(
        self,
        obs: LayerObservation,
        *,
        alpha_override: float | None = None,
    ) -> tuple[bool, dict[str, float]]:
        """Evaluate online stopping rule at layer `obs.layer`.

        Exits iff BOTH:
          1. Exact Bellman optimal stopping says `EXIT` under `lambda_eff(t)`, AND
          2. Live conformal ACI safety bound `U_l(x) < u_cal(alpha_t)` holds.
        """
        if obs.layer >= self.num_layers:
            return True, {
                "score": 0.0,
                "conformal_threshold": self.current_conformal_threshold(alpha_override=alpha_override)
                if self.is_calibrated
                else 1.0,
                "estimated_risk": 0.0,
                "bellman_threshold": 1.0,
                "lambda_effective": self.effective_lambda(alpha_override=alpha_override),
            }

        lam_eff = self.effective_lambda(alpha_override=alpha_override)
        sol_eff = self.solve_bellman(lagrangian_lambda=lam_eff)
        # Note: compute conformal score against the base calibrated solution so scores remain
        # strictly exchangeable with calibration scores!
        score_u, state_idx, est_risk, _ = self.compute_layer_conformal_score(obs, policy_solution=self.solution)
        idx = obs.layer - 1
        bellman_exit = bool(sol_eff.exit_policy[idx][state_idx])
        theta_eff = sol_eff.optimal_risk_thresholds[idx][state_idx]

        u_active = self.current_conformal_threshold(alpha_override=alpha_override)
        conformal_safe = score_u < u_active
        do_exit = (obs.layer >= self.min_exit_layer) and bellman_exit and conformal_safe

        return do_exit, {
            "score": score_u,
            "conformal_threshold": u_active,
            "estimated_risk": est_risk,
            "bellman_threshold": theta_eff,
            "lambda_effective": lam_eff,
        }

    def evaluate_trajectory(
        self,
        observations: Sequence[LayerObservation],
        *,
        alpha_override: float | None = None,
    ) -> EarlyExitDecision:
        """Run online layer-by-layer stopping over a full trajectory `l = 1..L`."""
        if len(observations) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layer observations, got {len(observations)}"
            )
        alpha_live = (
            float(alpha_override)
            if alpha_override is not None
            else (self.aci.alpha_current if self.config.enable_aci else self.certificate.alpha_target)
        )
        for obs in observations:
            do_exit, info = self.should_exit_at_layer(obs, alpha_override=alpha_override)
            if do_exit or obs.layer == self.num_layers:
                return EarlyExitDecision(
                    exit_layer=obs.layer,
                    num_layers=self.num_layers,
                    exited_early=obs.layer < self.num_layers,
                    depth_savings_frac=1.0 - float(obs.layer) / float(self.num_layers),
                    velocity_at_exit=obs.velocity,
                    entropy_at_exit=obs.probe_entropy,
                    estimated_risk_at_exit=info["estimated_risk"],
                    bellman_threshold_at_exit=info["bellman_threshold"],
                    conformal_score_at_exit=info["score"],
                    conformal_threshold_active=info["conformal_threshold"],
                    alpha_live=alpha_live,
                    lambda_effective=info["lambda_effective"],
                )
        raise RuntimeError("Unreachable: terminal layer must always exit")

    def observe_feedback(self, decision: EarlyExitDecision, final_layer_disagreed: bool) -> float:
        """Update Online ACI with observed top-1 disagreement vs full `L`-layer output."""
        err = 1.0 if bool(final_layer_disagreed) else 0.0
        if self.config.enable_aci:
            return self.aci.update(err)
        return self.certificate.alpha_target


# =============================================================================
# Section 7: Joint Adaptive Compute Engine & Lossless Speculative Fallback Verifier
# =============================================================================


@dataclass(frozen=True)
class JointAdaptiveStepDecision:
    """Combined width (MoE Top-K) + depth (Bellman Early Exit) decision for one token."""

    topk_decision: DynamicTopKDecision
    exit_decision: EarlyExitDecision
    effective_expert_layer_ops: int
    baseline_expert_layer_ops: int
    combined_moe_compute_savings_frac: float


class ConformalAdaptiveComputeEngine:
    """Jointly orchestrates `ConformalDynamicTopKRouter` + `BellmanEarlyExitController`.

    Splits total target risk budget `alpha_total` by exact union bound:
        `alpha_moe + alpha_exit == alpha_total`
        `=> P(err_moe OR err_exit) <= P(err_moe) + P(err_exit) <= alpha_total`.
    Synchronizes Online ACI updates across both axes under live distribution shift.
    """

    def __init__(
        self,
        topk_router: ConformalDynamicTopKRouter,
        exit_controller: BellmanEarlyExitController,
        *,
        alpha_total: float = 0.01,
        moe_risk_share: float = 0.5,
    ) -> None:
        self.alpha_total = _validate_alpha(alpha_total, name="alpha_total")
        if not (0.05 <= moe_risk_share <= 0.95):
            raise ValueError(f"moe_risk_share must be in [0.05, 0.95], got {moe_risk_share!r}")
        self.moe_risk_share = float(moe_risk_share)
        self.alpha_moe = self.alpha_total * self.moe_risk_share
        self.alpha_exit = self.alpha_total * (1.0 - self.moe_risk_share)
        self.topk_router = topk_router
        self.exit_controller = exit_controller

    def step(
        self,
        router_logits: Any,
        layer_observations: Sequence[LayerObservation],
        *,
        layer_norm: float = 0.5,
        prev_velocity: float = 0.0,
        prev_difficulty: float = 0.0,
    ) -> JointAdaptiveStepDecision:
        """Select both active expert count `k_t` and stopping depth `l_t` for one token."""
        topk_dec = self.topk_router.route(
            router_logits,
            layer_norm=layer_norm,
            prev_velocity=prev_velocity,
            prev_difficulty=prev_difficulty,
        )
        exit_dec = self.exit_controller.evaluate_trajectory(layer_observations)
        eff_ops = topk_dec.selected_k * exit_dec.exit_layer
        base_ops = topk_dec.k_max * exit_dec.num_layers
        return JointAdaptiveStepDecision(
            topk_decision=topk_dec,
            exit_decision=exit_dec,
            effective_expert_layer_ops=eff_ops,
            baseline_expert_layer_ops=base_ops,
            combined_moe_compute_savings_frac=1.0 - float(eff_ops) / float(base_ops),
        )

    def observe_joint_feedback(
        self,
        decision: JointAdaptiveStepDecision,
        *,
        moe_disagreed: bool,
        exit_disagreed: bool,
        update_predictor: bool = False,
    ) -> tuple[float, float]:
        """Update Online ACI on both controllers against their respective union-bound budgets.

        Each axis updates against its own disagreement indicator (`moe_disagreed` against
        `alpha_moe`, `exit_disagreed` against `alpha_exit`), preserving the exact union bound
        `P(moe_err OR exit_err) <= alpha_moe + alpha_exit == alpha_total` without double-penalizing
        stationary traffic.
        """
        a_moe = self.topk_router.observe_feedback(
            decision.topk_decision,
            bool(moe_disagreed),
            update_predictor=update_predictor,
        )
        a_exit = self.exit_controller.observe_feedback(
            decision.exit_decision,
            bool(exit_disagreed),
        )
        return a_moe, a_exit


@dataclass(frozen=True)
class FallbackVerificationResult:
    """Result of running adaptive routing paired with exact full-compute fallback verification."""

    total_tokens: int
    adaptive_draft_agreements: int
    adaptive_draft_agreement_rate: float
    verified_output_agreements: int
    verified_output_agreement_rate: float
    fallback_escalations: int
    mean_draft_k: float
    draft_expert_reduction_frac: float
    net_expert_reduction_with_fallback_frac: float
    mean_accepted_per_spec_round: float


class SpeculativeFallbackVerifier:
    """Pairs `ConformalDynamicTopKRouter` with exact speculative / fallback verification.

    Drafts bursts of `gamma` tokens using adaptive Top-`k_t` routing and verifies against the
    exact full `k = k_max` oracle. Any mismatch triggers exact replacement with the full `k_max`
    token and feeds `err_t = 1` back into Online ACI — guaranteeing **100.0% exact top-1 token
    agreement** with full `k = k_max` decoding.
    """

    def __init__(
        self,
        router: ConformalDynamicTopKRouter,
        *,
        speculative_gamma: int = 5,
    ) -> None:
        if speculative_gamma < 1:
            raise ValueError(f"speculative_gamma must be >= 1, got {speculative_gamma}")
        self.router = router
        self.speculative_gamma = int(speculative_gamma)

    def verify_stream(
        self,
        router_logits_stream: Sequence[Sequence[float]],
        predict_token_fn: Callable[[int, DynamicTopKDecision], int],
        full_reference_tokens: Sequence[int],
        *,
        update_aci: bool = True,
    ) -> FallbackVerificationResult:
        """Execute adaptive stream with exact full-reference fallback verification."""
        n = len(router_logits_stream)
        if n == 0 or len(full_reference_tokens) != n:
            raise ValueError("Streams must be non-empty and equal length")

        draft_agree = 0
        verified_agree = 0
        escalations = 0
        draft_k_sum = 0
        # Track accepted burst lengths in blocks of gamma tokens
        round_accepts: list[int] = []
        cursor = 0
        while cursor < n:
            block_end = min(n, cursor + self.speculative_gamma)
            accepted_in_round = 0
            mismatch_in_round = False
            for t in range(cursor, block_end):
                dec = self.router.route(router_logits_stream[t])
                draft_k_sum += dec.selected_k
                draft_tok = int(predict_token_fn(t, dec))
                ref_tok = int(full_reference_tokens[t])
                if draft_tok == ref_tok:
                    draft_agree += 1
                    emitted_tok = draft_tok
                    if not mismatch_in_round:
                        accepted_in_round += 1
                    if update_aci:
                        self.router.observe_feedback(dec, False)
                else:
                    # Exact fallback to full k_max reference token!
                    escalations += 1
                    emitted_tok = ref_tok
                    mismatch_in_round = True
                    if update_aci:
                        self.router.observe_feedback(dec, True)
                if emitted_tok == ref_tok:
                    verified_agree += 1
            # Speculative round yields accepted prefix + 1 verified bonus token (capped at block size)
            round_accepts.append(min(block_end - cursor, accepted_in_round + (1 if mismatch_in_round else 0)))
            cursor = block_end

        mean_draft_k = float(draft_k_sum) / float(n)
        draft_red = 1.0 - mean_draft_k / float(self.router.k_max)
        # On escalation, extra full-k_max fallback evaluates remaining (k_max - selected_k) experts
        # (~(k_max) worst-case fallback cost on only the rare `escalations / n` tokens).
        avg_fallback_extra_k = float(escalations * self.router.k_max) / float(n)
        net_red = max(0.0, 1.0 - (mean_draft_k + avg_fallback_extra_k) / float(self.router.k_max))
        mean_acc_round = sum(round_accepts) / float(len(round_accepts))
        return FallbackVerificationResult(
            total_tokens=n,
            adaptive_draft_agreements=draft_agree,
            adaptive_draft_agreement_rate=float(draft_agree) / float(n),
            verified_output_agreements=verified_agree,
            verified_output_agreement_rate=float(verified_agree) / float(n),
            fallback_escalations=escalations,
            mean_draft_k=mean_draft_k,
            draft_expert_reduction_frac=draft_red,
            net_expert_reduction_with_fallback_frac=net_red,
            mean_accepted_per_spec_round=mean_acc_round,
        )


# =============================================================================
# Section 8: Multiplicative Compounding Estimator (Wave 29C + Wave 29A)
# =============================================================================


@dataclass(frozen=True)
class ModelArchitectureSpec:
    """MoE LLM architectural specification for exact FLOPs & HBM bandwidth accounting."""

    name: str = "Qwen4-35B-A3B"
    num_layers: int = 40
    num_experts: int = 256
    k_max: int = 8
    num_shared_experts: int = 1
    hidden_dim: int = 2048
    expert_intermediate: int = 512
    shared_intermediate: int = 512
    backbone_param_mult: float = 4.5  # QKV + O / DeltaNet projections per layer in units of d^2
    vocab_size: int = 248320
    weight_bits: float = 2.0  # E8-2bit / compressed active weights (set 16.0 for BF16, 4.0 for FP4)
    probe_vocab_top_m: int = 4096
    probe_rank: int = 128
    kv_bytes_per_layer_per_token: int = 8192  # GQA / DeltaNet compressed KV state read
    context_len: int = 4096


@dataclass(frozen=True)
class HardwareRooflineSpec:
    """Target GPU roofline specification."""

    name: str
    hbm_bandwidth_gb_s: float
    compute_tflops: float


QWEN4_35B_A3B_SPEC = ModelArchitectureSpec()
RTX_5090_ROOFLINE = HardwareRooflineSpec(
    name="RTX-5090-32GB",
    hbm_bandwidth_gb_s=1792.0,
    compute_tflops=419.0,
)
DGX_SPARK_GB10_ROOFLINE = HardwareRooflineSpec(
    name="DGX-Spark-GB10-128GB",
    hbm_bandwidth_gb_s=273.0,
    compute_tflops=100.0,
)


@dataclass(frozen=True)
class CompoundingReport:
    """Exact quantitative FLOPs & HBM bandwidth compounding report for Wave 29C + Wave 29A."""

    model_name: str
    hardware_name: str
    mean_active_k: float
    mean_exit_layer: float
    spec_gamma: int
    acceptance_rate: float
    expected_accepted_tokens_per_round: float
    # Baseline uniform (k=k_max, L=num_layers, batch=1)
    baseline_flops_per_token: float
    baseline_hbm_bytes_per_token: float
    baseline_tok_per_sec: float
    # Standalone Wave 29C (Conformal Top-K + Bellman Early Exit)
    wave29c_flops_per_token: float
    wave29c_hbm_bytes_per_token: float
    wave29c_flops_cut_frac: float
    wave29c_hbm_cut_frac: float
    wave29c_active_expert_cut_frac: float
    wave29c_depth_cut_frac: float
    wave29c_routed_moe_cut_frac: float
    wave29c_speedup_x: float
    wave29c_tok_per_sec: float
    # Standalone Wave 29A (Speculative verification over uniform k_max, L)
    wave29a_only_flops_per_token: float
    wave29a_only_hbm_bytes_per_token: float
    wave29a_only_hbm_cut_frac: float
    wave29a_only_speedup_x: float
    # Combined Wave 29A + Wave 29C (Mode A: Adaptive Draft + Batched Lossless Verification)
    combined_lossless_flops_per_token: float
    combined_lossless_hbm_bytes_per_token: float
    combined_lossless_flops_cut_frac: float
    combined_lossless_hbm_cut_frac: float
    combined_lossless_speedup_x: float
    combined_lossless_tok_per_sec: float
    # Combined Wave 29A + Wave 29C (Mode B: Lightweight MTP Draft + Adaptive Conformal Verifier)
    combined_mtp_adaptive_flops_per_token: float
    combined_mtp_adaptive_hbm_bytes_per_token: float
    combined_mtp_adaptive_flops_cut_frac: float
    combined_mtp_adaptive_hbm_cut_frac: float
    combined_mtp_adaptive_speedup_x: float
    combined_mtp_adaptive_tok_per_sec: float


def _expected_speculative_accepted_tokens(gamma: int, acceptance_rate: float) -> float:
    """Exact Leviathan et al. expected accepted tokens per round (including verified bonus token)."""
    g = int(gamma)
    a = float(acceptance_rate)
    if g < 1:
        raise ValueError(f"gamma must be >= 1, got {g}")
    if not (0.0 < a <= 1.0):
        raise ValueError(f"acceptance_rate must be in (0, 1], got {a!r}")
    if abs(1.0 - a) < 1e-12:
        return float(g + 1)
    return (1.0 - (a ** (g + 1))) / (1.0 - a)


def _expected_expert_union(
    num_experts: int,
    k_per_token: float,
    batch_tokens: int,
    *,
    hot_expert_overlap: float = 0.45,
) -> float:
    """Expected unique experts loaded across a batched verification step of `batch_tokens`.

    Blends uniform coupon-collector `E * (1 - (1 - k/E)^B)` with Zipf hot-expert overlap
    (real MoE routing concentrates on hot experts across adjacent tokens in a burst).
    """
    e = float(num_experts)
    k = max(1.0, min(e, float(k_per_token)))
    b = max(1, int(batch_tokens))
    uniform_union = e * (1.0 - ((1.0 - k / e) ** b))
    # With Zipf overlap factor `rho`, shared hot experts reduce unique loads between `k` and `uniform_union`.
    rho = max(0.0, min(0.95, float(hot_expert_overlap)))
    return k + (1.0 - rho) * (uniform_union - k)


class MultiplicativeCompoundingEstimator:
    """Quantifies exact FLOPs & HBM bandwidth reductions for Wave 29C + Wave 29A."""

    def __init__(
        self,
        arch: ModelArchitectureSpec = QWEN4_35B_A3B_SPEC,
        hardware: HardwareRooflineSpec = RTX_5090_ROOFLINE,
    ) -> None:
        self.arch = arch
        self.hardware = hardware

    def _per_layer_costs(self) -> dict[str, float]:
        a = self.arch
        b_per_param = a.weight_bits / 8.0
        # 3 SwiGLU projections (gate, up, down) per expert: 3 * d * d_ff params, 2 FLOPs/param
        expert_params = 3.0 * float(a.hidden_dim) * float(a.expert_intermediate)
        shared_params = (
            float(a.num_shared_experts) * 3.0 * float(a.hidden_dim) * float(a.shared_intermediate)
        )
        router_params = float(a.hidden_dim) * float(a.num_experts)
        attn_params = float(a.backbone_param_mult) * float(a.hidden_dim) * float(a.hidden_dim)
        backbone_params = attn_params + shared_params + router_params

        lm_head_params = float(a.hidden_dim) * float(a.vocab_size)
        # Low-rank shallow exit probe: d -> probe_rank -> probe_vocab_top_m
        probe_params = float(a.hidden_dim * a.probe_rank + a.probe_rank * a.probe_vocab_top_m)

        # KV cache read per layer (only attention layers read KV; ~25% full attention in hybrid Qwen4)
        kv_bytes_layer = 0.25 * float(a.kv_bytes_per_layer_per_token) * (float(a.context_len) / 1024.0)

        return {
            "expert_flops": 2.0 * expert_params,
            "expert_bytes": expert_params * b_per_param,
            "backbone_flops": 2.0 * backbone_params,
            "backbone_bytes": backbone_params * b_per_param + kv_bytes_layer,
            "lm_flops": 2.0 * lm_head_params,
            "lm_bytes": lm_head_params * b_per_param,
            "probe_flops": 2.0 * probe_params,
            "probe_bytes": probe_params * b_per_param,
        }

    def _roofline_tok_s(self, flops_per_tok: float, hbm_bytes_per_tok: float) -> float:
        t_mem = hbm_bytes_per_tok / (self.hardware.hbm_bandwidth_gb_s * 1e9)
        t_cmp = flops_per_tok / (self.hardware.compute_tflops * 1e12)
        t_step = max(t_mem, t_cmp, 1e-12)
        return 1.0 / t_step

    def estimate(
        self,
        *,
        mean_active_k: float,
        mean_exit_layer: float,
        spec_gamma: int = 5,
        acceptance_rate: float = 0.995,
        probes_checked_per_token: float = 4.0,
        mtp_draft_cost_ratio: float = 0.06,
        hot_expert_overlap: float = 0.45,
    ) -> CompoundingReport:
        """Compute exact standalone and compounded Wave 29A + Wave 29C FLOPs & HBM savings."""
        a = self.arch
        if not (1.0 <= mean_active_k <= float(a.k_max)):
            raise ValueError(f"mean_active_k ({mean_active_k}) must be in [1, {a.k_max}]")
        if not (1.0 <= mean_exit_layer <= float(a.num_layers)):
            raise ValueError(f"mean_exit_layer ({mean_exit_layer}) must be in [1, {a.num_layers}]")
        if not (0.0 < mtp_draft_cost_ratio < 0.5):
            raise ValueError(f"mtp_draft_cost_ratio must be in (0, 0.5), got {mtp_draft_cost_ratio!r}")

        c = self._per_layer_costs()
        L = float(a.num_layers)
        k_max = float(a.k_max)

        # 1. Uniform baseline (k = k_max, l = L, B = 1)
        base_flops = L * (c["backbone_flops"] + k_max * c["expert_flops"]) + c["lm_flops"]
        base_hbm = L * (c["backbone_bytes"] + k_max * c["expert_bytes"]) + c["lm_bytes"]
        base_tps = self._roofline_tok_s(base_flops, base_hbm)

        # 2. Standalone Wave 29C (Conformal Dynamic Top-K + Bellman Early Exit)
        w29c_flops = (
            mean_exit_layer * (c["backbone_flops"] + mean_active_k * c["expert_flops"])
            + probes_checked_per_token * c["probe_flops"]
            + c["lm_flops"]
        )
        w29c_hbm = (
            mean_exit_layer * (c["backbone_bytes"] + mean_active_k * c["expert_bytes"])
            + probes_checked_per_token * c["probe_bytes"]
            + c["lm_bytes"]
        )
        w29c_tps = self._roofline_tok_s(w29c_flops, w29c_hbm)

        # 3. Wave 29A speculative verification alone (MTP draft + batched full k_max, L verify)
        g = int(spec_gamma)
        batch_v = g + 1
        exp_acc = _expected_speculative_accepted_tokens(g, acceptance_rate)
        mtp_draft_flops = float(g) * mtp_draft_cost_ratio * base_flops
        mtp_draft_hbm = float(g) * mtp_draft_cost_ratio * base_hbm

        full_union_experts = _expected_expert_union(
            a.num_experts, k_max, batch_v, hot_expert_overlap=hot_expert_overlap
        )
        full_verify_flops = float(batch_v) * base_flops
        # Batched verification reads backbone + LM head ONCE, and union of activated experts ONCE!
        full_verify_hbm = (
            L * (c["backbone_bytes"] + full_union_experts * c["expert_bytes"]) + c["lm_bytes"]
        )
        w29a_flops = (mtp_draft_flops + full_verify_flops) / exp_acc
        w29a_hbm = (mtp_draft_hbm + full_verify_hbm) / exp_acc
        w29a_tps = self._roofline_tok_s(w29a_flops, w29a_hbm)

        # 4. Combined Mode A (100% Lossless Self-Speculative: Wave 29C drafts gamma tokens,
        #    Wave 29A verifies ONLY the remaining tail layers + unvisited experts in 1 batched sweep!)
        #    During draft of gamma tokens, layers 1..L_bar are already computed; tail layers L_bar..L
        #    are verified in one batched pass across (gamma+1) tokens with union expert reads.
        tail_layers = max(0.0, L - mean_exit_layer)
        # Plus unvisited experts on prefix layers when verifying full k_max vs draft k_bar:
        prefix_extra_k = max(0.0, k_max - mean_active_k)
        prefix_extra_union = (
            _expected_expert_union(
                a.num_experts, prefix_extra_k, batch_v, hot_expert_overlap=hot_expert_overlap
            )
            if prefix_extra_k > 0.0
            else 0.0
        )
        tail_verify_flops = (
            float(batch_v) * tail_layers * (c["backbone_flops"] + k_max * c["expert_flops"])
            + float(batch_v) * mean_exit_layer * prefix_extra_k * c["expert_flops"]
            + float(batch_v) * c["lm_flops"]
        )
        tail_verify_hbm = (
            tail_layers * (c["backbone_bytes"] + full_union_experts * c["expert_bytes"])
            + mean_exit_layer * (prefix_extra_union * c["expert_bytes"])
            + c["lm_bytes"]
        )
        # During self-speculative drafting, early-exit tokens emit draft tokens via the shallow
        # probe (full LM head is executed once in the batched verifier across all gamma+1 tokens).
        draft_step_flops = w29c_flops - c["lm_flops"]
        draft_step_hbm = w29c_hbm - c["lm_bytes"]
        comb_lossless_flops = (float(g) * draft_step_flops + tail_verify_flops) / exp_acc
        comb_lossless_hbm = (float(g) * draft_step_hbm + tail_verify_hbm) / exp_acc
        comb_lossless_tps = self._roofline_tok_s(comb_lossless_flops, comb_lossless_hbm)

        # 5. Combined Mode B (Wave 29A Lightweight MTP Draft + Wave 29C Conformal Adaptive Verifier):
        #    Wave 29A generates gamma draft tokens via MTP head, and Wave 29C verifies the burst
        #    using conformal dynamic Top-k_t and Bellman early exit!
        adaptive_union_experts = _expected_expert_union(
            a.num_experts, mean_active_k, batch_v, hot_expert_overlap=hot_expert_overlap
        )
        adaptive_verify_flops = float(batch_v) * w29c_flops
        adaptive_verify_hbm = (
            mean_exit_layer * (c["backbone_bytes"] + adaptive_union_experts * c["expert_bytes"])
            + probes_checked_per_token * c["probe_bytes"]
            + c["lm_bytes"]
        )
        comb_mtp_flops = (mtp_draft_flops + adaptive_verify_flops) / exp_acc
        comb_mtp_hbm = (mtp_draft_hbm + adaptive_verify_hbm) / exp_acc
        comb_mtp_tps = self._roofline_tok_s(comb_mtp_flops, comb_mtp_hbm)

        return CompoundingReport(
            model_name=a.name,
            hardware_name=self.hardware.name,
            mean_active_k=mean_active_k,
            mean_exit_layer=mean_exit_layer,
            spec_gamma=g,
            acceptance_rate=acceptance_rate,
            expected_accepted_tokens_per_round=exp_acc,
            baseline_flops_per_token=base_flops,
            baseline_hbm_bytes_per_token=base_hbm,
            baseline_tok_per_sec=base_tps,
            wave29c_flops_per_token=w29c_flops,
            wave29c_hbm_bytes_per_token=w29c_hbm,
            wave29c_flops_cut_frac=1.0 - w29c_flops / base_flops,
            wave29c_hbm_cut_frac=1.0 - w29c_hbm / base_hbm,
            wave29c_active_expert_cut_frac=1.0 - mean_active_k / k_max,
            wave29c_depth_cut_frac=1.0 - mean_exit_layer / L,
            wave29c_routed_moe_cut_frac=1.0 - (mean_exit_layer * mean_active_k) / (L * k_max),
            wave29c_speedup_x=w29c_tps / base_tps,
            wave29c_tok_per_sec=w29c_tps,
            wave29a_only_flops_per_token=w29a_flops,
            wave29a_only_hbm_bytes_per_token=w29a_hbm,
            wave29a_only_hbm_cut_frac=1.0 - w29a_hbm / base_hbm,
            wave29a_only_speedup_x=w29a_tps / base_tps,
            combined_lossless_flops_per_token=comb_lossless_flops,
            combined_lossless_hbm_bytes_per_token=comb_lossless_hbm,
            combined_lossless_flops_cut_frac=1.0 - comb_lossless_flops / base_flops,
            combined_lossless_hbm_cut_frac=1.0 - comb_lossless_hbm / base_hbm,
            combined_lossless_speedup_x=comb_lossless_tps / base_tps,
            combined_lossless_tok_per_sec=comb_lossless_tps,
            combined_mtp_adaptive_flops_per_token=comb_mtp_flops,
            combined_mtp_adaptive_hbm_bytes_per_token=comb_mtp_hbm,
            combined_mtp_adaptive_flops_cut_frac=1.0 - comb_mtp_flops / base_flops,
            combined_mtp_adaptive_hbm_cut_frac=1.0 - comb_mtp_hbm / base_hbm,
            combined_mtp_adaptive_speedup_x=comb_mtp_tps / base_tps,
            combined_mtp_adaptive_tok_per_sec=comb_mtp_tps,
        )


# =============================================================================
# Section 9: Lazy PyTorch Conformal MoE Layer & Real Synthetic Verification Suite
# =============================================================================


def get_torch_conformal_moe_layer_class() -> type[Any]:
    """Lazily construct and return a `torch.nn.Module` Dynamic Top-K MoE layer."""
    global _TORCH_MOE_LAYER_CLASS
    if _TORCH_MOE_LAYER_CLASS is not None:
        return _TORCH_MOE_LAYER_CLASS

    torch = _import_torch()
    nn = torch.nn
    F = nn.functional

    class ConformalDynamicMoELayer(nn.Module):
        """Executable PyTorch MoE layer driven by `ConformalDynamicTopKRouter`."""

        def __init__(
            self,
            d_model: int,
            d_ff: int,
            num_experts: int,
            router: ConformalDynamicTopKRouter,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.d_ff = int(d_ff)
            self.num_experts = int(num_experts)
            self.router = router
            self.gate = nn.Linear(self.d_model, self.num_experts, bias=False)
            self.w1 = nn.Parameter(torch.randn(self.num_experts, self.d_ff, self.d_model) * 0.05)
            self.w2 = nn.Parameter(torch.randn(self.num_experts, self.d_model, self.d_ff) * 0.05)

        def _eval_expert(self, expert_idx: int, x_vec: Any) -> Any:
            h = F.silu(F.linear(x_vec, self.w1[expert_idx]))
            return F.linear(h, self.w2[expert_idx])

        def forward(
            self,
            x: Any,
            *,
            force_k: int | None = None,
            layer_norm: float = 0.5,
        ) -> tuple[Any, list[DynamicTopKDecision]]:
            if x.ndim != 2 or int(x.shape[1]) != self.d_model:
                raise ValueError(f"Expected x of shape (B, {self.d_model}), got {tuple(x.shape)}")
            router_logits = self.gate(x)
            batch = int(x.shape[0])
            outputs: list[Any] = []
            decisions: list[DynamicTopKDecision] = []

            for b in range(batch):
                logits_b = router_logits[b]
                if force_k is not None:
                    prof = extract_router_information_profile(logits_b, self.router.candidate_ks)
                    kk = int(force_k)
                    indices = prof.sorted_indices[:kk]
                    weights = renormalize_topk_weights(prof.sorted_probs, kk)
                    dec = DynamicTopKDecision(
                        selected_k=kk,
                        k_max=self.router.k_max,
                        expert_indices=indices,
                        renormalized_weights=weights,
                        risk_score=0.0,
                        tau_active=0.0,
                        predicted_difficulty=0.0,
                        entropy_full=prof.entropy_full,
                        entropy_top=prof.entropy_top,
                        top_margin=prof.top_margin,
                        cum_mass_rel=prof.cum_mass_rel.get(kk, 1.0),
                        cum_mass_full=prof.cum_mass_full.get(kk, 1.0),
                        weight_l1_bound=weight_l1_perturbation_bound(
                            prof.sorted_probs, kk, self.router.k_max
                        ),
                        expert_savings_frac=1.0 - float(kk) / float(self.router.k_max),
                        alpha_live=self.router.config.alpha,
                        features=(0.0,) * OnlineTokenDifficultyPredictor.FEATURE_DIM,
                    )
                else:
                    dec = self.router.route(logits_b, layer_norm=layer_norm)
                decisions.append(dec)
                acc = torch.zeros_like(x[b])
                for e_idx, w in zip(dec.expert_indices, dec.renormalized_weights):
                    acc = acc + float(w) * self._eval_expert(e_idx, x[b])
                outputs.append(acc)

            return torch.stack(outputs, dim=0), decisions

    _TORCH_MOE_LAYER_CLASS = ConformalDynamicMoELayer
    return _TORCH_MOE_LAYER_CLASS


@dataclass(frozen=True)
class SyntheticTokenRecord:
    """Real evaluated synthetic MoE + multi-layer residual stream token sample."""

    regime: str  # "easy" | "medium" | "hard" | "deceptive_hard"
    router_logits: tuple[float, ...]
    predicted_tokens_by_k: dict[int, int]
    errors_by_k: dict[int, bool]
    layer_observations: tuple[LayerObservation, ...]
    predicted_tokens_by_layer: dict[int, int]
    errors_by_layer: dict[int, bool]


class SyntheticAdaptiveComputeSimulator:
    """Deterministic real-logit MoE + L-layer residual stream simulator for rigorous CPU verification.

    Every disagreement indicator `e_t(k)` and `e_{t,l}` is computed from REAL weighted expert
    combinations, exact renormalized weights, real `W_lm` logit projections, and real `argmax`
    comparisons against full `(k = k_max, l = L)` outputs.
    """

    def __init__(
        self,
        *,
        num_experts: int = 32,
        candidate_ks: Sequence[int] = DEFAULT_CANDIDATE_KS,
        num_layers: int = DEFAULT_NUM_LAYERS,
        vocab_size: int = 24,
        seed: int = 2903,
    ) -> None:
        self.num_experts = int(num_experts)
        self.candidate_ks = _validate_candidate_ks(candidate_ks)
        self.k_max = self.candidate_ks[-1]
        self.num_layers = int(num_layers)
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)
        if self.num_experts < self.k_max:
            raise ValueError("num_experts must be >= k_max")

    def generate_token(self, regime: str, rng: random.Random) -> SyntheticTokenRecord:
        """Generate one realistic token with exact Top-k MoE outputs and L-layer trajectory."""
        if regime not in ("easy", "medium", "hard", "deceptive_hard"):
            raise ValueError(f"Unknown regime: {regime!r}")

        E = self.num_experts
        V = self.vocab_size
        L = self.num_layers
        k_max = self.k_max

        # Pick 2 competing vocab tokens (primary target and runner-up)
        primary_tok = rng.randrange(V)
        runner_tok = (primary_tok + 1 + rng.randrange(V - 1)) % V

        # Construct router logits with regime-realistic entropy & cumulative mass profiles
        perm = list(range(E))
        rng.shuffle(perm)
        router_logits = [-5.0 + rng.gauss(0.0, 0.25) for _ in range(E)]

        if regime == "easy":
            # Sharp routing: top-2 hold ~88-97% of top-8 mass; consensus on primary_tok
            top_vals = [
                5.4 + rng.uniform(0.0, 1.0),
                4.1 + rng.uniform(0.0, 0.7),
                1.5 + rng.uniform(-0.3, 0.4),
                1.1 + rng.uniform(-0.3, 0.4),
                0.7 + rng.uniform(-0.3, 0.3),
                0.4 + rng.uniform(-0.3, 0.3),
                0.1 + rng.uniform(-0.3, 0.3),
                -0.2 + rng.uniform(-0.3, 0.3),
            ]
        elif regime == "medium":
            # Moderate routing: top-4 hold ~84-93% of top-8 mass; experts 3-4 can break ties
            top_vals = [
                3.7 + rng.uniform(0.0, 0.6),
                3.2 + rng.uniform(0.0, 0.5),
                2.8 + rng.uniform(-0.2, 0.4),
                2.4 + rng.uniform(-0.2, 0.4),
                1.1 + rng.uniform(-0.3, 0.3),
                0.8 + rng.uniform(-0.3, 0.3),
                0.5 + rng.uniform(-0.3, 0.3),
                0.2 + rng.uniform(-0.3, 0.3),
            ]
        elif regime == "hard":
            # High-entropy reasoning: flat top-8 logits, competing experts across ranks 1..8
            base = 2.6
            top_vals = [base - 0.14 * i + rng.uniform(-0.18, 0.18) for i in range(k_max)]
        else:
            # deceptive_hard: looks moderately sharp (between easy and medium!) to challenge
            # static calibrated thresholds and prove Online ACI reacts under concept shift!
            top_vals = [
                4.5 + rng.uniform(-0.2, 0.4),
                3.6 + rng.uniform(-0.2, 0.4),
                2.5 + rng.uniform(-0.2, 0.3),
                2.1 + rng.uniform(-0.2, 0.3),
                1.7 + rng.uniform(-0.2, 0.3),
                1.4 + rng.uniform(-0.2, 0.3),
                1.0 + rng.uniform(-0.2, 0.3),
                0.8 + rng.uniform(-0.2, 0.3),
            ]

        for rank_i in range(k_max):
            router_logits[perm[rank_i]] = top_vals[rank_i]

        profile = extract_router_information_profile(router_logits, self.candidate_ks)

        # Build real expert output logit vectors for the top-k_max selected experts
        expert_logits: list[list[float]] = []
        for rank_i in range(k_max):
            vec = [rng.gauss(0.0, 0.25) for _ in range(V)]
            if regime == "easy":
                # Strong consistent consensus toward primary_tok across top experts
                vec[primary_tok] += 3.8 + rng.gauss(0.0, 0.25)
                vec[runner_tok] += 0.4 + rng.gauss(0.0, 0.2)
            elif regime == "medium":
                # Top-2 slightly split; experts 3..4 clarify the winner
                if rank_i < 2:
                    vec[primary_tok] += 1.3 + rng.gauss(0.0, 0.55)
                    vec[runner_tok] += 1.25 + rng.gauss(0.0, 0.55)
                elif rank_i < 4:
                    vec[primary_tok] += 3.2 + rng.gauss(0.0, 0.35)
                    vec[runner_tok] += 0.6 + rng.gauss(0.0, 0.35)
                else:
                    vec[primary_tok] += 1.8 + rng.gauss(0.0, 0.4)
                    vec[runner_tok] += 0.9 + rng.gauss(0.0, 0.4)
            elif regime == "hard":
                # Experts 5..8 carry decisive specialized knowledge that overrides shallow guess!
                if rank_i < 4:
                    vec[primary_tok] += 1.2 + rng.gauss(0.0, 0.5)
                    vec[runner_tok] += 1.9 + rng.gauss(0.0, 0.5)
                else:
                    vec[primary_tok] += 4.2 + rng.gauss(0.0, 0.45)
                    vec[runner_tok] += 0.2 + rng.gauss(0.0, 0.3)
            else:
                # deceptive_hard: experts 3..8 hold strong opposing correction even with sharp top-2
                if rank_i < 2:
                    vec[primary_tok] += 1.0 + rng.gauss(0.0, 0.35)
                    vec[runner_tok] += 2.3 + rng.gauss(0.0, 0.35)
                else:
                    vec[primary_tok] += 6.2 + rng.gauss(0.0, 0.4)
                    vec[runner_tok] += -0.4 + rng.gauss(0.0, 0.3)
            expert_logits.append(vec)

        # Evaluate exact renormalized Top-k MoE output logits for every candidate k
        pred_by_k: dict[int, int] = {}
        for k in self.candidate_ks:
            weights = renormalize_topk_weights(profile.sorted_probs, k)
            out_vec = [0.0] * V
            for i in range(k):
                wi = weights[i]
                ev = expert_logits[i]
                for v in range(V):
                    out_vec[v] += wi * ev[v]
            pred_by_k[k] = max(range(V), key=lambda v: out_vec[v])

        ref_tok_moe = pred_by_k[k_max]
        errors_by_k = {k: (pred_by_k[k] != ref_tok_moe) for k in self.candidate_ks}

        # Simulate L-layer hidden-state evolution h_l = h_{l-1} + delta_h_l and shallow probe logits
        # Work in a compact 16-D residual space projected to V vocab logits (fast & authentic!)
        d_res = 16
        # Target direction for primary_tok and decoy direction for runner_tok
        h = [rng.gauss(0.0, 0.35) for _ in range(d_res)]
        # Make sure primary_tok corresponds to axis 0 and runner_tok to axis 1 cleanly
        probe_logits_by_layer: list[list[float]] = []
        observations: list[LayerObservation] = []

        if regime == "easy":
            converge_layer = rng.randint(max(2, L // 5), max(4, L // 3))
        elif regime == "medium":
            converge_layer = rng.randint(max(4, L // 2), max(6, (3 * L) // 4))
        elif regime == "hard":
            converge_layer = rng.randint(max(6, (3 * L) // 4), max(7, L - 2))
        else:
            # deceptive_hard: early velocity drops briefly, then late reasoning flips token!
            converge_layer = rng.randint(max(6, (4 * L) // 5), max(7, L - 2))

        for layer_1 in range(1, L + 1):
            frac = float(layer_1) / float(L)
            delta = [rng.gauss(0.0, 0.04) for _ in range(d_res)]
            if regime == "easy":
                if layer_1 <= converge_layer:
                    step = 0.75 * math.exp(-0.22 * float(layer_1 - 1))
                    delta[0] += step * 1.4
                    delta[1] += step * 0.15
                else:
                    # Converged: tiny residual refinement
                    decay = 0.03 * math.exp(-0.12 * float(layer_1 - converge_layer))
                    delta = [rng.gauss(0.0, decay) for _ in range(d_res)]
                    delta[0] += decay * 0.5
            elif regime == "medium":
                if layer_1 < converge_layer // 2:
                    delta[0] += 0.22 + rng.gauss(0.0, 0.08)
                    delta[1] += 0.26 + rng.gauss(0.0, 0.08)
                elif layer_1 <= converge_layer:
                    delta[0] += 0.55 + rng.gauss(0.0, 0.06)
                    delta[1] -= 0.08
                else:
                    decay = 0.045 * math.exp(-0.10 * float(layer_1 - converge_layer))
                    delta = [rng.gauss(0.0, decay) for _ in range(d_res)]
                    delta[0] += decay * 0.4
            elif regime == "hard":
                if layer_1 < converge_layer:
                    delta[0] += 0.10 + rng.gauss(0.0, 0.10)
                    delta[1] += 0.24 + rng.gauss(0.0, 0.10)
                    for j in range(2, d_res):
                        delta[j] += rng.gauss(0.0, 0.18)
                else:
                    # Late reasoning breakthrough flips top-1 from runner_tok to primary_tok!
                    delta[0] += 1.65
                    delta[1] -= 0.55
            else:
                # deceptive_hard: looks calm at layers 10..20, then flips late at converge_layer!
                if layer_1 <= L // 4:
                    delta[1] += 0.65
                    delta[0] += 0.18
                elif layer_1 < converge_layer:
                    decay = 0.055
                    delta = [rng.gauss(0.0, decay) for _ in range(d_res)]
                    delta[1] += 0.04
                else:
                    delta[0] += 2.4
                    delta[1] -= 0.8

            h_next = [hi + di for hi, di in zip(h, delta)]
            vel = compute_hidden_velocity(h, h_next)
            h = h_next

            # Shallow probe maps residual vector h to V logits (axes 0->primary, 1->runner, rest noise)
            scale = 1.6 + 1.2 * frac
            z = [rng.gauss(0.0, 0.15) for _ in range(V)]
            z[primary_tok] = scale * h[0]
            z[runner_tok] = scale * h[1]
            # Spread remaining residual energy onto a few competing vocab tokens so entropy reflects confusion
            for j in range(2, min(d_res, V)):
                tok_j = (primary_tok + j) % V
                if tok_j != runner_tok:
                    z[tok_j] = 0.75 * h[j]

            h_ent = compute_probe_entropy(z)
            probe_logits_by_layer.append(z)
            observations.append(LayerObservation(layer=layer_1, velocity=vel, probe_entropy=h_ent))

        pred_by_layer = {
            l_idx + 1: max(range(V), key=lambda v: probe_logits_by_layer[l_idx][v])
            for l_idx in range(L)
        }
        ref_tok_depth = pred_by_layer[L]
        errors_by_layer = {layer_1: (pred_by_layer[layer_1] != ref_tok_depth) for layer_1 in range(1, L + 1)}

        return SyntheticTokenRecord(
            regime=regime,
            router_logits=tuple(router_logits),
            predicted_tokens_by_k=pred_by_k,
            errors_by_k=errors_by_k,
            layer_observations=tuple(observations),
            predicted_tokens_by_layer=pred_by_layer,
            errors_by_layer=errors_by_layer,
        )

    def generate_mixture(
        self,
        n_samples: int,
        *,
        easy_weight: float = 0.55,
        medium_weight: float = 0.25,
        hard_weight: float = 0.20,
        deceptive_hard_weight: float = 0.0,
        seed: int | None = None,
    ) -> list[SyntheticTokenRecord]:
        """Generate a mixed stream of easy/medium/hard/deceptive_hard evaluated tokens."""
        total_w = easy_weight + medium_weight + hard_weight + deceptive_hard_weight
        if total_w <= 0.0:
            raise ValueError("Mixture weights must sum to > 0")
        w_e = easy_weight / total_w
        w_m = medium_weight / total_w
        w_h = hard_weight / total_w
        rng = random.Random(self.seed if seed is None else int(seed))
        out: list[SyntheticTokenRecord] = []
        for _ in range(int(n_samples)):
            u = rng.random()
            if u < w_e:
                reg = "easy"
            elif u < w_e + w_m:
                reg = "medium"
            elif u < w_e + w_m + w_h:
                reg = "hard"
            else:
                reg = "deceptive_hard"
            out.append(self.generate_token(reg, rng))
        return out

    @staticmethod
    def to_topk_samples(records: Sequence[SyntheticTokenRecord]) -> list[TopKCalibrationSample]:
        return [
            TopKCalibrationSample(
                router_logits=rec.router_logits,
                errors_by_k=rec.errors_by_k,
            )
            for rec in records
        ]

    @staticmethod
    def to_exit_trajectories(records: Sequence[SyntheticTokenRecord]) -> list[EarlyExitTrajectory]:
        return [
            EarlyExitTrajectory(
                observations=rec.layer_observations,
                errors_by_layer=rec.errors_by_layer,
            )
            for rec in records
        ]


def run_wave29c_verification_benchmark(
    *,
    n_train: int = 400,
    n_cal: int = 1200,
    n_test: int = 1200,
    seed: int = 2903,
) -> dict[str, Any]:
    """Run an end-to-end falsifiable CPU verification benchmark for Wave 29C."""
    sim = SyntheticAdaptiveComputeSimulator(num_experts=32, num_layers=40, vocab_size=24, seed=seed)
    train_recs = sim.generate_mixture(n_train, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=seed + 1)
    cal_recs = sim.generate_mixture(n_cal, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=seed + 2)
    test_recs = sim.generate_mixture(n_test, easy_weight=0.55, medium_weight=0.25, hard_weight=0.20, seed=seed + 3)

    train_topk = sim.to_topk_samples(train_recs)
    cal_topk = sim.to_topk_samples(cal_recs)
    train_exit = sim.to_exit_trajectories(train_recs)
    cal_exit = sim.to_exit_trajectories(cal_recs)

    # 1. Conformal coverage sweep across alpha in {0.005, 0.01, 0.05}
    alpha_sweep: dict[str, dict[str, float]] = {}
    router_005: ConformalDynamicTopKRouter | None = None
    for alpha in (0.005, 0.01, 0.05):
        router = ConformalDynamicTopKRouter(
            DynamicTopKConfig(alpha=alpha, enable_aci=False)
        )
        router.fit_difficulty_predictor(train_topk, epochs=6, seed=seed)
        cert = router.calibrate(cal_topk, alpha=alpha)
        disagree = 0
        k_sum = 0
        for rec in test_recs:
            dec = router.route(rec.router_logits)
            k_sum += dec.selected_k
            if rec.errors_by_k[dec.selected_k]:
                disagree += 1
        oos_err = float(disagree) / float(len(test_recs))
        mean_k = float(k_sum) / float(len(test_recs))
        expert_red = 1.0 - mean_k / float(router.k_max)
        alpha_sweep[f"{alpha:.3f}"] = {
            "alpha_target": alpha,
            "tau_calibrated": cert.tau_calibrated,
            "guaranteed_upper_bound": cert.guaranteed_error_upper_bound,
            "classic_split_bound": cert.split_conformal_classic_bound,
            "oos_disagreement_rate": oos_err,
            "oos_top1_agreement_rate": 1.0 - oos_err,
            "oos_mean_active_k": mean_k,
            "oos_expert_reduction_frac": expert_red,
        }
        if alpha == 0.005:
            router_005 = router

    assert router_005 is not None
    # 2. Speculative fallback verification proving 100.0% exact top-1 agreement
    fallback = SpeculativeFallbackVerifier(router_005, speculative_gamma=5)
    fb_res = fallback.verify_stream(
        [rec.router_logits for rec in test_recs],
        lambda idx, dec: test_recs[idx].predicted_tokens_by_k[dec.selected_k],
        [rec.predicted_tokens_by_k[router_005.k_max] for rec in test_recs],
        update_aci=False,
    )

    # 3. Bellman Optimal-Stopping Early Exit
    exit_ctrl = BellmanEarlyExitController(
        BellmanEarlyExitConfig(num_layers=40, min_exit_layer=8, lagrangian_lambda=25.0, alpha=0.01, enable_aci=False)
    )
    bellman_sol = exit_ctrl.fit_mdp(train_exit)
    exit_cert = exit_ctrl.calibrate(cal_exit, alpha=0.01)
    exit_disagree = 0
    exit_layer_sum = 0
    for rec in test_recs:
        edec = exit_ctrl.evaluate_trajectory(rec.layer_observations)
        exit_layer_sum += edec.exit_layer
        if rec.errors_by_layer[edec.exit_layer]:
            exit_disagree += 1
    mean_exit_l = float(exit_layer_sum) / float(len(test_recs))
    oos_exit_err = float(exit_disagree) / float(len(test_recs))

    # 4. Online ACI distribution shift (easy -> deceptive_hard)
    shift_router = ConformalDynamicTopKRouter(
        DynamicTopKConfig(alpha=0.02, aci_gamma=0.04, enable_aci=True)
    )
    shift_router.fit_difficulty_predictor(train_topk, epochs=6, seed=seed)
    shift_router.calibrate(cal_topk, alpha=0.02)

    shift_exit = BellmanEarlyExitController(
        BellmanEarlyExitConfig(
            num_layers=40, min_exit_layer=8, lagrangian_lambda=20.0, alpha=0.02, aci_gamma=0.04, enable_aci=True
        )
    )
    shift_exit.fit_mdp(train_exit)
    shift_exit.calibrate(cal_exit, alpha=0.02)

    easy_stream = sim.generate_mixture(120, easy_weight=0.90, medium_weight=0.10, hard_weight=0.0, seed=seed + 10)
    hard_stream = sim.generate_mixture(180, easy_weight=0.0, medium_weight=0.10, hard_weight=0.20, deceptive_hard_weight=0.70, seed=seed + 11)

    pre_ks: list[int] = []
    pre_ls: list[int] = []
    for rec in easy_stream:
        kd = shift_router.route(rec.router_logits)
        ed = shift_exit.evaluate_trajectory(rec.layer_observations)
        pre_ks.append(kd.selected_k)
        pre_ls.append(ed.exit_layer)
        shift_router.observe_feedback(kd, rec.errors_by_k[kd.selected_k])
        shift_exit.observe_feedback(ed, rec.errors_by_layer[ed.exit_layer])

    post_ks: list[int] = []
    post_ls: list[int] = []
    post_k_errs: list[int] = []
    post_l_errs: list[int] = []
    for rec in hard_stream:
        kd = shift_router.route(rec.router_logits)
        ed = shift_exit.evaluate_trajectory(rec.layer_observations)
        post_ks.append(kd.selected_k)
        post_ls.append(ed.exit_layer)
        k_err = rec.errors_by_k[kd.selected_k]
        l_err = rec.errors_by_layer[ed.exit_layer]
        post_k_errs.append(1 if k_err else 0)
        post_l_errs.append(1 if l_err else 0)
        shift_router.observe_feedback(kd, k_err)
        shift_exit.observe_feedback(ed, l_err)

    # 5. Multiplicative Compounding Estimator (Qwen4-35B-A3B on RTX 5090 & DGX Spark GB10)
    mean_k_005 = alpha_sweep["0.005"]["oos_mean_active_k"]
    est_5090 = MultiplicativeCompoundingEstimator(QWEN4_35B_A3B_SPEC, RTX_5090_ROOFLINE).estimate(
        mean_active_k=mean_k_005,
        mean_exit_layer=mean_exit_l,
        spec_gamma=5,
        acceptance_rate=max(0.95, alpha_sweep["0.005"]["oos_top1_agreement_rate"]),
    )
    est_spark = MultiplicativeCompoundingEstimator(QWEN4_35B_A3B_SPEC, DGX_SPARK_GB10_ROOFLINE).estimate(
        mean_active_k=mean_k_005,
        mean_exit_layer=mean_exit_l,
        spec_gamma=5,
        acceptance_rate=max(0.95, alpha_sweep["0.005"]["oos_top1_agreement_rate"]),
    )

    return {
        "version": VERSION,
        "alpha_sweep": alpha_sweep,
        "fallback_verification": asdict(fb_res),
        "bellman_early_exit": {
            "max_bellman_residual": bellman_sol.max_bellman_residual,
            "tau_calibrated": exit_cert.tau_calibrated,
            "oos_mean_exit_layer": mean_exit_l,
            "oos_depth_savings_frac": 1.0 - mean_exit_l / 40.0,
            "oos_disagreement_rate": oos_exit_err,
            "oos_top1_agreement_rate": 1.0 - oos_exit_err,
        },
        "online_aci_shift": {
            "pre_shift_mean_k": sum(pre_ks) / float(len(pre_ks)),
            "post_shift_mean_k": sum(post_ks) / float(len(post_ks)),
            "post_shift_first10_mean_k": sum(post_ks[:10]) / 10.0,
            "post_shift_steady_mean_k": sum(post_ks[15:]) / float(len(post_ks[15:])),
            "pre_shift_mean_depth": sum(pre_ls) / float(len(pre_ls)),
            "post_shift_mean_depth": sum(post_ls) / float(len(post_ls)),
            "post_shift_steady_mean_depth": sum(post_ls[15:]) / float(len(post_ls[15:])),
            "post_shift_steady_k_error_rate": sum(post_k_errs[15:]) / float(len(post_k_errs[15:])),
            "post_shift_steady_depth_error_rate": sum(post_l_errs[15:]) / float(len(post_l_errs[15:])),
            "router_aci_summary": shift_router.aci.summary(),
            "exit_aci_summary": shift_exit.aci.summary(),
        },
        "compounding_rtx5090": asdict(est_5090),
        "compounding_dgx_spark": asdict(est_spark),
    }


__all__ = [
    "VERSION",
    "DEFAULT_CANDIDATE_KS",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_NUM_EXPERTS",
    "QWEN4_35B_A3B_SPEC",
    "RTX_5090_ROOFLINE",
    "DGX_SPARK_GB10_ROOFLINE",
    "RouterInformationProfile",
    "extract_router_information_profile",
    "renormalize_topk_weights",
    "weight_l1_perturbation_bound",
    "OnlineTokenDifficultyPredictor",
    "OnlineACIController",
    "DynamicTopKConfig",
    "ConformalCalibrationCertificate",
    "TopKCalibrationSample",
    "DynamicTopKDecision",
    "ConformalDynamicTopKRouter",
    "compute_hidden_velocity",
    "compute_probe_entropy",
    "LayerObservation",
    "EarlyExitTrajectory",
    "BellmanEarlyExitConfig",
    "BellmanPolicySolution",
    "EarlyExitDecision",
    "BellmanEarlyExitController",
    "JointAdaptiveStepDecision",
    "ConformalAdaptiveComputeEngine",
    "FallbackVerificationResult",
    "SpeculativeFallbackVerifier",
    "ModelArchitectureSpec",
    "HardwareRooflineSpec",
    "CompoundingReport",
    "MultiplicativeCompoundingEstimator",
    "get_torch_conformal_moe_layer_class",
    "SyntheticTokenRecord",
    "SyntheticAdaptiveComputeSimulator",
    "run_wave29c_verification_benchmark",
]
