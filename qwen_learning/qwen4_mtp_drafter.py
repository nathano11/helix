"""Native Qwen4 MTP (multi-token prediction) drafter for lossless speculative decoding.

Qwen4-35B-A3B ships one native MTP block (`mtp.*` in the HF checkpoint, `nextn` in GGUF). It is a
full-attention (QSA) MoE decoder layer with hyper-connections, fed by the trunk's hc-wide residual
*before* the final `hyper_connection_mixer`:

    e_n   = RMSNorm(embed(x_{t+1}); pre_fc_norm_embedding)            # [H]
    h_n   = RMSNorm_per_stream(h_t^{hc}; pre_fc_norm_hidden)          # [hc, H]
    res   = fc_embedding(e_n)[None] + fc_hidden(h_n)                  # [hc, H]  (= eh_proj([e; h_s]))
    res   = res + inject(attn(mix(res)))                              # attn hyper-connection
    res   = res + inject(moe(mix(res)))                               # mlp hyper-connection
    h'    = hyper_connection_mixer_mtp(res)                           # [H] -> shared lm_head
    logits(x_{t+2}) = lm_head(h'),   and `res` is the next draft step's `h^{hc}`.

The draft is only a *proposal*: every drafted token is verified by the target model in one batched
tree forward, so output quality is untouched (greedy: token-identical; T>0: exact target law, because
drafts are deterministic functions of the context and the verifier samples from the target itself).

The MTP attention runs dense over a sliding window of at most `window` (default 2048) MTP-KV rows.
Qwen4's QSA indexer selects every token while `kv_len <= indexer_budget (2048) + compress_ratio - 1`,
so within that window dense attention is bit-for-bit the same selection as QSA.

All heavy imports are lazy; the module is importable without torch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

MTP_HEAD_FILENAME = "mtp_head.safetensors"
MTP_HEAD_MANIFEST = "mtp_head.json"
MTP_HEAD_FORMAT = "helix.qwen4_mtp_head.v1"
MTP_KEY_MARKERS: tuple[str, ...] = ("mtp.", "nextn", "eh_proj", "enorm", "hnorm", "shared_head")

# Keys (relative to the `mtp.` prefix) the block needs. Expert tensors may be FP8 + `_scale`.
MTP_REQUIRED_KEYS: tuple[str, ...] = (
    "fc_embedding.weight",
    "fc_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
    "layers.0.attn_hyper_connection.hc_norm.weight",
    "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "layers.0.attn_hyper_connection.block_inject_weight.weight",
    "layers.0.mlp_hyper_connection.hc_norm.weight",
    "layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "layers.0.self_attn.q_proj.weight",
    "layers.0.self_attn.k_proj.weight",
    "layers.0.self_attn.v_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
    "layers.0.mlp.gate.weight",
    "layers.0.mlp.experts.gate_up_proj",
    "layers.0.mlp.experts.down_proj",
    "layers.0.mlp.shared_expert.gate_proj.weight",
    "layers.0.mlp.shared_expert.up_proj.weight",
    "layers.0.mlp.shared_expert.down_proj.weight",
    "layers.0.mlp.shared_expert_gate.weight",
)


def _torch() -> Any:
    import torch

    return torch


def is_mtp_key(key: str) -> bool:
    """True for any tensor name that belongs to a native MTP / NextN head."""
    k = str(key)
    return k.startswith("mtp.") or any(m in k for m in MTP_KEY_MARKERS[1:])


def find_mtp_keys_in_index(index_path: str | Path) -> list[str]:
    """Return MTP tensor names listed in a `model.safetensors.index.json` (header-only, no tensor IO)."""
    p = Path(index_path)
    if not p.is_file():
        return []
    try:
        wm = json.loads(p.read_text(encoding="utf-8")).get("weight_map") or {}
    except Exception:
        return []
    return sorted(k for k in wm if is_mtp_key(k))


def locate_mtp_head(model_dir: str | Path | None) -> Path | None:
    """Return `<model_dir>/mtp_head.safetensors` when present, else None (clean fallback)."""
    if model_dir is None:
        return None
    p = Path(model_dir) / MTP_HEAD_FILENAME
    return p if p.is_file() else None


# =============================================================================
# Config
# =============================================================================
@dataclass
class Qwen4MTPConfig:
    hidden_size: int = 2048
    hc_count: int = 4
    hc_lowrank: int = 256
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    norm_topk_prob: bool = True
    vocab_size: int = 248320

    @classmethod
    def from_text_config(cls, cfg: Any) -> "Qwen4MTPConfig":
        """Build from a HF `Qwen4MoeTextConfig`, a flat text-config dict, or a full config dict."""
        if isinstance(cfg, dict):
            src = dict(cfg.get("text_config") or cfg)

            def get(name: str, default: Any) -> Any:
                return src.get(name, default)
        else:
            def get(name: str, default: Any) -> Any:
                return getattr(cfg, name, default)

        rope = get("rope_parameters", None) or {}
        mtp_cfg = get("mtp", None) or {}
        theta = float(
            (mtp_cfg.get("rope_theta") if isinstance(mtp_cfg, dict) else None)
            or (rope.get("rope_theta") if isinstance(rope, dict) else None)
            or get("rope_theta", 10_000_000.0)
        )
        prf = float(
            (rope.get("partial_rotary_factor") if isinstance(rope, dict) else None)
            or get("partial_rotary_factor", 0.25)
        )
        d = cls()
        return cls(
            hidden_size=int(get("hidden_size", d.hidden_size)),
            hc_count=int(get("hc_count", d.hc_count)),
            hc_lowrank=int(get("hc_lowrank", d.hc_lowrank)),
            num_attention_heads=int(get("num_attention_heads", d.num_attention_heads)),
            num_key_value_heads=int(get("num_key_value_heads", d.num_key_value_heads)),
            head_dim=int(get("head_dim", d.head_dim) or d.head_dim),
            partial_rotary_factor=prf,
            rope_theta=theta,
            num_experts=int(get("num_experts", d.num_experts)),
            num_experts_per_tok=int(get("num_experts_per_tok", d.num_experts_per_tok)),
            moe_intermediate_size=int(get("moe_intermediate_size", d.moe_intermediate_size)),
            shared_expert_intermediate_size=int(
                get("shared_expert_intermediate_size", d.shared_expert_intermediate_size)
            ),
            rms_norm_eps=float(get("rms_norm_eps", d.rms_norm_eps)),
            norm_topk_prob=bool(get("norm_topk_prob", d.norm_topk_prob)),
            vocab_size=int(get("vocab_size", d.vocab_size)),
        )


def config_has_mtp(cfg: Any) -> bool:
    """True when the model config declares >= 1 native MTP layer."""
    if isinstance(cfg, dict):
        src = dict(cfg.get("text_config") or cfg)
        n = src.get("num_mtp_layers") or src.get("mtp_num_hidden_layers") or 0
    else:
        n = getattr(cfg, "num_mtp_layers", None) or getattr(cfg, "mtp_num_hidden_layers", None) or 0
    try:
        return int(n) >= 1
    except Exception:
        return False


# =============================================================================
# Functional primitives (match `transformers.models.qwen4_moe` numerics)
# =============================================================================
def qwen4_rmsnorm(x: Any, weight: Any, eps: float, group_size: int | None = None) -> Any:
    """Zero-centred Qwen4 RMSNorm: `norm(x.float()) * (1 + w)`, optionally per `group_size` stream."""
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, int(group_size))
    out = xf * _torch().rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.to(dtype=x.dtype)


def _rotate_half(x: Any) -> Any:
    torch = _torch()
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_partial_rope(x: Any, cos: Any, sin: Any) -> Any:
    """x: [T, heads, D]; cos/sin: [T, rot]. Rotates the first `rot` dims (rotate-half convention)."""
    torch = _torch()
    rot = int(cos.shape[-1])
    c = cos[:, None, :].to(dtype=x.dtype)
    s = sin[:, None, :].to(dtype=x.dtype)
    xr, xp = x[..., :rot], x[..., rot:]
    return torch.cat([(xr * c) + (_rotate_half(xr) * s), xp], dim=-1)


# =============================================================================
# MTP block
# =============================================================================
class Qwen4MTPHead:
    """Stateful functional MTP block with its own sliding-window KV cache.

    `forward(tok_emb, h_hc, positions)` consumes `T` (token-embedding, trunk hc-residual) pairs and
    returns `(out_hc [T, hc*H], head_hidden [T, H])`. KV rows are appended; `truncate(n)` rolls back.
    """

    def __init__(
        self,
        cfg: Qwen4MTPConfig,
        tensors: dict[str, Any],
        *,
        device: Any = "cpu",
        dtype: Any = None,
        prefix: str = "mtp.",
        window: int = 2048,
        slack: int = 256,
    ) -> None:
        torch = _torch()
        self.cfg = cfg
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.dtype = dtype if dtype is not None else torch.float32
        self.window = max(8, int(window))
        self.slack = max(8, int(slack))
        missing = [k for k in MTP_REQUIRED_KEYS if (prefix + k) not in tensors]
        if missing:
            raise KeyError(f"MTP head is missing {len(missing)} tensors, e.g. {missing[:4]}")

        def w(name: str) -> Any:
            return tensors[prefix + name].to(device=self.device, dtype=self.dtype).contiguous()

        self.fc_embedding = w("fc_embedding.weight")
        self.fc_hidden = w("fc_hidden.weight")
        self.pre_fc_norm_embedding = w("pre_fc_norm_embedding.weight")
        self.pre_fc_norm_hidden = w("pre_fc_norm_hidden.weight")
        self.hc_head = self._load_hc(w, "hyper_connection_mixer.", combine=False)
        self.hc_attn = self._load_hc(w, "layers.0.attn_hyper_connection.", combine=True)
        self.hc_mlp = self._load_hc(w, "layers.0.mlp_hyper_connection.", combine=True)
        self.q_proj = w("layers.0.self_attn.q_proj.weight")
        self.k_proj = w("layers.0.self_attn.k_proj.weight")
        self.v_proj = w("layers.0.self_attn.v_proj.weight")
        self.o_proj = w("layers.0.self_attn.o_proj.weight")
        self.q_norm = w("layers.0.self_attn.q_norm.weight")
        self.k_norm = w("layers.0.self_attn.k_norm.weight")
        self.router = w("layers.0.mlp.gate.weight")
        self.sh_gate = w("layers.0.mlp.shared_expert.gate_proj.weight")
        self.sh_up = w("layers.0.mlp.shared_expert.up_proj.weight")
        self.sh_down = w("layers.0.mlp.shared_expert.down_proj.weight")
        self.sh_expert_gate = w("layers.0.mlp.shared_expert_gate.weight")
        # Experts: BF16/FP32 dense, or FP8 e4m3 + per-output-row float32 scales (extractor default).
        gu_key = prefix + "layers.0.mlp.experts.gate_up_proj"
        dn_key = prefix + "layers.0.mlp.experts.down_proj"
        self.experts_gate_up, self.experts_gate_up_scale = self._load_expert(tensors, gu_key)
        self.experts_down, self.experts_down_scale = self._load_expert(tensors, dn_key)

        rot = int(cfg.head_dim * cfg.partial_rotary_factor)
        self.rot_dim = max(2, rot - (rot % 2))
        self.inv_freq = 1.0 / (
            float(cfg.rope_theta)
            ** (torch.arange(0, self.rot_dim, 2, dtype=torch.float32, device=self.device) / float(self.rot_dim))
        )
        cap = self.window + self.slack
        self._k = torch.zeros((cfg.num_key_value_heads, cap, cfg.head_dim), dtype=self.dtype, device=self.device)
        self._v = torch.zeros_like(self._k)
        self.length = 0

    # ---------------------------------------------------------------- loading
    @staticmethod
    def _load_hc(w: Callable[[str], Any], p: str, *, combine: bool) -> dict[str, Any]:
        d = {
            "norm": w(p + "hc_norm.weight"),
            "down": w(p + "input_mix_weight_down.weight"),
            "up": w(p + "input_mix_weight_up.weight"),
        }
        if combine:
            d["inject"] = w(p + "block_inject_weight.weight")
        return d

    def _load_expert(self, tensors: dict[str, Any], key: str) -> tuple[Any, Any]:
        torch = _torch()
        t = tensors[key]
        sc = tensors.get(key + "_scale")
        fp8 = getattr(torch, "float8_e4m3fn", None)
        if sc is not None and fp8 is not None and t.dtype == fp8:
            return t.to(device=self.device).contiguous(), sc.to(device=self.device, dtype=torch.float32).contiguous()
        if sc is not None:
            t = t.float() * sc.float()[..., None]
        return t.to(device=self.device, dtype=self.dtype).contiguous(), None

    def resident_bytes(self) -> int:
        tot = 0
        for v in self.__dict__.values():
            if hasattr(v, "element_size") and hasattr(v, "numel"):
                tot += int(v.element_size()) * int(v.numel())
            elif isinstance(v, dict):
                for t in v.values():
                    if hasattr(t, "element_size"):
                        tot += int(t.element_size()) * int(t.numel())
        return tot

    # ------------------------------------------------------------------ cache
    def reset(self) -> None:
        self.length = 0

    def truncate(self, n: int) -> None:
        self.length = max(0, min(int(n), self.length))

    def _make_room(self, t_new: int) -> None:
        cap = int(self._k.shape[1])
        if self.length + t_new <= cap:
            return
        keep = max(0, min(self.length, self.window - t_new))
        if keep > 0:
            src0 = self.length - keep
            self._k[:, :keep].copy_(self._k[:, src0 : self.length].clone())
            self._v[:, :keep].copy_(self._v[:, src0 : self.length].clone())
        self.length = keep

    # ---------------------------------------------------------------- compute
    def _hc_mix(self, p: dict[str, Any], x: Any) -> tuple[Any, Any]:
        torch = _torch()
        hc = self.cfg.hc_count
        hd = self.cfg.hidden_size
        xn = qwen4_rmsnorm(x, p["norm"], self.cfg.rms_norm_eps, group_size=hd)
        mw = torch.nn.functional.silu((xn @ p["down"].t()) / hc)
        mw = torch.sigmoid(mw @ p["up"].t()).unflatten(-1, (hc, hd))
        mixed = (mw * xn.unflatten(-1, (hc, hd))).mean(dim=-2)
        inj = None
        if "inject" in p:
            inj = 2.0 * torch.sigmoid((xn @ p["inject"].t()) / hc)
        return mixed, inj

    @staticmethod
    def _hc_combine(res: Any, y: Any, inj: Any) -> Any:
        return res + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    def _attention(self, x: Any, positions: Any) -> Any:
        torch = _torch()
        cfg = self.cfg
        t = int(x.shape[0])
        nh, nkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qg = (x @ self.q_proj.t()).view(t, nh, 2 * d)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(t, nh * d)
        q = qwen4_rmsnorm(q, self.q_norm, cfg.rms_norm_eps)
        k = qwen4_rmsnorm((x @ self.k_proj.t()).view(t, nkv, d), self.k_norm, cfg.rms_norm_eps)
        v = (x @ self.v_proj.t()).view(t, nkv, d)
        freqs = positions.to(device=self.device, dtype=torch.float32)[:, None] * self.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        q = _apply_partial_rope(q, cos, sin)
        k = _apply_partial_rope(k, cos, sin)

        self._make_room(t)
        l0 = self.length
        self._k[:, l0 : l0 + t].copy_(k.transpose(0, 1))
        self._v[:, l0 : l0 + t].copy_(v.transpose(0, 1))
        self.length = l0 + t
        keys = self._k[:, : self.length]
        vals = self._v[:, : self.length]
        rep = nh // nkv
        if rep > 1:
            keys = keys.repeat_interleave(rep, dim=0)
            vals = vals.repeat_interleave(rep, dim=0)
        qh = q.transpose(0, 1)  # [nh, t, d]
        scores = torch.matmul(qh.float(), keys.float().transpose(-1, -2)) * (float(d) ** -0.5)
        if t > 1:
            kv_idx = torch.arange(self.length, device=self.device)
            q_idx = torch.arange(l0, l0 + t, device=self.device)
            mask = kv_idx[None, :] > q_idx[:, None]
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(dtype=vals.dtype)
        out = torch.matmul(probs, vals).transpose(0, 1).reshape(t, nh * d)
        out = out * torch.sigmoid(gate)
        return out @ self.o_proj.t()

    def _expert_w(self, which: str, idx: Any) -> Any:
        if which == "gu":
            w, s = self.experts_gate_up, self.experts_gate_up_scale
        else:
            w, s = self.experts_down, self.experts_down_scale
        sel = w[idx]
        if s is None:
            return sel
        return (sel.float() * s[idx].unsqueeze(-1)).to(dtype=self.dtype)

    def _moe(self, x: Any) -> Any:
        torch = _torch()
        cfg = self.cfg
        f = torch.nn.functional
        t = int(x.shape[0])
        r_logits = x @ self.router.t()
        r_probs = torch.softmax(r_logits, dim=-1, dtype=torch.float32)
        top_v, top_i = torch.topk(r_probs, cfg.num_experts_per_tok, dim=-1)
        if cfg.norm_topk_prob:
            top_v = top_v / top_v.sum(dim=-1, keepdim=True)
        top_v = top_v.to(dtype=x.dtype)
        k = cfg.num_experts_per_tok
        if t * k <= 64:
            # Gather path: no host sync, constant shapes (decode / draft steps).
            flat_i = top_i.reshape(-1)
            w_gu = self._expert_w("gu", flat_i)  # [t*k, 2I, H]
            w_dn = self._expert_w("dn", flat_i)  # [t*k, H, I]
            xr = x.repeat_interleave(k, dim=0).unsqueeze(-1)  # [t*k, H, 1]
            gu = torch.bmm(w_gu, xr).squeeze(-1)
            g, u = gu.chunk(2, dim=-1)
            hmid = (f.silu(g) * u).unsqueeze(-1)
            y = torch.bmm(w_dn, hmid).squeeze(-1).view(t, k, -1)
            routed = (y * top_v.unsqueeze(-1)).sum(dim=1)
        else:
            routed = torch.zeros_like(x)
            for e in torch.unique(top_i).tolist():
                rows, slots = torch.where(top_i == int(e))
                e_t = torch.tensor([int(e)], device=self.device)
                w_gu = self._expert_w("gu", e_t)[0]
                w_dn = self._expert_w("dn", e_t)[0]
                g, u = (x[rows] @ w_gu.t()).chunk(2, dim=-1)
                y = (f.silu(g) * u) @ w_dn.t()
                routed.index_add_(0, rows, (y * top_v[rows, slots, None]).to(routed.dtype))
        sh = (f.silu(x @ self.sh_gate.t()) * (x @ self.sh_up.t())) @ self.sh_down.t()
        sh = torch.sigmoid(x @ self.sh_expert_gate.t()) * sh
        return routed + sh

    def forward(self, tok_emb: Any, h_hc: Any, positions: Any) -> tuple[Any, Any]:
        """Run the MTP block on `T` pairs; appends `T` KV rows. Returns `(out_hc, head_hidden)`."""
        torch = _torch()
        cfg = self.cfg
        hd, hc = cfg.hidden_size, cfg.hc_count
        e = tok_emb.to(device=self.device, dtype=self.dtype).reshape(-1, hd)
        h = h_hc.to(device=self.device, dtype=self.dtype).reshape(-1, hc * hd)
        if int(e.shape[0]) != int(h.shape[0]):
            raise ValueError(f"tok_emb rows {int(e.shape[0])} != h_hc rows {int(h.shape[0])}")
        t = int(e.shape[0])
        if t > self.slack:
            outs_hc, outs_hh = [], []
            for s0 in range(0, t, self.slack):
                s1 = min(t, s0 + self.slack)
                o_hc, o_hh = self.forward(e[s0:s1], h[s0:s1], positions[s0:s1])
                outs_hc.append(o_hc)
                outs_hh.append(o_hh)
            return torch.cat(outs_hc, dim=0), torch.cat(outs_hh, dim=0)
        e_n = qwen4_rmsnorm(e, self.pre_fc_norm_embedding, cfg.rms_norm_eps)
        h_n = qwen4_rmsnorm(h, self.pre_fc_norm_hidden, cfg.rms_norm_eps, group_size=hd)
        res = (e_n @ self.fc_embedding.t()).unsqueeze(-2) + (h_n.view(t, hc, hd) @ self.fc_hidden.t())
        res = res.flatten(-2)
        mixed, inj = self._hc_mix(self.hc_attn, res)
        res = self._hc_combine(res, self._attention(mixed, positions), inj)
        mixed, inj = self._hc_mix(self.hc_mlp, res)
        res = self._hc_combine(res, self._moe(mixed), inj)
        head_hidden, _ = self._hc_mix(self.hc_head, res)
        return res, head_hidden


def load_mtp_tensors(path: str | Path, *, device: Any = "cpu") -> dict[str, Any]:
    """Load every tensor from an `mtp_head.safetensors` file (CPU by default)."""
    from safetensors import safe_open

    out: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device=str(device)) as fh:
        for k in fh.keys():
            out[k] = fh.get_tensor(k)
    return out


# =============================================================================
# Draft tree container (duck-type compatible with `blackwell_lossless_tree_spec` trees)
# =============================================================================
@dataclass
class MTPDraftTree:
    tokens: list[int]
    parent_idx: list[int]
    position_offsets: list[int]
    tree_attn_mask: list[list[bool]]
    num_active: int
    sources: list[str] = field(default_factory=list)
    draft_probs: list[float] = field(default_factory=list)

    @classmethod
    def chain(cls, root: int, drafts: Sequence[int], probs: Sequence[float] = ()) -> "MTPDraftTree":
        toks = [int(root)] + [int(t) for t in drafts]
        m = len(toks)
        mask = [[j <= i for j in range(m)] for i in range(m)]
        return cls(
            tokens=toks,
            parent_idx=[-1] + list(range(m - 1)),
            position_offsets=list(range(m)),
            tree_attn_mask=mask,
            num_active=m,
            sources=["root"] + ["mtp"] * (m - 1),
            draft_probs=[1.0] + [float(p) for p in probs][: m - 1] + [0.0] * max(0, m - 1 - len(probs)),
        )


# =============================================================================
# Stateful drafter glue for the decode loop
# =============================================================================
class Qwen4MTPDrafter:
    """Drives `Qwen4MTPHead` from verified trunk hidden states.

    Protocol per decode step (target position `p` holds the root token `x_p` not yet run):
      1. `observe(hc_rows, next_tokens)`: queue verified pairs `(h^{hc}_{j}, x_{j+1})` for the positions the
         target just committed (the last pair is `(h_{p-1}, x_p)`).
      2. `draft(root, depth)`: ingest queued pairs into the MTP KV (permanent), then roll `depth` greedy
         draft steps (temporary KV, rolled back) and return a chain `MTPDraftTree` rooted at `x_p`.
    """

    def __init__(
        self,
        head: Qwen4MTPHead,
        *,
        embed_fn: Callable[[Any], Any],
        topk_fn: Callable[[Any, int], tuple[Any, Any]],
        max_depth: int = 3,
        min_draft_prob: float = 0.0,
    ) -> None:
        self.head = head
        self.embed_fn = embed_fn
        self.topk_fn = topk_fn
        self.max_depth = max(1, int(max_depth))
        self.min_draft_prob = float(min_draft_prob)
        self._pending_hc: list[Any] = []
        self._pending_tok: list[int] = []
        self._next_pos = 0
        self.stats: dict[str, int] = {
            "drafts": 0,
            "draft_tokens": 0,
            "ingested_pairs": 0,
            "accepted_tokens": 0,
            "resets": 0,
            "errors": 0,
        }

    # ----------------------------------------------------------- construction
    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path | None,
        text_config: Any,
        *,
        device: Any,
        dtype: Any,
        embed_fn: Callable[[Any], Any],
        topk_fn: Callable[[Any, int], tuple[Any, Any]],
        max_depth: int = 3,
        window: int = 2048,
    ) -> "Qwen4MTPDrafter | None":
        """Load `<model_dir>/mtp_head.safetensors`; return None (never raise) when absent/invalid."""
        path = locate_mtp_head(model_dir)
        if path is None:
            return None
        try:
            cfg = Qwen4MTPConfig.from_text_config(text_config)
            tensors = load_mtp_tensors(path, device="cpu")
            head = Qwen4MTPHead(cfg, tensors, device=device, dtype=dtype, window=window)
            del tensors
            return cls(head, embed_fn=embed_fn, topk_fn=topk_fn, max_depth=max_depth)
        except Exception:
            return None

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.head.reset()
        self._pending_hc.clear()
        self._pending_tok.clear()
        self._next_pos = 0
        self.stats["resets"] += 1

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_tok)

    def observe(self, hc_rows: Any, next_tokens: Sequence[int]) -> None:
        """Queue verified `(h^{hc}_j, x_{j+1})` pairs; `hc_rows` is `[n, hc*H]` (or `[hc*H]` for n=1)."""
        toks = [int(t) for t in next_tokens]
        if not toks or hc_rows is None:
            return
        rows = hc_rows.reshape(len(toks), -1).detach()
        self._pending_hc.append(rows.clone())
        self._pending_tok.extend(toks)

    def _ingest(self) -> tuple[Any, Any] | None:
        torch = _torch()
        if not self._pending_tok:
            return None
        h = torch.cat(self._pending_hc, dim=0)
        toks = list(self._pending_tok)
        self._pending_hc.clear()
        self._pending_tok.clear()
        win = self.head.window
        if len(toks) > win:
            h = h[-win:]
            toks = toks[-win:]
            self._next_pos += len(self._pending_tok)
        n = len(toks)
        tok_t = torch.tensor(toks, dtype=torch.long, device=self.head.device)
        pos = torch.arange(self._next_pos, self._next_pos + n, dtype=torch.long, device=self.head.device)
        out_hc, hh = self.head.forward(self.embed_fn(tok_t), h, pos)
        self._next_pos += n
        self.stats["ingested_pairs"] += n
        return out_hc[-1:], hh[-1:]

    def draft(self, root_token: int, depth: int | None = None) -> MTPDraftTree | None:
        """Return a greedy chain draft rooted at `root_token`, or None when no trunk state is queued.

        The queued pairs must end with `(h_{p-1}, root_token)`; drafts are deterministic (argmax),
        so the verifier's own sampling keeps T>0 outputs exactly target-distributed.
        """
        torch = _torch()
        if self._pending_tok and int(self._pending_tok[-1]) != int(root_token):
            # Desynchronised (e.g. a fallback path skipped `observe`): drop stale pairs, restart cleanly.
            self._pending_hc.clear()
            self._pending_tok.clear()
            return None
        d_eff = max(1, min(int(depth if depth is not None else self.max_depth), self.max_depth))
        try:
            last = self._ingest()
            if last is None:
                return None
            out_hc, hh = last
            committed = self.head.length
            pos = self._next_pos
            drafts: list[int] = []
            probs: list[float] = []
            for step in range(d_eff):
                vals, ids = self.topk_fn(hh.reshape(-1), 1)
                tok = int(ids.reshape(-1)[0].item())
                drafts.append(tok)
                probs.append(float(vals.reshape(-1)[0].item()) if vals is not None else 0.0)
                if step + 1 >= d_eff:
                    break
                tok_t = torch.tensor([tok], dtype=torch.long, device=self.head.device)
                pos_t = torch.tensor([pos], dtype=torch.long, device=self.head.device)
                out_hc, hh = self.head.forward(self.embed_fn(tok_t), out_hc, pos_t)
                pos += 1
            self.head.truncate(committed)
            self.stats["drafts"] += 1
            self.stats["draft_tokens"] += len(drafts)
            return MTPDraftTree.chain(root_token, drafts, probs)
        except Exception:
            self.stats["errors"] += 1
            self.reset()
            return None

    def record_accepted(self, n_accepted: int) -> None:
        self.stats["accepted_tokens"] += max(0, int(n_accepted))

    def telemetry(self) -> dict[str, Any]:
        st = dict(self.stats)
        st["mean_accepted_per_draft"] = (
            round(st["accepted_tokens"] / st["drafts"], 4) if st["drafts"] else 0.0
        )
        st["expected_tokens_per_step"] = round(1.0 + st["mean_accepted_per_draft"], 4)
        st["kv_len"] = int(self.head.length)
        st["window"] = int(self.head.window)
        st["max_depth"] = int(self.max_depth)
        return st


# =============================================================================
# Exact verification references (used by tests and as the semantics contract)
# =============================================================================
def greedy_chain_accept(draft_tokens: Sequence[int], target_argmax: Sequence[int]) -> tuple[int, int]:
    """Greedy verify for a chain. `target_argmax[i]` is the target argmax after node i (root=0).

    Returns `(n_accepted, bonus_token)`: drafts[0:n] accepted, then the target's own token.
    """
    n = 0
    for i, d in enumerate(draft_tokens):
        if int(target_argmax[i]) != int(d):
            break
        n += 1
    return n, int(target_argmax[n])


def sample_match_chain_accept(
    draft_tokens: Sequence[int],
    target_probs: Sequence[Any],
    generator: Any,
) -> tuple[int, int]:
    """T>0 verify for deterministic drafts (the runtime's walk): sample `t* ~ p_i`; descend iff `t* == d_i`.

    Equivalent to Leviathan et al. with a point-mass draft `q = delta(d)`: accept w.p. `p(d)`, otherwise the
    residual `norm(max(p - q, 0))` = `p` restricted to `!= d` -- exactly what conditioning `t* != d` yields.
    """
    torch = _torch()
    n = 0
    for i, d in enumerate(list(draft_tokens) + [None]):
        t_star = int(torch.multinomial(target_probs[i], 1, generator=generator).item())
        if d is not None and t_star == int(d):
            n += 1
            continue
        return n, t_star
    raise AssertionError("unreachable")


def leviathan_chain_accept(
    draft_tokens: Sequence[int],
    draft_probs: Sequence[Any],
    target_probs: Sequence[Any],
    generator: Any,
) -> tuple[int, int]:
    """Leviathan/Chen speculative sampling for a stochastic chain draft `d_i ~ q_i`.

    Accept `d_i` w.p. `min(1, p_i(d_i)/q_i(d_i))`; on first rejection sample from `norm(max(p_i - q_i, 0))`;
    if all accepted, sample the bonus from `p_n`. Output law equals the target's exactly.
    """
    torch = _torch()
    for i, d in enumerate(draft_tokens):
        p = target_probs[i]
        q = draft_probs[i]
        pd, qd = float(p[int(d)]), float(q[int(d)])
        u = float(torch.rand((), generator=generator).item())
        if qd > 0.0 and u < min(1.0, pd / qd):
            continue
        resid = (p - q).clamp_min(0.0)
        s = float(resid.sum())
        if s <= 0.0:
            resid, s = p, float(p.sum())
        tok = int(torch.multinomial(resid / s, 1, generator=generator).item())
        return i, tok
    n = len(draft_tokens)
    return n, int(torch.multinomial(target_probs[n], 1, generator=generator).item())


__all__ = [
    "MTP_HEAD_FILENAME",
    "MTP_HEAD_MANIFEST",
    "MTP_HEAD_FORMAT",
    "MTP_KEY_MARKERS",
    "MTP_REQUIRED_KEYS",
    "MTPDraftTree",
    "Qwen4MTPConfig",
    "Qwen4MTPDrafter",
    "Qwen4MTPHead",
    "config_has_mtp",
    "find_mtp_keys_in_index",
    "greedy_chain_accept",
    "is_mtp_key",
    "leviathan_chain_accept",
    "load_mtp_tensors",
    "locate_mtp_head",
    "qwen4_rmsnorm",
    "sample_match_chain_accept",
]
