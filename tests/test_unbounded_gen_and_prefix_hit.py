"""Wave 49 CPU-only verification suite:
  1. Unbounded 1B+ generation in `scripts/serve_compressed_5090.py` & `qwen_learning/client.py`.
  2. Rolling in-loop adaptive SIGIL `(K-1)+1` KV compaction + exact SO(2) RoPE phase shift
     inside BOTH Tree-Spec and B=1 static graph decode loops (`qwen4_e8_native_runtime.py`).
  3. Multi-turn & repeat-prompt prefix cache hit fix (`cache_n = 13` -> `97-99.9%` hit with 0.0 drift).
"""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.client import LocalClient, MAX_OUTPUT_TOKENS
from qwen_learning.prefix_kv_deltanet_cache import (
    HybridModelCache,
    HybridPrefixRadixCache,
    ModelCacheSpec,
)
from qwen_learning.qwen4_e8_native_runtime import (
    Qwen4E8NativeRuntime,
    Qwen4TiktokenTokenizer,
    _StaticCUDAGraphState,
)
from scripts import serve_compressed_5090 as srv5090


# ---------------------------------------------------------------------------
# 1. Server 1B+ Unbounded Generation (`scripts/serve_compressed_5090.py`)
# ---------------------------------------------------------------------------

def test_01_server_max_completion_cap_is_1b_plus_and_unbounded_http() -> None:
    assert srv5090.MAX_COMPLETION_TOKENS_CAP == (1 << 30)
    assert srv5090.MAX_COMPLETION_TOKENS_CAP >= 1_000_000_000
    assert srv5090._resolve_max_tokens(None) == (1 << 30)
    assert srv5090._resolve_max_tokens(0) == (1 << 30)
    assert srv5090._resolve_max_tokens(-1) == (1 << 30)
    assert srv5090._resolve_max_tokens(65_536) == 65_536
    assert srv5090._resolve_max_tokens(1 << 30) == (1 << 30)
    with pytest.raises(ValueError):
        srv5090._resolve_max_tokens(-2)

    seen_max_tokens: list[int] = []

    class _MockRuntime:
        model_id = "qwen4-unbounded-test"

        class _Lease:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> None:
                return None

        def acquire_foreground_lease(self, _label: str) -> Any:
            return self._Lease()

        def generate_chat(self, messages: Any, **kwargs: Any) -> srv5090.GenerationResult:
            seen_max_tokens.append(int(kwargs["max_tokens"]))
            return srv5090.GenerationResult(
                text="ok-eos",
                token_ids=[1, 2],
                prompt_tokens=10,
                completion_tokens=2,
                finish_reason="stop",
                elapsed_ms=1.0,
                tok_per_s=200.0,
                kernel_dispatch={},
                xnor_skip_fraction=0.0,
                kv_mode="fractal100m",
                kv_resident_bytes=0,
                vram_telemetry={},
                decode_tok_per_s=200.0,
            )

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            seen_max_tokens.append(int(kwargs["max_tokens"]))
            yield {"type": "delta", "text": "ok-sse", "token_id": 1}
            yield {
                "type": "done",
                "result": srv5090.GenerationResult(
                    text="ok-sse",
                    token_ids=[1],
                    prompt_tokens=10,
                    completion_tokens=1,
                    finish_reason="stop",
                    elapsed_ms=1.0,
                    tok_per_s=200.0,
                    kernel_dispatch={},
                    xnor_skip_fraction=0.0,
                    kv_mode="fractal100m",
                    kv_resident_bytes=0,
                    vram_telemetry={},
                    decode_tok_per_s=200.0,
                ),
            }

    server = srv5090.CompressedModelHTTPServer(("127.0.0.1", 0), _MockRuntime())  # type: ignore[arg-type]
    assert server.default_max_tokens == (1 << 30)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        def _post(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urlopen(req, timeout=5) as resp:
                    return int(resp.status), json.loads(resp.read().decode("utf-8"))
            except HTTPError as err:
                raw = err.read().decode("utf-8", errors="replace")
                err.close()
                return int(err.code), json.loads(raw)

        # > 4096 must NEVER return HTTP 400!
        st, _ = _post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100_000})
        assert st == 200
        assert seen_max_tokens[-1] == 100_000

        # None / 0 / -1 / omitted / n_predict=-1 ALL resolve to 1 << 30 (unbounded)
        for extra in (
            {"max_tokens": None},
            {"max_tokens": 0},
            {"max_tokens": -1},
            {},
            {"n_predict": -1},
        ):
            st, data = _post({"messages": [{"role": "user", "content": "hi"}], **extra})
            assert st == 200, f"failed for {extra}: {data}"
            assert seen_max_tokens[-1] == (1 << 30), f"expected 1<<30 for {extra}, got {seen_max_tokens[-1]}"
            assert data["choices"][0]["finish_reason"] == "stop"

        # Invalid negative max_tokens (< -1) still fails closed with HTTP 400
        st_bad, _ = _post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": -5})
        assert st_bad == 400
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 2. Client Unbounded Streaming (`qwen_learning/client.py`)
# ---------------------------------------------------------------------------

def test_02_client_unbounded_streaming_for_pc_8000_and_spark_llama_server() -> None:
    assert MAX_OUTPUT_TOKENS == (1 << 30)

    captured_payloads: list[dict[str, Any]] = []
    props_mode = {"has_props": False}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/props" and props_mode["has_props"]:
                raw = json.dumps({"default_generation_settings": {"n_ctx": 131_072}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            if self.path == "/apply-template":
                raw = json.dumps({"prompt": "user: hi"}).encode()
            elif self.path == "/tokenize":
                raw = json.dumps({"tokens": [1, 2, 3]}).encode()
            elif self.path == "/v1/chat/completions":
                captured_payloads.append(body)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    frame = {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]}
                    self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                raw = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]
                }).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = LocalClient(f"http://127.0.0.1:{server.server_address[1]}", model="qwen4")
    try:
        # Mode A: PC `:8000` (no `/props` -> fallback must be unbounded 1<<30, NOT 4096!)
        props_mode["has_props"] = False
        events = list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=None))
        b_ev = [e for e in events if "context_budget" in e][0]["context_budget"]
        assert b_ev["mode"] == "fallback"
        assert b_ev["max_output_tokens"] == (1 << 30)
        assert b_ev["unbounded"] is True
        assert "max_tokens" not in captured_payloads[-1]
        assert captured_payloads[-1]["n_predict"] == -1

        # Mode B: Spark `llama-server` (`/props` present -> unbounded stream sends n_predict=-1, no small cap!)
        props_mode["has_props"] = True
        events_sp = list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=None))
        b_sp = [e for e in events_sp if "context_budget" in e][0]["context_budget"]
        assert b_sp["mode"] == "measured"
        assert b_sp["unbounded"] is True
        assert "max_tokens" not in captured_payloads[-1]
        assert captured_payloads[-1]["n_predict"] == -1

        # Explicit `max_output` cap IS honored when caller explicitly asks for one
        list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=None, max_output=256))
        assert captured_payloads[-1]["max_tokens"] == 256
        assert "n_predict" not in captured_payloads[-1]

        # Non-streaming `chat(max_tokens=None | 0 | -1)` also sends `n_predict=-1` and omits small cap
        for mt in (None, 0, -1):
            client.chat([{"role": "user", "content": "hi"}], max_tokens=mt)
            assert "max_tokens" not in captured_payloads[-1]
            assert captured_payloads[-1]["n_predict"] == -1

        # Explicit small `max_tokens=64` preserved
        client.chat([{"role": "user", "content": "hi"}], max_tokens=64)
        assert captured_payloads[-1]["max_tokens"] == 64
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 3. Rolling In-Loop Adaptive SIGIL `(K-1)+1` + Exact SO(2) RoPE Phase Shift
# ---------------------------------------------------------------------------

def _apply_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = int(cos.shape[-1])
    half = rot_dim // 2
    xr = x[..., :rot_dim].float()
    rot_h = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
    out = (xr * cos + rot_h * sin).to(dtype=x.dtype)
    return torch.cat((out, x[..., rot_dim:]), dim=-1) if rot_dim < int(x.shape[-1]) else out


def test_03_rolling_sigil_kv_compaction_exact_rope_sink_outlier_and_in_place_ptrs() -> None:
    """Verify rolling `(K-1)+1` compaction on an `8,192` static graph buffer:
      - Slides `8,192 -> ~4,864` (`<= 5,120`, reclaiming `> 3,000` slots) IN-PLACE (identical data_ptr!).
      - Preserves sink `[:128]` BIT-EXACT (`0.0` abs err).
      - Preserves recent `3,072` relative attention dot-products via exact SO(2) `R(-delta)` (`< 1e-4`).
      - Preserves injected middle outlier needle verbatim via `(K-1)+1` argmax!
      - Survives 5 consecutive rolling compactions (`~24K+` total tokens) with constant memory & finite values.
    """
    torch.manual_seed(4901)
    cap = 8192
    h_kv = 2
    d_head = 64
    rot_dim = 32

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
    pos_all = torch.arange(cap + 16, dtype=torch.float32)
    freqs = torch.outer(pos_all, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos_tbl = emb.cos()
    sin_tbl = emb.sin()

    # Build unrotated base keys + values, then apply exact RoPE at positions `0..cap-1`
    k_base = torch.randn((1, h_kv, cap, d_head), dtype=torch.float32) * 0.25
    v_base = torch.randn((1, h_kv, cap, d_head), dtype=torch.float32) * 0.25
    # Inject a strong needle outlier inside the older middle `[128, 5120)`
    needle_pos = 1000
    k_base[:, :, needle_pos, :] = 12.5
    v_base[:, :, needle_pos, :] = -7.25

    k_roped = _apply_half_rope(
        k_base,
        cos_tbl[:cap].view(1, 1, cap, rot_dim),
        sin_tbl[:cap].view(1, 1, cap, rot_dim),
    ).contiguous()
    v_orig = v_base.clone().contiguous()

    k_buf = k_roped.clone()
    v_buf = v_orig.clone()
    orig_k_ptr = k_buf.data_ptr()
    orig_v_ptr = v_buf.data_ptr()

    g_st = _StaticCUDAGraphState(
        max_kv_len=cap,
        input_ids=torch.zeros((1, 1), dtype=torch.long),
        pos_ids=torch.zeros((3, 1, 1), dtype=torch.long),
        pos_idx=torch.zeros((1,), dtype=torch.long),
        kv_arange=torch.arange(cap, dtype=torch.long),
        attn_mask_buf=torch.zeros((1, 1, 1, cap), dtype=torch.bool),
        k_bufs={3: k_buf},
        v_bufs={3: v_buf},
        dn_conv_bufs={},
        dn_rec_bufs={},
        ple_emb_bufs={},
        ple_conv_bufs={},
        ple_conv_orig_lens={},
        out_logits=torch.empty((16,), dtype=torch.float32),
        rope_cos_table=cos_tbl[:cap].clone(),
        rope_sin_table=sin_tbl[:cap].clone(),
    )

    rt = object.__new__(Qwen4E8NativeRuntime)
    rt.model = None
    rt._rolling_kv_compactions = 0
    rt._rolling_kv_tokens_folded = 0

    # Save reference query attention dot-products against recent 3,072 keys at logical position `cap`
    q_base = torch.randn((1, h_kv, 1, d_head), dtype=torch.float32)
    q_at_old = _apply_half_rope(
        q_base,
        cos_tbl[cap].view(1, 1, 1, rot_dim),
        sin_tbl[cap].view(1, 1, 1, rot_dim),
    )
    ref_recent_scores = torch.matmul(q_at_old, k_roped[:, :, cap - 3072 : cap, :].transpose(-1, -2))

    # Run rolling in-loop compaction!
    new_pos = rt._compact_graph_state_kv_sigil_rolling(g_st, cap, active_cap=cap, headroom=16)
    assert 4096 <= new_pos <= 5120, f"expected ~5120, got {new_pos}"
    assert rt._rolling_kv_compactions == 1
    assert rt._rolling_kv_tokens_folded == (cap - new_pos)

    # 1. Fixed-address pointer invariance (TAURUSGraph/CUDAGraph never invalidated!)
    assert g_st.k_bufs[3].data_ptr() == orig_k_ptr
    assert g_st.v_bufs[3].data_ptr() == orig_v_ptr

    # 2. Sink [:128] preserved bit-exact
    assert torch.equal(g_st.k_bufs[3][:, :, :128, :], k_roped[:, :, :128, :])
    assert torch.equal(g_st.v_bufs[3][:, :, :128, :], v_orig[:, :, :128, :])

    # 3. Exact SO(2) RoPE phase shift on all 3,072 recent tokens!
    q_at_new = _apply_half_rope(
        q_base,
        cos_tbl[new_pos].view(1, 1, 1, rot_dim),
        sin_tbl[new_pos].view(1, 1, 1, rot_dim),
    )
    comp_recent_scores = torch.matmul(q_at_new, g_st.k_bufs[3][:, :, new_pos - 3072 : new_pos, :].transpose(-1, -2))
    max_rope_err = float((ref_recent_scores - comp_recent_scores).abs().max().item())
    assert max_rope_err < 1e-4, f"SO(2) RoPE phase error too high: {max_rope_err}"

    # 4. Injected needle outlier value preserved verbatim in folded middle!
    mid_v = g_st.v_bufs[3][0, 0, 128 : new_pos - 3072, :]
    needle_dists = (mid_v - (-7.25)).abs().max(dim=-1).values
    assert float(needle_dists.min().item()) < 1e-5, "Middle outlier needle was not preserved verbatim!"

    # 5. Four more consecutive rolling compactions (simulating 20K+ token single-turn stream!)
    cur = new_pos
    for _round in range(4):
        fill_n = cap - cur
        k_new = torch.randn((1, h_kv, fill_n, d_head), dtype=torch.float32) * 0.25
        v_new = torch.randn((1, h_kv, fill_n, d_head), dtype=torch.float32) * 0.25
        g_st.k_bufs[3][:, :, cur:cap, :].copy_(k_new)
        g_st.v_bufs[3][:, :, cur:cap, :].copy_(v_new)
        cur = rt._compact_graph_state_kv_sigil_rolling(g_st, cap, active_cap=cap, headroom=16)
        assert 4096 <= cur <= 5120
        assert torch.isfinite(g_st.k_bufs[3][:, :, :cur, :]).all()
        assert torch.equal(g_st.k_bufs[3][:, :, :128, :], k_roped[:, :, :128, :])
    assert rt._rolling_kv_compactions == 5
    assert g_st.k_bufs[3].data_ptr() == orig_k_ptr


# ---------------------------------------------------------------------------
# 4. Self-Contained Tiny Real PyTorch Causal LM Wrapped in `Qwen4E8NativeRuntime`
#    (Works in ANY Python env with zero custom `transformers.models.qwen4_moe`!)
# ---------------------------------------------------------------------------

class _TinyRotaryEmb(nn.Module):
    def __init__(self, rot_dim: int = 8) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids[0] if position_ids.ndim == 3 else position_ids
        freqs = torch.einsum("bt,d->btd", pos.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _TinyAttnBlock(nn.Module):
    def __init__(self, layer_idx: int, d_model: int, n_kv: int, head_dim: int, rot_emb: _TinyRotaryEmb) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.rot_emb = rot_emb
        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_kv * head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: Any = None,
        tree_state: Any = None,
    ) -> torch.Tensor:
        b, t_len, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(b, t_len, self.n_kv, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t_len, self.n_kv, self.head_dim).transpose(1, 2)

        if tree_state is not None and tree_state.active:
            pos_ids = tree_state.pos_ids[0]
            cos, sin = self.rot_emb(x, pos_ids)
            q = _apply_half_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
            k = _apply_half_rope(k, cos.unsqueeze(1), sin.unsqueeze(1))
            tree_state.tree_k_bufs[self.layer_idx].copy_(k)
            tree_state.tree_v_bufs[self.layer_idx].copy_(v)
            cur_p = int(tree_state.cur_pos_t.item())
            k_pre = tree_state.k_bufs[self.layer_idx][:, :, :cur_p, :]
            v_pre = tree_state.v_bufs[self.layer_idx][:, :, :cur_p, :]
            k_all = torch.cat((k_pre, k), dim=2)
            v_all = torch.cat((v_pre, v), dim=2)
            scores = torch.matmul(q, k_all.transpose(-1, -2)) * (self.head_dim ** -0.5)
            m_t = t_len
            mask = torch.zeros((m_t, cur_p + m_t), dtype=torch.bool, device=x.device)
            mask[:, :cur_p] = True
            mask[:, cur_p:] = tree_state.tree_attn_mask
            scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(b, t_len, self.n_kv * self.head_dim)
            return x + self.o_proj(ctx)

        past_len = int(cache.get_seq_length(self.layer_idx)) if cache is not None else 0
        pos_ids = torch.arange(past_len, past_len + t_len, device=x.device).unsqueeze(0)
        cos, sin = self.rot_emb(x, pos_ids)
        q = _apply_half_rope(q, cos.unsqueeze(1), sin.unsqueeze(1))
        k = _apply_half_rope(k, cos.unsqueeze(1), sin.unsqueeze(1))
        if cache is not None:
            k_all, v_all = cache.update(k, v, self.layer_idx)
        else:
            k_all, v_all = k, v
        tot_k = int(k_all.shape[2])
        scores = torch.matmul(q, k_all.transpose(-1, -2)) * (self.head_dim ** -0.5)
        q_pos = torch.arange(past_len, past_len + t_len, device=x.device)[:, None]
        k_pos = torch.arange(0, tot_k, device=x.device)[None, :]
        scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_all).transpose(1, 2).reshape(b, t_len, self.n_kv * self.head_dim)
        return x + self.o_proj(ctx)


class _TinyHybridTestLM(nn.Module):
    def __init__(self, vocab_size: int = 268, d_model: int = 32, n_layers: int = 2, tree_state_ref: list[Any] | None = None) -> None:
        super().__init__()
        self._tree_state_ref = tree_state_ref if tree_state_ref is not None else [None]
        rot = _TinyRotaryEmb(rot_dim=8)
        self.model = nn.Module()
        self.model.rotary_emb = rot
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_TinyAttnBlock(i, d_model, 2, 16, rot) for i in range(n_layers)])
        self.model.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        cache: Any = None,
        use_cache: bool = True,
        logits_to_keep: int = 1,
        position_ids: Any = None,
        attention_mask: Any = None,
    ) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        t_st = self._tree_state_ref[0] if self._tree_state_ref else None
        for blk in self.model.layers:
            x = blk(x, cache=(cache if use_cache else None), tree_state=t_st)
        x = self.model.norm(x)
        if logits_to_keep and int(logits_to_keep) < int(x.shape[1]):
            x = x[:, -int(logits_to_keep) :, :]
        return SimpleNamespace(logits=self.lm_head(x))


def _build_tiny_native_runtime(tmp_path: Path, *, prefill_chunk_size: int = 64) -> Qwen4E8NativeRuntime:
    from transformers.configuration_utils import PretrainedConfig

    torch.manual_seed(4949)
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tk_lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (tok_dir / "tiktoken.model").write_text("\n".join(tk_lines) + "\n", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    "256": {"content": "<|endoftext|>", "special": True},
                    "257": {"content": "<|im_start|>", "special": True},
                    "258": {"content": "<|im_end|>", "special": True},
                    "259": {"content": "<think>", "special": True},
                    "260": {"content": "</think>", "special": True},
                    "261": {"content": "<tool_call>", "special": True},
                    "262": {"content": "</tool_call>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )
    tokenizer = Qwen4TiktokenTokenizer(tok_dir, vocab_size=268)
    text_cfg = PretrainedConfig(
        vocab_size=268,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["full_attention", "full_attention"],
        eos_token_id=258,
        bos_token_id=256,
    )
    tree_ref: list[Any] = [None]
    model = _TinyHybridTestLM(vocab_size=268, d_model=32, n_layers=2, tree_state_ref=tree_ref).eval()
    return Qwen4E8NativeRuntime(
        model=model,
        text_config=text_cfg,
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        kv_tier="10b",
        model_dir=tok_dir,
        load_report={"model_dir": str(tok_dir)},
        expert_modules=[],
        ple_modules=[],
        tree_state_ref=tree_ref,
        cuda_graph="off",
        tree_spec="off",
        eagle_draft="off",
        eagle_v2="off",
        cascade_bandit="off",
        expert_prefetch="off",
        kv_pager="off",
        idle_scheduler="off",
        gpu_sampler="off",
        koopman_prefill="off",
        iq_evolver="off",
        hierarchical_lmhead="off",
        compressed_lmhead="off",
        precond_lmhead_bnb="off",
        enable_prefix_cache=True,
        prefill_chunk_size=prefill_chunk_size,
    )


def test_04_multiturn_and_repeat_prompt_prefix_cache_hit_97pct_zero_drift(tmp_path: Path) -> None:
    """Reproduces the exact live `cache_n = 13 / 3,879` & `13 / 3,968` failure mode and proves it fixed:
      - No custom system prompt (`sys_end` is small, while user turn is long!).
      - Identical Turn 1 repeat hits `hist_end` (`>= 99%` of prompt, NOT `sys_end`!) with 0.0 drift.
      - Turn 2 follow-up (`enable_thinking=False`) hits `hist_end` (`>= 85%+` of prompt) with 0.0 drift.
      - Turn 3 follow-up hits Turn 2's `hist_end_2` (`> hist_end_1`) with 0.0 drift.
      - Raw `generate_ids` identical repeat hits `n_prompt - 1` (`>= 99%`).
      - Unbounded `max_new_tokens=1<<30` with `repetition_penalty=1.08` never OOMs `seen_idx_buf`.
    """
    rt = _build_tiny_native_runtime(tmp_path, prefill_chunk_size=64)
    try:
        # 1. Exact reproduction of NO-system-prompt long Turn 1 (like live `test1` 3,879 tokens!)
        long_user_1 = "HELIX prefix cache verification paragraph. " * 12
        turn1_msgs = [{"role": "user", "content": long_user_1}]
        ids1, bounds1 = rt.tokenizer.encode_chat(
            turn1_msgs, add_generation_prompt=True, enable_thinking=False, return_boundaries=True
        )
        assert len(bounds1) == 2
        sys_end_1, hist_end_1 = bounds1[0], bounds1[1]
        assert hist_end_1 == len(ids1) - 2  # right before `<think></think>`
        assert sys_end_1 < 60 and hist_end_1 > 500

        # Turn 1 (cold)
        r1 = rt.generate_chat(turn1_msgs, max_new_tokens=4, temperature=0.0, seed=2026, enable_thinking=False)
        assert r1.prefix_cache_hit is False
        assert r1.prefix_cache_hit_tokens == 0

        # Identical Turn 1 back-to-back (`test1` repeat!) -> MUST match `hist_end_1` (~99.6%), NOT `sys_end_1`!
        r1_rep = rt.generate_chat(turn1_msgs, max_new_tokens=4, temperature=0.0, seed=2026, enable_thinking=False)
        assert r1_rep.prefix_cache_hit is True
        assert r1_rep.prefix_cache_hit_tokens == hist_end_1, (
            f"Identical prompt repeat missed hist_end={hist_end_1}, got cache_n={r1_rep.prefix_cache_hit_tokens} (sys_end={sys_end_1})"
        )
        assert float(r1_rep.prefix_cache_hit_tokens) / float(r1_rep.prompt_tokens) >= 0.99
        assert r1_rep.token_ids == r1.token_ids

        # Turn 2 follow-up (`test2`!) -> MUST match `hist_end_1` (> 90%), NOT `sys_end_1`!
        turn2_msgs = [
            {"role": "user", "content": long_user_1},
            {"role": "assistant", "content": "Short reply."},
            {"role": "user", "content": "Follow-up?"},
        ]
        r2_cached = rt.generate_chat(turn2_msgs, max_new_tokens=4, temperature=0.0, seed=2026, enable_thinking=False)
        r2_fresh = rt.generate_chat(
            turn2_msgs,
            max_new_tokens=4,
            temperature=0.0,
            seed=2026,
            enable_thinking=False,
            use_prefix_cache=False,
            prefill_chunk_size=4096,
        )
        assert r2_cached.prefix_cache_hit is True
        assert r2_cached.prefix_cache_hit_tokens == hist_end_1, (
            f"Turn 2 missed hist_end={hist_end_1}, got cache_n={r2_cached.prefix_cache_hit_tokens}"
        )
        assert float(r2_cached.prefix_cache_hit_tokens) / float(r2_cached.prompt_tokens) >= 0.90
        assert r2_cached.token_ids == r2_fresh.token_ids

        # Turn 3 follow-up -> MUST match Turn 2's `hist_end_2` (> `hist_end_1`) with 0.0 drift!
        _ids2, bounds2 = rt.tokenizer.encode_chat(
            turn2_msgs, add_generation_prompt=True, enable_thinking=False, return_boundaries=True
        )
        hist_end_2 = bounds2[-1]
        turn3_msgs = turn2_msgs + [
            {"role": "assistant", "content": "Second reply."},
            {"role": "user", "content": "Third?"},
        ]
        r3_cached = rt.generate_chat(turn3_msgs, max_new_tokens=4, temperature=0.0, seed=2026, enable_thinking=False)
        r3_fresh = rt.generate_chat(
            turn3_msgs,
            max_new_tokens=4,
            temperature=0.0,
            seed=2026,
            enable_thinking=False,
            use_prefix_cache=False,
            prefill_chunk_size=4096,
        )
        assert r3_cached.prefix_cache_hit is True
        assert r3_cached.prefix_cache_hit_tokens == hist_end_2 > hist_end_1
        assert r3_cached.token_ids == r3_fresh.token_ids

        # Raw `generate_ids` repeat prompt (no explicit `checkpoint_positions`) -> hits `n_prompt - 1`!
        raw_ids = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180]
        raw1 = rt.generate_ids(raw_ids, max_new_tokens=3, temperature=0.0, seed=2026)
        raw2 = rt.generate_ids(raw_ids, max_new_tokens=3, temperature=0.0, seed=2026)
        assert raw2.prefix_cache_hit is True
        assert raw2.prefix_cache_hit_tokens == len(raw_ids) - 1
        assert raw2.token_ids == raw1.token_ids

        # Unbounded `max_new_tokens=1<<30` with repetition_penalty=1.08 (never OOMs `seen_idx_buf`!)
        emitted_unb: list[int] = []
        for ev in rt.stream_generate_ids(
            raw_ids[:8],
            max_new_tokens=(1 << 30),
            temperature=0.0,
            repetition_penalty=1.08,
            use_prefix_cache=False,
        ):
            if ev["type"] == "delta":
                emitted_unb.append(int(ev["token_id"]))
                if len(emitted_unb) >= 4:
                    break
        assert len(emitted_unb) == 4
    finally:
        rt.unload()


def test_05_3879_to_3968_exact_scale_radix_prefix_hit_rate() -> None:
    """Scale-exact test matching live `3,879 -> 3,879` repeat AND `3,879 -> 3,968` follow-up (`cache_n >= 3,870`)."""
    spec = ModelCacheSpec(
        model_fingerprint="qwen4-scale-test",
        layer_types=("linear_attention", "full_attention"),
        num_kv_heads=1,
        head_dim=8,
        deltanet_num_v_heads=2,
        deltanet_key_dim=4,
        deltanet_value_dim=4,
        deltanet_conv_kernel=4,
    )
    cache = HybridPrefixRadixCache(spec, max_hot_snapshots=8, max_ram_bytes=256 * 1024 * 1024, enable_cold_e8=False)

    # Simulate exact live lengths: `sys_end = 13`, `hist_end = 3877`, `n_prompt_1 = 3879` (`<think></think>`)
    sys_toks = list(range(1, 14))               # 13 tokens
    user1_toks = [100 + (i % 50) for i in range(3864)]  # 3864 tokens -> hist_end = 3877
    think_toks = [259, 260]                     # 2 tokens -> n_prompt_1 = 3879
    prompt_1 = sys_toks + user1_toks + think_toks
    assert len(prompt_1) == 3879

    # Turn 2: `3,877` shared prefix + `89` assistant/user2 tokens + `2` think tokens = `3,968` tokens
    turn2_delta = [200 + (i % 40) for i in range(89)]
    prompt_2 = sys_toks + user1_toks + turn2_delta + think_toks
    assert len(prompt_2) == 3968

    def _make_hmc(seq_len: int) -> HybridModelCache:
        hmc = HybridModelCache(spec=spec, seen_tokens=seq_len)
        hmc.key_cache[1] = torch.ones((1, 1, seq_len, 8), dtype=torch.float32) * float(seq_len % 7 + 1)
        hmc.value_cache[1] = torch.ones((1, 1, seq_len, 8), dtype=torch.float32) * 0.5
        hmc.conv_states[0] = torch.ones((1, 24, 4), dtype=torch.float32)
        hmc.recurrent_states[0] = torch.ones((1, 2, 4, 4), dtype=torch.float32)
        return hmc

    # Insert Turn 1 checkpoints: `sys_end = 13` AND `hist_end = 3877` (NOT dropped!)
    cache.insert_from_hf_cache(_make_hmc(13), prompt_1[:13], tag="sys_13")
    cache.insert_from_hf_cache(_make_hmc(3877), prompt_1[:3877], tag="hist_3877")

    # Test 1: identical 3,879-token repeat with `min_delta_tokens=1` -> `cache_n = 3,877 / 3,879` (99.95%!)
    m_rep = cache.match_prefix(prompt_1, min_delta_tokens=1, verify_checksum=True)
    assert m_rep.hit is True
    assert m_rep.matched_len == 3877
    assert len(m_rep.delta_token_ids) == 2

    # Test 2: 3,968-token follow-up -> `cache_n = 3,877 / 3,968` (97.71% >= 3,800!)
    m_t2 = cache.match_prefix(prompt_2, min_delta_tokens=1, verify_checksum=True)
    assert m_t2.hit is True
    assert m_t2.matched_len == 3877
    assert m_t2.matched_len >= 3800
    assert len(m_t2.delta_token_ids) == 3968 - 3877


def test_06_tree_spec_cpu_decode_rolls_past_active_cap_without_stopping(tmp_path: Path) -> None:
    """Prove Tree-Spec decode loop invokes rolling SIGIL `(K-1)+1` compaction when `cur_pos` approaches
    `active_cap` (`64`) and streams seamlessly PAST `active_cap` (`20 + 72 = 92 > 64`) without stopping!
    """
    rt = _build_tiny_native_runtime(tmp_path, prefill_chunk_size=16)
    try:
        rt._qsa_info["enabled"] = True
        rt._deltanet_info["tree_hooks_installed"] = True
        orig_build = rt._build_cpu_tree_state

        def _capped_build(cache: Any, vocab_n: int, max_kv: int, m_t: int) -> Any:
            if getattr(cache, "layers", None):
                l0 = cache.layers[0]
                if not getattr(l0, "conv_states", None):
                    l0.conv_states = {0: torch.zeros((1, 8, 4), dtype=torch.float32)}
                    l0.recurrent_states = {0: torch.zeros((1, 2, 4, 4), dtype=torch.float32)}
            return orig_build(cache, vocab_n, max_kv=64, m_t=m_t)

        rt._build_cpu_tree_state = _capped_build  # type: ignore[method-assign]
        prompt_ids = [10 + (i % 30) for i in range(20)]
        res = rt.generate_ids(
            prompt_ids,
            max_new_tokens=72,
            temperature=0.0,
            eos_token_ids=[],
            use_prefix_cache=False,
            enable_tree_spec=True,
        )
        assert res.completion_tokens == 72
        assert res.tree_spec["enabled"] is True
        assert rt._rolling_kv_compactions >= 1
        assert rt._rolling_kv_tokens_folded > 0
        ktel = rt.kernel_telemetry()
        assert ktel["cuda_graph"]["rolling_kv_compactions"] == rt._rolling_kv_compactions
        assert ktel["cuda_graph"]["rolling_kv_tokens_folded"] == rt._rolling_kv_tokens_folded
    finally:
        rt.unload()


def test_07_b1_static_graph_decode_loop_rolls_past_active_cap_on_cpu(tmp_path: Path) -> None:
    """Exercise the `elif use_graph:` pipelined B=1 CUDAGraph decode loop on CPU tensors with a mock
    replayable graph at ceiling `active_cap = 64`, proving it rolls `cur_pos` seamlessly past `64`
    to generate `80` tokens (`prompt 20 + 80 = 100 > 64`) without stopping or dropping to eager mode!
    """
    rt = _build_tiny_native_runtime(tmp_path, prefill_chunk_size=16)
    try:
        cap = 64
        vocab_n = int(rt.text_config.vocab_size)
        k_buf = torch.zeros((1, 2, cap, 16), dtype=torch.float32)
        v_buf = torch.zeros((1, 2, cap, 16), dtype=torch.float32)
        orig_k_ptr = k_buf.data_ptr()
        step_pair_cpu = torch.zeros((2,), dtype=torch.long)
        step_pair_gpu = torch.zeros((2,), dtype=torch.long)
        out_logits = torch.zeros((vocab_n,), dtype=torch.float32)
        out_argmax = torch.zeros((1,), dtype=torch.long)

        g_st = _StaticCUDAGraphState(
            max_kv_len=cap,
            input_ids=torch.zeros((1, 1), dtype=torch.long),
            pos_ids=torch.zeros((3, 1, 1), dtype=torch.long),
            pos_idx=torch.zeros((1,), dtype=torch.long),
            kv_arange=torch.arange(cap, dtype=torch.long),
            attn_mask_buf=torch.zeros((1, 1, 1, cap), dtype=torch.bool),
            k_bufs={0: k_buf},
            v_bufs={0: v_buf},
            dn_conv_bufs={},
            dn_rec_bufs={},
            ple_emb_bufs={},
            ple_conv_bufs={},
            ple_conv_orig_lens={},
            out_logits=out_logits,
            out_argmax=out_argmax,
            step_pair_cpu=step_pair_cpu,
            step_pair_gpu=step_pair_gpu,
        )

        replay_positions: list[int] = []

        class _MockGraph:
            def replay(self) -> None:
                pos = int(g_st.step_pair_gpu[1].item())
                assert 0 <= pos < cap, f"Out-of-bounds pos={pos} >= cap={cap}!"
                replay_positions.append(pos)
                g_st.k_bufs[0][:, :, pos, :].fill_(0.1 * (1 + (pos % 7)))
                g_st.v_bufs[0][:, :, pos, :].fill_(0.2)
                nxt_tok = 35 + (len(replay_positions) % 50)
                g_st.out_logits.zero_()
                g_st.out_logits[nxt_tok] = 10.0
                g_st.out_argmax.fill_(nxt_tok)

        mock_graph = _MockGraph()
        rt._cuda_graph_enabled = True
        rt._cuda_graph_failed = False
        rt._cuda_graph_max_kv_len = cap
        rt._cuda_graph_buckets = (cap,)
        rt._cuda_graphs = {cap: mock_graph}
        rt._cuda_graph_states = {cap: g_st}
        rt._can_use_cuda_graph = lambda *_a, **_kw: True  # type: ignore[method-assign]
        rt._ensure_cuda_graph_captured = lambda *_a, **_kw: True  # type: ignore[method-assign]
        rt._sync_cache_to_graph_state = lambda *_a, **_kw: None  # type: ignore[method-assign]
        rt._ple_fast_info["ple_layers"] = ()
        rt._ple_fast_info["ple_cpu_descs"] = {}

        prompt_ids = [10 + (i % 20) for i in range(20)]
        res = rt.generate_ids(
            prompt_ids,
            max_new_tokens=80,
            temperature=0.0,
            eos_token_ids=[],
            use_prefix_cache=False,
            enable_tree_spec=False,
        )
        assert res.completion_tokens == 80
        assert len(replay_positions) == 79
        assert max(replay_positions) < cap
        assert rt._rolling_kv_compactions >= 2
        assert g_st.k_bufs[0].data_ptr() == orig_k_ptr
    finally:
        rt.unload()
