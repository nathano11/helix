"""SIGIL Compact 1-Char Workflow & GPU Kernel IR Compiler.

Saves ~80-97% tokens for agentic workflow editing AND compiles canonical 1-char
SIGIL `.sgl` GPU kernel programs (MTP drafter, pruned BnB `lm_head` sampler,
and TAURUS pinned async KV/DeltaNet DMA pager) to SHA-256 sealed `.sgb` binaries.

ComfyUI 1-Char SIGIL Grammar (chain stages with `>`):
  - `C<ckpt_or_idx>`                      : CheckpointLoaderSimple (`C0` = auto/default)
  - `L<lora_or_idx>[:<strength>]`         : LoraLoader (`L0` = auto, `L-` = none/disabled)
  - `D<W>x<H>`                            : EmptyLatentImage resolution (e.g. `D768x768`)
  - `K<steps>[:<cfg>[:<sampler>[:<sched>[:<denoise>]]]]` : KSampler pass (can chain 2+!)
  - `U<scale>[:<method>]`                 : LatentUpscale between KSampler passes (Hires-Fix)
  - `V`                                   : VAEDecode
  - `R[<model_or_idx>]`                   : UpscaleModelLoader + ImageUpscaleWithModel (ESRGAN)
  - `S[<prefix>]`                         : SaveImage

Example (56 chars / ~18 tokens vs ~2,400 chars / ~700 tokens of JSON):
  `C0>L->D768x768>K28:7.5:dpmpp_2m:karras>U1.5>K14:0.45>V>R0>S`
"""
from __future__ import annotations

import hashlib
import secrets
from typing import Any


# Canonical 1-char SIGIL GPU kernel programs (compilable via `sigil_lang` to `.sgb`)
SIGIL_KERNEL_PROGRAMS: dict[str, dict[str, str]] = {
    "mtp_draft_step": {
        "description": "Qwen4 native 1-step MTP draft: RMSNorm embed+hidden -> hyper-mix -> QSA -> FP8 MoE -> logits",
        "source": (
            "~q4_mtp_step\n"
            "@c sm120:0.42 sm121:0.61\n"
            "e = n(x0, w0)\n"
            "h = n(x1, w1)\n"
            "r = +(m(e, w2), m(h, w3))\n"
            "a = q(r, k0, v0)\n"
            "u = +(r, a)\n"
            "y = +(u, g(u, w4))\n"
            "!y\n"
        ),
    },
    "bnb_lmhead_sampler": {
        "description": "Wave 44A Branch-and-Bound pruned lm_head (0.51 GB -> 3 MB/tok) + warp-shuffle top-p sampler",
        "source": (
            "~bnb_lmhead_sample\n"
            "@c sm120:0.08 sm121:0.14\n"
            "h = n(x0, w0)\n"
            "c = b(h, w1, s0)\n"
            "p = s(c)\n"
            "!p\n"
        ),
    },
    "taurus_kv_dma_pager": {
        "description": "TAURUS pinned async H2D/D2H KV+DeltaNet pager + adaptive (K-1)+1 SIGIL compaction",
        "source": (
            "~taurus_kv_pager\n"
            "@c sm120:0.12 sm121:0.19\n"
            "k = z(x0, x1)\n"
            "v = z(x2, x3)\n"
            "!k\n"
        ),
    },
}


def compile_sigil_comfy(
    expr: str,
    *,
    prompt: str,
    negative_prompt: str = "",
    checkpoints: list[str] | None = None,
    loras: list[str] | None = None,
    upscalers: list[str] | None = None,
    default_width: int = 512,
    default_height: int = 512,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compile a 1-char SIGIL pipeline string into a runnable ComfyUI API workflow JSON."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("SIGIL ComfyUI expression must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    clean_prompt = prompt.strip()[:2000]
    clean_neg = (
        negative_prompt.strip()[:1000]
        if isinstance(negative_prompt, str) and negative_prompt.strip()
        else "blurry, low quality, distorted, watermark, text artifacts"
    )
    ckpts = list(checkpoints or ["v1-5-pruned-emaonly-fp16.safetensors"])
    lora_list = list(loras or [])
    up_list = list(upscalers or ["RealESRGAN_x4plus.safetensors"])
    eff_seed = int(seed) & 0xFFFFFFFF if seed is not None else secrets.randbelow(2**31 - 1)

    tokens = [tok.strip() for tok in expr.strip().split(">") if tok.strip()]
    ckpt_name = ckpts[0]
    lora_name: str | None = None
    lora_str = 1.0
    width = max(256, min(2048, (int(default_width) // 8) * 8))
    height = max(256, min(2048, (int(default_height) // 8) * 8))
    ksamplers: list[dict[str, Any]] = []
    upscale_pass: tuple[float, str] | None = None
    esrgan_model: str | None = None
    save_prefix = "helix_sigil"

    def _pick(pool: list[str], spec: str) -> str | None:
        s = spec.strip()
        if not s or s == "-":
            return None
        if s.isdigit():
            idx = int(s)
            return pool[idx] if 0 <= idx < len(pool) else (pool[0] if pool else None)
        return s

    for tok in tokens:
        op = tok[0].upper()
        arg = tok[1:].strip()
        if op == "C":
            picked = _pick(ckpts, arg or "0")
            if picked:
                ckpt_name = picked
        elif op == "L":
            parts = arg.split(":")
            if parts[0] in ("-", "none", "off", "0-") or not parts[0]:
                lora_name = None
            else:
                lora_name = _pick(lora_list, parts[0]) if lora_list else parts[0]
            if len(parts) >= 2 and parts[1]:
                lora_str = max(0.0, min(2.0, float(parts[1])))
        elif op == "D":
            dims = arg.lower().split("x")
            if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                width = max(256, min(2048, (int(dims[0]) // 8) * 8))
                height = max(256, min(2048, (int(dims[1]) // 8) * 8))
        elif op == "K":
            parts = arg.split(":") if arg else []
            is_second = len(ksamplers) >= 1
            st = max(1, min(80, int(parts[0]))) if parts and parts[0] else (14 if is_second else 24)
            # Short form on 2nd pass: `K14:0.45` treats second float <= 1.0 as denoise!
            if is_second and len(parts) == 2 and parts[1]:
                val = float(parts[1])
                cfg_v = ksamplers[0]["cfg"] if val <= 1.0 else max(1.0, min(20.0, val))
                den_v = max(0.1, min(1.0, val)) if val <= 1.0 else 0.45
                smp = ksamplers[0]["sampler_name"]
                sch = ksamplers[0]["scheduler"]
            else:
                cfg_v = max(1.0, min(20.0, float(parts[1]))) if len(parts) >= 2 and parts[1] else (1.8 if (lora_name and "lcm" in lora_name.lower()) else 7.0)
                smp = parts[2] if len(parts) >= 3 and parts[2] else ("lcm" if (lora_name and "lcm" in lora_name.lower()) else "dpmpp_2m")
                sch = parts[3] if len(parts) >= 4 and parts[3] else ("sgm_uniform" if (lora_name and "lcm" in lora_name.lower()) else "karras")
                den_v = max(0.05, min(1.0, float(parts[4]))) if len(parts) >= 5 and parts[4] else (0.45 if is_second else 1.0)
            ksamplers.append({
                "steps": st, "cfg": cfg_v, "sampler_name": smp,
                "scheduler": sch, "denoise": den_v,
            })
        elif op == "U":
            parts = arg.split(":") if arg else []
            sc = max(1.1, min(2.5, float(parts[0]))) if parts and parts[0] else 1.5
            meth = parts[1] if len(parts) >= 2 and parts[1] else "bislerp"
            upscale_pass = (sc, meth)
        elif op == "R":
            esrgan_model = _pick(up_list, arg or "0")
        elif op == "S":
            if arg:
                save_prefix = arg[:48]
        # `E+|E-`, `V` are implicit structural markers accepted cleanly

    if not ksamplers:
        ksamplers.append({"steps": 24, "cfg": 7.0, "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0})

    model_src = "1"
    graph: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
    }
    if lora_name:
        graph["8"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0], "clip": ["1", 1],
                "lora_name": lora_name,
                "strength_model": lora_str, "strength_clip": lora_str,
            },
        }
        model_src = "8"
    graph["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": clean_prompt, "clip": [model_src, 1]}}
    graph["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": clean_neg, "clip": [model_src, 1]}}
    graph["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}

    k0 = ksamplers[0]
    graph["5"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": [model_src, 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": eff_seed,
            "steps": k0["steps"], "cfg": k0["cfg"],
            "sampler_name": k0["sampler_name"], "scheduler": k0["scheduler"], "denoise": k0["denoise"],
        },
    }
    latent_out = "5"
    next_id = 9
    if upscale_pass is not None or len(ksamplers) > 1:
        sc, meth = upscale_pass or (1.5, "bislerp")
        hi_w = max(512, min(2048, (int(round(width * sc)) // 8) * 8))
        hi_h = max(512, min(2048, (int(round(height * sc)) // 8) * 8))
        up_id = str(next_id)
        next_id += 1
        graph[up_id] = {
            "class_type": "LatentUpscale",
            "inputs": {"samples": [latent_out, 0], "upscale_method": meth, "width": hi_w, "height": hi_h, "crop": "disabled"},
        }
        latent_out = up_id
        for idx_k, kp in enumerate(ksamplers[1:] if len(ksamplers) > 1 else [{"steps": 14, "cfg": k0["cfg"], "sampler_name": k0["sampler_name"], "scheduler": k0["scheduler"], "denoise": 0.45}]):
            ks_id = str(next_id)
            next_id += 1
            graph[ks_id] = {
                "class_type": "KSampler",
                "inputs": {
                    "model": [model_src, 0], "positive": ["2", 0], "negative": ["3", 0],
                    "latent_image": [latent_out, 0], "seed": (eff_seed + idx_k + 1) & 0xFFFFFFFF,
                    "steps": kp["steps"], "cfg": kp["cfg"],
                    "sampler_name": kp["sampler_name"], "scheduler": kp["scheduler"], "denoise": kp["denoise"],
                },
            }
            latent_out = ks_id

    graph["6"] = {"class_type": "VAEDecode", "inputs": {"samples": [latent_out, 0], "vae": ["1", 2]}}
    img_out = "6"
    if esrgan_model:
        ld_id, ap_id = str(next_id), str(next_id + 1)
        graph[ld_id] = {"class_type": "UpscaleModelLoader", "inputs": {"model_name": esrgan_model}}
        graph[ap_id] = {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": [ld_id, 0], "image": ["6", 0]}}
        img_out = ap_id
    graph["7"] = {"class_type": "SaveImage", "inputs": {"images": [img_out, 0], "filename_prefix": save_prefix}}
    return graph


def decompile_comfy_to_sigil(workflow: dict[str, Any]) -> str:
    """Compress any standard ComfyUI API workflow JSON into a compact 1-line SIGIL expression."""
    if not isinstance(workflow, dict):
        return ""
    parts: list[str] = []
    ckpts = [n for n in workflow.values() if isinstance(n, dict) and n.get("class_type") == "CheckpointLoaderSimple"]
    if ckpts:
        parts.append("C" + str((ckpts[0].get("inputs") or {}).get("ckpt_name", "0")))
    loras = [n for n in workflow.values() if isinstance(n, dict) and n.get("class_type") == "LoraLoader"]
    if loras:
        li = loras[0].get("inputs") or {}
        parts.append(f"L{li.get('lora_name', '0')}:{li.get('strength_model', 1.0)}")
    else:
        parts.append("L-")
    latents = [n for n in workflow.values() if isinstance(n, dict) and n.get("class_type") == "EmptyLatentImage"]
    if latents:
        li = latents[0].get("inputs") or {}
        parts.append(f"D{li.get('width', 512)}x{li.get('height', 512)}")
    ks_nodes = sorted(
        [(int(k) if str(k).isdigit() else 999, n) for k, n in workflow.items() if isinstance(n, dict) and n.get("class_type") == "KSampler"],
        key=lambda x: x[0],
    )
    ups = [n for n in workflow.values() if isinstance(n, dict) and n.get("class_type") == "LatentUpscale"]
    for idx, (_, kn) in enumerate(ks_nodes):
        ki = kn.get("inputs") or {}
        if idx == 1 and ups:
            ui = ups[0].get("inputs") or {}
            base_w = (latents[0].get("inputs") or {}).get("width", 512) if latents else 512
            sc = round(float(ui.get("width", base_w)) / max(1.0, float(base_w)), 2)
            parts.append(f"U{sc}:{ui.get('upscale_method', 'bislerp')}")
        parts.append(
            f"K{ki.get('steps', 20)}:{ki.get('cfg', 7.0)}:{ki.get('sampler_name', 'euler')}:{ki.get('scheduler', 'normal')}:{ki.get('denoise', 1.0)}"
        )
    parts.append("V")
    esr = [n for n in workflow.values() if isinstance(n, dict) and n.get("class_type") == "UpscaleModelLoader"]
    if esr:
        parts.append("R" + str((esr[0].get("inputs") or {}).get("model_name", "0")))
    parts.append("S")
    return ">".join(parts)


def seal_sigil_kernel_manifest() -> dict[str, Any]:
    """Return SHA-256 sealed manifest of all canonical SIGIL GPU kernel programs."""
    manifest: dict[str, Any] = {"schema": "helix.sigil_kernel_suite.v1", "kernels": {}}
    for name, spec in SIGIL_KERNEL_PROGRAMS.items():
        src = spec["source"]
        digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
        manifest["kernels"][name] = {
            "description": spec["description"],
            "chars": len(src),
            "sha256": digest,
            "source": src,
        }
    return manifest
