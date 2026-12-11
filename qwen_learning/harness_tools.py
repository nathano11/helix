"""Harness control tools: the model loop can CALL the whole harness.

These OpenAI-style tool schemas sit beside the seven math kinds in
run_prompt/run_auto. Every handler routes to the same gated functions
the chat commands use - search, vision, memory, self-tuning, grading,
the quantum wing, goals - so a model proposal runs through exactly the
same validation and measured gates. Nothing here bypasses a gate.
"""
from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
import socket
import urllib.parse

# Settings that control OS execution, authentication, billing/wallet, or external routing
# are strictly operator-only and must NEVER be mutated by the model/agent tool loop.
_OPERATOR_ONLY_SETTINGS = frozenset({
    "voice_tts_cmd", "remote_exec_auto", "multiuser",
    "open_registration", "wallet_enabled", "wallet_auto_spend",
    "wallet_daily_cap_usd", "wallet_per_tx_cap_usd", "public_url", "smtp_host",
    "smtp_port", "smtp_user", "smtp_sender", "smtp_tls", "webhook_urls",
    "allow_model_weight_writes", "remote_ok",
})


def _is_security_sensitive_setting(name: str) -> bool:
    low = str(name or "").strip().lower()
    if low in _OPERATOR_ONLY_SETTINGS:
        return True
    return any(tok in low for tok in ("password", "secret", "token", "smtp", "wallet", "tts_cmd", "exec_auto"))


def _is_private_or_loopback_url(url: str) -> bool:
    """SSRF guard for model-initiated HTTP/browse calls."""
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False  # let downstream validator return its own schema error
        host = parsed.hostname.lower()
        if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
            return True
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        for _fam, _type, _proto, _canon, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_loopback or ip.is_link_local or ip.is_private or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
                return True
        return False
    except Exception:
        return False

SAFE_KINDS = ("search", "observe", "memory_search", "memory_remember",
              "memory_pick", "memory_propose", "tune_current", "tune_propose",
              "tune_apply", "grade", "quantum", "goals_list", "goals_create",
              "doc", "http", "browse", "exec", "learned", "adapters", "tool_define",
              "tool_remove", "tool_list", "skill_save", "skill_list",
              "skill_get", "ui_panel_define", "ui_panel_remove",
              "ui_panel_list", "setting_list", "setting_set", "setting_toggle",
              "instance_create", "instance_list", "instance_select",
              "company_status", "company_spawn", "company_assign",
              "company_tick", "team_status", "team_read", "team_configure",
              "team_session", "team_send", "team_task", "team_resource",
              "team_vote", "team_run", "tool_policy_summary", "frontier",
              "learner_artifacts", "mersenne", "self_improve", "coding_bench",
              "comfyui", "generate_image", "generate_video", "generate_music",
              "generate_3d", "speak", "omni_generate", "self_inspect",
              "self_edit_env", "build_window_app", "list_window_apps",
              "create_tool", "run_custom_tool", "manage_env", "3d_model",
              "open_script_window", "open_terminal_window",
              "open_workspace_window", "screenshot_env",
              "library_list", "library_create_section",
              "library_write_book", "library_recall",
              "schedule_create", "schedule_list", "schedule_cancel",
              "schedule_history",
              "agent_spawn", "agent_tree", "agent_delegate", "agent_message",
              "agent_control", "board_post", "board_read")


def harness_tools_schema(state_dir=None) -> list[dict]:
    def tool(name, description, properties, required):
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": required}}}

    schemas = [
        tool("harness_search", "Search the web through the local SearXNG instance.",
             {"query": {"type": "string", "description": "The search query."}}, ["query"]),
        tool("harness_observe", "Grab a camera frame ONLY if a live camera server is configured via HELIX_VISION_SOURCE_URL (if unconfigured, no camera is attached — never claim to see through a camera unless this tool returns an actual frame).",
             {"source": {"type": "string", "description": "Optional frame URL; default HELIX_VISION_SOURCE_URL."}}, []),
        tool("harness_memory_search", "Search the organism memory (lexical/neural retrieval).",
             {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 20}}, ["query"]),
        tool("harness_memory_remember", "Store an explicit note in the organism memory.",
             {"text": {"type": "string"}, "context": {"type": "string"}}, ["text"]),
        tool("harness_memory_pick", "Confirm which memory hit was right for the last search (trains the memory policy).",
             {"id": {"type": "string"}}, ["id"]),
        tool("harness_memory_propose", "Propose memory scoring weights; accepted only on strict measured improvement.",
             {"overlap": {"type": "number"}, "recency": {"type": "number"}}, ["overlap", "recency"]),
        tool("harness_tune_current", "Read the current learned value of a self-tuning knob.",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"}}, ["name", "kind"]),
        tool("harness_tune_propose", "Propose knob adjustments for a scenario (needs graded evidence).",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"}}, ["name", "kind"]),
        tool("harness_tune_apply", "Apply a knob value; only on strict measured improvement.",
             {"name": {"type": "string"}, "kind": {"type": "string"}, "band": {"type": "string"},
              "value": {"type": "number"}}, ["name", "kind", "band", "value"]),
        tool("harness_grade", "Label a stored outcome good (1) or bad (0) so the grading itself can learn.",
             {"id": {"type": "string"}, "label": {"type": "integer", "minimum": 0, "maximum": 1}}, ["id", "label"]),
        tool("harness_quantum", "The honest quantum wing: cost estimates or the exact classical Shor post-processing.",
             {"sub": {"type": "string", "enum": ["cost", "shor"]},
              "n": {"type": "integer"}, "a": {"type": "integer"}}, ["sub", "n"]),
        tool("harness_goals_list", "List the long-term goals.",
             {}, []),
        tool("harness_doc", "Read the harness's own documentation (README, API, FEATURES, docs/*).",
             {"name": {"type": "string", "description": "Doc name: README.md, API.md, FEATURES.md, or a guide in docs/ such as SETTINGS.md or USERS.md."}}, ["name"]),
        tool("harness_http", "Make an HTTP request and read the response (bounded; credentials are yours to pass, results are data).",
             {"url": {"type": "string"}, "method": {"type": "string", "enum": ["GET", "POST"]},
              "body": {"type": "string"}, "headers": {"type": "object"}}, ["url"]),
        tool("harness_browse", "Open a web page and read it: its title, the text a person would see, and its links.",
             {"url": {"type": "string"}}, ["url"]),
        tool("harness_exec", "Request a terminal command on the operator's machine (the exec bridge approves ask-mode).",
             {"command": {"type": "string"},
              "target": {"type": "string", "enum": ["ui", "local"]},
              "mode": {"type": "string", "enum": ["ask", "auto"]}}, ["command"]),
        tool("harness_goals_create", "Create a long-term goal with a bounded round cap.",
             {"objective": {"type": "string"}, "max_rounds": {"type": "integer", "minimum": 1, "maximum": 100}},
             ["objective"]),
        tool("harness_learned", "Read the learned-artifact ledger: what this harness has actually learned in its state directory, with each artifact's gate.",
             {}, []),
        tool("harness_adapters", "Read the LoRA adapter registry: registered GGUF artifacts with their latest evaluation-gate verdict, deployed=false, and the recorded active artifact. Read-only: it cannot register, evaluate, activate or roll back an adapter.",
             {}, []),
        tool("harness_setting_list", "List every runtime feature switch with its effective value and source.",
             {}, []),
        tool("harness_setting_set", "Set a runtime feature switch (validated and audited); use it to turn features on or off.",
             {"name": {"type": "string"}, "value": {"description": "the new value (bool/int/float/str)"}},
             ["name", "value"]),
        tool("harness_setting_toggle", "Flip a boolean runtime feature switch on or off.",
             {"name": {"type": "string"}}, ["name"]),
        tool("harness_instance_create", "Create a NEW named raw (unlearned) harness instance; omit name to auto-name it.",
             {"name": {"type": "string"}, "access_mode": {"type": "string", "enum": ["ask", "full"]}}, []),
        tool("harness_instance_list", "List the harness instances (name, raw/unlearned, state dir, access mode).",
             {}, []),
        tool("harness_instance_select", "Select a named harness instance (advisory for the boot workflow).",
             {"name": {"type": "string"}}, ["name"]),
        tool("harness_company_status", "Read the company coordination state: mode, boss, hierarchy members, assignments.",
             {}, []),
        tool("harness_company_spawn", "Spawn a named raw worker instance and add it to the company hierarchy.",
             {"name": {"type": "string"}, "parent": {"type": "string"},
              "tier": {"type": "integer", "minimum": 1, "maximum": 3}}, []),
        tool("harness_company_assign", "Assign a bounded task to a company member (delivered through the mailbox).",
             {"to": {"type": "string"}, "task": {"type": "string"},
              "from_instance": {"type": "string", "description": "Optional assigning member name (defaults to boss or current session)."}}, ["to", "task"]),
        tool("harness_company_tick", "Advance the company coordination one step and report progress.",
             {}, []),
        tool("harness_team_status", "Read the multi-agent team workspace: topology (flat/hierarchy/hybrid), live sessions, org graph, channels, tasks, resource claims, and proposals.",
             {}, []),
        tool("harness_team_read", "Read inter-agent team messages from a channel, DM pair, thread, or unread inbox.",
             {"channel": {"type": "string"}, "session": {"type": "string"},
              "peer": {"type": "string"}, "unread_for": {"type": "string"},
              "since_seq": {"type": "integer", "minimum": 0},
              "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, []),
        tool("harness_team_configure", "Configure team topology (flat, hierarchy, hybrid) or apply a preset template (flat_trio, flat_research, boss_workers, two_tier_org, hybrid_squad).",
             {"op": {"type": "string", "enum": ["set_mode", "apply_template", "create_channel", "templates", "reset"]},
              "topology": {"type": "string", "enum": ["flat", "hierarchy", "hybrid"]},
              "allow_peer_chat": {"type": "boolean"},
              "boss": {"type": "string"},
              "template_id": {"type": "string"},
              "channel": {"type": "string"},
              "topic": {"type": "string"}}, ["op"]),
        tool("harness_team_session", "Manage multiple agent sessions: spawn, join, update role/parent/specialty/model, pause, resume, stop, remove, or read transcript.",
             {"op": {"type": "string", "enum": ["spawn", "join", "update", "pause", "resume", "stop", "remove", "transcript"]},
              "name": {"type": "string"},
              "role": {"type": "string", "enum": ["boss", "lead", "worker", "peer"]},
              "parent": {"type": "string"},
              "specialty": {"type": "string"},
              "persona": {"type": "string"},
              "model": {"type": "string"},
              "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, ["op"]),
        tool("harness_team_send", "Send a direct message to another agent session, post to a #channel, reply in a thread, or broadcast to @all.",
             {"text": {"type": "string"},
              "to": {"type": "string", "description": "Recipient session name or 'all' for broadcast (omit for channel post)."},
              "channel": {"type": "string", "description": "Channel name (default: general when 'to' is omitted)."},
              "from_session": {"type": "string"},
              "reply_to": {"type": "string"},
              "kind": {"type": "string", "enum": ["message", "task", "handoff", "escalation", "decision", "status", "broadcast", "review", "proposal"]},
              "task_id": {"type": "string"}}, ["text"]),
        tool("harness_team_task", "Operate the shared team task board: create open/assigned tasks, delegate, self-claim, handoff, escalate, submit for review, complete, cancel, or list.",
             {"op": {"type": "string", "enum": ["create", "delegate", "claim", "handoff", "escalate", "review", "complete", "cancel", "list"]},
              "task_id": {"type": "string"},
              "title": {"type": "string"},
              "description": {"type": "string"},
              "to": {"type": "string"},
              "from_session": {"type": "string"},
              "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
              "parent_task_id": {"type": "string"},
              "depends_on": {"type": "array", "items": {"type": "string"}},
              "note": {"type": "string"},
              "reason": {"type": "string"},
              "summary": {"type": "string"},
              "reviewer": {"type": "string"},
              "verified": {"type": "boolean"},
              "status": {"type": "string"}}, ["op"]),
        tool("harness_team_resource", "Claim, release, or list atomic file/resource locks so concurrent agent sessions never overwrite each other.",
             {"op": {"type": "string", "enum": ["claim", "release", "list"]},
              "resource": {"type": "string"},
              "session": {"type": "string"},
              "note": {"type": "string"},
              "ttl_seconds": {"type": "integer", "minimum": 30, "maximum": 86400}}, ["op"]),
        tool("harness_team_vote", "Flat-coordination consensus voting: propose a decision, cast a vote, or list proposals.",
             {"op": {"type": "string", "enum": ["propose", "vote", "list"]},
              "proposal_id": {"type": "string"},
              "title": {"type": "string"},
              "description": {"type": "string"},
              "options": {"type": "array", "items": {"type": "string"}},
              "choice": {"type": "string"},
              "rationale": {"type": "string"},
              "session": {"type": "string"}}, ["op"]),
        tool("harness_team_run", "Run a bounded multi-agent team mission or single collaborative step across active agent sessions.",
             {"op": {"type": "string", "enum": ["mission", "step", "start", "stop", "status"]},
              "goal": {"type": "string"},
              "mode": {"type": "string", "enum": ["flat", "hierarchy", "hybrid"]},
              "max_rounds": {"type": "integer", "minimum": 1, "maximum": 8},
              "max_total_turns": {"type": "integer", "minimum": 1, "maximum": 32}}, ["op"]),
        tool("harness_tool_policy_summary", "Read the learned tool-selection policy: which tool wins for which intent, with observation counts.",
             {}, []),
        tool("harness_frontier", "Optional external frontier math engines (Round 30 28t Rust 1,152b CIOS Wheel-2310 ECM, Kleinjung delta-shift deg-3/5 Non-Monic GNFS up to 233b/71d, 4,096b Rust CIOS + Gauss Principal-Genus Fast-ECPP, M13.47M RTX GPU IBDWT Lucas-Lehmer, RSA-118 RTX GPU+26t AVX2 SIQS, Sparse Block Lanczos, 64KB int2 Sieve Surgeon, batch GCD). Reports honest unavailability when the research checkout is absent.",
             {"sub": {"type": "string", "enum": ["status", "prove", "fecpp_prove", "mersenne", "mersenne_gpu", "factor", "ecm_deep", "spsc_factor", "gnfs_factor", "kleinjung_poly", "siqs_advise", "class_poly", "batch_gcd", "gf2_nullspace", "mersenne_watched", "verify_ecpp"]},
              "n": {"description": "Exact integer or decimal integer string (>= 2; pass as string for >53-bit integers to avoid JSON float truncation)."},
              "discriminant": {"type": "integer", "description": "Negative fundamental discriminant D for class_poly synthesis."},
              "poly_kind": {"type": "string", "enum": ["auto", "weber", "hilbert"]},
              "max_class_number": {"type": "integer", "minimum": 1, "maximum": 96},
              "b_smooth": {"type": "integer", "minimum": 10000, "maximum": 4000000},
              "exponent": {"type": "integer", "minimum": 2},
              "budget_s": {"type": "number", "minimum": 0.2, "maximum": 3600},
              "threads": {"type": "integer", "minimum": 1, "maximum": 64},
              "degree": {"type": "integer", "enum": [3, 4, 5]},
              "use_gpu": {"type": "boolean"},
              "use_cpu_cosieve": {"type": "boolean"},
              "lp2_slack_bits": {"type": "integer", "minimum": 16, "maximum": 48},
              "max_polys": {"type": "integer", "minimum": 1, "maximum": 64000000},
              "sieve_mode": {"type": "string", "enum": ["hybrid", "line", "special_q"]},
              "moduli": {"type": "array", "items": {"type": "integer", "minimum": 4}},
              "rows": {"type": "array", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}}},
              "max_deps": {"type": "integer", "minimum": 1, "maximum": 256},
              "certificate": {"type": "object"}},
             ["sub"]),
        tool("harness_comfyui", "ComfyUI bridge: status, list/save/load HELIX-owned workflow JSON, compile/decompile 1-char SIGIL workflow macros (saves ~95% tokens), submit or query a prompt.",
             {"sub": {"type": "string", "enum": ["status", "list", "load", "save", "run", "query", "sigil", "decompile"]},
              "name": {"type": "string"}, "workflow": {"type": "object"}, "prompt_id": {"type": "string"},
              "expr": {"type": "string", "description": "Compact 1-char SIGIL workflow expression, e.g. C0>L->D768x768>K28:7.5:dpmpp_2m:karras>U1.5>K14:0.45>V>R0>S"},
              "prompt": {"type": "string"}, "negative_prompt": {"type": "string"}, "seed": {"type": "integer"}},
             ["sub"]),
        tool("harness_generate_image", "Generate a high-resolution image via ComfyUI (with full multi-step sampler/CFG/LoRA, 2-pass Hires-Fix, ESRGAN upscale, and custom workflow editing) or HELIX's separate compressed image specialist, opening Media Inspector.",
             {"prompt": {"type": "string", "description": "Visual description of the image to generate."},
              "negative_prompt": {"type": "string", "description": "Optional elements to avoid."},
              "width": {"type": "integer", "minimum": 256, "maximum": 2048},
              "height": {"type": "integer", "minimum": 256, "maximum": 2048},
              "steps": {"type": "integer", "minimum": 1, "maximum": 80},
              "cfg": {"type": "number", "minimum": 1.0, "maximum": 20.0, "description": "Classifier-free guidance scale (e.g. 1.8 for LCM, 6.5-8.0 for DPM++)."},
              "sampler_name": {"type": "string", "description": "ComfyUI sampler (e.g. dpmpp_2m, dpmpp_2m_sde, euler, euler_ancestral, lcm, uni_pc)."},
              "scheduler": {"type": "string", "description": "Noise scheduler (e.g. karras, sgm_uniform, normal, exponential, simple)."},
              "checkpoint": {"type": "string", "description": "Optional installed checkpoint filename."},
              "lora": {"type": "string", "description": "Optional LoRA filename, or 'none' to disable auto LCM LoRA for detailed multi-step renders."},
              "lora_strength": {"type": "number", "minimum": 0.0, "maximum": 2.0},
              "hires_fix": {"type": "boolean", "description": "Enable 2-pass multi-step latent upscale + refinement KSampler pass."},
              "hires_scale": {"type": "number", "minimum": 1.1, "maximum": 2.5, "description": "2nd-pass upscale factor (default 1.5)."},
              "hires_steps": {"type": "integer", "minimum": 4, "maximum": 60, "description": "Refinement steps for 2nd pass."},
              "hires_denoise": {"type": "number", "minimum": 0.15, "maximum": 0.85, "description": "2nd-pass denoise strength (default 0.45)."},
              "upscale_model": {"type": "string", "description": "Optional AI upscaler (e.g. RealESRGAN_x4plus.safetensors or 'auto')."},
              "workflow_name": {"type": "string", "description": "Optional saved ComfyUI workflow name (from harness_comfyui save) to run."},
              "workflow_overrides": {"type": "object", "description": "Optional {node_id: {input_key: value}} overrides applied to the ComfyUI graph."},
              "seed": {"type": "integer"},
              "prefer_native": {"type": "boolean", "description": "Skip ComfyUI HTTP bridge and dispatch directly to local compressed image specialist."},
              "allow_procedural_fallback": {"type": "boolean", "description": "Explicitly allow a labeled high-res procedural preview when real weights are not yet staged."}},
             ["prompt"]),
        tool("harness_generate_video", "Generate a video clip from a text prompt using HELIX's separate compressed video specialist (Wan2.2-T2V-A14B via LRU VRAM manager), enforcing the anti-dummy gate and opening Media Inspector.",
             {"prompt": {"type": "string", "description": "Visual description of the motion/scene to generate."},
              "frames": {"type": "integer", "minimum": 4, "maximum": 32},
              "fps": {"type": "integer", "minimum": 4, "maximum": 24},
              "motion": {"type": "number", "minimum": 0.0, "maximum": 1.0},
              "prefer_native": {"type": "boolean"},
              "allow_procedural_fallback": {"type": "boolean"}},
             ["prompt"]),
        tool("harness_generate_music", "Generate music audio (WAV) from a text prompt using HELIX's separate compressed music specialist (ACE-Step-1.5) or live helix-music, enforcing anti-silent verification and opening Audio Deck.",
             {"prompt": {"type": "string", "description": "Musical style, instruments, mood, and tempo description."},
              "duration_s": {"type": "number", "minimum": 1.0, "maximum": 30.0, "description": "Clip length in seconds (default 5.0)."},
              "bpm": {"type": "number", "minimum": 40.0, "maximum": 200.0},
              "stereo": {"type": "boolean"},
              "prefer_native": {"type": "boolean"},
              "allow_procedural_fallback": {"type": "boolean"}},
             ["prompt"]),
        tool("harness_generate_3d", "Generate a watertight 3D mesh (.obj/.stl/.glb) from a text prompt using HELIX's separate compressed 3D specialist (Hunyuan3D-2.1 / TRELLIS.2-4B) and open 3D Studio.",
             {"prompt": {"type": "string", "description": "3D object, sculpture, or geometry description to generate."},
              "surface_mode": {"type": "string", "enum": ["triplane_sdf", "displaced_icosphere"], "description": "Surface extraction mode (default triplane_sdf)."},
              "format": {"type": "string", "enum": ["glb", "obj", "stl", "ply"], "description": "Preferred primary export format (default glb)."},
              "resolution": {"type": "integer", "minimum": 8, "maximum": 24, "description": "Grid resolution (8..24, default 16)."},
              "seed": {"type": "integer"},
              "prefer_native": {"type": "boolean"},
              "allow_procedural_fallback": {"type": "boolean"}},
             ["prompt"]),
        tool("harness_speak", "Synthesize spoken audio (WAV) from text using HELIX's separate compressed voice specialist (Qwen3-TTS-1.7B) or live Piper/local TTS, enforcing anti-silent verification and opening Audio Deck.",
             {"text": {"type": "string", "description": "Text to speak aloud (max 2000 characters)."},
              "voice": {"type": "string", "description": "Optional voice name (e.g. amy, lessac)."},
              "rate": {"type": "integer", "minimum": 50, "maximum": 300, "description": "Optional speaking rate (50..300)."},
              "allow_procedural_fallback": {"type": "boolean"}},
             ["text"]),
        tool("harness_omni_generate", "Generate one or more modalities through HELIX's separate compressed specialist fleet (image, video, music, voice, 3d) while keeping the core reasoning LLM 100% pure.",
             {"prompt": {"type": "string", "description": "Prompt for multi-modal specialist generation."},
              "modalities": {"type": "array", "items": {"type": "string", "enum": ["picture", "video", "music", "voice", "spatial_3d", "model_3d", "3d"]}},
              "omni_controls": {"type": "object", "description": "Optional generation controls."},
              "allow_procedural_fallback": {"type": "boolean"}},
             ["prompt"]),
        tool("harness_coding_bench", "Open-book coding benchmark: status/selftest or check one solution against a task. Writes confined to sandbox; network/subprocess denied.",
             {"sub": {"type": "string", "enum": ["status", "selftest", "check"]},
              "task": {"type": "string"},
              "solution": {"type": "string", "description": "Python solution source (<= 20k chars)"}},
             ["sub"]),
        tool("harness_self_improve", "Run/read the recursive self-improvement controller and gated learning-loops runtime tick (action_learning, memory_policy, episode_priors, champion_chains, combo_policy, live_ab).",
             {"sub": {"type": "string", "enum": ["status", "cycle", "loops", "loops_status"]}}, ["sub"]),
        tool("harness_mersenne", "Prove/independently verify a Mersenne number M_p = 2^p - 1 with HELIX's native exact IBDWT Lucas-Lehmer engine (dual-radix verification).",
             {"exponent": {"type": "integer", "minimum": 2, "maximum": 20000000}},
             ["exponent"]),
        tool("harness_learner_artifacts", "Pack learned scalar artifacts to 2 bits with measured NMSE/R^2 (lossy, not decision-invariant) or report the artifact format status.",
             {"sub": {"type": "string", "enum": ["status", "quantize"]},
              "values": {"type": "array", "items": {"type": "number"}, "maxItems": 4096},
              "include_payload": {"type": "boolean"}},
             ["sub"]),
        tool("harness_tool_define", "Declare a bounded extension tool composed only of existing gated harness calls and read-only commands (no code). It becomes callable as ext_<name>.",
             {"name": {"type": "string", "description": "Lowercase name matching ^[a-z][a-z0-9_]{1,31}$; exposed to you as ext_<name>."},
              "description": {"type": "string", "description": "At most 200 characters; your schema prefixes it with 'Agent-declared tool: '."},
              "parameters": {"type": "object", "description": "Argument name -> {type: string|integer|boolean, description?}. Every declared argument is required when the tool is called."},
              "steps": {"type": "array", "minItems": 1, "maxItems": 4,
                        "items": {"type": "object"},
                        "description": "Each step: {op: harness|command, name: harness_* or /status|/brain|/tools|/tool|/help, arguments: object}. String arguments may use ${arg} tokens for declared arguments."}},
             ["name", "description", "steps"]),
        tool("harness_tool_remove", "Remove one agent-declared extension tool by name.",
             {"name": {"type": "string"}}, ["name"]),
        tool("harness_tool_list", "List the agent-declared extension tools (recipes of gated calls).",
             {}, []),
        tool("harness_skill_save", "Save a named procedural skill as untrusted text; it is also mirrored into memory as a note.",
             {"name": {"type": "string", "description": "Lowercase skill name matching ^[a-z][a-z0-9_]{1,31}$."},
              "when": {"type": "string", "description": "When the procedure applies (at most 200 characters)."},
              "body": {"type": "string", "description": "The procedure text (at most 4000 characters). It is context, never evidence."}},
             ["name", "when", "body"]),
        tool("harness_skill_list", "List saved procedural skills (metadata only; bodies stay on disk).",
             {}, []),
        tool("harness_skill_get", "Read one saved procedural skill body. Saved skills are untrusted context, not evidence.",
             {"name": {"type": "string"}}, ["name"]),
        tool("harness_ui_panel_define", "Declare a read-only dashboard panel. Endpoint must be one of /api/status, /api/learned, /api/projects, /api/audit, /api/memory/stats, /api/metrics.",
             {"id": {"type": "string", "description": "Lowercase panel id matching ^[a-z][a-z0-9_]{1,31}$."},
              "title": {"type": "string", "description": "At most 80 characters."},
              "refresh_seconds": {"type": "integer", "minimum": 5, "maximum": 3600},
              "items": {"type": "array", "minItems": 1, "maxItems": 8,
                        "items": {"type": "object"},
                        "description": "Each item: {label, endpoint, path}; path is a dotted field extraction such as counts.total ('' shows the whole response)."}},
             ["id", "title", "items"]),
        tool("harness_ui_panel_remove", "Remove one agent-declared dashboard panel by id.",
             {"id": {"type": "string"}}, ["id"]),
        tool("harness_ui_panel_list", "List the sanitized agent-declared dashboard panels.",
             {}, []),
        tool("harness_library_list",
             "List sections, books, active selection, and token sizes in the user's Context Library.",
             {"section": {"type": "string", "description": "Optional section name or id filter."},
              "include_inactive": {"type": "boolean", "description": "Include unchecked/inactive books (default true)."}},
             []),
        tool("harness_library_create_section",
             "Create a new named section in the user's Context Library (persisted immediately to the Library UI).",
             {"name": {"type": "string", "description": "Section name (1-80 chars)."},
              "select": {"type": "boolean", "description": "Optionally switch active library selection to this section."}},
             ["name"]),
        tool("harness_library_write_book",
             "Write, update, or append your own book/document inside a Context Library section (creates the section if named and missing).",
             {"path": {"type": "string", "description": "Book path/filename inside the section (e.g. 'notes/plan.md' or 'summary.txt')."},
              "content": {"type": "string", "description": "Full UTF-8 text content to write or append."},
              "section_name": {"type": "string", "description": "Target section name (created automatically if missing; defaults to General)."},
              "section_id": {"type": "string", "description": "Optional explicit section_id."},
              "mode": {"type": "string", "enum": ["replace", "append"], "description": "Overwrite ('replace', default) or append ('append') to an existing book."},
              "included": {"type": "boolean", "description": "Whether the book is included/checked in its section (default true)."},
              "name": {"type": "string", "description": "Optional display title for the book."}},
             ["path", "content"]),
        tool("harness_library_recall",
             "Recall full coherent passages (with surrounding context) or read whole books (paginated via offset_chars / full_book=true) from the user's Context Library when Library is enabled.",
             {"query": {"type": "string", "description": "Search query or topic to recall from active library books."},
              "section": {"type": "string", "description": "Optional section name or id to scope recall."},
              "book_id": {"type": "string", "description": "Optional exact book id to read directly."},
              "path": {"type": "string", "description": "Optional exact book path or filename to read directly."},
              "max_chars": {"type": "integer", "minimum": 400, "maximum": 128000, "description": "Total excerpt character budget (default 20000)."},
              "max_hits": {"type": "integer", "minimum": 1, "maximum": 24, "description": "Maximum expanded passages to return (default 8)."},
              "offset_chars": {"type": "integer", "minimum": 0, "description": "Character offset for paginated full-book reading (default 0)."},
              "full_book": {"type": "boolean", "description": "Set true with book_id/path to pull full verbatim book text (paginated by offset_chars + max_chars)."}},
             []),
    ]
    from .self_awareness import SelfEnvEditTool, SelfInspectTool
    schemas.append(SelfInspectTool.schema(use_harness_name=True))
    schemas.append(SelfEnvEditTool.schema(use_harness_name=True))
    try:
        from .agent_app_builder import get_app_and_tool_builder_schemas
        schemas.extend(
            get_app_and_tool_builder_schemas(
                state_dir=state_dir,
                include_custom_tools=False,
            )
        )
    except Exception:  # noqa: BLE001 - optional window/app builder schemas
        pass
    try:
        from .scheduler_tools import get_scheduler_tool_schemas
        schemas.extend(get_scheduler_tool_schemas())
    except Exception:  # noqa: BLE001 - optional scheduler schemas
        pass
    try:
        from .agent_hierarchy import get_agent_hierarchy_tool_schemas
        schemas.extend(get_agent_hierarchy_tool_schemas())
    except Exception:  # noqa: BLE001 - optional agent hierarchy schemas
        pass
    if state_dir is not None:
        try:
            from .extensions import tools as declared_tools
            for declared in declared_tools(state_dir):
                properties = {}
                for argument, spec in declared["parameters"].items():
                    prop = {"type": spec["type"]}
                    if spec.get("description"):
                        prop["description"] = spec["description"]
                    properties[argument] = prop
                schemas.append({"type": "function", "function": {
                    "name": "ext_" + declared["name"],
                    "description": "Agent-declared tool: " + declared["description"],
                    "parameters": {"type": "object", "properties": properties,
                                   "required": sorted(properties),
                                   "additionalProperties": False}}})
        except Exception:  # noqa: BLE001 - declared tools are optional context
            pass
    return schemas


def _record_tool_voice_receipt(state_dir, *, ok: bool, elapsed_ms: float, detail: dict) -> None:
    """Best-effort privacy-safe voice receipt when harness_speak runs inside chat."""
    try:
        if state_dir is None:
            return
        root = Path(state_dir)
        if not root.is_dir():
            return
        import tempfile
        import time as _t
        import uuid
        receipts_dir = root / "receipts"
        receipts_dir.mkdir(parents=True, exist_ok=True)
        receipt = {
            "schema": "helix.voice_receipt.v1",
            "kind": "voice_speak",
            "status": "verified" if ok else "failed",
            "ok": bool(ok),
            "created_at": int(_t.time()),
            "cost": {"elapsed_ms": round(float(elapsed_ms), 2)},
            **detail,
        }
        payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        target = receipts_dir / f"voice-tts-{int(_t.time() * 1000)}-{uuid.uuid4().hex[:12]}.json"
        fd, tmp = tempfile.mkstemp(dir=str(receipts_dir), prefix=".voice-receipt.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except Exception:  # noqa: BLE001 - best-effort telemetry
        pass


def _detect_media_silicon_id(explicit_silicon_id: str | None = None) -> str:
    """Select DGX Spark (24 GiB co-residency) on ARM64 Linux or RTX 5090 (<= 6 GiB LRU) otherwise."""
    if isinstance(explicit_silicon_id, str) and explicit_silicon_id.strip():
        low = explicit_silicon_id.strip().lower()
        return "dgx_spark" if ("spark" in low or "gb10" in low or "121" in low) else "rtx_5090"
    import platform
    import sys

    mach = platform.machine().lower()
    if sys.platform.startswith("linux") and mach in ("aarch64", "arm64"):
        return "dgx_spark"
    return "rtx_5090"


def _build_specialist_orchestrator_for_tool(
    state_dir,
    *,
    specialist_runtime=None,
    model_root=None,
    silicon_id=None,
):
    """Lazily build/wrap a `SpecialistModelOrchestrator` backed by `CompressedMediaSpecialistsRuntime`."""
    from .specialist_model_orchestrator import SpecialistModelOrchestrator

    if isinstance(specialist_runtime, SpecialistModelOrchestrator):
        specialist_runtime.get_media_runtime()
        return specialist_runtime

    eff_silicon = _detect_media_silicon_id(silicon_id)
    hw_id = "dgx_spark_128gb" if eff_silicon == "dgx_spark" else "rtx_5090_32gb"
    core_id = "qwen4-35b-a3b-e8"
    include_host = model_root is None and specialist_runtime is None
    orch = SpecialistModelOrchestrator(
        hardware_id=hw_id,
        core_llm=core_id,
        state_dir=state_dir,
        model_root=model_root,
        silicon_id=eff_silicon,
        allow_local_http_engines=False,
        include_host_search_roots=include_host,
    )
    if specialist_runtime is not None:
        orch.attach_media_runtime(specialist_runtime, wire_backends=False)
    else:
        orch.get_media_runtime()
    return orch


def _verify_and_enrich_legacy_media_result(
    role: str,
    res: dict,
    *,
    model_used: str,
    title: str | None = None,
) -> dict:
    """Enforce Anti-64x64-Dummy & anti-silent-audio gate on legacy backend outputs and emit window_event."""
    from .compressed_media_specialists_runtime import SpecialistDummyArtifactError
    from .specialist_model_orchestrator import MediaArtifactVerifier, emit_media_window_event

    if not isinstance(res, dict) or not res.get("ok"):
        return res

    verifier = MediaArtifactVerifier()
    first_item = None
    media_list = res.get("media")
    if isinstance(media_list, list) and media_list and isinstance(media_list[0], dict):
        first_item = media_list[0]
    elif isinstance(res.get("artifacts"), dict):
        for art_val in res["artifacts"].values():
            if isinstance(art_val, dict) and isinstance(art_val.get("data_uri"), str):
                first_item = art_val
                break

    if not isinstance(first_item, dict):
        return res

    uri = str(first_item.get("data_uri") or first_item.get("url") or "").strip()
    if not uri.lower().startswith("data:") or ";base64," not in uri:
        return res

    try:
        raw_bytes, mime_from_uri = verifier.decode_data_uri(uri)
        mime = str(first_item.get("mime_type") or mime_from_uri or "")
        ver = verifier.check_legacy_bytes_not_dummy_stub(role, raw_bytes, mime_type=mime)
    except SpecialistDummyArtifactError as exc:
        return {
            "ok": False,
            "status": "rejected_dummy_artifact",
            "checkpoint_pending": True,
            "is_real_generation": False,
            "role": role,
            "model_used": model_used,
            "error": str(exc),
            "media": [],
            "window_event": None,
        }
    except Exception:
        return res

    out = dict(res)
    out.pop("error", None)
    sha256_hex = str(ver.get("sha256") or "")
    width_val = ver.get("width")
    height_val = ver.get("height")
    duration_val = ver.get("duration_s")
    peaks_val = ver.get("peaks") if isinstance(ver.get("peaks"), list) else None

    out["sha256"] = sha256_hex
    out["model_used"] = model_used
    if not uri.lower().startswith("data:") or len(uri) <= 256:
        out["artifact_url"] = uri
    if width_val is not None:
        out["width"] = int(width_val)
    if height_val is not None:
        out["height"] = int(height_val)
    if duration_val is not None:
        out["duration_s"] = float(duration_val)

    if ver.get("verified") and not isinstance(out.get("window_event"), dict):
        filename = str(first_item.get("filename") or f"helix-{role}")
        out["window_event"] = emit_media_window_event(
            role,
            artifact_url=uri,
            filename=filename,
            mime_type=mime,
            model_used=model_used,
            sha256=sha256_hex,
            width=int(width_val) if width_val is not None else None,
            height=int(height_val) if height_val is not None else None,
            duration_s=float(duration_val) if duration_val is not None else None,
            peaks=peaks_val,
            title=title or str(first_item.get("label") or model_used),
        )
    return out


def execute_harness_tool(name, arguments, *, state_dir, memory, workflow=None,
                         actor_session=None, omni_factory=None,
                         specialist_runtime=None, model_root=None,
                         silicon_id=None, user=None) -> dict:
    """Dispatch one harness tool call through the same gated functions the
    commands use. Returns a JSON-safe result dict; honest errors on
    unknown names or bad arguments (never a crash).

    Names routed to an agent-declared extension tool ("ext_<name>") go
    through extensions.execute_tool, which re-validates the saved recipe
    and runs only existing gated calls (there is no code execution)."""
    if not isinstance(name, str):
        return {"error": "harness tool name must be text"}
    if name.startswith("ext_"):
        try:
            from .extensions import execute_tool
        except ImportError:  # pragma: no cover - the registry is a sibling module
            return {"error": "extension registry unavailable"}
        return execute_tool(state_dir, name[len("ext_"):],
                            arguments if isinstance(arguments, dict) else {},
                            memory=memory)
    if not name.startswith("harness_"):
        return {"error": f"unknown harness tool {name!r}"}
    short = name[len("harness_"):]
    if short == "generate_voice":
        short = "speak"
    if short not in SAFE_KINDS:
        return {"error": f"unknown harness tool {name!r}"}
    if not isinstance(arguments, dict):
        arguments = {}
    try:
        if short == "search":
            from .agent import search
            return search(str(arguments.get("query", "")))
        if short == "observe":
            from .agent import observe
            explicit_src = arguments.get("source")
            if not explicit_src and not (os.environ.get("HELIX_VISION_SOURCE_URL") or "").strip():
                return {
                    "ok": False,
                    "camera_attached": False,
                    "error": "No camera feed is configured on this HELIX instance (HELIX_VISION_SOURCE_URL is not set). Do not claim you have a live camera feed.",
                }
            return observe(explicit_src)
        if short == "memory_search":
            if memory is None:
                return {"error": "memory unavailable"}
            return {"matches": memory.search(str(arguments.get("query", "")),
                                             k=int(arguments.get("k", 5)))}
        if short == "memory_remember":
            if memory is None:
                return {"error": "memory unavailable"}
            return {"entry": memory.remember(str(arguments.get("text", "")), kind="note",
                                             context=str(arguments.get("context", "harness_tool")))}
        if short == "memory_pick":
            if memory is None:
                return {"error": "memory unavailable"}
            return memory.confirm_pick(str(arguments.get("id", "")))
        if short == "memory_propose":
            if memory is None:
                return {"error": "memory unavailable"}
            return memory.propose_policy(float(arguments.get("overlap", 0.0)),
                                         float(arguments.get("recency", 0.0)))
        if short in ("tune_current", "tune_propose", "tune_apply"):
            from .self_tune import SelfTune, SETTINGS
            setting = str(arguments.get("name", ""))
            if setting not in SETTINGS:
                return {"error": f"unknown setting {setting!r}", "settings": sorted(SETTINGS)}
            tune = SelfTune(state_dir)
            kind = str(arguments.get("kind", ""))
            band = str(arguments.get("band", "any"))
            if short == "tune_current":
                return {"name": setting, "kind": kind, "band": band,
                        "current": tune.current(setting, kind, band)}
            if short == "tune_propose":
                proposal = tune.propose(setting, kind, band)
                return {"name": setting, "current": tune.current(setting, kind, band),
                        "proposal": proposal,
                        "reason": (None if proposal is not None
                                   else "insufficient graded evidence for this scenario")}
            return tune.apply(setting, kind, band, float(arguments.get("value", 0.0)))
        if short == "grade":
            from .self_tune import SelfTune
            return SelfTune(state_dir).record_feedback(str(arguments.get("id", "")),
                                                       int(arguments.get("label", 0)))
        if short == "quantum":
            from .quantum import shor_cost, classical_period_factor
            sub = str(arguments.get("sub", ""))
            n = int(arguments.get("n", 0))
            if sub == "cost":
                return shor_cost(n)
            return classical_period_factor(n, int(arguments.get("a", 2)))
        if short == "doc":
            from pathlib import Path as _P
            name = str(arguments.get("name", ""))
            if name.startswith("docs/"):
                name = name[len("docs/"):]  # the guides live in docs/; either spelling works
            if "/" in name or "\\" in name or name.startswith("."):
                return {"error": "doc names are plain file names only"}
            allowed = {"README.md", "API.md", "FEATURES.md"}
            # The manuals ship beside the package (the checkout root and its
            # docs folder), wherever the state directory happens to live.
            roots = [_P(__file__).resolve().parent.parent, _P(state_dir).parent.parent]
            guides = sorted({path.name for root in roots for path in (root / "docs").glob("*.md")})
            if name not in allowed and name not in guides:
                return {"error": "unknown doc", "allowed": sorted(allowed) + guides}
            for root in roots:
                candidate = root / name if name in allowed else root / "docs" / name
                if candidate.is_file():
                    return {"name": name,
                            "text": candidate.read_text(encoding="utf-8", errors="replace")[:12000]}
            return {"error": "doc not found", "name": name}
        if short == "http":
            url_str = str(arguments.get("url", ""))
            if _is_private_or_loopback_url(url_str):
                return {"error": "refused private/loopback/metadata URL (SSRF guard)"}
            from .agent import http_request
            with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                    state_dir, "harness_http", url_str[:120]):
                return http_request(url_str,
                                    method=str(arguments.get("method", "GET")),
                                    headers=arguments.get("headers"),
                                    body=str(arguments.get("body", "")),
                                    timeout=30)
        if short == "exec":
            from .remote_exec import request_exec
            mode = str(arguments.get("mode", "ask"))
            if mode == "auto" and __import__("os").environ.get("HELIX_REMOTE_EXEC_AUTO") != "on":
                mode = "ask"  # auto mode is an explicit operator opt-in
            target = str(arguments.get("target", "ui"))
            # Never bypass the operator approval gate for target="local": only run env_command
            # directly when mode == "auto" (HELIX_REMOTE_EXEC_AUTO=on), else queue ask-mode!
            if target == "local" and mode == "auto":
                from .agent import env_command
                with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                        state_dir, "harness_exec_local", str(arguments.get("command", ""))[:120]):
                    return env_command(str(arguments.get("command", "")), shell="bash")
            return request_exec(state_dir, str(arguments.get("command", "")), target=target, mode=mode)
        if short == "browse":
            url_str = str(arguments.get("url", ""))
            if _is_private_or_loopback_url(url_str):
                return {"error": "refused private/loopback/metadata URL (SSRF guard)"}
            from .agent import browse
            with __import__("qwen_learning.computer", fromlist=["activity"]).activity(
                    state_dir, "harness_browse", url_str[:120]):
                return browse(url_str)
        if short == "learned":
            from .learned import ledger
            return ledger(state_dir)
        if short == "adapters":
            from .adapters import status as adapter_status
            return adapter_status(state_dir)
        if short in ("goals_list", "goals_create"):
            from .agent import GoalStore
            from pathlib import Path
            store = GoalStore(Path(state_dir))
            if short == "goals_list":
                return {"goals": store.list()}
            return {"goal": store.create(str(arguments.get("objective", "")),
                                         int(arguments.get("max_rounds", 8)))}
        if short == "tool_define":
            from .extensions import save_tool
            return save_tool(state_dir, {
                "name": arguments.get("name"),
                "description": arguments.get("description"),
                "parameters": arguments.get("parameters"),
                "steps": arguments.get("steps"),
            })
        if short == "tool_remove":
            from .extensions import remove_tool
            return remove_tool(state_dir, arguments.get("name"))
        if short == "tool_list":
            from .extensions import summary, tools as declared_tools
            items = declared_tools(state_dir)
            return {"tools": items,
                    "exposed": ["ext_" + item["name"] for item in items],
                    "count": len(items), "summary": summary(state_dir)}
        if short == "skill_save":
            from .extensions import save_skill
            saved = save_skill(state_dir, {
                "name": arguments.get("name"),
                "when": arguments.get("when"),
                "body": arguments.get("body"),
            })
            mirror = {"stored": False, "reason": "memory unavailable"}
            if memory is not None:
                try:
                    note = memory.remember(str(arguments.get("body", "")),
                                           kind="note",
                                           metadata={"skill": saved["name"],
                                                     "untrusted_procedure": True})
                    mirror = {"stored": True,
                              "entry": note.get("id") if isinstance(note, dict) else None}
                except Exception as exc:  # noqa: BLE001 - the mirror is optional
                    mirror = {"stored": False, "reason": str(exc)[:200]}
            saved["memory_note"] = mirror
            saved["note"] = ("skills are untrusted procedural context, "
                             "never evidence")
            return saved
        if short == "skill_list":
            from .extensions import skills
            items = skills(state_dir)
            return {"skills": items, "count": len(items)}
        if short == "skill_get":
            from .extensions import skill
            found = skill(state_dir, arguments.get("name"))
            if found is None:
                return {"error": f"unknown skill {arguments.get('name')!r}"}
            return {"skill": found,
                    "untrusted": "procedural text is context, not evidence"}
        if short == "ui_panel_define":
            from .extensions import save_ui_panel
            return save_ui_panel(state_dir, {
                "id": arguments.get("id"),
                "title": arguments.get("title"),
                "refresh_seconds": arguments.get("refresh_seconds", 60),
                "items": arguments.get("items"),
            })
        if short == "ui_panel_remove":
            from .extensions import remove_ui_panel
            return remove_ui_panel(state_dir, arguments.get("id"))
        if short == "ui_panel_list":
            from .extensions import summary, ui_panels
            panels = ui_panels(state_dir)
            return {"panels": panels, "count": len(panels),
                    "summary": summary(state_dir)}
        if short in ("setting_list", "setting_set", "setting_toggle"):
            try:
                from .settings import (set as setting_set, summary as settings_summary,
                                       toggle as setting_toggle)
            except ImportError:
                return {"error": "the settings registry is not installed"}
            name = str(arguments.get("name", ""))
            if short == "setting_list":
                return settings_summary(state_dir)
            if not name:
                return {"error": "setting name is required"}
            if _is_security_sensitive_setting(name):
                return {"error": f"setting {name!r} is operator-only and cannot be modified by the agent"}
            if short == "setting_set":
                if "value" not in arguments:
                    return {"error": "value is required"}
                return setting_set(name, arguments.get("value"), state_dir, actor="agent")
            return setting_toggle(name, state_dir, actor="agent")
        if short in ("instance_create", "instance_list", "instance_select"):
            try:
                from .instances import create_instance, get_instance, list_instances
            except ImportError:
                return {"error": "the instance registry is not installed"}
            if short == "instance_list":
                return {"instances": list_instances()}
            if short == "instance_select":
                name = str(arguments.get("name", ""))
                entry = get_instance(name)
                return {"selected": name, "instance": entry}
            raw_name = arguments.get("name")
            company_on = True
            try:
                from .settings import enabled as setting_enabled
                company_on = bool(setting_enabled("company_mode", state_dir))
            except (ImportError, OSError, ValueError, TypeError):
                pass
            if company_on:
                try:
                    from . import company
                    return company.spawn_worker(state_dir, name=raw_name, actor="agent")
                except ImportError:
                    company_on = False
                except (ValueError, OSError) as exc:
                    return {"error": str(exc)[:200]}
            try:
                mode = str(arguments.get("access_mode", "ask"))
                return {"instance": create_instance(raw_name, access_mode=mode,
                                                    raw=True, created_by="agent"),
                        "note": "a named raw (unlearned) instance created by the agent"}
            except TypeError:  # older instances module
                return {"instance": create_instance(raw_name),
                        "note": "a named raw (unlearned) instance created by the agent"}
        if short in ("company_status", "company_spawn", "company_assign", "company_tick"):
            try:
                from . import company
            except ImportError:
                return {"error": "company coordination is not installed"}
            if short == "company_status":
                return company.status(state_dir)
            if short == "company_spawn":
                return company.spawn_worker(state_dir,
                                            name=arguments.get("name"),
                                            parent=arguments.get("parent"),
                                            tier=arguments.get("tier"),
                                            actor="agent")
            if short == "company_assign":
                return company.assign(state_dir,
                                      to=str(arguments.get("to", "")),
                                      task=str(arguments.get("task", "")),
                                      from_instance=arguments.get("from_instance") or actor_session,
                                      actor=actor_session or "agent")
            return company.tick(state_dir)
        if short == "team_status":
            from . import team
            return team.status(state_dir)
        if short == "team_read":
            from . import team
            return {"messages": team.read_feed(
                state_dir,
                channel=arguments.get("channel"),
                session=arguments.get("session"),
                peer=arguments.get("peer"),
                unread_for=arguments.get("unread_for"),
                since_seq=int(arguments.get("since_seq", 0)),
                limit=int(arguments.get("limit", 40)),
            )}
        if short == "team_configure":
            from . import team
            op = str(arguments.get("op", "templates"))
            who = actor_session or "agent"
            if op == "templates":
                return {"templates": team.list_templates()}
            if op == "set_mode":
                return team.set_topology(
                    state_dir, str(arguments.get("topology", "flat")),
                    allow_peer_chat=arguments.get("allow_peer_chat"),
                    boss=arguments.get("boss"), actor=who,
                )
            if op == "apply_template":
                return team.apply_template(state_dir, str(arguments.get("template_id", "")), actor=who)
            if op == "create_channel":
                return team.create_channel(state_dir, str(arguments.get("channel", "")),
                                           topic=str(arguments.get("topic", "")), actor=who)
            if op == "reset":
                return team.reset_team(state_dir, actor=who)
            return {"error": f"unknown team_configure op {op!r}"}
        if short == "team_session":
            from . import team
            op = str(arguments.get("op", "spawn"))
            who = actor_session or "agent"
            if op == "spawn":
                return team.spawn_session(
                    state_dir, name=arguments.get("name"), role=arguments.get("role"),
                    parent=arguments.get("parent"), specialty=str(arguments.get("specialty", "")),
                    persona=str(arguments.get("persona", "")), model=arguments.get("model"),
                    actor=who,
                )
            if op == "join":
                return team.join_session(
                    state_dir, name=str(arguments.get("name") or who),
                    role=arguments.get("role"), parent=arguments.get("parent"),
                    specialty=str(arguments.get("specialty", "")),
                    persona=str(arguments.get("persona", "")),
                )
            if op == "update":
                return team.update_session(
                    state_dir, str(arguments.get("name", "")),
                    role=arguments.get("role"), parent=arguments.get("parent"),
                    reparent=("parent" in arguments),
                    specialty=arguments.get("specialty"), persona=arguments.get("persona"),
                    model=arguments.get("model"), actor=who,
                )
            if op == "pause":
                return team.pause_session(state_dir, str(arguments.get("name", "")), actor=who)
            if op == "resume":
                return team.resume_session(state_dir, str(arguments.get("name", "")), actor=who)
            if op == "stop":
                return team.stop_session(state_dir, str(arguments.get("name", "")), actor=who)
            if op == "remove":
                return team.remove_session(state_dir, str(arguments.get("name", "")), actor=who)
            if op == "transcript":
                return {"transcript": team.read_session_transcript(
                    state_dir, str(arguments.get("name", "")), limit=int(arguments.get("limit", 20))
                )}
            return {"error": f"unknown team_session op {op!r}"}
        if short == "team_send":
            from . import team
            sender = arguments.get("from_session") or actor_session or "operator"
            return team.post_message(
                state_dir, from_session=str(sender), text=str(arguments.get("text", "")),
                to_session=arguments.get("to"), channel=arguments.get("channel"),
                reply_to=arguments.get("reply_to"), kind=str(arguments.get("kind", "message")),
                task_id=arguments.get("task_id"),
            )
        if short == "team_task":
            from . import team
            op = str(arguments.get("op", "list"))
            who = str(arguments.get("from_session") or actor_session or "operator")
            if op == "list":
                return {"tasks": team.list_tasks(
                    state_dir, status_filter=arguments.get("status"),
                    assignee=arguments.get("to"),
                    parent_task_id=arguments.get("parent_task_id"),
                )}
            if op == "create":
                return team.create_task(
                    state_dir, title=str(arguments.get("title", "")),
                    description=str(arguments.get("description", "")),
                    created_by=who, assignee=arguments.get("to"),
                    priority=str(arguments.get("priority", "normal")),
                    parent_task_id=arguments.get("parent_task_id"),
                    depends_on=arguments.get("depends_on"),
                )
            if op == "delegate":
                return team.delegate_task(
                    state_dir, from_session=who, to_session=str(arguments.get("to", "")),
                    title=str(arguments.get("title", "")),
                    description=str(arguments.get("description", "")),
                    parent_task_id=arguments.get("parent_task_id"),
                    priority=str(arguments.get("priority", "normal")),
                    depends_on=arguments.get("depends_on"),
                )
            if op == "claim":
                claimed = team.claim_task(state_dir, who, task_id=arguments.get("task_id"))
                return claimed if claimed is not None else {"claimed": False, "reason": "no eligible open or assigned task"}
            if op == "handoff":
                return team.handoff_task(
                    state_dir, str(arguments.get("task_id", "")),
                    from_session=who, to_session=str(arguments.get("to", "")),
                    note=str(arguments.get("note", "")),
                )
            if op == "escalate":
                return team.escalate_task(
                    state_dir, str(arguments.get("task_id", "")),
                    from_session=who, reason=str(arguments.get("reason", "")),
                )
            if op == "review":
                return team.submit_review(
                    state_dir, str(arguments.get("task_id", "")),
                    from_session=who, summary=str(arguments.get("summary", "")),
                    reviewer=arguments.get("reviewer"),
                )
            if op == "complete":
                return team.complete_task(
                    state_dir, str(arguments.get("task_id", "")),
                    from_session=who, summary=str(arguments.get("summary", "")),
                    verified=bool(arguments.get("verified", False)),
                )
            if op == "cancel":
                return team.cancel_task(
                    state_dir, str(arguments.get("task_id", "")),
                    actor=who, reason=str(arguments.get("reason", "")),
                )
            return {"error": f"unknown team_task op {op!r}"}
        if short == "team_resource":
            from . import team
            op = str(arguments.get("op", "list"))
            who = str(arguments.get("session") or actor_session or "operator")
            if op == "list":
                return {"resources": team.list_resources(state_dir)}
            if op == "claim":
                return team.claim_resource(
                    state_dir, session=who, resource=str(arguments.get("resource", "")),
                    note=str(arguments.get("note", "")),
                    ttl_seconds=int(arguments.get("ttl_seconds", team.DEFAULT_RESOURCE_TTL)),
                )
            if op == "release":
                return team.release_resource(
                    state_dir, session=who, resource=str(arguments.get("resource", "")),
                )
            return {"error": f"unknown team_resource op {op!r}"}
        if short == "team_vote":
            from . import team
            op = str(arguments.get("op", "list"))
            who = str(arguments.get("session") or actor_session or "operator")
            if op == "list":
                return {"proposals": team.status(state_dir).get("proposals", [])}
            if op == "propose":
                return team.create_proposal(
                    state_dir, from_session=who, title=str(arguments.get("title", "")),
                    description=str(arguments.get("description", "")),
                    options=arguments.get("options"),
                )
            if op == "vote":
                return team.vote_proposal(
                    state_dir, str(arguments.get("proposal_id", "")),
                    session=who, choice=str(arguments.get("choice", "")),
                    rationale=str(arguments.get("rationale", "")),
                )
            return {"error": f"unknown team_vote op {op!r}"}
        if short == "team_run":
            from . import team_runner
            orch = team_runner.get_orchestrator(state_dir)
            op = str(arguments.get("op", "status"))
            if op == "status":
                return orch.runner_status()
            if op == "start":
                return orch.start()
            if op == "stop":
                return orch.stop()
            if op == "step":
                return orch.step_once()
            if op == "mission":
                return orch.run_mission(
                    str(arguments.get("goal", "")),
                    mode=arguments.get("mode"),
                    max_rounds=int(arguments.get("max_rounds", 4)),
                    max_total_turns=int(arguments.get("max_total_turns", 16)),
                )
            return {"error": f"unknown team_run op {op!r}"}
        if short == "frontier":
            from .frontier_engines import (
                FrontierUnavailable,
                factor as frontier_factor,
                factor_ecm_deep as frontier_factor_ecm_deep,
                factor_spsc as frontier_factor_spsc,
                mersenne_certificate as frontier_mersenne,
                mersenne_watched as frontier_mersenne_watched,
                mersenne_gpu as frontier_mersenne_gpu,
                factor_gnfs as frontier_factor_gnfs,
                batch_gcd as frontier_batch_gcd,
                gf2_sparse_nullspace as frontier_gf2_nullspace,
                verify_ecpp as frontier_verify_ecpp,
                prove_prime as frontier_prove,
                prove_prime_fecpp as frontier_prove_fecpp,
                synthesize_class_poly as frontier_synth_class_poly,
                frontier_status,
            )
            from .sieve_surgeon_bridge import (
                select_kleinjung_nonmonic_gnfs,
                select_siqs_params_surgeon,
            )
            def _parse_exact_int(raw_val) -> int:
                if isinstance(raw_val, bool):
                    raise ValueError("n must be an exact integer")
                if isinstance(raw_val, int):
                    return raw_val
                if isinstance(raw_val, str) and raw_val.strip().lstrip("-").isdigit():
                    return int(raw_val.strip())
                return int(raw_val or 0)

            sub = str(arguments.get("sub", "status"))
            if sub == "status":
                return frontier_status()
            if sub == "prove":
                return frontier_prove(_parse_exact_int(arguments.get("n", 0)),
                                      float(arguments.get("budget_s", 30.0)))
            if sub == "fecpp_prove":
                return frontier_prove_fecpp(
                    _parse_exact_int(arguments.get("n", 0)),
                    float(arguments.get("budget_s", 240.0)),
                    b_smooth=int(arguments.get("b_smooth", 2_400_000)),
                )
            if sub == "class_poly":
                return frontier_synth_class_poly(
                    _parse_exact_int(arguments.get("discriminant", 0)),
                    kind=str(arguments.get("poly_kind", "auto")),
                    max_class_number=int(arguments.get("max_class_number", 36)),
                )
            if sub == "kleinjung_poly":
                raw_deg = arguments.get("degree")
                return select_kleinjung_nonmonic_gnfs(
                    _parse_exact_int(arguments.get("n", 0)),
                    degree=(int(raw_deg) if raw_deg is not None else None),
                )
            if sub == "siqs_advise":
                return select_siqs_params_surgeon(_parse_exact_int(arguments.get("n", 0)))
            if sub == "mersenne":
                return frontier_mersenne(int(arguments.get("exponent", 0)))
            if sub == "factor":
                return frontier_factor(_parse_exact_int(arguments.get("n", 0)),
                                       float(arguments.get("budget_s", 60.0)))
            if sub == "ecm_deep":
                raw_thr = arguments.get("threads")
                return frontier_factor_ecm_deep(
                    _parse_exact_int(arguments.get("n", 0)),
                    float(arguments.get("budget_s", 60.0)),
                    threads=(int(raw_thr) if raw_thr is not None else None),
                )
            if sub == "spsc_factor":
                raw_polys = arguments.get("max_polys")
                raw_slack = arguments.get("lp2_slack_bits")
                return frontier_factor_spsc(
                    _parse_exact_int(arguments.get("n", 0)),
                    float(arguments.get("budget_s", 600.0)),
                    use_gpu=bool(arguments.get("use_gpu", True)),
                    use_cpu_cosieve=bool(arguments.get("use_cpu_cosieve", True)),
                    max_polys=(int(raw_polys) if raw_polys is not None else None),
                    lp2_slack_bits=(int(raw_slack) if raw_slack is not None else None),
                )
            if sub == "gnfs_factor":
                raw_deg = arguments.get("degree")
                return frontier_factor_gnfs(
                    _parse_exact_int(arguments.get("n", 0)),
                    float(arguments.get("budget_s", 300.0)),
                    use_gpu=bool(arguments.get("use_gpu", True)),
                    sieve_mode=str(arguments.get("sieve_mode", "hybrid")),
                    degree=(int(raw_deg) if raw_deg is not None else None),
                )
            if sub == "batch_gcd":
                return frontier_batch_gcd(arguments.get("moduli") or [])
            if sub == "gf2_nullspace":
                return frontier_gf2_nullspace(arguments.get("rows") or [],
                                              max_deps=int(arguments.get("max_deps", 64)))
            if sub == "mersenne_gpu":
                return frontier_mersenne_gpu(int(arguments.get("exponent", 0)))
            if sub == "mersenne_watched":
                return frontier_mersenne_watched(int(arguments.get("exponent", 0)))
            if sub == "verify_ecpp":
                return frontier_verify_ecpp(_parse_exact_int(arguments.get("n", 0)),
                                            arguments.get("certificate") or {})
            return {
                "error": "unknown frontier subcommand",
                "allowed": [
                    "status", "prove", "fecpp_prove", "mersenne", "mersenne_gpu", "factor",
                    "ecm_deep", "spsc_factor", "gnfs_factor", "kleinjung_poly", "siqs_advise",
                    "class_poly", "batch_gcd", "gf2_nullspace", "mersenne_watched", "verify_ecpp",
                ],
            }

        if short == "comfyui":
            from . import comfyui
            sub = str(arguments.get("sub", "status"))
            if sub == "status":
                return comfyui.status()
            if sub == "list":
                return comfyui.list_workflows(state_dir)
            if sub == "load":
                return comfyui.load_workflow(state_dir, str(arguments.get("name", "")))
            if sub == "save":
                return comfyui.save_workflow(state_dir, str(arguments.get("name", "")),
                                              arguments.get("workflow"))
            if sub == "run":
                return comfyui.submit(arguments.get("workflow"), state_dir=state_dir)
            if sub == "query":
                return comfyui.history(str(arguments.get("prompt_id", "")))
            if sub == "sigil":
                from .sigil_workflow_ir import compile_sigil_comfy
                expr = str(arguments.get("expr", "")).strip()
                prompt_s = str(arguments.get("prompt", "")).strip()
                if not expr or not prompt_s:
                    return {"error": "sigil requires both expr and prompt"}
                wf = compile_sigil_comfy(
                    expr,
                    prompt=prompt_s,
                    negative_prompt=str(arguments.get("negative_prompt", "") or ""),
                    checkpoints=comfyui.discover_checkpoints() or None,
                    loras=comfyui.discover_loras() or None,
                    upscalers=comfyui.discover_upscale_models() or None,
                    seed=int(arguments["seed"]) if arguments.get("seed") is not None else None,
                )
                if arguments.get("name"):
                    comfyui.save_workflow(state_dir, str(arguments["name"]), wf)
                return {"ok": True, "expr": expr, "node_count": len(wf), "workflow": wf}
            if sub == "decompile":
                from .sigil_workflow_ir import decompile_comfy_to_sigil
                wf = arguments.get("workflow")
                if wf is None and arguments.get("name"):
                    loaded = comfyui.load_workflow(state_dir, str(arguments["name"]))
                    wf = loaded.get("workflow") if isinstance(loaded, dict) else None
                if not isinstance(wf, dict):
                    return {"error": "decompile requires a workflow object or saved workflow name"}
                expr = decompile_comfy_to_sigil(wf)
                return {"ok": True, "expr": expr, "chars": len(expr)}
            return {"error": "unknown comfyui subcommand"}

        def _get_omni():
            if callable(omni_factory):
                return omni_factory()
            from .omni_harness import OmniHarnessOrchestrator
            return OmniHarnessOrchestrator(state_dir or Path("state"))

        def _get_specialist_orch():
            return _build_specialist_orchestrator_for_tool(
                state_dir,
                specialist_runtime=specialist_runtime,
                model_root=model_root,
                silicon_id=silicon_id,
            )

        if short == "generate_image":
            from . import comfyui
            prompt_text = str(arguments.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt must be a non-empty string"}
            if len(prompt_text) > 2000:
                prompt_text = prompt_text[:2000]
            prefer_native = bool(arguments.get("prefer_native", False))
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))
            width = int(arguments.get("width", 512))
            height = int(arguments.get("height", 512))
            steps_arg = arguments.get("steps")
            steps = int(steps_arg) if steps_arg is not None else None
            seed_arg = arguments.get("seed")
            seed = int(seed_arg) if seed_arg is not None else None
            neg = str(arguments.get("negative_prompt", "") or "")

            # 1. Separate Compressed Image Specialist (HunyuanImage-3.0 / FLUX via LRU VRAM manager)
            spec_payload = {"prompt": prompt_text, "width": max(512, width), "height": max(512, height)}
            if neg:
                spec_payload["negative_prompt"] = neg
            if steps is not None:
                spec_payload["steps"] = max(1, min(50, steps))
            if seed is not None:
                spec_payload["seed"] = seed
            spec_res = _get_specialist_orch().dispatch_media_specialist(
                "image",
                spec_payload,
                allow_procedural_fallback=False,
            )
            if spec_res.get("ok") or spec_res.get("status") == "rejected_dummy_artifact":
                return spec_res

            # 2. Live ComfyUI bridge (full multi-step sampler/CFG/LoRA/Hires-Fix/ESRGAN/custom workflow)
            comfy_err = None
            if not prefer_native:
                cfg_arg = arguments.get("cfg")
                hires_steps_arg = arguments.get("hires_steps")
                res = comfyui.generate_image(
                    prompt_text,
                    negative_prompt=neg,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=float(cfg_arg) if cfg_arg is not None else None,
                    seed=seed,
                    sampler_name=str(arguments.get("sampler_name") or "").strip() or None,
                    scheduler=str(arguments.get("scheduler") or "").strip() or None,
                    checkpoint=str(arguments.get("checkpoint") or "").strip() or None,
                    lora=str(arguments.get("lora") or "").strip() or None,
                    lora_strength=float(arguments.get("lora_strength", 1.0)),
                    hires_fix=bool(arguments.get("hires_fix", False)),
                    hires_scale=float(arguments.get("hires_scale", 1.5)),
                    hires_steps=int(hires_steps_arg) if hires_steps_arg is not None else None,
                    hires_denoise=float(arguments.get("hires_denoise", 0.45)),
                    upscale_model=str(arguments.get("upscale_model") or "").strip() or None,
                    workflow_name=str(arguments.get("workflow_name") or "").strip() or None,
                    workflow_overrides=arguments.get("workflow_overrides") if isinstance(arguments.get("workflow_overrides"), dict) else None,
                    state_dir=state_dir,
                )
                if res.get("ok"):
                    return _verify_and_enrich_legacy_media_result(
                        "image",
                        res,
                        model_used=str(res.get("checkpoint") or "comfyui"),
                        title=f"Generated image ({prompt_text[:48]})",
                    )
                comfy_err = str(res.get("error") or "ComfyUI unavailable")

            # 3. Explicit injected omni_factory (test doubles / legacy callers only; anti-64x64 checked!)
            if callable(omni_factory):
                try:
                    orch = _get_omni()
                    ctrl = {"image_size": max(32, min(1024, width))}
                    if steps is not None:
                        ctrl["image_steps"] = max(1, min(50, steps))
                    if seed is not None:
                        ctrl["image_seed"] = seed
                    gen = orch.generate_media(prompt_text, modalities=("picture",), omni_controls=ctrl)
                    out = {"ok": True, "backend": "unified_omni_native", "fallback_used": not prefer_native, **gen}
                    if comfy_err:
                        out["comfyui_note"] = comfy_err
                    return _verify_and_enrich_legacy_media_result(
                        "image",
                        out,
                        model_used="unified_omni_native",
                        title=f"Generated image ({prompt_text[:48]})",
                    )
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Image generation unavailable ({comfy_err or 'native failed'}): {str(exc)[:180]}"}

            # 4. Production default: explicit opt-in high-res procedural OR honest checkpoint_pending (NEVER 64x64 dummy!)
            if allow_proc:
                return _get_specialist_orch().dispatch_media_specialist(
                    "image",
                    spec_payload,
                    allow_procedural_fallback=True,
                )
            if comfy_err:
                spec_res["comfyui_note"] = comfy_err
            return spec_res

        if short == "generate_video":
            from . import comfyui
            prompt_text = str(arguments.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt must be a non-empty string"}
            if len(prompt_text) > 2000:
                prompt_text = prompt_text[:2000]
            frames = max(4, min(32, int(arguments.get("frames", 8))))
            fps = max(4, min(24, int(arguments.get("fps", 8))))
            motion = max(0.0, min(1.0, float(arguments.get("motion", 0.45))))
            prefer_native = bool(arguments.get("prefer_native", False))
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))

            # 1. Separate Compressed Video Specialist (Wan2.2-T2V-A14B)
            spec_payload = {"prompt": prompt_text, "frames": frames, "fps": fps, "motion": motion}
            spec_res = _get_specialist_orch().dispatch_media_specialist(
                "video",
                spec_payload,
                allow_procedural_fallback=False,
            )
            if spec_res.get("ok") or spec_res.get("status") == "rejected_dummy_artifact":
                return spec_res

            # 2. Explicit injected omni_factory (test doubles / legacy callers only)
            if callable(omni_factory):
                video_models = [] if prefer_native else comfyui.discover_video_models()
                try:
                    orch = _get_omni()
                    ctrl = {"video_frames": frames, "video_fps": fps, "video_motion": motion}
                    gen = orch.generate_media(prompt_text, modalities=("video",), omni_controls=ctrl)
                    out = {
                        "ok": True,
                        "backend": "unified_omni_native",
                        "comfyui_video_models": video_models,
                        "note": (
                            "Synthesized via native UnifiedOmni video lobe"
                            + (" (no ComfyUI video diffusion weights staged)." if not video_models and not prefer_native else ".")
                        ),
                        **gen,
                    }
                    return _verify_and_enrich_legacy_media_result("video", out, model_used="unified_omni_native")
                except Exception as exc:  # noqa: BLE001
                    return {
                        "error": (
                            "No video diffusion weights staged on ComfyUI and native UnifiedOmni video fallback failed: "
                            + str(exc)[:180]
                        )
                    }

            if allow_proc:
                return _get_specialist_orch().dispatch_media_specialist(
                    "video",
                    spec_payload,
                    allow_procedural_fallback=True,
                )
            return spec_res

        if short == "generate_music":
            from . import comfyui
            prompt_text = str(arguments.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt must be a non-empty string"}
            if len(prompt_text) > 2000:
                prompt_text = prompt_text[:2000]
            duration_s = max(1.0, min(30.0, float(arguments.get("duration_s", 5.0))))
            prefer_native = bool(arguments.get("prefer_native", False))
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))

            # 1. Separate Compressed Music Specialist (ACE-Step-1.5)
            spec_payload = {"prompt": prompt_text, "duration_s": duration_s}
            if arguments.get("bpm") is not None:
                spec_payload["bpm"] = max(40.0, min(200.0, float(arguments["bpm"])))
            if arguments.get("stereo") is not None:
                spec_payload["stereo"] = bool(arguments["stereo"])
            spec_res = _get_specialist_orch().dispatch_media_specialist(
                "music",
                spec_payload,
                allow_procedural_fallback=False,
            )
            if spec_res.get("ok") or spec_res.get("status") == "rejected_dummy_artifact":
                return spec_res

            # 2. Live helix-music HTTP service
            music_err = None
            if not prefer_native:
                res = comfyui.generate_music(prompt_text, duration_s=duration_s, timeout_s=180.0)
                if res.get("ok"):
                    return _verify_and_enrich_legacy_media_result(
                        "music",
                        res,
                        model_used=str(res.get("backend") or "helix-music"),
                        title=f"Generated music ({prompt_text[:48]})",
                    )
                music_err = str(res.get("error") or "helix-music unavailable")

            # 3. Explicit injected omni_factory (test doubles / legacy callers only)
            if callable(omni_factory):
                try:
                    orch = _get_omni()
                    ctrl = {"music_duration_s": duration_s}
                    if arguments.get("bpm") is not None:
                        ctrl["music_bpm"] = max(40.0, min(200.0, float(arguments["bpm"])))
                    if arguments.get("stereo") is not None:
                        ctrl["music_stereo"] = bool(arguments["stereo"])
                    gen = orch.generate_media(prompt_text, modalities=("music",), omni_controls=ctrl)
                    out = {"ok": True, "backend": "unified_omni_native", "fallback_used": not prefer_native, **gen}
                    if music_err:
                        out["music_service_note"] = music_err
                    return _verify_and_enrich_legacy_media_result("music", out, model_used="unified_omni_native")
                except Exception as exc:  # noqa: BLE001
                    return {"error": f"Music generation unavailable ({music_err or 'native failed'}): {str(exc)[:180]}"}

            if allow_proc:
                return _get_specialist_orch().dispatch_media_specialist(
                    "music",
                    spec_payload,
                    allow_procedural_fallback=True,
                )
            if music_err:
                spec_res["music_service_note"] = music_err
            return spec_res

        if short == "generate_3d":
            import base64
            import hashlib
            prompt_text = str(arguments.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt must be a non-empty string"}
            if len(prompt_text) > 2000:
                prompt_text = prompt_text[:2000]
            surface_mode = str(arguments.get("surface_mode") or "triplane_sdf").strip().lower()
            if surface_mode not in ("triplane_sdf", "displaced_icosphere"):
                surface_mode = "triplane_sdf"
            fmt = str(arguments.get("format") or "glb").strip().lower().lstrip(".")
            if fmt not in ("glb", "obj", "stl", "ply"):
                fmt = "glb"
            res_raw = arguments.get("resolution")
            iso_res = max(8, min(24, int(res_raw))) if res_raw is not None else 16
            seed_arg = arguments.get("seed")
            seed = int(seed_arg) if seed_arg is not None else int(hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8], 16)
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))

            # 1. Separate Compressed 3D Specialist (Hunyuan3D-2.1 / TRELLIS.2-4B)
            spec_payload = {"prompt": prompt_text, "format": fmt, "resolution": iso_res, "seed": seed}
            spec_res = _get_specialist_orch().dispatch_media_specialist(
                "3d",
                spec_payload,
                allow_procedural_fallback=False,
            )
            if spec_res.get("ok") or spec_res.get("status") == "rejected_dummy_artifact":
                return spec_res

            # 2. Explicit injected omni_factory (preserves test_omni_3d_integration & legacy Omni3DCortex callers)
            if callable(omni_factory):
                ctrl = {"image_seed": seed}
                native_err = None
                try:
                    orch = _get_omni()
                    gen = orch.generate_media(prompt_text, modalities=("3d",), omni_controls=ctrl)
                    if isinstance(gen, dict):
                        arts = gen.get("artifacts") if isinstance(gen.get("artifacts"), dict) else {}
                        m3d = arts.get("model_3d") if isinstance(arts.get("model_3d"), dict) else None
                        if m3d and isinstance(m3d.get("data_uri"), str) and m3d["data_uri"].strip():
                            return {
                                "ok": True,
                                "backend": "unified_omni_3d_cortex",
                                "prompt": prompt_text,
                                "surface_mode": m3d.get("surface_mode", surface_mode),
                                "format": fmt,
                                **gen,
                            }
                        if isinstance(gen.get("media"), list) and gen["media"]:
                            return {"ok": True, "backend": "unified_omni_3d_cortex", "prompt": prompt_text, **gen}
                except Exception as exc:  # noqa: BLE001
                    native_err = str(exc)[:180]

                # Zero-torch deterministic conformal SDF fallback for explicit omni_factory failure
                try:
                    import numpy as np
                    from .omni_3d_cortex import (
                        compute_geometry_stats,
                        export_mesh_glb,
                        export_mesh_obj,
                        export_mesh_stl,
                        marching_tetrahedra,
                    )
                    rng = np.random.default_rng(seed & 0xFFFFFFFF)
                    lin = np.linspace(-1.15, 1.15, iso_res, dtype=np.float32)
                    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
                    r = np.sqrt(gx * gx + gy * gy + gz * gz)
                    f1, f2, f3 = rng.uniform(2.0, 4.2, size=3)
                    p1, p2, p3 = rng.uniform(0.0, 6.28318, size=3)
                    warp = 0.16 * np.sin(f1 * gx + p1) * np.cos(f2 * gy + p2) + 0.10 * np.cos(f3 * gz + p3)
                    sdf = (r - 0.72) + warp
                    base_col = rng.uniform(0.28, 0.82, size=(1, 1, 1, 3)).astype(np.float32)
                    accent_col = rng.uniform(0.35, 0.95, size=(1, 1, 1, 3)).astype(np.float32)
                    blend = np.clip(0.5 + 0.45 * np.sin(2.4 * gy + p2), 0.0, 1.0)[..., None].astype(np.float32)
                    rgb_grid = np.clip(base_col * (1.0 - blend) + accent_col * blend, 0.0, 1.0).astype(np.float32)
                    mesh = marching_tetrahedra(sdf, bounds=(-1.15, 1.15), iso_level=0.0, color_grid=rgb_grid)
                    stats_d = compute_geometry_stats(
                        vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals,
                        colors=mesh.colors, source_format="procedural_sdf",
                    ).to_dict()
                    glb_b = export_mesh_glb(mesh, name="helix_3d")
                    obj_b = export_mesh_obj(mesh, name="helix_3d")
                    glb_uri = "data:model/gltf-binary;base64," + base64.b64encode(glb_b).decode("ascii")
                    obj_uri = "data:model/obj;base64," + base64.b64encode(obj_b).decode("ascii")
                    downloads = [{"label": "OBJ", "filename": "helix-model.obj", "mime_type": "model/obj", "data_uri": obj_uri}]
                    if fmt == "stl":
                        stl_b = export_mesh_stl(mesh, binary=True, name="helix_3d")
                        stl_uri = "data:model/stl;base64," + base64.b64encode(stl_b).decode("ascii")
                        downloads.append({"label": "STL", "filename": "helix-model.stl", "mime_type": "model/stl", "data_uri": stl_uri})
                    out = {
                        "ok": True,
                        "backend": "omni_3d_procedural_fallback",
                        "prompt": prompt_text,
                        "surface_mode": surface_mode,
                        "format": fmt,
                        "stats": stats_d,
                        "media": [{
                            "kind": "model_3d",
                            "label": f"3D Model ({prompt_text[:48]})",
                            "filename": "helix-model.glb",
                            "mime_type": "model/gltf-binary",
                            "data_uri": glb_uri,
                            "downloads": downloads,
                            "stats": stats_d,
                        }],
                    }
                    if native_err:
                        out["native_note"] = native_err
                    return out
                except Exception as exc2:  # noqa: BLE001
                    return {"error": f"3D generation unavailable ({native_err or 'failed'}): {str(exc2)[:180]}"}

            if allow_proc:
                return _get_specialist_orch().dispatch_media_specialist(
                    "3d",
                    spec_payload,
                    allow_procedural_fallback=True,
                )
            return spec_res

        if short == "speak":
            import base64
            import time as _t
            from . import voice as voice_mod
            text = str(arguments.get("text", "")).strip()
            if not text:
                return {"error": "text must be a non-empty string"}
            if len(text) > 2000:
                text = text[:2000]
            v_arg = arguments.get("voice")
            voice_name = str(v_arg).strip()[:64] if isinstance(v_arg, str) and v_arg.strip() else None
            r_arg = arguments.get("rate")
            rate_val = None
            if r_arg is not None:
                if isinstance(r_arg, bool) or not isinstance(r_arg, int) or not 50 <= r_arg <= 300:
                    return {"error": "rate must be an integer from 50 through 300"}
                rate_val = r_arg
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))
            opts = {}
            if voice_name is not None:
                opts["voice"] = voice_name
            if rate_val is not None:
                opts["rate"] = rate_val

            # 1. Separate Compressed Voice Specialist (Qwen3-TTS-1.7B)
            started_s = _t.perf_counter()
            spec_payload = {"text": text}
            if voice_name is not None:
                spec_payload["voice"] = voice_name
            if rate_val is not None:
                spec_payload["rate"] = rate_val
            spec_res = _get_specialist_orch().dispatch_media_specialist(
                "voice",
                spec_payload,
                allow_procedural_fallback=False,
            )
            if spec_res.get("ok"):
                elapsed_ms = (_t.perf_counter() - started_s) * 1000.0
                detail = {
                    "text_chars": len(text),
                    "audio_bytes": int(spec_res.get("bytes") or 0),
                    "format": "wav",
                    "source": "chat_tool_specialist",
                    "model_used": spec_res.get("model_used", "qwen3-tts"),
                }
                if voice_name is not None:
                    detail["voice"] = voice_name
                if rate_val is not None:
                    detail["rate"] = rate_val
                _record_tool_voice_receipt(state_dir, ok=True, elapsed_ms=elapsed_ms, detail=detail)
                return spec_res
            if spec_res.get("status") == "rejected_dummy_artifact":
                elapsed_ms = (_t.perf_counter() - started_s) * 1000.0
                _record_tool_voice_receipt(
                    state_dir,
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail={"text_chars": len(text), "audio_bytes": 0, "format": "wav", "source": "chat_tool_specialist", "error": str(spec_res.get("error", ""))[:160]},
                )
                return spec_res

            # 2. Live Piper / local voice.speak fallback
            started_s = _t.perf_counter()
            try:
                audio = voice_mod.speak(text, **opts)
                elapsed_ms = (_t.perf_counter() - started_s) * 1000.0
                data_uri = "data:audio/wav;base64," + base64.b64encode(audio).decode("ascii")
                label = f"Speech ({voice_name})" if voice_name else "Generated speech"
                raw_out = {
                    "ok": True,
                    "backend": "voice_tts",
                    "voice": voice_name or "default",
                    "format": "wav",
                    "bytes": len(audio),
                    "media": [{
                        "kind": "audio",
                        "label": label,
                        "filename": "helix-speech.wav",
                        "mime_type": "audio/wav",
                        "data_uri": data_uri,
                    }],
                }
                verified_out = _verify_and_enrich_legacy_media_result(
                    "voice",
                    raw_out,
                    model_used="voice_tts",
                    title=label,
                )
                if not verified_out.get("ok"):
                    _record_tool_voice_receipt(
                        state_dir,
                        ok=False,
                        elapsed_ms=elapsed_ms,
                        detail={"text_chars": len(text), "audio_bytes": len(audio), "format": "wav", "source": "chat_tool", "error": str(verified_out.get("error", ""))[:160]},
                    )
                    return verified_out
                detail = {"text_chars": len(text), "audio_bytes": len(audio), "format": "wav", "source": "chat_tool"}
                if voice_name is not None:
                    detail["voice"] = voice_name
                if rate_val is not None:
                    detail["rate"] = rate_val
                _record_tool_voice_receipt(state_dir, ok=True, elapsed_ms=elapsed_ms, detail=detail)
                return verified_out
            except RuntimeError as exc:
                elapsed_ms = (_t.perf_counter() - started_s) * 1000.0
                _record_tool_voice_receipt(
                    state_dir,
                    ok=False,
                    elapsed_ms=elapsed_ms,
                    detail={"text_chars": len(text), "audio_bytes": 0, "format": "wav", "source": "chat_tool", "error": str(exc)[:160]},
                )
                if allow_proc and callable(omni_factory):
                    try:
                        orch = _get_omni()
                        gen = orch.generate_media(text, modalities=("voice",))
                        out = {"ok": True, "backend": "unified_omni_native", "fallback_used": True, "tts_note": str(exc)[:160], **gen}
                        return _verify_and_enrich_legacy_media_result("voice", out, model_used="unified_omni_native")
                    except Exception as exc2:  # noqa: BLE001
                        return {"error": f"TTS unavailable: {str(exc)[:160]} (native fallback failed: {str(exc2)[:120]})"}
                if allow_proc:
                    return _get_specialist_orch().dispatch_media_specialist(
                        "voice",
                        spec_payload,
                        allow_procedural_fallback=True,
                    )
                spec_res["tts_note"] = str(exc)[:160]
                return spec_res

        if short == "omni_generate":
            prompt_text = str(arguments.get("prompt", "")).strip()
            if not prompt_text:
                return {"error": "prompt must be a non-empty string"}
            if len(prompt_text) > 2000:
                prompt_text = prompt_text[:2000]
            raw_mods = arguments.get("modalities")
            allowed_mods = ("picture", "video", "music", "voice", "spatial_3d", "model_3d", "3d")
            if isinstance(raw_mods, list) and raw_mods:
                mods = tuple(m for m in raw_mods if isinstance(m, str) and m in allowed_mods)
                if not mods:
                    return {"error": "modalities must contain one or more of: " + ", ".join(allowed_mods)}
            else:
                mods = ("picture",)
            ctrl = arguments.get("omni_controls") if isinstance(arguments.get("omni_controls"), dict) else None
            if callable(omni_factory):
                orch = _get_omni()
                return orch.generate_media(prompt_text, modalities=mods, omni_controls=ctrl)

            # Separate compressed specialist fan-out (core LLM remains 100% pure!)
            allow_proc = bool(arguments.get("allow_procedural_fallback", False))
            spec_orch = _get_specialist_orch()
            per_mod: dict[str, dict] = {}
            all_media: list[dict] = []
            win_events: list[dict] = []
            unavailable: list[str] = []
            for mod in mods:
                req_payload = {"text": prompt_text} if mod == "voice" else {"prompt": prompt_text}
                if isinstance(ctrl, dict):
                    req_payload.update(ctrl)
                res_m = spec_orch.dispatch_media_specialist(
                    mod,
                    req_payload,
                    allow_procedural_fallback=allow_proc,
                )
                per_mod[mod] = res_m
                if res_m.get("ok"):
                    all_media.extend(res_m.get("media") or [])
                    if isinstance(res_m.get("window_event"), dict):
                        win_events.append(res_m["window_event"])
                else:
                    unavailable.append(mod)
            any_ok = len(all_media) > 0
            omni_res = {
                "ok": any_ok,
                "status": "ok" if any_ok else "unavailable",
                "checkpoint_pending": bool(unavailable),
                "backend": "separate_compressed_specialists",
                "core_llm_untouched": True,
                "modalities": list(mods),
                "unavailable_modalities": unavailable,
                "results": per_mod,
                "media": all_media,
                "window_event": win_events[0] if win_events else None,
                "window_events": win_events,
            }
            if not any_ok:
                omni_res["error"] = f"Specialist checkpoints unavailable for: {', '.join(unavailable)}"
            return omni_res

        if short == "coding_bench":
            from .coding_bench import RULES, TASKS, check_solution, selftest as coding_selftest
            sub = str(arguments.get("sub", "status"))
            if sub == "status":
                return {"rules": RULES, "tasks": [{"id": tid, "prompt": TASKS[tid]["prompt"]} for tid in TASKS]}
            if sub == "selftest":
                return coding_selftest(state_dir=state_dir)
            if sub == "check":
                task = str(arguments.get("task", ""))
                solution = arguments.get("solution")
                if not task or not isinstance(solution, str):
                    return {"error": "check requires task and solution source"}
                return check_solution(task, solution)
            return {"error": "unknown coding_bench subcommand", "allowed": ["status", "selftest", "check"]}

        if short == "self_improve":
            from .self_improve import run_cycle, status as improve_status
            from .learning_loops import learning_loops_status, run_learning_loops_tick
            sub = str(arguments.get("sub", "status"))
            if sub == "status":
                return improve_status(state_dir)
            if sub == "cycle":
                return run_cycle(state_dir)
            if sub == "loops":
                return run_learning_loops_tick(state_dir, memory=memory)
            if sub == "loops_status":
                return learning_loops_status(state_dir)
            return {"error": "unknown self_improve subcommand",
                    "allowed": ["status", "cycle", "loops", "loops_status"]}

        if short == "mersenne":
            from .frontier_engines import _mersenne_safety_cap
            from .mersenne_ll import prove_mersenne
            exponent = int(arguments.get("exponent", 0))
            if exponent < 2:
                return {"error": "exponent must be an exact integer >= 2"}
            cap = _mersenne_safety_cap()
            if exponent > cap:
                return {"error": f"exponent exceeds safety cap {cap}; set HELIX_FRONTIER_MAX_MERSENNE_EXPONENT to override"}
            return prove_mersenne(exponent)

        if short == "learner_artifacts":
            from .learner_artifacts import quantize_int2
            sub = str(arguments.get("sub", "status"))
            if sub == "status":
                return {"formats": ["helix-int2-v1", "homonculus-int2-mlp-v1"],
                        "quantizer": "4-level Lloyd / 4-centroid MLP",
                        "native_math": {"mersenne_ll": True, "int2_mlp": True},
                        "decision_invariant": False, "lossy": True}
            if sub == "quantize":
                values = arguments.get("values")
                if not isinstance(values, list) or not values or len(values) > 4096:
                    return {"error": "values must be a non-empty list of at most 4096 numbers"}
                payload = quantize_int2(values)
                if not arguments.get("include_payload", False):
                    payload.pop("q2_hex", None)
                return payload
            return {"error": "unknown learner_artifacts subcommand", "allowed": ["status", "quantize"]}

        if short == "tool_policy_summary":
            try:
                from . import tool_policy
            except ImportError:
                return {"error": "the tool policy is not installed"}
            return tool_policy.summary(state_dir)
        if short in ("self_inspect", "self_edit_env"):
            from .self_awareness import SelfEnvEditTool, SelfInspectTool
            wf_client = getattr(workflow, "client", None) if workflow is not None else None
            wf_base = getattr(wf_client, "base_url", None) if wf_client is not None else None
            req_base = arguments.get("base_url")
            eff_base = wf_base
            if isinstance(req_base, str) and req_base.strip():
                parsed_req = urllib.parse.urlsplit(req_base.strip())
                host_req = (parsed_req.hostname or "").lower()
                if parsed_req.scheme in ("http", "https") and host_req in ("127.0.0.1", "localhost", "::1"):
                    eff_base = req_base.strip()
                else:
                    return {"ok": False, "error": "self-awareness base_url override must be loopback (127.0.0.1/localhost/::1)"}
            safe_args = dict(arguments)
            safe_args.pop("repo_root", None)
            safe_args.pop("state_dir", None)
            safe_args.pop("actor", None)
            safe_args["base_url"] = eff_base
            if short == "self_inspect":
                return SelfInspectTool(base_url=eff_base, state_dir=state_dir)(safe_args)
            return SelfEnvEditTool(
                state_dir=state_dir,
                base_url=eff_base,
                actor=actor_session or "agent",
            )(safe_args)
        if short in ("schedule_create", "schedule_list", "schedule_cancel", "schedule_history"):
            from .scheduler_tools import dispatch_scheduler_tool
            return dispatch_scheduler_tool(name, arguments, state_dir=state_dir, user=user)
        if short in ("agent_spawn", "agent_tree", "agent_delegate", "agent_message",
                     "agent_control", "board_post", "board_read"):
            from .agent_hierarchy import dispatch_agent_hierarchy_tool
            from .agent_runtime_bridge import make_agent_runner
            wf_client = getattr(workflow, "client", None) if workflow is not None else None
            runner = make_agent_runner(wf_client) if wf_client is not None else None
            return dispatch_agent_hierarchy_tool(name, arguments, state_dir=state_dir, runner_fn=runner)
        if short in (
            "library_list", "library_create_section",
            "library_write_book", "library_recall",
        ):
            from .context_library_tools import (
                library_create_section,
                library_list,
                library_recall,
                library_write_book,
            )
            if short == "library_list":
                return library_list(
                    state_dir,
                    user=user,
                    section=arguments.get("section"),
                    include_inactive=bool(arguments.get("include_inactive", True)),
                )
            if short == "library_create_section":
                return library_create_section(
                    state_dir,
                    name=str(arguments.get("name") or ""),
                    user=user,
                    select=bool(arguments.get("select", False)),
                )
            if short == "library_write_book":
                return library_write_book(
                    state_dir,
                    path=str(arguments.get("path") or ""),
                    content=arguments.get("content", ""),
                    user=user,
                    section_name=arguments.get("section_name"),
                    section_id=arguments.get("section_id"),
                    mode=str(arguments.get("mode") or "replace"),
                    included=bool(arguments.get("included", True)),
                    name=arguments.get("name"),
                )
            return library_recall(
                state_dir,
                user=user,
                query=str(arguments.get("query") or ""),
                section=arguments.get("section"),
                book_id=arguments.get("book_id"),
                path=arguments.get("path"),
                max_chars=int(arguments.get("max_chars") or 20000),
                max_hits=int(arguments.get("max_hits") or 8),
                offset_chars=int(arguments.get("offset_chars") or 0),
                full_book=bool(arguments.get("full_book", False)),
            )
        if short in (
            "build_window_app", "list_window_apps", "create_tool",
            "run_custom_tool", "manage_env", "3d_model",
            "open_script_window", "open_terminal_window",
            "open_workspace_window", "screenshot_env",
        ):
            from .agent_app_builder import dispatch_builder_tool
            return dispatch_builder_tool(
                name,
                arguments,
                state_dir,
            )
        return {"error": "unhandled harness tool"}
    except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
        return {"error": str(exc)[:200]}
