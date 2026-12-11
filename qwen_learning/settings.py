"""One central registry for every harness feature switch, with honest provenance.

Every environment switch the code reads (HELIX_* names in qwen_learning/,
scripts/, and the service files) is registered here once: name, env var,
kind, current code default, description, scope, and whether an operator may
persist it. The wave-2 feature switches (company mode, autonomy, tool
policy, multi-user, extensions) are registered alongside the older gates,
even before every consumer lands, so one surface describes them all.

Effective value resolution is: state override > environment > registry
default. Overrides live in <state_dir>/settings.json as a small, bounded,
versioned JSON document; writes are atomic (tempfile + fsync + os.replace)
and mutations append a policy-audit event. A corrupt, oversized, or
wrong-version settings file reads as "no overrides" plus an honest health
report and is never overwritten by a mutation; reads never raise.

Secrets are different. A secret (HELIX_WALLET_WIF, HELIX_SUDO_PASS) is only
ever read from the environment; it is never persisted to state, never
written into the audit trail, and its effective value is reported only as
the marker "set" or "unset". set()/reset()/toggle() refuse secrets
outright.

The honest limit: apply_to_environ() can push persisted overrides into
os.environ so the existing env-reading code honours a runtime toggle, but
code that read its environment at import time has already made its choice
and only changes on restart. Run apply_to_environ() before constructing the
long-lived objects (or restart the process) for a toggle to reach them. The
set/reset/toggle mutations call apply_to_environ() themselves, so a live
operator API toggle reaches this process immediately; the bridge remembers
what an env var was before it first applied an override, so removing that
override restores the original environment instead of leaving a stale value.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path

VERSION = 1
SETTINGS_FILE = "settings.json"
DEFAULT_STATE_DIR = "state"
MAX_JSON_BYTES = 64 * 1024
MAX_VALUE_CHARS = 2000
MAX_DESCRIPTION_CHARS = 200
MAX_ACTOR_CHARS = 80

KINDS = ("bool", "int", "float", "str")
SCOPES = ("feature", "endpoint", "secret")

_ON = frozenset({"on", "true", "1"})
_OFF = frozenset({"off", "false", "0"})

# A few legacy gates test env *presence* rather than the literal "on"
# (self_tune.expert_gate: "if env_var and os.environ.get(env_var)"). Writing
# "off" would arm those, so an override of False removes the variable instead.
_PRESENCE_READ = frozenset({"harness_tools", "guided_budgets", "prompt_ab"})

# Numeric bounds: values outside are refused at set() time. They mirror the
# clamps/assumptions the consuming modules already make; the registry never
# accepts a value that the code would silently clamp or loop on.
_BOUNDS = {
    "autonomy_cycles": (0, 10 ** 9),
    "autonomy_sleep": (10, 3600),
    "autonomy_max_output_tokens": (256, 32768),
    "rate_limit_per_min": (0, 10 ** 6),
    "rate_limit_burst": (1, 10 ** 6),
    "chat_rate_limit_per_min": (1, 600),
    "chat_tool_rounds": (1, 12),
    "chat_max_tokens": (0, 4_194_304),
    "chat_temperature": (0, 2),
    "memory_embeddings_dimensions": (1, 1 << 16),
    "model_max_context_tokens": (0, 1 << 36),
    "wallet_max_satoshis": (1, 21_000_000 * 100_000_000),
    "company_worker_rounds": (1, 12),
    "company_worker_sleep": (5, 3600),
    "company_worker_max_cycles": (0, 10000),
    "llama_port": (1, 65535),
    "smtp_port": (1, 65535),
    "frontier_max_mersenne_exponent": (2, 4_000_000),
    "comfy_port": (1, 65535),
    "music_port": (1, 65535),
    "tts_rate": (50, 300),
    "sapi_rate": (-10, 10),
}

# Enumerated strings: anything else is refused at set() time.
_CHOICES = {
    "autonomy_mode": ("full", "menu"),
    "wallet_network": ("mainnet", "testnet"),
    "smtp_security": ("starttls", "ssl", "none"),
}

# ---- the registry ---------------------------------------------------------
# One entry per switch. "name" is the stable lower-case settings key (the
# HELIX_ prefix stripped), "env" is the variable the existing code reads,
# "default" is the effective value when the environment does not set it.
REGISTRY = (
    # -- wave-2 feature switches -------------------------------------------
    {"name": "company_mode", "env": "HELIX_COMPANY_MODE", "kind": "bool",
     "default": True,
     "description": "company structure when coordinating agents (off = flat coordination)",
     "scope": "feature", "persistable": True},
    {"name": "autonomy_enabled", "env": "HELIX_AUTONOMY_ENABLED", "kind": "bool",
     "default": True,
     "description": "self-directed autonomy driver enabled (off = no autonomous cycles)",
     "scope": "feature", "persistable": True},
    {"name": "autonomy_mode", "env": "HELIX_AUTONOMY_MODE", "kind": "str",
     "default": "full",
     "description": "autonomy mode: full (the model picks its own work) or menu (rotating menu)",
     "scope": "feature", "persistable": True},
    {"name": "autonomy_cycles", "env": "HELIX_AUTONOMY_CYCLES", "kind": "int",
     "default": 0,
     "description": "autonomy cycles per run; 0 = run until stopped",
     "scope": "feature", "persistable": True},
    {"name": "autonomy_max_output_tokens", "env": "HELIX_AUTONOMY_MAX_OUTPUT_TOKENS", "kind": "int",
     "default": 2048,
     "description": "max output tokens for automatic/background model turns (256-32768)",
     "scope": "feature", "persistable": True},
    {"name": "autonomy_sleep", "env": "HELIX_AUTONOMY_SLEEP", "kind": "int",
     "default": 180,
     "description": "seconds slept between autonomy cycles (10-3600)",
     "scope": "feature", "persistable": True},
    {"name": "tool_policy", "env": "HELIX_TOOL_POLICY", "kind": "bool",
     "default": True,
     "description": "learned tool-selection policy, armed only by measured outcomes",
     "scope": "feature", "persistable": True},
    {"name": "open_registration", "env": "HELIX_OPEN_REGISTRATION", "kind": "bool",
     "default": False,
     "description": "allow signed-out local users to self-register member accounts (off = operator-only)",
     "scope": "feature", "persistable": True},
    {"name": "multiuser", "env": "HELIX_MULTIUSER", "kind": "bool",
     "default": True,
     "description": "local multi-user accounts and per-user saved chats",
     "scope": "feature", "persistable": True},
    {"name": "extensions", "env": "HELIX_EXTENSIONS", "kind": "bool",
     "default": True,
     "description": "agent self-extension registry (declarative tools, skills, UI panels)",
     "scope": "feature", "persistable": True},
    # -- multi-user hardening (wave 4) -------------------------------------
    {"name": "chat_rate_limit_per_min", "env": "HELIX_CHAT_RATE_LIMIT_PER_MIN",
     "kind": "int", "default": 30,
     "description": "per-user (per-IP for the legacy token) chat requests per minute (1-600)",
     "scope": "feature", "persistable": True},
    # -- interactive chat ---------------------------------------------------
    {"name": "chat_tools", "env": "HELIX_CHAT_TOOLS", "kind": "bool",
     "default": True,
     "description": "let the chat model use tools (search, files, memory, math) while it answers",
     "scope": "feature", "persistable": True},
    {"name": "chat_tool_rounds", "env": "HELIX_CHAT_TOOL_ROUNDS", "kind": "int",
     "default": 6,
     "description": "tool steps the chat model may take before it must answer (1-12)",
     "scope": "feature", "persistable": True},
    {"name": "chat_max_tokens", "env": "HELIX_CHAT_MAX_TOKENS", "kind": "int",
     "default": 0,
     "description": "longest chat reply in tokens, thinking included; 0 = all remaining context (0-4194304)",
     "scope": "feature", "persistable": True},
    {"name": "chat_temperature", "env": "HELIX_CHAT_TEMPERATURE", "kind": "float",
     "default": 0.6,
     "description": "chat sampling temperature when the page sends none; 0 = always the likeliest word (0-2)",
     "scope": "feature", "persistable": True},
    {"name": "chat_priority", "env": "HELIX_CHAT_PRIORITY", "kind": "bool",
     "default": True,
     "description": "background model work waits while someone is chatting, and for two minutes after",
     "scope": "feature", "persistable": True},
    # -- sign-in by email (magic_link.py) -----------------------------------
    {"name": "magic_link", "env": "HELIX_MAGIC_LINK", "kind": "bool",
     "default": True,
     "description": "people may sign in, and sign up, with a one-time link sent to their email (needs smtp_host)",
     "scope": "feature", "persistable": True},
    {"name": "public_url", "env": "HELIX_PUBLIC_URL", "kind": "str",
     "default": "",
     "description": "address people use to reach this page, used in emailed links (unset = the address the request arrived on)",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_host", "env": "HELIX_SMTP_HOST", "kind": "str",
     "default": "",
     "description": "outgoing mail server for sign-in links (unset = email sign-in is off)",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_port", "env": "HELIX_SMTP_PORT", "kind": "int",
     "default": 587,
     "description": "outgoing mail server port (587 for STARTTLS, 465 for SSL)",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_security", "env": "HELIX_SMTP_SECURITY", "kind": "str",
     "default": "starttls",
     "description": "how the mail connection is secured: starttls, ssl or none",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_user", "env": "HELIX_SMTP_USER", "kind": "str",
     "default": "",
     "description": "mailbox username for the outgoing mail server (unset = no sign-in to the mail server)",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_from", "env": "HELIX_SMTP_FROM", "kind": "str",
     "default": "",
     "description": "address sign-in emails come from (unset = the mailbox username)",
     "scope": "endpoint", "persistable": True},
    {"name": "smtp_password", "env": "HELIX_SMTP_PASSWORD", "kind": "str",
     "default": "",
     "description": "mailbox password for the outgoing mail server (environment, or saved from the Settings page)",
     "scope": "secret", "persistable": False},
    # -- autonomous company workers ----------------------------------------
    {"name": "company_workers", "env": "HELIX_COMPANY_WORKERS", "kind": "bool",
     "default": True,
     "description": "autonomous worker processes claim company assignments (off = no worker driver)",
     "scope": "feature", "persistable": True},
    {"name": "company_worker_rounds", "env": "HELIX_COMPANY_WORKER_ROUNDS",
     "kind": "int", "default": 4,
     "description": "bounded model+harness-tool rounds per worker assignment (1-12)",
     "scope": "feature", "persistable": True},
    {"name": "company_worker_sleep", "env": "HELIX_COMPANY_WORKER_SLEEP",
     "kind": "int", "default": 30,
     "description": "seconds a company worker sleeps between mailbox checks (5-3600)",
     "scope": "feature", "persistable": True},
    {"name": "company_worker_max_cycles", "env": "HELIX_COMPANY_WORKER_MAX_CYCLES",
     "kind": "int", "default": 0,
     "description": "company worker cycles per run; 0 = run until stopped (0-10000)",
     "scope": "feature", "persistable": True},
    # -- existing feature gates --------------------------------------------
    {"name": "harness_tools", "env": "HELIX_HARNESS_TOOLS", "kind": "bool",
     "default": False,
     "description": "model-facing harness tool rounds (self-tune learned or this override)",
     "scope": "feature", "persistable": True},
    {"name": "self_tune", "env": "HELIX_SELF_TUNE", "kind": "bool",
     "default": False,
     "description": "learned self-tuning store; proposals/applies still pass the verified gate",
     "scope": "feature", "persistable": True},
    {"name": "self_tune_state", "env": "HELIX_SELF_TUNE_STATE", "kind": "str",
     "default": "",
     "description": "state directory of the self-tuning store (unset = self-tune stays inert)",
     "scope": "feature", "persistable": True},
    {"name": "adaptive_params", "env": "HELIX_ADAPTIVE_PARAMS", "kind": "bool",
     "default": False,
     "description": "failure-adaptive SIQS band parameters",
     "scope": "feature", "persistable": True},
    {"name": "adaptive_state", "env": "HELIX_ADAPTIVE_STATE", "kind": "str",
     "default": "",
     "description": "state directory of the adaptive-parameters store",
     "scope": "feature", "persistable": True},
    {"name": "gpu_tasks", "env": "HELIX_GPU_TASKS", "kind": "str",
     "default": "",
     "description": "optional extra GPU autotune task keys (space separated)",
     "scope": "feature", "persistable": True},
    {"name": "gpu_ledger", "env": "HELIX_GPU_LEDGER", "kind": "str",
     "default": "gpu-tuning",
     "description": "GPU autotune ledger directory name under the state dir",
     "scope": "feature", "persistable": True},
    {"name": "gpu_ecm", "env": "HELIX_GPU_ECM", "kind": "bool",
     "default": False,
     "description": "fused batch-ECM GPU kernel for the factorization arms",
     "scope": "feature", "persistable": True},
    {"name": "guided_budgets", "env": "HELIX_GUIDED_BUDGETS", "kind": "bool",
     "default": False,
     "description": "measured proposal-budget guidance for the router",
     "scope": "feature", "persistable": True},
    {"name": "prompt_ab", "env": "HELIX_PROMPT_AB", "kind": "bool",
     "default": False,
     "description": "prompt variant A/B in the automatic flow",
     "scope": "feature", "persistable": True},
    {"name": "note_policy", "env": "HELIX_NOTE_POLICY", "kind": "bool",
     "default": False,
     "description": "neverending note-policy pruning learned from results",
     "scope": "feature", "persistable": True},
    {"name": "meta_router_state", "env": "HELIX_META_ROUTER_STATE", "kind": "str",
     "default": "",
     "description": "directory of the online cost/win meta-router (unset = observation off)",
     "scope": "feature", "persistable": True},
    {"name": "ab_experiment", "env": "HELIX_AB_EXPERIMENT", "kind": "str",
     "default": "",
     "description": "live A/B experiment label assigned to incoming jobs (empty = off)",
     "scope": "feature", "persistable": True},
    {"name": "model_routes", "env": "HELIX_MODEL_ROUTES", "kind": "str",
     "default": "",
     "description": "JSON file of multi-model routing rules (unset = single model)",
     "scope": "feature", "persistable": True},
    {"name": "model_max_context_tokens", "env": "HELIX_MODEL_MAX_CONTEXT_TOKENS", "kind": "int",
     "default": 131072,
     "description": "model context window in tokens for widened chat caps (serve reads 0 as off)",
     "scope": "feature", "persistable": True},
    {"name": "rate_limit_per_min", "env": "HELIX_RATE_LIMIT_PER_MIN", "kind": "int",
     "default": 60,
     "description": "per-token request rate limit per minute (0 disables the limiter)",
     "scope": "feature", "persistable": True},
    {"name": "rate_limit_burst", "env": "HELIX_RATE_LIMIT_BURST", "kind": "int",
     "default": 30,
     "description": "per-token burst bucket capacity",
     "scope": "feature", "persistable": True},
    {"name": "remote_exec_auto", "env": "HELIX_REMOTE_EXEC_AUTO", "kind": "bool",
     "default": False,
     "description": "let model auto-mode exec requests stay auto (off = downgraded to ask)",
     "scope": "feature", "persistable": True},
    {"name": "instances_root", "env": "HELIX_INSTANCES_ROOT", "kind": "str",
     "default": "",
     "description": "directory that holds named instance state directories",
     "scope": "feature", "persistable": True},
    # -- memory and endpoints ---------------------------------------------
    {"name": "memory_embeddings_url", "env": "HELIX_MEMORY_EMBEDDINGS_URL", "kind": "str",
     "default": "",
     "description": "embeddings endpoint for neural memory retrieval (unset = lexical fallback)",
     "scope": "endpoint", "persistable": True},
    {"name": "memory_embeddings_model", "env": "HELIX_MEMORY_EMBEDDINGS_MODEL", "kind": "str",
     "default": "qwen4-35b-a3b",
     "description": "model name sent to the embeddings endpoint",
     "scope": "feature", "persistable": True},
    {"name": "memory_embeddings_dimensions", "env": "HELIX_MEMORY_EMBEDDINGS_DIMENSIONS",
     "kind": "int", "default": 1024,
     "description": "expected embedding dimension; must match the endpoint",
     "scope": "feature", "persistable": True},
    {"name": "searxng_url", "env": "HELIX_SEARXNG_URL", "kind": "str",
     "default": "http://192.168.68.68:8080",
     "description": "SearXNG base URL for the search action",
     "scope": "endpoint", "persistable": True},
    {"name": "vision_source_url", "env": "HELIX_VISION_SOURCE_URL", "kind": "str",
     "default": "http://127.0.0.1:18050/snapshot",
     "description": "camera snapshot URL for harness_observe (local/LAN plain http only)",
     "scope": "endpoint", "persistable": True},
    {"name": "omni_token", "env": "HELIX_OMNI_TOKEN", "kind": "str",
     "default": "",
     "description": "bearer token required by standalone Omni Gateway POSTs",
     "scope": "secret", "persistable": False},
    {"name": "upstream_url", "env": "HELIX_UPSTREAM_URL", "kind": "str",
     "default": "",
     "description": "optional upstream OpenAI-compatible URL used by omni_harness",
     "scope": "endpoint", "persistable": True},
    {"name": "piper_url", "env": "HELIX_PIPER_URL", "kind": "str",
     "default": "",
     "description": "optional Piper TTS daemon URL used by omni_harness",
     "scope": "endpoint", "persistable": True},
    {"name": "whisper_url", "env": "HELIX_WHISPER_URL", "kind": "str",
     "default": "",
     "description": "optional local Whisper STT server URL used by omni_harness",
     "scope": "endpoint", "persistable": True},
    {"name": "voice_stt_url", "env": "HELIX_VOICE_STT_URL", "kind": "str",
     "default": "http://192.168.68.68:18030/transcribe",
     "description": "speech-to-text endpoint: raw audio in, JSON text out",
     "scope": "endpoint", "persistable": True},
    {"name": "tts_voice", "env": "HELIX_TTS_VOICE", "kind": "str",
     "default": "amy",
     "description": "TTS voice name passed to the configured voice model",
     "scope": "feature", "persistable": True},
    {"name": "tts_rate", "env": "HELIX_TTS_RATE", "kind": "int",
     "default": 170,
     "description": "TTS speaking rate 50..300",
     "scope": "feature", "persistable": True},
    {"name": "voice_dir", "env": "HELIX_VOICE_DIR", "kind": "str",
     "default": "/home/nollspark/voices",
     "description": "directory containing local TTS voice models",
     "scope": "endpoint", "persistable": True},
    {"name": "voice_tts_cmd", "env": "HELIX_VOICE_TTS_CMD", "kind": "str",
     "default": "espeak-ng --stdin --stdout -w -",
     "description": "text-to-speech command: text on stdin, wav bytes on stdout",
     "scope": "feature", "persistable": True},
    {"name": "sapi_rate", "env": "HELIX_SAPI_RATE", "kind": "int",
     "default": 0,
     "description": "Windows SAPI rate -10..10 (0 = normal); voice.py sets it for its PowerShell child, internal",
     "scope": "feature", "persistable": True},
    {"name": "sapi_voice", "env": "HELIX_SAPI_VOICE", "kind": "str",
     "default": "",
     "description": "Windows SAPI voice-name substring; voice.py sets it for its PowerShell child, internal",
     "scope": "feature", "persistable": True},
    {"name": "sapi_out", "env": "HELIX_SAPI_OUT", "kind": "str",
     "default": "",
     "description": "Windows SAPI output .wav path; voice.py sets a temp file for its PowerShell child, internal",
     "scope": "feature", "persistable": True},
    {"name": "webhook_urls", "env": "HELIX_WEBHOOK_URLS", "kind": "str",
     "default": "",
     "description": "comma-separated http(s) URLs notified on receipts, goals and startup",
     "scope": "endpoint", "persistable": True},
    # -- wallet ------------------------------------------------------------
    {"name": "wallet_enabled", "env": "HELIX_WALLET_ENABLED", "kind": "bool",
     "default": False,
     "description": "operator wallet armed (off = every wallet surface is inert)",
     "scope": "feature", "persistable": True},
    {"name": "wallet_network", "env": "HELIX_WALLET_NETWORK", "kind": "str",
     "default": "testnet",
     "description": "wallet network: testnet (default) or mainnet (must be explicit)",
     "scope": "feature", "persistable": True},
    {"name": "wallet_max_satoshis", "env": "HELIX_WALLET_MAX_SATOSHIS", "kind": "int",
     "default": 10000,
     "description": "hard per-spend cap in satoshis",
     "scope": "feature", "persistable": True},
    {"name": "wallet_auto_spend", "env": "HELIX_WALLET_AUTO_SPEND", "kind": "bool",
     "default": False,
     "description": "wallet may broadcast signed transactions itself (off = ask mode)",
     "scope": "feature", "persistable": True},
    {"name": "wallet_wif", "env": "HELIX_WALLET_WIF", "kind": "str",
     "default": "",
     "description": "wallet private key, read from the env only; never persisted or echoed",
     "scope": "secret", "persistable": False},
    # -- operator shell scripts -------------------------------------------
    # The adapter lifecycle scripts (scripts/*.sh) run on the Spark with bash
    # and read these optional overrides. They are registered here for the same
    # reason HELIX_SUDO_PASS is: every HELIX_* switch the repo reads lives in
    # one honest table, even when the reader is a shell script.
    {"name": "state", "env": "HELIX_STATE", "kind": "str", "default": "",
     "description": "state directory override for the operator shell scripts (unset = ~/helix-state)",
     "scope": "feature", "persistable": True},
    {"name": "state_dir", "env": "HELIX_STATE_DIR", "kind": "str", "default": "state",
     "description": "Python state root for shadow/learning logs when the caller does not pass one",
     "scope": "feature", "persistable": True},
    {"name": "python", "env": "HELIX_PYTHON", "kind": "str", "default": "",
     "description": "python interpreter override for the operator shell scripts (unset = the repo .venv)",
     "scope": "feature", "persistable": True},
    {"name": "llama_port", "env": "HELIX_LLAMA_PORT", "kind": "int", "default": 8091,
     "description": "llama.cpp server port used by the operator shell scripts and the company worker client",
     "scope": "feature", "persistable": True},
    {"name": "model_alias", "env": "HELIX_MODEL_ALIAS", "kind": "str",
     "default": "qwen4-35b-a3b",
     "description": "model alias sent to the llama.cpp server by the operator shell scripts and the company worker client",
     "scope": "feature", "persistable": True},
    # -- deploy ------------------------------------------------------------
    {"name": "comfy_image", "env": "HELIX_COMFY_IMAGE", "kind": "str",
     "default": "helix-comfy:local",
     "description": "ComfyUI container image",
     "scope": "endpoint", "persistable": True},
    {"name": "comfy_data_root", "env": "HELIX_COMFY_DATA_ROOT", "kind": "str",
     "default": "/home/nollspark/comfyui-data",
     "description": "ComfyUI models/input/output data root",
     "scope": "endpoint", "persistable": True},
    {"name": "comfy_stage", "env": "HELIX_COMFY_STAGE", "kind": "str",
     "default": "image",
     "description": "ComfyUI model download stage (image/video/3d/music)",
     "scope": "feature", "persistable": True},
    {"name": "comfy_name", "env": "HELIX_COMFY_NAME", "kind": "str",
     "default": "helix-comfy",
     "description": "ComfyUI container name",
     "scope": "endpoint", "persistable": True},
    {"name": "comfy_port", "env": "HELIX_COMFY_PORT", "kind": "int",
     "default": 8188,
     "description": "ComfyUI loopback port",
     "scope": "endpoint", "persistable": True},
    {"name": "comfy_extra_args", "env": "HELIX_COMFY_EXTRA_ARGS", "kind": "str",
     "default": "",
     "description": "optional extra ComfyUI launch arguments",
     "scope": "feature", "persistable": True},
    {"name": "music_name", "env": "HELIX_MUSIC_NAME", "kind": "str",
     "default": "helix-music",
     "description": "music service container name",
     "scope": "endpoint", "persistable": True},
    {"name": "music_port", "env": "HELIX_MUSIC_PORT", "kind": "int",
     "default": 8189,
     "description": "music service loopback port",
     "scope": "endpoint", "persistable": True},
    {"name": "music_url", "env": "HELIX_MUSIC_URL", "kind": "str",
     "default": "http://127.0.0.1:8189",
     "description": "music service base URL",
     "scope": "endpoint", "persistable": True},
    {"name": "comfyui_url", "env": "HELIX_COMFYUI_URL", "kind": "str",
     "default": "http://127.0.0.1:8188",
     "description": "ComfyUI HTTP base URL for image/video workflows",
     "scope": "endpoint", "persistable": True},
    {"name": "reimann_root", "env": "HELIX_REIMANN_ROOT", "kind": "str",
     "default": "",
     "description": "provider checkout root alias used by sieve_surgeon_bridge",
     "scope": "endpoint", "persistable": True},
    {"name": "frontier_provider_root", "env": "HELIX_FRONTIER_PROVIDER_ROOT", "kind": "str",
     "default": "",
     "description": "provider checkout root alias used by sieve_surgeon_bridge",
     "scope": "endpoint", "persistable": True},
    {"name": "frontier_root", "env": "HELIX_FRONTIER_ROOT", "kind": "str",
     "default": "",
     "description": "optional homonculus frontier checkout for the provider bridge",
     "scope": "endpoint", "persistable": True},
    {"name": "frontier_max_mersenne_exponent", "env": "HELIX_FRONTIER_MAX_MERSENNE_EXPONENT", "kind": "int",
     "default": 300_000,
     "description": "Mersenne exponent safety cap for the frontier bridge (2..4,000,000)",
     "scope": "feature", "persistable": True},
    {"name": "omni_chat", "env": "HELIX_OMNI_CHAT", "kind": "bool",
     "default": False,
     "description": "route UI and gateway chat turns through the dedicated Omni inference service (/api/omni/chat)",
     "scope": "feature", "persistable": True},
    {"name": "omni_planner", "env": "HELIX_OMNI_PLANNER", "kind": "bool",
     "default": False,
     "description": "enable adaptive Omni planner steering on chat turns (default off; preserves prompt KV cache)",
     "scope": "feature", "persistable": True},
    {"name": "omni_gateway_url", "env": "HELIX_OMNI_GATEWAY_URL", "kind": "str",
     "default": "",
     "description": "loopback URL of the dedicated HELIX Omni inference service (e.g. http://127.0.0.1:8093)",
     "scope": "endpoint", "persistable": True},
    {"name": "ui_token", "env": "HELIX_UI_TOKEN", "kind": "str",
     "default": "",
     "description": "pre-shared UI/API session token (also accepted via --token)",
     "scope": "secret", "persistable": False},
    {"name": "inference_api_key", "env": "HELIX_INFERENCE_API_KEY", "kind": "str",
     "default": "", "description": "bearer key for the OpenAI-compatible inference API",
     "scope": "secret", "persistable": False},
    {"name": "spark_learner_url", "env": "HELIX_SPARK_LEARNER_URL", "kind": "str",
     "default": "",
     "description": "Node B (DGX Spark) split-brain learner base URL",
     "scope": "endpoint", "persistable": True},
    {"name": "spark_token", "env": "HELIX_SPARK_TOKEN", "kind": "str",
     "default": "",
     "description": "bearer token for the Node B split-brain learner",
     "scope": "secret", "persistable": False},
    {"name": "sudo_pass", "env": "HELIX_SUDO_PASS", "kind": "str",
     "default": "",
     "description": "Spark sudo password for the deploy scripts; never persisted or echoed",
     "scope": "secret", "persistable": False},
    {"name": "local_agent_backends", "env": "HELIX_LOCAL_AGENT_BACKENDS", "kind": "str",
     "default": "http://127.0.0.1:8000,http://192.168.68.63:8091",
     "description": "scripts/local_agent.py direct OpenAI-compatible backends, comma-separated, tried in order",
     "scope": "endpoint", "persistable": True},
    {"name": "local_agent_router", "env": "HELIX_LOCAL_AGENT_ROUTER", "kind": "str",
     "default": "http://127.0.0.1:8787",
     "description": "scripts/local_agent.py HELIX router URL tried first (--no-router skips it)",
     "scope": "endpoint", "persistable": True},
    {"name": "intern_backends", "env": "HELIX_INTERN_BACKENDS", "kind": "str",
     "default": "http://127.0.0.1:18091",
     "description": "local_agent.py --intern backends, comma-separated (the Spark tunnel by default)",
     "scope": "endpoint", "persistable": True},
    {"name": "intern_lock", "env": "HELIX_INTERN_LOCK", "kind": "str",
     "default": "",
     "description": "local_agent.py --intern lock-file path; empty = helix_intern_request.lock in the temp dir",
     "scope": "feature", "persistable": True},
)

_BY_NAME = {entry["name"]: entry for entry in REGISTRY}

# The environment bridge remembers each var's pre-override value (or
# _MISSING when it was absent) so resetting an override can restore it.
_MISSING = object()
_ORIGINAL_ENV = {}
_ENV_LOCK = threading.Lock()
# Serializes the read-modify-write in set/reset/toggle. POST /api/settings is
# lock-free (it answers while a reply streams), so two operator changes can
# arrive at once; without this the second read misses the first's write and
# one change is silently lost. Reentrant so toggle() can call set() under it.
_WRITE_LOCK = threading.RLock()


# ---- small helpers --------------------------------------------------------
def registry():
    """The complete registry as fresh dicts (safe for callers to edit)."""
    return [dict(entry) for entry in REGISTRY]


def _entry(name):
    """The registry entry for one setting name, or an honest ValueError."""
    if type(name) is not str:
        raise ValueError("setting name must be text")
    entry = _BY_NAME.get(name)
    if entry is None:
        raise ValueError(f"unknown setting {name!r} "
                         f"(the registry holds {len(REGISTRY)} settings)")
    return entry


def _state_path(state_dir):
    """A Path for the state root; the conventional ./state when omitted."""
    if state_dir is None or state_dir == "":
        return Path(DEFAULT_STATE_DIR)
    if type(state_dir) is str and "\x00" in state_dir:
        return None
    try:
        base = Path(state_dir)
    except (TypeError, ValueError):
        return None
    if "\x00" in str(base):
        return None
    return base


def _settings_path(state_dir):
    base = _state_path(state_dir)
    return None if base is None else base / SETTINGS_FILE


def _actor(actor):
    if type(actor) is not str:
        actor = str(actor)
    return actor[:MAX_ACTOR_CHARS]


def _audit(state_dir, event, detail):
    """Append one policy-audit event; never raise (the trail is optional)."""
    try:
        from .audit import append_audit
    except ImportError:  # pragma: no cover - audit is a sibling module
        return False
    try:
        base = _state_path(state_dir)
        return bool(append_audit(base if base is not None else state_dir,
                                 event, detail))
    except Exception:  # noqa: BLE001 - the audit trail must never break a mutation
        return False


# ---- value coercion ------------------------------------------------------
def _coerce_value(entry, value):
    """Coerce one value to the entry's kind. Raises ValueError, never returns junk."""
    kind = entry.get("kind")
    name = entry.get("name", "setting")
    if kind == "bool":
        if type(value) is bool:
            return value
        if type(value) is int and value in (0, 1):
            return bool(value)
        if type(value) is str:
            text = value.strip().lower()
            if text in _ON:
                return True
            if text in _OFF:
                return False
        raise ValueError(f"{name} must be a boolean (on/off, true/false, 1/0)")
    if kind == "int":
        if type(value) is int:
            number = value
        elif type(value) is str:
            try:
                number = int(value.strip(), 10)
            except ValueError:
                raise ValueError(f"{name} must be an integer") from None
        else:
            raise ValueError(f"{name} must be an integer")
        bounds = _BOUNDS.get(name) if type(name) is str else None
        if bounds is not None and not bounds[0] <= number <= bounds[1]:
            raise ValueError(f"{name} must be from {bounds[0]} through {bounds[1]}")
        return number
    if kind == "float":
        if type(value) in (int, float):
            number = float(value)
        elif type(value) is str:
            try:
                number = float(value.strip())
            except ValueError:
                raise ValueError(f"{name} must be a number") from None
        else:
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        bounds = _BOUNDS.get(name) if type(name) is str else None
        if bounds is not None and not bounds[0] <= number <= bounds[1]:
            raise ValueError(f"{name} must be from {bounds[0]} through {bounds[1]}")
        return number
    if kind == "str":
        if type(value) is not str:
            raise ValueError(f"{name} must be text")
        text = value.strip()
        if "\x00" in text:
            raise ValueError(f"{name} must not contain NUL")
        if len(text) > MAX_VALUE_CHARS:
            raise ValueError(f"{name} must be at most {MAX_VALUE_CHARS} characters")
        choices = _CHOICES.get(name) if type(name) is str else None
        if choices is not None and text not in choices:
            raise ValueError(f"{name} must be one of {list(choices)}")
        return text
    raise ValueError(f"{name} has an unsupported kind {kind!r}")


def _validate_override(name, value):
    """A persisted override coerced to its kind, or None when it is invalid."""
    entry = _BY_NAME.get(name) if type(name) is str else None
    if entry is None or entry["scope"] == "secret" or not entry["persistable"]:
        return None
    try:
        return _coerce_value(entry, value)
    except (ValueError, TypeError):
        return None


# ---- tolerant, bounded reads ---------------------------------------------
def _read_document(state_dir):
    """Read settings.json honestly: (overrides, status, reason, path).

    status is "missing" (normal), "ok", or "unreadable"; never raises.
    """
    path = _settings_path(state_dir)
    if path is None:
        return None, "unreadable", "invalid state directory", None
    try:
        if path.parent.exists() and not path.parent.is_dir():
            return None, "unreadable", "state directory is not a directory", path
        if not path.is_file():
            return None, "missing", None, path
        with path.open("rb") as stream:
            raw = stream.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        return None, "unreadable", "io_error:" + type(exc).__name__, path
    except (TypeError, ValueError):
        return None, "unreadable", "invalid_path", path
    if len(raw) > MAX_JSON_BYTES:
        return None, "unreadable", f"oversized (limit {MAX_JSON_BYTES} bytes)", path
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "unreadable", "invalid_json", path
    if (not isinstance(payload, dict)
            or type(payload.get("version")) is not int
            or payload.get("version") != VERSION
            or not isinstance(payload.get("overrides"), dict)):
        return None, "unreadable", "invalid_shape", path
    return payload["overrides"], "ok", None, path


def _resolve_overrides(state_dir):
    """(valid overrides, honest info dict); corrupt files resolve to {}. Never raises."""
    raw, status, reason, path = _read_document(state_dir)
    overrides, invalid_names = {}, []
    if status == "ok":
        for name, value in raw.items():
            coerced = _validate_override(name, value)
            if coerced is None:
                if len(invalid_names) < 8:
                    invalid_names.append(str(name)[:64])
                continue
            overrides[name] = coerced
    info = {"path": str(path) if path is not None else None,
            "status": status, "reason": reason,
            "raw": len(raw) if status == "ok" else 0,
            "skipped": (len(raw) - len(overrides)) if status == "ok" else 0,
            "invalid_names": invalid_names}
    return overrides, info


def _effective(entry, overrides):
    """(value, source) for one entry against already-loaded overrides."""
    name = entry["name"]
    if entry["scope"] == "secret":
        # Never return a secret: presence only, read from the environment.
        if os.environ.get(entry["env"]):
            return "set", "env"
        return "unset", "default"
    if name in overrides:
        return overrides[name], "override"
    raw = os.environ.get(entry["env"])
    if raw is not None:
        try:
            return _coerce_value(entry, raw), "env"
        except (ValueError, TypeError):
            pass  # an unparseable env value falls back to the default, honestly
    return entry["default"], "default"


def _rows(overrides):
    rows = []
    for entry in REGISTRY:
        value, source = _effective(entry, overrides)
        rows.append({"name": entry["name"], "env": entry["env"],
                     "kind": entry["kind"], "value": value,
                     "source": source, "default": entry["default"],
                     "description": entry["description"],
                     "scope": entry["scope"],
                     "persistable": entry["persistable"]})
    return rows


def _counts(rows):
    counts = {"total": len(rows), "override": 0, "env": 0, "default": 0,
              "secrets": 0, "persistable": 0}
    for row in rows:
        counts[row["source"]] += 1
        if row["scope"] == "secret":
            counts["secrets"] += 1
        if row["persistable"]:
            counts["persistable"] += 1
    return counts


# ---- public reads ---------------------------------------------------------
def list_settings(state_dir=None):
    """Every registered switch with its effective value and provenance.

    Each row: {"name", "env", "kind", "value", "source", "default",
    "description", "scope", "persistable"}. source is "override", "env", or
    "default". Secret values appear only as "set"/"unset". Never raises: a
    missing or corrupt settings file simply means no overrides.
    """
    overrides, _info = _resolve_overrides(state_dir)
    return _rows(overrides)


def get(name, state_dir=None):
    """The effective value of one setting (override > env > default).

    A secret returns the redacted marker "set" or "unset", never its value.
    Raises ValueError for an unknown name; never raises on bad state.
    """
    entry = _entry(name)
    overrides, _info = _resolve_overrides(state_dir)
    value, _source = _effective(entry, overrides)
    return value


def enabled(name, state_dir=None):
    """True when one setting is effectively on (bool kind: its value)."""
    entry = _entry(name)
    overrides, _info = _resolve_overrides(state_dir)
    value, _source = _effective(entry, overrides)
    if entry["scope"] == "secret":
        return value == "set"
    return bool(value)


def health(state_dir=None):
    """Honest diagnostics for the override file; never raises."""
    try:
        overrides, info = _resolve_overrides(state_dir)
        base = _state_path(state_dir)
        return {"version": VERSION,
                "state_dir": str(base) if base is not None else None,
                "ok": info["status"] in ("missing", "ok") and info["skipped"] == 0,
                "file": {"path": info["path"], "status": info["status"],
                         "reason": info["reason"],
                         "raw_overrides": info["raw"],
                         "valid_overrides": len(overrides),
                         "invalid_overrides": info["skipped"],
                         "invalid_names": list(info["invalid_names"])},
                "counts": {"total": len(REGISTRY),
                           "overrides": len(overrides)}}
    except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
        return {"version": VERSION, "state_dir": None, "ok": False,
                "error": type(exc).__name__, "file": {},
                "counts": {"total": len(REGISTRY), "overrides": 0}}


def summary(state_dir=None):
    """Bounded, JSON-safe operator summary; the dashboard Settings payload.

    {"version", "state_dir", "ok", "file": {path,status,reason,overrides,
    raw_overrides,invalid_overrides}, "counts": {total,override,env,default,
    secrets,persistable}, "settings": [list_settings rows]}. Never raises.
    """
    try:
        overrides, info = _resolve_overrides(state_dir)
        rows = _rows(overrides)
        base = _state_path(state_dir)
        return {"version": VERSION,
                "state_dir": str(base) if base is not None else None,
                "ok": info["status"] in ("missing", "ok") and info["skipped"] == 0,
                "file": {"path": info["path"], "status": info["status"],
                         "reason": info["reason"],
                         "overrides": len(overrides),
                         "raw_overrides": info["raw"],
                         "invalid_overrides": info["skipped"]},
                "counts": _counts(rows),
                "settings": rows}
    except Exception as exc:  # noqa: BLE001 - the summary must never break a caller
        return {"version": VERSION, "state_dir": None, "ok": False,
                "error": type(exc).__name__, "file": {},
                "counts": {"total": len(REGISTRY), "override": 0, "env": 0,
                           "default": 0, "secrets": 0, "persistable": 0},
                "settings": []}


def constraints():
    """What set() accepts beyond the kind: {"bounds": {name: [low, high]},
    "choices": {name: [text, ...]}}. Sent beside summary() so a settings page
    can offer a bounded number field or a pick-list instead of free text."""
    return {"bounds": {name: [low, high] for name, (low, high) in _BOUNDS.items() if name in _BY_NAME},
            "choices": {name: list(options) for name, options in _CHOICES.items() if name in _BY_NAME}}


# ---- writes --------------------------------------------------------------
def _is_preserved_unknown(name, value):
    """True when an unknown override is safe to carry through on rollback."""
    if type(name) is not str or not name or "\x00" in name:
        return False
    if type(value) in (bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is str:
        return "\x00" not in value and len(value) <= MAX_VALUE_CHARS
    return False


def _load_for_write(state_dir):
    """Existing valid overrides, or an honest refusal. Raises ValueError only.

    Unknown keys with valid JSON-safe scalar values are carried through
    unchanged so rolling back to an older release leaves settings.json
    writable without clobbering newer settings. Known invalid/secret entries
    and unreadable files are still refused.
    """
    overrides, status, reason, _path = _read_document(state_dir)
    if status == "unreadable":
        raise ValueError(f"{SETTINGS_FILE} is unreadable ({reason}); "
                         "refusing to overwrite it")
    if status == "missing":
        return {}
    valid = {}
    for name, value in overrides.items():
        entry = _BY_NAME.get(name) if type(name) is str else None
        if entry is None:
            if _is_preserved_unknown(name, value):
                valid[name] = value
                continue
            raise ValueError(f"{SETTINGS_FILE} contains an invalid unknown "
                             "setting; refusing to overwrite it")
        if entry["scope"] == "secret" or not entry["persistable"]:
            raise ValueError(f"{SETTINGS_FILE} contains a non-persistable "
                             f"setting; refusing to overwrite it")
        try:
            valid[name] = _coerce_value(entry, value)
        except (ValueError, TypeError):
            raise ValueError(f"{SETTINGS_FILE} contains an invalid value for "
                             f"{name!r}; refusing to overwrite it") from None
    return valid


def _write_overrides(state_dir, overrides):
    """Atomically replace the bounded settings file. Raises ValueError only."""
    path = _settings_path(state_dir)
    if path is None:
        raise ValueError("invalid state directory")
    ordered = {name: overrides[name] for name in sorted(overrides)}
    try:
        encoded = json.dumps({"version": VERSION, "overrides": ordered},
                             sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:  # pragma: no cover - coercion guards kinds
        raise ValueError("settings are not JSON-safe") from exc
    data = encoded.encode("utf-8")
    if len(data) > MAX_JSON_BYTES:
        raise ValueError(f"{SETTINGS_FILE} would exceed {MAX_JSON_BYTES} bytes")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=str(path.parent),
                                             prefix="." + SETTINGS_FILE + ".",
                                             suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except OSError as exc:
        raise ValueError(f"cannot write {SETTINGS_FILE}: "
                         f"{type(exc).__name__}") from exc


# ---- mutations -----------------------------------------------------------
def set(name, value, state_dir, *, actor="operator"):
    """Persist one validated override atomically and audit the change.

    Returns {"name", "previous", "value", "source": "override", "changed"}.
    Raises ValueError for an unknown name, a secret/non-persistable setting,
    a kind mismatch, or an unreadable/invalid settings file.
    """
    entry = _entry(name)
    if entry["scope"] == "secret" or not entry["persistable"]:
        raise ValueError(f"{name} is a secret; it is read from the environment "
                         "only and is never persisted")
    coerced = _coerce_value(entry, value)
    with _WRITE_LOCK:
        overrides = _load_for_write(state_dir)
        previous, _source = _effective(entry, overrides)
        changed = previous != coerced
        overrides[name] = coerced
        _write_overrides(state_dir, overrides)
        _audit(state_dir, "setting_changed",
               {"name": name, "previous": previous, "value": coerced,
                "actor": _actor(actor), "changed": changed})
        apply_to_environ(state_dir)  # a live toggle reaches in-process env readers
    return {"name": name, "previous": previous, "value": coerced,
            "source": "override", "changed": changed}


def reset(name, state_dir, *, actor="operator"):
    """Remove one persisted override; an absent override is an honest no-op."""
    entry = _entry(name)
    if entry["scope"] == "secret" or not entry["persistable"]:
        raise ValueError(f"{name} is a secret; there is no persisted override")
    with _WRITE_LOCK:
        overrides = _load_for_write(state_dir)
        previous, source = _effective(entry, overrides)
        if name not in overrides:
            return {"name": name, "previous": previous, "value": previous,
                    "source": source, "removed": False, "changed": False}
        del overrides[name]
        _write_overrides(state_dir, overrides)
        apply_to_environ(state_dir)  # restore the pre-override env value first
        current, source = _effective(entry, overrides)
        _audit(state_dir, "setting_reset",
               {"name": name, "previous": previous, "value": current,
                "actor": _actor(actor), "changed": previous != current})
    return {"name": name, "previous": previous, "value": current,
            "source": source, "removed": True, "changed": previous != current}


def toggle(name, state_dir, *, actor="operator"):
    """Flip one boolean setting's effective value (persists an override)."""
    entry = _entry(name)
    if entry["kind"] != "bool":
        raise ValueError(f"toggle needs a boolean setting; "
                         f"{name} is {entry['kind']}")
    with _WRITE_LOCK:  # read-then-set must be atomic against a concurrent change
        current = enabled(name, state_dir)
        result = set(name, not current, state_dir, actor=actor)
    result["toggled"] = True
    return result


# ---- environment bridge --------------------------------------------------
def _apply_one(entry, value):
    """Write one override into os.environ. Returns True when it was applied."""
    name, env, kind = entry["name"], entry["env"], entry["kind"]
    try:
        if kind == "bool":
            if value:
                os.environ[env] = "on"
            elif name in _PRESENCE_READ:
                os.environ.pop(env, None)
            else:
                os.environ[env] = "off"
        elif kind in ("int", "float"):
            os.environ[env] = str(value)
        else:
            os.environ[env] = value
        return True
    except (OSError, TypeError, ValueError):
        return False


def _restore_one(env):
    """Put one env var back to its pre-override value (or remove it)."""
    original = _ORIGINAL_ENV.pop(env)
    try:
        if original is _MISSING:
            os.environ.pop(env, None)
        else:
            os.environ[env] = original
    except (OSError, TypeError, ValueError):
        pass


def apply_to_environ(state_dir=None):
    """Apply persistable overrides into os.environ; returns the applied names.

    bool -> "on"/"off" (except the three presence-read expert gates, where
    False removes the variable because any non-empty value arms them);
    int/float -> str; str -> the value. Secrets are never touched. A
    missing or corrupt settings file applies nothing (and restores any env
    var an earlier call had overridden) and never raises.

    The pre-override value of each touched var is remembered in-process, so
    resetting an override restores the original environment instead of
    leaving a stale value behind.
    """
    try:
        overrides, _info = _resolve_overrides(state_dir)
    except Exception:  # noqa: BLE001 - a bridge must never raise
        return []
    applied = []
    with _ENV_LOCK:
        for entry in REGISTRY:
            name = entry["name"]
            if not entry["persistable"] or entry["scope"] == "secret":
                continue
            env = entry["env"]
            if name in overrides:
                if env not in _ORIGINAL_ENV:
                    _ORIGINAL_ENV[env] = os.environ.get(env, _MISSING)
                if _apply_one(entry, overrides[name]):
                    applied.append(name)
            elif env in _ORIGINAL_ENV:
                _restore_one(env)
    return applied
