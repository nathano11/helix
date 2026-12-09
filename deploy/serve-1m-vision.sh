#!/usr/bin/env bash
# The live Spark model server: Qwen4-35B-A3B-UD-Q8_K_XL with the vision
# projector and MTP speculative decoding. Installed to
# ~/qwen4-spark/serve-1m-vision.sh by scripts/spark_deploy.sh --model and
# managed by llama.service (/etc/systemd/system, Restart=always).
#
# Live verified default (1 slot x 1M context):
#   1m_1slot_q8 (default) : -c 1048576 -np 1 -ctk q8_0 -ctv q8_0
#     Measured on Spark (2026-12-06..07): -b 4096 -ub 1024 (+5.5% prompt eval),
#     MTP --spec-type draft-mtp --spec-draft-n-max 2 (1.24x-1.71x decode,
#     byte-identical greedy output; single slot with foreground lease yielding).
#
# Opt-in profiles via LLAMA_SERVE_PROFILE env var or ~/qwen4-spark/serve-profile.txt
# (UNADOPTED by default — run scripts/spark_benchmark_profiles.py --execute-maintenance
#  for a fresh memory/throughput/exact-greedy measurement BEFORE adopting 2-slot or 4M!):
#   1.5m_2slot_q4v : -c 1572864 -np 2 -ctk q8_0 -ctv q4_0  (768K/slot x 2; benchmark before adopting)
#   1.5m_2slot_q8  : -c 1572864 -np 2 -ctk q8_0 -ctv q8_0  (768K/slot x 2; benchmark before adopting)
#   2m_2slot_q4v   : -c 2097152 -np 2 -ctk q8_0 -ctv q4_0  (1M/slot x 2; benchmark before adopting)
#   4m_1slot_q4    : -c 4194304 -np 1 -ctk q4_0 -ctv q4_0  (+ YaRN-4x 4M; benchmark live on Spark first)
#
# Opt-in NVMe KV-cache slot persistence (disabled by default; verified on Spark llama-server b12994):
#   Configure via --slot-save-path <abs-dir>, LLAMA_SLOT_SAVE_PATH env var, or
#   ~/qwen4-spark/slot-save-path.txt (precedence: CLI > env > file).
#   Optional: LLAMA_SLOT_PROMPT_SIMILARITY (float in [0.0, 1.0]; unset keeps llama-server default 0.10).
#   Directory is created with mode 0700 (KV caches contain prompt history). Invalid,
#   relative, traversal, symlinked, or unwritable paths warn and fall back cleanly
#   without --slot-save-path so llama.service can never crash-loop.
set -euo pipefail

# Parse optional wrapper CLI flags (ignored/warned gracefully if malformed).
cli_slot_save_path=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --slot-save-path)
      if [ "$#" -lt 2 ]; then
        echo "serve-1m-vision: WARNING --slot-save-path requires a directory argument; ignoring" >&2
        break
      fi
      cli_slot_save_path=$2
      shift 2
      ;;
    --slot-save-path=*)
      cli_slot_save_path=${1#--slot-save-path=}
      shift
      ;;
    *)
      echo "serve-1m-vision: WARNING ignoring unknown wrapper argument '$1'" >&2
      shift
      ;;
  esac
done

cd "$HOME/qwen4-spark"

# Optional staged-adapter overlay (R6): scripts/adapter_lifecycle.sh stage
# writes preload-lora.txt with one validated GGUF LoRA adapter path. The
# adapter is PRELOADED at scale 0.0 (base behavior) so evaluation and instant
# activation/rollback can happen through /lora-adapters without another
# restart; scripts/apply_activated_lora.sh (ExecStartPost) re-applies a
# recorded active scale after a restart. Launch is unchanged when the file is
# absent, empty, or points at a missing file, so a wiped adapter state can
# never crash-loop the model server.
lora=()
if [ -f "$HOME/qwen4-spark/preload-lora.txt" ]; then
  candidate=$(head -c 4096 "$HOME/qwen4-spark/preload-lora.txt" | tr -d '\r\n')
  case "$candidate" in
    /*.gguf)
      if [ -f "$candidate" ]; then
        lora=(--lora-scaled "$candidate:0.0")
        echo "serve-1m-vision: preloading staged LoRA $candidate at scale 0.0" >&2
      else
        echo "serve-1m-vision: WARNING preload-lora.txt points at a missing file; serving base model" >&2
      fi
      ;;
    *) echo "serve-1m-vision: WARNING preload-lora.txt is not an absolute .gguf path; serving base model" >&2 ;;
  esac
fi

# Resolve selectable serving profile (env > serve-profile.txt > safe measured default 1m_1slot_q8).
# Only adopt a 2-slot or 4M profile after a fresh Spark memory/throughput benchmark receipt!
PROFILE=${LLAMA_SERVE_PROFILE:-}
if [ -z "$PROFILE" ] && [ -f "$HOME/qwen4-spark/serve-profile.txt" ]; then
  PROFILE=$(head -c 64 "$HOME/qwen4-spark/serve-profile.txt" | tr -d '\r\n[:space:]')
fi
PROFILE=${PROFILE:-1m_1slot_q8}

yarn_args=()
case "$PROFILE" in
  1m_1slot_q8)
    CTX_SIZE=1048576; PARALLEL=1; CTK=q8_0; CTV=q8_0 ;;
  1.5m_2slot_q8)
    CTX_SIZE=1572864; PARALLEL=2; CTK=q8_0; CTV=q8_0 ;;
  1.5m_2slot_q4v)
    CTX_SIZE=1572864; PARALLEL=2; CTK=q8_0; CTV=q4_0 ;;
  2m_2slot_q4v)
    CTX_SIZE=2097152; PARALLEL=2; CTK=q8_0; CTV=q4_0 ;;
  4m_1slot_q4)
    CTX_SIZE=4194304; PARALLEL=1; CTK=q4_0; CTV=q4_0
    yarn_args=(--rope-scaling yarn --rope-freq-scale 0.25 --yarn-orig-ctx 1048576 --yarn-attn-factor 1.138629) ;;
  *)
    echo "serve-1m-vision: WARNING unknown profile '$PROFILE'; falling back to 1m_1slot_q8" >&2
    PROFILE=1m_1slot_q8
    CTX_SIZE=1048576; PARALLEL=1; CTK=q8_0; CTV=q8_0 ;;
esac

# Optional NVMe KV-cache slot persistence (precedence: CLI > LLAMA_SLOT_SAVE_PATH > LLAMA_ARG_SLOT_SAVE_PATH > slot-save-path.txt).
# Disabled by default; llama-server b12994 throws std::invalid_argument if --slot-save-path is not
# an existing directory, so this wrapper validates, creates (mode 0700), and write-probes the
# directory first — falling back cleanly without the flag so llama.service can never crash-loop.
slot_args=()
slot_save_active="disabled"
slot_candidate="$cli_slot_save_path"
if [ -z "$slot_candidate" ]; then
  slot_candidate=${LLAMA_SLOT_SAVE_PATH:-}
fi
if [ -z "$slot_candidate" ] && [ -n "${LLAMA_ARG_SLOT_SAVE_PATH:-}" ]; then
  slot_candidate=${LLAMA_ARG_SLOT_SAVE_PATH}
fi
# Always unset raw LLAMA_ARG_SLOT_SAVE_PATH so invalid env values can never bypass validation and crash llama-server.
unset LLAMA_ARG_SLOT_SAVE_PATH
if [ -z "$slot_candidate" ] && [ -f "$HOME/qwen4-spark/slot-save-path.txt" ]; then
  slot_candidate=$(head -c 4096 "$HOME/qwen4-spark/slot-save-path.txt" | tr -d '\r' | awk '/^[[:space:]]*($|#)/ {next} {sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, ""); print; exit}')
fi
case "$slot_candidate" in
  ""|off|OFF|none|NONE|disabled|DISABLED)
    slot_candidate=""
    ;;
esac
if [ -n "$slot_candidate" ]; then
  # Strip trailing slashes (preserving "/" so the root rejection below catches it).
  while [ "$slot_candidate" != "/" ] && [ "${slot_candidate%/}" != "$slot_candidate" ]; do
    slot_candidate=${slot_candidate%/}
  done
  slot_valid=1
  if [ "$slot_candidate" = "/" ] || [[ ! "$slot_candidate" =~ ^/[A-Za-z0-9._/@:+-]+$ ]]; then
    echo "serve-1m-vision: WARNING invalid slot-save-path '$slot_candidate' (must be a safe non-root absolute path); continuing without --slot-save-path" >&2
    slot_valid=0
  else
    case "${slot_candidate}/" in
      */../*|*/./*|*//*)
        echo "serve-1m-vision: WARNING unsafe slot-save-path '$slot_candidate' (contains traversal or empty segment); continuing without --slot-save-path" >&2
        slot_valid=0
        ;;
    esac
  fi
  if [ "$slot_valid" = 1 ]; then
    if [ -L "$slot_candidate" ]; then
      echo "serve-1m-vision: WARNING slot-save-path '$slot_candidate' is a symlink; continuing without --slot-save-path" >&2
      slot_valid=0
    elif [ -e "$slot_candidate" ] && [ ! -d "$slot_candidate" ]; then
      echo "serve-1m-vision: WARNING slot-save-path '$slot_candidate' exists and is not a directory; continuing without --slot-save-path" >&2
      slot_valid=0
    fi
  fi
  if [ "$slot_valid" = 1 ]; then
    if [ ! -d "$slot_candidate" ]; then
      if ! mkdir -p "$slot_candidate" 2>/dev/null; then
        echo "serve-1m-vision: WARNING failed to create slot-save-path '$slot_candidate'; continuing without --slot-save-path" >&2
        slot_valid=0
      fi
    fi
    if [ "$slot_valid" = 1 ] && [ -L "$slot_candidate" ]; then
      echo "serve-1m-vision: WARNING slot-save-path '$slot_candidate' became a symlink; continuing without --slot-save-path" >&2
      slot_valid=0
    fi
    if [ "$slot_valid" = 1 ]; then
      chmod 700 "$slot_candidate" 2>/dev/null || true
      # Probe real writeability (works even under root/containerized tests via touch+rm fallback check).
      if [ -d "$slot_candidate" ] && [ -w "$slot_candidate" ] && ( : > "$slot_candidate/.slot-write-probe.$$" ) 2>/dev/null; then
        rm -f "$slot_candidate/.slot-write-probe.$$" 2>/dev/null || true
        slot_args=(--slot-save-path "$slot_candidate")
        slot_save_active="$slot_candidate"
        echo "serve-1m-vision: enabled NVMe KV-cache slot persistence at $slot_candidate (mode 0700)" >&2
      else
        echo "serve-1m-vision: WARNING slot-save-path '$slot_candidate' is not writable; continuing without --slot-save-path" >&2
      fi
    fi
  fi
fi

# Optional --slot-prompt-similarity override (only emitted when explicitly set to a valid float in [0.0, 1.0]).
if [ -n "${LLAMA_SLOT_PROMPT_SIMILARITY:-}" ]; then
  sim_cand=${LLAMA_SLOT_PROMPT_SIMILARITY}
  if [[ "$sim_cand" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
    slot_args+=(--slot-prompt-similarity "$sim_cand")
  else
    echo "serve-1m-vision: WARNING invalid LLAMA_SLOT_PROMPT_SIMILARITY '$sim_cand' (must be in [0.0, 1.0]); using llama-server default" >&2
  fi
fi

echo "serve-1m-vision: profile=$PROFILE ctx=$CTX_SIZE slots=$PARALLEL ctk=$CTK ctv=$CTV slot_save=$slot_save_active" >&2

exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c "$CTX_SIZE" -np "$PARALLEL" -ngl 99 -fa on -b 4096 -ub 1024 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk "$CTK" -ctv "$CTV" \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  "${yarn_args[@]}" \
  "${slot_args[@]}" \
  "${lora[@]}"
