#!/usr/bin/env bash
# HELIX adapter lifecycle (LEARNERS_AUDIT R4-R6) - operator-run ONLY.
#
#   convert    PEFT LoRA dir -> GGUF LoRA, sha-pinned, registered in the state
#   stage      preload the adapter in llama-server at scale 0.0
#              (--lora-scaled adapter:0.0; base behavior), verify
#              health/n_ctx/registry; the only step that restarts the server
#   evaluate   paired live evaluation on the staged server: per-request
#              baseline scale 0.0 vs candidate scale (default 1.0), calibration
#              selects a scale, one frozen holdout is gated by PromotionGate;
#              stores the report in the adapter registry (deployed=false)
#   activate   ONLY when the latest report promoted: POST /lora-adapters scale
#              1.0 (instant, no restart), re-run the paired frozen suite as a
#              post-activation confirmation, then record the activation with
#              the observed launch/health evidence (or roll back on failure)
#   rollback   POST /lora-adapters scale 0.0, verify base behavior, record it
#   unstage    remove the preload file and restart the base model server
#   apply      re-apply the recorded activation after a server restart
#   status     registry + activation + live server/registry/config evidence
#
# The lifecycle never runs automatically and the model itself cannot invoke it:
# activation is an operator command gated by a stored passing report.
# sudo: set HELIX_SUDO_PASS, pipe it on stdin, or run as a sudo-capable user.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
STATE=${HELIX_STATE:-$HOME/helix-state}
PY=${HELIX_PYTHON:-$ROOT/.venv/bin/python}
SPARK_HOME=${SPARK_HOME:-$HOME/qwen4-spark}
PORT=${HELIX_LLAMA_PORT:-8091}
SERVE_SCRIPT=$SPARK_HOME/serve-1m-vision.sh
PRELOAD_FILE=$SPARK_HOME/preload-lora.txt
MODEL_ALIAS=${HELIX_MODEL_ALIAS:-qwen4-35b-a3b}
EVAL_REPEATS=${ADAPTER_EVAL_REPEATS:-3}
LOCK=$STATE/adapters/.lifecycle.lock

usage() { sed -n '2,26p' "$0"; }
note() { printf '[adapter] %s\n' "$*" >&2; }
fail() { printf '[adapter] ERROR: %s\n' "$*" >&2; exit 1; }

# The Spark has a NOPASSWD drop-in for the units this script touches, so the
# normal path is plain 'sudo -n' and never reads stdin (an SSH-invoked run must
# not block waiting for a password). Set HELIX_SUDO_PASS only on a box without
# that drop-in; there is deliberately no stdin password prompt here.
PW=${HELIX_SUDO_PASS:-}
sudo_run() {
  if [ -n "$PW" ]; then printf '%s\n' "$PW" | sudo -S -p '' "$@"; else sudo -n "$@"; fi
}
adapter_cli() { "$PY" -B -m qwen_learning --state "$STATE" adapter "$@"; }
json_get() {
  "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: d=None
for k in sys.argv[1].split("."):
    if not isinstance(d, dict): d=None; break
    d=d.get(k)
print("" if d is None else (json.dumps(d) if isinstance(d,(dict,list)) else str(d)))' "$1"
}

status_json() {
  local out
  out=$(adapter_cli status 2>/dev/null) || fail "adapter status failed (is the adapter registry deployed?)"
  printf '%s' "$out"
}

artifact_field() {
  "$PY" -B -c 'import json,sys
d=json.load(sys.stdin); want=sys.argv[1]
for item in (d.get("artifacts") or []):
    if isinstance(item,dict) and item.get("id")==want:
        v=item.get(sys.argv[2]); print("" if v is None else (json.dumps(v) if isinstance(v,(dict,list)) else v)); break' "$1" "$2"
}

latest_report_field() {
  "$PY" -B -c 'import json,sys
d=json.load(sys.stdin); want=sys.argv[1]
for item in (d.get("artifacts") or []):
    if isinstance(item,dict) and item.get("id")==want:
        r=item.get("latest_report") or {}; v=r.get(sys.argv[2]); print("" if v is None else (json.dumps(v) if isinstance(v,(dict,list)) else v)); break' "$1" "$2"
}

active_artifact() { status_json | json_get activation.active_artifact; }

wait_health() {
  local port=${1:-$PORT} tries=${2:-240} code i hdr
  hdr=$(mktemp)
  for i in $(seq 1 "$tries"); do
    curl -s -D "$hdr" -o /dev/null --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null
    code=$(head -1 "$hdr" 2>/dev/null | awk '{print $2}')
    if [ "$code" = 200 ] && grep -qi 'server: llama.cpp' "$hdr" 2>/dev/null; then rm -f "$hdr"; return 0; fi
    sleep 2
  done
  rm -f "$hdr"
  return 1
}

registry() { curl -s --max-time 10 "http://127.0.0.1:${1:-$PORT}/lora-adapters" 2>/dev/null || true; }
registry_scale() { registry "$1" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: print(""); raise SystemExit
print(d[0].get("scale") if isinstance(d,list) and d and isinstance(d[0],dict) else "")'; }
registry_path() { registry "$1" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: print(""); raise SystemExit
print(d[0].get("path") if isinstance(d,list) and d and isinstance(d[0],dict) else "")'; }
post_scale() {
  local code
  code=$(curl -s --max-time 20 -o /tmp/helix-lora-post.$$ -w '%{http_code}' -X POST \
    "http://127.0.0.1:$PORT/lora-adapters" -H 'Content-Type: application/json' \
    -d "[{\"id\":0,\"scale\":$1}]" 2>/dev/null)
  cat /tmp/helix-lora-post.$$ 2>/dev/null
  rm -f /tmp/helix-lora-post.$$
  [ "$code" = 200 ]
}
props_n_ctx() { curl -s --max-time 10 "http://127.0.0.1:$PORT/props" 2>/dev/null | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin); print(d.get("default_generation_settings",{}).get("n_ctx") or "")
except ValueError: print("")'; }
script_sha() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
saved_preload() { if [ -f "$PRELOAD_FILE" ]; then head -c 4096 "$PRELOAD_FILE" | tr -d '\r\n'; fi; }
pause_autonomy() { sudo_run systemctl stop helix-autonomy.service >/dev/null 2>&1 || true; }
resume_autonomy() { sudo_run systemctl start helix-autonomy.service >/dev/null 2>&1 || true; }

require_http_service() {
  wait_health "$PORT" || fail "llama-server on 127.0.0.1:$PORT is not healthy"
}

take_lock() {
  mkdir -p "$STATE/adapters" 2>/dev/null || true
  if ! mkdir "$LOCK" 2>/dev/null; then fail "another adapter lifecycle command is running ($LOCK)"; fi
  trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
}

require_serve_script_staged() {
  [ -f "$SERVE_SCRIPT" ] || fail "missing $SERVE_SCRIPT (deploy the model script first)"
  grep -q -- '--lora-scaled' "$SERVE_SCRIPT" || \
    fail "the installed serve script has no staged --lora-scaled preload; deploy the new serve script (spark_deploy.sh --model) before staging"
}

artifact_gguf() {
  local id=$1 path
  path=$(status_json | artifact_field "$id" gguf_path)
  [ -n "$path" ] || fail "artifact $id not found in the adapter registry"
  case "$path" in /*.gguf) ;; *) fail "artifact $id has a non-absolute or non-gguf path: $path";; esac
  [ -f "$path" ] || fail "artifact file is missing: $path"
  printf '%s' "$path"
}

assert_inactive() {
  local active; active=$(active_artifact)
  [ -z "$active" ] || fail "adapter $active is currently activated; rollback first (never stack activations)"
}

cmd_convert() {
  local peft=${ADAPTER_PEFT:-$ROOT/finetune-out}
  local base=${ADAPTER_BASE_MODEL:-$HOME/models/Qwen4-35B-A3B-HF}
  local convert=${ADAPTER_CONVERT_SCRIPT:-$SPARK_HOME/llama.cpp-b12994/convert_lora_to_gguf.py}
  local ftpy=${ADAPTER_FT_PYTHON:-$HOME/ft-venv/bin/python}
  local label=${ADAPTER_LABEL:-finetune-$(date +%Y%m%d-%H%M%S)}
  [ -f "$peft/adapter_config.json" ] || fail "no PEFT adapter at $peft"
  [ -f "$peft/adapter_model.safetensors" ] || fail "no adapter_model.safetensors in $peft"
  [ -f "$convert" ] || fail "missing llama.cpp converter $convert"
  [ -x "$ftpy" ] || fail "missing converter python $ftpy"
  take_lock
  mkdir -p "$STATE/adapters/artifacts"
  local tmp; tmp=$(mktemp "$STATE/adapters/artifacts/.convert-XXXXXX.gguf") || fail "cannot create temp file"
  note "converting $peft with $convert"
  if ! "$ftpy" "$convert" "$peft" --base "$base" --outfile "$tmp" --outtype f16 >&2; then
    rm -f "$tmp"; fail "conversion failed"
  fi
  [ "$(head -c 4 "$tmp")" = "GGUF" ] || { rm -f "$tmp"; fail "converter output is not a GGUF file"; }
  local sha size dir gguf short
  sha=$(sha256sum "$tmp" | awk '{print $1}')
  size=$(stat -c '%s' "$tmp")
  short=$(printf '%s' "$sha" | cut -c1-16)
  dir=$STATE/adapters/artifacts/lora-$short
  mkdir -p "$dir"
  gguf=$dir/adapter.gguf
  mv -f "$tmp" "$gguf"
  note "gguf sha256=$sha size=$size -> $gguf"
  "$PY" -B -m qwen_learning --state "$STATE" adapter register \
    --gguf "$gguf" --label "$label" --source "$peft" --base-model "$base" \
    --training-summary "$peft/summary.json"
}

cmd_stage() {
  local id=$1 path
  require_serve_script_staged
  assert_inactive
  path=$(artifact_gguf "$id")
  take_lock
  note "staging $id ($path): preload without apply"
  printf '%s\n' "$path" > "$PRELOAD_FILE.tmp" || fail "cannot write $PRELOAD_FILE.tmp"
  mv -f "$PRELOAD_FILE.tmp" "$PRELOAD_FILE"
  pause_autonomy
  if ! sudo_run systemctl restart llama.service; then
    rm -f "$PRELOAD_FILE"; resume_autonomy; fail "llama.service restart failed; preload file removed"
  fi
  if ! wait_health "$PORT"; then
    rm -f "$PRELOAD_FILE"
    sudo_run systemctl restart llama.service >/dev/null 2>&1 || true
    wait_health "$PORT" || true
    resume_autonomy
    fail "staged server did not become healthy; preload file removed and the base server restored"
  fi
  resume_autonomy
  local scale found nctx
  scale=$(registry_scale "$PORT")
  found=$(registry_path "$PORT")
  [ "$found" = "$path" ] || fail "server registry path $found does not match $path; unstage with: adapter_lifecycle.sh unstage"
  [ "$scale" = "0.0" ] || { post_scale 0.0 >/dev/null 2>&1 || true; fail "staged adapter is not at scale 0.0 (got $scale); stage refused"; }
  nctx=$(props_n_ctx)
  printf '{"ok":true,"staged":%s,"gguf_path":%s,"lora_registry":%s,"n_ctx":%s,"scale":%s,"serve_script_sha256":%s}\n' \
    "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$id")" \
    "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$path")" \
    "$(registry "$PORT")" "${nctx:-null}" "${scale:-null}" \
    "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$(script_sha "$SERVE_SCRIPT")")"
}

cmd_evaluate() {
  local id=$1 repeats=${2:-$EVAL_REPEATS} label=${3:-evaluation-$(date +%Y%m%d-%H%M%S)}
  local path active out report
  path=$(artifact_gguf "$id")
  active=$(active_artifact)
  [ -z "$active" ] || fail "adapter $active is active; evaluation must run on a staged (scale 0.0) server"
  require_http_service
  [ "$(registry_path "$PORT")" = "$path" ] || fail "the live server has not preloaded $path; run stage first"
  [ "$(registry_scale "$PORT")" = "0.0" ] || fail "the live server is applying an adapter; run rollback first"
  out=$(adapter_cli evaluate --artifact "$id" --base-url "http://127.0.0.1:$PORT" \
        --model "$MODEL_ALIAS" --experiment-label "$label" \
        --decoding-mode "native-f16-lora" --full-scale --repeats "$repeats") || true
  printf '%s\n' "$out"
  report=$(printf '%s' "$out" | json_get report_path)
  [ -n "$report" ] || exit 2
  [ "$(printf '%s' "$out" | json_get ok)" = "True" ] || exit 2
}

cmd_activate() {
  local id=$1 path status
  assert_inactive
  path=$(artifact_gguf "$id")
  require_http_service
  [ "$(registry_path "$PORT")" = "$path" ] || fail "stage $id first: live registry path does not match"
  status=$(status_json | latest_report_field "$id" status)
  [ "$status" = "candidate_for_staged_retest" ] || fail "activation refused: latest gate status is '$status', not candidate_for_staged_retest"
  take_lock
  local activate_scale
  activate_scale=$(status_json | latest_report_field "$id" selected_scale)
  case "$activate_scale" in ""|"None"|"null") activate_scale=1.0;; esac
  note "activating $id at scale $activate_scale (instant apply, no restart)"
  if ! post_scale "$activate_scale" >/dev/null; then fail "POST /lora-adapters scale $activate_scale failed"; fi
  local scale; scale=$(registry_scale "$PORT")
  [ "$scale" = "$activate_scale" ] || { post_scale 0.0 >/dev/null 2>&1 || true; fail "server did not report scale $activate_scale (got $scale)"; }
  note "post-activation paired frozen-suite confirmation"
  local vout vstatus vreport
  # Confirm exactly the configuration that was just applied, not a fresh scale
  # search (a re-selected scale would not be the activated configuration).
  vout=$(adapter_cli evaluate --artifact "$id" --base-url "http://127.0.0.1:$PORT" \
        --model "$MODEL_ALIAS" --experiment-label "post-activation-$(date +%Y%m%d-%H%M%S)" \
        --decoding-mode "native-f16-lora-active" --full-scale --scales "$activate_scale" \
        --repeats "$EVAL_REPEATS") || true
  vstatus=$(printf '%s' "$vout" | json_get status)
  vreport=$(printf '%s' "$vout" | json_get report_path)
  local nctx registry_json serve_sha record
  nctx=$(props_n_ctx); registry_json=$(registry)
  serve_sha=$(script_sha "$SERVE_SCRIPT")
  if [ "$vstatus" != "candidate_for_staged_retest" ]; then
    note "post-activation confirmation failed (status=$vstatus); rolling the live server back to scale 0.0"
    post_scale 0.0 >/dev/null 2>&1 || true
    printf '{"ok":false,"activated":false,"artifact":%s,"post_activation_status":%s,"rolled_back":true,"scale":0.0}\n' \
      "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$id")" \
      "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$vstatus")"
    exit 2
  fi
  record=$(mktemp)
  "$PY" -B -c 'import json,sys,time
activation={"activated_at":round(time.time()),"by":"operator","artifact_id":sys.argv[1],"gguf_path":sys.argv[2],"gguf_sha256":sys.argv[3],"scale":float(sys.argv[12]),"launch_argv":sys.argv[4].split("\n"),"previous_launch":{"serve_script_sha256":sys.argv[5],"preload_file":sys.argv[6] or None},"health":{"ok":True,"n_ctx":int(sys.argv[7]) if sys.argv[7].isdigit() else sys.argv[7]},"lora_registry":json.loads(sys.argv[8] or "[]"),"report_id":sys.argv[9],"post_activation_status":sys.argv[10],"rollback":{"method":"POST /lora-adapters scale 0.0","command":"scripts/adapter_lifecycle.sh rollback"}}
json.dump(activation,open(sys.argv[11],"w"))' \
    "$id" "$path" "$(printf '%s' "$(status_json)" | artifact_field "$id" gguf_sha256)" \
    "$(sed -n '1,120p' "$SERVE_SCRIPT")" "$serve_sha" "$(saved_preload)" "$nctx" \
    "$registry_json" "$(basename "$vreport")" "$vstatus" "$record" "$activate_scale" || fail "could not build the activation record"
  if ! adapter_cli mark-activated --artifact "$id" --record "$record"; then
    rm -f "$record"; fail "activation record rejected by the registry; live scale stays 1.0 until rollback"
  fi
  rm -f "$record"
}

cmd_rollback() {
  local active id
  active=$(active_artifact)
  id=${1:-$active}
  if [ -z "$id" ]; then
    note "no active adapter; forcing live scale 0.0"
    require_http_service
    post_scale 0.0 >/dev/null || true
    printf '{"ok":true,"activated":false,"artifact":null,"changed":false}\n'
    return 0
  fi
  require_http_service
  take_lock
  note "rolling back $id to scale 0.0 (instant)"
  post_scale 0.0 >/dev/null || fail "POST /lora-adapters scale 0.0 failed"
  local scale; scale=$(registry_scale "$PORT")
  [ "$scale" = "0.0" ] || fail "server still reports scale $scale after rollback"
  local bench="$STATE/adapters/reports/rollback-benchmark-$(date +%Y%m%d-%H%M%S).json"
  mkdir -p "$STATE/adapters/reports"
  timeout 300 "$PY" -B -m qwen_learning.benchmark run --base-url "http://127.0.0.1:$PORT" \
    --model "$MODEL_ALIAS" --mode stock --repeats 3 --output "$bench" >/dev/null 2>&1 || note "frozen benchmark run did not complete"
  local passes attempts record nctx registry_json
  passes=$("$PY" -B -c 'import json,sys
try:
  d=json.load(open(sys.argv[1])); s=d.get("summary") or {}; print(s.get("passes",""))
except Exception: print("")' "$bench" 2>/dev/null)
  attempts=$("$PY" -B -c 'import json,sys
try:
  d=json.load(open(sys.argv[1])); s=d.get("summary") or {}; print(s.get("attempts",""))
except Exception: print("")' "$bench" 2>/dev/null)
  nctx=$(props_n_ctx); registry_json=$(registry)
  record=$(mktemp)
  "$PY" -B -c 'import json,sys,time
json.dump({"reason":"operator rollback","at":round(time.time()),"artifact_id":sys.argv[1],"health":{"ok":True,"n_ctx":sys.argv[2]},"lora_registry":json.loads(sys.argv[3] or "[]"),"frozen_benchmark":{"path":sys.argv[4],"passes":sys.argv[5],"attempts":sys.argv[6]}},open(sys.argv[7],"w"))' \
    "$id" "$nctx" "$registry_json" "$bench" "$passes" "$attempts" "$record"
  adapter_cli mark-rolledback --artifact "$id" --record "$record" || { rm -f "$record"; fail "rollback record rejected"; }
  rm -f "$record"
  printf '{"ok":true,"activated":false,"artifact":%s,"scale":%s,"frozen_benchmark":{"passes":%s,"attempts":%s}}\n' \
    "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$id")" "${scale:-null}" \
    "${passes:-null}" "${attempts:-null}"
}

cmd_unstage() {
  assert_inactive
  take_lock
  note "unstage: removing the preload file and restoring the base server"
  rm -f "$PRELOAD_FILE"
  pause_autonomy
  sudo_run systemctl restart llama.service || fail "llama.service restart failed"
  wait_health "$PORT" || fail "base server is not healthy after unstage"
  resume_autonomy
  printf '{"ok":true,"staged":false,"lora_registry":%s,"n_ctx":%s}\n' "$(registry "$PORT")" "$(props_n_ctx)"
}

cmd_apply() {
  local active path scale
  active=$(active_artifact)
  if [ -z "$active" ]; then printf '{"ok":true,"applied":false,"reason":"no active adapter"}\n'; return 0; fi
  path=$(status_json | artifact_field "$active" gguf_path)
  [ -n "$path" ] || { printf '{"ok":false,"applied":false,"reason":"active artifact not found in registry"}\n'; return 0; }
  wait_health "$PORT" || { printf '{"ok":false,"applied":false,"reason":"server not healthy"}\n'; return 0; }
  [ "$(registry_path "$PORT")" = "$path" ] || { printf '{"ok":false,"applied":false,"reason":"server has not preloaded the active adapter"}\n'; return 0; }
  want=$(status_json | json_get activation.scale)
  case "$want" in ""|"None"|"null") want=1.0;; esac
  post_scale "$want" >/dev/null 2>&1 || { printf '{"ok":false,"applied":false,"reason":"POST scale failed"}\n'; return 0; }
  scale=$(registry_scale "$PORT")
  printf '{"ok":true,"applied":true,"active_artifact":%s,"scale":%s}\n' \
    "$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$active")" "${scale:-null}"
}

cmd_status() {
  local st live nctx scale rpath preload serve_sha
  st=$(status_json) || exit 2
  if wait_health "$PORT" 1 >/dev/null 2>&1; then live=1; else live=0; fi
  nctx=$(props_n_ctx); scale=$(registry_scale "$PORT"); rpath=$(registry_path "$PORT")
  preload=$(saved_preload); serve_sha=$(script_sha "$SERVE_SCRIPT")
  printf '%s' "$st" | "$PY" -B -c 'import json,sys
d=json.load(sys.stdin)
d["live"]={"healthy":sys.argv[1]=="1","n_ctx":sys.argv[2] or None,"lora_scale":sys.argv[3] or None,"lora_path":sys.argv[4] or None,"preload_file":sys.argv[5] or None,"serve_script_sha256":sys.argv[6] or None}
print(json.dumps(d,sort_keys=True))' "$live" "$nctx" "$scale" "$rpath" "$preload" "$serve_sha"
}

COMMAND=${1:-}; shift || true
case "$COMMAND" in
  convert) cmd_convert ;;
  stage) [ $# -ge 1 ] || fail "usage: adapter_lifecycle.sh stage ARTIFACT_ID"; cmd_stage "$1" ;;
  evaluate) [ $# -ge 1 ] || fail "usage: adapter_lifecycle.sh evaluate ARTIFACT_ID [REPEATS] [LABEL]"; cmd_evaluate "$1" "${2:-$EVAL_REPEATS}" "${3:-}" ;;
  activate) [ $# -ge 1 ] || fail "usage: adapter_lifecycle.sh activate ARTIFACT_ID"; cmd_activate "$1" ;;
  rollback) cmd_rollback "${1:-}" ;;
  unstage) cmd_unstage ;;
  apply) cmd_apply ;;
  status) cmd_status ;;
  -h|--help|help|"") usage ;;
  *) fail "unknown command: $COMMAND (try --help)" ;;
esac
