#!/usr/bin/env bash
# ExecStartPost helper for llama.service: after a (re)start, re-apply the
# recorded adapter activation (POST /lora-adapters scale 1.0). Best effort:
# bounded health wait, always exits 0 so it can never fail the model unit,
# and a no-op when the adapter registry has no active adapter or the server
# did not preload it. Activation evidence lives in the HELIX adapter registry;
# this script only restores the recorded live scale after a boot/restart.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STATE=${HELIX_STATE:-$HOME/helix-state}
PY=${HELIX_PYTHON:-$ROOT/.venv/bin/python}
PORT=${HELIX_LLAMA_PORT:-8091}
BASE="http://127.0.0.1:$PORT"
log() { printf '[apply-activated-lora] %s\n' "$*" >&2; }

healthy=0
for _ in $(seq 1 150); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$BASE/health" 2>/dev/null)
  if [ "$code" = 200 ]; then healthy=1; break; fi
  sleep 2
done
if [ "$healthy" != 1 ]; then log "server did not become healthy; not applying"; exit 0; fi

status=$("$PY" -B -m qwen_learning --state "$STATE" adapter status 2>/dev/null) || { log "adapter registry unavailable"; exit 0; }
active=$(printf '%s' "$status" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: d={}
a=d.get("activation") or {}
print(a.get("active_artifact") or "")' 2>/dev/null) || exit 0
[ -n "$active" ] || { log "no active adapter"; exit 0; }
path=$(printf '%s' "$status" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: d={}
want=sys.argv[1]
for item in (d.get("artifacts") or []):
    if isinstance(item,dict) and item.get("id")==want:
        print(item.get("gguf_path") or ""); break' "$active" 2>/dev/null) || exit 0
[ -n "$path" ] || { log "active artifact $active not found in the registry"; exit 0; }
reg=$(curl -s --max-time 5 "$BASE/lora-adapters" 2>/dev/null)
rpath=$(printf '%s' "$reg" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: print(""); raise SystemExit
print(d[0].get("path") if isinstance(d,list) and d and isinstance(d[0],dict) else "")' 2>/dev/null)
scale=$(printf '%s' "$reg" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: print(""); raise SystemExit
print(d[0].get("scale") if isinstance(d,list) and d and isinstance(d[0],dict) else "")' 2>/dev/null)
if [ "$rpath" != "$path" ]; then
  log "active adapter $active is preloaded ($rpath) is not the active path; leaving base behavior"
  exit 0
fi
want=$(printf '%s' "$status" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: d={}
a=d.get("activation") or {}
try: print(float(a.get("scale") or 1.0))
except (TypeError, ValueError): print("1.0")' 2>/dev/null) || want=1.0
case "$want" in ""|"None"|"null") want=1.0;; esac
if [ "$scale" = "$want" ]; then log "activation already applied at scale $want"; exit 0; fi
curl -s --max-time 10 -X POST "$BASE/lora-adapters" -H 'Content-Type: application/json' \
  -d "[{\"id\":0,\"scale\":$want}]" >/dev/null 2>&1 || { log "POST scale $want failed"; exit 0; }
reg=$(curl -s --max-time 5 "$BASE/lora-adapters" 2>/dev/null)
scale=$(printf '%s' "$reg" | "$PY" -B -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: print(""); raise SystemExit
print(d[0].get("scale") if isinstance(d,list) and d and isinstance(d[0],dict) else "")' 2>/dev/null)
log "re-applied activation $active scale=$scale"
exit 0
