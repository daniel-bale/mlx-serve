#!/bin/bash
# test_dmtp_http.sh — same-round DMTP through HTTP chat, stream and non-stream, greedy and sampled (0.8/0.95): the request's
# `[dmtp] state=engaged` line, `[spec-stats] mode=dmtp` rounds, emitted == the response's completion_tokens, the opt-outs
# (`enable_mtp:false`, `enable_drafter:false`) taking another arm, and the greedy text equal to a fully serial request.
#
#   DMTP_HTTP_MODEL=<target dir with its MTP head> DMTP_HTTP_DRAFTER=<DMTP pack dir> ./tests/test_dmtp_http.sh [port]
#
# SKIPs without the env vars. Boots with MLX_SERVE_DMTP=1 (the pack is the drafter). Hermetic twin:
# engines/mlx/spec/dmtp_round_test.zig on the tiny trunk.

set -u
source "$(dirname "$0")/lib/server.sh"
MODEL="${DMTP_HTTP_MODEL:-}"
DRAFTER="${DMTP_HTTP_DRAFTER:-}"
if [ -z "$MODEL" ] || [ -z "$DRAFTER" ]; then
    echo "SKIP: DMTP_HTTP_MODEL / DMTP_HTTP_DRAFTER not set"
    exit 0
fi
PORT="${1:-11373}"
BASE="http://127.0.0.1:$PORT"
BIN="${MLX_SERVE_BIN:-./zig-out/bin/mlx-serve}"
T=$(mktemp -d)
LOG="$T/server.log"
PROMPT="List the numbers from 1 to 20, one per line."
MAX_TOKENS="${DMTP_HTTP_MAX_TOKENS:-60}"

srv_preclean "$PORT"
MLX_SERVE_DMTP=1 "$BIN" --model "$MODEL" --drafter "$DRAFTER" --serve --host 127.0.0.1 --port "$PORT" --log-level debug > "$LOG" 2>&1 &
PID=$!
trap 'srv_stop "$PID"; rm -rf "$T"' EXIT
srv_wait_health "$BASE" 200 3 "$PID" || { echo "FAIL: server did not come up"; tail -20 "$LOG"; exit 1; }
srv_wait_log "$LOG" "Model ready" 400 3 "$PID" || { echo "FAIL: model did not load"; tail -20 "$LOG"; exit 1; }

pass=0; fail=0
ok()  { echo "PASS $1"; pass=$((pass+1)); }
bad() { echo "FAIL $1"; shift; for l in "$@"; do echo "  $l"; done; fail=$((fail+1)); }

# ask <stream 0|1> <temperature> <extra json> -> text in $T/text, usage tokens in $T/usage, this request's log in $T/req.log
ask() {
    local before after
    before=$(wc -l < "$LOG")
    python3 - "$BASE" "$1" "$2" "$3" "$PROMPT" "$MAX_TOKENS" "$T" <<'PY'
import json, sys, urllib.request
base, stream, temp, extra, prompt, max_tokens, out = sys.argv[1:8]
body = {"model": "mlx-serve", "messages": [{"role": "user", "content": prompt}], "temperature": float(temp),
        "max_tokens": int(max_tokens), "chat_template_kwargs": {"enable_thinking": False}}
if float(temp) > 0:
    body["top_p"] = 0.95
body.update(json.loads(extra))
text, usage = "", None
if stream == "1":
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]["completion_tokens"]
            for c in d.get("choices", []):
                text += c.get("delta", {}).get("content") or ""
else:
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    text = d["choices"][0]["message"].get("content") or ""
    usage = d["usage"]["completion_tokens"]
open(out + "/text", "w").write(text)
open(out + "/usage", "w").write(str(usage))
PY
    sleep 1
    after=$(wc -l < "$LOG")
    sed -n "$((before + 1)),${after}p" "$LOG" > "$T/req.log"
}
state() { sed -n 's/.*\[dmtp\] state=\([a-z_]*\).*/\1/p' "$T/req.log" | tail -1; }
field() { grep "mode=dmtp" "$T/req.log" | tail -1 | sed -n "s/.* $1=\([0-9]*\).*/\1/p"; }

engaged() { # label stream temp
    ask "$2" "$3" "{}"
    local st em use; st=$(state); em=$(field emitted); use=$(cat "$T/usage")
    if [ "$st" = "engaged" ] && [ -n "$em" ] && [ "$em" = "$use" ]; then ok "$1: engaged, emitted=$em == completion_tokens"
    else bad "$1: engaged with emitted == completion_tokens" "state=$st emitted=$em usage=$use" "$(grep -E 'dmtp|spec-stats' "$T/req.log" | tail -3)"; fi
}

engaged "non-stream greedy" 0 0
cp "$T/text" "$T/greedy_nonstream"
engaged "stream greedy" 1 0
if [ "$(head -c 100 "$T/text")" = "$(head -c 100 "$T/greedy_nonstream")" ]; then ok "greedy: stream == non-stream"; else bad "greedy: stream == non-stream"; fi
engaged "stream 0.8/0.95" 1 0.8
engaged "non-stream 0.8/0.95" 0 0.8

ask 0 0 '{"enable_mtp": false, "enable_drafter": false, "enable_pld": false}'
if [ -z "$(field rounds)" ]; then ok "serial oracle: no dmtp rounds"; else bad "serial oracle: no dmtp rounds"; fi
if [ "$(head -c 100 "$T/text")" = "$(head -c 100 "$T/greedy_nonstream")" ]; then ok "greedy text == serial oracle (first 100 chars)"; else bad "greedy text == serial oracle (first 100 chars)" "$(head -c 160 "$T/text")" "$(head -c 160 "$T/greedy_nonstream")"; fi

ask 1 0 '{"enable_mtp": false}'
if [ "$(state)" = "request_mtp_off" ] && [ -z "$(field rounds)" ]; then ok "enable_mtp:false: no dmtp"; else bad "enable_mtp:false: no dmtp" "state=$(state)"; fi
ask 0 0 '{"enable_drafter": false}'
if [ "$(state)" != "engaged" ] && [ -z "$(field rounds)" ]; then ok "enable_drafter:false: no dmtp"; else bad "enable_drafter:false: no dmtp" "state=$(state)"; fi

echo "passed=$pass failed=$fail"
[ "$fail" -eq 0 ]
