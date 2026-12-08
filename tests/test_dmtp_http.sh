#!/bin/bash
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
PID=""
trap '[ -n "$PID" ] && srv_stop "$PID"; rm -rf "$T"' EXIT

rc=0
for phase in plain keyed; do
    LOG="$T/server-$phase.log"
    srv_preclean "$PORT"
    if [ "$phase" = keyed ]; then
        MLX_SERVE_DMTP=1 MLX_SERVE_KEYED_SAMPLING=1 "$BIN" --model "$MODEL" --drafter "$DRAFTER" --serve --host 127.0.0.1 --port "$PORT" --log-level debug > "$LOG" 2>&1 &
    else
        MLX_SERVE_DMTP=1 "$BIN" --model "$MODEL" --drafter "$DRAFTER" --serve --host 127.0.0.1 --port "$PORT" --log-level debug > "$LOG" 2>&1 &
    fi
    PID=$!
    srv_wait_health "$BASE" 200 3 "$PID" || { echo "FAIL: server did not come up"; tail -20 "$LOG"; exit 1; }
    srv_wait_log "$LOG" "Model ready" 400 3 "$PID" || { echo "FAIL: model did not load"; tail -20 "$LOG"; exit 1; }
    python3 - "$BASE" "$LOG" "$phase" "${DMTP_HTTP_MAX_TOKENS:-400}" <<'PY' || rc=1
import json, re, sys, time, urllib.request

base, logpath, phase, max_tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
SERIAL = {"enable_mtp": False, "enable_drafter": False, "enable_pld": False}
fails = 0


def check(label, ok, *detail):
    global fails
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        fails += 1
        for d in detail:
            print("  " + str(d))


def logsize():
    with open(logpath, "rb") as f:
        f.seek(0, 2)
        return f.tell()


def slice_from(start):
    time.sleep(1)
    with open(logpath, "rb") as f:
        f.seek(start)
        return f.read().decode("utf-8", "replace")


def ask(stream, messages, **extra):
    body = {"model": "mlx-serve", "messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if body.get("temperature", 0) > 0 or extra.get("thinking_temperature"):
        body["top_p"] = 0.95
    body.update(extra)
    if not body.get("enable_thinking"):
        body["enable_thinking"] = False
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    start = logsize()
    text, reasoning, finish, usage = "", "", None, None
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        if stream:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    usage = (d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"])
                for c in d.get("choices", []):
                    delta = c.get("delta", {})
                    text += delta.get("content") or ""
                    reasoning += delta.get("reasoning_content") or ""
                    finish = c.get("finish_reason") or finish
        else:
            d = json.load(r)
            m = d["choices"][0]["message"]
            text, reasoning, finish = m.get("content") or "", m.get("reasoning_content") or "", d["choices"][0]["finish_reason"]
            usage = (d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"])
    log = slice_from(start)
    st = re.findall(r"\[dmtp\] state=([a-z_]+)", log)
    stats = re.findall(r"mode=dmtp .*", log)
    fields = dict(re.findall(r"(\w+)=(\d+)(?=\s)", stats[-1])) if stats else {}
    return {
        "text": text, "reasoning": reasoning, "finish": finish, "usage": usage,
        "state": st[-1] if st else None, "fields": {k: int(v) for k, v in fields.items()},
        "yielded": "dflash=disabled" in log, "forced": "[think-bound] reasoning budget" in log,
        "cache": [l.strip() for l in log.splitlines() if re.search(r"restored|hot-cache|disk-cache", l)],
    }


def same(label, a, b):
    ok = (a["text"], a["reasoning"], a["finish"], a["usage"]) == (b["text"], b["reasoning"], b["finish"], b["usage"])
    check(label, ok, "a=" + repr((a["finish"], a["usage"], a["reasoning"][:80], a["text"][:80])), "b=" + repr((b["finish"], b["usage"], b["reasoning"][:80], b["text"][:80])))


def engaged(label, r):
    completion = r["usage"][1] if r["usage"] else -1
    emitted = r["fields"].get("emitted", -1)
    tail = completion - emitted
    expected_tail = r["yielded"] or r["forced"]
    ok = r["state"] == "engaged" and r["fields"].get("rounds", 0) > 0 and (tail >= 0 if expected_tail else tail == 0)
    print(f"  {label}: state={r['state']} rounds={r['fields'].get('rounds')} engaged_emitted={emitted} serial_tail={tail} completion_tokens={completion} yielded={r['yielded']} forced_close={r['forced']} t1_raw={r['fields'].get('t1_raw')} suffix_accepted_raw={r['fields'].get('suffix_accepted_raw')}")
    check(f"{label}: engaged, emitted + serial tail == completion_tokens", ok)


def user(text):
    return [{"role": "user", "content": text}]


COUNT = "List the numbers from 1 to 20, one per line."
THINK = "A farmer has 17 sheep and all but 9 run away. How many are left? Explain briefly."

if phase == "plain":
    ns, st = ask(False, user(COUNT)), ask(True, user(COUNT))
    oracle = ask(False, user(COUNT), **SERIAL)
    check("serial oracle: no dmtp rounds", not oracle["fields"].get("rounds"))
    engaged("greedy non-stream", ns)
    engaged("greedy stream", st)
    same("greedy: non-stream == serial (text, reasoning, finish, usage)", ns, oracle)
    same("greedy: stream == serial (text, reasoning, finish, usage)", st, oracle)

    for label, kw in (("thinking natural close, greedy", {}), ("thinking forced budget close, greedy", {"reasoning_budget_tokens": 12})):
        ns, st = ask(False, user(THINK), enable_thinking=True, **kw), ask(True, user(THINK), enable_thinking=True, **kw)
        oracle = ask(False, user(THINK), enable_thinking=True, **kw, **SERIAL)
        check(f"{label}: both phases present", bool(ns["reasoning"]) and bool(ns["text"]), ns["finish"], ns["usage"])
        if kw:
            check(f"{label}: the budget fired", ns["forced"] and st["forced"])
        engaged(f"{label} non-stream", ns)
        engaged(f"{label} stream", st)
        same(f"{label}: non-stream == serial", ns, oracle)
        same(f"{label}: stream == serial", st, oracle)

    sampled = dict(enable_thinking=True, temperature=0, thinking_temperature=0.8, top_p=0.95)
    for stream in (False, True):
        r = ask(stream, user(THINK), **sampled)
        name = "stream" if stream else "non-stream"
        check(f"thinking 0.8 / answer greedy {name}: finished with both phases", r["finish"] in ("stop", "length") and bool(r["reasoning"]) and bool(r["text"]), r["finish"], r["usage"])
        engaged(f"thinking 0.8 / answer greedy {name}", r)

    prefix = " ".join(f"Fact {i}: item number {i} is stored in bin {i * 7 % 13}." for i in range(1, 120))
    qa, qb = f"{prefix}\nWhich bin holds item 5?", f"{prefix}\nWhich bin holds item 9?"
    for stream in (False, True):
        ask(stream, user(qa))
        b = ask(stream, user(qb))
        name = "stream" if stream else "non-stream"
        for l in b["cache"]:
            print("  " + l)
        engaged(f"divergent restore {name}", b)
        oracle = ask(False, user(qb), **SERIAL)
        same(f"divergent restore {name}: warm DMTP turn == serial", b, oracle)

else:
    sampled = dict(enable_thinking=True, temperature=0, thinking_temperature=0.8, top_p=0.95, seed=7)
    runs = [ask(False, user(THINK), **sampled), ask(False, user(THINK), **sampled), ask(True, user(THINK), **sampled)]
    for name, r in zip(("non-stream", "non-stream replay", "stream"), runs):
        check(f"keyed fallback {name}: state keyed, no dmtp rounds, finished", r["state"] == "keyed" and not r["fields"].get("rounds") and r["finish"] in ("stop", "length") and bool(r["text"]), r["state"], r["finish"], r["usage"])
    same("keyed fallback: seeded replay is byte-identical", runs[0], runs[1])
    same("keyed fallback: stream == non-stream", runs[0], runs[2])

print(f"{phase}: failed={fails}")
sys.exit(1 if fails else 0)
PY
    srv_stop "$PID"
    PID=""
done
exit "$rc"
