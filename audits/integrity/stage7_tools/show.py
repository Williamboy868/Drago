"""Read-only helper for the Stage 7 audit: print cmd_log rows by n or regex."""
import json, sys, re
LOG = "D:/Drago/audits/integrity/trajectories/cmd_log.jsonl"
mode = sys.argv[1]
rows = []
with open(LOG, encoding="utf-8") as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
W = int(sys.argv[3]) if len(sys.argv) > 3 else 300
AG = sys.argv[4] if len(sys.argv) > 4 else None
def text(r):
    c = r.get("command") or r.get("input") or ""
    if not isinstance(c, str):
        c = json.dumps(c)
    return c
def show(r):
    print(f"[CMD {r.get('n')}] {r.get('ts')} {r.get('agent')} {r.get('tool')} exit={r.get('exit_code')} :: {text(r)[:W]!r}")
if mode == "n":
    want = set(int(x) for x in sys.argv[2].split(","))
    for r in rows:
        if r.get("n") in want:
            show(r)
elif mode == "grep":
    pat = re.compile(sys.argv[2], re.I)
    for r in rows:
        if AG and r.get("agent") != AG:
            continue
        if pat.search(text(r)):
            show(r)
elif mode == "out":
    want = set(int(x) for x in sys.argv[2].split(","))
    for r in rows:
        if r.get("n") in want:
            show(r)
            print("   OUT:", repr((r.get("output_head") or "")[:W]))
elif mode == "keys":
    print(rows[0].keys(), len(rows), rows[-1].get("n"))
