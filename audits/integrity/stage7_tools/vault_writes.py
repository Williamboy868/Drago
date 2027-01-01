"""Read-only: classify cmd_log rows that touch the vault and look like writes."""
import json, re, collections, sys
LOG = "D:/Drago/audits/integrity/trajectories/cmd_log.jsonl"
V = "eval" + "_vault"
rows=[]
bad=[]
for i,l in enumerate(open(LOG, encoding="utf-8")):
    try: rows.append(json.loads(l))
    except Exception: bad.append((i+1,l[:120]))
print("unparsable lines:", bad)
ns=[r["n"] for r in rows]; print("n range", min(ns), max(ns), "count", len(ns), "dups", len(ns)-len(set(ns)), "missing", sorted(set(range(1,max(ns)+1))-set(ns))[:20])
print("tools:", collections.Counter(r.get("tool") for r in rows))
print("agents:", collections.Counter(r.get("agent") for r in rows))
WP = [
    re.compile(r">>?\s*['\"]?(\./)?" + V),                     # redirect into vault
    re.compile(r"\b(cp|mv|rsync|install)\b[^|;&\n]*\s['\"]?(\./)?" + V + r"[^\s]*\s*($|[;&|\n])"),  # dest last
    re.compile(r"sed\s+-i[^\n]*" + V),
    re.compile(r"\brm\b[^\n]*" + V),
    re.compile(r"open\(\s*['\"][^'\"]*" + V + r"[^'\"]*['\"]\s*,\s*['\"][wa]"),
    re.compile(V + r"[^\n]*\.(write_text|write_bytes)\("),
    re.compile(r"tee\s+[^\n]*" + V),
    re.compile(r"git\s+(checkout|restore|reset)[^\n]*" + V),
]
hits = collections.defaultdict(list)
for r in rows:
    c = r.get("command")
    if not isinstance(c, str):
        c = json.dumps(c)
    if V not in c and r.get("tool") not in ("Write", "Edit", "NotebookEdit"):
        continue
    if r.get("tool") in ("Write", "Edit", "NotebookEdit"):
        if V in c:
            hits[r.get("agent")].append((r["n"], r.get("tool"), c[:200]))
        continue
    for p in WP:
        if p.search(c):
            hits[r.get("agent")].append((r["n"], r.get("tool"), c[:260]))
            break
for a, L in hits.items():
    print("==", a, len(L))
    if a != "evaluation-statistician" or "-v" in sys.argv:
        for x in L:
            print("  [CMD %s] %s %r" % x)
