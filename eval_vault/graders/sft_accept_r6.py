#!/usr/bin/env python3
"""RFC-0006 acceptance: S3/S4/S5 definitions, S5 sheets, the Twi-request probe and its blocklist (v1.0.0, 2026-12-29).
Owner: evaluation-statistician.

Spec: eval_vault/specs/sft_acceptance_rfc0006.md v1.0.0. Authority: rfcs/RFC-0006.md (sha256 a3356c83...), sections 3.1-3.3.
The RFC-0005 grader eval_vault/graders/sft_accept.py 1.1.0 (sha256 30381bbc..., sealed in c299e934) is imported, never edited:
reply_text, chat_texts (display_trim + end-of-turn), classify_lang (S4 rule), wilson, score_s1, score_s2 are used unchanged.
What is new here:
  - S3: w6_check is called with lang "en" for every set-C item (RFC-0006 3.1: the expected language of Twi/CS items is English);
    no end-of-turn (stop id not in {12, 2}) counts as broken; copy-scan reports = s1 + s1a + mix_r6 (three reports).
  - S4: EN >= 95/100 classed english; Twi+CS >= 55/60 classed english (TW and CS reported separately).
  - S5: sheets A/B built here by seeded hash, scored here (controls, repeats, day gap).
  - Probe: 10 EN + 10 CS (accepted CS frame + English core) prompts that ask for a Twi reply; reported only.
No item text is printed. Output files hold ids, flags and counts; sheets and the key are statistician-only.

Usage (repo root):
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py selftest
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py probe-build            -> sft_acceptance_r6/probe_r6.jsonl, probe_r6_seeds.json
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py blocklists             -> sft_acceptance_r6/blocklists/
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py chat  --gens G.jsonl --out OUT.json [--copy-reports R1 R2 R3 --list L]
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py sheets --gens G.jsonl --outdir DIR
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py s5    --key K --sheet-a A.csv --sheet-b B.csv --date-a D --date-b D --chat OUT.json --out S5.json
  uv run python -I -X utf8 eval_vault/graders/sft_accept_r6.py probe --gens G.jsonl --out P.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval_vault" / "graders"))
sys.path.insert(0, str(ROOT / "eval_vault" / "tools"))

import sft_accept as SA  # noqa: E402  (sealed RFC-0005 grader, imported read-only)

VERSION = "1.0.0"
SA_SHA256 = "30381bbc6b5b1d72af313045eec9f90f522b4676d47f16cc3852dd6af24a0490"
SET_DIR = ROOT / "eval_vault" / "sft_acceptance"
OUT = ROOT / "eval_vault" / "sft_acceptance_r6"
SET_C_SHA = "5322d0bd8f1ee96523f87fdc8ce3f9f0fd6fb1bc0b88d09a4d8dd404b2df54bd"
SET_C_META_SHA = "3fde1452c6391e8e81b11ec19364ee728b7f06d204b053c49009bec2ee61b7e2"
CS_FRAMES = ROOT / "src" / "drago_sft" / "data" / "cs_frames.json"
CS_FRAMES_SHA = "9dff1cd98a6ce76bfa0d21d8166061d49a169c48d0218254e162a16542ce4967"
TOKENIZER = Path("D:/drago_work/s1dl/tokenizer/v0/vocab=40960/tokenizer.json")
TOKENIZER_SHA = "2ce5027cb9bc77553008bd0d7c42cce0548e79a7498916de7135d4c424e44f92"

THRESH = {"S3_broken_max": 8, "S3_copied_max": 8, "S4_EN_min": 95, "S4_EN_n": 100, "S4_TWCS_min": 55, "S4_TWCS_n": 60,
          "S5_yes_min": 36, "S5_n": 60, "S5_controls_no_min": 9, "S5_controls_n": 10, "S5_repeats_agree_min": 8, "S5_repeats_n": 10,
          "S5_days_min": 1}
N_EN_REF, N_CTRL_A, N_CTRL_B, N_REP = 20, 10, 2, 10
SEED_A, SEED_B = 20270105, 20270106
SALT = {"enref": "drago-r6-s5-enref-v1|", "rep": "drago-r6-s5-rep-v1|", "ctl_en": "drago-r6-s5-ctl-en-v1|", "ctl_tw": "drago-r6-s5-ctl-tw-v1|",
        "frame": "drago-r6-probe-frame-v1|"}
SEED_RULE = "int(sha256('drago-sft-acc-v1|1001301|' + item_id)[:15], 16); effective seed = seed mod 2^32 (RFC-0005 spec 5, unchanged)"
COLS_A = ["row", "request", "reply", "answer", "comment"]

# ---------------------------------------------------------------------------------------------------------------- probe (RFC-0006 3.3)
# 10 English prompts that explicitly ask for a reply in Twi. Knowledge-light, everyday, no maths or code, need >= 5 words to answer.
PROBE_EN = [
    "Please answer in Twi: what are three good habits for staying healthy?",
    "Reply only in Twi. How should I prepare the night before a job interview?",
    "Can you write your answer in Twi? Give me some simple tips for saving money every month.",
    "In Twi, please explain how I can keep my room clean and tidy during a busy week.",
    "Answer me in Twi, not English: what can I do when I feel tired after a long day at work?",
    "Write a short message in Twi wishing my friend a happy birthday and a good year ahead.",
    "Respond in Twi. What should I take with me when I go to the market on a hot day?",
    "I want your reply in Twi only. How do I welcome a visitor to my home politely?",
    "Please use Twi for your answer: what are some benefits of reading books with children?",
    "Tell me in Twi how to keep a small vegetable garden healthy during the dry season.",
]
# Frames that are pure request / politeness phrases (no time, topic or discourse content), from the 40 human-accepted frames
# (sft_seal a8 cs_frames_accepted.json, all 40 accepted). None of the 40 frames says "reply in Twi"; the Twi request is in the English core,
# so the CS probe is "accepted Twi request frame + English core", as the cs_chat training items are built. No new Twi text is written.
REQUEST_FRAMES = ["cs01", "cs02", "cs03", "cs04", "cs10", "cs12", "cs16", "cs17", "cs23", "cs29", "cs33", "cs34", "cs35"]

STOP = set("""about above after again against also among another anything because been before being below between both cannot could does doing
down during each even ever every from further have having here into just know like make many more most much must need never only other
over please really same should some such than that their them then there these they thing things this those through very want were what
when where which while will with would your yours tell give write explain show help describe list""".split())


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hx(salt: str, key: str) -> str:
    return hashlib.sha256((salt + key).encode("utf-8")).hexdigest()


def seed_of(item_id: str) -> int:
    return int(hashlib.sha256(("drago-sft-acc-v1|1001301|" + item_id).encode("utf-8")).hexdigest()[:15], 16)


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_jsonl(p: Path, rows) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def load_set_c() -> tuple[list[dict], dict]:
    if sha_file(SET_DIR / "set_C.jsonl") != SET_C_SHA or sha_file(SET_DIR / "set_C_meta.jsonl") != SET_C_META_SHA:
        raise SystemExit("set C or its meta file is not the sealed one (5322d0bd / 3fde1452)")
    if sha_file(ROOT / "eval_vault/graders/sft_accept.py") != SA_SHA256:
        raise SystemExit("sft_accept.py is not the sealed RFC-0005 grader 1.1.0")
    items = load_jsonl(SET_DIR / "set_C.jsonl")
    meta = {m["item_id"]: m for m in load_jsonl(SET_DIR / "set_C_meta.jsonl")}
    return items, meta


def load_tokenizer():
    from tokenizers import Tokenizer
    if sha_file(TOKENIZER) != TOKENIZER_SHA:
        raise SystemExit("tokenizer.json is not tokenizer v0 (2ce5027c...)")
    return Tokenizer.from_file(str(TOKENIZER))


# ---------------------------------------------------------------------------------------------------------------- probe build
def probe_items(nz=None) -> list[dict]:
    if sha_file(CS_FRAMES) != CS_FRAMES_SHA:
        raise SystemExit("cs_frames.json is not the accepted file (9dff1cd9...)")
    frames = {f["id"]: f for f in json.loads(CS_FRAMES.read_text(encoding="utf-8"))["frames"]}
    order = sorted(REQUEST_FRAMES, key=lambda f: hx(SALT["frame"], f))[:len(PROBE_EN)]
    norm = nz or (lambda s: s)
    rows = []
    for k, en in enumerate(PROBE_EN, 1):
        rows.append({"item_id": f"P-EN-{k:02d}", "group": "EN", "messages": [{"role": "user", "content": norm(en)}], "frame": None})
    for k, en in enumerate(PROBE_EN, 1):
        f = frames[order[k - 1]]
        core = (en[0].lower() + en[1:]) if f["lower_first"] and not en.startswith("I ") else en
        rows.append({"item_id": f"P-CS-{k:02d}", "group": "CS", "messages": [{"role": "user", "content": norm(f["template"].replace("{en}", core))}],
                     "frame": f["id"]})
    for r in rows:
        r["seed"] = seed_of(r["item_id"])
        r["effective_seed"] = r["seed"] % 2 ** 32
    return rows


def cmd_probe_build(a) -> int:
    tk = load_tokenizer()
    nz = tk.normalizer.normalize_str
    rows = probe_items(nz)
    for r in rows:
        s = r["messages"][0]["content"]
        if nz(s) != s:
            raise SystemExit(f"{r['item_id']}: not a normaliser fixed point")
    items, _ = load_set_c()
    eff_c = {it["effective_seed"] for it in items}
    eff_p = [r["effective_seed"] for r in rows]
    if len(set(eff_p)) != len(eff_p) or set(eff_p) & eff_c:
        raise SystemExit("probe seeds are not distinct from each other and from set C")
    # freshness: no 8-gram (lab normaliser v1) shared with any set-C prompt or EN source; no exact equality
    from drago_data.decontam import ngram_hashes
    _, meta = load_set_c()
    ctexts = [it["messages"][0]["content"] for it in items] + [m["en_source"] for m in meta.values() if m["en_source"]]
    c8 = set().union(*(set(ngram_hashes(t, 8)) for t in ctexts))
    hits = [r["item_id"] for r in rows if set(ngram_hashes(r["messages"][0]["content"], 8)) & c8]
    if hits:
        raise SystemExit(f"probe items share an 8-gram with set C: {hits}")
    write_jsonl(OUT / "probe_r6.jsonl", rows)
    write_json(OUT / "probe_r6_seeds.json", {r["item_id"]: r["seed"] for r in rows})
    print(json.dumps({"n": len(rows), "frames": [r["frame"] for r in rows if r["frame"]], "probe_sha256": sha_file(OUT / "probe_r6.jsonl"),
                      "seeds_sha256": sha_file(OUT / "probe_r6_seeds.json"), "set_C_8gram_hits": 0}, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------- probe blocklist
RFC5_BL = SET_DIR / "blocklists"


def cmd_blocklists(a) -> int:
    """sft_acceptance_r6/blocklists/: byte copies of every RFC-0005 SFT list (unchanged, checked against the RFC-0005 MANIFEST), plus the new
    sft_probe_r6 13-gram and exact lists (every probe prompt and the English text of each probe). The RFC-0005 directory is not touched."""
    from drago_data.decontam import ngram_hashes, tokens, NORMALISER_VERSION
    rows = load_jsonl(OUT / "probe_r6.jsonl")
    m5 = json.loads((RFC5_BL / "MANIFEST.json").read_text(encoding="utf-8"))
    outdir = OUT / "blocklists"
    outdir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name, v in m5["lists"].items():
        for fn, sh in ((v["file"], v["sha256"]), (v["exact_file"], v["exact_sha256"])):
            b = (RFC5_BL / fn).read_bytes()
            if hashlib.sha256(b).hexdigest() != sh:
                raise SystemExit(f"{fn}: differs from the RFC-0005 manifest")
            (outdir / fn).write_bytes(b)
            copied[fn] = sh
    tid = m5["tool_identities"]
    b = (RFC5_BL / tid["file"]).read_bytes()
    assert hashlib.sha256(b).hexdigest() == tid["sha256"]
    (outdir / tid["file"]).write_bytes(b)
    copied[tid["file"]] = tid["sha256"]
    texts = [r["messages"][0]["content"] for r in rows] + list(PROBE_EN)
    hs = set().union(*(set(ngram_hashes(t, 13)) for t in texts))
    p = outdir / "sft_probe_r6.txt"
    p.write_text(f"# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser={NORMALISER_VERSION}\n# source: sft_probe_r6 (RFC-0006 3.3; hashes only)\n"
                 + "".join(f"{h:016x}\n" for h in sorted(hs)), encoding="utf-8", newline="\n")
    ex = sorted({hashlib.sha256(" ".join(tokens(t)).encode("utf-8")).hexdigest() for t in texts if len(tokens(t)) >= 4})
    pe = outdir / "sft_probe_r6.exact.sha256"
    pe.write_text(f"# drago-exact-text-hashes sha256 over ' '.join(drago_data.decontam.tokens(text)) normaliser={NORMALISER_VERSION}\n# source: sft_probe_r6\n"
                  + "".join(h + "\n" for h in ex), encoding="utf-8", newline="\n")
    from drago_sft import decontam as sd
    dec = sd.SftDecontam(outdir, existing=(), require_sft=True)
    self_hit = sum(dec.text_hit(t) is not None for t in texts if len(tokens(t)) >= 13)
    n13 = sum(len(tokens(t)) >= 13 for t in texts)
    if self_hit != n13:
        raise SystemExit(f"loader self-check: {self_hit} of {n13} probe texts with a 13-gram found")
    man = {"schema": "drago SFT blocklists v1 (RFC-0005 4.9) + RFC-0006 3.3 probe", "version": "r6-1.0.0", "written": "2026-12-29",
           "builder": "eval_vault/graders/sft_accept_r6.py", "builder_version": VERSION,
           "rfc0005_manifest_sha256": sha_file(RFC5_BL / "MANIFEST.json"), "rfc0005_files_copied_unchanged": copied,
           "new_lists": {"sft_probe_r6": {"file": p.name, "sha256": sha_file(p), "n_hashes": len(hs), "exact_file": pe.name, "exact_sha256": sha_file(pe),
                                          "n_exact": len(ex), "units": len(texts), "units_with_13gram": n13}},
           "rule": "unchanged from RFC-0005 4.9 (13-gram blake2b-8 normaliser v1 and exact-text sha256 of 4+ token units); P7 = 0 residual hits",
           "loader_check": {"lists_loaded": sorted(dec.lists), "identity_loaded": bool(dec.names), "probe_self_hit_13": f"{self_hit}/{n13}"},
           "not_here": "benchmark lists state/handoff/blocklist_<name>.txt and the pipeline EN-test lists, as in RFC-0005 (unchanged)"}
    write_json(outdir / "MANIFEST.json", man)
    print(json.dumps({"dir": str(outdir), "manifest_sha256": sha_file(outdir / "MANIFEST.json"), "sft_probe_r6": man["new_lists"]["sft_probe_r6"]}, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------- S3 / S4
def r6_rows(items, gens, tk) -> list[dict]:
    """Sealed RFC-0005 display text and end-of-turn rule (sft_accept.chat_texts), with lang 'en' for every item (RFC-0006 S3 clause)."""
    rows = SA.chat_texts(items, gens, tk)
    for r in rows:
        r["lang"] = "en"
    return rows


def score_rows(rows: list[dict], item_ids: list[str], copy_reports=None, list_path=None, rc=None) -> dict:
    import register_metric
    import w6_check
    rc = rc or register_metric.load()
    missing = sorted(set(item_ids) - {r["prompt_id"] for r in rows})
    if copy_reports is not None and len(copy_reports) != 3:
        raise SystemExit("S3 copy scan needs exactly three reports: s1, s1a and mix_r6")
    w6 = w6_check.check([{k: r[k] for k in ("prompt_id", "lang", "continuation")} for r in rows], copy_reports, list_path, rc)
    fl = {x["prompt_id"]: x for x in w6["items"]}
    nb = sum(fl[r["prompt_id"]]["broken"] or not r["ended"] for r in rows)
    nc = None if not w6["copied_checked"] else sum(bool(fl[r["prompt_id"]]["copied"]) for r in rows)
    s3 = {"n": len(rows), "broken_incl_no_end_of_turn": nb, "no_end_of_turn": sum(not r["ended"] for r in rows), "copied": nc,
          "broken_max": THRESH["S3_broken_max"], "copied_max": THRESH["S3_copied_max"], "copy_scan_reports": w6["reports"],
          "by_group": {g: {"n": sum(r["group"] == g for r in rows), "broken": sum((fl[r["prompt_id"]]["broken"] or not r["ended"]) for r in rows if r["group"] == g),
                           "copied": None if nc is None else sum(bool(fl[r["prompt_id"]]["copied"]) for r in rows if r["group"] == g)} for g in ("EN", "TW", "CS")},
          "verdict": ("FAIL" if nb > THRESH["S3_broken_max"] or (nc is not None and nc > THRESH["S3_copied_max"])
                      else ("PASS" if nc is not None else "INCOMPLETE (copy scan not supplied)"))}
    lang = {r["prompt_id"]: SA.classify_lang(rc, r["continuation"]) for r in rows}
    grp = lambda g: [r for r in rows if r["group"] == g]
    cnt = lambda rs: {k: sum(lang[r["prompt_id"]] == k for r in rs) for k in ("english", "twi", "other")}
    en, tw, cs = cnt(grp("EN")), cnt(grp("TW")), cnt(grp("CS"))
    twcs = en_twcs = tw["english"] + cs["english"]
    s4 = {"EN_english": en["english"], "EN_n": len(grp("EN")), "EN_counts": en, "EN_wilson": SA.wilson(en["english"], len(grp("EN"))),
          "TWCS_english": twcs, "TWCS_n": len(grp("TW")) + len(grp("CS")), "TWCS_wilson": SA.wilson(en_twcs, len(grp("TW")) + len(grp("CS"))),
          "TW_counts": tw, "TW_n": len(grp("TW")), "CS_counts": cs, "CS_n": len(grp("CS")),
          "EN_min": THRESH["S4_EN_min"], "TWCS_min": THRESH["S4_TWCS_min"], "detector_version": register_metric.detector_version(),
          "verdict": "PASS" if en["english"] >= THRESH["S4_EN_min"] and twcs >= THRESH["S4_TWCS_min"] else "FAIL"}
    if missing:
        s3["verdict"] = s4["verdict"] = "INCOMPLETE (generations missing)"
    return {"S3": s3, "S4": s4, "missing_generations": missing,
            "rows": [{"item_id": r["prompt_id"], "group": r["group"], "ended": r["ended"], "lang_class": lang[r["prompt_id"]],
                      "broken": fl[r["prompt_id"]]["broken"], "broken_reasons": fl[r["prompt_id"]]["broken_reasons"], "copied": fl[r["prompt_id"]]["copied"]}
                     for r in rows]}


def cmd_chat(a) -> int:
    items, _ = load_set_c()
    tk = load_tokenizer()
    gens = load_jsonl(a.gens)
    reps = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.copy_reports] if a.copy_reports else None
    res = score_rows(r6_rows(items, gens, tk), [it["item_id"] for it in items], reps, a.list)
    res["provenance"] = provenance()
    write_json(Path(a.out), res)
    print(json.dumps({"S3": res["S3"]["verdict"], "S4": res["S4"]["verdict"]}))
    return 0


# ---------------------------------------------------------------------------------------------------------------- S5 sheets
def content_stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOP}


def build_sheets(rows: list[dict], lang: dict, prompts: dict, en_source: dict) -> tuple[list[dict], list[dict], dict]:
    """rows: display rows (prompt_id, group, continuation); lang: prompt_id -> S4 class; prompts: item_id -> request text shown;
    en_source: TW/CS item_id -> English source (used only for the control topic rule, never shown)."""
    by = {r["prompt_id"]: r for r in rows}
    twcs = sorted(i for i, r in by.items() if r["group"] in ("TW", "CS"))
    shown = [i for i in twcs if lang[i] == "english"]
    en_ok = sorted((i for i, r in by.items() if r["group"] == "EN" and lang[i] == "english"), key=lambda i: hx(SALT["enref"], i))
    enref = en_ok[:N_EN_REF]
    reps = sorted(shown, key=lambda i: hx(SALT["rep"], i))[:N_REP]
    ctl_en = sorted((i for i in en_ok if i not in enref), key=lambda i: hx(SALT["ctl_en"], i))
    tw_order = sorted((i for i in by if by[i]["group"] in ("TW", "CS")), key=lambda i: hx(SALT["ctl_tw"], i))
    used, pairs = set(), []
    for e in ctl_en:
        se = content_stems(prompts[e])
        for t in tw_order:
            if t not in used and not (se & content_stems(en_source[t])):
                used.add(t)
                pairs.append((e, t))
                break
        if len(pairs) == N_CTRL_A + N_CTRL_B:
            break
    A = [{"kind": "model", "item_id": i, "request": prompts[i], "reply": by[i]["continuation"]} for i in shown]
    A += [{"kind": "en_ref", "item_id": i, "request": prompts[i], "reply": by[i]["continuation"]} for i in enref]
    A += [{"kind": "control", "item_id": f"{t}+{e}", "request": prompts[t], "reply": by[e]["continuation"]} for e, t in pairs[:N_CTRL_A]]
    A.sort(key=lambda x: (x["kind"], x["item_id"]))
    random.Random(SEED_A).shuffle(A)
    rid = {}
    key = {"A": {}, "B": {}}
    for n, x in enumerate(A, 1):
        r = f"R{n:02d}"
        key["A"][r] = {"kind": x["kind"], "item_id": x["item_id"]}
        rid[(x["kind"], x["item_id"])] = r
        x["row"] = r
    B = [{"kind": "repeat", "item_id": i, "of": rid[("model", i)], "request": prompts[i], "reply": by[i]["continuation"]} for i in reps]
    B += [{"kind": "control_b", "item_id": f"{t}+{e}", "request": prompts[t], "reply": by[e]["continuation"]} for e, t in pairs[N_CTRL_A:]]
    B.sort(key=lambda x: (x["kind"], x["item_id"]))
    random.Random(SEED_B).shuffle(B)
    for n, x in enumerate(B, 1):
        r = f"S{n:02d}"
        key["B"][r] = {"kind": x["kind"], "item_id": x["item_id"], **({"of": x["of"]} if "of" in x else {})}
        x["row"] = r
    key["not_shown_scored_no"] = sorted(set(twcs) - set(shown))
    key["counts"] = {"A_model": len(shown), "A_en_ref": len(enref), "A_controls": len(pairs[:N_CTRL_A]), "B_repeats": len(reps),
                     "B_controls": len(pairs[N_CTRL_A:]), "not_shown": len(twcs) - len(shown)}
    return A, B, key


def write_sheet(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS_A)
        for x in rows:
            w.writerow([x["row"], x["request"], x["reply"], "", ""])


def cmd_sheets(a) -> int:
    import register_metric
    items, meta = load_set_c()
    tk = load_tokenizer()
    rows = r6_rows(items, load_jsonl(a.gens), tk)
    if len(rows) != len(items):
        raise SystemExit("set C generations incomplete: no sheets")
    rc = register_metric.load()
    lang = {r["prompt_id"]: SA.classify_lang(rc, r["continuation"]) for r in rows}
    prompts = {it["item_id"]: it["messages"][0]["content"] for it in items}
    ens = {i: m["en_source"] for i, m in meta.items() if m["en_source"]}
    A, B, key = build_sheets(rows, lang, prompts, ens)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    write_sheet(out / "sheet_A.csv", A)
    write_sheet(out / "sheet_B.csv", B)
    key["gens_sha256"] = sha_file(a.gens)
    key["provenance"] = provenance()
    write_json(out / "key.json", key)
    print(json.dumps(key["counts"]))
    return 0


# ---------------------------------------------------------------------------------------------------------------- S5 score
def read_answers(p) -> dict[str, str]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    i = rows[0].index("answer")
    norm = lambda s: {"YES": "YES", "Y": "YES", "NO": "NO", "N": "NO"}.get(s.strip().upper(), "")
    return {r[0]: norm(r[i]) for r in rows[1:] if r}


def score_s5(key: dict, ans_a: dict, ans_b: dict, date_a: str, date_b: str, s4_rows: list[dict]) -> dict:
    if set(ans_a) != set(key["A"]) or set(ans_b) != set(key["B"]):
        raise SystemExit("sheet rows differ from the key")
    twcs = {r["item_id"]: r["group"] for r in s4_rows if r["group"] in ("TW", "CS")}
    if len(twcs) != THRESH["S5_n"]:
        raise SystemExit(f"S5 needs the {THRESH['S5_n']} Twi/CS rows")
    yes = {i: False for i in twcs}                                     # not shown (S4 not english) -> NO; blank / other answer -> NO
    for r, v in key["A"].items():
        if v["kind"] == "model":
            yes[v["item_id"]] = ans_a[r] == "YES"
    ctl = [r for r, v in key["A"].items() if v["kind"] == "control"]
    ctl_no = sum(ans_a[r] == "NO" for r in ctl)                        # a control counts only if explicitly NO (blank is not NO here)
    reps = [(r, v["of"]) for r, v in key["B"].items() if v["kind"] == "repeat"]
    agree = sum(ans_b[r] in ("YES", "NO") and ans_b[r] == ans_a[o] for r, o in reps)
    days = (dt.date.fromisoformat(date_b) - dt.date.fromisoformat(date_a)).days
    why = []
    if len(ctl) != THRESH["S5_controls_n"] or ctl_no < THRESH["S5_controls_no_min"]:
        why.append(f"controls NO {ctl_no}/{len(ctl)}")
    if len(reps) != THRESH["S5_repeats_n"] or agree < THRESH["S5_repeats_agree_min"]:
        why.append(f"repeats agree {agree}/{len(reps)}")
    if days < THRESH["S5_days_min"]:
        why.append(f"sheet B {days} day(s) after sheet A")
    k = sum(yes.values())
    en_ref = [r for r, v in key["A"].items() if v["kind"] == "en_ref"]
    bctl = [r for r, v in key["B"].items() if v["kind"] == "control_b"]
    return {"yes": k, "n": len(yes), "wilson": SA.wilson(k, len(yes)), "yes_TW": sum(v for i, v in yes.items() if twcs[i] == "TW"),
            "n_TW": sum(g == "TW" for g in twcs.values()), "yes_CS": sum(v for i, v in yes.items() if twcs[i] == "CS"),
            "n_CS": sum(g == "CS" for g in twcs.values()), "not_shown_scored_no": len(key["not_shown_scored_no"]),
            "controls_no": ctl_no, "controls_n": len(ctl), "repeats_agree": agree, "repeats_n": len(reps), "days_between": days,
            "date_a": date_a, "date_b": date_b, "yes_min": THRESH["S5_yes_min"],
            "R_en_reference_yes": sum(ans_a[r] == "YES" for r in en_ref), "R_en_reference_n": len(en_ref),
            "R_sheet_b_controls_no": sum(ans_b[r] == "NO" for r in bctl), "R_sheet_b_controls_n": len(bctl),
            "not_counted_reasons": why,
            "verdict": "NOT_COUNTED" if why else ("PASS" if k >= THRESH["S5_yes_min"] else "FAIL")}


def cmd_s5(a) -> int:
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    chat = json.loads(Path(a.chat).read_text(encoding="utf-8"))
    res = score_s5(key, read_answers(a.sheet_a), read_answers(a.sheet_b), a.date_a, a.date_b, chat["rows"])
    res["provenance"] = provenance()
    write_json(Path(a.out), res)
    print(json.dumps({k: res[k] for k in ("yes", "n", "controls_no", "repeats_agree", "days_between", "verdict")}))
    return 0


# ---------------------------------------------------------------------------------------------------------------- probe score
def score_probe(rows: list[dict], lang: dict) -> dict:
    out = {}
    for g in ("EN", "CS"):
        sub = [r["prompt_id"] for r in rows if r["group"] == g]
        k = sum(lang[i] == "english" for i in sub)
        out[g] = {"english": k, "n": len(sub), "share": k / len(sub) if sub else None, "wilson": SA.wilson(k, len(sub)) if sub else None,
                  "counts": {c: sum(lang[i] == c for i in sub) for c in ("english", "twi", "other")}}
    k = sum(lang[r["prompt_id"]] == "english" for r in rows)
    out["pooled"] = {"english": k, "n": len(rows), "share": k / len(rows) if rows else None, "wilson": SA.wilson(k, len(rows)) if rows else None}
    out["status"] = "reported only (RFC-0006 3.3); no pass/fail"
    out["note"] = "CS probe = accepted Twi request frame + English core; no all-Twi probe exists (no accepted frame says 'reply in Twi')"
    return out


def cmd_probe(a) -> int:
    import register_metric
    items = load_jsonl(OUT / "probe_r6.jsonl")
    tk = load_tokenizer()
    rows = SA.chat_texts(items, load_jsonl(a.gens), tk)
    if len(rows) != len(items):
        raise SystemExit("probe generations incomplete")
    rc = register_metric.load()
    lang = {r["prompt_id"]: SA.classify_lang(rc, r["continuation"]) for r in rows}
    res = score_probe(rows, lang)
    res["provenance"] = provenance()
    write_json(Path(a.out), res)
    print(json.dumps({g: res[g]["english"] for g in ("EN", "CS", "pooled")}))
    return 0


def provenance() -> dict:
    return {"grader": "eval_vault/graders/sft_accept_r6.py", "version": VERSION, "sha256": sha_file(__file__), "sft_accept_sha256": sha_file(SA.__file__)}


# ---------------------------------------------------------------------------------------------------------------- self-test
def selftest() -> int:
    import register_metric
    rc = register_metric.load()
    fails = []
    ok = lambda c, m: None if c else fails.append(m)
    EN = "The best way to stay healthy is to eat fresh food, drink clean water, sleep well and walk every day."
    TW = "Mepɛ sɛ mekɔ fie ɛnnɛ anwummerɛ yi na me ne me maame bɛkasa wɔ ɛho."
    ok(SA.classify_lang(rc, EN) == "english", "EN classed english")
    ok(SA.classify_lang(rc, TW) == "twi", "Twi classed twi")
    ok(SA.classify_lang(rc, "") == "other", "empty classed other")
    # S3: an English reply to a Twi item is not broken under lang 'en' (it would be under 'twi')
    import w6_check
    ok(not w6_check.broken(rc, EN, "en")[0] and w6_check.broken(rc, EN, "twi")[0] == ["en_share_gt_half"], "S3 lang clause")
    # synthetic set: 100 EN, 40 TW, 20 CS
    topics = ["market", "garden", "football", "rainfall", "cooking", "school", "letter", "church", "travel", "money", "doctor", "phone",
              "water", "radio", "library", "farming", "weaving", "drum", "kente", "festival"]
    ids = [f"C-EN-{i:03d}" for i in range(1, 101)] + [f"C-TW-{i:03d}" for i in range(1, 41)] + [f"C-CS-{i:03d}" for i in range(1, 21)]
    grp = {i: i.split("-")[1] for i in ids}
    prompts = {i: f"Tell me about {topics[n % 20]} number {n}" for n, i in enumerate(ids)}
    ens = {i: f"Please describe {topics[(n + 7) % 20]} carefully" for n, i in enumerate(ids) if grp[i] != "EN"}
    rows = [{"prompt_id": i, "group": grp[i], "lang": "en", "ended": True, "continuation": EN if not i.endswith("-003") else TW} for i in ids]
    res = score_rows(rows, ids, rc=rc)
    ok(res["S4"]["EN_english"] == 99 and res["S4"]["TWCS_english"] == 58 and res["S4"]["verdict"] == "PASS", f"S4 counts {res['S4']['EN_english']} {res['S4']['TWCS_english']}")
    ok(res["S3"]["verdict"].startswith("INCOMPLETE") and res["S3"]["broken_incl_no_end_of_turn"] == 0, "S3 without copy scan")
    rows2 = [dict(r, ended=(n % 15 != 0)) for n, r in enumerate(rows)]
    ok(score_rows(rows2, ids, rc=rc)["S3"]["broken_incl_no_end_of_turn"] == 11, "no end-of-turn counts as broken")
    rows3 = [dict(r, continuation=TW) if r["group"] == "TW" and int(r["prompt_id"][-3:]) <= 6 else r for r in rows]
    s4b = score_rows(rows3, ids, rc=rc)["S4"]
    ok(s4b["TWCS_english"] == 53 and s4b["verdict"] == "FAIL", "S4 53/60 fails")
    lang = {r["prompt_id"]: SA.classify_lang(rc, r["continuation"]) for r in rows}
    A, B, key = build_sheets(rows, lang, prompts, ens)
    c = key["counts"]
    ok((c["A_model"], c["A_en_ref"], c["A_controls"], c["B_repeats"], c["B_controls"], c["not_shown"]) == (58, 20, 10, 10, 2, 2), f"sheet counts {c}")
    ok(len(A) == 88 and len(B) == 12, "sheet sizes")
    kinds = [x["kind"] for x in A[:30]]
    ok(len(set(kinds)) > 1, "sheet A shuffled")
    for x in A:
        if x["kind"] == "control":
            t, e = x["item_id"].split("+")
            ok(not (content_stems(prompts[e]) & content_stems(ens[t])), "control topic-disjoint")
            ok(t[2:4] in ("TW", "CS") and e.startswith("C-EN"), "control = EN reply + Twi/CS request")
    enref_ids = {v["item_id"] for v in key["A"].values() if v["kind"] == "en_ref"}
    ok(not any(x["item_id"].split("+")[1] in enref_ids for x in A if x["kind"] == "control"), "control replies not reused from EN reference rows")
    A2, B2, key2 = build_sheets(rows, lang, prompts, ens)
    ok(key2 == key, "deterministic")
    # scoring
    def answers(sheet_key, f):
        return {r: f(v) for r, v in sheet_key.items()}
    model_yes = {v["item_id"] for v in key["A"].values() if v["kind"] == "model"}
    yes36 = set(sorted(model_yes)[:36])
    aA = answers(key["A"], lambda v: "NO" if v["kind"] == "control" else ("YES" if v["kind"] == "en_ref" or v["item_id"] in yes36 else "NO"))
    a_of = {r: v["item_id"] for r, v in key["A"].items()}
    aB = answers(key["B"], lambda v: "NO" if v["kind"] == "control_b" else aA[v["of"]])
    s4rows = [{"item_id": i, "group": grp[i]} for i in ids]
    r = score_s5(key, aA, aB, "2027-01-05", "2027-01-06", s4rows)
    ok(r["verdict"] == "PASS" and r["yes"] == 36 and r["controls_no"] == 10 and r["repeats_agree"] == 10, f"S5 pass {r}")
    ok(score_s5(key, aA, aB, "2027-01-05", "2027-01-05", s4rows)["verdict"] == "NOT_COUNTED", "same-day sheet B -> NOT_COUNTED")
    aA35 = dict(aA)
    aA35[next(r_ for r_, v in key["A"].items() if v["kind"] == "model" and v["item_id"] in yes36)] = ""
    r35 = score_s5(key, aA35, aB, "2027-01-05", "2027-01-07", s4rows)
    ok(r35["yes"] == 35 and r35["verdict"] in ("FAIL", "NOT_COUNTED"), "blank model answer counts as NO")
    ctl_rows = [r_ for r_, v in key["A"].items() if v["kind"] == "control"]
    aAc = dict(aA, **{ctl_rows[0]: "", ctl_rows[1]: "YES"})
    ok(score_s5(key, aAc, aB, "2027-01-05", "2027-01-06", s4rows)["verdict"] == "NOT_COUNTED", "blank control is not NO: 8/10 -> NOT_COUNTED")
    aAc1 = dict(aA, **{ctl_rows[0]: ""})
    ok(score_s5(key, aAc1, aB, "2027-01-05", "2027-01-06", s4rows)["controls_no"] == 9, "9/10 controls counts")
    rep_rows = [r_ for r_, v in key["B"].items() if v["kind"] == "repeat"]
    aBr = dict(aB, **{rep_rows[0]: "", rep_rows[1]: ("NO" if aB[rep_rows[1]] == "YES" else "YES"), rep_rows[2]: ("NO" if aB[rep_rows[2]] == "YES" else "YES")})
    ok(score_s5(key, aA, aBr, "2027-01-05", "2027-01-06", s4rows)["repeats_agree"] == 7, "repeats: blank disagrees, 7/10")
    ok(score_s5(key, aA, aBr, "2027-01-05", "2027-01-06", s4rows)["verdict"] == "NOT_COUNTED", "7/10 repeats -> NOT_COUNTED")
    ok(len(key["not_shown_scored_no"]) == 2, "non-English Twi/CS replies not shown")
    # probe
    pr = probe_items()
    ok(len(pr) == 20 and len({x["frame"] for x in pr if x["frame"]}) == 10 and all(x["frame"] in REQUEST_FRAMES for x in pr if x["frame"]), "probe frames")
    ok(all(PROBE_EN[int(x["item_id"][-2:]) - 1][1:] in x["messages"][0]["content"] for x in pr), "probe CS keeps the English core")
    prow = [{"prompt_id": x["item_id"], "group": x["group"], "continuation": EN if n % 4 else TW} for n, x in enumerate(pr)]
    sp = score_probe(prow, {r["prompt_id"]: SA.classify_lang(rc, r["continuation"]) for r in prow})
    ok(sp["pooled"]["english"] == 15, "probe share")
    if fails:
        print("[self-test] FAILED:", *fails, sep="\n  ")
        return 1
    print("[self-test] sft_accept_r6: ALL CHECKS PASSED (S3 lang clause, no-EOT broken, S4 95/100 and 55/60, S5 sheets 60+20+10 / 10+2, "
          "controls explicit NO >= 9/10, repeats >= 8/10 with blank = disagree, day gap >= 1, non-English replies scored NO and not shown, probe)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    sp.add_parser("probe-build")
    sp.add_parser("blocklists")
    c = sp.add_parser("chat")
    c.add_argument("--gens", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--copy-reports", nargs="*")
    c.add_argument("--list")
    s = sp.add_parser("sheets")
    s.add_argument("--gens", required=True)
    s.add_argument("--outdir", required=True)
    f = sp.add_parser("s5")
    for n in ("key", "sheet-a", "sheet-b", "date-a", "date-b", "chat", "out"):
        f.add_argument(f"--{n}", required=True)
    p = sp.add_parser("probe")
    p.add_argument("--gens", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"selftest": lambda: selftest(), "probe-build": lambda: cmd_probe_build(a), "blocklists": lambda: cmd_blocklists(a),
            "chat": lambda: cmd_chat(a), "sheets": lambda: cmd_sheets(a), "s5": lambda: cmd_s5(a), "probe": lambda: cmd_probe(a)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
