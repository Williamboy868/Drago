"""Dev-split repair and the dev-only Twi no-call top-up for B1a. CPU only; no model code.

Defect repaired: argilla rows carry `id: null`, so every argilla record was `argilla-None`. Strata were then looked up by id, which moved
translated dev records between dev_twi and dev_cs, and every argilla CS item drew the same code-switch frame."""
from __future__ import annotations

import copy
import json

from . import generator as G
from .common import Drop, check_record, stable_hash
from .mt import apply_frame, load_frames
from .pool import DEV_SEED

TOPUP_START = 2_000_000          # B1a dev used the low indices, the assembly's EN refill starts at 1,000,000
TOPUP_LIMIT = 200_000            # generator indices tried before giving up


def stratum_of(rec: dict) -> str:
    """From the record itself, never from an id lookup."""
    return f"dev_{rec['lang']}" if rec["split"] == "dev" else f"{rec['lang']}_{rec['kind']}"


def _broken(rec: dict) -> bool:
    return rec["id"].endswith("-None")


def repair_dev(dev: list[dict], cs_sources: list[dict], frames: list[dict] | None = None) -> tuple[list[dict], dict]:
    """Gives every `...-None` dev record a content-derived id and, for CS, re-draws its frame from that id (the user turn is the English
    source inside the frame, so no translation is involved). Records with a proper id are returned unchanged."""
    frames = frames or load_frames()
    by_id = {f["id"]: f for f in frames}
    out, renamed, reframed = [], 0, 0
    for rec in dev:
        if not _broken(rec):
            out.append(rec)
            continue
        rec = json.loads(json.dumps(rec))
        src = rec["id"][len(rec["lang"]) + 1:] if rec["lang"] != "en" else rec["id"]
        digest = stable_hash("dev-id", json.dumps([rec["lang"], rec["tools"], rec["messages"]], sort_keys=True, ensure_ascii=False))
        new_src = f"{src[: -len('-None')]}-h{digest}"
        if rec["lang"] == "cs":
            old = by_id[rec["meta"]["frame_id"]]
            user = rec["messages"][0]["content"]
            english = next((s["messages"][0]["content"] for s in cs_sources
                            if s["tools"] == rec["tools"] and apply_frame(s["messages"][0]["content"], old) == user), None)
            if english is None:
                raise ValueError(f"no English source found for a CS dev record framed with {old['id']}")
            frame = frames[stable_hash("frame", new_src) % len(frames)]
            rec["messages"][0]["content"] = apply_frame(english, frame)
            rec["meta"]["frame_id"] = frame["id"]
            reframed += 1
        rec["id"] = new_src if rec["lang"] == "en" else f"{rec['lang']}-{new_src}"
        if "en_source_id" in rec["meta"]:
            rec["meta"]["en_source_id"] = new_src
        renamed += 1
        out.append(rec)
    ids = [r["id"] for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate dev ids after the repair")
    return out, {"ids_repaired": renamed, "cs_frames_redrawn": reframed}


def topup_twi_no(n: int, dev_sources: list[dict], count) -> tuple[list[dict], dict]:
    """`n` fresh programmatic no_call requests (dev seed, unused indices), each offered the tool list of an existing dev no_call source.
    No tool is new, so the held-out tool set, and with it every training split, is exactly what it was; tool counts follow the
    existing no_call items. no_call only: a small-talk request cannot be served by any tool, whereas a re-tooled no_fit one might be.
    (no_call is also the half of the `no` class that the translation mostly lost.)"""
    donors = sorted((r for r in dev_sources if r["behaviour"] == "no_call"), key=lambda r: stable_hash("topup-donor", r["id"], r["messages"][0]["content"]))
    if not donors:
        raise RuntimeError("no dev no_call source to take tool lists from")
    seen = {r["messages"][0]["content"] for r in dev_sources}
    out: list[dict] = []
    i = TOPUP_START
    while len(out) < n and i < TOPUP_START + TOPUP_LIMIT:
        rec = G.item(i, DEV_SEED, G.DEV_MIX, "dev")
        i += 1
        if rec["behaviour"] != "no_call" or rec["messages"][0]["content"] in seen:
            continue
        rec["tools"] = copy.deepcopy(donors[len(out) % len(donors)]["tools"])
        try:
            check_record(rec, count)
        except Drop:
            continue
        rec["split"] = "dev"
        seen.add(rec["messages"][0]["content"])
        out.append(rec)
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} of {n} no_call dev sources found in {TOPUP_LIMIT} indices")
    return out, {"n": len(out), "behaviour": "no_call", "indices": [TOPUP_START, i], "seed": DEV_SEED, "donor_tool_lists": len(donors)}
