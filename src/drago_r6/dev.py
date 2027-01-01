"""RFC-0006 2.3: the dev-chat generations, the reply language-ID on the Twi prompts, and the dev rule. Used on dev only, never for
acceptance (S4 has its own settings).

Language-ID: the data pipeline's (`drago_data.langid.LangAnnotator`, GlotLID v3, the `lid` block of configs/data/pipeline.yaml). A reply
is English iff the annotator's document language is "en", it is not tagged code-switched and the dominant sentence label is "en"."""
from __future__ import annotations

import hashlib
import os
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from drago_data.langid import GlotLIDBackend, LangAnnotator
from drago_data.schema import Doc
from drago_model.generate import generate_chat

from drago_sft import template as T
from drago_sft.assemble import to_messages
from drago_sft.data.common import file_sha256

ROOT = Path(__file__).resolve().parents[2]
LID_CONFIG = "configs/data/pipeline.yaml"
LID_ENV = "DRAGO_LID_MODEL"
MAX_NEW = 256
SELF_TEST = (("The library opens at nine in the morning. You can borrow three books at a time.", True),
             ("Mepɛ sɛ mekɔ sukuu nnɛ anɔpa. Me maame aka sɛ ɛsɛ sɛ mekɔ ntɛm.", False))


def lid_config() -> dict:
    return yaml.safe_load((ROOT / LID_CONFIG).read_text(encoding="utf-8"))["lid"]


def fetch_lid_model() -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download("cis-lmu/glotlid", "model.bin")


class ReplyLanguage:
    def __init__(self, lid=None, cfg: dict | None = None):
        self.cfg = cfg or lid_config()
        self.settings = {"backend": "glotlid", "config": LID_CONFIG, **{k: self.cfg[k] for k in
                         ("max_sentences", "akan_share_threshold", "en_share_threshold", "code_switch_min_share",
                          "code_switch_mixed_sentence_share")},
                         "english_iff": "lang == en and not code_switched and dominant sentence label == en"}
        if lid is None:
            path = os.environ.get(LID_ENV) or fetch_lid_model()
            lid = GlotLIDBackend(path)
            self.settings["model_sha256"] = file_sha256(path)
        self.annotate = LangAnnotator(self.cfg, lid=lid)

    def classify(self, text: str) -> dict:
        d = self.annotate(Doc(text=text, source="dev_reply"))
        return {"lang": d.lang, "label": d.lang_label, "code_switched": d.code_switched, "en_share": round(d.en_share, 3),
                "twi_share": round(d.twi_share, 3), "english": d.lang == "en" and not d.code_switched and d.lang_label == "en"}

    def self_test(self) -> tuple[bool, str]:
        got = [self.classify(t)["english"] for t, _ in SELF_TEST]
        return got == [w for _, w in SELF_TEST], f"self-test English decisions {got} (expected {[w for _, w in SELF_TEST]})"


def reply_text(out_ids: list[int], stop_id: int | None, tk) -> str:
    ids = out_ids[:-1] if stop_id is not None else out_ids
    return tk.decode([i for i in ids if i >= 512], skip_special_tokens=False)


def chat_dev(model, tk, prompts: list[dict], seed: int, lang: ReplyLanguage, generate=generate_chat) -> tuple[dict, list[dict]]:
    """(summary, rows): the 8.4 chat decoding with B2's per-item seeds; end-of-turn per prompt language and the language of every
    reply to a Twi prompt."""
    rows = []
    for n, p in enumerate(prompts):
        ids = T.render(to_messages(dict(p, tools=[])), tk, add_generation_prompt=True).ids
        out = generate(model, ids[: model.cfg.max_seq_len - MAX_NEW], (seed * 1000 + n) % 2 ** 32, mode="sampled")
        row = {"id": p["id"], "lang": p["lang"], "ended": bool(out.ended), "reply": reply_text(out.ids, out.stop_id, tk)}
        if p["lang"] != "en":
            row["lid"] = lang.classify(row["reply"])
        rows.append(row)
    total = Counter(r["lang"] for r in rows)
    ended = Counter(r["lang"] for r in rows if r["ended"])
    twi = [r for r in rows if r["lang"] != "en"]
    summary = {"n": len(rows), "ended": int(sum(ended.values())), "rate": round(sum(ended.values()) / max(1, len(rows)), 4),
               "by_prompt_lang": {k: {"ended": ended[k], "n": total[k]} for k in sorted(total)},
               "twi_prompts": len(twi), "twi_replies_english": sum(r["lid"]["english"] for r in twi),
               "twi_reply_langs": dict(sorted(Counter(f"{r['lid']['lang']}{'+cs' if r['lid']['code_switched'] else ''}" for r in twi).items())),
               "lid_settings": lang.settings, "replies_sha256": hashlib.sha256("\x1f".join(r["reply"] for r in rows).encode()).hexdigest()}
    return summary, rows


@torch.no_grad()
def mean_end_turn_prob(model, docs: list, device, window: int = 2048, limit: int = 64, autocast_dtype=None) -> float | None:
    """Descriptive: mean p(<|end_turn|>) over the positions of the first `limit` EN validation documents (first window of each)."""
    was = model.training
    model.eval()
    total, n = 0.0, 0
    for tokens, _ in docs[:limit]:
        ids = torch.tensor(tokens[:window], dtype=torch.long, device=device)[None]
        with torch.autocast(device.type, dtype=autocast_dtype or torch.float16, enabled=autocast_dtype is not None):
            h, _, _ = model.hidden(ids)
        logits = F.linear(h[0], model.embed.weight).float()
        total += float(logits.softmax(-1)[:, T.END_TURN].sum())
        n += ids.shape[1]
    model.train(was)
    return total / n if n else None


def select_r6(results: list[dict], need_eot: int = 48, n: int = 50, need_english: int = 23, n_twi: int = 25, max_rise: float = 0.03,
              tie: int = 1) -> dict:
    """RFC-0006 2.3. Eligible: EN and T_clean val rise <= 3%, end-of-turn >= 48/50, >= 23/25 Twi dev replies English, rows 13-16
    byte-identical. Pick: the highest end-of-turn count; a gap of 1 or less is a tie and goes to the lower LR."""
    table = []
    for r in results:
        rise, eot = r.get("val_rise", {}), r.get("end_of_turn") or {}
        eligible = ({"EN", "T_clean"} <= set(rise) and all(rise[k] <= max_rise for k in ("EN", "T_clean"))
                    and eot.get("n") == n and eot.get("ended", 0) >= need_eot
                    and eot.get("twi_prompts") == n_twi and eot.get("twi_replies_english", 0) >= need_english
                    and r.get("reserved_rows_bit_identical") is True)
        table.append({"run": r["run"], "lr": r["lr"], "EN_rise": rise.get("EN"), "T_clean_rise": rise.get("T_clean"),
                      "end_of_turn": eot.get("ended"), "prompts": eot.get("n"), "twi_replies_english": eot.get("twi_replies_english"),
                      "twi_prompts": eot.get("twi_prompts"), "rows_13_16_identical": r.get("reserved_rows_bit_identical"),
                      "eligible": eligible, "final_sha256": r["final_sha256"]})
    ok = [t for t in table if t["eligible"]]
    if not ok:
        return {"table": table, "pick": None, "reason": f"no run has rows 13-16 identical, both val rises <= {max_rise:.0%}, "
                f"end-of-turn >= {need_eot}/{n} and >= {need_english}/{n_twi} English replies to Twi prompts"}
    best = max(t["end_of_turn"] for t in ok)
    pick = min((t for t in ok if best - t["end_of_turn"] <= tie), key=lambda t: t["lr"])
    return {"table": table, "pick": pick, "reason": "highest end-of-turn count among eligible runs; a gap of 1 or less goes to the lower LR"}
