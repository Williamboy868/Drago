"""Document record and parquet schema. Provenance fields travel with every document end to end."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any

AKAN_LANGS = {"twi", "aka", "fat"}


@dataclass
class Doc:
    text: str
    source: str                      # e.g. "moe_curriculum", "fineweb2_twi", "ia_pd"
    identifier: str = ""             # url or archive.org identifier
    licence: str = "unknown"         # recorded only; never used to drop
    provenance_tag: str = "unknown"  # moe_curriculum, jw_nwt, bible, ia_pd, ia_modern_risk, web, ...
    variety: str = "unknown"         # asante | akuapem | fante | unknown
    year: str = "unknown"            # publication year, or curriculum year for MoE
    domain: str = "unknown"
    lang_hint: str = "en"            # expected language group of the source: "en" | "akan"
    work_id: str = ""                # groups documents of one work (Bible version, MoE section)
    doc_type: str = ""               # learner_material | teacher_manual | ...
    # Filled by the pipeline:
    doc_id: str = ""
    lang: str = ""                   # en | akan | other
    lang_label: str = ""             # raw LID label of the dominant sentences
    lang_score: float = 0.0
    twi_share: float = 0.0           # share of sentences LID-ed as Akan
    en_share: float = 0.0
    code_switched: bool = False
    en_word_share: float = 0.0       # word-level English share of an Akan doc (register.py); stage 2
    register: str = ""               # akan_pure | akan_light_mix | akan_mixed | en_dominant | bilingual_reference | na; stage 2
    split: str = "train"             # train | holdout_staging
    tags: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)  # free metadata (section, orthography, ...)

    def finalize_id(self) -> None:
        if not self.doc_id:
            full = hashlib.sha1(self.text.encode("utf-8")).hexdigest()      # full text: docs differing only in the tail must not collide
            h = hashlib.sha1(f"{self.source}\x00{self.identifier}\x00{len(self.text)}\x00{full}".encode("utf-8"))
            self.doc_id = h.hexdigest()[:20]

    def add_tag(self, tag: str) -> None:
        if tag not in self.tags:
            self.tags.append(tag)

    def to_row(self) -> dict[str, Any]:
        import json
        d = asdict(self)
        d["extra"] = json.dumps(d["extra"], ensure_ascii=False, sort_keys=True)
        d["n_chars"] = len(self.text)
        d["est_tokens"] = estimate_tokens(self.text, self.lang)
        d["text_hash"] = text_hash(self.text)
        return d

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Doc":
        import json
        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in row.items() if k in names}
        if isinstance(kw.get("extra"), str):
            kw["extra"] = json.loads(kw["extra"] or "{}")
        kw["tags"] = list(kw.get("tags") or [])
        return cls(**kw)


def estimate_tokens(text: str, lang: str = "") -> int:
    """Rough token estimate (no tokenizer yet): initial, to calibrate. Akan assumed ~2.5 tok/word, EN ~1.3."""
    words = len(text.split())
    return int(words * (2.5 if lang == "akan" else 1.3))


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def parquet_schema():
    import pyarrow as pa
    return pa.schema([
        ("doc_id", pa.string()), ("text", pa.string()), ("source", pa.string()),
        ("identifier", pa.string()), ("licence", pa.string()), ("provenance_tag", pa.string()),
        ("variety", pa.string()), ("year", pa.string()), ("domain", pa.string()),
        ("lang_hint", pa.string()), ("work_id", pa.string()), ("doc_type", pa.string()),
        ("lang", pa.string()), ("lang_label", pa.string()), ("lang_score", pa.float32()),
        ("twi_share", pa.float32()), ("en_share", pa.float32()), ("code_switched", pa.bool_()),
        ("en_word_share", pa.float32()), ("register", pa.string()),
        ("split", pa.string()), ("tags", pa.list_(pa.string())), ("extra", pa.string()),
        ("n_chars", pa.int64()), ("est_tokens", pa.int64()), ("text_hash", pa.string()),
    ])
