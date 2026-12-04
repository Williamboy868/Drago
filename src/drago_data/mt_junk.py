"""Stage f: heuristic machine-translation / junk detection for Akan docs. Tag-plus-drop, configurable per rule."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .langid import EN_FUNC, split_sentences, _TOKEN
from .schema import Doc
from .stats import StatsCollector


class MTJunkDetector:
    def __init__(self, cfg: dict[str, Any]):
        self.rules = (cfg or {}).get("rules", {})

    def _act(self, name: str) -> str:
        return self.rules.get(name, {}).get("action", "off")

    def detect(self, doc: Doc) -> list[str]:
        """Return the list of rule names that fire."""
        if doc.lang != "akan" and doc.lang_hint != "akan":
            return []
        hits: list[str] = []
        r = self.rules
        head = f"{doc.identifier} {doc.extra.get('title', '')} {doc.text[:300]}"
        if self._act("uploader_tract") != "off" and re.search(r["uploader_tract"]["pattern"], head):
            hits.append("uploader_tract")
        if self._act("boilerplate_digitisation") != "off" and re.search(r["boilerplate_digitisation"]["pattern"], doc.text):
            hits.append("boilerplate_digitisation")
        pats = r.get("mt_marker_strings", {}).get("patterns", [])
        if self._act("mt_marker_strings") != "off" and any(p in doc.text for p in pats):
            hits.append("mt_marker_strings")
        toks = [t.lower() for t in _TOKEN.findall(doc.text)]
        if self._act("high_english_in_akan_source") != "off" and toks and not doc.code_switched \
                and doc.extra.get("bilingual") is not True:
            share = sum(t in EN_FUNC for t in toks) / len(toks)
            if share > r["high_english_in_akan_source"]["max_en_function_word_share"]:
                hits.append("high_english_in_akan_source")
        if self._act("repeated_sentence_template") != "off":
            rr = r["repeated_sentence_template"]
            sents = split_sentences(doc.text)
            if len(sents) >= rr["min_sentences"]:
                heads = Counter(" ".join(s.lower().split()[:4]) for s in sents)
                if heads.most_common(1)[0][1] / len(sents) > rr["max_template_share"]:
                    hits.append("repeated_sentence_template")
        if self._act("ocr_garbage") != "off":
            rr = r["ocr_garbage"]
            t = doc.text
            odd = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in ".,;:!?'\"()-’‘“”"))
            if t and odd / len(t) > rr["max_symbol_char_share"]:
                hits.append("ocr_garbage")
            else:
                w = t.split()
                if len(w) > 50 and sum(len(x) == 1 for x in w) / len(w) > rr["max_single_char_token_share"]:
                    hits.append("ocr_garbage")
        return hits

    def apply(self, doc: Doc, stats: StatsCollector) -> bool:
        for name in self.detect(doc):
            act = self._act(name)
            doc.add_tag(f"junk:{name}")
            if act == "drop":
                stats.drop(doc, "mt_junk", name)
                return False
        return True
