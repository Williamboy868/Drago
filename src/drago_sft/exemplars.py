"""RFC-0005 section 6: the 3 fixed worked examples of the few-shot baseline, written once. Their tools are disjoint from training and
dev (assembly removes matching training items) and are checked against the hashed set-T identities and the 13-gram blocklists."""
from __future__ import annotations

from .data.common import DEFAULT_SYSTEM


def _spec(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": props, "required": required}}


HIVE = _spec("get_beehive_weight", "Reads the latest weight recorded by the scale under one beehive.",
             {"hive_tag": {"type": "string", "description": "Tag painted on the hive"},
              "include_trend": {"type": "boolean", "description": "Also report the weekly trend"}}, ["hive_tag"])
KILN = _spec("start_pottery_kiln", "Starts a firing programme on the shared pottery kiln.",
             {"programme": {"type": "string", "enum": ["bisque", "glaze"], "description": "Firing programme"},
              "peak_celsius": {"type": "integer", "description": "Highest temperature of the firing"}}, ["programme"])
DRUM = _spec("lend_festival_drum", "Records that a drum from the festival store has been lent to a troupe.",
             {"drum_label": {"type": "string", "description": "Label on the drum"},
              "troupe": {"type": "string", "description": "Name of the borrowing troupe"},
              "return_by": {"type": "string", "format": "date", "description": "Day the drum is due back"}},
             ["drum_label", "troupe", "return_by"])


def _example(rid: str, tools: list, user: str, call: dict, result: dict, reply: str) -> dict:
    return {"id": rid, "kind": "tool", "lang": "en", "behaviour": "call", "system": DEFAULT_SYSTEM, "tools": tools,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "tool_call": call},
                         {"role": "tool", "content": result}, {"role": "assistant", "content": reply}]}


EXEMPLARS = [
    _example("exemplar-1", [HIVE], "How heavy is the hive marked blue seven today?",
             {"name": "get_beehive_weight", "arguments": {"hive_tag": "blue seven"}}, {"weight_kg": 31.5},
             "The hive marked blue seven weighs 31.5 kg."),
    _example("exemplar-2", [KILN, HIVE], "Please fire the kiln on the glaze programme.",
             {"name": "start_pottery_kiln", "arguments": {"programme": "glaze"}}, {"status": "heating"},
             "The kiln is now heating on the glaze programme."),
    _example("exemplar-3", [DRUM], "Lend the drum labelled D-twelve to the Adowa Stars until 2027-03-05.",
             {"name": "lend_festival_drum", "arguments": {"drum_label": "D-twelve", "troupe": "Adowa Stars", "return_by": "2027-03-05"}},
             {"error": "that drum is already on loan"}, "I could not lend it: that drum is already on loan."),
]

EXEMPLAR_TOOLS = [HIVE, KILN, DRUM]
