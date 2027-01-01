"""Scan the manuscript and write pending_macros.tex, MACROS_NEEDED.md and CITES_USED.md.

Run: uv run python paper/manuscript/gen_lists.py
"""
import re
from pathlib import Path

man = Path(__file__).resolve().parent
root = man.parent
texs = sorted(p for p in man.rglob("*.tex") if p.name != "pending_macros.tex")
text = "\n".join(p.read_text(encoding="utf-8") for p in texs)
card = (man / "MODEL_CARD.md").read_text(encoding="utf-8")
have = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (root / "metrics.tex").read_text(encoding="utf-8")))

pat = r"((?:Metrics|Compute|Summary)[A-Z][A-Za-z]+)"
used = sorted(set(re.findall(r"\\" + pat, text)) | set(re.findall(r"\b" + pat, card)))
missing = [m for m in used if m not in have]

# macro -> (suggested canonical key, meaning)
pending = {}


def camel(key):
    return "".join(w.capitalize() for w in key.split("_"))


for k, t in [
    ("layers", "number of transformer layers"), ("model_dim", "model width"), ("query_heads", "attention query heads"),
    ("kv_heads", "attention key-value heads"), ("ffn_dim", "SwiGLU hidden width"), ("vocab_size", "tokenizer vocabulary size"),
    ("context_len", "context length in tokens"), ("special_ids", "reserved special token ids"),
    ("bytes_per_token_en", "tokenizer bytes per token, English"), ("bytes_per_token_akan", "tokenizer bytes per token, Akan"),
    ("weight_decay", "AdamW weight decay"), ("grad_clip", "gradient clipping norm"),
    ("batch_tokens", "tokens per optimiser step in the main run"),
    ("seed", "training seed (the exporter adds a thousands comma to integers)"),
    ("safety_net_params_million", "parameters of the comparison model, millions"),
    ("decontam_ngram", "n of the decontamination and copy-check n-grams"),
    ("broken_min_words", "W6 broken rule: minimum words"),
    ("broken_distinct_pct", "W6 broken rule: minimum distinct 4-gram percent"),
    ("broken_english_pct", "W6 broken rule: maximum English percent under the Twi tag"),
    ("temperature", "registered sampling temperature"), ("top_p", "registered top-p"),
    ("max_new_tokens", "registered maximum new tokens")]:
    pending["SummaryDesign" + camel(k)] = ("summary.design." + k, t)
for k, t in [("low", "lowest"), ("mid", "middle"), ("high", "highest")]:
    pending["SummaryLrPeakMicro" + camel(k)] = (
        "summary.lr.peak_micro." + k,
        f"{t} peak learning rate of the 138M check, in millionths (integer); low is the chosen main-run rate")
for k, t in [("akan_epoch_cap", "epoch cap for gold Akan strata"), ("religious_epoch_cap", "epoch cap for religious strata"),
             ("religious_cap_pct", "cap on religious text, percent of Akan tokens")]:
    pending["SummaryData" + camel(k)] = ("summary.data." + k, t)
for lang in ("English", "Akan"):
    for m in missing:
        if m.startswith("SummaryData" + lang) and m not in pending:
            words = re.findall(r"[A-Z][a-z]*", m[len("SummaryData" + lang):])
            pending[m] = (f"summary.data.{lang.lower()}_{'_'.join(w.lower() for w in words)}",
                          f"{lang} training pool before repetition, millions of tokens: {' '.join(words)}")
pending.update({
    "SummaryComputeInstructionTuningGpuHours": ("summary.compute.instruction_tuning_gpu_hours",
                                                "GPU-hours of instruction-tuning experiments not reported in the paper"),
    "SummaryComputeProjectTotalGpuHours": ("summary.compute.project_total_gpu_hours",
                                           "total project GPU-hours, including the instruction-tuning hours"),
    "SummaryAuditFlaggedTestItems": ("summary.audit.flagged_test_items", "test items flagged by the shorter/masked n-gram scans"),
    "SummaryAuditSkippedDocs": ("summary.audit.skipped_docs",
                                "training documents skipped after those scans (confirm which skip list the main run used)"),
    "SummaryAuditBlimpShortPairs": ("summary.audit.blimp_short_pairs", "BLiMP pairs too short for the decontamination n-gram"),
    "SummaryDiagDecayRateRatio": ("summary.diag.decay_rate_ratio", "decay-phase over stable-phase rate, decay-heavy strata"),
    "SummaryDiagAkanEpochsLow": ("summary.diag.akan_epochs_low", "low end of Akan pool reads"),
    "SummaryDiagAkanEpochsHigh": ("summary.diag.akan_epochs_high", "high end of Akan pool reads"),
})
for m in missing:
    if m.startswith("SummaryPrisma"):
        track, field = re.findall(r"[A-Z][a-z]*", m[len("SummaryPrisma"):])
        pending[m] = (f"summary.prisma.{track.lower()}.{field.lower()}",
                      f"PRISMA {field.lower()} count, {track.lower()} track")

for m in missing:
    # groups already in the signed results file; they appear once metrics.tex is regenerated
    if m.startswith(("MetricsBench", "ComputeBenchmarks")):
        words = " ".join(re.findall(r"[A-Z][a-z]*", m)[1:]).lower()
        pending[m] = ("(already canonical; regenerate metrics.tex)", f"downstream benchmark: {words}")
undefined = [m for m in missing if m not in pending]
lines = ["% AUTO-GENERATED by gen_lists.py. Visible placeholders for numbers NOT yet in results_canonical.json.",
         "% \\providecommand never overrides metrics.tex."]
lines += [f"\\providecommand{{\\{m}}}{{\\todo{{{m}}}}}" for m in missing]
(man / "pending_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

groups = [("MetricsWone", "W1 portability"), ("MetricsWtwo", "W2 English"),
          ("MetricsWthreeFanteFull", "full Fante test block (not tested)"), ("MetricsWthreeTwi", "W3 Twi-clean"),
          ("MetricsWfour", "W4 native rating"), ("MetricsWfiveConditions", "W5 per condition (prompt set, tag)"),
          ("MetricsWfive", "W5 register control"), ("MetricsWsix", "W6 broken/copied"),
          ("MetricsDiagDecay", "decay diagnosis, decay start to end"), ("MetricsDiagStable", "decay diagnosis, late stable phase"),
          ("MetricsDiagDrawn", "decay diagnosis, drawn training pieces"), ("MetricsDiagSummary", "decay diagnosis summary"),
          ("MetricsTrainSessions", "training session"), ("MetricsTrainRun", "main training run"),
          ("MetricsContam", "contamination check"), ("MetricsLronethreeeight", "138M learning-rate check"),
          ("MetricsNfoneonezeroone", "48M comparison model"), ("MetricsHeldoutTest", "held-out test"),
          ("MetricsMixByPhase", "planned Akan mix by phase"), ("MetricsVal", "validation loss curve"), ("Compute", "compute")]


def describe(m):
    for prefix, label in groups:
        if m.startswith(prefix):
            rest = m[len(prefix):]
            for a, b in [("Donethreeeight", " 138mModel "), ("Nfoneonezeroone", " 48mModel "), ("Fzeroeight", " atDecayStart "),
                         ("Fonezero", " final ")]:
                rest = rest.replace(a, b)
            rest = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", rest)
            return f"{label}: {' '.join(rest.split()).lower() or 'value'}"
    return m


present = [m for m in used if m in have]
out = ["# Macros used by the manuscript and model card", "",
       "Generated by `gen_lists.py`. `Metrics*` and `Compute*` names are exactly those in `paper/metrics.tex`, built with",
       "`uv run python scripts/export_metrics_tex.py --precision 4` from the final signed `results_canonical.json`.",
       "Digits are spelled as lowercase words (`w1` -> `Wone`, `d138` -> `Donethreeeight`, `nf1101` -> `Nfoneonezeroone`,",
       "milestone `f08` -> `Fzeroeight`). Display rounding is done in LaTeX (`preamble_macros.tex`).", "",
       f"Total: {len(used)} (present in metrics.tex: {len(present)}; pending: {len(missing)}).", "",
       "## Pending (not in paper/metrics.tex; render as red TODO)", "",
       "`MetricsBench*` and `ComputeBenchmarks*` are already in the canonical file and only need the exporter re-run.", "",
       "Add under a top-level `summary` object in the canonical file, each with a signed source (config, RFC or ledger).",
       "Keys contain no digits, so each capitalises to exactly the macro name. The exporter adds a comma to integers above",
       "999, and `--precision 4` rounds small decimals (this is why the learning rates are requested in millionths).", "",
       "| Macro | Suggested key | Meaning |", "|---|---|---|"]
out += [f"| `\\{m}` | `{pending.get(m, ('', ''))[0]}` | {pending.get(m, ('', 'UNDEFINED'))[1]} |" for m in missing]
out += ["", "## Present in metrics.tex", "", "| Macro | Meaning |", "|---|---|"]
out += [f"| `\\{m}` | {describe(m)} |" for m in present]
(man / "MACROS_NEEDED.md").write_text("\n".join(out) + "\n", encoding="utf-8")

bib = {}
for f in (root.parent / "literature").glob("verified_refs.bib"):
    for k in re.findall(r"@\w+\{\s*([A-Za-z0-9_\-:]+)\s*,", f.read_text(encoding="utf-8")):
        bib.setdefault(k, []).append(f.name)
cites = sorted({k.strip() for g in re.findall(r"\\cite[pt]?\{([^}]*)\}", text) for k in g.split(",")})
bad = [k for k in cites if k not in bib]
c = ["# Citation keys used (checked against literature/verified_refs.bib)", "",
     f"Total: {len(cites)}. Missing from verified_refs.bib: {len(bad)}.", "", "| Key | Bib file |", "|---|---|"]
c += [f"| `{k}` | {', '.join(bib.get(k, ['MISSING']))} |" for k in cites]
c += ["", "## Named in the text and not cited", "",
      "An entry must be verified into verified_refs.bib before any of these is cited:", "",
      "- AdamW, rotary position embeddings, nucleus sampling, Min-K%++, FLORES-200",
      "- Dataset pages for Twi Wikipedia, GhanaNLP, GlotStoryBook and the MoE curriculum",
      "", "Note: `da_yu2026afrique` and `dx_yu2026afriquellm` are the same work; only the first is used."]
(man / "CITES_USED.md").write_text("\n".join(c) + "\n", encoding="utf-8")
print("used", len(used), "present", len(present), "pending", len(missing), "cites", len(cites), "bad", bad,
      "undefined", undefined)
