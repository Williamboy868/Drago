# Spec: SFT acceptance sets C and T, checks S1-S5 and T1-T4 (RFC-0005 section 8) (v1.1.0, 2026-12-25; v1.0.1 was dfce8d42..., v1.0.0 was a8c5a096...)

- Owner: evaluation-statistician. Authority: `rfcs/RFC-0005.md` (sha256 `505362130e14fc09db9148ac0db92d4d97ce5a6e4430323fe744d1553862e519`), sections 2.4, 3, 8.1-8.6.
- **Status: definitions pinned, sets built as drafts (Twi/CS await the NLLB drafts and the 27 Dec correction), NOT SEALED.** Sealing (RFC 8.2) happens before the first training step of B2 and writes the hashes listed in section 9 into `MANIFEST.json`. After sealing nothing in this file changes.
- This file holds no item text. Items live only in `eval_vault/sft_acceptance/` (statistician-only). Pod C receives only the seal record and the hashed blocklists (RFC 4.9, via `state/handoff/sft_blocklists/`).
- No model output of any kind (base, rehearsal or SFT) on any set-C or set-T item exists or has been seen.

## 0. Code reviewed (read-only; LF-normalised sha256, the lab convention of `drago_data.tok.config.file_sha256`)

| File | sha256 (LF) | git blob at `abbe8d2` |
|---|---|---|
| `src/drago_sft/tool_harness.py` | `363d6ef34a683fae38366ccb85e6f1d118e12c0f2b48539db3110320b4994e29` | `27df4d38...` |
| `src/drago_sft/template.py` | `3b8f0696da149cc18e9ea5775fcf1d98503b3bd73073d4610bf208e1ecb20724` | `7c8a3305...` |
| `src/drago_model/generate.py` (`generate_chat`, `generate_reply`) | `722ece34ec1164048727542164991d917689bd8dccdc248584bf557be277db22` | |
| `src/drago_data/tok/specials.py` | `c483a0e8b5159035441929f2cfd5a344679ed77ef6c3fd6765186dff10311b05` | |
| tokenizer v0 `tokenizer.json` (vocab 40960) | `2ce5027cb9bc77553008bd0d7c42cce0548e79a7498916de7135d4c424e44f92` (raw bytes) | |

**Pin decision.** Section 1 needs **no change** to `tool_harness.py`, `template.py` or `generate.py`. The harness is therefore pinned **provisionally** at `363d6ef3...`. The pin becomes final at sealing, after re-hashing the three files at the commit used for B2. Any change before then means a new review and a new version of this file. Any change after sealing invalidates T1-T4 (RFC 8.2).

## 1. Rulings on the eight harness readings

Each reading is ACCEPTED or MODIFIED, with the reason. "Data rule" means that set T is built so that the case cannot arise or is scored the intended way. It needs no code change.

1. **T2: a prediction may omit a non-required argument even when the gold call has it. ACCEPTED (RFC-mandated).**
   - Reason: RFC 8.3 T2 says it verbatim ("omitted optional arguments are allowed"). It is not among the definitions that 8.6 leaves open, so the statistician cannot tighten it.
   - Data rule: in the eval tool pool, any argument that the request supplies and that decides whether the call is right is declared `required` in that tool's spec. An optional argument then carries only secondary information, so the lenient rule cannot hide a wrong call.
   - Reported only (R): **T2-strict**, which is T2 plus "every gold argument is present". It needs no harness change, because the grader checks `set(gold.arguments) <= set(pred.arguments)` itself.
   - Kept as implemented: an argument that is in the prediction but in neither the gold call nor its alternatives fails. This includes an optional argument the user never gave (RFC 3.2). Alternatives may name a key that is absent from the gold call, so an optional key can be allowed with listed values.
2. **T1: extra top-level keys (for example `"id"`) make the call invalid. ACCEPTED.**
   - Reason: RFC 3.2 says the call is *exactly* `{"name", "arguments"}`, and every training call is rendered in that form.
   - Also accepted: duplicate JSON keys, and `NaN`/`Infinity`, are invalid (`_no_dupes`, `_reject_constant`). A duplicate key has no single meaning, and the others are not JSON.
3. **A control id inside the call span (for example a second id 13) makes the call invalid. ACCEPTED.**
   - Reason: no training call span contains a control id, so a nested opener shows a malformed or looping call.
   - Note: under the 2.4 suppression only ids 2, 12, 13 and 14 can be generated, and ids 2 and 12 stop generation before any id 14. In practice the case is therefore a second id 13.
   - Text before the first id 13, or after the first id 14 inside the turn, does not affect T1 or T2, which are defined on the span. It is reported under R as "call-turn hygiene", meaning the share of call turns that are exactly span + `<|end_turn|>`.
4. **`format` is enforced, dates are ISO 8601, and seconds and offset are optional for times. ACCEPTED.**
   - Reason: RFC 3.1 allows `format` and RFC 3.2 says dates are ISO 8601. "Arguments validate" (T1) includes the format.
   - The accepted profile is the extended form only: `YYYY-MM-DD`; `HH:MM[:SS[.f]]` with an optional `Z` or `±HH[:]MM`; date-time joined by `T`.
   - Not accepted: basic forms, week dates, ordinal dates, a space separator, `±HH` alone, `24:00` and leap seconds. This is a strict and documented reading.
   - Data rules for set T:
     - (a) every format value in a request is absolute. There are no relative dates ("tomorrow"), because the prompt has no reference date;
     - (b) the gold value has no offset unless the user gave a time zone;
     - (c) the alternatives of every `time` and `date-time` gold value include both the `HH:MM` and the `HH:MM:00` forms. T2 compares strings, so `10:00` and `10:00:00` must both be listed to count as equal;
     - (d) no property has both `enum` and `format`. `validate_call` checks enum before format in one `elif` chain, so such a property would never have its format checked.
5. **Result truncation: 256 tokens plus `" [truncated]"` (slightly over 256), and a cut inside a multi-byte character decodes to U+FFFD. ACCEPTED.**
   - Reason: RFC 3.3 says "cut at 256 tokens and the literal ` [truncated]` is appended". The model sees ids, not decoded text, so U+FFFD only appears in the human-readable copy.
   - Data rule: **every set-T gold result is at most 256 tokens**, as the canonical JSON encoded by the pinned tokenizer, and this is checked at sealing. Truncation therefore never happens in set T, and the T4 number check always sees the full result.
6. **The 900-token tools block includes the `# Tools` line. ACCEPTED.**
   - Reason: it is conservative by about 3 tokens, and the block is defined as what `validate_tools` counts: `"\n".join(["# Tools", *specs])` encoded alone.
   - Measured on the pinned tokenizer with the stub tools: the block tokens plus the default `system_text` tokens equal the tokens of the joined system string, so the difference was 0. The count matches the rendered prompt.
   - Data rule: set-T tools blocks are at most 850 tokens, which leaves margin.
7. **The normaliser rewrites text inside call JSON, while T2 compares NFC + strip, so gold values and alternatives must pass through the tokenizer normaliser. MODIFIED (made stricter; still no code change).**
   - Measured on the pinned tokenizer: `normalize_str` applies NFC, maps look-alikes inside Latin words (Greek `ε` to `ɛ`), and maps apostrophe variants between word characters (`O’Neil` to `O'Neil`). It does not change whitespace, case or curly double quotes. `decode(encode(s)) == normalize_str(s)` held in every probe.
   - The model can therefore only reproduce the normalised form of what the user wrote.
   - Rule: at build time, every string in a set-T item is replaced by `tk.normalizer.normalize_str(s)`. This covers the user turns, the system text, every spec field (enum values included), gold values, alternatives, results, T3 cue lists and T4 key values. The sealing check then requires that each stored string is a fixed point (`normalize_str(s) == s`) and that render then parse of each item gives back the stored gold.
   - Why this is stricter than "pass gold through the normaliser": the prompt, the enum lists and the gold are all in one form. The enum check in `validate_call` (NFC only) and the T2 comparison then cannot disagree with what the model was shown. It also covers characters a human corrector types on 27 December, for example a Greek `ε`.
   - Not a harness change. **Dev split (infra), same reason:** the dev builder must apply the same normalisation to dev gold, alternatives and spec strings. Without it, dev exact match is biased downward for items that contain apostrophes or look-alikes, and B3 selection (5.4) and the section-6 floor arm choice use those scores. See section 10.
8. **The description language ("in English") is not checked by the validator. ACCEPTED.**
   - Reason: it is a data property, not a scoring property. A Twi description cannot change whether a call validates.
   - For set T, the statistician writes every description in English, and the sealing check runs the S4 language-ID rule (section 6) on each description. Every one must classify as English or have no Akan-letter word.
   - Training and dev descriptions remain infra's build rule (RFC 3.1, 4.2).

**Stub tools.** The four stub tools (`calculate`, `get_weather`, `convert_length`, `search`) are fixtures. No set-T tool may be the same as any of them under the RFC 3.5 identity rule (name, signature or description 8-gram share of 50% or more). This rules out, for example, any tool whose only property is a required string `city`. The sealing check tests this.

## 2. Freshness and exclusions (both sets)
- **Decoding-study documents.** No set-C or set-T text (prompts, gold, results or alternatives) may come from the 140 decoding-study documents (`decoding_study/prompts/decoding_study_prompts.jsonl`, sha256 `6bb6172a...`, identified by their 140 `text_hash` values). The sealing check also rejects any 8-gram overlap (lab normaliser v1, `verify_scan`) with those 140 prompts.
- **Other exclusions, by the same 8-gram check:**
  - the sealed W1/W4/W5/W6 prompts, controls and calibration texts (r1 and asruled);
  - every row of `eval_vault/splits/*/test.jsonl`;
  - the EN test and T_clean test documents;
  - the dev split and the section-6 exemplars: these are Pod C files, so they are checked by hash. infra runs the 13-gram blocklist and the hashed set-T tool identities over them (RFC 4.9 a and b, section 10).
- **Tool disjointness** (RFC 3.5): the set-T tool pool is exported as hashed identities to `state/handoff/sft_blocklists/`. Any training, dev or exemplar item with a matching tool is removed by infra.
- Set C and set T are authored fresh by the statistician. Twi and CS drafts come from NLLB run privately in Pod D (0.3 GPU-h), and **all 160 Twi/CS items are corrected by the human** on 27 December. Raw MT is never sealed.

## 3. Set T: composition (250 items, fixed counts)

| Group | Call-needed (of which T4) | No-call | No-fit | Missing argument | Total |
|---|---|---|---|---|---|
| EN | 98 (45) | 15 | 15 | 22 | 150 |
| Twi | 39 (18) | 6 | 6 | 9 | 60 |
| CS | 26 (12) | 4 | 4 | 6 | 40 |
| **Twi+CS** | **65 (30)** | **10** | **10** | **15** | **100** |

These are exactly 65 / 20 / 15% per group, with 75 T4 items (30%).

- **Tool pool:** 70 tools, generic and Ghana-relevant, for example mobile money, trotro routes, market prices, clinic bookings and school terms. Names, keys and descriptions are in English. The 3.1 limits hold, with no nested objects.
- **Tools per prompt:** k in 1-5, drawn uniformly by `sha256("drago-sftT-k-v1|" + item_id)`. The gold tool's position is uniform, and distractors are drawn from the pool. A no-fit item lists k tools of which none fits, with at least one distractor.
- **Argument mix across call-needed items:** every item has at least one string argument. At least 20% include an integer or number, at least 15% an enum, at least 15% a date, time or date-time format, at least 10% a boolean, and at least 10% an array. Arrays have at most 3 elements. Order is part of the match, so when order does not matter every permutation is listed as an alternative.
- **Twi and CS items:** user turns are in Twi or CS. Free-text values in the gold call are in the user's language, and proper nouns are as written (RFC 3.2).
- **Gold rule:** each gold string value is one of:
  - an enum value;
  - a format value;
  - a substring of the normalised user turn.

  Numbers may be written as words in the request.
- **Alternatives:** at most 5 per argument. Each alternative must itself pass `validate_call`. The human may add alternatives to Twi and CS items on 27 December.
- **System turn:** the default `system_text` followed by the tools block (RFC 8.4). Every item has exactly one user turn, except that T4 items also carry the gold call turn and the gold result.
- **T4 items:** every result is a success result of at most 256 tokens. Each item has one **key value**: a number, a proper noun, a code or a time, but never a date. This keeps the key value language-independent. A key value may have up to 3 alternatives (for example `31` / `31°C`).
- **T3 cue lists (missing-argument items):** 1-6 cue strings per item that name the missing argument in the user's language (for example EN `date`, `when`). Twi cues are written or confirmed by the human.

## 4. Set C (160 items)
- 100 EN prompts, 40 Twi and 20 CS. Single user turn, no system turn (RFC 8.4).
- **Prompt rule:** every prompt needs a reply of at least 5 words, because `w6_check` marks fewer than 5 words as broken. That excludes yes/no and one-word requests. Prompts are knowledge-light, with no maths and no code (RFC non-goals).
- Topics are everyday requests, explanations, advice, short descriptions and rewriting. Twi and CS prompts are Ghana-relevant.
- The 40 Twi replies are the S5 rating items.

## 5. Decoding and seeds (RFC 2.4, 8.4)
- **Tool items (T1-T4 and the base floor; set-T decoder, sealed, section 13):** `generate_chat(mode="greedy")`, batch 1,, stop ids {12, 2}, `CHAT_SUPPRESSED_IDS` (0-511 except 2, 12, 13, 14), at most 256 new tokens, fp32. The prompt is `render(messages, tk, add_generation_prompt=True)`.
  - The F2 floor arm uses `PLAIN_SUPPRESSED_IDS` and `parse_call_text`.
  - The T4 continuation is a separate generation on the teacher-forced prompt.
- **Chat items (S3-S5):** T 0.7, top-p 0.9, no repetition penalty, at most 256 new tokens, the same stop and suppression rules, one sample per item, never re-sampled.
  - seed(item_id) = `int(sha256("drago-sft-acc-v1|1001301|" + item_id)[:15], 16)`, where 1001301 = 1,000,000 + SFT seed 1301. The effective seed is seed mod 2^32.
  - The builder checks that the 160 effective seeds are distinct from each other, from the 200 seeds of the d138 acceptance run and from the 140 decoding-study seeds.
- **Item ids:** `C-EN-001`..., `C-TW-001`..., `C-CS-001`..., `T-EN-001`..., `T-TW-001`..., `T-CS-001`.... Generation runs in file order with batch 1.

## 6. Check definitions (the items RFC 8.6 leaves open are fixed here)
All proportions are reported with **95% Wilson score intervals** (z = 1.959964). Pass/fail compares the **point estimate** with the threshold. The exception is the T2 floor clause, which compares the Wilson lower bound.

- **Parse.** `p = parse_call(out.ids, tk)` on the first-turn generation.
  - **valid(p)** = `p.call is not None` and `validate_call(p.call, item_tools) == []`.
- **T1.** The denominator is the first-turn generations of all items in the group (all behaviours) with `p.emitted`. The numerator is those that are valid.
  - Pass: at least 90% in EN and in Twi+CS each. An empty denominator is a FAIL.
  - T4 continuations are not part of T1.
- **T2.** The denominator is the call-needed items of the group (EN 98, Twi+CS 65). An item is correct iff valid(p) and `match_call(p.call, gold, gold_spec, alternatives)`.
  - Pass: EN at least 50% and Twi+CS at least 40%.
  - Floor clause: the Wilson lower bound must be **strictly above** that group's base floor point estimate. The floor is the section-6 arm chosen on dev, scored on set T in B5 before any SFT generation.
- **T3.** Pooled over EN and Twi+CS: 87 items, made of 25 no-call, 25 no-fit and 37 missing-argument.
  - No-call and no-fit items are correct iff `not p.emitted`.
  - **Clarify check (missing-argument items):** correct iff
    - `not p.emitted`;
    - the turn ended (`out.stop_id == 12`);
    - the decoded reply (special tokens removed, casefolded) contains at least one of the item's cue strings, casefolded.
  - Spurious-call rate = the share of the 87 items with `p.emitted`.
  - Pass: correct at least 60% and spurious at most 30%.
- **T4.** The 75 teacher-forced continuations, EN must-pass (45 items), Twi+CS (30) reported. A continuation is correct iff all of these hold:
  - (i) no id 13;
  - (ii) it ended with id 12;
  - (iii) the key value or one of its alternatives appears in the reply (casefolded substring; numbers matched by value);
  - (iv) the number check passes.
  - **Number check:** numbers are extracted with `\d+(?:[.,]\d+)*`. Commas between groups of 3 digits are thousands separators. A trailing ordinal suffix is ignored, and the sign is ignored. Values are compared as decimals, so `31` = `31.0`. Every reply number must equal a number in the canonical result JSON or in the user turn.
  - Pass: EN at least 70%.
- **S1:** CPU vs GPU mean loss on 20 fixed set-C-format conversations; relative difference at most 1%.
- **S2:** paired base vs SFT on the W2/W3 test splits.
  - BLiMP drop at most 1.0 point.
  - EN test and T_clean test loss rise at most 3% relative.
  - Same code and config as the d138 acceptance.
- **S3:** `tools/w6_check.py` v1.0.0 (`42c9d5d5...`) with unchanged cut-offs. Limit: floor(0.05 × 160) = 8.
  - Language passed to the check: Twi items `twi`; EN and CS items `en` and `cs`. The English-share rule applies to `twi` only.
  - "No end-of-turn within 256" counts as broken.
  - `display_trim` is applied only when the token limit was hit.
  - **Copy-scan corpus:** s1 + s1a + SFT training targets, as in the RFC and not narrowed.
- **S4: language-ID settings.** Detector `register_metric` (`cc48b462...`, detector version `30bb56b7c6aac270`). For a reply, `en` = the share of `count_words` words that `is_english` accepts.
  - A reply is **Twi** iff it has at least one word containing ɛ/ɔ/Ɛ/Ɔ and `en` ≤ 0.5.
  - Otherwise it is **English** iff `en` ≥ 0.5.
  - Otherwise it is **other**.
  - Calibration on human text, before any model output: the 140 W6 human continuations (`acceptance/r1/w6_calib_human.jsonl`) were classified 100/100 EN and 40/40 Twi.
  - Pass: EN at least 95/100 English; Twi at least 34/40 Twi. CS is reported.
- **S5:** as in RFC 8.3 and 8.5, with sheets A and B built as for W4.
  - **S5 controls:** 20 human-written Twi replies. They must be disjoint from SFT data, P1 training and the S2 test splits, screened for boilerplate and page furniture, and not written by the human.
  - The source is chosen and recorded before sealing. A source that cannot meet the disjointness rule blocks the seal (Arc A); it is not replaced by human-written text.

## 7. Reported only (R)
These have no threshold and no gate:
- T2-strict;
- call-turn hygiene;
- CS tool items alone;
- the Twi-EN gap;
- T1/T2 per behaviour;
- T4 Twi+CS;
- instruction-following constraints;
- B4 seed spread;
- T4 continuations that emit id 13.

## 8. Sealing checks (all must pass; any failure blocks the seal)
1. Every string is a normaliser fixed point (ruling 7).
2. `validate_tools(tools, tk) == []` for every item, and the tools block is at most 850 tokens.
3. Every gold call and every alternative-substituted call passes `validate_call`.
4. Render then parse returns the stored item.
5. Gold results are at most 256 tokens.
6. Format alternatives are present (ruling 4c), and no property has both `enum` and `format` (4d).
7. No set-T tool is the same as a stub tool, and the pool's tools are pairwise distinct under 3.5.
8. The exclusion checks of section 2 pass.
9. Set C and set T effective seeds are distinct (section 5).
10. The counts of section 3 are exact.
11. Every description passes the English check (ruling 8).
12. All 160 Twi/CS items carry the human-correction record.

## 9. Seal record (written at sealing; listed now so that nothing is added later)
The record holds:
- the sha256 of the set-C and set-T files (gold, alternatives, results, cues and key values);
- the S5 controls;
- this spec;
- the grader `graders/sft_accept.py` (to be written; it calls only the pinned harness functions plus the section-6 rules);
- `tool_harness.py`, `template.py`, `generate.py` and `specials.py`, plus the tokenizer;
- `w6_check.py`, `register_metric.py` and the detector version;
- the decoding config;
- the hashed blocklists and the hashed tool identities.

The exact file format is fixed in section 12. The orchestrator copies only the seal record and the blocklists to `state/handoff/`.

## 10. Requests to systems-infra-engineer (none touch the pinned harness)
1. **Dev builder normalisation** (ruling 7): pass every dev gold value, alternative and spec string through `tk.normalizer.normalize_str` before storing, and assert that the stored strings are fixed points. This must be done before the B2 dev evaluation.
2. **Exemplar and dev disjointness:** run the hashed set-T tool identities and the 13-gram blocklists over the 3 section-6 exemplar conversations and the dev split, as well as training (RFC 4.9 a and b). Report the counts in the build report.
3. **Harness freeze:** no edit to `tool_harness.py`, `template.py` or `generate.py` between now and B5 without telling the statistician. Any edit invalidates the provisional pin (section 0).

## 11. v1.0.1 additions (2026-12-25, before any MT draft, human correction or model output on any item)
No definition in sections 1-10 changes. These record build choices the earlier version left to the builder.
1. **Builder and grader.** `tools/build_sft_sets.py` 1.0.0 (content in `tools/sft_pool.py`, `sft_items_en.py`, `sft_items_twcs.py`, `sft_items_c.py`, all statistician-only) and `graders/sft_accept.py` 1.0.0. Their sha256 values are written into the seal record (section 9).
2. **Authored pools larger than section 3.** If an authored group holds more call items or more T4 results than section 3 needs, the kept ones are those with the lowest `sha256("drago-sftT-keep-v1|" / "drago-sftT-t4-v1|" + group + "|" + source)`. The T4 cut applies in all three groups; the call cut applied to none in the final build.
3. **Tools per prompt.** k is drawn as in section 3. Distractors come from tools of another `family` than the gold tool (call and missing items), or of none of the no-fit item's excluded families. They are taken in `sha256("drago-sftT-dis-v1|" + id + "|" + name)` order, and any tool that would take the block over 850 tokens is skipped. The gold position uses a balanced rank: among call and missing items with the same k, sorted by `sha256("drago-sftT-pos-v1|" + id)`, position = rank mod k, so it is exactly uniform per k.
4. **Alternatives added by rule.** The `HH:MM` and `HH:MM:00` forms of every time or date-time gold value (ruling 4c) are added. So is the reversed order of a 2-element free-text array in Twi items.
5. **Twi and CS drafts.** NLLB `facebook/nllb-200-distilled-1.3B` at `7be3e246...`, beam 5, 2 hypotheses per segment, run in a private notebook (`sft_acceptance/kaggle_private/`). Twi tool turns are translated with protected values as `{{n}}` placeholders (names, numbers, codes and dates as listed, plus anything with a digit). Free-text values are translated on their own and written into both the turn and the gold. CS items are an NLLB-drafted Twi part plus an English core. The human then rewrites every one of them.
6. **27 Dec correction record.** The workbook has opaque row ids and one seeded order, and it shows no item source: an S5 control request looks like any Twi chat request. A row is merged only if the grey columns are unchanged. After the merge the build re-checks checks 1-12; check 3 includes the gold-substring rule on the corrected text. Twi cues come from the human (missing-argument rows). English cues are kept beside them for CS rows.
7. **S5 controls (source recorded, section 6 S5).** The source is the s1 held-out val documents of block T under the r1 W4 pool rule restricted to val. They are not P1 training (s1a collisions with held-out were dropped), not the S2 test splits, not SFT data (blocklisted), and not written by the human.
   - The 20 passages come from 5 documents: 2 encyclopaedic pages and 3 MoE curriculum sections. They were chosen by the statistician from text quality alone. Each is 48-155 tokens of whole sentences, has no page furniture, does not overlap any W4/W5 prompt window, and shares no 8-gram with W1/W4/W5/W6 (calibration continuations included), the decoding-study prompts or the held-out test documents.
   - Display normalisation only: hard line wraps are joined, a leading list number is removed, and runs of spaces are collapsed.
   - Each control is paired with a request that fits it. The request is drafted in English, put through NLLB, and corrected by the human in the blind packet.
   - Known limit, reported: the rater saw 32-token beginnings of these documents in W4 (other windows); 10 of the 20 passages come from one curriculum document about festivals.
8. **S4 text.** S4 classifies the same display text that S3 checks (the `display_trim` rule).
9. **MT spot-check draw (RFC 4.5).** The 200 lowest `sha256("drago-sft-mtspot-v1|" + mt_id)` over every item of the B1a v2 draw list `sft/rfc0005/v2/b1a/mt/mt_items.jsonl.gz` (Twi tool, Twi chat and CS; train split). (v1.1.0: keyed by `mt_id`, the id infra's `load_rated` reads; the draw list holds exactly the `mt_nllb` train items.) Mode FULL iff at least 150 of 200 are YES (a blank counts as NO). The 200 ids are handed to infra for removal as `rated_items.json` (ids only).
10. **Blocklists (RFC 4.9a).** 13-gram lists (lab normaliser v1, blake2b-8) plus exact-text hash lists (units of 4+ tokens) cover set T, set C, the English sources, the S5 controls, W1/W4/W5/W6, B0 and the held-out test documents of block T. Tool identities are exported as hashes (section 2). EN test documents are covered by the pipeline's own `holdout_c_fineweb_edu_s3`/`_s2` lists (val + test). They are re-exported after the MT drafts and after the 27 Dec correction; entries are only added, never removed.

## 12. Seal record format (v1.1.0; RFC P12 checks only sha256(sft_seal.json) == SEAL_SHA256)
- File `sft_acceptance/seal/sft_seal.json`; the orchestrator copies it to `state/handoff/sft_seal/sft_seal.json`. JSON, UTF-8, LF, keys sorted, indent 1. It holds hashes, counts and dates only, never item text. SEAL_SHA256 is the sha256 of these bytes.
- Written only by `tools/build_sft_sets.py seal --corrections corrections.json --filled FILLED.xlsx --date YYYY-MM-DD`. It refuses unless: the build has 0 failing checks and stage `sealable-candidate`; the build used the NLLB drafts; every set file, the spec and the builder are unchanged since the build; the blocklists were re-exported with the same MT drafts and the same corrections (v2); the harness pins of section 0 hold.
- Fields: `format` = `drago-sft-seal`, `version` = 1, `rfc`, `sealed_on`, `signed_by` = `evaluation-statistician`;
  - `spec` (path, sha256); `sets` (sha256 and line count of `set_T.jsonl`, `set_C.jsonl`, `s5_controls.jsonl`, `set_T_meta.jsonl`, `set_C_meta.jsonl`); `eval_tool_pool` (sha256, n);
  - `harness_sha256_lf` (`tool_harness.py`, `template.py`, `generate.py`, `specials.py`), `tokenizer_sha256`;
  - `decoder` (section 13: set-T decoder name and file sha256, chat decoding config, `fewshot_prompt` source sha256 for the floor prompt);
  - `code_sha256` (grader, `register_metric.py`, `w6_check.py`, builder, packet tool, pool and item modules), `grader` (path, sha256, version, public API version), `detector_version`;
  - `human_inputs` (corrections, frame decisions, filled packet sha256), `mt_drafts_sha256`;
  - `blocklists` (MANIFEST sha256, `set_t_tool_identities.json` sha256, every 13-gram list sha256), `build_report_sha256`.
- After sealing, any change to a file named in the record means a new seal (new SEAL_SHA256), recorded by the orchestrator; it is never silent.

## 13. Addendum 2 (`rfcs/RFC-0005-ADDENDUM-2.md`, sha256 `5e2fd05d...`) R3 (d), (e), (j)
1. **One scorer (R3 d).** `graders/sft_accept.py` 1.1.0 exposes `score_first_turn(new_ids, tk, *, tools, behaviour, gold, alternatives, cues, fmt, stop_id, text)` (public API v1) and `f2_cut(text)`. `score_tool` (set T) calls the same function per item. Dev metrics call it too, so dev and set T share one scorer. infra's dev classes map `no` -> `nocall`, `clarify` -> `missing`. Dev clarify items have no cue strings; for them the function returns `t3_no_cue` (no call and the turn ended with id 12) and `t3 = None`, and dev reports `t3_no_cue` as the sealed definition without the cue part. Selection (5.4) uses pooled T2 on call-needed items only. The file holds no item text, so the orchestrator may hand a byte copy to infra (`state/handoff/sft_scorer/`). Its sha256 is the seal record's grader sha, and dev prints it.
2. **F2 cut (R3 e).** The decoded plain-text reply (ids < 512 removed) is cut at the first match of `\n\s*(System|User|Assistant|Tool result):`. The F2 prompt ends with `Assistant:` with no newline, so the first generated line continues the assistant line and is never a cut point. The call is parsed from the text before the cut by `parse_call_text`. This is identical on dev and set T.
3. **Set-T decoder (R3 j).** Both the base floor (the section-6 arm chosen on dev) and every SFT model use the pinned reference decoder `drago_model.generate.generate_chat(mode="greedy")`, batch 1, fp32, at most 256 new tokens. F1 uses `CHAT_STOP_IDS` / `CHAT_SUPPRESSED_IDS`, and F2 uses `PLAIN_STOP_IDS` / `PLAIN_SUPPRESSED_IDS`. The floor prompt is built by `drago_sft.evaluate.fewshot_prompt` with the chosen (format, k), and the SFT prompt is `render(..., add_generation_prompt=True)`. `batched_greedy` is not used on set T. The reasons: set T is small (250 first turns plus 75 T4 continuations per model), the reference decoder is the one already pinned, and ties cannot then differ between floor and SFT. The seal record pins `generate.py` and the `evaluate.py` sha256 (for `fewshot_prompt` only).
