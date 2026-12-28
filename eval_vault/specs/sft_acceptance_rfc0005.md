# Spec: SFT acceptance sets C and T, checks S1-S5 and T1-T4 (RFC-0005 section 8) (v1.4.0, 2026-12-26; v1.3.0 was 122287ed..., v1.2.0 was 0d410761..., v1.1.1 was f11f0c58..., v1.1.0 was c0cfbeba..., v1.0.1 was dfce8d42..., v1.0.0 was a8c5a096...)

> **v1.4.0 (2026-12-26): amended by `rfcs/RFC-0005-ADDENDUM-8.md` (sha256 `78f4d88dbb9cfa68c1acbd7f20f2b41e820c8073b61d52f3fcea83aaa3270d77`; NOTE-1 `530e0abd...` and NOTE-2 `8f2bb6f6...` need no eval change). Fixes A and B on the eval drafts now use the infra code pinned by sha (section 16), so training, dev and eval share one rule. Sets T/C and the S5 control requests were re-sealed, and the seal `c2bbe791...` is **superseded before any scoring** (kept on disk). Section 16 governs where it differs from 15.2-15.4; 15.2 (`tools/sft_a7.py`) is retired.**
>
> **v1.3.0 (2026-12-26): amended by `rfcs/RFC-0005-ADDENDUM-7.md` (sha256 `8c4a06f2edc2d37f92d1e842fd584f6d1d19a21b50e29c816b1f831a9d23a50a`), approved by the human on 2026-12-26.** The main 27 Dec packet was not filled. The Twi/CS text of sets T and C and of the 20 S5 control requests is NLLB draft_1, accepted by the reviewer's attestation and not edited item by item, with the ADDENDUM-7 R2 fixes; items that fail the automatic checks are dropped. MT mode FULL is a declared protocol deviation (pre-registered reading: 34/200, USER-ONLY). Section 15 holds the amendment string, the disclosure note and the counts. Where sections 1-14 say "corrected by the human", read section 15.

- Owner: evaluation-statistician. Authority: `rfcs/RFC-0005.md` (sha256 `505362130e14fc09db9148ac0db92d4d97ce5a6e4430323fe744d1553862e519`), sections 2.4, 3, 8.1-8.6.
- **Status (v1.4.0): sets rebuilt under ADDENDUM-8 (section 16) and re-sealed; the v1.3.0 seal c2bbe791 is superseded. (v1.3.0: sets built under ADDENDUM-7 (section 15) and sealed by `build_sft_sets.py seal --attestation` (section 12 as amended).) The status text that follows is the v1.2.0 text, kept for the record.** (v1.2.0) Sealing waits for the filled 27 Dec packet (`packet_27dec_items_and_frames.xlsx`, merged by `merge-packet`) **and** the MT spot-check (`packet_27dec_mt_spotcheck.xlsx`, mode fixed under 11.9 as amended); neither has been issued as filled or rated. Sealing (RFC 8.2) happens before the first training step of B2 and writes the hashes listed in section 9 into `MANIFEST.json`. After sealing nothing in this file changes.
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
12. All 160 Twi/CS items carry the human-correction record. (v1.3.0, ADDENDUM-7: every kept Twi/CS item and every S5 control carries either that record or the ADDENDUM-7 review record `human_review` (basis: the reviewer's attestation; `edited_per_item: false`).)
13. (v1.3.0) Check 10 reads "the section 3/4 counts minus the recorded ADDENDUM-7 drops". No EN item may drop, S5 controls stay 20, and item ids are unique. Check 13 is the ADDENDUM-7 R2 gate on the final kept text: (ii) no assistant-side segment (Twi cues) meets the fix-A trigger with a Wɔa-/Wobetumi/Wubetumi start; (iii) every Twi/CS user turn, cue and control request has the structure-token sequence of its English source.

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
   - The 20 passages come from 5 documents: 2 encyclopaedic pages and 3 MoE curriculum sections. They were chosen by the statistician from text quality alone. Each is whole sentences (token range in section 14), has no page furniture, does not overlap any W4/W5 prompt window, and shares no 8-gram with W1/W4/W5/W6 (calibration continuations included), the decoding-study prompts or the held-out test documents.
   - Display normalisation only: hard line wraps are joined, a leading list number is removed, and runs of spaces are collapsed. (v1.1.1) A leading list-heading label is removed too (`Kundum Afahyɛ: ...` becomes `...`), and no raw source line inside a span may be a heading (at most 6 words, no end punctuation, next line capitalised); see section 14.
   - Each control is paired with a request that fits it. The request is drafted in English, put through NLLB, and corrected by the human in the blind packet.
   - Known limit, reported: the rater saw 32-token beginnings of these documents in W4 (other windows); 10 of the 20 passages come from one curriculum document about festivals.
8. **S4 text.** S4 classifies the same display text that S3 checks (the `display_trim` rule).
9. **MT spot-check draw (RFC 4.5).** The 200 lowest `sha256("drago-sft-mtspot-v1|" + mt_id)` over every item of the B1a v2 draw list `sft/rfc0005/v2/b1a/mt/mt_items.jsonl.gz` (Twi tool, Twi chat and CS; train split). (v1.1.0: keyed by `mt_id`, the id infra's `load_rated` reads; the draw list holds exactly the `mt_nllb` train items.) Mode FULL iff at least 150 of 200 are YES (a blank counts as NO). The 200 ids are handed to infra for removal as `rated_items.json` (ids only).
   - **(v1.2.0, 2026-12-25) Amended by `rfcs/RFC-0005-ADDENDUM-4.md`** (sha256 `9e37e1edb712e6ad578ada6abe5c1577592e5b5026225c10d8a41261304f5739`; approved by the human on 2026-12-25 before any spot-check row was shown). Amendment string, verbatim: `RFC-0005-ADDENDUM-4 (2026-12-25, before any MT spot-check row was shown): 200 ids and salt unchanged; tool rows rated in full; chat rows rated on one hash-placed W=50 Twi-word window of the first assistant turn (W=35 if the upper time estimate is over 2.0 h), English source shown; FULL iff >=150/200 YES, blank=NO, fixed at 150 YES or 51 NO; all 200 removed from training; Twi/CS chat trained on the first turn pair only, items with a first assistant turn over 600 tokens dropped (900 once if the Twi+CS floor misses, else stop); if the draw list lacks NLLB items, the draw is completed with the same salt over the corrected list.` No other check, threshold or set definition in this file changes.
   - **(v1.3.0, 2026-12-26) Outcome under `rfcs/RFC-0005-ADDENDUM-7.md` R1 (approved by the human 2026-12-26). Both readings are reported together everywhere:** pre-registered reading (blank = NO, ADDENDUM-4 A3): **34/200 YES -> USER-ONLY**. Recorded outcome: per-row entries for 35 rows (34 YES, 1 NO: M189) plus the reviewer's attestation that the 165 blank rows (M017-M119, M121-M182) were read and acceptable, giving 199/200 and **mode FULL by declared protocol deviation from ADDENDUM-4 A3**. The threshold of 150/200 is unchanged. The returned workbook (`79f3ad50...`) is kept as returned and no blank is filled. Record: `sft_acceptance/a7/mt_mode_record.json` (section 15). `rated_items.json` (`606ba9b8...`) is unchanged, and all 200 ids stay out of training in both modes.
   - **Ruling C outcome.** `rfcs/RFC-0005-ADDENDUM-5.md` (sha256 `9ba305d96265256fa0f65658787da885373a8755db824ed451383d1444380d19`) records that the 949 cs_tool items missing from the draw list are user-to-call items with no NLLB text (`mt_nllb` false). The draw list `a614ef84...` is therefore complete as defined above; the 200 ids stay as drawn and `rated_items.json` is unchanged (`606ba9b8...`).
10. **Blocklists (RFC 4.9a).** 13-gram lists (lab normaliser v1, blake2b-8) plus exact-text hash lists (units of 4+ tokens) cover set T, set C, the English sources, the S5 controls, W1/W4/W5/W6, B0 and the held-out test documents of block T. Tool identities are exported as hashes (section 2). EN test documents are covered by the pipeline's own `holdout_c_fineweb_edu_s3`/`_s2` lists (val + test). They are re-exported after the MT drafts and after the 27 Dec correction; entries are only added, never removed.

11. **(v1.2.0) MT spot-check build under ADDENDUM-4** (`tools/sft_packet.py` 1.1.0). Recorded so nothing is left to the builder.
   - Rows: the 200 ids in the one seeded order of the v1.0.2 build (M001-M200, ascending draw hash). Columns `row`, `context_not_rated`, `twi`, `english` (grey, locked by sheet protection without password, and hashed in the key), `answer` (dropdown YES/NO), `comment`. No source, stratum or id is shown.
   - Tool rows (113): all translated turns, as v1.0.2. Chat rows (87): context = the English first user turn (twi_chat: the source; cs_chat: the trained frame + English core from B1a `mt/cs_chat.jsonl.gz`, sha256 checked against the B1a manifest); `twi` = the window; `english` = the English of the same segments; `[...]` marks text before or after the window.
   - Segments. B1a stored only joined turns, so the NLLB segments are rebuilt: English by `drago_sft.data.mt.segments` (no sentence of the 87 turns is near the 200-token split limit, so the token counter cannot change the split), Twi line by line (line structure matched in all 87 turns). Where a Twi line does not split by the same sentence rule into the same number of sentences as its English line (13 of 337 lines), the whole line is one unit. Units are always whole segments.
   - W. Reading model of the v1.0.2 build (10 min + per row 15 s + English words/200 + Twi words/120; range 0.8x-1.2x). Upper estimate at W=50: 4.1 h, over 2.0 h, so **W = 35** (estimate 2.5-3.8 h). The 113 tool rows alone take up to 1.6 h under this model, so no W could meet 2.0 h; per A2 there is no further cut, and the READ_ME states the real estimate.
   - Tally (A4): after each returned session `score_mt_spotcheck` gives only `continue` or `done`; blanks inside the answered rows count as NO; after the last session every blank counts as NO.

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
- **(v1.3.0, ADDENDUM-7)** No filled packet exists, so the seal is written by `tools/build_sft_sets.py seal --attestation sft_acceptance/a7/attestation.json --date YYYY-MM-DD` and not with `--corrections/--filled`. The two input modes cannot be combined. The refusal conditions above still hold, with "the same corrections" read as "the same attestation record": the build report and the blocklist MANIFEST must both carry its sha256. The attestation record must match `tools/sft_a7.py`, `a7/mt_mode_record.json` and `a7/cs_frames_accepted.json` byte for byte. Added fields: `addendum7` (amendment string, addendum sha256, attestation, MT-mode record, CS-frame record, eval fix-log and fix-module sha256, mode FULL with its basis and the pre-registered reading, per-group kept/dropped counts, dropped ids, thresholds on the kept n). `human_inputs` adds `main_packet_filled: false` plus the sha256 of the main packet, the returned spot-check, `rated_items.json`, `cs_frames.json` and the attestation. `code_sha256` adds `tools/sft_a7.py`. `rfc` = "RFC-0005 (+ Addenda 1-7, Addendum 6 Note 1)".

## 13. Addendum 2 (`rfcs/RFC-0005-ADDENDUM-2.md`, sha256 `5e2fd05d...`) R3 (d), (e), (j)
1. **One scorer (R3 d).** `graders/sft_accept.py` 1.1.0 exposes `score_first_turn(new_ids, tk, *, tools, behaviour, gold, alternatives, cues, fmt, stop_id, text)` (public API v1) and `f2_cut(text)`. `score_tool` (set T) calls the same function per item. Dev metrics call it too, so dev and set T share one scorer. infra's dev classes map `no` -> `nocall`, `clarify` -> `missing`. Dev clarify items have no cue strings; for them the function returns `t3_no_cue` (no call and the turn ended with id 12) and `t3 = None`, and dev reports `t3_no_cue` as the sealed definition without the cue part. Selection (5.4) uses pooled T2 on call-needed items only. The file holds no item text, so the orchestrator may hand a byte copy to infra (`state/handoff/sft_scorer/`). Its sha256 is the seal record's grader sha, and dev prints it.
2. **F2 cut (R3 e).** The decoded plain-text reply (ids < 512 removed) is cut at the first match of `\n\s*(System|User|Assistant|Tool result):`. The F2 prompt ends with `Assistant:` with no newline, so the first generated line continues the assistant line and is never a cut point. The call is parsed from the text before the cut by `parse_call_text`. This is identical on dev and set T.
3. **Set-T decoder (R3 j).** Both the base floor (the section-6 arm chosen on dev) and every SFT model use the pinned reference decoder `drago_model.generate.generate_chat(mode="greedy")`, batch 1, fp32, at most 256 new tokens. F1 uses `CHAT_STOP_IDS` / `CHAT_SUPPRESSED_IDS`, and F2 uses `PLAIN_STOP_IDS` / `PLAIN_SUPPRESSED_IDS`. The floor prompt is built by `drago_sft.evaluate.fewshot_prompt` with the chosen (format, k), and the SFT prompt is `render(..., add_generation_prompt=True)`. `batched_greedy` is not used on set T. The reasons: set T is small (250 first turns plus 75 T4 continuations per model), the reference decoder is the one already pinned, and ties cannot then differ between floor and SFT. The seal record pins `generate.py` and the `evaluate.py` sha256 (for `fewshot_prompt` only).

## 14. v1.1.1 (2026-12-25, after the NLLB drafts, before any human correction or model output on any item)
No check definition changes. Recorded when the drafts were merged.
1. **Drafts merged.** `sft_acceptance/mt/sft_eval_mt_drafts.json` (sha256 `1ff40c264df16f124dceeea2c74a0dd130443d0daf6ca53f76e6584cfaf733da`), job sha256 `df9184d8...`, equal to the job the builder makes from `mt/mt_input.jsonl` (`b93e711c...`, 275 segments; all 275 have 2 non-empty hypotheses). The builder's notebook job keeps `version` 1.0.0 so this job stays reproducible.
2. **S5 controls: no heading shown as a Twi sentence.** Five control passages (S5C-04, -10, -11, -12, -16) were numbered list entries of a curriculum section (`5. Kundum Afahyɛ: Ahantafoɔ ne ...`). Their list number was already outside the span; the heading label before the colon was not. The label is now removed for display (the passage starts at the sentence after it), and a raw-line heading screen runs on every span. No other control changes; the 20 requests are unchanged. No rater has seen any control reply and no model output exists on any of them. The pre-fix spans stay in the `sft_s5_controls` blocklists, so the lists only grow. Reply length after this change: see `build_report.json` (`s5_reply_tokens`).
3. **Blocklists.** The builder no longer copies into `state/handoff/`; the orchestrator copies the directory.
4. **27 Dec packet.** Drafts merged: 180 request rows (160 Twi/CS set items and 20 S5 control requests, one seeded order, no source shown) and the CS frames that exist in `src/drago_sft/data/cs_frames.json` (40; the human allowed up to 60). The 200-row MT spot-check (11.9) is a separate workbook that waits for the complete B1a v2 draw list; the packet holds a placeholder sheet.

## 15. v1.3.0: RFC-0005 ADDENDUM-7 (2026-12-26, after the spot-check return, before assembly, sealing, training or any model output)
Authority: `rfcs/RFC-0005-ADDENDUM-7.md` (sha256 `8c4a06f2edc2d37f92d1e842fd584f6d1d19a21b50e29c816b1f831a9d23a50a`), approved by the human on 2026-12-26 (`state/verification_state.yaml` audit_log, `human_approval`). This section defines no check thresholds beyond the ADDENDUM-7 R4 rate rule. S1-S5, T1-T4, the decoding, the seeds, S5 and its sheets A/B are unchanged.

**Amendment string, verbatim:** `RFC-0005-ADDENDUM-7 (2026-12-26, after the spot-check return, before assembly, sealing, training or any model output): spot-check per-row 34 YES / 1 NO / 165 blank (pre-registered reading 34/200 -> USER-ONLY); the 165 blanks recorded YES by the reviewer's attestation (199/200 -> FULL) only as a human-approved protocol deviation from ADDENDUM-4 A3, disclosed in main text; threshold 150/200 unchanged; error A (Wɔa-/Wobetumi/Wubetumi where the English is a subjectless self-report or first person) fixed by a closed prefix table in assistant turns of all mt_nllb records and eval drafts; error B (structure-token mismatch) restored from the English span when pure, else item dropped (>10% of a stratum or dev cell dropped = stop); an automatic gate replaces the human fix sample; sets T/C Twi/CS = draft_1 + fixes A/B, items failing gold-value/placeholder checks dropped, count thresholds kept at the same rate of the kept size, a group under 75% of plan = not tested; 40 CS frames accepted by attestation; S5 and the ship rule unchanged; if not approved: USER-ONLY (ADDENDUM-2/R1), CS strata dropped, Twi/CS eval groups not tested.`

**Disclosure note (R6; for the seal notes, the model card and the paper; numbers only through `paper/metrics.tex` macros).**
- Human review of the Twi data and of the Twi/CS evaluation items was done by **one native-speaker reviewer, who is the project owner and the author**. There was no second reviewer and there is no agreement figure. Never write "no human rating" or "unsupervised", and never call individual items "human-verified".
- MT spot-check: 200 items were drawn by seeded hash. 35 rows have per-row records (34 acceptable, 1 not). Asked afterwards, the reviewer attested that the other 165 were read and acceptable. The pre-registered rule counted unrecorded rows as unacceptable, which gives 34/200 and the user-only mode. FULL mode was used **as an approved protocol deviation**. This statement goes in the main text next to the mode.
- The Twi/CS evaluation items (sets T and C) and the S5 control requests are NLLB drafts (draft_1). The same reviewer reviewed and accepted them; they were not edited item by item. The R2 fixes were applied, and items that failed the automatic checks were dropped (counts below). **Known bias:** the Twi evaluation text is MT-style Twi, like the Twi training text, so Twi/CS scores may be higher than they would be on natural Twi. S5 (native rating of the model's replies) is the check that is not subject to this bias.
- Errors A and B were found by the reviewer and corrected by a deterministic rule: written from the reviewer's instruction (A), or restored from the English source or dropped (B). The corrected lines were not re-read one by one. The 40 CS frames were reviewed and accepted by the same reviewer.

**15.1 Records (hashes, counts and dates only; `sft_acceptance/a7/`, written by `build_sft_sets.py a7-record`, which checks every input sha256 and recomputes the tally from a scratch copy of the returned workbook).**
- `mt_mode_record.json`: mode FULL; the basis; the pre-registered reading (34/200, USER-ONLY); the attestation reading (199/200); the per-row records (35 rows: 34 YES, 1 NO M189; 165 blank in two runs); per-stratum YES (descriptive); W = 35; returned workbook `79f3ad50...`, key `781eb48f...`; `rated_items.json` `606ba9b8...` (n = 200, unchanged); the R3 robustness figure (174/200 if all 25 error-A tool rows were NO); the amendment string.
- `cs_frames_accepted.json`: `src/drago_sft/data/cs_frames.json` (`9dff1cd9...`), all 40 frame ids accepted, none rejected (assembly: `--rejected-frames none`). No frame template contains a structure token, so fix B has nothing to act on.
- `attestation.json`: the sha256 of the addendum, the returned spot-check, its key, `rated_items.json`, the unfilled main packet (`c8dae8bd...`) and its key (`887a0143...`), and `cs_frames.json`; the two records above; the fix module (`tools/sft_a7.py`) sha256 and its self-test result.

**15.2 Fixes A and B on the eval drafts (`tools/sft_a7.py` 1.0.0, implemented from the addendum text by the statistician; infra's `src/drago_sft/data/mtfix.py` is not used: it predates the addendum and applies other rules).**
- **Segments.** The alignment unit is the NLLB input segment of the eval job (`mt/mt_input.jsonl`). Comparisons are made on the final text: the restored Twi user turn against the English user turn; each free-text value, each cue and each CS Twi part against its own English segment; each set-C prompt and each control request against its English.
- **Fix A** applies to assistant-side Twi only, which in these sets means the Twi T3 cue strings. Twi user turns, prompts and control requests are user-side and are never changed. Table (only the prefix changes, case kept):

| Row | English trigger | Twi segment start | Replacement |
|---|---|---|---|
| A1 | subjectless self-report line, or "I've" / "I have" | `Wɔa` + stem | `M'a` + stem |
| A2 | "I can" / "I could" / "I'm able" | `Wobetumi` / `Wubetumi` | `Metumi` |
| A3 | "I will be able" / "I'll be able" | `Wobetumi` / `Wubetumi` | `Mɛtumi` |

  Operational reading, recorded: a line is "subjectless" if it has at most 6 words, its first word is not a pronoun or determiner (I-forms, you, your, he, she, it, they, we, there, my, our, his, her, its, their, this, that, these, those, the, a, an, someone, everyone, nobody), and no word from {you, your, he, she, it, they, we, there} occurs in it. The Twi prefix match is case-insensitive at the segment start.
- **Fix B** applies to all Twi. Structure tokens are `[ ] { } ( ) < > | = + - * / ^ _ $ \` and backtick, plus numbers. Numbers follow the section 6 (T4) rule: `\d+(?:[.,]\d+)*`, commas between groups of 3 digits are thousands separators, and values are compared as decimals. A segment is restored only if the English span (first to last structure token) holds no word of 2 or more letters and the Twi holds the same numbers in the same order (at least one). The Twi text from the first to the last of those numbers is then replaced by the English span, and the two token sequences must then be equal. Anything else drops the item.
- **Gate.** (i) Self-test on synthetic cases (only the prefix or span changes); it is recorded in `attestation.json`. Real flagged segments on the eval drafts: 0 for A (no segment starts with a table prefix) and 2 for B (both dropped, none restored). Every one is logged in `a7/eval_fix_log.jsonl`. (ii)/(iii) are re-checked on the final text as sealing check 13.
- **Item checks (R4 item 2).** Gold-value check = the check-3 rule (enum, format, or a verbatim substring of the Twi/CS user turn). The R4 clause "or an allowed alternative" is computed and reported: it would keep 0 of the dropped items. Placeholder check = every protected value of the English source and every free-text value appears verbatim in the user turn. This decides the 9 plain-translation fallback items (R4 item 3): 7 kept, 2 dropped.

**15.3 Kept and dropped (sealed with the sets; ids in `build_report.json` `addendum7.dropped`).**

| Set-group | Planned | Kept | Dropped | Status |
|---|---|---|---|---|
| T-EN | 150 | 150 | 0 | tested |
| T-TW | 60 | 56 | 4 (T-TW-011, -030, -049: gold value / placeholder; T-TW-058: fix B) | tested |
| T-CS | 40 | 40 | 0 | tested |
| C-EN | 100 | 100 | 0 | tested |
| C-TW | 40 | 40 | 0 | tested |
| C-CS | 20 | 19 | 1 (C-CS-012: fix B) | tested |
| S5 controls | 20 | 20 | 0 | (S5 unchanged) |

- Set T after drops: TW call 36 (planned 39), no-fit 5 (planned 6), no-call 6, missing 9; Twi+CS call-needed items 62 (planned 65); T3 pool 86 (25 no-call, 24 no-fit, 37 missing); T4 75 (EN 45, Twi+CS 30; no T4 item dropped).
- P016, P093 and P122 (T-TW-030, -011, -049) failed in draft_1 and are dropped, as R4 item 2 requires.
- **Both fix-B drops are word-internal hyphens in the English source (a hyphenated English compound rendered as one Twi word or a phrase), not broken arrays or formulas.** Under R2 as written the hyphen is a structure token, so the items are dropped. The drop is conservative, and this note records that the detector, not the MT, triggered it. For the training-side B3 stop rule this pattern is a known detector risk (reported to the orchestrator; not a ruling here).
- No group is under 75% of its plan, so no group is "not tested".

**15.4 Count thresholds on the kept n (R4, same rate, strict rounding).** S3 broken and copied each at most floor(0.05 x 159) = **7** (was 8/160). S4 Twi at least ceil(0.85 x 40) = **34** of 40; EN at least ceil(0.95 x 100) = **95** of 100. T1-T4 are rates (T2 Twi+CS denominator 62; T3 denominator 86). S5: the 40 replies are those of the 40 kept set-C Twi items, as section 4 says.

**15.5 S5 control requests.** The 20 requests were rows of the unfilled main packet. They are draft_1 accepted by the same attestation (audit_log 2026-12-26: "main packet draft_1 accepted by attestation"), with fix B (user-side, so no fix A). The replies are the human-written source passages and are unchanged. This is the statistician's application of ADDENDUM-7 Evidence 5 and the rule "S5, its controls ... unchanged". R4 names only sets T and C, so the research-director may confirm this reading.

**15.6 Blocklists.** Re-exported from the built sets (kept items, the Twi control requests added). The lists only grow: dropped items stay covered by the MT-draft and English-source lists and by the carried entries of the previous export.

## 16. v1.4.0: RFC-0005 ADDENDUM-8 (2026-12-26, before real assembly, training, any model output or any scoring)
Authority: `rfcs/RFC-0005-ADDENDUM-8.md` (sha256 `78f4d88dbb9cfa68c1acbd7f20f2b41e820c8073b61d52f3fcea83aaa3270d77`) R1, R2, R4, R5, R7 and R8. `rfcs/RFC-0005-ADDENDUM-8-NOTE-1.md` (`530e0abd65403794e710afe3cc24a34e635e7320ff543e6c9430765b76b0ed73`): its readings live in the pinned code, so no new eval work. `rfcs/RFC-0005-ADDENDUM-8-NOTE-2.md` (`8f2bb6f6949f7479a618bc9239284e5b119e907a0335285c0069fecb1dd909a0`, option A): segments are joined only while an English `[`, `{` or backtick is open, which is what the pinned code does. No threshold changes and no declared deviation. Sections 15.1 (records), 15.4 (rate rule) and 15.5 (control requests, confirmed by ADDENDUM-8 R7) stay in force; this section replaces the fix rule of 15.2 and the counts of 15.3.

**Amendment string, verbatim:** `RFC-0005-ADDENDUM-8 (2026-12-26, after the ADDENDUM-7 R2 dry-run BUILD STOP, before real assembly, training or any model output; via the pre-registered A7 B3 detector-fault route): fix B redefined once as span checks K1 code verbatim, K2 data-literal skeleton, K3 bracket counts, K4 formulas verbatim (whitespace-free), K5 number lists, K6 parenthesis balance, K7 table pipes, K8 exact numbers in tool items only; hyphens, markdown and prose numbers are not structure; restore only for pure K2/K4/K5 spans, else drop; 10% stop unchanged; fix A row "I've/I have -> M'a-" removed and Wɔa- + me left unchanged; self-report list frozen; sets T/C and S5 control requests re-sealed under the same rule (c2bbe791 superseded before scoring); "Here you go -> Ma w'ani nnye" left and disclosed; no threshold changed; a further stop allows only USER-ONLY, dropping CS strata or KILL, never a second detector.`

**16.1 Fix code (one rule for training, dev and eval).**
- `tools/sft_mtfix_a8/` holds byte copies, taken from `state/handoff/sft_mtfix/`, of `src/drago_sft/data/mtfix.py` (`29a979661ab3a9342ba6ee3f73b1115dac68713594e5610041ad1522af77cc8e`), `mt.py` (`ee9e10a112ad258bcde4cb69eadd6972ba382efcc6812b56b593a1874229501d`) and `common.py` (`f279c574b1392a3977e399287b8d93d2406a9aa4670d029a2d0368d6b918ad96`). A package `__init__.py` is added so their relative imports work unchanged. The builder refuses to run if any copy differs from its pin.
- Entry points: `fix_person(en, twi)` on assistant-side Twi (the T3 cues), then `fix_structure(en, twi, tool)` on every Twi segment. `tool=True` for every set-T segment (user turn, free-text values, cues, CS Twi part); `tool=False` for set C and the S5 control requests (chat). A segment that still fails a check drops its item (ADDENDUM-7 R4).
- Gate (ii)/(iii) on the final text (check 13): `person_left == 0` on assistant-side segments, and `fix_structure` finds nothing broken and nothing to restore.
- `tools/sft_a7.py` is **retired** for fixes A/B. It is kept only because the superseded seal names it.

**16.2 Kept and dropped (ADDENDUM-7 R4 checks unchanged).**

| Set-group | Planned | Kept | Dropped | Status |
|---|---|---|---|---|
| T-EN | 150 | 150 | 0 | tested |
| T-TW | 60 | 57 | 3 (T-TW-011: gold value, placeholders, K8; T-TW-030: gold value, placeholders; T-TW-049: gold value) | tested |
| T-CS | 40 | 40 | 0 | tested |
| C-EN | 100 | 100 | 0 | tested |
| C-TW | 40 | 40 | 0 | tested |
| C-CS | 20 | 20 | 0 | tested |
| S5 controls | 20 | 20 | 0 | (S5 unchanged) |

- Fix A changed 0 segments; `A_skipped_me_object` = 0. Fix B restored 0 segments. 1 segment failed (K8, in T-TW-011, which the gold-value and placeholder checks drop anyway).
- Set T: TW call 36, no-fit 6, no-call 6, missing 9. Twi+CS call-needed 62; T3 pool 87 (25 / 25 / 37); T4 75 (EN 45, Twi+CS 30). Of the 9 fallback items, 7 are kept and 2 dropped.
- **Item diff against the superseded seal c2bbe791:** T-TW-058 and C-CS-012 are restored to the sets (both had been dropped only for intra-word hyphens). Nothing is newly dropped. The S5 control requests are unchanged and none is dropped.

**16.3 Thresholds on the kept n (ADDENDUM-7 R4 rate rule).** n_C = 160, so S3 broken and copied are each at most floor(0.05 x 160) = **8**. S4 Twi at least ceil(0.85 x 40) = **34**; EN at least ceil(0.95 x 100) = **95**. T1-T4 are rates (T2 Twi+CS denominator 62; T3 denominator 87). S5: the 40 kept set-C Twi items.

**16.4 R5 (descriptive only).** 14 of the 113 MT spot-check tool rows contain "Ma w'ani nnye" (8 twi_tool, 6 cs_tool; 14 occurrences). 4 of these rows have a per-row YES and 10 are in the attested blank runs. The eval items contain 0 occurrences. Record: `sft_acceptance/a8/here_you_go_spotcheck.json` (row ids and counts only).

**16.5 Seal.**
- Command: `build_sft_sets.py seal --attestation sft_acceptance/a8/attestation.json --date 2026-12-26`.
- The A8 attestation carries the same human inputs as the ADDENDUM-7 record, with byte-identical MT-mode and CS-frame records, plus `fix_rule: A8` and the fix-code pins. The seal refuses a non-A8 attestation.
- The seal's `addendum7.addendum8` block records the supersession and the item diff.
- The superseded seal and every file it names are archived unchanged under `sft_acceptance/superseded/seal_c2bbe791/`.
- Blocklists are re-exported grow-only.

**16.6 Wording (ADDENDUM-8 R8.2, replaces ADDENDUM-7 R6 item 3).** Errors A and B were found by human review by one native-speaker reviewer (project owner). A was corrected by a deterministic rule written from the reviewer's instruction. B was handled by a span-based structure check (code, data literals, formulas, number lists, brackets, tables; numbers exactly in tool turns): restored from the English when the structure was pure, otherwise the item was dropped. Both detectors are reported: the first, token-based one stopped the build by its own pre-registered limit, and it was replaced once, before any training. The corrected lines were not re-read one by one. Never write "no human rating".

**16.7 NOTE-2 (descriptive only; no effect on the sealed sets).** Among the 177 kept Twi/CS items and S5 control requests, **0** have an English parenthesis that spans two sentences, so **0** would fail K6 under parenthesis joining.
