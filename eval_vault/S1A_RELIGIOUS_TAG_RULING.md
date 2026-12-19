# Statistician ruling: religious tagging of s1a, infra interpretations, W1 documents (2026-12-18)

Follows `MAINRUN_138M_RULING.md`. No model has been scored. This ruling signs no gate.

## 1. Religious tagging gap: option (b), then (a) per source. Not (c).
The human may run the s1a build as it is. The 8-shingle signal is added in the s1a scan step.

**Measurement**, for **every** s1a source, not only the three named:
- Build the index from the 8-shingles of all s1 **train** documents with `domain: religious`. This covers AKA1905 and the other IA religious books plus the religious web pages of FineWeb2 Twi/Fante. Use the same tokenisation and normalisation as the Stage-1 detector.
- A s1a document is **Bible-overlapping** if at least **20%** of its 8-shingles are in the index. That is the same 20% fraction as the near-duplicate rule.
- Report per source: documents and tokens scanned; Bible-overlapping documents and tokens; their share of the source's tokens; and the share already tagged religious by the detector.

**Decision rule, fixed now:**
| Bible-overlapping tokens not already tagged, as a share of the source's tokens | Action |
|---|---|
| more than 2% | Source goes into `force_religious_sources` (option a): every stratum religious, min(8, class cap) epochs, counted in the religious cap of at most 10% of Akan |
| 2% or less | Source stays as built |

In both cases the text_hash of every Bible-overlapping document goes into a **release-removal list**, kept by the orchestrator. It is removed with the other tagged sources before any public release of data or weights.

If forcing a source makes R5 (religious at most 10% of Akan per phase) bind, the loader trims religious tokens as the recipe already does. **The cap is not raised.** The printout reports how much was trimmed per source.

**Known limit, for the paper.** The index holds the 1905-style Bible and web religious pages. Wording of the JW New World Translation (NWT) that never appeared in s1 web text can escape it. Option (c) has the same blind spot, at the cost of a rebuild, so (c) is rejected. The paper reports s1a religious shares as "detected, lower bound".

## 2. Infra interpretations: all confirmed
| Item | Ruling |
|---|---|
| R4 | Confirmed: "recipe value" = the plan's run-wide Akan share before excluded strata are renormalised. The 5% relative band absorbs the renormalisation (excluded strata at most 0.1%) |
| R3 | Confirmed: min(3.0B, 62 x 0.598 / 8.12 = 4.57B) = **3.0B** |
| R8 | Confirmed strict: any English stratum above 1.0 epoch is FAIL (floating tolerance 1e-9 only) |
| R11 | Confirmed: over all tag-eligible documents in the realised sample, counted by documents |
| Wikipedia template proxy | Confirmed: the first 8 token ids after bos stand in for the first 8 words. Exclude any tag id if one is present. Threshold unchanged (20 or more articles share the prefix; more than 30% of articles means Wikipedia goes to the web class) |

## 3. W1 fixed documents: delivered
- File: `eval_vault/specs/w1_fixed_docs.json`, format `{"docs": [[token ids], ...]}`, **sha256 `4a347fbf208bedb427083edd64d42c22386dbaa3ee49a6f29255ce2e65523641`**.
- Size: 20 documents, 14,426 ids.
- Metadata (locators, sources, blocks, selection rule): `eval_vault/specs/w1_fixed_docs.meta.json`.
- Builder: `eval_vault/tools/build_w1_docs.py`.
- Selection was fixed before any model was scored:
  - All 20 are s1 held-out **val** documents (manifest f6dbce77...), non-religious, at least 128 ids. Pinned drops and repeated text are excluded.
  - 10 English (fineweb_edu s3 6, s2 4); 6 block T (fineweb2_twi 2, ia_akan 2, moe asante 2); 4 block F (fineweb2_fat 3, moe fante 1: only one unique val document exists).
  - Ids are stored bos ... eos and truncated to the first 1,024.
- The documents are val text, which the trainer already reads for E1. **The orchestrator copies the file to `state/handoff/w1_fixed_docs.json` for Pod C.** The loader checks the sha above.
- The same file serves the fp16 conversion check (0.1% relative) and W1 itself (GPU vs CPU within 1%).

## Result for the three kept sources (2026-12-19): overlap condition met
- **First pass** (orchestrator, `state/handoff/s1a_overlap/`): 0 of 4,040 documents at or above 20%.
- **Second pass** (statistician, `tools/s1a_overlap_second_pass.py`, text decoded from the s1 train shards): needed, because the first index held tagged documents only. This index holds all 1,572 tagged Akan train documents, including the 7 of ia_akan (the first pass found 6), and the 1,718 untagged Akan documents of list A and the jw.org list. The listed pages add 250,910 sampled shingles not in the tagged documents. Result: **0 of 4,040** at or above 20%; highest share 2.0% (1 of 51 shingles). Control: 752 of 752 passages from the listed pages found.
- Not testable: 170 documents have no sampled 8-shingle (very short texts).
- **The 2% rule is not triggered; no source is forced religious.** The release-removal list for these sources is empty.
- **The four marked Wikipedia documents: keep all.** The openings were read (two are complete, being stubs). 9b91b70d is an article on Sao Paulo and 7e89a849 a biography of a gospel singer with a song title. 2a022bba (42 tokens) is a stub on the Bible that cites jw.org as its reference, and e9b10e7d (40 tokens) a stub on the name of God. None matches jw.org text in the index. The two stubs may still fall to the stub filter.
- Still open for s1a acceptance: the S6-S8 output. The "detected, lower bound" wording for the paper stays.
