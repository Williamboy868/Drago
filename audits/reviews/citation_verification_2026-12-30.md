# Stage 9 citation verification (blind-peer-reviewer)

- Date run: 2026-12-31 (cascade report timestamp 2026-12-31T00:38:16). Updated 2027-01-01 with the human decision and the final bib.
- Scope: the 55 keys in `paper/manuscript/CITES_USED.md`
- Input: `audits/reviews/citation_input_2026-12-30.bib`, entries copied verbatim from `literature/raw_refs.*.bib`
- Tool: `uv run python scripts/lab/verify_citations.py audits/reviews/citation_input_2026-12-30.bib --out literature/verified_refs.bib`. It runs Crossref, then Semantic Scholar, then OpenAlex, then arXiv. It needs title similarity of at least 0.90, a first-author match and a year within one.
- Machine report: `literature/verified_refs.bib.report.json`
- Output: `literature/verified_refs.bib` (55 entries)
- Gate verdict artifact: `audits/reviews/stage_9_citations_100pct_live.json` (verdict PASS)
- Nothing was verified from memory. Every verdict comes from the cascade's live response or from a live fetch of the URL on 2026-12-31.

## Summary

| Verdict | Count | Method |
|---|---|---|
| VERIFIED | 52 | 50 through the cascade, plus 2 docs URLs fetched live |
| CORRECTED | 3 | docs URLs fetched live, with metadata fixed from the live page |
| FAILED | 0 | |

## Gate decision (`stage_9_citations_100pct_live`, H7): PASS

- The citation-cascade SOP passes this gate only when every key is cascade-`VERIFIED`. 5 keys are URL-only pages: `bm_bece_twi_wiseman`, `das_kasaspeech_hf`, `de_doc_cosmopedia_ds`, `de_doc_fineweb_edu` and `dm_card_finemath`. They have no DOI, arXiv ID or indexed record, so the cascade returns `NOT_FOUND` for them by design. Each was verified by a live fetch of the cited URL on 2026-12-31.
- **Human decision, 2027-01-01** (recorded in the `audit_log` of `state/verification_state.yaml`): the 5 URL-only keys count as live-verified by live page fetch, and the gate may be signed on that basis. The same entry records that the native-speaker author confirms the Wiseman's Education Site Twi items are genuine BECE past questions. The paper may say so, attributed to the author. The live page does not say this itself.
- On that basis every one of the 55 keys is live-verified. The reviewer verdict is **PASS**.
- **Final bib:** `literature/verified_refs.bib`, finalised 2027-01-01. Printed `note` fields are cut to "Accessed 2026-12-31." on the 5 URL entries and removed from all others. Checking details have moved to the non-printing field `x-verification`. Bib SHA-256: **not computed by the reviewer**, because the reviewer's Bash policy allows only `scripts/lab/verify_citations.py`. It must be computed and written to the audit_log when the gate is signed. Any later edit to the bib invalidates this verdict.
- **Signature:** not yet applied. Policy blocks `scripts/lab/sign_gate.py` for this role. Also, `sign_gate.py` only accepts a JSON artifact with `verdict` and `signed_by` fields, so the artifact to sign is `audits/reviews/stage_9_citations_100pct_live.json`, not this markdown file.

**Note on scope.** The current CITES_USED.md does not include `da_nllb2022`, which was in the earlier 42-key list. It does include `cp_pythia2023`. This run follows the current file. If the manuscript still cites `da_nllb2022`, for example for FLORES-200, that key is not verified and the gate must be re-run.

## Per-key verdicts: cascade

| Key | Verdict | Source | Matched ID |
|---|---|---|---|
| bm_afrisenti2023 | VERIFIED | crossref | doi:10.18653/v1/2023.emnlp-main.862 |
| bm_arc2018 | VERIFIED | semantic_scholar | arXiv:1803.05457 |
| bm_asantetwisenti2025 | VERIFIED | crossref | doi:10.1016/j.dib.2025.111460 |
| bm_hellaswag2019 | VERIFIED | crossref | doi:10.18653/v1/p19-1472 |
| bm_irokobench2025 | VERIFIED | crossref | doi:10.18653/v1/2025.naacl-long.139 |
| bm_lambada2016 | VERIFIED | crossref | doi:10.18653/v1/p16-1144 |
| bm_piqa2020 | VERIFIED | crossref | doi:10.1609/aaai.v34i05.6239 |
| bm_sciq2017 | VERIFIED | crossref | doi:10.18653/v1/w17-4413 |
| bm_sib2002024 | VERIFIED | crossref | doi:10.18653/v1/2024.eacl-long.14 |
| bm_winogrande2020 | VERIFIED | crossref | doi:10.1609/aaai.v34i05.6399 |
| cp_gluvariants2020 | VERIFIED | semantic_scholar | arXiv:2002.05202 |
| cp_gqa2023 | VERIFIED | crossref | doi:10.18653/v1/2023.emnlp-main.298 |
| cp_minicpm2024 | VERIFIED | crossref | doi:10.52202/087200-0249 |
| cp_mobilellm2024 | VERIFIED | openalex | W4392181736 |
| cp_pythia2023 | VERIFIED | openalex | W4362655426 |
| cp_qknorm2020 | VERIFIED | crossref | doi:10.18653/v1/2020.findings-emnlp.379 |
| cp_rmsnorm2019 | VERIFIED | openalex | W2970903692 |
| cp_smollm2_2025 | VERIFIED (sim 0.931) | crossref | doi:10.52202/087201-0130 |
| da_adelani2022mafand | VERIFIED | crossref | doi:10.18653/v1/2022.naacl-main.223 |
| da_azunre2021contextual | VERIFIED | semantic_scholar | arXiv:2103.15963 |
| da_azunre2021parallel | VERIFIED | semantic_scholar | arXiv:2103.15625 |
| da_gyamfi2026ghananlp | VERIFIED | openalex | W7138720653 |
| da_imani2023glot500 | VERIFIED | crossref | doi:10.18653/v1/2023.acl-long.61 |
| da_issaka2024ghanaian | VERIFIED | semantic_scholar | arXiv:2405.06818 |
| da_kargaran2023glotlid | VERIFIED | crossref | doi:10.18653/v1/2023.findings-emnlp.410 |
| da_kreutzer2021quality | VERIFIED | semantic_scholar | arXiv:2103.12028 / doi:10.1162/tacl_a_00447 |
| da_kudugunta2023madlad | VERIFIED | crossref | doi:10.52202/075280-2940 |
| da_penedo2025fineweb2 | VERIFIED | crossref | doi:10.52202/087201-0391 |
| da_yu2026afrique | VERIFIED | crossref | doi:10.18653/v1/2026.acl-long.267 |
| das_diack2026waxal | VERIFIED | openalex | W7127586275 |
| de_babylm2023findings | VERIFIED | arxiv | 2504.08165v1 |
| de_bordt2024 | VERIFIED | semantic_scholar | arXiv:2410.03249 |
| de_cobbe2021gsm8k | VERIFIED | arxiv | 2110.14168v2 |
| de_contam2024 | VERIFIED | openalex | W4404370628 |
| de_fineweb2024 | VERIFIED | crossref | doi:10.52202/079017-0970 |
| de_lee2021dedup | VERIFIED | crossref | doi:10.18653/v1/2022.acl-long.577 |
| de_tinystories2023 | VERIFIED | openalex | W4376652984 |
| de_warstadt2020blimp | VERIFIED | crossref | doi:10.1162/tacl_a_00321 |
| dx_buzaaba2025lugha | VERIFIED | openalex | W4417244083 |
| dx_chung2023unimax | VERIFIED | openalex | W4366460421 |
| dx_foroutan2025revisiting | VERIFIED | arxiv | 2510.25947v1 |
| dx_jeha2026mix | VERIFIED | openalex | W7161123326 |
| dx_muennighoff2023dataconstrained | VERIFIED | semantic_scholar | arXiv:2305.16264 |
| dx_tonja2024inkuba | VERIFIED | openalex | W4402952891 |
| lp_dehghani2018ut | VERIFIED | openalex | W2866343820 |
| lp_zhu2025ouro | VERIFIED | arxiv | 2510.25741v6 |
| st_micikevicius2017mixed | VERIFIED | openalex | W2763421725 |
| tk_foroutan2025parity | VERIFIED | crossref | doi:10.18653/v1/2026.acl-long.342 |
| tk_petrov2023unfair | VERIFIED | crossref | doi:10.52202/075280-1608 |
| tk_sennrich2016bpe | VERIFIED | crossref | doi:10.18653/v1/p16-1162 |

## Per-key verdicts: URL-only docs (cascade NOT_FOUND, checked by live fetch 2026-12-31)

| Key | Verdict | URL fetched | Finding |
|---|---|---|---|
| bm_bece_twi_wiseman | CORRECTED | https://wisemaneducationsite.blogspot.com/p/twi-2015.html and site homepage | The page is live, titled "Twi 2015", subject Ghanaian Language and Culture (Asante Twi), with past questions (Paper One has 40 MCQ items with answers). The page itself names neither BECE nor WAEC. The homepage addresses "BECE Students", and WAEC appears nowhere on the site. The title was corrected so it does not claim BECE on the page's authority. The bib no longer mentions WAEC. BECE provenance now rests on the author's attestation (human decision 2027-01-01). The sidebar's 2010 and 2011 links point to `twi-2011.html` and `twi-2011_22.html`, so check year labels if those pages were scraped. |
| das_kasaspeech_hf | VERIFIED | https://huggingface.co/datasets/ghanaopenai/Ghana_English-Twi_Code-switching_Speech | Live. Title, author (Dotse, Kenneth) and year 2026 match the card's own citation block. Licence apache-2.0. The repository is a duplicate of `Kennethdot/...`, and the card's citation uses that original URL. |
| de_doc_cosmopedia_ds | CORRECTED | https://huggingface.co/datasets/HuggingFaceTB/cosmopedia | Live, licence apache-2.0. The live total is 31,064,744 rows, which contradicts "26.07M rows" in the raw title. The row count was removed. Authors and year 2024 were added from the card's citation block. |
| de_doc_fineweb_edu | CORRECTED | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | Live, licence odc-by, DOI 10.57967/hf/2497 shown on the page. The `doi` field was added from the page. |
| dm_card_finemath | VERIFIED | https://huggingface.co/datasets/HuggingFaceTB/finemath | Live, licence odc-by. FineMath-3+ is 34B tokens and FineMath-4+ is 9.6B tokens, both matching the raw note. The card's citation points to SmolLM2 (arXiv 2502.02737). |

## Advisory findings (no blocking defect, nothing changed in the bib's bibliographic fields)

1. `cp_smollm2_2025` passed at title similarity 0.931 only. The Crossref record (doi:10.52202/087201-0130) has the published title "SmolLM2: When Smol Goes Big — Data-Centric Training of a Fully Open Small Language Model". The bib keeps the arXiv title.
2. Published versions exist for several entries the bib cites as arXiv preprints: `de_lee2021dedup` (ACL 2022), `tk_sennrich2016bpe` (ACL 2016, bib year 2015), `tk_foroutan2025parity` (ACL 2026), `da_yu2026afrique` (ACL 2026), `da_kreutzer2021quality` (TACL), `da_imani2023glot500` (ACL 2023), `da_kargaran2023glotlid` (Findings EMNLP 2023), and `cp_gqa2023` and `cp_qknorm2020` (EMNLP / Findings).
3. Many entries keep truncated author lists ("and others"). The cascade checks only the first author.
4. `de_babylm2023findings`: the key says 2023 but the entry year is 2025 (arXiv 2504.08165, confirmed live).
5. During the run Semantic Scholar returned network failures for the 5 docs queries only. No verdict rests on a failed lookup.
