# WAEC Akan past papers: data-source inventory (retrieved 2026-12-05)

Detail: `literature/data_sources/wassce_bece_akan.tsv`. Queries: `literature/prisma_log.data_sources.json`. Copyright holder of all exam content: WAEC (Ghana). Kuulchat Media, PASSCO and Word Publishers hold only their typed copies/solutions. Spot-checking of answers was NOT possible: no answer key was visible on any fetched page, and the PDFs could not be decoded by the fetch tool.

## Coverage (exam x variety x years found)
| Exam | Asante Twi | Akuapem Twi | Fante |
|---|---|---|---|
| BECE questions (typed web, Kuulchat) | 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2015, 2011, 2010, 2008-06 (+18 sittings 1990-2005) = 29 | 2022, 2021, 2020, 2018, 2017, 2016, 2015, 2014, 2012 (+19 sittings 1991-2009) = 28 | none |
| BECE with answers, free | PASSCO 2019-2021 (30 pp typed file, not opened) | none confirmed (Word Publishers 2020 free but password-gated) | none |
| BECE with answers, paid/gated | Word Publishers 2019, 2020; Kuulchat solutions premium | Word Publishers 2019, 2020, bundle 2000-2021 | none |
| BECE questions, paid PDF/Word | 2000-2021 incl. private 2018, 2021 | 2000-2021 | 2001-2021 excl. 2004 (only Fante source) |
| WASSCE papers | none found | none found | none found |
| WASSCE Chief Examiners' reports (Languages) | 2011-14, 2016-19 (Kuulchat mirror, free born-digital PDF); waecgh.org lists 2017, 2020, 2021, 2023-25 | same files | same files |
| WASSCE sample questions + scheme | MySchoolGist PDF (not fetched, year unknown) | same | same |

No Nov/Dec private-candidate WASSCE Akan papers found. BECE private papers exist only as Word Publishers paid items.

## UPDATE 2026-12-05: FREE solutions found (Wiseman's Education Site, wisemaneducationsite.blogspot.com)
Asante Twi BECE, typed HTML, "SHOW ANSWER" toggles, no login/payment, unattributed (answer_source unknown). Years and answered items: 2009 P1 40; 2010-2014 P1 40 + P2 comprehension 10 + lexis 20 = 70 each (composition has no model answer); 2015-2018 P1 40 each (P2 not answered); 2019 P1 39 (item 31 blank). Total free-answered: 439 MCQ + 150 P2 items, 11 years. Akuapem and Fante: no free answers found anywhere (wordpub only paid for 2019/2020; other free pages questions only). Kuulchat 2021-2024 and older pages: MCQ keys and theory solutions premium-gated (checked 2021, 2022, 2023, 2024). WASSCE: still no Twi papers or answers. Mock schemes (ghanaeducation.org Drive links; mickinetsystems Danso PDF) are mocks, undecodable.
Spot-check (5 per page, Twi): 2019 "Ahemfie nnipa no nyinaa sahene ne hwan?" B Gyaasehene (plausible); "Ɔbarima a wɔwo no Yawoada mmrane ne ……." A prɛko (plausible, Yaw = Preko); "Akanfoɔ nnabuo mu no, akwasidɛɛ si mpɛn ahe wɔ afenhyia baako?" B nkron (plausible, 9 per year); "Antoakyire ... botaeɛ titire" A ahweyie and "Ɔhene biara wɔ ne mpanimfoɔ ... frɛ wɔn" C Atenanekonnwa (not verifiable without options/official key). 2018 "Edin ... ɔkanni ba biara di kan nya" B Kradin (plausible); 2015 "Wo wɔfa maame yɛ wo deɛn?" A Nana (plausible). No contradiction found, but none verified against an official key: use as provisional keys requiring native review. MySchoolGist TWI-ASANTE.pdf is titled "SCHEME OF EXAMINATION" (syllabus), not an answer scheme; earlier "scheme" claim corrected.

## Format and OCR
Kuulchat, PASSCO HUB: typed HTML, so no OCR; Twi characters (open e, open o) appear present in quoted items. Word Publishers/PASSCO files: PDF/Word, typed per site text; scan status not verified. Kuulchat 2019 report: born-digital by PDF structure. Scribd items are login-walled. Expect no OCR for BECE; possible OCR for MySchoolGist.

## Answer keys
Official keys/marking schemes: none located for BECE Akan. Chief Examiners' reports give expected-answer commentary only. Every "answers" source is unattributed (official vs teacher unknown). Kuulchat hides MCQ keys and theory solutions behind premium login. Plan to build keys by native-speaker scoring, using PASSCO/Word Publishers answers as a cross-check only.

## Existing benchmarks and overlap
- AfriMMLU (Masakhane, HF): Twi included; 500 test/25 dev/83 val per language, 5 subjects, translated from MMLU, Apache-2.0. No overlap with WAEC content.
- Afri-MCQA (arXiv 2601.05699): 537 Akan/Twi image-grounded cultural MCQs, written by native speakers, CC BY-NC 4.0. No overlap.
- Belebele: no Akan/Twi (README table). Uhura: no Twi (am, ha, nso, sw, yo, zu). IrokoBench page fetched did not list languages; Twi inclusion rests on search snippet only.
- AfriQA Twi: 1,221 questions (via MargEmbed-Akan snippet), retrieval QA, not exam-based.
- No exam-derived Akan benchmark found on arXiv/HF searches (3 web searches).

## Recommended inputs for evaluation-statistician
- Feasible held-out set: BECE Asante Twi 2022-2024 (3 yrs x 40 MCQ = 120 MCQ) plus Akuapem 2020-2022 (up to 120 MCQ); 2019-2021 Asante has free answers for cross-check. Exclude older years if contamination risk (Kuulchat, Word Publishers copies are public and likely in web crawls); recent years are not safe either, so run contamination check.
- Theory: 34 sub-items/yr (composition 4, comprehension 10, lexis 20). Comprehension, translation and composition need native scoring; language-and-usage items can be rubric-scored.
- Expected size: about 200-300 MCQ for Asante+Akuapem 2019-2024 before dedup; Fante has no usable free source. WASSCE has no items; use Chief Examiners' reports for qualitative design only.
- Caveat: WASSCE Twi Paper 1 and 2 are both labelled "Essay" on the timetable (snippet-derived), so no MCQ track exists for WASSCE.
