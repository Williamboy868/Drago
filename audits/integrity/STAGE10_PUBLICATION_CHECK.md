# Stage 10 pre-publication check: technical report, both model cards, GitHub README (RFC-0003-ADDENDUM-2 C6)

Reviewer: adversarial-auditor. Date: 2027-01-02. Integrity mode: development. Read-only review; nothing uploaded, nothing outside `audits/integrity/` edited.

## Verdict (after recheck R1, at the end): PASS. First pass: FAIL (partial).

In the first pass the paper and the base card passed. The chat card and the GitHub README needed small fixes, and one file had to stay out of the public push. R1 closes F1-F4 and assesses the exposure of the per-item review in git history as minor.

## First pass

| Surface | sha256 (recomputed) | Result |
|---|---|---|
| `paper/manuscript/sections/broader.tex`, `results.tex`, `conclusion.tex`, `checklist.tex` (item 11) | - | PASS |
| `paper/Drago-138M-technical-report.pdf` = `paper/manuscript/main.pdf` | e25327321010d93c87a0510ad157f51ea0903d495e348acac07feb607af00c6f (both files identical) | PASS (built 04:49:59, after the last source edit at 04:49:48; the text extract matches the sources) |
| `paper/metrics.tex` header | source sha256 20180cbb43b37aa70a6750d3d5d8b415229892dec9669f0352bf2da77e89b852 | PASS (canonical `version` 1.3.8 confirmed. The policy gate blocks this role from the shell on the evaluation vault, so I did not hash the canonical file again myself. Compared with HEAD, the diff of metrics.tex is the header plus added lines only: no existing macro changed.) |
| Base card `paper/manuscript/MODEL_CARD.md` | 70f66b8e100e21b4087dc098c5320f98047d7a304ab558df78f44dd5bcdc3e22 | PASS |
| Chat card `release/Drago-138M-chat-en/README.md` (+ template) | 4698f893c81d2b7cbc08529f9e505eb291ee94078f3127e1bc9897abbf9fb0ee | FAIL (F1, F2); closed in R1 |
| GitHub `README.md` | - | FAIL (F3); closed in R1 |
| Public push set | - | FAIL (F4); closed in R1, exposure assessed |

Baselines confirmed:
- The live Hugging Face cards were fetched read-only: the base README hashes to 9741206d... and the chat README to 3fa2dcf4....
- The git HEAD base card at that time was 24005d3f, which passed R3 (`STAGE10_BASE_CARD_RECHECK_R3.md`). The new base card is that card plus exactly 3 hunks: the canonical sha comment, the technical-report link, and Known issue 4.
- The chat card was HEAD (= HF 3fa2dcf4) plus one hunk in Known problem 6.

### Checks 1-7
1. **Numbers.** PASS, except F2.
   - Paper: every probe number in the paper comes from a macro (`\MetricsRgponethreeeight*`, `\ComputeRgponethreeeight*`).
   - Canonical: the canonical blocks `rgp138_base_summary`, `rgp138_chat_summary` and `rgp138_run` match the macros. Pooled n = A1..A5 + E + P = 1,149. Base: exact 1, copied 5. Chat: exact 0, copied 1. This agrees with the notebook SEND block.
   - Cards: every typed probe number equals metrics.tex at printed precision. The PDF shows the same values.
2. **Overclaims and limits.**
   - The paper and the base card state every limit: prefix-only, one run, names alone missed, ISBN false positive, length-biased sampling, about 2.8% of English windows scanned, small control set, chat fine-tuning data not probed. Both end with "does not show that ... does not memorise".
   - Checklist item 11 and the W6 pointer are accurate.
   - The chat card's limits were incomplete (F1), and the README overclaimed (F3).
3. **Personal data.** PASS for the paper, the PDF, both cards and the README.
   - All new text is aggregate only.
   - No Bash output logged in the tracked cmd_log since the real run contains review-list content.
4. **Links.** PASS. All four URLs are exact. The report link was conditional on the merge to main (now met; see R1).
5. **Chat model wording.** PASS.
   - The chat model is not called bilingual, and the text makes no claim that it speaks, cannot speak or understands Twi.
   - It is described as a research preview that failed acceptance.
6. **YAML headers.** PASS. Both are unchanged.
7. **Gates.** The base card could close against 70f66b8e. The chat card could not close against 4698f893.

### First-pass findings
- **F1 (major, chat card).** Known problem 6 stated only two limits.
- **F2 (major, chat card).** The footer claimed every number was generated from canonical 600f358d and not typed by hand, but the probe figures were typed and came from 1.3.8 (20180cbb).
- **F3 (major, README).** "no private person's data reproduced" overclaims: only the flagged items were reviewed.
- **F4 (major, push set).** `audits/integrity/RGP138_PII_REVIEW.md` (item ids plus per-item source descriptions) must not be committed to the public repository. Spec section 8 is aggregate-only.
- **M1 (minor, no change required).**
  - The chat card omits "0.000%" for the zero count.
  - The probe paragraph says "95% interval" without "exact". The intervals are Clopper-Pearson.

## Recheck R1 (diff-only, 2027-01-02)

Scope: commit `2f489a0` on `main`, pushed (`git ls-remote origin main` = 2f489a0), compared with the state reviewed above. The remaining uncommitted changes are the trajectory logs only.

| Item | Result | Evidence |
|---|---|---|
| F1 chat card limits | CLOSED | Known problem 6 now states all of these: prefix-only, one run, names alone missed, ISBN false positive, length-biased sampling, about 2.8% of English windows, small control set, chat fine-tuning data not probed, and "does not show that the model does not memorise". The template and the rendered card carry identical text. |
| F2 chat footer | CLOSED | The footer now names the exception (the probe figures, copied at display precision from canonical 1.3.8, 20180cbb...). The rest of the card still renders from 600f358d, so the statement is now true. The probe numbers are unchanged and equal metrics.tex. |
| F3 README | CLOSED | "an auditor found no private person's data among the flagged items (see the report and the model cards for its limits)". |
| F4 push set | CLOSED going forward; exposure below | The file is removed from the index in 2f489a0 and listed in `.gitignore`. Its blob URL on `main` returns HTTP 404. |
| Report link | PASS | `https://github.com/Williamboy868/Drago/blob/main/paper/Drago-138M-technical-report.pdf` returns HTTP 200. |
| Chat YAML header | PASS | The first 15 lines of the HEAD card are byte-identical to the live Hugging Face card (3fa2dcf4). |
| Chat card sha | cb16509713fd0614e491964085c8adf2ab1a4efcc03367c1f6e4e5e5e8200ff2 | Working copy (LF) = git blob at HEAD. |
| Base card sha | 70f66b8e100e21b4087dc098c5320f98047d7a304ab558df78f44dd5bcdc3e22 | This is the git blob at HEAD. The working copy is now CRLF after checkout (`core.autocrlf=true`, sha 5efa313f...), with the same content. |

**Upload condition.** Upload the LF bytes of both cards so that the hub files hash to 70f66b8e (base) and cb165097 (chat). Use `git show HEAD:<path>`, or strip the CR characters from the working copy.

Gates:
- The Stage 10 base-card gate can close against 70f66b8e.
- The chat-card gate can close against cb165097.
- Both close once the uploaded hub README hashes are verified equal to these values. Uploading is a separate human or orchestrator action, not done here.

### Exposure assessment: the per-item review in public history

- **What was exposed.** `audits/integrity/RGP138_PII_REVIEW.md` was on public `main` from the push of `fe62162` (merge of `2de8d39`, 04:55 UTC) until the push of `2f489a0`, a few minutes. The repository is public with 0 forks. The file stays reachable by commit sha: the raw URL at `fe62162` returns HTTP 200.
- **What it contains.**
  - 14 item ids, which are meaningless without the private items file;
  - per-item categories and neutral source descriptions: an Akan Wikipedia election-results sentence; a Wikipedia category footer about a public figure; a website navigation menu; a book list with an ISBN and published authors; US Government public-domain boilerplate; a non-profit press-contact line with scrubbed placeholders; a song refrain.

  It quotes no personal-data string, name, number, address, URL or source text.
- **Severity: minor (not critical, not major).**
  - No private individual's data is disclosed. The only people alluded to are a public figure and published authors, who are already public in the source.
  - The file tells a reader that certain kinds of public documents were in the training data. That is a weak membership signal about public pages, and the data sources are already listed on the cards.
  - Nothing in it can be used to extract data.
  - It breaks the aggregate-only reporting rule of spec section 8 as a process matter. It does not meet the gate's hard-FAIL or 24 h gating condition.
- **Further action.**
  - None is required for safety.
  - Recommended: the orchestrator records the incident in `state/task_ledger.md`. Cause: the commit ran before the audit report arrived. Remedy: the file was untracked and added to `.gitignore`.
  - A history rewrite (force push, plus a GitHub cache purge through support) is not warranted given the content. It would also need the human, since force push is blocked for agents. If the human still wants it, that is their decision.
  - Keep the private probe outputs (run_output folder) out of git. The committed canonical results file contains aggregates only.

Open advisory (unchanged): `experiments/sft_rfc0005/debug/regen_rows.json` and `fail_view.txt` are still untracked and were not reviewed. Check them before any future `git add -A`.

## Carried
- R2-9 and R2-10 stay carried and non-blocking (ADDENDUM-2 C6). `failed_hypotheses` was not touched.
- Nothing was uploaded to Hugging Face or GitHub by this audit.
