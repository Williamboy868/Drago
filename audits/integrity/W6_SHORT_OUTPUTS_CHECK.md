# W6 short-output spot check: d138-main-a, the 2 English `lt5_words` items

Auditor: adversarial-auditor (Pod D). Date 2026-12-24. integrity_mode: development. Read-only. Nothing was regenerated and no GPU was used.
Scope: `ACCEPTANCE_D138_W1_W6_INTERIM.md` section 3, "Auditor check". Model sha `15a54e4b...`, decision `5b56bc1d...`.

## Verdict: GENUINE

Both short English continuations are what the model actually produced: it sampled `<|eos|>` (id 2), which stopped generation as designed. I found no truncation, wrong EOS id, excluded-id bug, decode error, prompt or seed mix-up, or file swap. W6 = FAIL (14/140) stands. It would stand even if both items were thrown out (12 > 7).

## Items
| prompt_id | new_ids | n_new | ended_eos | hit_limit | stored text | W6 words |
|---|---|---|---|---|---|---|
| E964e881a-q0 | `[2]` | 1 | true | false | `""` (empty) | 0 |
| E668eb924-q0 | `[4997, 732, 529, 527, 528, 535, 804, 4997, 732, 529, 527, 529, 527, 525, 2]` | 15 | true | false | a 2-date phrase with a final full stop (" January ... to January ...") | 3 |

Source: `eval_vault/acceptance/d138_run/acceptance_A/gen.jsonl`, lines 143 and 184 (set `w6en`, condition `untagged`).

## Checks
1. **The ids decode to the stored text: PASS.**
   - Vocabulary entries: 4997 `ĠJanuary`, 732 `Ġ`, 529 `2`, 527 `0`, 528 `1`, 535 `8`, 804 `Ġto`, 525 `.`, 2 `<|eos|>`.
   - With these, E668's ids decode exactly to its `continuation_raw`. E964's only id is EOS, so it decodes to `""`.
   - The `w6_items.jsonl` rows in `d138_run/acceptance_A/` and in `d138_rating/` match each other (line 53 and line 94). The only difference from the raw text is that the leading space is stripped.
   - Caveat: the vocabulary came from the tokenizer v0 copy under `eval_vault/acceptance/nbtest/run/tmpF/hub/tokenizer/v0/vocab=40960/`. The policy hook blocks this role from the shell inside `eval_vault/`, so I could not hash that copy against `aeba3fe9...`. Three things support it being the same file: its specials layout matches `src/drago_data/tok/specials.py`, the decode is exact, and the digit ids follow a consistent byte-order layout.
2. **Where generation stopped, and why: PASS (real EOS).**
   - In both items the last id is 2. Both have `ended_eos=true` and `hit_limit=false`, so the 128-token cap and the `display_trim` partial-word drop do not apply.
   - Id 2 is `<|eos|>` in `specials.py` and in the tokenizer. The run's decoding record (`gen.meta.json`) says "eos (id 2) or 128 tokens".
   - `excluded_ids` = 0, 1, 3, 4, 5-511 leaves only id 2 sampleable among the specials, as the spec intends. A wrong `eos_id` pointing at an excluded id could never fire. A mismatched one would not show id 2 as the last token.
   - The totals add up: ended_eos 71 + hit_limit 309 = 380.
   - In `generate.py` (sha `3a2c647b...`, the same as the copy pinned in the notebook), the loop returns after appending the EOS token. `tests/test_generate.py::test_eos_stops_and_is_last` and `test_excluded_ids_never_appear` cover this logic.
   - `gen.meta.json` reports `"empty": 0` even though E964's text is empty. The counter evidently counts zero *new tokens*, and E964 has 1 token (EOS). This is consistent, not a contradiction.
3. **Seed rule: PASS.** I recomputed `int(sha256("drago-gen-v1|1001201|"+pid)[:15],16)`:
   - E668: 129894651631593135; mod 2^32 = 1488545455.
   - E964: 593465985834877665; mod 2^32 = 2012676833.
   - Both equal the stored `sampling_seed` and `effective_seed`, and the `sampling_seed` in the sealed `r1/w6_en_prompts.jsonl`.
   - The prompt ids match their sealed prompts (32 and 30 prompt tokens). The contexts make an early stop plausible: E964's prompt is a fragment of an infobox table, and E668's prompt ends mid-sentence on "from".
4. **W1 CPU/GPU agreement: does NOT cover these items or comparable ones.**
   - W1 has 10/10 token-identical sequences and a relative loss difference of 1.9e-8. But all 10 W1 generations hit the 128-token cap (`gen_w1_cpu.meta.json`: ended_eos 0, hit_limit 10).
   - So no early-EOS case was replayed on CPU. The EOS stop itself does not depend on the device, because sampling runs on the CPU generator.
   - Whether the first-step logits put EOS inside the nucleus is a GPU (T4) property that nobody has reproduced. I do not see this as evidence of an artefact.
   - The nbtest runs are TEST_RUN_NOT_VALID with a different model sha (`e99cd841...`), so they cannot serve as a comparison. They do show that the same seeds give different, 128-token outputs there, which argues against the record file being a test-run file.
5. **Manifest sha256 / file swap: consistent, but I could not re-hash it myself.**
   - The `gen.jsonl` sha `f1533034...` agrees in three places: `outputs_manifest.json` (A), `gen.meta.json` `gen_sha256`, and `state/handoff/acceptance_d138/A_send.json`. A_send.json is the Kaggle send-back, written at [CMD 2619] (18:06), before the Output was downloaded.
   - `w6_items.jsonl` `3351675d...` also matches between the manifest and the send-back. The A and B manifest shas match the ruling (`0e8dbafb...`, `602a44e8...`).
   - The cmd_log shows the A/B dirs were moved into place at [CMD 2632], `verify-a` ran on both at [CMD 2633], and W6 was computed at [CMD 2634]. After that, no command writes to `d138_run/`. Later writes in `d138_rating/` touch only the sheets and xlsx files ([CMD 2661]-[CMD 2698]).
   - Limitation: the hook blocks this role from running `sha256sum` or Python on `eval_vault/` paths, so I did not recompute the file hashes on disk. verify-a's output is not captured in `cmd_log`.

## Note on the instrument (no change to the verdict)
- E668's continuation has 5 whitespace tokens, but the frozen W6 word count (`register_metric`) does not count digit tokens, so it scores 3 words. This follows the registered definition: the W6 self-test explicitly marks "digits-only" as broken.
- Under a count that includes digits, E668 would not be `lt5_words`. It is still a real early stop by the model. No threshold change is implied (FOUR_WEEK_RULING: no post-hoc change).

## Open items (optional)
- To close check 5 fully: an `eval_vault`-privileged role re-runs `acceptance_d138.py verify-a` on both dirs and the result is logged with its output.
- To close check 4: replay E964/E668 on CPU, which is descriptive only and not for the record. This needs the statistician's approval, because nothing may be re-sampled for the record.
