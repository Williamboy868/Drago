# RFC-0005 Addendum 6, Note 1: rulings on the post-implementation dry run (dated)

- Author: research-director. Date: 2026-12-25. Clarifies `rfcs/RFC-0005-ADDENDUM-6.md` and adds one pre-registered step (N4).
  No floor, band, ceiling or acceptance check (S1-S5, T1-T4) changes. RFC 1 predictions are not revised.
- **When it applies.** Before any real assembly, dev scoring, training or rating. Evidence: the dry run after A6 was implemented (FULL mode,
  stand-in rated ids, dummy blocklists, fake top-up chunk), counts only, ending in BUILD OK. Twi+CS token share 0.266; EN no-call 0.244;
  chat replies <=300 0.800; Twi+CS no-call 0.291; R1 added 2,809 call items; R3 step B removed 10,044 of 11,160 long-reply EN chat items,
  step C removed 0; EN chat kept 9,931 items (4.25M tokens); 24.00M tokens/epoch (26.09M with replay), down 32%.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** N4 only removes Twi/CS items, never adds, repeats or up-weights any. Uniqueness, the
  2-view cap, single-use replay and the uniform shuffle are unchanged. **Zero overlap.**

## N1. USER_ONLY reading: CONFIRMED
In USER_ONLY the FULL 0.22-0.35 Twi+CS band is not a check; ADDENDUM-2 R1 replaced it with U4 (floor 0.05, defect guard). R3 uses the
Twi+CS floor of the mode in force: 0.22 in FULL, 0.05 in USER_ONLY. Step B stops when that floor and `share3 >= 0.80` both hold; step C
targets that floor; the 12,000 step-C limit and every stop condition are the same in both modes. Using 0.22 in USER_ONLY would remove EN
chat to chase a share that is out of reach there by construction (ADDENDUM-2 R1: about 8-12%) and would always stop. That was not intended.

## N2. Step B may take EN chat below 12,000: CONFIRMED (A6 R3 expected effects), not a stop
Only step C is bound by 12,000. The RFC 10 row ("if EN chat falls under 12k: report it and rescale; the 4.1 shares still apply") is met by
reporting the count and re-checking every 4.1 share on the final mixture. No other stratum is added to or resized to make up for it.
Reporting: the build report `addendum6` block records `en_chat_items_kept`, `en_chat_tokens_kept`, `removed_step_b`, `removed_step_c` and
`en_chat_under_rfc10_12k: true` with the reason "A6 R3 step B (long-reply items only)". The seal notes and the paper's data section give
the kept count through a `paper/metrics.tex` macro. Correction: A6's plain-language summary says "never below 12,000". That applies to
step C only.

## N3. EN no-call 0.244: CONFIRMED, no change
Infra's reading matches the code (`select_group`, "not enough calls" branch). A public or teacher stratum that is short of call items fills
up with its own non-call items, and the programmatic quota (`quota - got`, floored at 0) cannot offset that excess. A6 R1 says
`select_group` "then runs unchanged", so 0.244 is the outcome of the rule as written. It is inside the pre-registered 0.20-0.30 band. My
"about 0.22" was an [E] estimate, not a check. Record it as a prediction miss (0.22 [E] vs 0.244) and do not add a step to reach 0.22.
A6 R5 bars changing rules on dry-run counts. The 32% token cut against my 15-20% [E] is also recorded as a prediction miss, with no rule
change. P10 re-checks the B3 time against the fixed budget.

## N4. Twi+CS no-call over 0.30 in the real build (FULL only): pre-registered step T, else stop
The 0.30 ceiling stays. In USER_ONLY the share is 0 by construction (U2), so step T never runs there. Step T runs only if the Twi+CS
no-call + no-fit + clarify share is over 0.30 after step S and the ADDENDUM-2 R2 ladder. It runs **before** A6 R3, so R3 sees the new
Twi+CS token share. The ladder only acts below 0.20, so the two can never both act.
1. Repeat until the share is at most 0.30: among the Twi/CS tool items in the mixture, take the no-call class (no_call, no_fit, clarify)
   with the most items. On a tie, use the order no_call, no_fit, clarify. Remove that class's item with the largest
   `stable_hash("a6n1-twi-ceiling", 1301, id)`. Items are removed whole and are never refilled.
2. **Stop** (back to the director) if the next removal would leave Twi/CS tool items under 5,000 or any class under 4% of Twi/CS tool items
   (the ADDENDUM-2 R2 step-1/step-2 guards), and the share is still over 0.30.
3. Removed items are not trained and not reused (dev, exemplars, anything else). Dev, the reserved prompts and EN items are untouched.
4. A6 R3 and `share_failures` then run unchanged. The 0.22-0.35 band, the structural floors and the 0.20 no-call floor are all re-checked,
   and any miss stops the build.
5. Report: `twi_ceiling_step_t: {ran, removed_by_class, share_before, share_after, tool_items_after}`. Code and tests
   (systems-infra-engineer): one synthetic pool that ends at 0.30 or less, one that hits each guard (stop), and a check that T never runs
   in USER_ONLY or at a share of 0.30 or less. A batched implementation is allowed only if it removes the same set.
[E] At the dry-run 0.291, T does not run. If it runs, it removes well under 1% of Twi/CS tool items, so the effect on T3 is negligible.

## Amendment string
`RFC-0005-ADDENDUM-6-NOTE-1 (2026-12-25, before any real assembly; from dry-run counts only): R3 uses the Twi+CS floor of the mode in force (FULL 0.22, USER_ONLY U4 0.05); step B may go under 12,000 EN chat items, reported as en_chat_under_rfc10_12k with the 4.1 shares re-checked; EN no-call 0.244 accepted as the A6 R1 rule outcome (prediction miss recorded); FULL only: if Twi+CS no-call > 0.30 after the ladder, Twi/CS no-call-group items are removed whole from the largest class in descending stable_hash("a6n1-twi-ceiling",1301,id) order until <= 0.30, stopping if tool items < 5,000 or a class < 4%; no threshold changed.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-6-NOTE-1.md` (this file). The orchestrator records its sha256.

## Open questions for the human
None blocking. N4 adds a deterministic rule and changes no threshold.
