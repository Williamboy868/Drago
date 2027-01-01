# RFC-0005 Addendum 10 Note 1: mix_c5 dry run, P5 quarter check and five infra readings (dated note)

- Author: research-director. Date: 2026-12-29. Amends ADDENDUM-10 (sha 3131290d) R1.4 and R2 only.
- **When it applies.** After infra's CPU dry run of `mix_c5`, and before Run A or any GPU step. No training output, dev output or acceptance output exists.
- **Thresholds.** None changes. P5 (each stratum within ±10% relative of its overall share in every quarter), the 4.7 replay rules, the ADDENDUM-3 per-epoch replay report and its 2x-tolerance stop, S1-S5 and the seal stay as written. **No declared deviation is needed.**
- **Failed-hypotheses check.** Only the order of items and the cut-off of replay documents change. Twi/CS view counts stay <= 2, nothing is up-weighted and nothing is placed in the decay. **Zero overlap** with H2-D15-DECAY-AKAN.

## N1. P5 FAIL: interleave by tokens (accepted)
- **Ruling.** Interleaving by cumulative tokens (`interleave: tokens`) is a correct reading of RFC 4.8, "strata are interleaved uniformly". The P5 check measures each stratum's **token** share per quarter. An order that spreads items evenly by count does not spread tokens evenly when document lengths vary from 48 to 2048 tokens. Interleaving by tokens satisfies the purpose of the rule.
- **Not post-hoc.** This change is made after seeing a P5 fail, but P5 checks the data order. It is not a training result, and no model output has been seen. The check and its ±10% limit are unchanged.
- **Scope.** `tokens` is used for the chat-only B3 (Run A) only. The default stays `items`, and the B2 history is unchanged.
- **Stop.** If P5 fails under `tokens` on the rebuilt mixture (N2.2), there is no launch. It comes back to the director and is never overridden.

## N2. Infra's five readings
1. **Replay taken per group: CONFIRMED.** The stored list is grouped, so a literal leading part of it would contain no Akan and would break 4.7 (50% English, 50% Akan). ADDENDUM-10 R1.4 is read as follows: for each group (each EN replay stratum, then Akan), take the leading documents in that group's own draw order, up to the group's quota.
2. **Replay at 8.30% and 9.16%: REJECTED as built.** Epoch 2 is 14.5% relative above 8.0%, which is outside the ±10% band (7.2-8.8%).
   - **New stop rule, per group:** take documents in draw order while the running total stays at or under the quota. Then take the next document only if that brings the total closer to the quota ("nearest to quota"). The document after that is never taken.
   - **Band:** each epoch's replay share must be within 7.2-8.8%. If it is not, there is no launch, and it comes to the director.
   - **Sha:** the mixture sha changes. Infra re-runs the CPU dry run and sends the new expected sha, and the orchestrator records it before Run A.
   - **Fallback (fixed now, for the clock only):** if the rebuilt mixture cannot be dry-run and recorded by **2026-12-30 12:00**, Run A launches on `1fdc0ec3`. It then runs with `interleave: tokens`, which needs a P5 PASS on that build. The replay overshoot (8.30/9.16%) is reported as a known deviation, with no other change.
3. **EN replay strata outside the 4.7 tolerance: CONFIRMED, conditionally.** The ADDENDUM-3 rule applies unchanged: each stratum is reported per epoch, and a stratum beyond **2x** the tolerance stops the build. The fl stratum (8.9% against 7.9%, about 13% relative) is inside 2x and is reported. A stratum whose per-epoch quota is under one 2048-token document cannot be met by whole documents, so it is reported and not gated.
4. **Ids 13-16 frozen by zeroing their gradient: CONFIRMED, with a correction.** A zero gradient does not stop AdamW's decoupled weight decay. If the tied embedding matrix is in the decay group, the rows would still shrink.
   - The trainer must also keep the rows unchanged through decay, either by masking the decay on rows 13-16 or by copying the base bytes back after every optimiser step.
   - **Check:** P11 is checked again on every final checkpoint. If rows 13-16 are not byte-identical to base `15a54e4b`, that run is **not eligible** under ADDENDUM-10 R3.
5. **Dev chat seeds 1300×1000 + index: CONFIRMED.** ADDENDUM-10 R3 says "the same per-item seeds as B2". Using B2's prompts and seeds keeps the B3 end-of-turn count directly comparable with B2-c. Seed 1301 stays the SFT seed for data order and the noise for ids 9-12.

## Audit string
`RFC-0005-ADDENDUM-10-NOTE-1 (2026-12-29, after the mix_c5 CPU dry run P5 FAIL (replay q2 -11.5%), before Run A): interleave by cumulative tokens accepted as the RFC 4.8 reading for chat-only B3 only (P5 and ±10% unchanged); replay per group in its own draw order (confirmed); replay overshoot 8.30/9.16% rejected, rebuild with a per-group nearest-to-quota stop, each epoch's replay share 7.2-8.8% else stop, new expected sha recorded before Run A, fallback to 1fdc0ec3 with the overshoot reported if not recorded by 2026-12-30 12:00; EN replay strata reported under the ADDENDUM-3 2x stop, sub-document quotas not gated; ids 13-16 frozen against gradient AND weight decay, rows byte-identical at the end or the run is not eligible; dev chat seeds as in B2; no threshold changed.`

## Hand-off
- **systems-infra-engineer:**
  1. Implement the N2.2 stop rule and the 7.2-8.8% band stop.
  2. Implement the N2.4 protection against weight decay, plus the P11 check on the final checkpoint.
  3. Re-run the CPU dry run with `interleave: tokens`. Send the new expected sha, the P5 table and the per-epoch replay shares.
- **Orchestrator:** record this note and the new sha before Run A. Apply the N2.2 fallback only on the clock condition.
