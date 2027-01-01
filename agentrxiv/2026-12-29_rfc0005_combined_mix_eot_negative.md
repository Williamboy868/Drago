# Negative result: combined chat + tool SFT mixture did not learn to stop at 48M (RFC-0005)

- **Date:** 2026-12-29. **Hypothesis id:** RFC0005-COMBINED-MIX-EOT-48M (state/verification_state.yaml, failed_hypotheses).
- **Setup:** 48M rehearsal (B2) of the RFC-0005 combined mixture (tool items about 87% of conversation tokens, chat about 13%), 2 epochs, LR 3e-4, seed 1300.
- **Condition:** end-of-turn within 256 new tokens on >= 95% (48/50) of dev chat prompts.
- **Result:** 31/50 (run 1); 44/50 after capping chat replies at 230 tokens (ADDENDUM-9, the one allowed repeat). All other rehearsal checks passed; no pipeline bug was found.
- **Side observations (descriptive):** dev spurious tool-call rate 0.80 and correct no-call 0.33 in the repeat; the model over-learned calling.
- **Consequence:** cut 5 (chat-only SFT, ADDENDUM-10). Lesson for P2 tool SFT: do not reuse this mixture unchanged; chat/stop signal share and no-call balance need their own design and rehearsal.
