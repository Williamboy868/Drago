# RFC-0005 Addendum 1: rulings on data-pipeline choices (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` (frozen, sha 50536213...) under its header rule.
  RFC-0005.md itself is unchanged.
- **Scope:** RFC 3.1, 4.1, 4.2 and 4.5 as implemented in `src/drago_sft/data/` (commits 1e99775, abbe8d2).
- **Evidence:** `src/drago_sft/data/public.py` (`norm_name`, `convert_prop`, `prune_tools`, `parse_apigen`),
  `src/drago_sft/data/common.py` (`CODE_TOOL_RE`, `CODE_PARAMS`, `check_spec`), `src/drago_sft/data/mt.py` (`_plan`, `derive`),
  `src/drago_sft/data/pool.py` (`QUOTA`, carry logic), `literature/sft_licence_check_2026-12-25.md`, `state/task_ledger.md` (2026-12-25 W-b entry).
- **When it applies.** This addendum governs the B1a/B1b pool build. The pool build is the step it affects.
  - If neither B1a nor B1b has started on Kaggle, all rulings apply. The code changes in R1, R2, R6 and R7 are made, the tests pass, and the notebooks are re-uploaded before the run.
  - If either has already started, or has finished, with the current code: R6 and R7 (which change which EN items are in the pool) are **not** applied in this campaign. Rebuilding the pool would break the EN/Twi pairing and the disjointness in 4.5. The current behaviour stands, and the build report records it as a known deviation with its drop counts. R1-R5 are confirmations, and only the R1/R2 guards would be skipped (also recorded).
  - No ruling here was made from any training, dev or acceptance output. The only output seen is a yield probe on public source rows.
- **Failed-hypotheses check:** none of these rulings touches H2-D15-DECAY-AKAN or its consequence rules (4.6-4.8). **Zero overlap.**
- **Scientific / nuisance / fixed classes:** unchanged. These are all Fixed data-processing rules.

## Rulings

### R1. Tool-name normalisation: CONFIRMED, with one guard
- Confirmed: lower-case the name, and turn runs of `-`, `.` and whitespace into `_`. Apply it the same way to specs and to calls (this is already so).
- Why: RFC 3.1 requires `^[a-z][a-z0-9_]{1,47}$`. Identity rule 3.5(i) already ignores case, `_` and `-`, so normalising changes no identity or disjointness decision. Names that still fail NAME_RE are dropped, as 3.1 says.
- **Guard (code change).** Today `prune_tools` keeps the first spec and silently skips any later spec with the same normalised name. If two raw specs in one item normalise to the same name:
  - if they are identical after `convert_spec`, keep one;
  - otherwise **drop the item** with reason `name_collision`. The call could otherwise be validated against the wrong schema.

### R2. Excess or invalid distractors dropped, item kept: CONFIRMED, with one check
- Confirmed as implemented:
  - a distractor that breaks a 3.1 limit, including the code-tool rule, is dropped and the item is kept;
  - if more than 5 tools remain, distractors are chosen by seeded hash;
  - the item is dropped if any called tool fails;
  - no-call, no-fit and clarify items stay strict: every spec must survive and there must be at most 5 tools, or the item is dropped. This matters because removing a tool could change a no-fit label.
- Why: 3.1 says a failing *spec* is dropped, never truncated. The item-level drop in 4.2 is read as applying to the called tools. A code-type tool that is never called contributes no code task once it is removed.
- **Check (code change, report only).** The build report prints:
  - the histogram of the gold tool's position in the rendered tools block, over public call items;
  - the share of call items with at least 1 distractor.

  If the final render does not already shuffle tool order per item by seeded hash (3.5), add the shuffle. A gold-position histogram that deviates from uniform by more than ±15% relative in any position stops the build.

### R3. Missing parameter description filled from the parameter name: CONFIRMED
- Confirmed: `name.replace("_", " ")`, whitespace-collapsed. A missing **tool** description is still a drop (`check_spec`, unchanged).
- Why: 3.1 requires a description on each property. A name-derived description adds no false information and keeps schema breadth (3.5).
- Report only: count the filled properties per source in the build report. No code change is required beyond that counter.

### R4. Free-text values carried through MT as placeholders: CONFIRMED, with a sanity guard
- Confirmed as implemented in `mt.py`:
  - the value is translated on its own;
  - in the user turn (and the reply) it stands as a numbered placeholder during MT and is restored with the translated value;
  - the same translated string is written into the call.
- This satisfies the 4.5 rule "drop if the translated value does not appear verbatim in the translated user turn" by construction. The placeholder lost/duplicated/altered drop rule still applies, and the gold call stays consistent with the user turn, which is what T2 trains for.
- Accepted cost: the phrase is translated out of context, so the Twi around it may read less naturally. The 200-item MT spot-check (4.5 acceptance rule) covers this, because it samples tool items uniformly with all other NLLB items. No separate rule is added.
- **Guard (code change).** Drop the item (`free_text_bad`) if a translated free-text value:
  - is longer than 3× the characters of the English value plus 10;
  - contains `{{`, `}}` or a newline;
  - or fails the existing `looping` check.

  A value that NLLB returns unchanged in English is kept, because the call and user turn still agree. Count such values in the build report.

### R5. argilla rows of xLAM origin always dropped: CONFIRMED
- Why: the human accepted the xlam terms (task ledger, 2026-12-25), so xlam is used directly. The RFC 4.1 wording "non-xlam rows only" applies in either case, and the gate is never bypassed.
- Report only: the build report lists every distinct argilla `origin` value with its count and the number dropped. The cross-set MinHash dedup (4.2, 4.4) still runs, in case `origin` labels are incomplete.

### R6. Code-tool regex: NARROWED to whole-token matching (code change)
- **Ruling:** narrow it. The substring rule as written goes beyond its purpose, which is to exclude code-execution tools (code tasks are a non-goal, 1.1).
  - "script" matches inside **"description"**, "subscription", "transcript" and "prescription".
  - "code" matches zip, country, currency and promo codes.
  - "exec" matches "execute_trade" and "executive".
  - This removes ordinary, Ghana-relevant tool types (currency, phone and country lookups) that set T is likely to contain. That would be a train/eval mismatch the RFC did not intend.
- This corrects the implementation to the stated intent. It is not a rescue of any result.
- **Instruction for systems-infra-engineer** (`src/drago_sft/data/common.py`, `check_spec`):
  1. Replace the `CODE_TOOL_RE.search(name|description)` test with a token test.
     - Name tokens: `re.split(r"[_0-9]+", name)`.
     - Description tokens: `re.findall(r"[a-z]+", description.lower())`.
  2. `CODE_TERMS = {"python", "code", "codes", "sql", "shell", "bash", "exec", "script", "scripts", "regex", "regexp", "javascript", "typescript", "powershell", "sqlite", "mysql", "postgresql", "nosql"}`.
     A spec is a code tool if any token is in CODE_TERMS, except under step 3.
  3. A `code` or `codes` token does **not** count if the token immediately before it is in `CODE_OK_PREFIX = {"zip", "postal", "post", "country", "currency", "language", "area", "dialing", "dial", "phone", "calling", "airport", "iata", "icao", "airline", "flight", "promo", "promotional", "discount", "coupon", "voucher", "referral", "gift", "product", "item", "sku", "bar", "qr", "hs", "tax", "state", "region", "city", "station", "stock", "ticker", "exchange", "error", "status", "response", "http", "color", "colour", "hex", "verification", "confirmation", "booking", "reservation", "tracking", "access", "otp", "activation", "postcode"}`.
  4. The parameter-name rule `CODE_PARAMS = {"code", "script", "sql", "command"}` (exact, case-insensitive) stays **as written in RFC 4.2**. It is a deliberate exact rule, not a substring accident.
  5. **Tests** (`tests/`).
     - **Dropped:** `run_python_code`, `execute_sql_query`, `bash_command`, `regex_match`, `exec_script`, and a description "Executes a Python script".
     - **Kept:** `get_subscription_status`, any description containing "description", `lookup_zip_code`, the description "Get details for a country code", `convert_currency_code`, `get_transcript`, `execute_trade`.
  6. The build report gives `code_tool` drop counts per source. It also lists 20 seeded-hash items that the old substring rule would have dropped and the new rule keeps, for adversarial-auditor review.

### R7. Mixture yields: ADJUSTED (Toucan), ACCEPTED (aya to smoltalk)
- **Toucan.** 0 of 100 sampled rows were usable (plain-text results, parallel calls). Both are drop reasons under 3.3 and 4.2, and wrapping plain text as JSON would invent structure.
  - **Accept dropping Toucan from the mixture.**
  - **Do not send its whole share straight to glaive.** RFC 4.1 lists the top-ups in priority order: ToolACE, then Hermes, then glaive. Today the carry skips ToolACE and Hermes.
  - **Instruction for systems-infra-engineer** (`src/drago_sft/data/pool.py`):
    1. Remove `"toucan"` from the sources that are loaded, so the SFT subset is not downloaded. Add `QUOTA["toucan"]` (1,200) to `carry` at its position.
    2. For **every** source after xlam (argilla, when2call, toolace, hermes, glaive), use `need = QUOTA[source] + carry`, then `carry = max(0, need - accepted)`.
    3. Any carry left after glaive is filled by programmatic items. This keeps at least 25k EN tool items and at least 1,000 distinct public or teacher schemas (RFC 10); a miss stops the build.
    4. The build report records Toucan as "0/100 usable in a seeded sample; reasons: plain-text results, parallel calls" with the sample seed, and the final accepted count per source.
- **aya.** Accepted.
  - aya gives all of its usable English rows, up to 4,000.
  - smol-smoltalk fills the EN chat stratum to 20,000 (already implemented). The same 4.4 filters, dedup and Twi/CS-source disjointness apply.
  - The 4.1 shares and the "under 12k EN chat" fallback are unchanged. The build report records the actual aya and smoltalk counts.
- These are source-allocation changes inside the RFC's own priority list. No new source is added and no share requirement moves.

## Files written
- `rfcs/RFC-0005-ADDENDUM-1.md` (this file).

## Hand-off
- Orchestrator: record this addendum's sha256 in the audit_log before dispatching the R1/R2/R4/R6/R7 code changes.
- Orchestrator: confirm with the human whether B1a or B1b has already been started on Kaggle. That answer decides which branch of "When it applies" holds.
