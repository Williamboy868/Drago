# P2 scoping note: tool calling only

- Status: DRAFT scoping note, research-director, 2026-12-24. Not an RFC. Nothing runs now.
- Applies after the 2027-01-09 base model and paper. The full P2 RFC (hypotheses, seeds, kill criteria) comes later, from this note.
- Trigger: the human's scope change of 2026-12-24 (`state/verification_state.yaml`, audit_log `scope_change`): "our model is too small to be good at mathematics or coding so let's remove that from our training plan and focus on being able to run tool calls only". CAP-MATH and CAP-SCRIPT are DROPPED. p1_basic_math, p2_scripting_exec and p2_college_math are RETIRED.
- Base model: d138-main-a fp32 1.0, sha256 15a54e4b... (`rfcs/RFC-0003-DECISION-BASE-MODEL.md`). This is the plain 138M dense twin, not a looped model.
- Tags: [E] means an estimate, not a measurement. [Q] means a question for the human.

## 1. What "tool calling only" means at 138M

The model learns five behaviours. All of them use one fixed schema.

1. **Schema.** Tools are declared in the system turn as JSON-Schema function specs (name, description, typed parameters, required fields). The model emits a call as one JSON object, `{"name": ..., "arguments": {...}}`, inside the reserved tool-call special tokens. The tokenizer already reserves ids 5-23 for chat, tool, think, retrieval and abstain (`state/task_ledger.md`, 2026-12-08). Rules:
   - Tool names and JSON keys stay in English in every language.
   - Argument values keep the user's language when they are free text, for example a Twi place name or a Twi search query.
   - One call per assistant turn in v1. Parallel calls are a non-goal for v1.
2. **Call or no call.** Decide whether any tool is needed. Answer directly when none is. Say so when no listed tool fits, instead of inventing a tool or a call.
3. **Argument filling.** Choose the right tool and fill the required arguments with the right types. Ask a short clarifying question when a required argument is missing from the request.
4. **Using the result.** Read the tool's result, which arrives in a `tool` role turn, and answer from it in the user's language: English, Twi, or code-switched EN-Twi. Do not contradict or embellish the result. Report tool errors plainly.
5. **Multi-turn.** Handle 2-4 user turns, where a later request refers back to earlier calls or results, for example "and tomorrow?". Sequential calls are allowed (call, result, call, result, answer).

Context limit: tool specs and results use up context. The base model was trained at a short context (proxies used 2048 tokens; the main-run value is to be confirmed by infra). v1 therefore caps the prompt at about 3-5 tool specs and truncates results to a fixed length.

**Which tools fit the human's decision [Q1, not decided].**
- **Retrieval tool** (`search(query)` over a frozen local index that returns passages). This fits clearly. It is the CAP-RAG / CAP-KNOW mechanism: facts come from retrieval, not from memory.
- **Calculator** (`calculate(expression)` with a safe arithmetic parser, never `eval`). This fits the letter of the decision: the tool does the arithmetic, and the model only copies numbers and operators from the request into an argument. It does not train maths reasoning or code writing. But the model must turn a word problem into an expression, and that is a small maths skill. The human should decide whether that is in scope.
  - My suggestion: allow it only for direct requests ("what is 15% of 240"), and report word problems descriptively.
- **Other simple deterministic tools** (unit conversion, date/time, a calendar or notes stub, a dictionary lookup that could return Twi entries). These are pure argument filling and fit well. They are mocked, so they need no network.
- **Out of scope:** any tool whose argument is code (a Python or shell runner, SQL). That would bring CAP-SCRIPT back.

## 2. Data

All licences below are **unverified names to check**. The literature-surveyor verifies each source live before use; none is cited here.

| Source | Use | Licence and terms to check |
|---|---|---|
| Public function-calling sets: Glaive function-calling v2, Salesforce xLAM / APIGen 60k, ToolACE, NousResearch Hermes function-calling, NVIDIA When2Call (no-call and clarification cases), API-Bank | SFT, English | Dataset licence, and separately the terms of the model that generated it. Many sets are outputs of GPT-4, Mixtral or DeepSeek, so they inherit those providers' terms. Same ToS review as the teacher model |
| BFCL (Berkeley Function-Calling Leaderboard) and similar | **Eval only**, never training; decontaminate training data against it | Licence; held-out split goes to `eval_vault/` |
| Synthetic traces from a teacher model | Fill gaps: lab tool registry, no-call cases, multi-turn, error results | Teacher chosen by the human later, **after a ToS review that allows training on its outputs** (P2 blocking precondition). Nothing is generated before that |
| Twi and code-switched versions | Twi SFT and eval | (a) Translate the user turns and final replies from English; JSON stays unchanged. (b) Write some code-switched requests in the style of KasaSpeech. (c) Native spot-check. The translator's licence must be checked: some MT models are non-commercial. Machine-translated Twi was excluded from P1, so for P2 the human must decide whether translated Twi is allowed at all [Q3] |

**Native checking.** The human is the only Twi rater and cannot rate Fante. So:
- Fante tool calling is reported as not tested.
- The human spot-checks a random sample of about 200 Twi items before training [E, about 2 h], and rates Twi replies at eval time.
- The eval set's Twi items are native-written or native-corrected, never raw MT.

**How much data at 138M [E].**
- Small models learn the format from about 10k-60k examples. Breadth of tools matters more than volume.
- Proposal: about 30k English examples (from at least 1,000 distinct tool specs), plus about 6-10k Twi and code-switched examples, plus about 20% no-call or clarification cases.
- At about 600 tokens per example that is about 25M tokens per epoch. At the measured main-run speed this is under 1 GPU-hour per epoch [E].
- Cap Twi repetition at 2-3 epochs at most. The failed hypothesis H2-D15-DECAY-AKAN was memorisation of repeated Akan strata, so any repeated Twi data must have its repetition cap pre-registered.

## 3. Methods

1. **SFT first (primary).**
   - Full fine-tune of the base model on the chat-plus-tool mixture (see section 5 for the order).
   - Loss on assistant tokens only. Tool-result turns are masked.
   - Mix in a small slice of P1-style plain text (about 5-10%) to protect language quality.
   - Nuisance HPs (LR, epochs, mix share) are tuned per arm on a dev split, following the tuning-playbook.
2. **RL option (only if SFT plateaus below the gate).** Rewards are checked by a program, never by a judge model:
   - the call parses and validates against the schema;
   - the tool and arguments match gold (AST match, with type-normalised values);
   - the call executes on the mock tool and gives the gold result;
   - no call is made when none is needed, with a penalty for a spurious call.
   - Use GRPO-style or rejection-sampling SFT. RL compute is a separate block, with a human go-ahead if it exceeds 8 GPU-hours.
3. **Sandbox, now that scripting is gone.** No code execution is needed, so the sandbox becomes a simple mock-tool harness:
   - deterministic Python stub tools with fixed fixtures and a frozen retrieval index;
   - a JSON-Schema validator;
   - a call parser;
   - timeouts and size limits on results;
   - no network.
   - The model's output is only parsed as JSON and passed as arguments. It is never executed.
   - This replaces the "Execution sandbox for RL rollouts" precondition with a much smaller one.

Compute [E]: SFT sweep plus eval about 4-8 GPU-hours; the RL option another 5-10. Kaggle GPU quota is nearly spent (`state/task_ledger.md`, 2026-12-24), so the P2 RFC must fit the quota then available.

## 4. Proposed exit gate `p2_tool_calling`

Frozen eval set in `eval_vault/`, built before any training. It is split by **unseen tools**: tools never present in training.
- Languages: EN, Twi and code-switched, scored separately.
- Size: about 300 items per language group, so a CI half-width of about 5 points at 80% accuracy [E].

| Metric | Definition |
|---|---|
| M1 valid-call rate | Share of emitted calls that parse and validate against the declared schema |
| M2 tool + argument accuracy | Exact tool match and AST-normalised argument match against gold, on items that need a call |
| M3 no-call accuracy | Correct abstention or clarification on items that need no call, or where no tool fits. Reported with the spurious-call rate |
| M4 result use | The reply is faithful to the tool result (program check for key values, plus native rating of a sample for Twi) |
| M5 multi-turn | M2 on turns 2-4 of multi-turn items |
| M6 language gap | Twi and code-switched M2 minus English M2 |

How thresholds are set:
- The evaluation-statistician fixes them **before P2 training**, from measured references:
  - the base model with few-shot schema prompting (floor);
  - the noise floor from repeated seeds and eval resamples;
  - one public small instruct model at 135M-360M with function-calling support, as a reference point.
- Pass = every metric's 95% CI lower bound clears its pre-registered value, and M6 stays within a pre-registered gap.
- Thresholds are never lowered after results (Invariant 6).
- Seeds: 10 seeds is affordable for SFT at 138M only if one SFT run takes under about 1 GPU-hour. Otherwise the RFC pre-registers a substitute (for example 3 seeds plus eval-resampling CIs) as a substitute claim grade.

**`p2_no_regression_lang` is kept.**
- W2/W3 held-out EN and Twi (T_clean) loss, BLiMP and the W6 checks must not get worse than the base model by more than the measured noise floor.
- The human's W4-style rating applies to a Twi sample of plain (non-tool) generation.

## 5. Effect on P3

- **CAP-RAG** becomes a use of the retrieval tool: retrieve, then answer with citations to the returned passages. p3_rag_faithfulness can reuse M4.
- **CAP-KNOW (RQ6)** maps onto call/no-call: for an unfamiliar fact, call `search` or abstain, instead of guessing.
- **CAP-THINK** [Q4]. With maths and code gone, the main use of thinking traces is gone too, and at 138M long thinking traces usually cost context with little gain. Options:
  - (a) retire it;
  - (b) narrow it to a short plan before a tool call (which tool, which arguments);
  - (c) keep it as an untested stretch.
  - I lean to (b).
- **Order of P2 and P3 chat SFT.** Tool calling sits on top of a chat template with system, user, assistant and tool roles. Proposal [Q5]:
  1. Freeze the chat template first, including the tool roles.
  2. Run **one combined SFT** on chat instructions plus tool traces. This is "P2+P3a", with each gate scored on its own.
  3. Then run the rest of P3 (RAG and abstention, preference optimisation, long context, thinking if kept).
  - Training tool calls before any chat SFT would mean inventing a template twice and risks the later chat SFT erasing tool skills.
  - This changes the phase order in `program_phases`, so it needs the human's approval.

## 6. Replacement text for `state/` (orchestrator to apply after human approval)

Failed-hypotheses check: the only entry is H2-D15-DECAY-AKAN (decay-phase Akan placement). Nothing in this note overlaps it. The Twi repetition cap in section 2 follows its consequence clause.

- **RQ4 (narrow):** "Which recipe (SFT vs. SFT + verified-reward RL) gives the most reliable bilingual tool calling (valid call, correct tool and arguments, correct no-call) for the 138M base model at matched GPU-hours?"
- **RQ5 (retire):** status RETIRED, note "College-maths distillation dropped by human 2026-12-24. The teacher-choice question moves to the P2 blocking precondition (teacher plus ToS review)".
- **New RQ13 (P2):** "How much Twi and code-switched tool-call data, and of which kind (machine-translated from English vs. native-written or native-corrected), brings Twi and code-switched tool-call accuracy within a pre-registered gap of English at 138M without regressing Twi fluency?"
- **RQ10 (narrow, dormant):** "If a looped model is trained, does test-time loop scaling (more iterations at inference) improve tool selection, argument accuracy or abstention without extra training?" Note: "Dormant: the base model of record is the plain 138M dense twin; H7 deferred".
- **RQ12 (retire):** status RETIRED, note "Tool-assisted maths needs the model to write Python; maths and coding dropped by human 2026-12-24".
- **RQ1 (narrow, wording only):** "Does staged curriculum (English first, then Twi) beat a matched shuffled mixture at equal tokens?"
- **RQ9 (narrow, wording only):** replace "on EN/Akan fluency, maths and abstention" with "on EN/Akan fluency, tool calling and abstention". The 500M wording in RQ7, RQ8 and RQ9 is also stale (budget is now ~140M), but that is outside this change.
- **program_brief.philosophy:** "Human-like developmental curriculum instead of an all-round SOTA model. Teach language and fundamentals first (child to high-school level), then one skill (tool calling: deciding whether to call, choosing the tool, filling its arguments and using its result, in English and Twi), then interaction (chat, long context, retrieval). Goal: a "peak college student" that is excellent within its domains, knows the limits of its knowledge, and uses retrieval and tools for facts and computation it lacks. Maths and coding are not trained (human 2026-12-24)."
- **non_goals, replacing "Programming languages beyond scripting (shell, Python) as a primary target":** "Writing or running code in any programming language (shell and Python included), and mathematics as a trained skill (human 2026-12-24). JSON tool-call arguments are not code".
- **P1 persona_at_exit:** "Ghanaian high-school student: fluent English and Twi, fundamental knowledge". This drops "basic maths". Leave `data_recipe_draft` unchanged: it records what the base model was trained on.
- **CAP-TOOL name:** "Reliable tool / function calling with a fixed JSON schema, in English, Twi and code-switched requests, including correct no-call decisions".
- **P2 blocking precondition, replacing "Execution sandbox for RL rollouts (no network, resource limits)":** "Mock-tool harness for evaluation and verified rewards: deterministic stub tools, frozen retrieval index, JSON-Schema validator, no network, no code execution".

## 7. The 2026-12-27 instruction-tuning go/no-go

The criteria do not change: a short RFC and checked data by 27 December, a rehearsal on 48M, about 5 GPU-hours, and it ships beside the base model only if W2, W3 and W6 do not get worse (`rfcs/rulings/2026-12-12_four_week_replan.md` section 4).

Two consequences of the scope change:
- Any stretch instruction data must contain no maths or coding tasks.
- If the decision is "go", the stretch should be chat SFT only, using the template frozen in section 5 with the tool roles reserved. That way it becomes step 2 of the combined SFT instead of throwaway work.

Tool calling stays out of the stretch: it needs the mock harness, the eval set and a teacher ToS decision, and none of these can be ready by 27 December. The scope change does not make "go" more likely. The missing Akan instruction source and the near-empty GPU quota still decide it.

## Questions for the human

- Q1. Tools in scope: retrieval yes? Calculator yes, no, or direct arithmetic requests only? Simple deterministic tools (units, date, calendar stub, dictionary) yes?
- Q2. Teacher model for synthetic traces, chosen after a ToS review, and also whether public datasets generated by commercial models are acceptable under the same review.
- Q3. For P2 Twi data, is machine-translated Twi allowed if it is native spot-checked (P1 excluded MT Twi)? And are about 2 h of spot-checks before training plus eval-time rating acceptable?
- Q4. CAP-THINK: retire, narrow to a short plan before a call, or keep as an untested stretch?
- Q5. Approve the order: frozen chat template, then one combined chat + tool SFT (P2+P3a), then the rest of P3?
- Q6. Approve the replacement texts in section 6?
