# SFT licence and provenance check (RFC-0005 inputs)

All pages retrieved 2026-12-25 by literature-surveyor with WebFetch. WebFetch returns a small-model reading of
the page, so quoted wording should be rechecked on the page before it goes into the paper.
Policy: licence risk is accepted by the human; nothing here is excluded for licence reasons.
"Not stated" means the page fetched did not say. Nothing is filled from memory.

## 1. Teachers

| Model | Licence | Gated | Restriction on training other models with outputs | Source |
|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct (sha a09a35458c702b33eeacc393d103063234e8bc28) | Apache-2.0 (LICENSE file and API) | No | None in the LICENSE file | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/LICENSE ; https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct |
| mistralai/Mistral-7B-Instruct-v0.3 | Apache-2.0 | Only a privacy notice seen in the card metadata | None stated on the card | https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 |
| allenai/OLMo-2-1124-7B-Instruct | Apache-2.0 | Not stated | Card: "intended for research and educational use"; SFT data include third-party model outputs "subject to additional terms" (Gemma Terms of Use named) | https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct ; https://allenai.org/responsible-use (no output-training clause seen) |

Result: the RFC assumption (Apache-2.0 for all three) is confirmed. Qwen2.5-7B-Instruct is the cleanest choice.
OLMo-2 carries the inherited-terms note; the Gemma terms themselves were not fetched.

## 2. Translation: NLLB-200

| Model | Licence | Card statements | Source |
|---|---|---|---|
| facebook/nllb-200-distilled-1.3B | CC-BY-NC-4.0 | Research model, not for production; not for medical/legal or document translation; 512-token inputs; not certified translations | https://huggingface.co/facebook/nllb-200-distilled-1.3B |
| facebook/nllb-200-1.3B | CC-BY-NC-4.0 | Same | https://huggingface.co/facebook/nllb-200-1.3B |

Licence text (https://creativecommons.org/licenses/by-nc/4.0/legalcode.txt):
- The grant covers reproducing and sharing the Licensed Material and Adapted Material "for NonCommercial purposes only".
- NonCommercial: "not primarily intended for or directed towards commercial advantage or monetary compensation."
- Licensed Material is the work the licensor applied the licence to (here, the released model).

Meaning for a public Drago release (surveyor's reading, not legal advice):
- Neither the model cards nor the licence text seen says anything about ownership of translations or about training on them.
  Whether a model trained on NLLB output is "Adapted Material" is not settled by these pages.
- The conservative course is to release the SFT weights and the MT-derived data as non-commercial (CC-BY-NC-4.0),
  name NLLB-200 on the card, and tag every MT record. A commercial use of that model would be the exposed case.
- Running NLLB is itself a licensed use. Whether research by a company counts as NonCommercial is a legal question
  the human should be aware of.

## 3. Tool-calling datasets

| HF id | Size | Licence tag | Gated | Generator | Format | Note |
|---|---|---|---|---|---|---|
| Salesforce/xlam-function-calling-60k | 60,000; 97.7 MB | CC-BY-4.0; card also says research purposes only | Yes (auto; accept terms, HF token) | DeepSeek-V2-Chat (ids 0-33658), Mixtral-8x22B-Instruct (rest) | `query`, `tools`, `answers` as JSON strings | Open-model generated. Single-turn |
| argilla/apigen-function-calling | 109,402; 60.2 MB | CC-BY-4.0 | No | Card names Qwen2.5-72B-Instruct (column has 2 model values); includes xlam-60k | parquet: `query`, `answers`, `tools`, `model_name`, `origin` | Overlaps xlam: dedup |
| NousResearch/hermes-function-calling-v1 | 5 subsets: 1.89k, 1.89k, 5.21k (glaive), 1.34k, 1.24k | Apache-2.0 | Not stated | Not stated | `conversations` + `tools`; `<tool_call>{json}</tool_call>` | Multi-turn and JSON-mode subsets. Glaive subset overlaps glaive-v2 |
| Team-ACE/ToolACE | ~11.3k; 37.2 MB | Apache-2.0 | No notice | Not named (card or arXiv:2409.00920: "frontier LLM") | `system`, `conversations` (`from`/`value`); card lists EN and ZH | Multi-turn; filter Chinese |
| glaiveai/glaive-function-calling-v2 | 112,960; 271 MB | Apache-2.0 | No notice | Not stated (card, GitHub org) | `system`, `chat` strings | Needs parsing and strict JSON validation |
| nvidia/When2Call | 15k train_sft, 9k train_pref, 3.95k test; 63.4 MB | CC-BY-4.0 | No notice | Synthetic, model not stated | JSONL | Covers follow-up questions and "no suitable tool". Do not train on the test split |
| Agent-Ark/Toucan-1.5M | 1.65M rows; 21.8 GB (SFT subset 119k) | Apache-2.0 | No notice | Qwen3-32B, Kimi-K2, GPT-OSS-120B | parquet `messages` (Hermes template); SFT subset in Swift format | Agentic trajectories from real tools; many will exceed 2048 tokens: filter by length |
| prem-research/Funcdex-MT-Function-Calling | 1,787 (1,487 train); 9.6M tokens | MIT | Not stated | Not stated | `toolkit`, `system_prompt`, `tools`, `messages` | Multi-turn; long (about 5k tokens per row on average) |
| Salesforce/APIGen-MT-5k | 5,000; ~128 MB | CC-BY-NC-4.0; research only; "should not be used to develop models that compete with OpenAI" | Yes (accept terms) | GPT-4o, DeepSeek-V3 | ShareGPT `conversations`, `system`, `tools` | Commercial-model data; retail/airline only; long |

Source pages: https://huggingface.co/datasets/<id> for each id above (raw README also read for xlam, argilla, ToolACE,
glaive, hermes, APIGen-MT and When2Call; the xlam raw README returned 401, so the dataset page was used).

Do not train on: gorilla-llm/Berkeley-Function-Calling-Leaderboard (the BFCL benchmark; the RFC decontaminates against it).
Mirrors of xlam and glaive (for example lockon/, minpeter/) add nothing: use the originals.

Suggested order for EN tool data (open-model generated first): xlam-60k, argilla (non-xlam rows), When2Call train_sft,
Toucan SFT subset (short rows), then ToolACE, hermes and glaive as top-ups (generator unknown).

## 4. Chat/instruction datasets (including Twi)

| HF id | Size | Licence | Gated | Generator | Format | Note |
|---|---|---|---|---|---|---|
| HuggingFaceTB/smol-smoltalk | 460,341 train / 24,229 test; ~970 MB | Apache-2.0 tag; reused parts keep their own licences (smoltalk card) | No | Parent card: Smol-Magpie-Ultra by Llama-3.1-405B-Instruct; rest public sets, partly unnamed generators | `messages`, `source` | Best fit: built for SmolLM2 135M/360M; no function calling. Filter maths sources by `source` |
| teknium/OpenHermes-2.5 | ~1M | No licence tag | No | Largely GPT-4 (inferred from source names and tags) | `conversations` | Optional subset only; heavy in maths and code |
| CohereLabs/aya_dataset | ~204k; ~140 MB | Apache-2.0 | No notice | Human-written and human-edited | `inputs`, `targets`, `language_code` | **No Twi or Akan** (contrary to the task's assumption). English rows usable |
| CohereLabs/aya_collection_language_split, config `twi` | 7,320 train / 1,142 val / 2,378 test | Apache-2.0 | Not stated | Templated public sets; first 20 rows are all AfriSenti sentiment | `inputs`, `targets`, `dataset_name` | Full `dataset_name` mix not checked. AfriSenti is a benchmark: check against eval sets before use |
| saillab/alpaca_twi_taco | 62,002 (49.6k train); 111 MB | CC-BY-NC | No notice | Alpaca-52K (GPT-derived name; generator not stated on page) translated with Google Translate | `instruction`, `input`, `output`, `text` | Twi quality is visibly machine translation with label errors; Llama-style template in `text` must be discarded |
| ghananlpcommunity/gooaq-twi-2m | 2.95M; 589 MB | CC-BY-NC-4.0 | No notice | Twi translation of sentence-transformers/gooaq; method not stated | `conversations` (`from`/`value`) | Short factual QA; mixed-language noise seen |
| michsethowusu/ghana-chat-corpus-ak | ~226k; 414 MB | CC-BY-NC-4.0 | No notice | Twi via Google Translate with an Amharic pivot; content generator not stated | parquet | Passage-grounded long QA; pivot translation is a quality risk |
| enochprince/oasst1-akan | ~3.2k messages | MIT | Not stated | Translation method not stated | OASST tree (`message_id`, `parent_id`, `text`, `role`, `lang`) | Small multi-turn set |

Source pages: https://huggingface.co/datasets/<id> for each id above; smoltalk composition from
https://huggingface.co/datasets/HuggingFaceTB/smoltalk/raw/main/README.md .

Not for training: bigscience/xP3 Twi samples are FLORES translation pairs (card), a standard MT benchmark.

## 5. Points for the director and statistician

1. None of the Twi instruction sets found is shown to be human-written. All have machine or unstated translation.
   The 150-of-200 spot-check rule should also cover any of them that is used.
2. Salesforce xlam and APIGen-MT are gated: the human must accept the terms on Hugging Face before the Kaggle run.
3. Card-level decontamination: run the planned n-gram checks against BFCL, AfriSenti, FLORES and the sealed sets.
4. Searches were Hugging Face API keyword searches plus one web search. They are not exhaustive.

## Search log

| Query (2026-12-25) | Result |
|---|---|
| huggingface.co/api/datasets?search=function-calling&sort=downloads&limit=30 | 30 listed |
| huggingface.co/api/datasets?search=twi&sort=downloads&limit=60 | no instruction/chat/QA sets among those returned |
| huggingface.co/api/datasets?search=akan&sort=downloads&limit=60 | 60 listed; oasst1-akan, Akan_Llama_Threads (not inspected) |
| web: "Twi Akan instruction-following dataset LLM huggingface" | led to alpaca_twi_taco and the MiniCPM5-1B-Twi card (gooaq-twi-2m, ghana-chat-corpus-ak) |
| huggingface.co/api/datasets?author=HuggingFaceTB&search=smol | smol-smoltalk confirmed |
