# Platform facts: Kaggle, Colab, Hugging Face Hub (retrieved 2026-12-02)

Kinds of source: official docs (D), proxy-rendered official docs (P, Kaggle pages are JS-rendered; text via r.jina.ai), secondary/third-party (S).

## Kaggle
- Accelerator list (D): kaggle-cli docs/kernels.md, "Accelerators available as of Sep 2026": NvidiaTeslaT4 (GPU T4 x2, default), NvidiaTeslaA100, NvidiaL4, TpuV5E8 (TPU v5e-8), NvidiaL4X1, TpuV6E8, NvidiaH100, NvidiaRtxPro6000. "Some ... only available to participants of specific competitions, and some ... only to Kaggle admins." No TpuV3-8 in the list. Which of these a free account can use is NOT stated. [st_doc_kaggle_cli_kernels]
- Notebooks doc (P): 12 h CPU/GPU session, 9 h TPU session; Save & Run All must finish in same limits; 20 GB auto-saved /kaggle/working; scratch outside not saved; T4 x2: 4 cores, 29 GB RAM; P100: 4 cores 29 GB; TPU "1VM": 96 cores, 330 GB RAM, "TPU v3-8"; idle timeout 20 min (this page) vs 60 min (efficient-gpu-usage page); no base weekly quota stated on this page; queues at busy times. [st_doc_kaggle_notebooks]
- TPU doc (P): "20 hours per week of TPUs", "9h at a time". Page says it "was written for earlier TPU versions that Kaggle no longer supports" => STALE for hardware type; quota figure unconfirmed for current TPUs. [st_doc_kaggle_tpu]
- Efficient GPU usage (P): "The quota resets weekly and is 30 hours or sometimes higher depending on demand and resources". 60-minute idle timeout. [st_doc_kaggle_efficient_gpu]
- Community Q&A (low reliability): lists "TPU v3-8" and "TPU v3-8 (Deprecated)"; "This accelerator is deprecated and is no longer actively supported on Kaggle." [st_web_kaggle_qa_accelerators]
- Anecdote (low reliability, 2026-02-24): Kaggle "TPU v5e-8", 20 h/week, queues of 50-60 during a hackathon. [st_web_chiaw_two_weeks]
- Google dev.to post says 8 v5e chips, but quota wording "20 hours per month with 9-hour daily limit" conflicts with the weekly figure; unresolved. [st_web_devto_tpu_myth]
- Google blog Aug 2025 says Kaggle/Colab TPU v2 or v3 (8 cores); GPT-2 124M ~7 h on Kaggle TPU v3. Predates the Sep 2026 CLI list. [st_web_gpt2_jax_tpu]
- Conclusion: hardware type is a CONFLICT. Newest official evidence (Sep 2026 CLI list) points to v5e-8 (and maybe v6e-8), not v3-8. Must be confirmed by selecting the accelerator in a notebook session (human or kaggle CLI run) and printing jax.devices().

## Colab free (D, st_doc_colab_faq)
- "The types of GPUs and TPUs that are available in Colab vary over time"; limits unpublished ("Colab does not publish these limits"); free notebooks max 12 h "depending on availability and your usage patterns"; idle timeout exists, duration not given; no disk/RAM figures; background execution not in free tier; free runtimes without positive compute-unit balance cannot use SSH/remote desktop and may be terminated without warning.

## Hugging Face Hub
- Storage (D, st_doc_hf_storage_limits): free user private storage 100GB; public "best-effort". Recommended: <100k files/repo, <10k entries/folder, file <200GB (hard 500GB), commits <100 files each; "no hard limit" on commits but UX degrades "after a few thousand commits". `super_squash_history` squashes all history to one commit; irreversible; LFS file history removed; quota effect within 36 h. Deleting LFS pointers alone frees nothing. PR refs also hold storage.
- Rate limits (D, st_doc_hf_rate_limits): free user 1,000 API / 5,000 resolver / 200 pages requests per 5-min window (page: "September '25", free tiers "subject to change"). Per-action limits (repo commits etc.) are NOT documented. Unconfirmed: any commits/hour cap.
- Upload (D, st_doc_hf_upload): upload_folder resumable, hf_xet chunk dedup, `run_as_future` for non-blocking uploads (ordered queue), auto-split into multiple commits for many files. Whether Xet dedup reduces quota accounting for successive checkpoints: not stated (unverified).
- Planning arithmetic (DERIVED, not a source fact): 3 rolling full states at 6-8 GB = 18-24 GB, well under 100 GB, but each overwritten checkpoint stays in LFS history until super-squash; schedule squash.
