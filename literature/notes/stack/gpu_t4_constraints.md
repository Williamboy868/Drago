# T4 / GPU path (retrieved 2026-12-02)

- T4 [st_doc_nvidia_t4]: 16 GB GDDR6, 65 FP16 TFLOPS (mixed precision), 8.1 FP32 TFLOPS, 320+ GB/s, Turing, 70 W. (No bf16 listed.)
- bf16 needs Ampere or newer per FlashAttention README ("bf16 requires Ampere, Ada, or Hopper GPUs") [st_doc_flashattn_readme]. So T4 = fp16 + loss scaling.
- Loss scaling [st_doc_pytorch_amp]: "Gradient values with small magnitudes may not be representable in float16 ... flush to zero"; float16 uses torch.autocast with torch.amp.GradScaler together. Original method: st_micikevicius2017mixed (metadata only).
- FlashAttention-2 CUDA targets Ampere/Ada/Hopper; for Turing README says "see the separate flash-attention-turing repo, which supports a core subset of FlashAttention features on Turing" (third-party repo github.com/ssiu/flash-attention-turing; quality/backward support/head dims UNVERIFIED).
- PyTorch SDPA [st_doc_pytorch_sdpa]: backends FlashAttention-2, memory-efficient (xFormers-derived), math; "each of the fused kernels has specific input limitations" (not listed on page); math path keeps float32 intermediates for half inputs. Whether the mem-efficient kernel runs on sm75 in fp16 is not stated on the page (unverified, test on a T4).
- Memory for 500M + Adam: ~8 GB fp32 states (derived) on a 16 GB T4 leaves little; 2xT4 needs sharding (FSDP/ZeRO) or 8-bit/bf16-state tricks; no NVLink statement retrieved (UNVERIFIED).
- Ratio (derived): 2xT4 peak fp16 130 TF vs v5e-8 1.58 PF bf16, ~12x on paper, consistent with using T4 only for proxies/eval/fine-tuning.
