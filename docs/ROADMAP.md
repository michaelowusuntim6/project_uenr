# Roadmap

## Done

- Measured hardware audit (`docs/AUDIT.md`): 2C/4T Ivy Bridge, AVX1+F16C,
  no FMA/AVX2; 33.9 GFLOP/s/core, 13.4 GB/s two-thread DRAM.
- FMA-free scalar/vector formulas and a 64-byte-aligned tensor arena.
- AVX1 GEMM (8×8 microkernel, packed panels), GEMV, futex/spin pool.
- Full transformer forward/backward: RMSNorm, QK-norm, split-half p-RoPE,
  MQA/GQA attention, SwiGLU, four-norm residual, softcaps.
- Sparse MoE: top-1 routing, shared expert, aux loss, grouped dispatch.
- Byte-level BPE with pretokenization, word-frequency trainer, atomics.
- Streaming `prepare` (200 MB → 55.2M train tokens), SFT/tool/reward/DPO data.
- Pretrain, SFT, DPO as a strict linear pipeline (LoRA, PPO and the
  learned reward model retired to legacy research after ADAPT analysis).
- KV cache: compact donor slots, cross-layer sharing, sliding ring buffers,
  FP32/FP16/INT8, exact parity tests.
- Inference: top-k/p/min-p, repetition/no-repeat-ngram, constrained tool JSON,
  prompt-lookup speculation, batched multi-sequence decode.
- Eval: val loss/ppl, tokenizer metrics, generation end/repetition/JSON metrics.
- Memory: INT8 Adam, attention-prob checkpointing, lean inference scratch,
  full block gradient checkpointing (1.54× less RSS at seq 512), FP16
  attention-probability storage (1.62× less with block), and a no-base-state
  QLoRA path (1.16× less LoRA/QLoRA RSS).
- Crash-safe UMDL v2 checkpoints (Adafactor/AdamW/INT8-Adam/Muon state),
  newest-3 rotation, SIGINT save, `--resume`, scale/draft profile.
- GitHub Actions cloud training workflow (ubuntu-latest, 4 vCPU/16 GB,
  manual dispatch, per-run checkpoint releases).
- Four-thread training on the cloud runner (main + 3 workers, CPUs 0–3);
  the laptop profile remains two threads.
- Runtime AVX2+FMA dispatch (GEMM/GEMV, attention, RMSNorm, SwiGLU,
  softmax-CE, AdamW, RoPE, INT8/Q4 KV) and opt-in AVX-512 GEMM/attention;
  the Ivy Bridge path remains the laptop default.
- Cloud defaults now match the v2 plan: pretrain 2000 steps @ lr 5e-4 on the
  deduped 102 MB ghana corpus (batch 64 winners came from run 1; run 1 also
  showed run-1-overfit, so v2 re-trains from scratch on deduped data).
  batch_size/lr remain workflow inputs.
- Batch/LR sweep, AVX-512, and post-saturation measurements are recorded in
  `docs/ARCH_OPTIMIZATION.md`.
- INT8 KV default with batched/continuous inference support, and a shared
  SwiGLU activation clamp across scalar/AVX2/quantized paths.
- SFT document-boundary packing (1.14× measured), R1 arithmetic verifier
  rewards with zero-variance skip and reference refresh, and an opt-in
  Newton–Schulz Muon (rejected as a CPU default after a 75× cost measurement).
- Interactive launcher (23 actions), CLI, tests, benchmarks, docs.
- **Ghana Education Corpus v2 trained end-to-end** on the cloud runner:
  pretrain 1,708 steps (4.4187 / ppl 83.0 in-run; 4.4531 / 85.89 canonical
  local), SFT 300 (6.2969 / 542.88), DPO 120 (6.4784 / 650.93; runner
  6.5980 / 733.62), eval (run 47253449852). Alignment overfits the small
  sets, so the pretrain checkpoint at step 1708 is the publish target.
- **Published**: [HF dataset](https://huggingface.co/datasets/michaelowusuntim6/ghana-education-corpus)
  and [HF model](https://huggingface.co/michaelowusuntim6/uenr-ghana-base)
  (release `pretrain-checkpoint` / `pretrain.bin` = HF `model.bin`, the
  val-selected step-1708 checkpoint, canonical tokenizer, measured model
  card). `scripts/infer_published.sh` fetches and runs it locally.

## Next

1. **Grow the alignment data** (SFT/DPO) before another chain: at 5,606/585
   samples, SFT/DPO raise held-out val from 4.45 to 6.30/6.48 and are not
   publishable. This is the option-3 (more data) precondition.
2. **ADAPT follow-ups** tracked in `docs/CHECK_LIST03.md`: MLA-style latent
   KV, HCA/CSA hybrid attention, bounded replay, QAT-heavy variants. These
   are experiments, not defaults.
3. **Scale-profile draft retraining** so draft speculation wins at 64.8M.
4. **Speculative decoding that wins** and display sanitizer/full NFC.
5. **Scale-up run** (20–50M total params / larger corpus): the epoch formula
   already scales the budget.
6. **Kernel follow-ups:** pack A panels, measure AVX-512 at 2 threads, and
   investigate the 1024-cube memory bound.
7. **Smarter SFT packing** (document-boundary masks, no padding waste).
8. **Packed INT4 training base (legacy QLoRA item)**: only if QLoRA research
   is revived; the supported pipeline uses full fine-tuning.
