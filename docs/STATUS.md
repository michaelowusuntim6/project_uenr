# Project Status / Handoff

> **Release:** v0.1.0, first public release (2026-11-17). See
> [`RELEASE.md`](RELEASE.md) and [`../CHANGELOG.md`](../CHANGELOG.md).

> Read this first when resuming. Owning plan: `docs/CHECK_LIST.md` (items 1–58 with
> measured xN and commits). Architecture: `docs/ARCHITECTURE.md` and
> `docs/DOCUMENT.md`. Build/ops: `docs/BUILD.md`.

## State

UENR is a complete dependency-free C system: byte-level BPE, streaming data
preparation, and a strict linear training pipeline
(**pretrain -> SFT -> DPO -> eval**) where each phase loads the
previous checkpoint. LoRA/QLoRA, PPO and the learned reward model were
retired from the CLI/menu/workflow after the DeepSeek adaptation study
(`docs/ADAPT.md`); their code and tests remain as legacy research. The system
also ships KV-cached and batched inference, constrained decoding, evaluation,
a 23-action launcher, tests, and documentation. It builds warning-free on the
target i5-3210M (AVX1+F16C, no FMA/AVX2). Runtime AVX2+FMA copies of the hot
kernels are selected on newer CPUs; see `docs/ARCH_OPTIMIZATION.md`.

Default TinyStories profile (`config/uenr.toml`): **8,451,456 total /
1,275,264 active** parameters, 24 experts top-1 plus a 277-wide shared expert,
MQA (1 KV head), two-layer cross-layer KV sharing (SGSG plan), sliding window
128 + global attention, four-norm residual blocks with zero-init post norms,
p-RoPE tables, optional V-norm/softcaps.

Ghana Education Corpus profile (`config/uenr.ghana.toml`): **4,021,056 total /
547,648 active**, 4 layers, C=128, 4 query heads, 1 KV head, 8 experts top-1
plus a 128-wide shared expert, vocab 16,384. The Ghana chain is the current
work; measured results are in the next section.

## Ghana Education Corpus chain (2026-12-03/04)

The full supported sequence ran on the GitHub Actions CPU runner with
`config/uenr.ghana.toml`: pretrain -> SFT -> DPO -> eval, each phase loading
the previous stable checkpoint. Exact corpus: **23,067,942 train + 753,705
held-out val tokens** (near-duplicate-free v2), **5,606 SFT samples**, **585
DPO pairs**. Canonical tokenizer: 16,384-vocab BPE, 128,920 bytes, md5
`6e278b99994810e0b413e492004147e7` (reproduced byte-for-byte from the v2
corpus).

| Phase | Run | Steps | Final train loss | Held-out val (canonical, 16x256) | Wall time |
|---|---|---|---|---|---|
| Pretrain | [47043276461](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47043276461) first segment; [47095863324](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47095863324) resume | 1708 (1408 + 300) | 4.6486, ema 4.5842 | **4.4531 / ppl 85.89**; in-run hook 4.4187 / 83.0 at step 1708 | 3h24m + 57m |
| SFT | [47248335256](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47248335256) | planned 300 of 400 requested | 0.0655, ema 0.0945 | 6.2969 / 542.88 | 31m |
| DPO | [47252850759](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47252850759) | 120 | 0.4202, pair acc 1.00 | 6.4784 / 650.93 | 15s training |
| Eval | [47253449852](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47253449852) | n/a | n/a | DPO **6.5980 / 733.62** (4x256) | ~2m |

Consequences, all measured:

1. The **val-selected pretrain checkpoint** (`model_best.bin`, step 1708) is
   the best model: 4.4187 in-run / 4.4531 canonical local; published as
   release `pretrain-checkpoint/pretrain.bin` / HF `model.bin`. The chain gate
   (< 6.0) is met at pretrain, so SFT/DPO were allowed to run.
2. **SFT and DPO overfit their tiny alignment sets.** Final training losses
   are 0.0945 (SFT ema) and 0.4202 (DPO), and DPO reaches 100% pair accuracy,
   but held-out val rises to 6.2969 / 6.4784. The final DPO eval 6.5980 fails
   the 6.0 bar, so the DPO checkpoint is **not** the publishable base.
3. The pretrain resume is real: run 47095863324 loaded optimizer state from
   step 1408 and continued to 1708 (val 4.4329 -> 4.4187 in the last 8
   steps), proving crash-safe resume plus the val-selected snapshot.
4. Local canonical-tokenizer re-evals: pretrain 4.4531 / 85.89, SFT 6.2969 /
   542.88, DPO 6.4784 / 650.93 (all 16x256 = 16,384 tokens). The runner
   standalone DPO eval with 4x256 is 6.5980 / 733.62; compare only equal
   windows.

Publish target: release `pretrain-checkpoint` / `pretrain.bin` (also HF
`model.bin`; step 1708), NOT the SFT or DPO checkpoint. **Published**:
[HF dataset](https://huggingface.co/datasets/michaelowusuntim6/ghana-education-corpus)
+ [HF model](https://huggingface.co/michaelowusuntim6/uenr-ghana-base)
(model.bin = the val-selected checkpoint, tokenizer.bin = canonical,
vocab/merges, model card with the measured table).

Run it through the helper (fetches/caches under `artifacts/published/` and
never overwrites the repo's own `artifacts/`; first run downloads ~16.5 MB):

```bash
scripts/infer_published.sh --prompt "Photosynthesis is the process by which" --tokens 40 --greedy
scripts/infer_published.sh --chat
scripts/infer_published.sh --eval --batches 16 --seq 256   # needs data/val.bin
```

`--offline` reuses the cache, `--force` re-fetches, and
`make infer-published` / `make eval-published` wrap the same commands.  The
helper verifies the canonical tokenizer md5 and uses the published model, so
a locally overwritten `checkpoints/model_best.bin` cannot silently change the
result.  Local verification at upload time: val 4.4531 / ppl 85.89; 40-token
greedy generation coherent.

## Verified commands

```bash
cd /home/mike/Documents/project_uenr
make -j2                    # warning-free
make test                   # all test binaries pass
./uenr tok-train            # byte-level BPE (pretokenized), ~4 s on 8 MiB
./uenr prepare              # streams 200 MiB -> UDAT (tokenizer: 8 MiB sample)
./uenr train --steps 100    # pretrain (val ppl 81.0 at 100 steps)
./uenr eval                 # val loss/ppl, tokenizer + generation metrics
./uenr --config config/uenr.ghana.toml eval --load checkpoints/dpo.bin \
    --split val --batches 16   # Ghana chain: canonical-tokenizer val
./uenr infer --prompt "Once upon a time" --tokens 128 --greedy
./uenr infer --batch prompts.txt --tokens 20 --greedy
./uenr sft|dpo --steps N
scripts/train_pipeline.sh --short   # 4/4/2/2 linear pipeline
./uenr bench --size 256
./uenr-menu                 # interactive; last option exits
```

Data/tokenizer artifacts and checkpoints are local (gitignored). Old checkpoints
from before item 49 (the KV-head/width change) are rejected by the shape check;
retrain.

## Headline measurements (target laptop)

| Metric | Value |
|---|---|
| GEMM 256³ | ~21 GFLOP/s (1.32× the first blocked kernel) |
| Pretrain throughput | ~1.15k tok/s default Adafactor (1.23k AdamW), vs 878 baseline |
| 100-step pretrain (v0.1.0 validation) | val loss **4.1572**, ppl **63.89** with Adafactor (8×512 eval, 16,384 tokens) |
| Training RSS (default) | **215,748 KiB** one step with Adafactor (v0.1.0 validation); 349.7 MB AdamW measured separately |
| Serving stack | 16 prompts, shared 120-token prefix: 0.77 s vs 2.56 s (**3.32×**) |
| 300-step stability run | loss 7.694→3.706, val loss 3.610, ppl 36.98, no NaN |
| Decode, 128 tokens | ~1.0–1.1k tok/s, exact KV parity |
| Batched inference, B=8 | 1718.5 tok/s vs 538.5 sequential (3.19×) |
| KV at S=512 | 160 KiB FP32 (640 rows) |
| KV at 1M (default, no eviction) | 256 MB FP32 / 122 MB FP16 / **64 MB INT8 (61 MiB)** / 40 MB Q4 |
| KV at 1M (optional eviction) | ~388 rows ≈ 24 KiB INT8 (~0.1 MB FP32) |
| Default KV precision | INT8 (64 B/token at 1M, ~1.04× FP32 decode, 4.5e-3 max logit error) |
| SFT packing | 733 vs 643 tok/s (1.14×) at seq 128 |
| GRPO (legacy, removed from pipeline) | exact-answer arithmetic rule reward, zero-variance skip, reference refresh 400 |
| True Muon | opt-in only: 75× the Adafactor step cost |
| Inference RSS at 64k ctx | 150.8 MB (was 985.8 MB) |
| Attention-prob checkpointing | S=1024 RSS 610→463 MB (1.32× less, 0.86× speed) |
| Full block checkpointing | seq512 RSS 382→248 MB (1.54× less), 0.81× speed |
| FP16 activation storage | + block at seq512: 248→236 MB (1.62× less vs default), 0.96× of block speed, identical loss |
| QLoRA / LoRA low-RAM | 225→194 MB (1.16× less), speed unchanged, no base grad/optimizer state |
| Resume | newest step file vs model_out by header step; optimizer state restored; SIGINT saves after current step |
| Sparse decode | 1.38× @2048, 3.19× @8192 (eviction off) |
| INT8 Adam | optimizer state 64→40 MB (1.6×), RSS 349.6→259.4 MB (1.35×), ppl 81.27 |
| Tokenizer | 3.64 bytes/token, round-trip exact; 55.2M train tokens from 200 MB |

This table is the **default TinyStories profile** on the target laptop. Rows
explicitly labelled as earlier development measurements (optimizer A/Bs,
300-step run, batched/serving) use their own checkpoints and eval windows; the
two v0.1.0 validation rows above are the current release numbers. Do not
combine them with the Ghana profile numbers in the Ghana chain section above:
that profile has its own 4.02M model, corpus, tokenizer artifact and eval
windows. (Metric rows marked earlier are historical; the Ghana chain is the
current end-to-end result.)

## Tests

`make test` covers math/config/GEMM/ops, gradcheck (dense, MoE, shared-KV,
donor accumulation, recompute-attn, softcaps), tokenizer, sampled softmax, KV
cache (FP32/INT8/FP16, sharing, sliding windows, span/multi parity), INT8 Adam,
and JSON constraints. `make check` builds everything including benchmarks.

## Known limitations / deferred items

- **Ghana SFT/DPO overfit (current):** pretrain val 4.4531, SFT 6.2969, DPO
  6.4784 canonical local (runner DPO 6.5980 at 4x256). Training losses fall to
  0.0945/0.4202 and DPO pair accuracy is 1.00, but held-out LM loss rises, so
  the pretrain checkpoint (run `model_best.bin`, published as release
  `pretrain.bin` / HF `model.bin`) is the published model.
- **Cross-tokenizer evals are invalid:** every earlier local eval of a
  cloud-trained checkpoint used the stale v1 tokenizer and must not be cited;
  only the canonical-tokenizer rows above are comparable.
- Items 7/26 (FP16 weight storage, two-row GEMV) were implemented, measured
  slower, and reverted; see `docs/CHECK_LIST.md`.
- Item 22 speculative decoding is implemented and exact, but prompt-lookup
  acceptance on the smoke model was 0/37 (0.38×), so it defaults off.
- Item 30 is complete: `training.block_checkpoint` keeps one layer's saved
  activations and re-runs each layer forward during backward (gradcheck cases
  `block-checkpoint`, `block+donor-adapter`, `block+fp16-probs`).
- Item 32 QLoRA is implemented as INT4 quantize-dequantize of the frozen base
  plus LoRA; base gradients and optimizer state are not allocated. Storing the
  base itself in packed INT4 would save another ~27 MB and is future work.
- `training.fp16_activations` stores attention probabilities as FP16 (largest
  saved activation); other activation buffers remain FP32.
- Items 37–39/45 (large-corpus/scale/distillation) are intentionally deferred.
- The sanitizer implements NFC-lite (a small Latin base+mark composition table),
  not full NFC/NFKC; byte output can be invalid UTF-8 (display sanitizer is
  roadmap).
- Configuration is strict: unknown sections/keys, malformed values and
  out-of-range settings are errors; no-op hardware/PPO keys were removed.
- Resume discovers periodic checkpoints by header step even when the final
  model is absent; optimizer initialization is idempotent and a mismatch in
  optimizer kind fails instead of silently dropping state.
- DPO/PPO/GRPO fail closed when the policy or reference checkpoint is missing;
  PPO/GRPO use the k1 reference KL with a correct gradient.  (GRPO is legacy
  C capability: it was removed from the pipeline after it measurably damaged
  the LM — pol_loss ~8, ppl 49k on the run-1 model.)

## Correctness and release pass (2026-11-17)

The mission fixes were applied one commit at a time, each with focused
regression tests; the full suite, Clang build, ASan/UBSan build and the
end-to-end smoke script pass.

| Fix | Commit |
|---|---|
| SFT next-token label alignment; tail truncation keeps supervision | `12f1975`, `d6da88e` |
| DPO gradient direction | `d555074` |
| PPO/GRPO gradient sign, clipping, reference k1 KL, temperature | `49e660c` |
| Idempotent optimizer init and mismatch rejection | `d26777f` |
| Resume discovers periodic checkpoints without a final model | `0035b24` |
| DPO/RL reference and reward-model fail-closed loading | `d88cfc9` |
| Malformed preference JSONL (uninitialised frees, size bound, NUL) | `232c625`, `1c42a97` |
| Continuous/batched inference ownership and cleanup | `a56315e`, `7648d6c` |
| GEMM allocation-failure fallback | `31b4cb6` |
| Attention-backward failure propagation + persistent scratch | `0101548` |
| NFC-lite E/e diaeresis mappings + table tests | `2c7910c` |
| SFT preparation buffer leak | `cb08d08` |
| Strict config parser, ranges, dead-option removal, profiles | `7faa5f5`, `d7fac0d` |
| Same-type donor validation for shared KV layers | `fbd0c86` |
| Preparation-size consistency (200 MiB / 8 MiB) | `e41d444` |
| GNU nested function removed (Clang) | `bd9c358`, `431c90f` |
| Ivy Bridge build profile + `check-isa` | `cc5f0b7` |
| Smoke/sanitizer infrastructure and benchmark record | `b660951`, `07adc54` |

`make check` runs the GCC build, all tests, benchmarks and the ISA check;
`make smoke` runs the temporary-directory end-to-end pipeline.

## License

**Licensing decision completed (2026-11-17): UENR is distributed under the
Apache License, Version 2.0 (SPDX: `Apache-2.0`).** The canonical full text is
in the repository-root `LICENSE` file. Provenance review found no copied or
vendored third-party source: `karpathy/llm.c` (MIT) and the Apache-2.0
MiniMind project informed the architecture and training design only, as
recorded in README and `docs/AUDIT.md`. No separate NOTICE is required.

## Files to update when continuing

- `docs/CHECK_LIST.md` — living plan, measured xN, commit per item.
- `docs/ARCHITECTURE.md` — model and KV architecture.
- `docs/STATUS.md` — this file.
- `docs/TODO.md` / `docs/ROADMAP.md` — future work.
