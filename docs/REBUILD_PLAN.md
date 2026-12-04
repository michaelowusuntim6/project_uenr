# UENR Rebuild v2 — final record (2026-12-04)

> **Status: COMPLETE.** Every phase below is checked and pushed. This file
> was rewritten from the working checklist into the final, deduplicated
> record; the item-by-item history is also in `docs/CHECK_LIST.md` and
> `docs/CHECK_LIST02.md`, and the current state is `docs/STATUS.md`.
> All numbers are measured unless marked as a plan/estimate.

## Measured baselines (Phase 0, 2026-12-02)

- Historical shrink profile (`config/uenr.ghana.toml` before C=128): total
  6,277,248 / active 1,067,136 params; laptop 421 tok/s at 4 threads
  (10.63 GFLOP/s, mfu 7.8%), runner 2,399 tok/s (60.65 GFLOP/s, mfu 44.7%).
- Current Ghana profile: **4,021,056 total / 547,648 active**, 4 layers,
  C=128, 8 experts top-1 + 128-wide shared expert, vocab 16,384.
- Last pre-rebuild full run: train loss 4.32 (ema 4.24), held-out val 9.31 /
  ppl 11,084, 60% 3-gram repeats. 40-step sanity: train 6.54 / val 6.50.
- Corpus v1: 106,110 chunks / 115.3 MB train + 5.0 MB val, 66,528 exact-
  duplicate chunks removed, 1,328 source files.
- 2,000-step budget at runner speed: 16,384 tok/step x 2000 / 2399 tok/s
  ~= 3.8 h, inside the 600-min Pretrain timeout.

## Phase 1 — Near-duplicate removal (MinHash/LSH)
- [x] P1.1 Chunk/dedup path audited in `corpus/tools/ghcorpus.c`.
- [x] P1.2 MinHash stage: 5-word shingles, 64 hashes (8 bands x 8 rows),
      Jaccard threshold ~0.8, deterministic seeds, libc-only, no seen-state
      shared between train and val outputs.
- [x] P1.3 `tests/test_ghcorpus.c` covers near-dup behavior; tests green.
- [x] P1.4 `clean` + `chunk` re-run. Final: 94,219 chunks, 3,488 val chunks,
      70,826 exact dups (+7,553 MinHash near dups) removed, 102.0 MB train /
      3.9 MB val in 8.4 s.
- [x] P1.5 SFT/DPO data regenerated; merged `ghana_sft.jsonl` rebuilt.
- [x] P1.6 Sub-agent review (DeepSeek-V4.1-Flash): 5 defects fixed
      (self-counting heap set, rehash at 70%, 64-candidate cap, band guard,
      trim-after-free). Post-fix re-chunk: 90,731 train lines / 3,488 val
      lines, 40 boilerplate chunks. Old 16,182 boilerplate count was a
      self-counting artifact.

## Phase 2 — HF dataset refresh + release cleanup
- [x] P2.1 Deduped v2 corpus + card uploaded to
      `michaelowusuntim6/ghana-education-corpus` (train/val/sft/dpo/
      manifest/README).
- [x] P2.2 Config recipes point at HF resolve URLs (commit 24dffb2).
- [x] P2.3 All 12 dataset/checkpoint releases deleted (dataset-ghana-*,
      pretrain/sft/dpo/grpo-checkpoint, dataset-*); only v0.1.0 source
      release remained. GRPO references swept from scripts/workflow/menu/
      corpus/docs.

## Phase 3 — Remove GRPO from orchestration
- [x] P3.1 `scripts/dispatch.sh`: grpo mode removed.
- [x] P3.2 `scripts/run_phase.sh`: grpo case + checkpoint pulls removed.
- [x] P3.3 `scripts/train_pipeline.sh`: GRPO phase/step variable removed.
- [x] P3.4 `.github/workflows/train.yml`: grpo choice/job/artifacts removed.
- [x] P3.5 `src/menu.c`: GRPO entry removed; menu test counts updated.
- [x] P3.6 Docs sweep completed; GRPO remains only as legacy library code
      and unit tests.
- [x] P3.7 `config/uenr.ghana.toml`: grpo/rl dataset sections removed;
      config validates.

## Phase 4 — Script rewrite pass
- [x] P4.1 Sub-agent B audit: 164 findings; run-breakers fixed first
      (runner could not fetch `paths[1] ghana_val.txt` -> `url2`, commit
      c0ef830; workflow defaults were still 1600/1.41e-3).
- [x] P4.2 Audit fixes, one commit per file: train.yml defaults and
      release-create guards; run_phase required STEPS + config-driven
      data checks; train_pipeline 2000/400/120 + `--dpo-lr`; dispatch
      option guards; watch/cleanup `-h` ranges; bootstrap publish opt-in;
      fetch_and_convert RL recipe removed; clean_all mktemp shards;
      corpus/pipeline stats list; Makefile corpus-stats list; smoke header
      and section overrides; manifest rebuilt (1,328 files).
- [x] P4.3 Correct values applied and verified: pretrain steps 2000, lr
      5e-4, weight_decay 0.2, warmup scaled to 2000, threads 4, SFT 400 /
      DPO 120, DPO lr 2e-4. Config and workflow agree.

## Phase 5 — CPU cache optimization (measured on the laptop)
- [x] P5.1 GEMM bench matrix: i5-3210M AVX1 only, NN/NT/TN 192^3, 2T
      pinned CPUs 0,2: 43-53 GFLOP/s across runs (noisy under desktop
      load). 4T (0,1,2,3): 26-51, no consistent win; SMT neighbors hurt
      NT (23.2). Verdict: laptop keeps 2T pinned 0,2; runner uses 4T.
      AVX2 path not measurable on this CPU.
- [x] P5.2 kvbench at the old 6.28M checkpoint, S=2048 (tok/s prefill/
      decode): fp32 681/668, fp16 675/668, int8 639/625, q4 646/636,
      q4rot 642/632, q2 336/319 (int8 0.14 MB KV). Train A/B, 30 steps,
      threads 4: C=192/FF=192 418 tok/s; C=160/FF=160 533; C=128/FF=128
      669 (10.6 GFLOP/s each). C=128 is 1.6x faster -> hidden=128,
      heads=4, ffn=128.
- [x] P5.3 Sub-agent C review: C=128 is sound on laptop and runner; the
      mechanism is FLOP reduction, not L3 fit. Delivered rate is flat
      ~10.6 GFLOP/s across C=192/160/128; ~75-80% of step FLOPs are the
      C-scaled tied-embedding logits GEMM. Kernel/heads/HD assumptions
      verified.
- [x] P5.4 Threads/pin/SIMD encoded: laptop 2 threads pinned 0,2; runner
      4 dedicated vCPUs; runtime AVX2+FMA dispatch on newer CPUs.

## Phase 6 — Full end-to-end local test
- [x] P6.1 `make` warning-free; `make test` green (20 suites).
- [x] P6.2 `bash corpus/pipeline.sh` run twice: second run skips all
      stages (4 x "already done"); git tree unchanged.
- [x] P6.3 `tok-train` + `prepare --phase all`: 94,219 lines -> 23,067,942
      train tokens / 753,705 val tokens; SFT 5,606 samples; DPO 585 pairs.
- [x] P6.4 40-step pretrain at C=128: train ema 8.74, val 6.91 (ppl 1003),
      438-550 tok/s. Parity anchor; the 6.0 chaining bar applies to the
      2000-step run.
- [x] P6.5 Chain smoke (pretrain 40 -> SFT 20 -> DPO 10 -> eval): PASS;
      DPO descendant val 6.80 vs pretrain parent 6.91, so the run-1 damage
      mode did not reproduce at smoke scale.
- [x] P6.6 `infer` sample on `dpo.bin`: coherent-ish fragments, no crash,
      545 tok/s decode.
- [x] P6.7 Secret/blob sweep: no token strings in history/tree; data,
      corpus text and checkpoints gitignored.

## Phase 7 — Cloud run (final chain)
- [x] P7.0 Preflight caught two defects before the long run: the workflow
      "defaults" commit was a silent no-op (first dispatch at the old
      overfit lr), and the bootstrap `idx != 1` guard rejected the two-path
      Ghana dataset on a cold runner. Both fixed with asserted edits.
- [x] P7.1 Option 2 implemented (user decision): val-selected pretrain
      checkpoint. `[run].val_every` + `--eval-val-every N`, pretrain val
      hook every N steps (8 forward batches, EMA-consistent, reuses acts),
      prints val loss/ppl and saves the best snapshot to
      `<checkpoint_dir>/model_best.bin` (marked `*`). `run_phase.sh`
      publishes it over `pretrain.bin`; the workflow uploads it.
- [x] P7.2 First pretrain dispatch: run 47043276461, 2026-12-03 05:32 UTC.
      Schedule capped the requested 2000 at 1 epoch = 1,408 steps. Runner
      speed measured 1,836 tok/s (29.1 GFLOP/s, mfu 21.5%), 3.5 h.
- [x] P7.3 Evaluation-tokenizer root cause of the earlier CHAIN_HOLD. The
      laptop had the Nov-30 v1 tokenizer; cloud runs retrain on v2. Re-
      training locally on v2 reproduced the runner tokenizer byte-for-byte
      (128,920 bytes, md5 6e278b99994810e0b413e492004147e7). With the
      canonical tokenizer, run-47095863324's `model_best` re-evaluates at
      4.4531 / ppl 85.9 locally (4.5326 / 93.0 runner standalone), matching
      the in-run hook 4.4187 / 83.0. Every earlier 9.3-9.6 local reading of
      cloud checkpoints was a stale-tokenizer artifact.
- [x] P7.4 Pretrain resume dispatch: run 47095863324, 2026-12-03 11:25 UTC,
      2000 requested, planned 1708 total (300 new), lr 5e-4 explicit,
      VAL_EVERY=100. Loaded optimizer state from step 1408 and completed
      step 1708 in 57m; best val 4.4187 / ppl 83.0 at step 1708, published
      as `pretrain-checkpoint` / `model_best.bin`. Total pretrain wall
      ~4h21m.
- [x] P7.5 SFT: run 47248335256, 400 requested but the SFT scheduler
      planned 300 steps (716,193 SFT tokens), lr 5e-4, batch 64. Completed
      in 31m; final loss 0.0655, ema 0.0945. Local canonical val 6.2969 /
      ppl 542.88.
- [x] P7.6 DPO: run 47252850759, 120 steps, lr 2e-4, ref = pretrain step
      1708. Training 15 s; final loss 0.4202, delta 6.495, pair acc 1.00.
      Local canonical val 6.4784 / ppl 650.93.
- [x] P7.7 Eval: run 47253449852, DPO checkpoint, 4x256 on the runner:
      loss **6.5980** / ppl **733.62**; AVX1 and AVX2 kernels identical.
- [x] P7.8 Final gate: pretrain passes the < 6.0 bar (4.45); SFT and DPO
      do not (6.30 / 6.48 local, 6.60 runner). Decision: the val-selected
      **pretrain** checkpoint is the publish target; SFT/DPO are negative
      alignment experiments at this data scale.

## Current state and next steps

- Live state and exact commands: `docs/STATUS.md`.
- Measured tables: `docs/BENCHMARKS.md`, `corpus/PROGRESS.md`.
- [x] P7.9 Published: https://huggingface.co/michaelowusuntim6/uenr-ghana-base
      (model.bin = val-selected pretrain step 1708, canonical tokenizer
      md5 6e278b99..., vocab/merges, model card with the measured chain
      table). Verified locally at upload time: val 4.4531 / ppl 85.89,
      40-token greedy generation coherent. All Rebuild-v2 phases done.
- Next: add data/model scale (option 3) before another alignment attempt.
  Non-pretrain optimizer resume remains open.
