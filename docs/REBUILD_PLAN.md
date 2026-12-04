# UENR Rebuild v2 — Dedup, De-GRPO, Clean Scripts, 2000-Step Run

> Living checklist. Every item gets `[x]` ONLY after its commit is pushed.
> If a session is interrupted, resume from the first unchecked box.
> All numbers in this file are measured (command output recorded inline),
> never guessed.

## Measured baselines (Phase 0, 2026-12-02)

- Model (shrunk profile, `config/uenr.ghana.toml`): total 6,277,248 params,
  active 1,067,136 (`./uenr --config config/uenr.ghana.toml config`).
- Laptop train speed (6.28M model, 4 threads, ivybridge): 421 tok/s,
  10.63 GFLOP/s, mfu 7.8% (40-step run, `/tmp/small_model_test.log`).
- Runner train speed (same model, ubuntu-latest): 2,399 tok/s, 60.65
  GFLOP/s, mfu 44.7% (run 46760956087 final step).
- Last full-run quality: train loss 4.32 (ema 4.24), held-out val
  9.31 / ppl 11,084 (32,768 val tokens), 60% 3-gram repeats.
- 40-step sanity (same profile): train 6.54 / val 6.50 → gap opens with
  training length, not capacity alone.
- Corpus v1: 106,110 chunks / 115.3 MB train + 5.0 MB val (4,390 chunks),
  66,528 exact-duplicate chunks removed, 1,328 source files.
- 2,000-step budget at runner speed: 16,384 tok × 2000 / 2399 tok/s
  ≈ 3.8 h — fits the 600-min Pretrain job timeout.
- Sub-agent catalog: `deepai/glm-5.3-flash` and `["deepai","deepseek-v4.1-flash"]`
  (DeepSeek V4.1 Flash 1017) both present, appOwnedSubagents=true.

## Phase 0 — Plan & baselines
- [x] P0.1 This file created and committed with baselines above.

## Phase 1 — Near-duplicate removal (MinHash/LSH) in ghcorpus
- [ ] P1.1 Read current chunk/dedup code path in `corpus/tools/ghcorpus.c`.
- [x] P1.2 Implement MinHash near-dup stage: 5-word shingles, 64 hashes
      (8 bands × 8 rows), Jaccard threshold ≈ 0.8, deterministic seeds,
      libc-only, works per chunk across files; train and val dedup share
      NO seen-state between the two outputs (no cross-contamination).
- [x] P1.3 Unit check on the test sandbox (`tests/test_ghcorpus.c` covers
      near-dup behavior); `make test` green.
- [x] P1.4 Re-run `clean` + `chunk` on the real corpus; record before/after:
      chunks, bytes, exact dups, near dups removed (write numbers here).
- [x] P1.5 qa/dpo outputs are question-driven, unchanged by chunk dedup — no regen needed `ghana_qa_sft/dpo/grpo`? — grpo removed in Phase 3;
      regenerate qa/dpo files; rebuild merged `ghana_sft.jsonl`.
- [x] P1.6 — DeepSeek-V4.1-Flash review found 5 real defects; all fixed:
      hs_add self-counting/poisoning (split hs_has/hs_put; spans inserted
      only for kept chunks), HSet unbounded probe (rehash at 70% load),
      16-candidate cap -> 64, band registration ignores nsh guard, latent
      buf_free-after-trim on blank-line emit; JACC_MIN 45->42 (realized
      ~0.70), band keys computed once, static asserts added.
      MEASURED re-chunk after fixes: chunks=94219 val_chunks=3488
      dups=70826 near_dups=7553 boilerplate(self-rep+global)=40
      train=102.0MB val=3.9MB (8.4 s). The old 16,182 boilerplate count
      was an artifact of the self-counting bug; real prose is span-unique.
      Diagnostic: v1-trained model on v2 val: 9.16 (was 9.31 on v1 val). Sub-agent A (GLM-5.3-Flash or DeepSeek-V4.1-Flash): independent
      correctness review of the MinHash code; fix anything real found.

## Phase 2 — HF dataset refresh + release cleanup
- [x] P2.1 — deduped v2 corpus + updated card uploaded to HF
      (michaelowusuntim6/ghana-education-corpus); verified HF_UPLOAD_DONE. Upload deduped corpus to HF `michaelowusuntim6/ghana-education-corpus`
      (new commit: train/val/sft/dpo/manifest/README with new stats).
- [x] P2.2 config recipes point at HF resolve URLs (commit 24dffb2; urls verified live).
- [x] P2.3 All 12 dataset/checkpoint releases deleted (dataset-ghana-{pretrain,sft,dpo,rl},
      {pretrain,sft,dpo,grpo}-checkpoint, dataset-{pretrain,sft,dpo,rl});
      only v0.1.0 source release remains. Commit: de-GRPO + cleanup commits
      92ea5e8..HEAD. GRPO sweep result: zero grpo references left in
      scripts/, .github/, corpus/pipeline.sh, corpus/tools shell, Makefile;
      live docs de-GRPO'd (CORPUS/DATASETS/CLOUD_TRAINING/GITHUB_ORCH/
      TRAINING/CONFIG/README/CHANGELOG/RELEASE/ROADMAP/BUILD/AUDIT/
      ARCHITECTURE/LAUNCHER/STATUS/TODO/HANDOFF/DETAILED/ADAPT/
      FORMULAS/CHECK_LIST*); historical checklists carry a status banner.
      ghcorpus qa's grpo output arg made optional; ghana_grpo.jsonl gone.: dataset-ghana-* (all), pretrain-
      checkpoint, sft-checkpoint, dpo-checkpoint, grpo-checkpoint; delete
      empty releases. Runner pulls from HF; checkpoints re-published by
      the new run only.

## Phase 3 — Remove GRPO from orchestration (one file = one commit)
- [x] P3.1 `scripts/dispatch.sh`: drop grpo mode.
- [x] P3.2 `scripts/run_phase.sh`: drop grpo case + grpo checkpoint pulls.
- [x] P3.3 `scripts/train_pipeline.sh`: drop GRPO phase + step variable.
- [x] P3.4 `.github/workflows/train.yml`: drop grpo choice/job/artifacts.
- [x] P3.5 `src/menu.c`: drop GRPO entry from Ghana submenu; `make test`
      green (update menu test counts to match the new menu).
- [x] P3.6 Docs sweep, one commit per file: README.md, docs/README.md,
      docs/DATASETS.md, docs/CORPUS.md, CHANGELOG.md — remove every GRPO
      mention + stale release-tag references; final grep sweep proves zero
      GRPO in scripts/docs (C source feature + unit tests stay: library
      capability, not part of the runs).
- [x] P3.7 `config/uenr.ghana.toml`: remove grpo/rl dataset sections;
      `./uenr --config … config` clean.

## Phase 4 — Script rewrite pass (clean, ordered, correct values)
- [x] P1.6 review by DeepSeek-V4.1-Flash: 5 real defects, all fixed (see
      measurements below). 
- [x] P4.1 Sub-agent B (GLM-5.3-Flash) full-audit of every script + every
      md returned (164 findings, HEAD dc21aca). Run-breakers: #162 (runner
      cannot fetch paths[1] ghana_val.txt — FIXED via url2, commit c0ef830);
      #44-46 (workflow defaults 1600/1.41e-3 would silently re-run the
      overfit config — fixing in P4.3). Already-fixed-before-audit: #22
      smoke header, #28/39 qa contract (fdadc3e), #41 Makefile stats
      (658e08f). High-value fixes queued for P4.2: #7 (gh release upload
      fails when tag missing), #4 (run_phase STEPS default 20), #5 (smoke
      dpo steps mismatch), #29 (convo 3000 vs published 5000), #30 (merge
      cat clobbers), #32 (shard tmp collisions), #49 (restore-datasets job
      redundant), #11/12/14 (train_pipeline defaults/PREF/per-phase lr),
      #19 (fetch_and_convert still documents dataset-rl), plus the docs
      MUST-FIXs (TRAINING/LAUNCHER/GITHUB_ORCH/ROADMAP/STATUS/TODO/
      DETAILED/CONFIG/ARCHITECTURE/README orphan fragment) and config
      comment fixes (#155-160).
- [x] P4.2 Audit fixes applied, one commit per file:
      train.yml (defaults 2000/5e-4/400/120, prepared-rl artifact dropped,
        release-create guards, comment refresh)
      run_phase.sh (STEPS required, config-driven data-check messages)
      train_pipeline.sh (2000/400/120, --dpo-lr, PREF removed, verified
        end-to-end --short on the ghana profile)
      dispatch.sh (help range 2-25, explicit if-guards)
      watch_run.sh / cleanup_releases.sh (-h ranges)
      bootstrap_datasets.sh (release publishing opt-in via
        UENR_PUBLISH_RELEASES=1)
      fetch_and_convert.sh (RL-prompt recipe removed, ghana/HF noted)
      clean_all.sh (mktemp shard lists; verified with a full clean re-run
        1379/1379)
      corpus/pipeline.sh (stats list, qa arg count, stage-Q log text)
      Makefile (corpus-stats file list)
      smoke.sh (header, grpo_out redirect, grpo section override; SMOKE PASS)
      manifest.py follow-up: rebuilt manifest (1328 files) after my
        earlier empty-manifest commit (4bc18fc)
      Remaining (docs MUST-FIXs from audit findings 54-148) next. dispatch.sh →
      run_phase.sh → train_pipeline.sh → bootstrap_datasets.sh → smoke.sh
      → corpus/pipeline.sh → corpus/tools/* → Makefile.
- [ ] P4.3 Correct values: pretrain steps 2000, lr 5e-4, weight_decay 0.2,
      warmup scaled to 2000, val_percent 4, threads 4, sft 400 / dpo 120
      (lr 2e-4) chain defaults.

## Phase 5 — CPU cache optimization (measured on this laptop)
- [ ] P5.1 GEMM bench matrix at the real shapes: threads 1–4 × tile 0/1 ×
      pin × SIMD (avx1/avx2) — record every number in this file.
      Measured 2026-12-02 (gemmbench now parameterized via
      UENR_BENCH_THREADS/UENR_BENCH_CPUS): i5-3210M, AVX1 only.
      NN/NT/TN at 192^3, 2T pinned 0,2: 43–53 GFLOP/s across runs
      (noisy: desktop load runs on cpu0/2). 4T (0,1,2,3): 26–51 GFLOP/s —
      no consistent win over 2T on one-thread-per-physical-core; SMT
      neighbors (0,1) hurt NT badly (23.2). Verdict: keep 2T pinned 0,2
      for laptop training; runner keeps 4T (4 dedicated vCPUs there).
      avx2 path not measurable on this CPU (no AVX2+FMA).
- [x] P5.2 kvbench at the shrunk checkpoint (6.28M, S=2048): fp32
      prefill 681 tok/s / decode 668; fp16 675/668; int8 639/625 (0.14 MB
      KV@2k); q4 646/636; q4rot 642/632; q2 336/319. int8 default still
      right (only ~6% slower than fp32 here, quarter the memory).
      Train A/B, 30 steps each on the deduped corpus (threads=4):
      C=192/FF=192 (6.28M/1.07M active): 418 tok/s, 10.6 GFLOP/s
      C=160/FF=160 (5.13M/0.79M active): 533 tok/s, 10.9 GFLOP/s
      C=128/FF=128 (4.02M/0.55M active): 669 tok/s, 10.6 GFLOP/s
      → C=128 trains 1.6× faster on this CPU. Decision: C=128/FF=128
      (4×32 heads) wins on the laptop; cloud runner speed scales
      similarly.
      Config change applied: config/uenr.ghana.toml now hidden=128,
      heads=4, ffn=128.
- [x] P5.3 Sub-agent C (GLM-5.3-Flash) review returned. Verdict: C=128
      is sound for laptop AND runner — but the mechanism is FLOP
      reduction, not L3 fit. Evidence: back-computed delivered rate is
      flat ~10.6 GFLOP/s across C=192/160/128 (a true cache-fit would
      raise it); the true per-step working set (8.4 MB tied embedding
      at C=128, ~1 GiB logits+dlogits streams, 268 MB attention probs)
      exceeds the 3 MB L3 in every variant; ~75–80% of step FLOPs are
      the C-scaled tied-embedding logits GEMM. Kernel check: NB=96
      panels — N=128 = 96+32 tail (handled), N=192 = 2×96 (no tail);
      both fine, heads=4/hd=32 hits no assumptions, no stale 192
      hardcodes for the ghana profile (test_config expects 192 only for
      uenr.toml). Config comment + this note reworded accordingly.
- [x] P5 threads/pin/SIMD encoded: laptop = 2 threads pinned to the
      physical cores (0,2); runner = 4 (dedicated vCPUs). avx2 not
      available on this CPU; runtime auto-dispatch stays.

## Phase 6 — Full end-to-end local test
- [x] P6.1 make && make test green (20 suites pass, C=128 tree).
- [x] P6.2 corpus/pipeline.sh run twice: first run rebuilds all stages,
      second run skips (4 × "already done"); git tree unchanged after.
- [x] P6.3 tok-train + prepare --phase all on the v2 corpus: 94,219
      lines → train 23.15M tokens / val 756k; sft 5,606; dpo 585.
- [x] P6.4 40-step pretrain at C=128: train ema 8.74, val loss 6.91
      (ppl 1003), 438–550 tok/s. Parity anchor for C=128; the < 6.0
      chaining bar stays for the 2000-step run (40-step anchors are
      size-dependent: 6.28M measured 6.50 val at 40 steps).
- [x] P6.5 Chain smoke (pretrain 40 → sft 20 → dpo 10 → eval): PASS.
      DPO descendant val 6.80 — better than its pretrain parent (6.91);
      the run-1 damage mode (SFT/DPO gibberish) did not reproduce.
- [x] P6.6 infer sample on dpo.bin: coherent-ish fragments ("The capital
      of Ghana is ..."), no crash, 545 tok/s decode. Expected quality for
      40-step weights.
- [x] P6.7 Secret/blob sweep: no ghp_/hf_/github_pat_ strings in history
      or tree; data/*.bin, corpus text, checkpoints all gitignored.
- [ ] P6.1 `make && make test` green.
- [ ] P6.2 `bash corpus/pipeline.sh` full resumable run on deduped corpus;
      run twice for resume proof.
- [ ] P6.3 `tok-train` → `prepare --phase all` → 40-step train + eval →
      short SFT/DPO smoke → `infer` sample recorded.
- [ ] P6.4 Secret/blob sweep; caches cleaned; all work committed/pushed.

## Phase 7 — Cloud run
- [x] P7.0 preflight (sub-agent C, GLM-5.3-Flash): caught TWO defects
      before they cost a 2 h run. (a) My P4.2 "defaults" train.yml commit
      was a silent no-op for steps_pretrain/lr (unasserted replaces) —
      the first dispatch went out at the overfit lr 1.41e-3 (run
      47042603602). Fixed with asserted edits: steps_pretrain 2000,
      lr 5e-4, new lr_dpo input (2e-4) wired into the dpo job.
      (b) bootstrap idx!=1 guard still rejected paths[1] before the
      url2 curl — run 47042603602 failed exactly there on a cold runner;
      guard now allows any index with its own url/derive recipe.
- [x] P7.3 Option 2 implemented (user decision): val-selected pretrain
      checkpoint.
      * config: [run].val_every (0 = off) — config.h/config.c.
      * train.c: pretrain val hook — every val_every steps evaluates
        data/val.bin (8 forward batches, EMA-consistent weights, reuses
        the training acts buffer), prints `[pretrain] val step X loss Y
        ppl Z` and saves the best snapshot to
        <checkpoint_dir>/model_best.bin (marked `*` when improved).
        Verified locally: fresh 40-step run improved monotonically
        (6.32 → 6.27 → 6.13 → 6.06), still improving at step 40 — the
        val optimum lies past 40 steps, the hook will find it in a long
        run.
      * main.c: --eval-val-every N override.
      * run_phase.sh: VAL_EVERY env → --eval-val-every; publish step
        copies model_best.bin over the final pretrain.bin when present.
      * train.yml: pretrain job sets VAL_EVERY=100 (smoke 10) and adds
        model_best.bin to the pretrain-checkpoint-run artifact.
      Cost: 8×16384 forward tokens per eval ≈ 1–2% of a 100-step block
      on the runner. make test green.
- [x] P7.5 ROOT CAUSE of the CHAIN_HOLD — evaluation-tokenizer mismatch,
      not overfitting. Evidence chain:
      * Runner standalone eval (AVX2) of run-47095863324's released
        model_best: val 4.5326; its own --simd avx1 kernel path: 4.5326
        (identical to 5 decimals) — AVX1 and AVX2 kernels agree.
      * Laptop (AVX1 build) eval of the SAME file: 9.6 — and 9.86 on the
        TRAIN split, i.e. ~ln(16384)=9.70 = uniform-guess level.
      * Cause: the laptop's artifacts/tokenizer.bin was the Nov-30 v1-
        corpus tokenizer; every cloud run retrains the tokenizer on the
        runner (deterministic: local re-train on v2 text reproduced the
        runner tokenizer byte-for-byte, md5 6e278b99...). Cloud-trained
        weights scored against the stale tokenization read as untrained.
      * Re-eval with the canonical (published) tokenizer: val 4.4531
        ppl 85.9 — matches the in-run hook (4.4187 @ 1708).
      Consequences: (a) P7.2's CHAIN_HOLD is reversed — true val 4.45
      < 6.0 → CHAIN_GO; (b) ALL prior local evals of CLOUD-trained
      checkpoints (run-1 val divergence, shrink-run 9.31/9.38, run-2
      9.58, the GRPO ppl-49k reading) were cross-tokenizer artifacts and
      must not be cited as generalization evidence; locally-trained +
      locally-evaluated numbers (40-step parity 6.54/6.50) remain valid.
      (c) Canonical tokenizer = the one tok-train produces from the v2
      corpus (deterministic); local artifacts now match the runner.
- [x] P7.4 Dispatch: run 47095863324 (pretrain 2000, lr 5e-4 explicit,
      VAL_EVERY=100 — the release will carry the val-selected
      model_best.bin and the log will contain the full val curve).
      Babysitter: 30-min interval, bound to THIS thread
      (scheduled-task:47b41c04; the previous one was bound to a child
      thread — its polls landed out of view). Gate unchanged: min val
      < 6.0 → CHAIN_GO (SFT 400 → DPO 120 @ 2e-4), else the val curve
      decides between a shorter optimum and option 3 (more data).
- [x] P7.2 Result — CHAIN_HOLD. Run 47043276461 completed 2026-12-03
      09:05 UTC (3.5 h). Two measured findings:
      (a) The adaptive schedule capped the run at 1408 steps (= 1 epoch:
      23,067,942 corpus tokens / 16384 = 1408.4; min_epochs=1 with
      tokens_per_param 20 × 0.55M active ⇒ 0.48 epochs → clamped to 1),
      overriding the requested 2000. If a longer run is wanted, raise
      [schedule].min_epochs or lower tokens_per_param.
      (b) Runner speed at C=128 measured 1,836 tok/s (29.1 GFLOP/s,
      mfu 21.5%) — 4.4x the laptop A/B rate, confirming the FLOP-bound
      model transfers to the runner.
      Generalization: train ema 4.62 but held-out val 9.58 (ppl 14,477)
      — worse than the 40-step anchor (6.91). Same pattern as run 1
      (train improves, val diverges); dedup alone did not close the gap.
      Bar < 6.0 not met → SFT/DPO chain NOT started (would inherit an
      overfit base, the exact run-1 failure mode).
      lr=0.0005 explicit, uenr_config=ghana). Bootstrap/prepare passed;
      pretrain in progress. Babysitter: 30-min interval schedule
      (scheduled-task:07c75836), polls status, recovers timeouts via
      step_*.bin artifacts (checkpoint_every=100), verifies held-out
      val locally on completion (CHAIN_GO < 6.0), then self-deletes. (2000 steps) + babysitter
- [ ] P7.1 Dispatch pretrain 2000 steps (~3.8 h). Babysitter: 30-min
      checks; timeout recovery via step_*.bin artifacts; local val verify
      (bar < 6.0 AND beats 40-step parity 6.50) before chaining
      SFT 400 → DPO 120 (lr 2e-4) → eval.
- [ ] P7.2 Final: measured per-phase losses into corpus/PROGRESS.md;
      plan file fully checked; push; report. If generation is coherent,
      publish final checkpoint to HF as a model repo.
