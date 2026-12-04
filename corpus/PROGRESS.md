# Ghana Corpus Build — Living Checklist

> This file is the step-by-step state of the corpus build. Update it after
> every completed step. Historical log through 2026-12-04. Source library:
> `~/Documents/GhanaTextbooks` (1,739 files). The build and the full cloud
> chain are complete; see `docs/STATUS.md` for the current state.

## Status legend
[ ] todo · [~] in progress · [x] done · [!] blocked/notes

## Steps

1. [x] Scaffold `corpus/` (tools/, state/, data/, samples/, docs pointer) + this checklist. Commit.
2. [x] Stage E — extraction: `pdftotext` over the English-selected PDF tree
       (Ghanaian-language/French/Arabic/Spanish folders dropped), 4-way
       parallel, `.done` markers per file, resumable. Commit.
3. [x] Stage C — `ghcorpus clean`: ligatures, hyphenation, headers/footers,
       page numbers, whitespace. Commit.
4. [x] Stage D — `ghcorpus dedup` + `ghcorpus chunk`: exact+near dup removal,
       paragraph-boundary chunking -> `data/ghana_pretrain.txt` (text_lines).
       Held-out eval split by document id. Commit.
5. [x] Stage Q — docx past-questions -> text (libreoffice headless, one-off);
       `ghcorpus sft` (jsonl_messages: BECE/WASSCE Q&A + schemes), `ghcorpus dpo`
       (MCQ distractor pairs), `ghcorpus grpo` (prompt-only), `ghcorpus convo`
       (multi-turn teaching dialogues + `<|tool_call|>` conversations).
       Commit.
6. [x] Stage M — `corpus/manifest.json` provenance + `corpus stats` report;
       commit samples (small) for review.
7. [x] Integration: `config/uenr.ghana.toml`, Makefile targets, menu items,
       docs/CORPUS.md + index/DATASETS/CHANGELOG/README updates. Commit.
8. [x] Tests: `tests/test_ghcorpus.c` + full `make check` green. Commit.
9. [x] End-to-end: `tok-train && prepare && train --steps 50` on the new
       corpus (loss decreasing); pipeline resume test. Commit.
10. [x] Cleanup caches, verify no tokens/blobs staged, push to GitHub,
       dispatch cloud pretrain with the ghana profile. Final report.

## Notes / decisions
- English-only build (user decision): drop Ghanaian Language, French, Arabic,
  Spanish, Dagaare/Dagbani/etc. materials. Past questions (BECE/WASSCE) are
  English — keep.
- "General/" folder (frameworks, approved-book catalogues): keep framework +
  guidance docs (English prose), drop catalogues (tables only).
- Corpus build is fully offline; only the final push + cloud dispatch use network.
- Sudo password provided by user (1) if package installs are ever needed.
- Cloud smoke dispatched early: run 46400432094 (validates runner path).

- Update 11:50 GMT: clean fixed two non-advancing-loop bugs (header/pageno skip);
  all 1379 files cleaned. chunk -> 111,549 chunks (121.6MB train / 5.9MB val,
  57,436 dups removed). qa -> 597 SFT / 576 DPO / 307 GRPO from 20 docx Q&A
  files. convo -> 5,000 dialogues (1,000 tool-call). WASSCE IS Q&A PDFs are
  image scans (no text) - already covered by pretrain extraction.

- 2026-11-30 13:1x — Full local pipeline verified on the rebuilt corpus:
  pretrain 40 steps (loss 7.39 -> 6.66), sft 15 (ema 6.21), dpo 10 (margin
  growing, acc 1.00), eval runs (ppl ~1047 on a 40-step model — expected for
  this scale). Crash-safe resume verified (SIGTERM at step 20 -> resume).
- SFT merged: ghana_sft.jsonl = qa (606) + convo (5000) = 5,606 lines, single
  config path so runner bootstrap stays simple.
- Workflow/dispatch are UENR_CONFIG-aware; ghana assets uploaded to
  dataset-ghana-* releases (pretrain/val/sft/dpo/grpo).
- 2026-11-30 14:0x — Pushed to GitHub (52c5da9, HEAD). Cloud pretrain
  dispatched on the ghana profile (run 46427762186, 1200 steps):
  build/diagnostic/dataset-restore/prepare all green, pretrain running on
  the runner; checkpoint publishes to the pretrain-checkpoint release on
  completion. Nothing further needs the laptop.
- 2026-12-01 16:5x — Full cloud chain ran on the ghana profile:
  pretrain 1200 steps (train loss 3.56), sft 300 (ema 0.03), dpo 300
  (final acc 0.00 — margin blow-up; retried 120 steps lr 2e-4: acc 1.00,
  loss 0.021), grpo 174 (reward 0.59->0.68), eval (grpo ckpt: ppl 49k).
  BUT held-out val degrades with pretrain length (40-step smoke: 6.15 /
  ppl 470 at 32k val tokens; 1200-step run: 10.2 / ppl 27k) — the tiny
  MoE overfits document-level patterns at peak lr 1.4e-3, and grpo
  (pol_loss ~8) damaged the LM further (76% 3-gram repeats, gibberish).
- Corrective run dispatched: pretrain 1200 steps at lr 5e-4 (run
  46697288378). Babysitter re-chains sft 400 / dpo 120 lr 2e-4 and skips
  grpo; sft/dpo/grpo checkpoints from the lr-1.4e-3 chain are NOT chat
  quality and should be superseded by the corrective chain.
- Dataset published: https://huggingface.co/datasets/michaelowusuntim6/ghana-education-corpus
- 2026-12-01 22:0x — FINAL cloud outcome. Fresh 1200-step pretrain at
  lr 5e-4 (run 46713235175): train loss ~4.0, held-out val 9.38 / ppl
  11.9k at 32k tokens (vs 10.2 for the lr-1.4e-3 run; 40-step smoke model
  stays best at 6.15 / ppl 470). Local SFT(13) on the fresh base still
  produces near-gibberish. CONCLUSION: corpus + pipeline are sound, but
  the 8.5M-param 24-expert MoE profile overfits document-level patterns
  under long training and cannot yet produce coherent English at this
  compute scale. Needed (not LR tweaks): weight decay/dropout, larger or
  denser model, more epochs of compute, or bigger val for stable signal.
  Best checkpoints on GitHub releases: pretrain-checkpoint (fresh, lr
  5e-4) > the old lr-1.4e-3 chain (sft/dpo superseded; grpo damaged the
  LM and must not be used). Dataset: huggingface.co/datasets/
  michaelowusuntim6/ghana-education-corpus. Babysitter task retired.
- 2026-12-02 01:0x — Shrunk-model run (6.28M: 8 experts, ffn 192, wd 0.2,
  run 46760956087) finished: train loss 4.32 (ema 4.24), held-out val
  9.31 / ppl 11.1k at 32k tokens, 60% 3-gram repeats. Essentially the same
  val as the 11.2M profile (9.38) despite half the params and doubled
  weight decay — and the 40-step sanity check had val 6.50 ~= train 6.54
  before the gap reopened with length. PATTERN: at every size tested the
  val diverges from train as steps accumulate (val 6.5@40 -> 9.3@1200),
  which points at content-level memorization of repeated instructional
  boilerplate surviving dedup, or a data-pipeline asymmetry — not plain
  capacity. Next options: (a) implement dropout in the forward pass,
  (b) near-duplicate (MinHash-style) removal across chunks instead of
  exact hash only, (c) many more steps on stronger compute to see if val
  comes back down, (d) accept the corpus experiment's ceiling on free
  runners. SFT/DPO/GRPO were NOT chained onto this base (bar: val<6.0).
  Best checkpoint on releases: pretrain-checkpoint (6.28M shrunk model).
  Dataset: huggingface.co/datasets/michaelowusuntim6/ghana-education-corpus.

- 2026-12-04 — FINAL chain on the near-duplicate-free v2 corpus (90,731
  train lines / 23,067,942 tokens; 3,488 val lines / 753,705 tokens; 5,606
  SFT; 585 DPO; canonical tokenizer 128,920 bytes, md5
  `6e278b99994810e0b413e492004147e7`):
  pretrain run 47043276461 (1,408 steps, 3h24m) + 47095863324 (300 resumed,
  57m = 1,708 total), train 4.6486 / ema 4.5842, in-run val **4.4187 / ppl
  83.0** at step 1708; canonical local **4.4531 / 85.89** (16x256).
  SFT run 47248335256 (300 of 400 planned steps, 31m), ema 0.0945, val
  **6.2969 / 542.88**. DPO run 47252850759 (120 steps, lr 2e-4, 15s), loss
  0.4202 / pair acc 1.00, val **6.4784 / 650.93**. Eval run 47253449852:
  DPO **6.5980 / 733.62** (4x256, AVX1 = AVX2).
  CHAIN_GO met at pretrain only; SFT/DPO overfit the small alignment sets.
  Publish the val-selected pretrain `model_best.bin` (step 1708); SFT/DPO
  are negative alignment results at this data scale.
