# Ghana Corpus Build — Living Checklist

> This file is the step-by-step state of the corpus build. Update it after
> every completed step. If a session is interrupted, resume from the first
> unchecked box. Source library: `~/Documents/GhanaTextbooks` (1,739 files).
> Deadline: laptop-dependent work must be pushed before 14:00 GMT today;
> cloud pretrain continues on GitHub runners afterwards.

## Status legend
[ ] todo · [~] in progress · [x] done · [!] blocked/notes

## Steps

1. [x] Scaffold `corpus/` (tools/, state/, data/, samples/, docs pointer) + this checklist. Commit.
2. [x] Stage E — extraction: `pdftotext` over the English-selected PDF tree
       (Ghanaian-language/French/Arabic/Spanish folders dropped), 4-way
       parallel, `.done` markers per file, resumable. Commit.
3. [ ] Stage C — `ghcorpus clean`: ligatures, hyphenation, headers/footers,
       page numbers, whitespace. Commit.
4. [ ] Stage D — `ghcorpus dedup` + `ghcorpus chunk`: exact+near dup removal,
       paragraph-boundary chunking -> `data/ghana_pretrain.txt` (text_lines).
       Held-out eval split by document id. Commit.
5. [ ] Stage Q — docx past-questions -> text (libreoffice headless, one-off);
       `ghcorpus sft` (jsonl_messages: BECE/WASSCE Q&A + schemes), `ghcorpus dpo`
       (MCQ distractor pairs), `ghcorpus grpo` (prompt-only), `ghcorpus convo`
       (multi-turn teaching dialogues + `<|tool_call|>` conversations).
       Commit.
6. [ ] Stage M — `corpus/manifest.json` provenance + `corpus stats` report;
       commit samples (small) for review.
7. [ ] Integration: `config/uenr.ghana.toml`, Makefile targets, menu items,
       docs/CORPUS.md + index/DATASETS/CHANGELOG/README updates. Commit.
8. [ ] Tests: `tests/test_ghcorpus.c` + full `make check` green. Commit.
9. [ ] End-to-end: `tok-train && prepare && train --steps 50` on the new
       corpus (loss decreasing); pipeline resume test. Commit.
10. [ ] Cleanup caches, verify no tokens/blobs staged, push to GitHub,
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
