# UENR Documentation Index

**Start with [DETAILED.md](DETAILED.md)** — one long, ordered, deduplicated
guide covering the project state, architecture, KV/long-context engineering,
the linear training pipeline, checkpointing, inference/serving, configuration,
measurements, build/operation, limitations, and future work. The files below
are focused references for deeper dives.

- [RELEASE.md](RELEASE.md) — v0.1.0 release documentation, verification and limitations.
- [REBUILD_PLAN.md](REBUILD_PLAN.md) — the v2 rebuild/optimization record, now a final phase-by-phase summary.
- [ARCH_OPTIMIZATION.md](ARCH_OPTIMIZATION.md) — verified runner topology, AVX2+FMA dispatch, measured speedups.
- [ADAPT.md](ADAPT.md) — DeepSeek V3/R1/V4/V4.1 adaptation study and CPU projections.
- [CHECK_LIST03.md](CHECK_LIST03.md) — active simplification/adaptation checklist.
- [GITHUB_ORCHESTRATION.md](GITHUB_ORCHESTRATION.md) — token setup, cloud menu, dispatch/cleanup scripts, install.py.
- [CLOUD_TRAINING.md](CLOUD_TRAINING.md) — GitHub Actions runner, config overrides, and open gaps.
- [../CHANGELOG.md](../CHANGELOG.md) — release history (v0.1.0 is the first public release).
- [DETAILED.md](DETAILED.md) — the complete guide; read this first.
- [AUDIT.md](AUDIT.md) — the two reference repos, the measured CPU audit,
  ceilings, and the original project plan.
- [ARCHITECTURE.md](ARCHITECTURE.md) — modules, parameter/activation layouts,
  forward/backward, GEMM, threading, checkpoints.
- [FORMULAS.md](FORMULAS.md) — derivations for every custom formula.
- [CONFIG.md](CONFIG.md) — every TOML field.
- [TOKENIZER.md](TOKENIZER.md) — byte-level BPE, sanitizer, chat/tool template.
- [DATASETS.md](DATASETS.md) — per-phase formats, examples and the TOML-driven fetch recipe.
- [CORPUS.md](CORPUS.md) — the Ghana Education Corpus: resumable build in corpus/, provenance, formats.
- [TRAINING.md](TRAINING.md) — pretrain, SFT, DPO (linear pipeline),
  retired methods, memory modes, logging, resume.
- [MOE.md](MOE.md) — routing, dispatch, auxiliary loss, gradients.
- [INFERENCE.md](INFERENCE.md) — generation, sampling, chat, KV cache, serving,
  draft speculation.
- [BUILD.md](BUILD.md) — build/test/benchmark instructions and measured numbers.
- [BENCHMARKS.md](BENCHMARKS.md) — methodology, current measurements, and
  rejected optimization experiments.
- [LAUNCHER.md](LAUNCHER.md) — the numbered interactive menu.
- [ROADMAP.md](ROADMAP.md) — completed work and next steps.
- [STATUS.md](STATUS.md) — verified state, exact commands, and handoff notes.
- [CHECK_LIST.md](CHECK_LIST.md) — items 1–58 with measured xN and commits.
- [CHECK_LIST02.md](CHECK_LIST02.md) — the second optimization plan and the
  productionization addendum with measured xN.
- [TODO.md](TODO.md) — the living implementation checklist.
- [DOCUMENT.md](DOCUMENT.md) — the original architecture/optimization brief.

The root Markdown files are `README.md` (quickstart) and `CHANGELOG.md`
(release history); everything else lives in `docs/` or `corpus/`.
