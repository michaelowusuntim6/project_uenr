# UENR — a dependency-free tiny MoE LLM for a 2012 laptop CPU

UENR trains and runs a **tiny sparse mixture-of-experts transformer from
scratch in plain C** on an Intel i5-3210M (Ivy Bridge, 2 cores / 4 threads,
AVX1, **no FMA, no AVX2**, ~2.2 GHz sustained). No PyTorch, no BLAS, no Python
at runtime, no third-party libraries. Every formula, kernel, optimizer,
tokenizer, trainer, and sampler is handwritten in this tree.

The published model is the Ghana Education Corpus checkpoint:

- **Model:** [michaelowusuntim6/uenr-ghana-base](https://huggingface.co/michaelowusuntim6/uenr-ghana-base)
  (`model.bin`; release `pretrain-checkpoint/pretrain.bin`, step 1708)
- **Tokenizer:** canonical 16,384-vocab byte-level BPE, md5
  `6e278b99994810e0b413e492004147e7`
- **Shape:** **4,021,056 total / 547,648 active** parameters per token;
  4 layers, C=128, 4 query heads, 1 KV head (MQA), 8 experts top-1 plus a
  128-wide shared expert
- **Measured:** canonical 16x256 held-out val **4.4531 / ppl 85.89**;
  single-sequence greedy generation **537.7–692.8 tok/s**; canonical eval
  **1,654 tok/s** on the target laptop

The repository also keeps the earlier TinyStories profile
(`config/uenr.toml`, 8,451,456 total / 1,275,264 active) as the default local
demo. Its architecture is documented in `docs/ARCHITECTURE.md`; it is **not**
the published model.

## Current status (2026-12-04)

The Ghana Education Corpus profile is trained **end-to-end on the cloud
runner** (GitHub Actions, 4 logical CPUs). Corpus: **23,067,942 train + 753,705
held-out val tokens** (near-duplicate-free v2), **5,606 SFT samples** and
**585 DPO pairs**.

| Phase | Run | Steps | Final train loss | Held-out val (canonical tokenizer, 16x256) |
|---|---|---|---|---|
| Pretrain | [47043276461](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47043276461) + [47095863324](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47095863324) | 1708 | 4.6486, ema 4.5842 | **4.4531 / ppl 85.89** (in-run hook 4.4187 / 83.0 at step 1708) |
| SFT | [47248335256](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47248335256) | 300 | 0.0655, ema 0.0945 | 6.2969 / 542.88 |
| DPO | [47252850759](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47252850759) | 120 | 0.4202, pair acc 1.00 | 6.4784 / 650.93 |
| Eval | [47253449852](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47253449852) | n/a | n/a | DPO **6.5980 / 733.62** (runner, 4x256) |

The val-selected pretrain checkpoint (run artifact `model_best.bin`, published
as release `pretrain.bin` and HF `model.bin`, step 1708) is the best model by
held-out loss. SFT and DPO drive training loss to ~0.07/0.42 and DPO
pair accuracy to 100%, but **held-out val rises from 4.45 to 6.30/6.48**, so
neither is published as the base model at this data scale. All numbers above
use the canonical 16,384-vocab tokenizer (128,920 bytes, md5
`6e278b99994810e0b413e492004147e7`); earlier local evals of cloud checkpoints
with the stale v1 tokenizer were cross-tokenizer artifacts and are not
generalization evidence. Details: [docs/STATUS.md](docs/STATUS.md),
[docs/CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md), [corpus/PROGRESS.md](corpus/PROGRESS.md).

## Run the published model

The val-selected pretrain checkpoint is live at
[michaelowusuntim6/uenr-ghana-base](https://huggingface.co/michaelowusuntim6/uenr-ghana-base)
and in the `pretrain-checkpoint` release.  The helper fetches `model.bin`,
the canonical tokenizer and the tokenizer text files into
`artifacts/published/`, verifies tokenizer md5
`6e278b99994810e0b413e492004147e7`, and generates a matching config there
— the repository's own `artifacts/` and checkpoints are not overwritten:

```bash
scripts/infer_published.sh --prompt "Photosynthesis is the process by which" --tokens 40 --greedy
scripts/infer_published.sh --chat
scripts/infer_published.sh --eval --batches 16 --seq 256   # needs data/val.bin
```

The first run downloads ~16.5 MB; later runs reuse the cache (`--offline`
forbids network access, `--force` re-fetches).  `make infer-published` and
`make eval-published` wrap the same commands.  The generated config can also
be used directly:

```bash
./uenr --config artifacts/published/uenr.published.toml \
  infer --model artifacts/published/model.bin \
  --prompt "Photosynthesis is the process by which" --tokens 40 --greedy
```

Expected canonical eval at 16x256: **4.4531 / ppl 85.89**.  Prompt/chat and
batch inference need only the four model-repo files; `--eval` additionally
needs `data/val.bin` from a prior `uenr prepare`.

## Measured published model

These are the actual offline results from the published HF `model.bin`
(16,242,384 bytes, md5 `700797100488abbd5cfb393d0126327c`, step 1708) on the
target laptop. Nothing was retrained.

### Validation

```bash
scripts/infer_published.sh --offline --eval --batches 16 --seq 256
```

| Metric | Value |
|---|---:|
| Held-out val loss | **4.453126** |
| Perplexity | **85.89** |
| Eval window | 16,384 tokens (16 x 256) |
| Eval speed | **1,654 tok/s** |
| Checkpoint step | 1,708 |
| Tokenizer round-trip | ok: 1,048,576 bytes -> 204,108 tokens, 5.14 bytes/token |

### Generation

Greedy, 40 requested tokens, single sequence.  Generated text is verbatim
(wrapped for display); the `->` marks the prompt/output boundary and is not
model output:

```text
Photosynthesis is the process by which
-> er is a specific type of business. The following are the most important in
  the government. This is to be used for the following activities of the
  following questions: 1. What are the main types of

The water cycle begins when
-> er is the same as a other parts of the body. The main types of energy is the
  most important in the environment. It is a specific example of the same time,
  and the body is not

In Ghana, cocoa is grown mainly in
-> , the following are the most important in the environment. The government is
  to be used for the same time, and the main types of production. It is the most
  common in the country's health

Matter is anything that has
-> er. The following are the most important in the following: 1. 2. 3. 4. 5. 6. 7. 6
  [EOS at 28 tokens]
```

| Test | Generated | Speed |
|---|---:|---:|
| Photosynthesis, greedy | 40 | 667.7 tok/s |
| Water cycle, greedy | 40 | 692.8 tok/s |
| Cocoa, greedy | 40 | 680.3 tok/s |
| Cocoa repeat, greedy | 40 | 551.3 tok/s |
| Rocks, greedy | 40 | 604.5 tok/s |
| Sentence, greedy | 40 | 537.7 tok/s |
| Matter, greedy | 28 (EOS) | 564.2 tok/s |
| Photosynthesis, greedy | 128 requested, 103 (EOS) | 589.6 tok/s |
| Batch, 4 prompts x 40 | 160 | 433.0 tok/s |
| Batch, 1 prompt x 40 | 40 | 648.4 tok/s |
| Canonical eval | 16,384 | **1,654 tok/s** |

Batch mode is throughput-oriented, not a deterministic reference: the same
cocoa prompt matched the single-sequence greedy output for about 25 tokens and
then diverged.  The cause was not isolated.  The arithmetic prompt in a
4-prompt batch produced a URL fragment (`tps://www.youtube.com/...`).

The model produces plausible textbook-shaped fragments, not reliable answers.
That is expected for a 4M-parameter base LM; SFT/DPO overfit their small
alignment sets and are not published.

## Quickstart

Place the training corpus at `data/tinystories_train.txt` (one story per
line). The shipped config reads a 200 MiB slice for `prepare`
(`prepare.max_bytes = 209715200`), so the 1.8 GB file stays out of git and
out of memory. Tokenizer training separately samples 8 MiB
(`tokenizer.train_bytes = 8388608`).

```bash
make -j2
./uenr tok-train
./uenr prepare
./uenr train --steps 100
./uenr train --resume          # after a shutdown/interrupt
./uenr infer --prompt "Once upon a time"
scripts/infer_published.sh --chat   # published Ghana model (downloads once)
```

Or use the numbered launcher (everything returns to the menu after Enter):

```bash
./uenr-menu
```

The shipped `config/uenr.toml` carries the cloud-runner overrides. For the
laptop one-flag revert use
`./uenr --config config/uenr.laptop.toml train --steps N`
(batch 16 / accum 2 / 2 threads / pins 0,2).

For a new machine, `python3 install.py --global` installs any missing build
and GitHub CLI dependencies (already-present tools are skipped).

Full pipeline (all are real, tested commands):

```bash
./uenr config                     # resolved config + parameter counts
./uenr tok-train                  # train byte-level BPE on the corpus
./uenr prepare                    # tokenize data, build SFT + preference files
./uenr train --steps N            # pretrain
./uenr sft   --steps N            # assistant-only supervised finetune
./uenr dpo   --steps N            # direct preference optimization
./uenr infer --prompt "..."       # generation (greedy/top-k/top-p)
./uenr infer --chat               # interactive chat
./uenr bench --size 256           # GEMM throughput vs measured roof
scripts/train_pipeline.sh --short  # pretrain -> sft -> dpo -> eval
make test                         # full test suite
make check                        # build + tests + benches + ISA verification
make smoke                        # end-to-end pipeline in a temp directory
```

> The consolidated `master` config carries the GitHub-runner overrides
> documented below. Laptop defaults (batch 16, two threads, pins 0/2) are
> preserved in `config/uenr.laptop.toml` and as inline `# laptop default:`
> comments.

## Cloud training (GitHub Actions)

Training and evaluation run on GitHub Actions through
`.github/workflows/train.yml`. Choose a mode (`pipeline`, `smoke`, `bench`,
`pretrain`, `sft`, `dpo`, `eval`) and optional step/batch/LR
overrides from the Actions UI or the interactive launcher. `pipeline` runs
the phases strictly in order, each loading the previous checkpoint. The workflow prepares phase-specific datasets, caches
them as release assets, loads the previous phase checkpoint, and publishes a
stable per-phase checkpoint.

The build keeps the Ivy Bridge/AVX1 laptop path and runtime-selects AVX2+FMA
or AVX-512 on the runner. The 8.45M default profile measured about **7.4k
tokens/s** on the hosted 4-vCPU runner (batch 64); the current Ghana 4.0M
C=128 chain measured **~1.5k tok/s** at its late resume on the same runner. See
[docs/CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md) for modes, caches and measured
wall times, and [docs/ARCH_OPTIMIZATION.md](docs/ARCH_OPTIMIZATION.md) for
kernel and benchmark details.

### Cloud orchestration

Set a token once (stored in gitignored `github_token.txt`, mode 0600):

```bash
python3 install.py --global          # install missing gh/gcc/make/git/curl
scripts/github_auth.sh setup         # hidden prompt; validates the token
```

Then use the menu item **22. Cloud / GitHub**, or the scripts:

```bash
scripts/dispatch.sh pipeline
scripts/dispatch.sh smoke
scripts/dispatch.sh bench --watch
scripts/watch_run.sh                # monitor latest run (Ctrl+C stops)
scripts/dispatch.sh --list
scripts/cleanup_releases.sh --checkpoints --dry-run
```

The menu groups authentication, token setup, a plain-text live monitor
(Ctrl+C stops; 10 s polls), pipeline/smoke/bench dispatch, and release cleanup. See
[docs/GITHUB_ORCHESTRATION.md](docs/GITHUB_ORCHESTRATION.md).

## Engine overview

UENR is a dependency-free C implementation of the sparse MoE decoder
documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): RMSNorm/QK-norm,
p-RoPE, MQA with cross-layer KV sharing, hybrid sliding/global windows, SwiGLU
experts with top-1 routing plus a shared expert, four-norm residuals, softcaps,
and byte-level BPE. The supported pipeline is **pretrain -> SFT -> DPO -> eval**;
SFT uses assistant-only next-token labels and DPO loads a frozen reference. KV
supports FP32/FP16/INT8/Q4 with optional eviction, and inference supports
greedy/temperature/top-k/top-p/min-p, repetition/no-repeat-ngram penalties,
constrained tool-call JSON, speculative decoding, batched prompt files, and
interactive chat. Full layouts, formulas and derivations live in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/FORMULAS.md](docs/FORMULAS.md) and [docs/DETAILED.md](docs/DETAILED.md).

## Configuration

Everything lives in **`config/uenr.toml`** — model shape, MoE, tokenizer ids,
training (including `swiglu_clamp`), schedule, alignment, inference (INT8 KV
by default, eviction off), the per-phase dataset recipes and fetch sources,
and paths. Dataset changes are TOML-only; the
workflow reads them through `uenr datasets` and
[`docs/DATASETS.md`](docs/DATASETS.md). There are no
hardcoded hyperparameters in the C sources. `docs/CONFIG.md` documents every
field and the exact supported syntax; unknown keys are errors, not silent
defaults.

## Repository layout

```
config/uenr.toml     single source of truth
include/uenr/        public headers
src/core/            arena, math, config, rng, io, thread
src/ops/             gemm, norm, rope, attention, swiglu, softmax_ce, optim
src/model/           parameter layout, forward/backward, checkpoints
src/data/            tokenizer, dataset
src/train/           schedule, pretrain/SFT, DPO
src/infer/           generation and chat
src/main.c           CLI
src/menu.c           numbered interactive launcher
tests/ bench/ docs/
```

The corpus, tokenizer artifact, prepared binaries, and checkpoints are generated
and git-ignored.

## Documentation

`docs/README.md` is the index. Highlights:

- [docs/RELEASE.md](docs/RELEASE.md) — v0.1.0 release documentation, validation results and limitations.
- [CHANGELOG.md](CHANGELOG.md) — release history; v0.1.0 is the first public release.
- [docs/DATASETS.md](docs/DATASETS.md) — per-phase formats, examples, and the TOML-driven fetch recipe.
- [docs/DETAILED.md](docs/DETAILED.md) — the complete guide (start here).
- [docs/CHECK_LIST.md](docs/CHECK_LIST.md) — items 1–58 with measured xN and commits.
- [docs/CHECK_LIST02.md](docs/CHECK_LIST02.md) — second optimization plan + addendum.
- [docs/TODO.md](docs/TODO.md) — living build checklist.
- [docs/AUDIT.md](docs/AUDIT.md) — measured hardware audit and the plan.
- [docs/FORMULAS.md](docs/FORMULAS.md) — every formula and derivation.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — layouts and data flow.
- [docs/TOKENIZER.md](docs/TOKENIZER.md) — BPE and tool-call template.
- [docs/TRAINING.md](docs/TRAINING.md) — all training modes.
- [docs/MOE.md](docs/MOE.md) — routing and gradients.
- [docs/BUILD.md](docs/BUILD.md) — build/test/benchmark details.
- [docs/ARCH_OPTIMIZATION.md](docs/ARCH_OPTIMIZATION.md) — runner topology, AVX2+FMA dispatch, measured speedups.
- [docs/CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md) — cloud modes, datasets and caches.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — measurement protocol and results.
- [docs/STATUS.md](docs/STATUS.md) — verified commands and handoff state.
- [docs/ROADMAP.md](docs/ROADMAP.md) — what is done and what is next.

## Honest limitations

- The published model is a **base** LM: held-out val **4.4531 / 85.89**.
  Raw generations are textbook-style fragments and are not reliable for
  question answering. SFT/DPO were trained but overfit the tiny alignment
  sets, so the pretrain checkpoint is the published model.
- The model is English-only and bounded by its 23M-token corpus. It is not a
  complete Basic 1--SHS 3 curriculum and can repeat or hallucinate.
- The tokenizer sanitizer does UTF-8 validation, line normalization and a
  small NFC-lite Latin composition table, not full NFC/NFKC; generated byte
  output may be invalid UTF-8.
- The laptop default trains a 200 MiB TinyStories slice, not the full 1.8 GB,
  by design (`prepare.max_bytes`); the Ghana config is the one behind the
  published model.

## Ghana Education Corpus (English-only, 1.7k textbook-derived documents)

A second training profile built from NaCCA/WAEC Ghanaian school materials:
**23,067,942 train + 753,705 val tokens** (near-duplicate-free v2, 102.0 MB +
3.9 MB), **5,606 SFT samples** (606 exam Q&A + 5,000 dialogues, 1,000 with
tool calls) and **585 DPO pairs**. Published at
https://huggingface.co/datasets/michaelowusuntim6/ghana-education-corpus;
see [docs/CORPUS.md](docs/CORPUS.md) for design and provenance.

```sh
make corpus-build          # build corpus/tools + tests (make test includes them)
bash corpus/pipeline.sh    # resumable extract -> clean -> chunk -> qa -> convo
./uenr --config config/uenr.ghana.toml tok-train
./uenr --config config/uenr.ghana.toml prepare --phase all
./uenr --config config/uenr.ghana.toml train --steps 2000   # ~4h21m on the runner
./uenr --config config/uenr.ghana.toml train --resume
```

The menu (item 22, "Ghana corpus") drives the same commands. Cloud runs pick
the profile with `scripts/dispatch.sh pretrain -f uenr_config=config/uenr.ghana.toml`.

## License / provenance

UENR is distributed under the **Apache License, Version 2.0**
(SPDX-License-Identifier: `Apache-2.0`). The complete license text is in the
root [`LICENSE`](LICENSE) file.

```
SPDX-License-Identifier: Apache-2.0
```

The project is original C code. Its architecture and training ideas were
informed by `karpathy/llm.c` (MIT-licensed; framework-free C trainer
structure) and the Apache-2.0-licensed MiniMind project (RMSNorm/RoPE/GQA/
SwiGLU model family), audited in `docs/AUDIT.md`. No source code from either
repository is copied, linked, or vendored; the implementations in this tree
were written for UENR. Both reference licenses are permissive and compatible
with Apache-2.0. Because no third-party source or required NOTICE is included,
no separate NOTICE file is distributed.
