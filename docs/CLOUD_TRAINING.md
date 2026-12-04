# Cloud training on GitHub Actions

## What runs

- Runner: `ubuntu-latest` (4 logical vCPUs over **2 physical cores**,
  2 SMT threads/core, 16 GB RAM). Observed hosts on 2026-11-18 were AMD
  EPYC 9V74 and 9V45 (Zen 4 class) with AVX2/FMA/AVX-512 and a shared 32 MiB
  L3. `thread_siblings_list` was `0-1` and `2-3`, i.e. CPUs 0/1 are SMT
  siblings of core 0 and 2/3 of core 1. The diagnostic job prints
  `lscpu -e` and the sibling lists on every run because the host model can
  change.
- Job timeouts: pretrain **600**, SFT **120**, DPO **45**, eval 45,
  prepare 120, build 30, diagnostic 20, summarize 10 (GitHub's per-job cap is
  360 minutes; pretrain is the only long job).
- Trigger: manual `workflow_dispatch` from the Actions UI.
- Build: plain `make -j$(nproc)`. Normal objects use `-march=ivybridge`
  (the laptop path); `src/**/*_avx2.c` objects use
  `-march=x86-64-v3 -mavx2 -mfma` and are selected only after a runtime
  AVX2+FMA check. This avoids `-march=native` (build and train jobs may land
  on different hosts) and keeps one binary usable on both the runner and the
  Ivy Bridge laptop.
- Training threads: `run.threads = 4` (main + 3 workers, CPUs 0–3). Four
  logical CPUs over two physical cores measured faster than two threads in
  both GEMM and 100-step pretrain. A 2-thread run on this topology must pin
  CPUs 0 and 2. `[run] simd = "auto"` selects AVX2+FMA on the runner.
- Pipeline: dataset bootstrap → `./uenr prepare --phase all` → the selected
  training phases, each loading the previous phase's stable checkpoint.
- Workflow: `.github/workflows/train.yml` on `master`.

## How to trigger

1. Open https://github.com/michaelowusuntim6/project_uenr/actions/workflows/train.yml
2. Click **Run workflow**, choose a `mode` (`smoke` first), branch `master`,
   `uenr_config` (default `config/uenr.toml`; use
   `config/uenr.ghana.toml` for the Ghana profile), per-phase step counts
   (default 2000/400/120), `batch_size` (default 64), `lr` (default 0.0005;
   DPO `lr_dpo` 0.0002) and whether to bootstrap datasets.
3. Or use the local orchestrator: `./uenr-menu` option **22. Cloud / GitHub
   trainer**, or `scripts/dispatch.sh <mode> [--steps N] [--watch]`. Both use
   the token from `github_token.txt` (or `gh auth`); see
   [GITHUB_ORCHESTRATION.md](GITHUB_ORCHESTRATION.md).
3. Watch the live log. Each phase publishes a stable `<phase>-checkpoint`
   release and a per-run `<phase>-checkpoint-run` artifact.

## Config for the cloud runner

| Key | Cloud value | Laptop default | Rationale |
|---|---:|---:|---|
| `run.threads` | 4 | 2 | use all four vCPUs on the runner |
| `run.pin_cpu0` | 0 | 0 | first distinct vCPU on the 4-vCPU runner |
| `run.pin_cpu1` | 1 | 2 | second distinct vCPU (laptop assumed physical 0/2) |
| `training.batch_size` | 64 | 16 | bench winner; 16,384 tokens/step at seq 256 |
| `training.grad_accum` | 1 | 2 | one micro-batch of 64; laptop 16/2 |
| `training.lr` | 0.0005 | 0.001 | run-47095863324 winner; the earlier sqrt-scaled 0.00141 overfit on the Ghana v2 corpus |
| `run.simd` | auto (AVX-512 on the runner) | auto (AVX1) | runtime dispatch |
| `prepare.max_bytes` | 2000000000 | 209715200 | covers the full ~1.92 GB TinyStories file |
| `schedule.target_loss` | 0.0 | 2.2 | CI runs exactly the requested steps |
| `schedule.plateau_window` | 100000 | 300 | no plateau stop before the step budget |

`training.block_checkpoint` remains `false` (16 GB is ample for the 8.45M
model) and `run.checkpoint_every` remains `500`. With `run.threads = 4`, the
two configured pins (0, 1) are respected and the extra workers are
auto-pinned to the next unused CPUs (2 and 3).

The laptop default is preserved as an inline `# laptop default:` comment on
each changed line in `config/uenr.toml`, so reverting is one edit per key.

## Dataset bootstrap and cache

`scripts/bootstrap_datasets.sh` is pure bash plus the C converter (no
Python). On the first run with `bootstrap_datasets=true` it downloads
TinyStories (~1.92 GB) and TinyStoriesInstruct-valid (~27 MB), converts the
phase files with `./uenr convert`, and uploads four stable release assets:

| Tag | Asset | Used by |
|---|---|---|
| `dataset-pretrain` | `tinystories_train.txt` | pretrain, eval |
| `dataset-sft` | `sft_tinystories.jsonl` | SFT |
| `dataset-dpo` | `prefs_tinystories.jsonl` | DPO |

Later runs download those assets directly (`gh release download`) instead of
re-fetching from HuggingFace. Set `bootstrap_datasets=false` to require the
cache and fail rather than download. The existing `tiny-stories-dataset`
release is untouched.

## Checkpoints and outputs

- Stable per-phase release tags: `pretrain-checkpoint`, `sft-checkpoint`,
  `dpo-checkpoint`. Each holds the latest `<phase>.bin`
  plus `tokenizer.bin` with `--clobber`.
- Per-run workflow artifacts: `<phase>-checkpoint-run` (final phase file only)
  and the run summary table.
- Periodic `checkpoints/step_*.bin` files are **not** uploaded; they stay on
  the ephemeral runner.
- Pretrain resumes from `pretrain-checkpoint` with optimizer state (`--resume`).
  Other phases load the dependency checkpoint as weights; cross-run
  *optimizer* resume is implemented only for pretrain.

## Verification

The full pipeline was smoke-tested on `cloud-optimization` on 2026-11-18:

| Run | Mode | Result | Wall time | Notes |
|---|---|---|---|---|
| [44305055510](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44305055510) | `smoke` | all 13 jobs green | 5m32s | cold dataset cache; pretrain 40 steps |
| [44306118735](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44306118735) | `smoke` | all 13 jobs green | 7m58s | dataset assets served from releases; pretrain loaded step 40 and resumed to 60 |
| [44340226213](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44340226213) | `bench` | green | 11m19s | earlier AVX1/AVX2 GEMM, pretrain, KV baseline |
| [44375533674](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44375533674) | `bench` | green | 43m | batch/LR sweep, AVX-512 columns, post-Part-C numbers; `bench-results` artifact |
| [44383949635](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44383949635) | `smoke` | 13/13 green | 7m19s | batch 64, AVX-512 auto, 7363 tok/s pretrain |
| [44569819828](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44569819828) | `smoke` | all jobs green | ~8m | linear pipeline, SFT packing, tokenizer in every checkpoint |
| [44571609522](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44571609522) | `bench` | green | ~45m | INT8 4793 vs Q4 4057 tok/s decode; AVX-512 7735 tok/s pretrain; batch-64 val 3.063 |
| [44590898840](https://github.com/michaelowusuntim6/project_uenr/actions/runs/44590898840) | `smoke` | all jobs green | ~8m | TOML-driven `uenr datasets` + bootstrap, eviction off |

Those runs predate the Ghana profile. The current Ghana chain
(`config/uenr.ghana.toml`: 4,021,056 / 547,648 active, 4 layers, C=128, 8
experts, vocab 16,384) ran through the linear workflow on 2026-12-03/04 at
batch 64, seq 256, lr 5e-4 (DPO 2e-4), threads 4:

| Run | Mode | Result | Wall time | Notes |
|---|---|---|---|---|
| [47043276461](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47043276461) | `pretrain` | success | 3h24m | steps 1-1408; first segment, val-selected hook added later |
| [47095863324](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47095863324) | `pretrain` | success | 57m | resumed at step 1409 with optimizer state; 1708/1708 planned; in-run best val **4.4187 / ppl 83.0** at step 1708; published as release `pretrain.bin` / HF `model.bin` |
| [47248335256](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47248335256) | `sft` | success | 31m | requested 400, planned 300 (corpus 716,193 SFT tokens); final ema **0.0945**; local canonical val 6.2969 / 542.88 |
| [47252850759](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47252850759) | `dpo` | success | 3m | 120 steps, lr 2e-4; final loss 0.4202, pair acc 1.00; local canonical val 6.4784 / 650.93; training 15s |
| [47253449852](https://github.com/michaelowusuntim6/project_uenr/actions/runs/47253449852) | `eval` | success | ~2m | DPO **6.5980 / ppl 733.62** on 4x256; AVX1 and AVX2 identical |

SFT and DPO overfit: canonical local eval gives pretrain 4.4531 / 85.89,
SFT 6.2969 / 542.88, DPO 6.4784 / 650.93 (16x256), so the val-selected
pretrain checkpoint is the publishable model. The DPO run only needs 15s of
training because each preference pair is a short sequence, unlike the
16,384-token pretrain steps.

Local validation on the same tree: `make test` pass (every binary),
`make smoke` pass, `make check-isa` clean with the AVX1 objects AVX2/FMA-free
and the AVX2 objects FMA-bearing.

## Known gaps (follow-up work)

1. **Non-pretrain optimizer resume:** SFT/DPO load the previous phase
   checkpoint as weights, but their optimizer step counters are not resumed.
   Pretrain `--resume` restores optimizer state.
2. **SFT/DPO generalization:** both improve their own objective but raise
   held-out LM loss from 4.45 to 6.30/6.48 at this data scale. The published
   base model is the pretrain checkpoint (run `model_best.bin`, published as
   release `pretrain.bin` / HF `model.bin`), not the DPO checkpoint.
3. **HF model repo:** the dataset and the val-selected pretrain model are
   published ([uenr-ghana-base](https://huggingface.co/michaelowusuntim6/uenr-ghana-base);
   release `pretrain-checkpoint` / `pretrain.bin` = HF `model.bin`).
   `scripts/infer_published.sh` fetches and runs it locally.

## What this workflow does NOT do

- Does not touch `/home/mike/UENR/uenr` (laptop project).
- Does not pull large artifacts back to the laptop (slow link).
- Does not require any repository secrets (uses built-in `GITHUB_TOKEN`).

## Dataset recommendations by phase

The workflow reads its dataset recipes from `config/uenr.toml`
(`[datasets.*]`: `paths`, `release_tag`, `release_asset`, `url`,
`derive_from`, `convert_*`, `limit`, `bootstrap`). `prepare-all` calls
`scripts/bootstrap_datasets.sh`, which asks the built binary (`uenr datasets`)
for those recipes. To change a dataset, edit the TOML and dispatch; no
workflow edit is needed, including a browser-triggered run. See
[DATASETS.md](DATASETS.md) for every format and example. The workflow never
runs Python and never reads parquet: parquet-only sources are converted once
offline and published as release assets.

| Phase | Default in this repo | Alternatives | HF URL | Approx. size | On-disk format |
|---|---|---|---|---|---|
| Pretrain | `roneneldan/TinyStories` | `SimpleStories/SimpleStories` (2M English + 2M Japanese; reported better sample efficiency at small scale) | https://huggingface.co/datasets/roneneldan/TinyStories | ~1.92 GB | plain UTF-8 text, one story per line (`text_lines`) |
| SFT | `roneneldan/TinyStoriesInstruct` validation split (`TinyStories-Instruct-valid.txt`) | `joey00072/TinyStories-SFT`; `HydraLM/TinyStoriesInstruct-standardized`; `maomao88/TinyStoriesInstruct-Formatted` | https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct | ~27 MB (valid); ~2.66 GB full train | prompt/completion JSONL, converted from the text blocks |
| DPO | synthetic domain pairs derived from the SFT set (chosen story vs word-reversed rejected story) | `HuggingFaceH4/ultrafeedback_binarized` (canonical, parquet; convert offline) | https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized | ~50k pairs JSONL (a few tens of MB) | prompt/chosen/rejected JSONL |
| Eval | held-out pretrain split | held-out SFT/DPO slice | derived from pretrain | data-dependent | `UDAT` uint16 `val.bin` |

Justification: TinyStories and its instruct variant match the 8.45M model's
vocabulary and scale; the DPO defaults are derived from that same domain
instead of out-of-domain Reddit summaries, and avoid parquet readers in CI.
The alternatives remain available through the offline conversion script.

## Workflow modes

| Mode | Jobs that run | Default steps | Measured/scaled wall time | Outputs |
|---|---|---|---|---|
| `pipeline` | pretrain → sft → dpo → eval, strictly sequential | 2000/400/120 | ~5 h + prepare (4.0M C=128 ghana model; measured segments 4h21m + 31m + 15s + 2m) | three checkpoints |
| `pretrain` | restore → prepare → build → pretrain | 2000 (32.8M tokens) | 1708 planned = **4h21m total**: 1408 steps (3h24m, run 47043276461) + 300 resumed (57m, run 47095863324); ~1.5k tok/s late, 24 GFLOP/s | `pretrain-checkpoint` (val-selected `model_best.bin`) |
| `sft` | prepare → sft (loads cached pretrain) | 400 | requested 400, planned 300; 31m wall (run 47248335256) | `sft-checkpoint` |
| `dpo` | prepare → dpo (loads cached sft, pretrain ref) | 120 | 15s training, 3m job (run 47252850759) | `dpo-checkpoint` |
| `eval` | prepare → eval (loads DPO/SFT/pretrain) | n/a | ~2 min, 4x256 (run 47253449852) | run summary only |
| `smoke` | pipeline at tiny step counts | 10–20 each | verified 7m19s (cached data, batch 64) | all checkpoints |
| `bench` | build, diagnostic, prepare, GEMM/KV/AVX-512, batch/LR sweep, 100-step A/B | n/a | verified 43 min (run 44375533674) | run summary + `bench-results` artifact |

Only stable per-phase release tags are created.  Per-run history is kept as
workflow artifacts named `<phase>-checkpoint-run`.
