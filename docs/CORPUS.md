# Ghana Education Corpus (`corpus/`)

The UENR project ships with a generic TinyStories recipe. This document
describes the **Ghana Education Corpus**: an English-only training corpus
built from official Ghana Ministry of Education / NaCCA publications and
freely distributed BECE/WASSCE past questions, plus purpose-built teaching
dialogues. The build lives in `corpus/` and is fully resumable.

## Why this corpus

UENR's mission is a tiny assistant trained from scratch on CPU. TinyStories
teaches fluent baby-English; the Ghana corpus instead teaches:

- curriculum knowledge (all subjects, KG -> SHS3, from the official
  learner/teacher resource packs published on `nacca.gov.gh` and
  `curriculumresources.edu.gh`),
- exam-style question answering (BECE past objectives **with answer keys**),
- examiner-calibrated preference data (correct option vs real distractor),
- interactive teaching behaviour: multi-turn explanation dialogues, and
- tool use: `<|tool_call|>` conversations (calculator, dictionary, timetable)
  matching the atomic special-token markup in `docs/TOKENIZER.md`.

## Folder layout

```
corpus/
  PROGRESS.md          living build checklist and decisions (start here)
  pipeline.sh          one resumable entry point for every stage
  manifest.json        provenance: one record per kept file (source, license)
  samples/             small committed samples for review
  tools/
    extract.sh         stage E: pdftotext over the English-only library
    clean_all.sh       stage C driver: 4-way parallel cleaning with markers
    ghcorpus.c         libc-only builder binary (clean/chunk/qa/convo/stats)
    convert_docx.sh    one-off docx -> text conversion for past questions
    manifest.py        builds manifest.json from the scrape index
  state/               per-stage and per-file markers + logs (gitignored)
  data/                generated corpus files (gitignored)
```

## Build stages (all idempotent, marker files, no network)

| Stage | Command | Marker | Output |
|---|---|---|---|
| E extract | `corpus/tools/extract.sh` | `state/extract.done` | `data/raw/**.txt` |
| C clean | `corpus/tools/clean_all.sh` | `state/clean.done` | `data/clean/**.txt` |
| D chunk | `ghcorpus chunk` | `state/chunk.done` | `data/ghana_pretrain.txt`, `data/ghana_val.txt` |
| Q qa | `ghcorpus qa` | `state/qa.done` | `data/ghana_{sft,dpo}.jsonl` |
| V convo | `ghcorpus convo` | `state/convo.done` | `data/ghana_convo.jsonl` |
| M manifest | `tools/manifest.py` | - | `corpus/manifest.json` |

Run everything with `make corpus-run` (or menu item 23 -> 1). A reboot or
interrupt at any point loses nothing: every stage checks markers first and
re-running skips completed work. Extraction additionally keeps a per-PDF
`.done` marker so a kill mid-extraction resumes exactly where it stopped.

### English-only selection

The source library contains Ghanaian-language, French, Arabic and Spanish
materials. `extract.sh` skips those subject folders by name; `ghcorpus clean`
additionally scores every file on English stopword ratio and removes files
below the threshold. Decisions are recorded in `corpus/PROGRESS.md`.

### Cleaning rules (`ghcorpus clean`)

- page headers/footers: lines repeated on >=10% of a document's pages
  (first/last two nonblank lines per page) are dropped;
- page-number-only lines (arabic or roman) are dropped;
- ligatures and curly quotes are normalized to plain ASCII;
- hyphen-at-line-end inside words is re-joined;
- whitespace runs collapse; blank-line runs collapse to one paragraph break.

### Chunking + dedup (`ghcorpus chunk`)

Paragraph groups of 300-1400 chars become one `text_lines` line (UENR's
pretrain loader adds BOS/EOS per line). Duplicate detection hashes the
normalized chunk plus a 120-byte prefix key, so repeated exercises across
years are removed. Validation is held out by **whole document** (hash of the
relative path mod 20) rather than by byte offset, so the same lesson never
appears in both train and val.

### QA parser (`ghcorpus qa`)

BECE objective sections are detected by their `BECE <year>- <SUBJECT>-
OBJECTIVE...` headers; stems, `A-D` options and numbered answer keys
(`12. B. ovulation`) are parsed into:

- SFT `jsonl_messages` (user = stem + options, assistant = correct letter+text),
- DPO `jsonl_prompt_chosen_rejected` (rejected = a real examiner distractor).

Sections whose files were mislabeled by the source (e.g. an "English" file
containing Integrated Science) are classified by their own section headers.

### Teaching dialogues + tool calls (`ghcorpus convo`)

Deterministic templates produce multi-turn explanations anchored on real
curriculum topics (photosynthesis, fractions, essay structure, ...) and
three grounded tools: `calculator(expression)` (pairs with the `[rl]
reward_verify` arithmetic reward), `dictionary(word)` and `timetable(day)`.
Assistant turns embed `<|tool_call|>{...}<|end|>` exactly as the tokenizer
expects; tool results use the `tool` role. All dialogue is simple
Ghana-English written for JHS/SHS students.

## Using the corpus

```bash
make corpus-run                                        # build/resume
./uenr --config config/uenr.ghana.toml tok-train       # BPE 16k on 16MiB sample
./uenr --config config/uenr.ghana.toml prepare --phase all
./uenr --config config/uenr.ghana.toml train --steps N
./uenr --config config/uenr.ghana.toml sft  --steps N --load checkpoints/model.bin
./uenr --config config/uenr.ghana.toml dpo  --steps N --load checkpoints/sft.bin
./uenr --config config/uenr.ghana.toml eval --load checkpoints/dpo.bin
```

The interactive menu exposes all of this under item 22 ("Ghana corpus").

## Current measurements (v2 build, 2026-12-02)

- source library: 1,739 files; 1,328 kept in `manifest.json`; 1,379 English
  PDFs extracted to 193.4 MB raw text; 1 corrupt PDF skipped;
- after cleaning + dedup (v2, near-duplicate-free): **90,731 train lines
  (102.0 MB) = 23,067,942 tokens** and **3,488 val lines (3.9 MB) =
  753,705 tokens** (23,821,647 total); removed 70,826 exact + 7,553
  MinHash-verified near duplicates + 40 span-overlap chunks;
- SFT: **5,606 samples** (3.7 MB) = 606 exam Q&A + 5,000 dialogues
  (1,000 tool-call);
- DPO: **585 examiner-distractor pairs** (0.1 MB);
- tokenizer: 16,384-vocab byte-level BPE, 128,920-byte artifact, md5
  `6e278b99994810e0b413e492004147e7`. The build is deterministic: training
  the tokenizer locally on the v2 text reproduces the runner artifact
  byte-for-byte, so local and cloud evals use the same tokenization.

## Chain outcome (2026-12-04)

The v2 corpus trained end-to-end on the cloud runner: pretrain 1,708 steps
(runs 47043276461 + 47095863324), SFT 300 steps (47248335256), DPO 120 steps
(47252850759), eval (47253449852). Held-out val with the canonical tokenizer:
**pretrain 4.4531 / ppl 85.89, SFT 6.2969 / 542.88, DPO 6.4784 / 650.93**
(local 16x256); the runner DPO eval at 4x256 is 6.5980 / 733.62. The corpus
trains a good base LM; the small alignment sets overfit, so the pretrain
checkpoint is the published model (release `pretrain.bin` = HF `model.bin`). Full tables:
`docs/STATUS.md` and `docs/BENCHMARKS.md`.

## Provenance and licensing

Every kept file is listed in `corpus/manifest.json` with its source URL and
license note. Curricula, learner/teacher packs are Ministry of Education /
NaCCA (Ghana) publications distributed freely by the government. Past
questions are WAEC examination papers redistributed as free study copies by
Ghanaian education sites; WAEC copyright is acknowledged — these are used
here for study/training, not for resale. The teaching dialogues in
`ghcorpus convo` are original template text written for UENR.
