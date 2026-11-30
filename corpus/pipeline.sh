#!/bin/bash
# Ghana corpus end-to-end pipeline. Every stage is resumable: stages whose
# marker file exists are skipped, so re-running after a reboot or interrupt
# continues exactly where the build stopped. No network is required.
#
#   make corpus-run          (or: bash corpus/pipeline.sh)
#
# Environment knobs:
#   GHANA_LIB   source library   (default ~/Documents/GhanaTextbooks)
#   JOBS        pdftotext parallelism (default 4)
#   SKIP_EXTRACT=1  start after extraction (when the raw tree is already there)
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"      # corpus/
REPO="$(dirname "$ROOT")"
cd "$REPO"
STATE="$ROOT/state"
DATA="$ROOT/data"
mkdir -p "$STATE" "$DATA"

log() { printf '[corpus] %s\n' "$*"; }

stage_done() { [ -f "$STATE/$1.done" ]; }
mark() { date +%s > "$STATE/$1.done"; }

# 1. extraction (English-only PDF -> raw text)
if [ "${SKIP_EXTRACT:-0}" = "1" ] && [ -d "$DATA/raw" ]; then
  log "skip extraction (SKIP_EXTRACT=1)"
elif ! stage_done extract; then
  log "stage E: extracting PDFs from ${GHANA_LIB:-$HOME/Documents/GhanaTextbooks}"
  bash "$ROOT/tools/extract.sh" && mark extract
else
  log "stage E already done"
fi

# 2. cleaning (parallel, per-file markers inside clean_all.sh)
if ! stage_done clean; then
  log "stage C: cleaning"
  bash "$ROOT/tools/clean_all.sh" && mark clean
else
  log "stage C already done"
fi

# 3. chunk + dedup -> text_lines
if ! stage_done chunk; then
  log "stage D: chunk + dedup -> text_lines"
  "$ROOT/tools/ghcorpus" chunk "$DATA/clean" "$DATA/ghana_pretrain.txt" "$DATA/ghana_val.txt" && mark chunk
else
  log "stage D already done"
fi

# 4. QA datasets from past questions (docx must be converted once)
if [ ! -d "$DATA/qa_docx" ] || [ -z "$(ls "$DATA/qa_docx" 2>/dev/null)" ]; then
  log "stage Q0: converting past-question docx to text (libreoffice headless)"
  bash "$ROOT/tools/convert_docx.sh" || log "docx conversion had failures; continuing"
fi
if ! stage_done qa; then
  log "stage Q: building SFT/DPO/GRPO from past questions"
  "$ROOT/tools/ghcorpus" qa "$DATA/qa_docx" "$DATA/ghana_qa_sft.jsonl" \
      "$DATA/ghana_dpo.jsonl" "$DATA/ghana_grpo.jsonl" && mark qa
else
  log "stage Q already done"
fi

# 5. teaching dialogues + tool-call conversations
if ! stage_done convo; then
  log "stage V: generating teaching dialogues + tool-call conversations"
  "$ROOT/tools/ghcorpus" convo "$DATA/ghana_convo.jsonl" 3000 && mark convo
else
  log "stage V already done"
fi

# combined SFT file (single path keeps the runner bootstrap contract simple)
cat "$DATA/ghana_qa_sft.jsonl" "$DATA/ghana_convo.jsonl" > "$DATA/ghana_sft.jsonl.streamtmp" \
  && mv "$DATA/ghana_sft.jsonl.streamtmp" "$DATA/ghana_sft.jsonl"

# 6. provenance manifest
log "stage M: manifest"
python3 "$ROOT/tools/manifest.py" || log "manifest skipped (python3 unavailable)"

# 7. report
"$ROOT/tools/ghcorpus" stats "$DATA/ghana_pretrain.txt" "$DATA/ghana_val.txt" \
    "$DATA/ghana_sft.jsonl" "$DATA/ghana_dpo.jsonl" "$DATA/ghana_grpo.jsonl" \
    "$DATA/ghana_convo.jsonl" 2>/dev/null | sed 's/^/[corpus] /'

log "pipeline complete. Next:"
log "  ./uenr --config config/uenr.ghana.toml tok-train"
log "  ./uenr --config config/uenr.ghana.toml prepare --phase all"
log "  ./uenr --config config/uenr.ghana.toml train --steps N"
