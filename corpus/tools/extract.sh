#!/bin/bash
# Stage E: PDF -> raw text extraction for the Ghana corpus.
# Resumable: a per-file .done marker in corpus/state/raw skips re-extraction.
# All corpus stages are idempotent; re-running after a reboot continues.
set -u
LIB="${GHANA_LIB:-$HOME/Documents/GhanaTextbooks}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # corpus/
REPO="$(dirname "$ROOT")"                          # project root
RAW="$ROOT/data/raw"
STATE="$ROOT/state/raw"
JOBS="${JOBS:-4}"
LOG="$ROOT/state/extract.log"

mkdir -p "$RAW" "$STATE"
touch "$LOG"

# English-only selection: skip subject folders for other languages.
skip_re='(/Ghanaian Language|/French|/Arabic|/Spanish|/Fante|/Ewe|/(Akuapem|Asante) Twi|/Ga/|/Dangme|/Dagaare|/Dagbani|/Gonja|/Gurene|/Kasem|/Mfantse|/Nzema)'

extract_one() {
  local pdf="$1"
  local rel="${pdf#"$LIB"/}"
  local out="$RAW/${rel%.pdf}.txt"
  local marker="$STATE/${rel}.done"
  [ -f "$marker" ] && return 0
  # output already extracted by an earlier interrupted run counts as done
  if [ -s "$out" ]; then mkdir -p "$(dirname "$marker")"; touch "$marker"; return 0; fi
  mkdir -p "$(dirname "$out")"
  if pdftotext -q "$pdf" "$out" 2>>"$LOG"; then
    # drop empty outputs (scanned-only pages) but still mark processed
    if [ ! -s "$out" ]; then rm -f "$out"; echo "EMPTY $rel" >>"$LOG"; fi
    touch "$marker"
  else
    echo "FAIL $rel" >>"$LOG"
  fi
}
export -f extract_one
export RAW STATE LIB LOG

count_total=$(find "$LIB" -name '*.pdf' | grep -Ev "$skip_re" | wc -l)
echo "$(date) extract: start ($count_total candidate PDFs, JOBS=$JOBS)" >>"$LOG"

find "$LIB" -name '*.pdf' | grep -Ev "$skip_re" | \
  xargs -P "$JOBS" -I{} bash -c 'extract_one "$@"' _ {}

done_count=$(find "$STATE" -name '*.done' | wc -l)
echo "$(date) extract: done markers=$done_count / candidates=$count_total" >>"$LOG"
echo "extracted: $done_count / $count_total"
