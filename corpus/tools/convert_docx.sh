#!/bin/bash
# One-off converter: past-question .docx -> plain text for the QA parser.
# Uses libreoffice headless; Draw-based docx (vector Q&A sheets) go through
# PDF first. Idempotent: existing outputs are skipped.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"    # corpus/
LIB="${GHANA_LIB:-$HOME/Documents/GhanaTextbooks}"
OUT="$ROOT/data/qa_docx"
TMP="$(mktemp -d)"
mkdir -p "$OUT"
trap 'rm -rf "$TMP"' EXIT

find "$LIB/JHS Past Questions (BECE)" "$LIB/SHS Past Questions (WASSCE)" \
     -name '*.docx' 2>/dev/null | while IFS= read -r f; do
  b=$(basename "$f" .docx)
  out="$OUT/$(echo "$b" | tr ' /' '__').txt"
  [ -s "$out" ] && continue
  cp "$f" "$TMP/conv.docx"
  if timeout 120 libreoffice --headless --convert-to txt:Text --outdir "$TMP" "$TMP/conv.docx" >/dev/null 2>&1 \
     && [ -s "$TMP/conv.txt" ]; then
    cp "$TMP/conv.txt" "$out"; echo "OK  $b"
  else
    rm -f "$TMP/conv.txt"
    if timeout 120 libreoffice --headless --convert-to pdf --outdir "$TMP" "$TMP/conv.docx" >/dev/null 2>&1 \
       && [ -s "$TMP/conv.pdf" ]; then
      pdftotext -q "$TMP/conv.pdf" "$out" && [ -s "$out" ] && { echo "OK2 $b"; } || { rm -f "$out"; echo "FAIL $b"; }
      rm -f "$TMP/conv.pdf"
    else
      echo "FAIL $b"
    fi
  fi
  rm -f "$TMP/conv.txt" "$TMP/conv.docx"
done
echo "converted: $(ls "$OUT" 2>/dev/null | wc -l) files in $OUT"
