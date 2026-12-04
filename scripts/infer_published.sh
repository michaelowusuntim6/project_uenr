#!/usr/bin/env bash
# Run the published Ghana Education Corpus checkpoint in the local inference
# engine.  The first invocation downloads the four model-repo files
# (model.bin, tokenizer.bin, vocab.txt, merges.txt) from HuggingFace into
# artifacts/published/, verifies the canonical tokenizer md5, and writes a
# generated config there so the repository's own artifacts/ directory is never
# overwritten.  Later invocations reuse the cache (add --offline to forbid
# network access entirely).
#
# Usage:
#   scripts/infer_published.sh --chat
#   scripts/infer_published.sh --prompt "Photosynthesis is the process by which" --tokens 40 --greedy
#   scripts/infer_published.sh --batch prompts.txt --tokens 64 --greedy
#   scripts/infer_published.sh --eval --batches 16 --seq 256
#
# Options: --dir DIR (cache, default artifacts/published), --offline,
#          --force (re-download everything), -h/--help.
#
# --eval needs data/val.bin from a prior `uenr prepare` (the model itself only
# needs the four repository files, so prompt/chat/batch work on a fresh clone).
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN="$ROOT/uenr"
REPO="michaelowusuntim6/uenr-ghana-base"
BASE_URL="https://huggingface.co/$REPO/resolve/main"
TOKENIZER_MD5="6e278b99994810e0b413e492004147e7"
MODEL_BYTES=16242384
START_DIR=$(pwd)

MODE=chat
PROMPT=""
BATCH=""
TOKENS=""
GREEDY=0
BATCHES=16
SEQ=256
CACHE_DIR="$ROOT/artifacts/published"
OFFLINE=0
FORCE=0

usage() {
    awk 'BEGIN { p = 0 }
         p && !/^#/ { exit }
         /^# Usage:/ { p = 1 }
         p { sub(/^# ?/, ""); print }' "$0"
}

die() {
    printf 'uenr: %s\n' "$*" >&2
    exit 1
}

while [ $# -gt 0 ]; do
    case "$1" in
        --chat) MODE=chat ;;
        --prompt)
            [ $# -ge 2 ] || die "--prompt needs a value"
            MODE=prompt; PROMPT=$2; shift ;;
        --batch)
            [ $# -ge 2 ] || die "--batch needs a file"
            MODE=batch; BATCH=$2; shift ;;
        --eval) MODE=eval ;;
        --tokens)
            [ $# -ge 2 ] || die "--tokens needs a value"
            TOKENS=$2; shift ;;
        --batches)
            [ $# -ge 2 ] || die "--batches needs a value"
            BATCHES=$2; shift ;;
        --seq)
            [ $# -ge 2 ] || die "--seq needs a value"
            SEQ=$2; shift ;;
        --dir)
            [ $# -ge 2 ] || die "--dir needs a value"
            CACHE_DIR=$2; shift ;;
        --greedy) GREEDY=1 ;;
        --offline) OFFLINE=1 ;;
        --force) FORCE=1 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument '$1' (try --help)" ;;
    esac
    shift
done

case "$TOKENS" in "") ;; ''|*[!0-9]*) die "--tokens must be a positive integer" ;;
                     *) [ "$TOKENS" -gt 0 ] || die "--tokens must be positive" ;; esac
case "$BATCHES" in ''|*[!0-9]*) die "--batches must be a positive integer" ;;
                     *) [ "$BATCHES" -gt 0 ] || die "--batches must be positive" ;; esac
case "$SEQ" in ''|*[!0-9]*) die "--seq must be a positive integer" ;;
                *) [ "$SEQ" -gt 0 ] || die "--seq must be positive" ;; esac
[ "$FORCE" -eq 0 ] || [ "$OFFLINE" -eq 0 ] || die "--force cannot be combined with --offline"

case "$CACHE_DIR" in
    /*) ;;
    *) CACHE_DIR="$START_DIR/$CACHE_DIR" ;;
esac
mkdir -p "$CACHE_DIR"
CACHE_DIR=$(CDPATH= cd -- "$CACHE_DIR" && pwd)

if [ ! -x "$BIN" ]; then
    command -v make >/dev/null 2>&1 || die "$BIN is missing and make is unavailable; build with 'make -j2' first"
    echo "uenr: building $BIN" >&2
    (cd "$ROOT" && make -j2)
fi
cleanup() { rm -f "$CACHE_DIR"/*.part; }
trap cleanup EXIT INT TERM

fetch() {
    name=$1
    dst="$CACHE_DIR/$name"
    if [ -s "$dst" ] && [ "$FORCE" -eq 0 ]; then
        return 0
    fi
    [ "$OFFLINE" -eq 0 ] || die "$name is not cached in $CACHE_DIR (drop --offline)"
    command -v curl >/dev/null 2>&1 || die "curl is required to fetch the published model"
    echo "uenr: fetching $name from $REPO" >&2
    tmp="$dst.part"
    rm -f "$tmp"
    curl -fsSL --retry 5 --retry-delay 2 --connect-timeout 20 \
         -o "$tmp" "$BASE_URL/$name"
    mv "$tmp" "$dst"
}

fetch model.bin
fetch tokenizer.bin
fetch vocab.txt
fetch merges.txt

MODEL="$CACHE_DIR/model.bin"
TOKENIZER="$CACHE_DIR/tokenizer.bin"

if command -v md5sum >/dev/null 2>&1; then
    TOK_MD5=$(md5sum "$TOKENIZER" | awk '{print $1}')
elif command -v md5 >/dev/null 2>&1; then
    TOK_MD5=$(md5 -q "$TOKENIZER")
else
    die "md5sum or md5 is required to verify the tokenizer"
fi
[ "$TOK_MD5" = "$TOKENIZER_MD5" ] || \
    die "tokenizer md5 mismatch ($TOK_MD5 != $TOKENIZER_MD5); rerun with --force"

MODEL_SIZE=$(wc -c < "$MODEL")
[ "$MODEL_SIZE" -eq "$MODEL_BYTES" ] || \
    die "model.bin is $MODEL_SIZE bytes, expected $MODEL_BYTES; the published model changed — update MODEL_BYTES in this script or run ./uenr directly"
[ "$(head -c 4 "$MODEL")" = "UMDL" ] || die "model.bin is not a UMDL checkpoint"
[ -s "$CACHE_DIR/vocab.txt" ] || die "vocab.txt is empty"
[ -s "$CACHE_DIR/merges.txt" ] || die "merges.txt is empty"

CFG="$CACHE_DIR/uenr.published.toml"
command -v python3 >/dev/null 2>&1 || die "python3 is required to generate the published config"
python3 - "$ROOT/config/uenr.ghana.toml" "$CFG" "$CACHE_DIR" <<'PY'
import json, re, sys
src, dst, cache = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src, encoding='utf-8').read()
for key, name in (("tokenizer", "tokenizer.bin"),
                  ("vocab_file", "vocab.txt"),
                  ("merges_file", "merges.txt"),
                  ("model_out", "model.bin")):
    pat = re.compile(rf'^{re.escape(key)}\s*=.*$', re.M)
    text, n = pat.subn(f'{key} = {json.dumps(cache + "/" + name)}', text, count=1)
    if n != 1:
        sys.exit(f'config: expected exactly one {key} line in {src}')
open(dst, 'w', encoding='utf-8').write(text)
PY

cd "$ROOT"
if [ "$MODE" = eval ] && [ ! -s "data/val.bin" ]; then
    die "eval needs data/val.bin; run './uenr --config config/uenr.ghana.toml prepare' first"
fi
if [ "$MODE" = batch ]; then
    case "$BATCH" in /*) ;; *) BATCH="$START_DIR/$BATCH" ;; esac
    [ -s "$BATCH" ] || die "batch prompt file not found: $BATCH"
fi

cmd=("$BIN" --config "$CFG")
case "$MODE" in
    chat)   cmd+=(infer --model "$MODEL" --chat) ;;
    prompt) cmd+=(infer --model "$MODEL" --prompt "$PROMPT") ;;
    batch)  cmd+=(infer --model "$MODEL" --batch "$BATCH") ;;
    eval)   cmd+=(eval --model "$MODEL" --split val --batches "$BATCHES" --seq "$SEQ") ;;
esac
if [ "$MODE" != eval ] && [ -n "$TOKENS" ]; then
    cmd+=(--tokens "$TOKENS")
fi
if [ "$MODE" != eval ] && [ "$GREEDY" -eq 1 ]; then
    cmd+=(--greedy)
fi

echo "uenr: published checkpoint $REPO" >&2
echo "uenr: model $MODEL ($MODEL_BYTES bytes; val 4.4531 / ppl 85.89 canonical)" >&2
echo "uenr: tokenizer $TOKENIZER (md5 $TOK_MD5)" >&2
exec "${cmd[@]}"
