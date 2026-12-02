#!/bin/bash
# Stage C driver: parallel per-file cleaning with resume markers.
# Idempotent: safe to re-run after a reboot; finished files are skipped.
set -u
cd "$(dirname "$0")/.."            # corpus/
ROOT="$PWD"
REPO="$(dirname "$ROOT")"
RAW="$ROOT/data/raw"
CLEAN="$ROOT/data/clean"
STATE="$ROOT/state/clean"
SHARDS="${SHARDS:-4}"
LOG="$ROOT/state/clean.log"
mkdir -p "$CLEAN" "$STATE"

total=$(find "$RAW" -name '*.txt' | wc -l)
echo "$(date) clean: start total=$total shards=$SHARDS" >>"$LOG"

mk_shard_lists() {
  # per-invocation shard lists: fixed /tmp/ghshard_*.txt names collide across
  # concurrent runs (audit #32)
  local k=0 tmpd
  tmpd=$(mktemp -d "${TMPDIR:-/tmp}/ghshard.XXXXXX") || return 1
  SHARD_DIR=$tmpd
  while IFS= read -r f; do
    echo "$f" >> "$tmpd/shard_$((k % SHARDS)).txt"
    k=$((k + 1))
  done < <(find "$RAW" -name '*.txt' | sort)
}

worker() {
  local k="$1"
  local list="$SHARD_DIR/shard_$k.txt"
  [ -f "$list" ] || return 0
  while IFS= read -r f; do
    rel="${f#"$RAW"/}"; rel="${rel%.txt}"
    out="$CLEAN/$rel.txt"
    marker="$STATE/$rel.txt.done"
    mkdir -p "$(dirname "$out")" "$(dirname "$marker")"
    if [ -f "$marker" ]; then continue; fi
    if "$ROOT/tools/ghcorpus" clean "$f" "$out" "$ROOT/state/clean_single" >/dev/null 2>&1; then
      sc=$(sed -n 's/score=\([-0-9.]*\).*/\1/p' "$out.meta" 2>/dev/null)
      case "$sc" in
        -*) rm -f "$out" "$out.meta" ;;   # non-english
      esac
      touch "$marker"
    else
      echo "FAIL $rel" >>"$LOG"
    fi
  done < "$list"
}

mk_shard_lists
pids=()
for k in $(seq 0 $((SHARDS - 1))); do
  worker "$k" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
done_count=$(find "$STATE" -name '*.done' | wc -l)
echo "$(date) clean: done markers=$done_count / total=$total" >>"$LOG"
echo "clean: $done_count / $total"
