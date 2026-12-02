#!/usr/bin/env bash
# Linear UENR training pipeline:
#   pretrain -> SFT -> DPO -> eval
# Each phase consumes the previous phase's checkpoint. Stopping on failure is
# intentional: a phase must not train on a stale or missing predecessor.
#
# Usage:
#   scripts/train_pipeline.sh                # chain defaults (2000/400/120)
#   scripts/train_pipeline.sh --short        # 4/4/2, for local verification
#   scripts/train_pipeline.sh --steps 20     # 20 steps for every phase
#   scripts/train_pipeline.sh --resume       # resume pretrain from checkpoint
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
BIN=${UENR_BIN:-./uenr}
CFG=${UENR_CONFIG:-config/uenr.toml}

P=2000; S=400; D=120
RESUME=""
while [ $# -gt 0 ]; do
    case "$1" in
        --short) P=4; S=4; D=2; shift ;;
        --steps) P=${2:?}; S=$P; D=$P; shift 2 ;;
        --pretrain) P=${2:?}; shift 2 ;;
        --dpo-lr) DL=${2:?}; shift 2 ;;
        --sft) S=${2:?}; shift 2 ;;
        --dpo) D=${2:?}; shift 2 ;;
        --resume) RESUME="--resume"; shift ;;
        --config) CFG=${2:?}; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

need() { [ -s "$1" ] || { echo "pipeline: missing $1" >&2; exit 1; }; }
run_phase() { # label command...
    echo ""
    echo "======== $1 ========"
    shift
    "$@"
}

mkdir -p checkpoints
cfg_value() { awk -v k="$1" '$1==k {gsub(/"/,"",$3); print $3; exit}' "$CFG"; }
MODEL=$(cfg_value model_out); MODEL=${MODEL:-checkpoints/model.bin}
SFT=$(cfg_value sft_out);     SFT=${SFT:-checkpoints/sft.bin}
DPO=$(cfg_value dpo_out);     DPO=${DPO:-checkpoints/dpo.bin}

run_phase "pretrain ($P steps)" "$BIN" --config "$CFG" train --steps "$P" $RESUME
need "$MODEL"
run_phase "SFT ($S steps, from pretrain)" "$BIN" --config "$CFG" sft --steps "$S" --load "$MODEL"
need "$SFT"
# ref=pretrain intentionally overrides [dpo].ref_checkpoint: DPO must not
# drift toward its own SFT init (audit finding 13/E3).
run_phase "DPO ($D steps, from SFT; ref=pretrain)" \
    "$BIN" --config "$CFG" dpo --steps "$D" ${DL:+--lr "$DL"} --load "$SFT" --ref "$MODEL"
need "$DPO"
run_phase "eval (DPO checkpoint)" "$BIN" --config "$CFG" eval --load "$DPO" --batches 4 --seq 256

echo ""
echo "pipeline complete: $MODEL -> $SFT -> $DPO"
