#!/usr/bin/env bash
# Orchestrate AliMark benchmark on SwordStamp's shared attack, detection, and quality pipeline.
# Usage:
#   BASE=data/c4-val-def-256 DRY_RUN=1 bash scripts/resubmission/run_alimark.sh
#   for s in c4-val-def-256 c4-val-def-256b c4-val-def-512; do
#     BASE=data/$s bash scripts/resubmission/run_alimark.sh
#   done
set -euo pipefail

W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
J="$W/scripts/experiments"
R="$W/scripts/resubmission"
cd "$W"

BASE="${BASE:-data/c4-val-def-256}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
EMBEDDER="${EMBEDDER:-sentence-transformers/all-mpnet-base-v2}"
BLOCK_SIZE="${BLOCK_SIZE:-8}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
MIN_NEW_SENTENCES="${MIN_NEW_SENTENCES:-12}"
HUMAN_TEXT="${HUMAN_TEXT:-data/c4-human-def}"
HUMAN_N="${HUMAN_N:-1024}"
JUDGE="${JUDGE:-Qwen/Qwen3-32B}"
CORPUS="${CORPUS:-data/c4-human-def}"
PRIORITY="${PRIORITY:-10}"
GROUP="${GROUP:-resub-alimark}"

# shellcheck source=scripts/experiments/_lib.sh
source "$J/_lib.sh"
parse_force_flags "$@"
force_env=(); [[ "$FORCE_EVAL" == 1 ]] && force_env=(--env "FORCE=1")

ORACLE_KS=""
source "$J/attacks.sh"
# AliMark keys bits by sequential sentence index: positional sentence EDA-P is matched (K_FULL),
# plus passive paraphrasers and the bag-anchor diagnostic reported in Appendix A.8 (K_SUB).
mapfile -t ATTACKS < <(
  for entry in "${ATTACKS[@]}"; do printf '%s\n' "$entry"; done
  for K in $K_FULL; do _emit_adaptive adp "$SEMQ" "$K" sentence 1; done
  for K in $K_SUB; do _emit_adaptive adpbag "$BAGQ" "$K" sentence 0; done
)

ABASE="$W/$BASE/alimark/block-$BLOCK_SIZE/best-of-n/sentence-nltk/candidates-$NUM_CANDIDATES"
AM_HF="$ABASE/watermarked"
NULL_CACHE="$W/results/resubmission/alimark/human_null_b${BLOCK_SIZE}_n${HUMAN_N}_first${MIN_NEW_SENTENCES}_$(basename "$HUMAN_TEXT").npz"

mkdir -p "$W/scripts/jobs"

cat > "$W/scripts/jobs/_alimark_gen.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export UV_NO_SYNC=1
~/.local/bin/uv run --no-sync python scripts/resubmission/alimark_gen.py \
  --data-path "$BASE" \
  --log-dir "$LOG_DIR" \
  --model "$MODEL" \
  --embedder "$EMBEDDER" \
  --block-size "$BLOCK_SIZE" \
  --num-candidates "$NUM_CANDIDATES" \
  --min-new-sentences "$MIN_NEW_SENTENCES"
EOF
chmod +x "$W/scripts/jobs/_alimark_gen.sh"

cat > "$W/scripts/jobs/_alimark_detect.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache
export UV_NO_SYNC=1
~/.local/bin/uv run --no-sync python scripts/resubmission/alimark_detect.py \
  --hf-dataset "$HF_DATASET" \
  --embedder "$EMBEDDER" \
  --block-size "$BLOCK_SIZE" \
  --human-text "$HUMAN_TEXT" \
  --human-n "$HUMAN_N" \
  --human-max-sentences "$MIN_NEW_SENTENCES" \
  --null-cache "$NULL_CACHE"
EOF
chmod +x "$W/scripts/jobs/_alimark_detect.sh"

echo "=== AliMark  base=$BASE  model=$MODEL  block=$BLOCK_SIZE  N=$NUM_CANDIDATES  dry_run=$DRY_RUN ==="
NJOBS=0; NSKIP=0

gen_ex=$(has_glob "$AM_HF/*.arrow")
do_gen=$(( FORCE_GEN || gen_ex == 0 ))
gen_dep=""
if (( do_gen )); then
  gen_dep=$(enqueue "$W/scripts/jobs/_alimark_gen.sh" --workdir "$W" \
    --name "alimark-gen-$(basename "$BASE")" --group "$GROUP" --exclusive \
    --env "BASE=$BASE" --env "LOG_DIR=$AM_HF" --env "MODEL=$MODEL" \
    --env "EMBEDDER=$EMBEDDER" --env "BLOCK_SIZE=$BLOCK_SIZE" \
    --env "NUM_CANDIDATES=$NUM_CANDIDATES" --env "MIN_NEW_SENTENCES=$MIN_NEW_SENTENCES")
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

wd_ex=$(is_file "$AM_HF/detect/results.csv")
do_wmdet=$(( do_gen || FORCE_DET || wd_ex == 0 ))
wmdet_dep=""
if (( do_wmdet )); then
  wmdet_dep=$(enqueue "$W/scripts/jobs/_alimark_detect.sh" --workdir "$W" \
    --name "alimark-det-wm-$(basename "$BASE")" --group "$GROUP" --vram 8G \
    $(after_args "$gen_dep") \
    --env "HF_DATASET=$AM_HF" --env "EMBEDDER=$EMBEDDER" --env "BLOCK_SIZE=$BLOCK_SIZE" \
    --env "HUMAN_TEXT=$HUMAN_TEXT" --env "HUMAN_N=$HUMAN_N" \
    --env "MIN_NEW_SENTENCES=$MIN_NEW_SENTENCES" --env "NULL_CACHE=$NULL_CACHE")
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

wq_ex=$(is_file "$AM_HF/eval_quality.csv")
do_wmqua=$(( do_gen || FORCE_EVAL || wq_ex == 0 ))
if (( do_wmqua )); then
  enqueue "$J/_quality_batch.sh" --workdir "$W" \
    --name "alimark-qual-wm-$(basename "$BASE")" --group "$GROUP" --exclusive \
    $(after_args "$gen_dep") \
    --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
    --env "DIRS=$AM_HF" --env "CONFIG=config/presets/sentence_none.yaml" \
    --env "SET=--set quality.reference=$BASE --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
    "${force_env[@]}" >/dev/null
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

QB_DIRS=(); QB_DEPS=()

for entry in "${ATTACKS[@]}"; do
  label=${entry%%|*}; atkset=${entry#*|}
  SAVE_DIR="$ABASE/$label"

  ax=$(has_glob "$SAVE_DIR/data*.arrow")
  dx=$(is_file "$SAVE_DIR/detect/results.csv")
  qx=$(is_file "$SAVE_DIR/eval_quality.csv")
  do_att=$(( do_gen || FORCE_ATT || ax == 0 ))
  do_det=$(( do_att || FORCE_DET || dx == 0 ))
  do_qua=$(( do_att || FORCE_EVAL || qx == 0 ))

  atk_id=""
  if (( do_att )); then
    atk_id=$(enqueue "$J/_attack.sh" --workdir "$W" \
      --name "alimark-att-$label-$(basename "$BASE")" --group "$GROUP" \
      $(after_args "$gen_dep") \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "BASE=$AM_HF" --env "CONFIG=config/presets/sentence_none.yaml" \
      --env "SET=--set io.output_dir=$SAVE_DIR $atkset")
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  if (( do_det )); then
    enqueue "$W/scripts/jobs/_alimark_detect.sh" --workdir "$W" \
      --name "alimark-det-$label-$(basename "$BASE")" --group "$GROUP" --vram 8G \
      $(after_args "$wmdet_dep" "$atk_id") \
      --env "HF_DATASET=$SAVE_DIR" --env "EMBEDDER=$EMBEDDER" --env "BLOCK_SIZE=$BLOCK_SIZE" \
      --env "HUMAN_TEXT=$HUMAN_TEXT" --env "HUMAN_N=$HUMAN_N" \
      --env "MIN_NEW_SENTENCES=$MIN_NEW_SENTENCES" --env "NULL_CACHE=$NULL_CACHE" >/dev/null
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  if (( do_qua )); then
    QB_DIRS+=("$SAVE_DIR"); [[ -n "$atk_id" ]] && QB_DEPS+=("$atk_id")
  else NSKIP=$((NSKIP+1)); fi
done

if (( ${#QB_DIRS[@]} )); then
  enqueue "$J/_quality_batch.sh" --workdir "$W" \
    --name "alimark-qual-batch-$(basename "$BASE")" --group "$GROUP" --exclusive \
    $(after_args "${QB_DEPS[@]}") \
    --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
    --env "DIRS=${QB_DIRS[*]}" --env "CONFIG=config/presets/sentence_none.yaml" \
    --env "SET=--set quality.reference=$AM_HF --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
    "${force_env[@]}" >/dev/null
  NJOBS=$((NJOBS+1))
fi

print_footer "AliMark ($(basename "$BASE")): $NJOBS jobs queued, $NSKIP stages skipped"
