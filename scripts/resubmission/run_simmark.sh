#!/usr/bin/env bash
# Orchestrate Cosine-SimMark (EMNLP 2025) benchmark on SwordStamp's shared pipeline.
# Usage:
#   BASE=data/c4-val-def-256 DRY_RUN=1 bash scripts/resubmission/run_simmark.sh
#   PRIORITY=12 BASE=data/c4-val-def-256 bash scripts/resubmission/run_simmark.sh
set -euo pipefail

W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
J="$W/scripts/experiments"
cd "$W"

BASE="${BASE:-data/c4-val-def-256}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B}"
EMBEDDER="${EMBEDDER:-hkunlp/instructor-large}"
SIM_A="${SIM_A:-0.68}"
SIM_B="${SIM_B:-0.76}"
SOFT_K="${SOFT_K:-250}"
MAX_TRIALS="${MAX_TRIALS:-100}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
HUMAN_TEXT="${HUMAN_TEXT:-data/c4-human-def}"
HUMAN_N="${HUMAN_N:-1024}"
HUMAN_MAX_SENTS="${HUMAN_MAX_SENTS:-12}"
JUDGE="${JUDGE:-Qwen/Qwen3-32B}"
CORPUS="${CORPUS:-data/c4-human-def}"
PRIORITY="${PRIORITY:-12}"
GROUP="${GROUP:-resub-simmark}"

# shellcheck source=scripts/experiments/_lib.sh
source "$J/_lib.sh"
parse_force_flags "$@"
force_env=(); [[ "$FORCE_EVAL" == 1 ]] && force_env=(--env "FORCE=1")

ORACLE_KS=""
source "$J/attacks.sh"
# SimMark's global [0.68, 0.76] cosine band is symmetric/order-tolerant, so whole-passage
# bag-anchor EDA-S (adpbag) is the matched adaptive attack (K_FULL), with positional
# EDA-P (K_SUB) for the Figure 3 / Appendix A.2 comparison, plus passive paraphrasers.
mapfile -t ATTACKS < <(
  for entry in "${ATTACKS[@]}"; do printf '%s\n' "$entry"; done
  for K in $K_SUB; do _emit_adaptive adp "$SEMQ" "$K" sentence 0; done
  for K in $K_FULL; do _emit_adaptive adpbag "$BAGQ" "$K" sentence 1; done
)

SBASE="$W/$BASE/simmark/cosine-${SIM_A}-${SIM_B}/rejection/sentence-nltk/trials-${MAX_TRIALS}"
SM_HF="$SBASE/watermarked"
NULL_CACHE="$W/results/resubmission/simmark/human_null_cos_${SIM_A}_${SIM_B}_K${SOFT_K}_n${HUMAN_N}_first${HUMAN_MAX_SENTS}_$(basename "$HUMAN_TEXT").npz"

mkdir -p "$W/scripts/jobs"

cat > "$W/scripts/jobs/_simmark_gen.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export UV_NO_SYNC=1
~/.local/bin/uv run --no-sync python scripts/resubmission/simmark_gen.py \
  --data-path "$BASE" \
  --log-dir "$LOG_DIR" \
  --model "$MODEL" \
  --embedder "$EMBEDDER" \
  --a "$SIM_A" \
  --b "$SIM_B" \
  --max-trials "$MAX_TRIALS" \
  --max-new-tokens "$MAX_NEW_TOKENS"
EOF
chmod +x "$W/scripts/jobs/_simmark_gen.sh"

cat > "$W/scripts/jobs/_simmark_detect.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache
export UV_NO_SYNC=1
~/.local/bin/uv run --no-sync python scripts/resubmission/simmark_detect.py \
  --hf-dataset "$HF_DATASET" \
  --embedder "$EMBEDDER" \
  --a "$SIM_A" \
  --b "$SIM_B" \
  --K "$SOFT_K" \
  --human-text "$HUMAN_TEXT" \
  --human-n "$HUMAN_N" \
  --human-max-sentences "$HUMAN_MAX_SENTS" \
  --null-cache "$NULL_CACHE"
EOF
chmod +x "$W/scripts/jobs/_simmark_detect.sh"

echo "=== SimMark  base=$BASE  model=$MODEL  cos=[$SIM_A,$SIM_B]  K=$SOFT_K  trials=$MAX_TRIALS  dry_run=$DRY_RUN ==="
NJOBS=0; NSKIP=0

gen_ex=$(has_glob "$SM_HF/*.arrow")
do_gen=$(( FORCE_GEN || gen_ex == 0 ))
gen_dep=""
if (( do_gen )); then
  gen_dep=$(enqueue "$W/scripts/jobs/_simmark_gen.sh" --workdir "$W" \
    --name "simmark-gen-$(basename "$BASE")" --group "$GROUP" --exclusive \
    --env "BASE=$BASE" --env "LOG_DIR=$SM_HF" --env "MODEL=$MODEL" \
    --env "EMBEDDER=$EMBEDDER" --env "SIM_A=$SIM_A" --env "SIM_B=$SIM_B" \
    --env "MAX_TRIALS=$MAX_TRIALS" --env "MAX_NEW_TOKENS=$MAX_NEW_TOKENS")
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

wd_ex=$(is_file "$SM_HF/detect/results.csv")
do_wmdet=$(( do_gen || FORCE_DET || wd_ex == 0 ))
wmdet_dep=""
if (( do_wmdet )); then
  wmdet_dep=$(enqueue "$W/scripts/jobs/_simmark_detect.sh" --workdir "$W" \
    --name "simmark-det-wm-$(basename "$BASE")" --group "$GROUP" --vram 8G \
    $(after_args "$gen_dep") \
    --env "HF_DATASET=$SM_HF" --env "EMBEDDER=$EMBEDDER" \
    --env "SIM_A=$SIM_A" --env "SIM_B=$SIM_B" --env "SOFT_K=$SOFT_K" \
    --env "HUMAN_TEXT=$HUMAN_TEXT" --env "HUMAN_N=$HUMAN_N" \
    --env "HUMAN_MAX_SENTS=$HUMAN_MAX_SENTS" --env "NULL_CACHE=$NULL_CACHE")
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

wq_ex=$(is_file "$SM_HF/eval_quality.csv")
do_wmqua=$(( do_gen || FORCE_EVAL || wq_ex == 0 ))
if (( do_wmqua )); then
  enqueue "$J/_quality_batch.sh" --workdir "$W" \
    --name "simmark-qual-wm-$(basename "$BASE")" --group "$GROUP" --exclusive \
    $(after_args "$gen_dep") \
    --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
    --env "DIRS=$SM_HF" --env "CONFIG=config/presets/sentence_none.yaml" \
    --env "SET=--set quality.reference=$BASE --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
    "${force_env[@]}" >/dev/null
  NJOBS=$((NJOBS+1))
else NSKIP=$((NSKIP+1)); fi

QB_DIRS=(); QB_DEPS=()

for entry in "${ATTACKS[@]}"; do
  label=${entry%%|*}; atkset=${entry#*|}
  SAVE_DIR="$SBASE/$label"

  ax=$(has_glob "$SAVE_DIR/data*.arrow")
  dx=$(is_file "$SAVE_DIR/detect/results.csv")
  qx=$(is_file "$SAVE_DIR/eval_quality.csv")
  do_att=$(( do_gen || FORCE_ATT || ax == 0 ))
  do_det=$(( do_att || FORCE_DET || dx == 0 ))
  do_qua=$(( do_att || FORCE_EVAL || qx == 0 ))

  atk_id=""
  if (( do_att )); then
    atk_id=$(enqueue "$J/_attack.sh" --workdir "$W" \
      --name "simmark-att-$label-$(basename "$BASE")" --group "$GROUP" \
      $(after_args "$gen_dep") \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "BASE=$SM_HF" --env "CONFIG=config/presets/sentence_none.yaml" \
      --env "SET=--set io.output_dir=$SAVE_DIR $atkset")
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  if (( do_det )); then
    enqueue "$W/scripts/jobs/_simmark_detect.sh" --workdir "$W" \
      --name "simmark-det-$label-$(basename "$BASE")" --group "$GROUP" --vram 8G \
      $(after_args "$wmdet_dep" "$atk_id") \
      --env "HF_DATASET=$SAVE_DIR" --env "EMBEDDER=$EMBEDDER" \
      --env "SIM_A=$SIM_A" --env "SIM_B=$SIM_B" --env "SOFT_K=$SOFT_K" \
      --env "HUMAN_TEXT=$HUMAN_TEXT" --env "HUMAN_N=$HUMAN_N" \
      --env "HUMAN_MAX_SENTS=$HUMAN_MAX_SENTS" --env "NULL_CACHE=$NULL_CACHE" >/dev/null
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  if (( do_qua )); then
    QB_DIRS+=("$SAVE_DIR"); [[ -n "$atk_id" ]] && QB_DEPS+=("$atk_id")
  else NSKIP=$((NSKIP+1)); fi
done

if (( ${#QB_DIRS[@]} )); then
  enqueue "$J/_quality_batch.sh" --workdir "$W" \
    --name "simmark-qual-batch-$(basename "$BASE")" --group "$GROUP" --exclusive \
    $(after_args "${QB_DEPS[@]}") \
    --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
    --env "DIRS=${QB_DIRS[*]}" --env "CONFIG=config/presets/sentence_none.yaml" \
    --env "SET=--set quality.reference=$SM_HF --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
    "${force_env[@]}" >/dev/null
  NJOBS=$((NJOBS+1))
fi

print_footer "SimMark ($(basename "$BASE")): $NJOBS jobs queued, $NSKIP stages skipped"
