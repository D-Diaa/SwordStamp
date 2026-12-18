#!/usr/bin/env bash
# Appendix provider-budget sweep: k-SwordStamp at N in {8, 16, 32} on c4-val-def-256
# (N=64 already exists in the primary C4 bundle).
# Usage:
#   DRY_RUN=1 bash scripts/resubmission/run_budget_sweep.sh
#   bash scripts/resubmission/run_budget_sweep.sh
set -euo pipefail

W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
J="$W/scripts/experiments"
cd "$W"

BASE="${BASE:-data/c4-val-def-256}"
NS="${NS:-8 16 32}"
CONFIG="config/presets/semspan_kmeans_fixed_diverse_best-of-n.yaml"
HUMAN_NULL="${HUMAN_NULL:-data/c4-human-def}"
JUDGE="${JUDGE:-Qwen/Qwen3-32B}"
CORPUS="${CORPUS:-data/c4-human-def}"
GROUP="${GROUP:-resub-budget-sweep}"
PRIORITY="${PRIORITY:-25}"

# shellcheck source=scripts/experiments/_lib.sh
source "$J/_lib.sh"
parse_force_flags "$@"
force_env=(); [[ "$FORCE_EVAL" == 1 ]] && force_env=(--env "FORCE=1")

ORACLE_KS=""
source "$J/attacks.sh"

_sweep_attacks() {
  for O in 20 40 80; do
    printf '%s\n' "dipper-l20-o$O|--set attack.paraphraser=dipper --set attack.dipper_lex=20 --set attack.dipper_order=$O --set attack.batch_size=8"
  done
  for L in 40 80; do
    printf '%s\n' "dipper-l$L-o20|--set attack.paraphraser=dipper --set attack.dipper_lex=$L --set attack.dipper_order=20 --set attack.batch_size=8"
  done
  for K in $K_FULL; do _emit_adaptive adpbag "$BAGQ" "$K" semspan 1; done
}

echo "=== Provider Budget Sweep  base=$BASE  Ns='$NS'  dry_run=$DRY_RUN ==="
NJOBS=0; NSKIP=0

for N in $NS; do
  ROOT="$W/data/budget_sweep/c4-val-def-256/kswordstamp-N${N}"
  WM_DIR="$ROOT/watermarked"
  GEN_SET="--set generation.num_candidates=$N --set io.output_dir=$WM_DIR"

  gen_ex=$(has_glob "$WM_DIR/*.arrow")
  do_gen=$(( FORCE_GEN || gen_ex == 0 ))
  gen_dep=""
  if (( do_gen )); then
    gen_dep=$(enqueue "$J/_gen.sh" --workdir "$W" \
      --name "sweep-gen-N${N}" --group "$GROUP" --exclusive \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "BASE=$BASE" --env "CONFIG=$CONFIG" --env "SET=$GEN_SET")
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  wd_ex=$(is_file "$WM_DIR/results_wm.csv")
  do_wd=$(( do_gen || FORCE_DET || wd_ex == 0 ))
  if (( do_wd )); then
    enqueue "$J/_detect.sh" --workdir "$W" \
      --name "sweep-det-wm-N${N}" --group "$GROUP" --vram 8G \
      $(after_args "$gen_dep") \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "BASE=$BASE" --env "CONFIG=$CONFIG" \
      --env "SET=$GEN_SET --set detection.human_text=$HUMAN_NULL" >/dev/null
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  wq_ex=$(is_file "$WM_DIR/eval_quality.csv")
  do_wq=$(( do_gen || FORCE_EVAL || wq_ex == 0 ))
  if (( do_wq )); then
    enqueue "$J/_quality_batch.sh" --workdir "$W" \
      --name "sweep-qual-wm-N${N}" --group "$GROUP" --exclusive \
      $(after_args "$gen_dep") \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "DIRS=$WM_DIR" --env "CONFIG=$CONFIG" \
      --env "SET=--set quality.reference=$BASE --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
      "${force_env[@]}" >/dev/null
    NJOBS=$((NJOBS+1))
  else NSKIP=$((NSKIP+1)); fi

  mapfile -t ATKS < <(_sweep_attacks)
  QB_DIRS=(); QB_DEPS=()
  for entry in "${ATKS[@]}"; do
    label=${entry%%|*}; atkset=${entry#*|}
    SAVE_DIR="$ROOT/$label"

    ax=$(has_glob "$SAVE_DIR/data*.arrow")
    dx=$(is_file "$SAVE_DIR/results.csv")
    qx=$(is_file "$SAVE_DIR/eval_quality.csv")
    do_att=$(( do_gen || FORCE_ATT || ax == 0 ))
    do_det=$(( do_att || FORCE_DET || dx == 0 ))
    do_qua=$(( do_att || FORCE_EVAL || qx == 0 ))

    atk_id=""
    if (( do_att )); then
      atk_id=$(enqueue "$J/_attack.sh" --workdir "$W" \
        --name "sweep-att-N${N}-${label}" --group "$GROUP" \
        $(after_args "$gen_dep") \
        --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
        --env "BASE=$WM_DIR" --env "CONFIG=config/presets/sentence_none.yaml" \
        --env "SET=--set io.output_dir=$SAVE_DIR $atkset")
      NJOBS=$((NJOBS+1))
    else NSKIP=$((NSKIP+1)); fi

    if (( do_det )); then
      enqueue "$J/_detect.sh" --workdir "$W" \
        --name "sweep-det-N${N}-${label}" --group "$GROUP" --vram 8G \
        $(after_args "$gen_dep" "$atk_id") \
        --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
        --env "BASE=$BASE" --env "CONFIG=$CONFIG" \
        --env "SET=--set generation.num_candidates=$N --set io.target=attack --set io.output_dir=$SAVE_DIR --set detection.wm_data_path=$WM_DIR --set detection.human_text=$HUMAN_NULL" >/dev/null
      NJOBS=$((NJOBS+1))
    else NSKIP=$((NSKIP+1)); fi

    if (( do_qua )); then
      QB_DIRS+=("$SAVE_DIR"); [[ -n "$atk_id" ]] && QB_DEPS+=("$atk_id")
    else NSKIP=$((NSKIP+1)); fi
  done

  if (( ${#QB_DIRS[@]} )); then
    enqueue "$J/_quality_batch.sh" --workdir "$W" \
      --name "sweep-qual-att-N${N}" --group "$GROUP" --exclusive \
      $(after_args "${QB_DEPS[@]}") \
      --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
      --env "DIRS=${QB_DIRS[*]}" --env "CONFIG=$CONFIG" \
      --env "SET=--set quality.reference=$WM_DIR --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
      "${force_env[@]}" >/dev/null
    NJOBS=$((NJOBS+1))
  fi
done

print_footer "Provider budget sweep (N=$NS): $NJOBS jobs queued, $NSKIP stages skipped"
