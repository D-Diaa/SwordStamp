#!/usr/bin/env bash
# Orchestrate cross-model / cross-domain generalization experiments (Table 9):
#   Providers: meta-llama/Llama-3.1-8B, google/gemma-3-12b-pt
#   Datasets : c4-val-def-256, booksum-val-def-256
#   Arms     : Unwatermarked (none), k-SemStamp, k-SwordStamp
#   Human    : per-domain data/<domain>-human-def for inline detection
#              (export_generalization_budget.py calibrates final 1%/5% FPR
#              thresholds from compute_domain_nulls.py)
#
# Usage:
#   DRY_RUN=1 bash scripts/resubmission/run_generalization.sh
#   bash scripts/resubmission/run_generalization.sh
set -euo pipefail

W=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
J="$W/scripts/experiments"
cd "$W"

MODELS="${MODELS:-meta-llama/Llama-3.1-8B google/gemma-3-12b-pt}"
DOMAINS="${DOMAINS:-c4 booksum}"
SHARD_SUFFIXES="${SHARD_SUFFIXES:-256}"
HUMAN_NULL="${HUMAN_NULL:-}"
JUDGE="${JUDGE:-Qwen/Qwen3-32B}"
CORPUS="${CORPUS:-data/c4-human-def}"
NUM_CANDIDATES="${NUM_CANDIDATES:-64}"
GROUP="${GROUP:-resub-generalization}"
PRIORITY="${PRIORITY:-20}"

# shellcheck source=scripts/experiments/_lib.sh
source "$J/_lib.sh"
parse_force_flags "$@"
force_env=(); [[ "$FORCE_EVAL" == 1 ]] && force_env=(--env "FORCE=1")

ORACLE_KS=""
source "$J/attacks.sh"

_model_tag() {
  echo "$1" | sed 's|.*/||; s|[^A-Za-z0-9._-]|_|g'
}

# Build minimal attack set for generalization: DIPPER (5-point sweep) + matched EDA-S (K_FULL)
_gen_attacks() {
  local mask="$1" seg="$2"
  for O in 20 40 80; do
    printf '%s\n' "dipper-l20-o$O|--set attack.paraphraser=dipper --set attack.dipper_lex=20 --set attack.dipper_order=$O --set attack.batch_size=8"
  done
  for L in 40 80; do
    printf '%s\n' "dipper-l$L-o20|--set attack.paraphraser=dipper --set attack.dipper_lex=$L --set attack.dipper_order=20 --set attack.batch_size=8"
  done
  if [[ "$mask" == fixed* ]]; then
    for K in $K_FULL; do _emit_adaptive adpbag "$BAGQ" "$K" "$seg" 1; done
  else
    for K in $K_FULL; do _emit_adaptive adp "$SEMQ" "$K" "$seg" 1; done
  fi
}

echo "=== Generalization Grid  models='$MODELS'  domains='$DOMAINS'  shards='$SHARD_SUFFIXES'  null=${HUMAN_NULL:-per-domain}  dry_run=$DRY_RUN ==="
NJOBS=0; NSKIP=0

for MODEL in $MODELS; do
  MTAG=$(_model_tag "$MODEL")
  for DOM in $DOMAINS; do
    # Skip Llama-3.1-8B on C4 (already completed in primary paper table!)
    if [[ "$MODEL" == "meta-llama/Llama-3.1-8B" && "$DOM" == "c4" ]]; then
      echo "  [SKIP existing primary setting] $MODEL x $DOM"
      continue
    fi
    DOM_NULL="${HUMAN_NULL:-data/${DOM}-human-def}"
    for SHARD in $SHARD_SUFFIXES; do
      BASE="data/${DOM}-val-def-${SHARD}"
      ROOT="$W/data/generalization/${MTAG}/${DOM}-val-def-${SHARD}"
      echo "--- $MTAG x ${DOM}-${SHARD} (root=${ROOT#$W/}) ---"

      for arm_spec in \
        "none|config/presets/sentence_none.yaml|none|sentence" \
        "ksemstamp|config/presets/sentence_kmeans_context_rejection.yaml|context|sentence" \
        "kswordstamp|config/presets/semspan_kmeans_fixed_diverse_best-of-n.yaml|fixed_diverse|semspan"
      do
        IFS='|' read -r ARM CONFIG MASK SEG <<< "$arm_spec"
        ARM_DIR="$ROOT/$ARM"
        WM_DIR="$ARM_DIR/watermarked"
        GEN_SET="--set generation.model=$MODEL --set generation.num_candidates=$NUM_CANDIDATES --set io.output_dir=$WM_DIR"

        gen_ex=$(has_glob "$WM_DIR/*.arrow")
        do_gen=$(( FORCE_GEN || gen_ex == 0 ))
        gen_dep=""
        if (( do_gen )); then
          gen_dep=$(enqueue "$J/_gen.sh" --workdir "$W" \
            --name "gen-${MTAG}-${DOM}${SHARD}-${ARM}" --group "$GROUP" --exclusive \
            --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
            --env "BASE=$BASE" --env "CONFIG=$CONFIG" --env "SET=$GEN_SET")
          NJOBS=$((NJOBS+1))
        else NSKIP=$((NSKIP+1)); fi

        # Clean quality (intrinsic fidelity + PPL + diversity)
        wq_ex=$(is_file "$WM_DIR/eval_quality.csv")
        do_wq=$(( do_gen || FORCE_EVAL || wq_ex == 0 ))
        if (( do_wq )); then
          enqueue "$J/_quality_batch.sh" --workdir "$W" \
            --name "qual-wm-${MTAG}-${DOM}${SHARD}-${ARM}" --group "$GROUP" --exclusive \
            $(after_args "$gen_dep") \
            --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
            --env "DIRS=$WM_DIR" --env "CONFIG=$CONFIG" \
            --env "SET=--set quality.reference=$BASE --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
            "${force_env[@]}" >/dev/null
          NJOBS=$((NJOBS+1))
        else NSKIP=$((NSKIP+1)); fi

        if [[ "$ARM" == "none" ]]; then
          continue
        fi

        # Clean detection against per-domain human null
        wd_ex=$(is_file "$WM_DIR/results_wm.csv")
        do_wd=$(( do_gen || FORCE_DET || wd_ex == 0 ))
        if (( do_wd )); then
          enqueue "$J/_detect.sh" --workdir "$W" \
            --name "det-wm-${MTAG}-${DOM}${SHARD}-${ARM}" --group "$GROUP" --vram 8G \
            $(after_args "$gen_dep") \
            --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
            --env "BASE=$BASE" --env "CONFIG=$CONFIG" \
            --env "SET=$GEN_SET --set detection.human_text=$DOM_NULL" >/dev/null
          NJOBS=$((NJOBS+1))
        else NSKIP=$((NSKIP+1)); fi

        # Attacks + detection + batched quality
        mapfile -t ATKS < <(_gen_attacks "$MASK" "$SEG")
        QB_DIRS=(); QB_DEPS=()
        for entry in "${ATKS[@]}"; do
          label=${entry%%|*}; atkset=${entry#*|}
          SAVE_DIR="$ARM_DIR/$label"

          ax=$(has_glob "$SAVE_DIR/data*.arrow")
          dx=$(is_file "$SAVE_DIR/results.csv")
          qx=$(is_file "$SAVE_DIR/eval_quality.csv")
          do_att=$(( do_gen || FORCE_ATT || ax == 0 ))
          do_det=$(( do_att || FORCE_DET || dx == 0 ))
          do_qua=$(( do_att || FORCE_EVAL || qx == 0 ))

          atk_id=""
          if (( do_att )); then
            atk_id=$(enqueue "$J/_attack.sh" --workdir "$W" \
              --name "att-${MTAG}-${DOM}${SHARD}-${ARM}-${label}" --group "$GROUP" \
              $(after_args "$gen_dep") \
              --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
              --env "BASE=$WM_DIR" --env "CONFIG=config/presets/sentence_none.yaml" \
              --env "SET=--set io.output_dir=$SAVE_DIR $atkset")
            NJOBS=$((NJOBS+1))
          else NSKIP=$((NSKIP+1)); fi

          if (( do_det )); then
            enqueue "$J/_detect.sh" --workdir "$W" \
              --name "det-${MTAG}-${DOM}${SHARD}-${ARM}-${label}" --group "$GROUP" --vram 8G \
              $(after_args "$gen_dep" "$atk_id") \
              --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
              --env "BASE=$BASE" --env "CONFIG=$CONFIG" \
              --env "SET=--set generation.model=$MODEL --set generation.num_candidates=$NUM_CANDIDATES --set io.target=attack --set io.output_dir=$SAVE_DIR --set detection.wm_data_path=$WM_DIR --set detection.human_text=$DOM_NULL" >/dev/null
            NJOBS=$((NJOBS+1))
          else NSKIP=$((NSKIP+1)); fi

          if (( do_qua )); then
            QB_DIRS+=("$SAVE_DIR"); [[ -n "$atk_id" ]] && QB_DEPS+=("$atk_id")
          else NSKIP=$((NSKIP+1)); fi
        done

        if (( ${#QB_DIRS[@]} )); then
          enqueue "$J/_quality_batch.sh" --workdir "$W" \
            --name "qual-att-${MTAG}-${DOM}${SHARD}-${ARM}" --group "$GROUP" --exclusive \
            $(after_args "${QB_DEPS[@]}") \
            --env "HF_HOME=/scratch/a2diaa/semstamp2/huggingface_cache" \
            --env "DIRS=${QB_DIRS[*]}" --env "CONFIG=$CONFIG" \
            --env "SET=--set quality.reference=$WM_DIR --set quality.judge_model=$JUDGE --set quality.corpus=$CORPUS" \
            "${force_env[@]}" >/dev/null
          NJOBS=$((NJOBS+1))
        fi
      done
    done
  done
done

print_footer "Generalization grid: $NJOBS jobs queued, $NSKIP stages skipped"
