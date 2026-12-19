#!/usr/bin/env python3
"""Evaluate intrinsic fidelity (llm_quality) on strongest attacked passages.

Runs the exact same Qwen3-32B intrinsic fidelity rubric used on clean
generations (fluency, coherence, relevance, informativeness; 3 seeds) over the
strongest DIPPER and EDA-S attacked outputs for the 4 core schemes
(SemStamp, k-SemStamp, SwordStamp, k-SwordStamp) across the C4 shards, writing
``attacked_fidelity_per_sample.parquet`` for ``export_generalization_budget.py``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from config.schema import QualityConfig  # noqa: E402
from quality.evaluator import evaluate_llm_judge_metrics  # noqa: E402
from quality.metrics import build_llm_judge_pipe  # noqa: E402

DEFAULT_SHARDS = ("c4-val-def-256", "c4-val-def-256b", "c4-val-def-512")

# (scheme_label, attack_label, rel_attack_dir, judge_len_prompt, z_file)
HEADLINE_ATTACK_CELLS = (
    (
        "SemStamp",
        "DIPPER (l20,o40)",
        "lsh/context/rejection/sentence-nltk/candidates-64/dipper-lex20-order40",
        32,
        "para_z_scores.npy",
    ),
    (
        "SemStamp",
        "EDA-S (K=16)",
        "lsh/context/rejection/sentence-nltk/candidates-64/adaptive-Qwen2.5-3B-Instruct-standard-K16-min-surr=bge",
        32,
        "para_z_scores.npy",
    ),
    (
        "k-SemStamp",
        "DIPPER (l20,o80)",
        "kmeans/context/rejection/sentence-nltk/candidates-64/dipper-lex20-order80",
        32,
        "para_z_scores.npy",
    ),
    (
        "k-SemStamp",
        "EDA-S (K=16)",
        "kmeans/context/rejection/sentence-nltk/candidates-64/adaptive-Qwen2.5-3B-Instruct-standard-K16-min-surr=bge",
        32,
        "para_z_scores.npy",
    ),
    (
        "SwordStamp",
        "DIPPER (l40,o20)",
        "lsh/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64/dipper-lex40-order20",
        32,
        "para_z_scores.npy",
    ),
    (
        "SwordStamp",
        "EDA-S (K=16)",
        "lsh/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64/adaptive-Qwen2.5-3B-Instruct-standard-K16-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5",
        32,
        "para_z_scores.npy",
    ),
    (
        "k-SwordStamp",
        "DIPPER (l40,o20)",
        "kmeans/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64/dipper-lex40-order20",
        32,
        "para_z_scores.npy",
    ),
    (
        "k-SwordStamp",
        "EDA-S (K=8)",
        "kmeans/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64/adaptive-Qwen2.5-3B-Instruct-standard-K8-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5",
        32,
        "para_z_scores.npy",
    ),
)

# Paper 5% FPR thresholds from tables/data/costs.tex
FPR5_THRESHOLDS = {
    "SemStamp": 2.12,
    "k-SemStamp": 1.76,
    "SwordStamp": 2.49,
    "k-SwordStamp": 2.40,
}


def _load_existing_npz(att_dir: Path, n: int) -> dict[str, np.ndarray]:
    npz_path = att_dir / "eval_quality_per_sample.npz"
    out: dict[str, np.ndarray] = {}
    if npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        aliases = {
            "llm_judge_per_sample": ("llm_judge_per_sample", "llm_judge"),
            "anchor_reorder_per_sample": ("anchor_reorder_per_sample", "anchor_reorder"),
            "anchor_reseg_per_sample": ("anchor_reseg_per_sample", "anchor_reseg"),
            "rouge1_per_sample": ("rouge1_per_sample", "rouge1"),
            "gen_ppl_per_sample": ("gen_ppl_per_sample", "gen_ppl"),
        }
        for canonical, candidates in aliases.items():
            for key in candidates:
                if key in data:
                    arr = np.asarray(data[key], dtype=float)
                    if len(arr) == n:
                        out[canonical] = arr
                        break
    return out


def _load_z(att_dir: Path, z_file: str, n: int) -> np.ndarray:
    cand_paths = [
        att_dir / z_file,
        att_dir / "para_z_scores.npy",
        att_dir / "detect" / "z_scores.npy",
        att_dir / "z_scores_text.npy",
        att_dir / "z_scores.npy",
    ]
    for p in cand_paths:
        if p.exists():
            arr = np.load(p).astype(float)
            if len(arr) == n:
                return arr
    return np.full(n, np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/resubmission/attacked_fidelity")
    )
    parser.add_argument("--judge-model", type=str, default="Qwen/Qwen3-32B")
    parser.add_argument("--judge-repeats", type=int, default=3)
    parser.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    parser.add_argument("--vllm-utilization", type=float, default=0.9)
    parser.add_argument(
        "--force", action="store_true", help="Re-score cells even if cached parquet exists."
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cells"
    cache_dir.mkdir(parents=True, exist_ok=True)

    judge_pipe = None
    all_frames: list[pd.DataFrame] = []

    try:
        for scheme, attack_label, rel_dir, len_prompt, z_file in HEADLINE_ATTACK_CELLS:
            slug = f"{scheme}_{attack_label}".replace(" ", "_").replace("(", "").replace(")", "").replace(",", "_").replace("=", "")
            cell_parquet = cache_dir / f"{slug}.parquet"

            if cell_parquet.exists() and not args.force:
                cached = pd.read_parquet(cell_parquet)
                if cached["llm_judge"].isna().all():
                    print(f"[backfill aux] {scheme} | {attack_label} -> {cell_parquet}")
                    z_vals_bf: list[np.ndarray] = []
                    aux_bf: dict[str, list[np.ndarray]] = {
                        "llm_judge_per_sample": [],
                        "anchor_reorder_per_sample": [],
                        "anchor_reseg_per_sample": [],
                        "rouge1_per_sample": [],
                        "gen_ppl_per_sample": [],
                    }
                    ok_bf = True
                    for shard in args.shards:
                        att_dir = args.data_root / shard / rel_dir
                        if not att_dir.exists():
                            ok_bf = False
                            break
                        n = len(load_from_disk(str(att_dir)))
                        z_vals_bf.append(_load_z(att_dir, z_file, n))
                        npz = _load_existing_npz(att_dir, n)
                        for k in aux_bf:
                            aux_bf[k].append(npz.get(k, np.full(n, np.nan)))
                    if ok_bf and len(np.concatenate(z_vals_bf)) == len(cached):
                        z_arr = np.concatenate(z_vals_bf)
                        cached["z_score"] = z_arr
                        cached["evaded_fpr5"] = z_arr <= FPR5_THRESHOLDS[scheme]
                        cached["llm_judge"] = np.concatenate(aux_bf["llm_judge_per_sample"])
                        cached["r_order"] = np.concatenate(aux_bf["anchor_reorder_per_sample"])
                        cached["r_seg"] = np.concatenate(aux_bf["anchor_reseg_per_sample"])
                        cached["r_word"] = 1.0 - np.concatenate(aux_bf["rouge1_per_sample"])
                        cached["gen_ppl"] = np.concatenate(aux_bf["gen_ppl_per_sample"])
                        cached.to_parquet(cell_parquet, index=False)
                else:
                    print(f"[cache hit] {scheme} | {attack_label} -> {cell_parquet}")
                all_frames.append(cached)
                continue

            para_texts: list[str] = []
            orig_texts: list[str] = []
            shard_tags: list[str] = []
            doc_indices: list[int] = []
            z_vals: list[np.ndarray] = []
            aux_cols: dict[str, list[np.ndarray]] = {
                "llm_judge_per_sample": [],
                "anchor_reorder_per_sample": [],
                "anchor_reseg_per_sample": [],
                "rouge1_per_sample": [],
                "gen_ppl_per_sample": [],
            }

            missing = False
            for shard in args.shards:
                att_dir = args.data_root / shard / rel_dir
                if not att_dir.exists():
                    print(f"[WARN] Missing {att_dir}; skipping {scheme} | {attack_label}")
                    missing = True
                    break
                ds = load_from_disk(str(att_dir))
                n = len(ds)
                para_texts.extend(ds["para_text"])
                orig_texts.extend(ds["text"])
                shard_tags.extend([shard] * n)
                doc_indices.extend(range(n))
                z_vals.append(_load_z(att_dir, z_file, n))
                npz = _load_existing_npz(att_dir, n)
                for k in aux_cols:
                    aux_cols[k].append(npz.get(k, np.full(n, np.nan)))

            if missing:
                continue

            if judge_pipe is None:
                print(f"Loading vLLM judge {args.judge_model}...")
                judge_pipe = build_llm_judge_pipe(
                    args.judge_model, gpu_memory_utilization=args.vllm_utilization
                )

            qcfg = QualityConfig(
                judge_model=args.judge_model,
                judge_repeats=args.judge_repeats,
                judge_len_prompt=len_prompt,
            )
            print(f"\nScoring {scheme} | {attack_label} ({len(para_texts)} docs, len_prompt={len_prompt})...")
            res = evaluate_llm_judge_metrics(
                gens=para_texts,
                orig_wm_texts=orig_texts,
                qcfg=qcfg,
                judge_pipe=judge_pipe,
                eval_intrinsic=True,
                eval_pairwise=False,
            )

            z_arr = np.concatenate(z_vals)
            thresh5 = FPR5_THRESHOLDS[scheme]
            df = pd.DataFrame({
                "scheme": scheme,
                "attack": attack_label,
                "shard": shard_tags,
                "doc_idx": doc_indices,
                "z_score": z_arr,
                "evaded_fpr5": z_arr <= thresh5,
                "llm_judge": np.concatenate(aux_cols["llm_judge_per_sample"]),
                "llm_quality": np.asarray(res["llm_quality_per_sample"], dtype=float),
                "fluency": np.asarray(res["llm_quality_fluency_per_sample"], dtype=float),
                "coherence": np.asarray(res["llm_quality_coherence_per_sample"], dtype=float),
                "relevance": np.asarray(res["llm_quality_relevance_per_sample"], dtype=float),
                "informativeness": np.asarray(res["llm_quality_informativeness_per_sample"], dtype=float),
                "r_order": np.concatenate(aux_cols["anchor_reorder_per_sample"]),
                "r_seg": np.concatenate(aux_cols["anchor_reseg_per_sample"]),
                "r_word": 1.0 - np.concatenate(aux_cols["rouge1_per_sample"]),
                "gen_ppl": np.concatenate(aux_cols["gen_ppl_per_sample"]),
            })
            df.to_parquet(cell_parquet, index=False)
            all_frames.append(df)
    finally:
        if judge_pipe is not None:
            del judge_pipe
            gc.collect()
            torch.cuda.empty_cache()

    if not all_frames:
        raise RuntimeError("No attacked cells were evaluated.")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_parquet(args.out_dir / "attacked_fidelity_per_sample.parquet", index=False)

    summary_rows = []
    for (scheme, attack), g in combined.groupby(["scheme", "attack"], sort=False):
        q90_ev = g[g["evaded_fpr5"] & (g["llm_judge"] >= 0.90)]

        row = {
            "scheme": scheme,
            "attack": attack,
            "n_docs": len(g),
            "llm_judge_mean": float(g["llm_judge"].mean()),
            "llm_quality_mean": float(g["llm_quality"].mean()),
            "fluency_mean": float(g["fluency"].mean()),
            "coherence_mean": float(g["coherence"].mean()),
            "relevance_mean": float(g["relevance"].mean()),
            "informativeness_mean": float(g["informativeness"].mean()),
            "q90_evaded_n": len(q90_ev),
            "asr_q90": len(q90_ev) / len(g),
            "evaded_quality_mean": float(g.loc[g["evaded_fpr5"], "llm_quality"].mean()) if g["evaded_fpr5"].any() else float("nan"),
            "asr_q90_and_fid75": float(((g["evaded_fpr5"]) & (g["llm_judge"] >= 0.90) & (g["llm_quality"] >= 0.75)).mean()),
        }
        summary_rows.append(row)
        print(
            f"{scheme:12s} | {attack:16s} | q={row['llm_judge_mean']*100:5.1f}% "
            f"fid={row['llm_quality_mean']*100:5.1f}% (ev={row['evaded_quality_mean']*100:5.1f}%) | "
            f"ASR(q90)={row['asr_q90']*100:4.1f}% -> (fid>=75)={row['asr_q90_and_fid75']*100:4.1f}%"
        )

    csv_path = args.out_dir / "attacked_fidelity_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (args.out_dir / "attacked_fidelity_summary.json").write_text(
        json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved summary to {csv_path}")


if __name__ == "__main__":
    main()
