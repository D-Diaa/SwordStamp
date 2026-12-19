#!/usr/bin/env python3
"""AliMark detection & empirical FPR calibration bridge.

Runs the unmodified upstream ``AliMark.detect_watermark`` on an HF dataset
(clean ``text`` or attacked ``para_text``), calibrates empirical 5% and 1% FPR
thresholds against an independent human-null corpus (caching null scores next
to the human corpus or cell), and records per-document detection scores,
wall-clock detection latency, and restructured variant counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from nltk.tokenize import sent_tokenize
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
ALIMARK_ROOT = REPO_ROOT / "external" / "AliMark"


def calibrated_threshold(null_scores: np.ndarray, fpr_target: float) -> float:
    valid = np.asarray(null_scores, dtype=float)
    valid = valid[~np.isnan(valid)]
    return float(np.quantile(valid, 1.0 - fpr_target, method="higher"))


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    p = pos[~np.isnan(pos)]
    n = neg[~np.isnan(neg)]
    if not len(p) or not len(n):
        return float("nan")
    labels = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
    return float(roc_auc_score(labels, np.concatenate([p, n])))


def _truncate_sentences(text: str, max_sentences: int) -> str:
    sents = sent_tokenize(text.strip())
    # Match SAMark/PMark human null: first max_sentences sentences of human text
    return " ".join(sents[:max_sentences])


def _score_texts(alimark, texts: list[str], desc: str, rs_args: dict, absa_args: dict):
    scores, times, variants, nsents = [], [], [], []
    for txt in tqdm(texts, desc=desc):
        if not txt or not txt.strip():
            scores.append(0.0)
            times.append(0.0)
            variants.append(0)
            nsents.append(0)
            continue
        res = alimark.detect_watermark(txt, rs_args=rs_args, absa_args=absa_args)
        scores.append(float(res["score"]))
        times.append(float(res["time"]))
        variants.append(int(res["num_variants_evaluated"]))
        nsents.append(int(res["num_sentences_original"]))
    return (
        np.asarray(scores, dtype=float),
        np.asarray(times, dtype=float),
        np.asarray(variants, dtype=int),
        np.asarray(nsents, dtype=int),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--embedder", type=str, default="sentence-transformers/all-mpnet-base-v2"
    )
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--human-text", type=Path, default=Path("data/c4-human-def"))
    parser.add_argument("--human-n", type=int, default=1024)
    parser.add_argument("--human-max-sentences", type=int, default=12)
    parser.add_argument("--null-cache", type=Path, default=None)
    parser.add_argument("--rs-multistep", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = (args.output_dir or (args.hf_dataset / "detect")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import nltk
    nltk.download = lambda *a, **kw: True  # punkt already installed; avoid parallel zip race

    sys.path.insert(0, str(ALIMARK_ROOT))
    prev_cwd = os.getcwd()
    os.chdir(ALIMARK_ROOT)
    try:
        from watermark.alimark import AliMark  # noqa: E402

        am_args = types.SimpleNamespace(
            watermark_algorithm="AliMark",
            watermark_model="",
            watermark_embedder=args.embedder,
            watermark_embedding_dim=args.embedding_dim,
            watermark_block_size=args.block_size,
            watermark_num_next_sentence_candidates=64,
            min_new_sentences=args.human_max_sentences,
            watermark_rs_dropout=0.0,
            vllm_gpu_mem_util=0.0,
            device=args.device,
            seed=args.seed,
        )
        alimark = AliMark(am_args, load_llm=False)
    finally:
        os.chdir(prev_cwd)

    rs_args = {
        "rs_enable_merge": True,
        "rs_enable_split": True,
        "rs_dropout": 0.0,
        "rs_multistep": args.rs_multistep,
    }
    absa_args = {
        "absa_lower_ratio": 0.5,
        "absa_upper_ratio": 1.5,
        "absa_criterion": "block_edit_distance",
    }

    # Load or compute human null scores
    null_cache = args.null_cache or (
        out_dir / f"human_null_b{args.block_size}_n{args.human_n}_ms{int(args.rs_multistep)}.npz"
    )
    if null_cache.exists():
        cached = np.load(null_cache)
        human_scores = cached["scores"]
        human_times = cached["times"]
        print(f"Loaded cached AliMark human null ({len(human_scores)} docs) from {null_cache}")
    else:
        hds = load_from_disk(str(args.human_text))
        human_texts = [
            _truncate_sentences(t, args.human_max_sentences)
            for t in list(hds["text"][: args.human_n])
        ]
        human_scores, human_times, human_vars, human_ns = _score_texts(
            alimark, human_texts, "AliMark human null", rs_args, absa_args
        )
        null_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            null_cache,
            scores=human_scores,
            times=human_times,
            variants=human_vars,
            nsents=human_ns,
        )
        print(f"Saved AliMark human null cache -> {null_cache}")

    ds = load_from_disk(str(args.hf_dataset))
    col = "para_text" if "para_text" in ds.column_names else "text"
    # Score the full passage verbatim (blind to prompt boundaries) on both clean
    # and attacked datasets, matching SwordStamp and SAMark detection protocols.
    eval_texts = [t.strip() for t in ds[col]]

    scores, times, variants, nsents = _score_texts(
        alimark, eval_texts, f"AliMark detect ({col})", rs_args, absa_args
    )

    np.save(out_dir / "z_scores.npy", scores)
    np.save(out_dir / "human_z_scores.npy", human_scores)
    np.save(out_dir / "detect_times.npy", times)
    np.save(out_dir / "num_variants.npy", variants)

    rows = []
    for fpr_target in (0.01, 0.05):
        thresh = calibrated_threshold(human_scores, fpr_target)
        rows.append({
            "column": col,
            "fpr_target": fpr_target,
            "threshold": round(thresh, 6),
            "empirical_fpr": round(float(np.mean(human_scores > thresh)), 6),
            "tpr": round(float(np.mean(scores > thresh)), 6),
            "auroc": round(_auroc(scores, human_scores), 6),
            "n": len(scores),
            "n_null": len(human_scores),
            "mean_z": round(float(np.mean(scores)), 6),
            "human_mean_z": round(float(np.mean(human_scores)), 6),
            "mean_detect_ms": round(float(np.mean(times) * 1000.0), 3),
            "mean_human_detect_ms": round(float(np.mean(human_times) * 1000.0), 3),
            "mean_variants": round(float(np.mean(variants)), 2),
        })

    for fname in ("results.csv", "results_full.csv"):
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
