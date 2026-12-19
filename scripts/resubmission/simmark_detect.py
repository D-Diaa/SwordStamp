#!/usr/bin/env python3
"""Cosine-SimMark detection & empirical FPR calibration bridge.

Calls the unmodified upstream ``external/SimMark/detection.py`` functions
(``calculate_embeddings``, ``calc_dist``, ``detect``, ``DummyPCA``) on an HF
dataset (clean ``text`` or attacked ``para_text``), computes ``gamma`` and
empirical 1%/5% FPR thresholds on ``human_n`` C4 human documents truncated to
``human_max_sentences`` (matching SAMark/PMark/AliMark), and writes
pipeline-compatible ``z_scores.npy`` and ``results.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
SIMMARK_ROOT = REPO_ROOT / "external" / "SimMark"

INSTRUCTION_COSINE = "Represent the sentence for cosine similarity:"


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
    return " ".join(sents[:max_sentences])


def _score_corpus(
    texts: list[str],
    embedder: SentenceTransformer,
    detect_fn,
    calc_emb_fn,
    pca_model,
    gamma: float,
    interval: tuple[float, float],
    soft_k: int,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    embs = calc_emb_fn(texts, embedder, instruction=INSTRUCTION_COSINE, fix_space=True)
    scores = []
    for txt, emb in zip(texts, embs):
        sents = sent_tokenize(txt)
        if len(sents) < 2:
            scores.append(0.0)
            continue
        z = detect_fn(
            sents,
            mode="cosine",
            embeddings=emb,
            pca_model=pca_model,
            gamma=gamma,
            skip_count=1,
            alt_sent=False,
            fix_space=True,
            whole_interval=interval,
            verbose=False,
            K=soft_k,
        )
        scores.append(float(z) if np.isfinite(z) else 0.0)
    elapsed = time.perf_counter() - t0
    return np.asarray(scores, dtype=float), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--embedder", type=str, default="hkunlp/instructor-large")
    parser.add_argument("--a", type=float, default=0.68)
    parser.add_argument("--b", type=float, default=0.76)
    parser.add_argument("--K", type=int, default=250)
    parser.add_argument("--human-text", type=Path, default=Path("data/c4-human-def"))
    parser.add_argument("--human-n", type=int, default=1024)
    parser.add_argument("--human-max-sentences", type=int, default=12)
    parser.add_argument("--null-cache", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    out_dir = (args.output_dir or (args.hf_dataset / "detect")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(SIMMARK_ROOT))
    from detection import DummyPCA, calc_dist, calculate_embeddings, detect  # noqa: E402

    embedder = SentenceTransformer(args.embedder, device=args.device)
    pca_model = DummyPCA()
    interval = (args.a, args.b)

    null_cache = args.null_cache or (
        out_dir / f"human_null_cos_{args.a}_{args.b}_K{args.K}_n{args.human_n}.npz"
    )
    if null_cache.exists():
        cached = np.load(null_cache)
        human_scores = cached["scores"]
        gamma = float(cached["gamma"])
        human_ms = float(cached["mean_detect_ms"])
        print(
            f"Loaded cached SimMark null ({len(human_scores)} docs, gamma={gamma:.4f}) "
            f"from {null_cache}"
        )
    else:
        hds = load_from_disk(str(args.human_text))
        human_texts = [
            _truncate_sentences(t, args.human_max_sentences)
            for t in list(hds["text"][: args.human_n])
        ]
        t0 = time.perf_counter()
        h_embs = calculate_embeddings(
            human_texts, embedder, instruction=INSTRUCTION_COSINE, fix_space=True
        )
        # Empirical human-pair acceptance probability gamma (verbatim from detection.py)
        pair_dists: list[float] = []
        for txt, emb in zip(human_texts, h_embs):
            sents = sent_tokenize(txt)
            if len(sents) >= 2:
                pair_dists.extend(calc_dist(sents, "cosine", emb, pca_model))
        arr = np.asarray(pair_dists, dtype=float)
        counts, bins = np.histogram(arr, bins=1000)
        bin_centers = (bins[:-1] + bins[1:]) / 2.0
        mask = (bin_centers >= args.a) & (bin_centers <= args.b)
        gamma = float(np.sum(counts[mask]) / max(1, len(arr)))
        print(f"SimMark human gamma in [{args.a}, {args.b}]: {gamma:.4f} ({len(arr)} pairs)")

        hz = []
        for txt, emb in zip(human_texts, h_embs):
            sents = sent_tokenize(txt)
            if len(sents) < 2:
                hz.append(0.0)
                continue
            z = detect(
                sents,
                mode="cosine",
                embeddings=emb,
                pca_model=pca_model,
                gamma=gamma,
                skip_count=1,
                alt_sent=False,
                fix_space=True,
                whole_interval=interval,
                verbose=False,
                K=args.K,
            )
            hz.append(float(z) if np.isfinite(z) else 0.0)
        human_scores = np.asarray(hz, dtype=float)
        human_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(human_texts))
        null_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            null_cache,
            scores=human_scores,
            gamma=np.asarray(gamma),
            mean_detect_ms=np.asarray(human_ms),
        )
        print(f"Saved SimMark human null cache -> {null_cache}")

    ds = load_from_disk(str(args.hf_dataset))
    col = "para_text" if "para_text" in ds.column_names else "text"
    eval_texts = [t.strip() for t in ds[col]]

    scores, elapsed = _score_corpus(
        eval_texts, embedder, detect, calculate_embeddings, pca_model, gamma, interval, args.K
    )
    mean_ms = elapsed * 1000.0 / max(1, len(eval_texts))

    np.save(out_dir / "z_scores.npy", scores)
    np.save(out_dir / "human_z_scores.npy", human_scores)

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
            "gamma": round(gamma, 6),
            "n": len(scores),
            "n_null": len(human_scores),
            "mean_z": round(float(np.mean(scores)), 6),
            "human_mean_z": round(float(np.mean(human_scores)), 6),
            "mean_detect_ms": round(mean_ms, 3),
            "mean_human_detect_ms": round(human_ms, 3),
        })

    for fname in ("results.csv", "results_full.csv"):
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
