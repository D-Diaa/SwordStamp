#!/usr/bin/env python3
"""Provider boundary-depth and attacker-budget scaling diagnostic (Figure 12).

Quantifies the asymmetry between provider sampling (N=64) and content-pinned
no-box attacker paraphrasing (K) on the stored 1,024 C4 documents for the
k-means family:

  1. Provider boundary-depth shift across the five plotted k-means stages
     (Unwatermarked, k-SemStamp, + best-of-64, + fixed set, k-SwordStamp):
     computes exact signed boundary depth d(u) on every scored unit.
  2. Attacker budget scaling across K in {1, 2, 4, 8, 16, 32, 64} for no-box
     EDA-S on k-SemStamp and k-SwordStamp at 5% FPR and q >= 0.90:
       - raw evasion Pr[z <= tau]
       - quality-pass rate among evaders Pr[q >= 0.90 | z <= tau]
       - net q-gated ASR Pr[z <= tau & q >= 0.90]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from config.loader import load_config  # noqa: E402
from segmentation import Segmenter  # noqa: E402
from watermarking.primitives import (  # noqa: E402
    compute_kmeans_margins,
    get_cluster_id,
    get_cluster_mask,
    hash_key,
)

DEFAULT_SHARDS = ("c4-val-def-256", "c4-val-def-256b", "c4-val-def-512")

PROVIDER_CELLS = (
    # (label, preset, rel_watermarked_dir)
    ("Unwatermarked (k-means ref)", "config/presets/sentence_kmeans_context_rejection.yaml", "none/sentence-nltk"),
    ("k-SemStamp (rej, N=64)", "config/presets/sentence_kmeans_context_rejection.yaml", "kmeans/context/rejection/sentence-nltk/candidates-64/watermarked"),
    ("k-SemStamp + best-of-64", "config/presets/sentence_kmeans_context_best-of-n.yaml", "kmeans/context/best-of-n/sentence-nltk/candidates-64/watermarked"),
    ("k-SemStamp + fixed + best-of-64", "config/presets/sentence_kmeans_fixed_best-of-n.yaml", "kmeans/fixed/best-of-n/sentence-nltk/candidates-64/watermarked"),
    ("k-SwordStamp (semspan, N=64)", "config/presets/semspan_kmeans_fixed_diverse_best-of-n.yaml", "kmeans/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64/watermarked"),
)

FPR5_THRESH = {
    ("kmeans", "context", "rejection", "sentence-nltk"): 1.76,
    ("kmeans", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5"): 2.40,
}


def _signed_depths_for_cell(
    texts: list[str], cfg, kmeans_embedder, cluster_centers, segmenter
) -> np.ndarray:
    """Compute signed k-means boundary depth d(u) for every scored unit in ``texts``."""
    wm = cfg.watermark
    is_fixed = "_fixed" in (wm.mode or "")
    key = wm.hash_key if wm.hash_key is not None else hash_key
    signed_all: list[float] = []

    fixed_mask = (
        set(
            get_cluster_mask(
                get_cluster_id(wm.secret_message, cluster_centers, kmeans_embedder),
                wm.sp_dim,
                wm.lmbd,
                key=key,
            ).tolist()
        )
        if is_fixed
        else None
    )
    for txt in texts:
        units = segmenter.segment(txt)
        if not units:
            continue
        norms = [u.normalized for u in units]
        margins_t, cids_t = compute_kmeans_margins(norms, kmeans_embedder, cluster_centers)
        margins = margins_t.tolist()
        cids = cids_t.tolist()
        if is_fixed:
            for cid, m in zip(cids, margins):
                signed_all.append(float(m) if cid in fixed_mask else -float(m))
        else:
            if len(units) < 2:
                continue
            mask = set(get_cluster_mask(cids_t[0], wm.sp_dim, wm.lmbd, key=key).tolist())
            for idx_u, (cid, m) in enumerate(zip(cids[1:], margins[1:]), start=1):
                signed_all.append(float(m) if cid in mask else -float(m))
                mask = set(get_cluster_mask(cids_t[idx_u], wm.sp_dim, wm.lmbd, key=key).tolist())

    return np.asarray(signed_all, dtype=float)


def _summarize_depths(label: str, family: str, depths: np.ndarray) -> dict[str, object]:
    pos = depths[depths > 0]
    row = {
        "cell": label,
        "family": family,
        "n_units": int(len(depths)),
        "hit_rate": float((depths > 0).mean()),
        "signed_mean": float(depths.mean()),
        "signed_median": float(np.median(depths)),
        "signed_p25": float(np.percentile(depths, 25)),
        "signed_p75": float(np.percentile(depths, 75)),
        "signed_p90": float(np.percentile(depths, 90)),
        "green_depth_mean": float(pos.mean()) if len(pos) else float("nan"),
        "green_depth_median": float(np.median(pos)) if len(pos) else float("nan"),
        "green_depth_p75": float(np.percentile(pos, 75)) if len(pos) else float("nan"),
        "green_depth_p90": float(np.percentile(pos, 90)) if len(pos) else float("nan"),
        "frac_gt_0.05": float((depths > 0.05).mean()),
        "frac_gt_0.10": float((depths > 0.10).mean()),
        "frac_gt_0.15": float((depths > 0.15).mean()),
        "frac_gt_0.20": float((depths > 0.20).mean()),
    }
    return row


def _analyze_attacker_k_curves(per_sample_path: Path) -> list[dict[str, object]]:
    df = pd.read_parquet(per_sample_path)
    if "generation_num_candidates" in df.columns:
        df = df[df["generation_num_candidates"].isna() | (df["generation_num_candidates"] == 64)]

    targets = [
        ("k-SemStamp", "kmeans", "context", "rejection", "sentence-nltk", "adaptive", "positional", "sentence-nltk"),
        ("k-SwordStamp", "kmeans", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5", "adaptive", "bag", "semspan-nltk-max15-win5"),
    ]

    rows: list[dict[str, object]] = []
    for label, fam, mask, samp, seg, af, anc, aseg in targets:
        sub = df[
            (df["family"] == fam)
            & (df["mask"] == mask)
            & (df["sampling"] == samp)
            & (df["segmentation"] == seg)
            & (df["attack_family"] == af)
            & (df["anchor"] == anc)
        ]
        if aseg is not None and "attacker_seg" in sub.columns:
            m = sub[sub["attacker_seg"] == aseg]
            if len(m):
                sub = m
        if not len(sub):
            continue

        thresh = FPR5_THRESH[(fam, mask, samp, seg)]
        for K, g in sorted(sub.groupby("K"), key=lambda x: x[0]):
            evaded = g["evades_at5"].astype(bool) if "evades_at5" in g.columns else (g["z"] <= thresh)
            q90 = g["llm_judge"] >= 0.90
            raw_ev = float(evaded.mean())
            asr90 = float((evaded & q90).mean())
            qpass_given_ev = float(q90[evaded].mean()) if evaded.any() else float("nan")
            mean_q_all = float(g["llm_judge"].mean())
            mean_q_ev = float(g.loc[evaded, "llm_judge"].mean()) if evaded.any() else float("nan")

            rows.append({
                "scheme": label,
                "attack_type": "EDA-S (no-box)",
                "K": int(K),
                "n_docs": len(g),
                "raw_evasion_fpr5": raw_ev,
                "asr_q90_fpr5": asr90,
                "qpass_given_evaded": qpass_given_ev,
                "mean_q_all": mean_q_all,
                "mean_q_evaded": mean_q_ev,
            })
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("/home/a2diaa/repos/SemStamp2.0/results/c4-val-def-1024-pooled-n64"),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/resubmission/asymmetry_diagnostic")
    )
    parser.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    depths_csv = args.out_dir / "provider_boundary_depths.csv"
    expected_labels = [label for label, _, _ in PROVIDER_CELLS]
    depth_rows: list[dict[str, object]] = []
    if depths_csv.exists():
        cached_df = pd.read_csv(depths_csv)
        if set(expected_labels).issubset(set(cached_df["cell"])):
            print(f"=== Part 1: Reusing cached {depths_csv} ===", flush=True)
            by_cell = {r["cell"]: r for r in cached_df.to_dict(orient="records")}
            depth_rows = [by_cell[label] for label in expected_labels]

    if not depth_rows:
        print("=== Part 1: Provider signed boundary depth d(u) across 1,024 C4 docs (k-means) ===", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        kmeans_embedder = SentenceTransformer("AbeHou/SemStamp-c4-sbert").to(device)
        kmeans_embedder.eval()
        cc_cache: dict[str, torch.Tensor] = {}

        for label, preset_path, rel_wm in PROVIDER_CELLS:
            cfg = load_config([str(REPO_ROOT / preset_path)])
            texts = []
            missing = False
            for shard in args.shards:
                wm_dir = args.data_root / shard / rel_wm
                if not wm_dir.exists():
                    print(f"  [WARN] missing {wm_dir}; skipping {label}")
                    missing = True
                    break
                texts.extend(load_from_disk(str(wm_dir))["text"])
            if missing:
                continue

            segmenter = Segmenter.from_sentence_transformer(
                cfg.segmentation.type,
                cfg.segmentation.backend,
                kmeans_embedder,
                cfg.watermark.embedder,
                semcut_max_words=cfg.segmentation.semcut_max_words,
                semcut_window=cfg.segmentation.semcut_window,
            )
            cc_path = cfg.watermark.cc_path
            if cc_path not in cc_cache:
                cc_cache[cc_path] = torch.load(cc_path, map_location=device)
            cc = cc_cache[cc_path]

            depths = _signed_depths_for_cell(
                texts, cfg, kmeans_embedder, cc, segmenter
            )
            row = _summarize_depths(label, "kmeans", depths)
            depth_rows.append(row)
            print(
                f"  {label:32s} | units={row['n_units']:5d} | hit={row['hit_rate']*100:5.1f}% | "
                f"signed med={row['signed_median']:+.4f} (p75={row['signed_p75']:+.4f}) | "
                f"green med={row['green_depth_median']:.4f} (p90={row['green_depth_p90']:.4f}) | "
                f">0.10={row['frac_gt_0.10']*100:4.1f}% >0.15={row['frac_gt_0.15']*100:4.1f}%",
                flush=True,
            )

        _write_csv(depths_csv, depth_rows)

    print("\n=== Part 2: No-box EDA-S budget scaling (k-means) ===", flush=True)
    k_rows = _analyze_attacker_k_curves(args.bundle_dir / "per_sample.parquet")
    _write_csv(args.out_dir / "attacker_k_marginal_yield.csv", k_rows)
    for r in k_rows:
        print(
            f"  {r['scheme']:12s} | K={r['K']:2d} | "
            f"raw_ev={r['raw_evasion_fpr5']*100:5.1f}% | qpass|ev={r['qpass_given_evaded']*100:5.1f}% | "
            f"ASR@90={r['asr_q90_fpr5']*100:5.1f}% | mean_q(ev)={r['mean_q_evaded']*100:5.1f}%",
            flush=True,
        )

    (args.out_dir / "asymmetry_diagnostic.json").write_text(
        json.dumps(
            {
                "provider_depths": depth_rows,
                "attacker_k_curves": k_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved asymmetry diagnostics to {args.out_dir}")


if __name__ == "__main__":
    main()
