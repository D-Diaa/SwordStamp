#!/usr/bin/env python3
"""Compute per-domain 1,024-doc human null z-scores for Table 8 and Table 9.

Uses the same length-matched human truncation and detectors as
``watermarking.detect`` to score ``k-SemStamp`` and ``k-SwordStamp`` on the
disjoint 1,024-document human calibration splits for C4 and BookSum,
writing ``ood_human_scores.npz`` for ``export_generalization_budget.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from config.loader import load_config  # noqa: E402
from segmentation import DEFAULT_BACKEND, DEFAULT_TYPE, Segmenter  # noqa: E402
from watermarking.detect import (  # noqa: E402
    run_detection,
    setup_detector,
    truncate_to_generation_budget,
)

SCHEMES = (
    ("k-SemStamp", "config/presets/sentence_kmeans_context_rejection.yaml"),
    ("k-SwordStamp", "config/presets/semspan_kmeans_fixed_diverse_best-of-n.yaml"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/resubmission/ood_fpr")
    )
    parser.add_argument("--n-eval", type=int, default=1024)
    parser.add_argument(
        "--model-for-truncation", type=str, default="meta-llama/Llama-3.1-8B"
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_for_truncation)
    sent_seg = Segmenter(DEFAULT_TYPE, DEFAULT_BACKEND)

    c4_ds = load_from_disk(str(args.data_root / "c4-human-def"))
    bs_ds = load_from_disk(str(args.data_root / "booksum-human-def"))

    # Keep the exact 1,024-doc slices used for Table 8 and Table 9 calibration
    # (the 341 offset skips the prefix originally reserved during data setup).
    raw_corpora = {
        "c4_cal_1024": list(c4_ds["text"][: args.n_eval]),
        "booksum_heldout": list(bs_ds["text"][341 : 341 + args.n_eval]),
    }

    scores_out: dict[str, dict[str, np.ndarray]] = {}
    cache_dir = args.out_dir / "schemes"
    cache_dir.mkdir(parents=True, exist_ok=True)
    trunc_cache: dict[tuple, dict[str, list[str]]] = {}

    for scheme_name, preset_path in SCHEMES:
        print(f"\n=== Scheme: {scheme_name} ({preset_path}) ===", flush=True)
        scheme_cache = cache_dir / f"{scheme_name}.npz"
        scheme_scores: dict[str, np.ndarray] = {}
        if scheme_cache.exists():
            loaded = np.load(scheme_cache)
            if all(k in loaded.files for k in raw_corpora):
                print(f"  [cache hit] {scheme_cache}", flush=True)
                scheme_scores = {k: loaded[k].astype(float) for k in raw_corpora}

        if not scheme_scores:
            cfg = load_config([str(REPO_ROOT / preset_path)])
            detect_fn, _mode, encoder = setup_detector(cfg)
            segmenter = Segmenter.from_sentence_transformer(
                cfg.segmentation.type,
                cfg.segmentation.backend,
                encoder,
                cfg.watermark.embedder,
                semcut_max_words=cfg.segmentation.semcut_max_words,
                semcut_window=cfg.segmentation.semcut_window,
            )
            seg_key = (
                cfg.segmentation.type,
                cfg.segmentation.backend,
                cfg.segmentation.semcut_max_words,
                cfg.segmentation.semcut_window,
            )
            if seg_key not in trunc_cache:
                trunc_cache[seg_key] = {
                    cname: [
                        truncate_to_generation_budget(
                            t,
                            sent_seg,
                            segmenter,
                            tokenizer,
                            cfg.generation.max_new_tokens,
                        )
                        for t in texts
                    ]
                    for cname, texts in raw_corpora.items()
                }

            for cname in raw_corpora:
                trunc = trunc_cache[seg_key][cname]
                scheme_scores[cname] = np.asarray(
                    run_detection(detect_fn, trunc, f"{scheme_name}/{cname}", segmenter),
                    dtype=float,
                )

            np.savez_compressed(scheme_cache, **scheme_scores)
            del encoder
            torch.cuda.empty_cache()

        scores_out[scheme_name] = scheme_scores
        for cname, zs in scheme_scores.items():
            t1 = float(np.quantile(zs, 0.99, method="higher"))
            t5 = float(np.quantile(zs, 0.95, method="higher"))
            print(f"  {cname:20s} | n={len(zs)} | tau@1%={t1:.2f} tau@5%={t5:.2f}", flush=True)

    out_path = args.out_dir / "ood_human_scores.npz"
    np.savez_compressed(
        out_path,
        **{f"{s}__{c}": v for s, d in scores_out.items() for c, v in d.items()},
    )
    print(f"\nSaved per-domain human null scores to {out_path}")


if __name__ == "__main__":
    main()
