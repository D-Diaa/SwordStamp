#!/usr/bin/env python3
"""Measure semspan unit recovery under controlled merge/split edits (Figure 11).

Compares semantic-span segmentation (``semspan``) against ``sentence-nltk`` on
the stored clean and merge/split-attacked documents across all shards, reporting:
  - exact unit recovery rate
  - paired normalized z-score retention from stored detector scores
  - document-bootstrap 95% confidence intervals
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from segmentation import Segmenter  # noqa: E402

_WORD_NORM_RE = re.compile(r"[^\w]+")

DEFAULT_SHARDS = ("c4-val-def-256", "c4-val-def-256b", "c4-val-def-512")
DEFAULT_SCHEMES = (
    ("SwordStamp", "lsh/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64"),
    ("k-SwordStamp", "kmeans/fixed_diverse/best-of-n/semspan-spacy-max15-win5/candidates-64"),
)
DEFAULT_OPS = (
    ("unchanged", 0.0, None),
    ("merge_adjacent", 0.2, "merge_adjacent-ratio=0.2"),
    ("merge_adjacent", 0.5, "merge_adjacent-ratio=0.5"),
    ("merge_adjacent", 1.0, "merge_adjacent-ratio=1.0"),
    ("split_midpoint", 0.2, "split_midpoint-ratio=0.2"),
    ("split_midpoint", 0.5, "split_midpoint-ratio=0.5"),
    ("split_midpoint", 1.0, "split_midpoint-ratio=1.0"),
)


def _norm_word(w: str) -> str:
    return _WORD_NORM_RE.sub("", w).lower()


def _units_to_word_spans(units_text: Sequence[str]) -> tuple[list[tuple[int, int]], list[str]]:
    """Map segmented unit strings onto contiguous whitespace-word spans."""
    spans: list[tuple[int, int]] = []
    words: list[str] = []
    cursor = 0
    for u in units_text:
        toks = u.strip().split()
        if not toks:
            continue
        spans.append((cursor, cursor + len(toks)))
        words.extend(_norm_word(t) for t in toks)
        cursor += len(toks)
    return spans, words


def _map_spans_to_ref_coords(
    cand_spans: list[tuple[int, int]],
    ref_words: list[str],
    cand_words: list[str],
) -> tuple[list[tuple[int, int]], bool]:
    """Project candidate word spans onto reference word indices.

    When word counts match (the standard case for merge_adjacent and
    split_midpoint), coordinates are identical. Otherwise, align normalized word
    sequences via SequenceMatcher so boundaries stay comparable.
    """
    if len(ref_words) == len(cand_words):
        return cand_spans, True

    sm = difflib.SequenceMatcher(a=cand_words, b=ref_words, autojunk=False)
    # Build monotone boundary mapping cand_idx -> ref_idx
    c2r = [0] * (len(cand_words) + 1)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        span_c = i2 - i1
        span_r = j2 - j1
        if span_c == 0:
            c2r[i1] = j2
            continue
        for k in range(span_c + 1):
            c2r[i1 + k] = j1 + round(span_r * k / span_c)
    c2r[len(cand_words)] = len(ref_words)
    mapped = [(c2r[s], c2r[e]) for s, e in cand_spans if c2r[e] > c2r[s]]
    return mapped, False


def _score_doc(
    ref_spans: list[tuple[int, int]], cand_spans: list[tuple[int, int]]
) -> dict[str, int]:
    exact_units = len(set(ref_spans) & set(cand_spans))
    return {
        "n_ref_units": len(ref_spans),
        "n_cand_units": len(cand_spans),
        "exact_units": exact_units,
    }


def _aggregate_counts(rows: list[dict[str, float]]) -> dict[str, float]:
    n_ref_u = sum(r["n_ref_units"] for r in rows)
    ex_u = sum(r["exact_units"] for r in rows)
    out = {
        "exact_unit_recovery": ex_u / n_ref_u if n_ref_u > 0 else 0.0,
    }
    if "z_clean" in rows[0] and "z_att" in rows[0]:
        zc = sum(r["z_clean"] for r in rows)
        za = sum(r["z_att"] for r in rows)
        out["z_retention"] = (za / zc) if abs(zc) > 1e-12 else float("nan")
    return out


def _bootstrap_ci(
    rows: list[dict[str, float]], n_boot: int = 1000, seed: int = 42
) -> dict[str, dict[str, float]]:
    point = _aggregate_counts(rows)
    rng = np.random.default_rng(seed)
    n = len(rows)
    keys = list(point.keys())
    samples = {k: np.empty(n_boot, dtype=float) for k in keys}

    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0].keys()}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        n_ref_u = arr["n_ref_units"][idx].sum()
        ex_u = arr["exact_units"][idx].sum()
        samples["exact_unit_recovery"][b] = ex_u / n_ref_u if n_ref_u > 0 else 0.0
        if "z_retention" in samples:
            zc = arr["z_clean"][idx].sum()
            za = arr["z_att"][idx].sum()
            samples["z_retention"][b] = za / zc if abs(zc) > 1e-12 else float("nan")

    result = {}
    for k in keys:
        lo, hi = np.nanpercentile(samples[k], [2.5, 97.5])
        result[k] = {"mean": float(point[k]), "ci_low": float(lo), "ci_high": float(hi)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/resubmission/semspan_recovery")
    )
    parser.add_argument("--embedder", type=str, default="AbeHou/SemStamp-c4-sbert")
    parser.add_argument("--max-words", type=int, default=15)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--shards", nargs="+", default=list(DEFAULT_SHARDS))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    print(f"Loading encoder {args.embedder} on {device}...")
    encoder = SentenceTransformer(args.embedder, device=device)

    semspan_seg = Segmenter.from_sentence_transformer(
        "semspan",
        "spacy",
        encoder,
        args.embedder,
        semcut_max_words=args.max_words,
        semcut_window=args.window,
    )
    sent_seg = Segmenter("sentence", "nltk")

    summary_rows: list[dict[str, object]] = []
    full_json: dict[str, object] = {
        "embedder": args.embedder,
        "max_words": args.max_words,
        "window": args.window,
        "shards": list(args.shards),
        "n_boot": args.n_boot,
        "results": [],
    }

    for scheme_name, rel_cell in DEFAULT_SCHEMES:
        print(f"\n=== Scheme: {scheme_name} ({rel_cell}) ===")
        # Load clean texts and z_scores across all shards once
        clean_texts: list[str] = []
        clean_z: list[float] = []
        for shard in args.shards:
            wm_dir = args.data_root / shard / rel_cell / "watermarked"
            ds = load_from_disk(str(wm_dir))
            clean_texts.extend(ds["text"])
            clean_z.extend(np.load(wm_dir / "z_scores.npy").astype(float).tolist())
        n_docs = len(clean_texts)
        print(f"Loaded {n_docs} clean documents for {scheme_name}")

        # Segment clean texts with semspan and sentence-nltk
        ref_semspan_spans = []
        ref_semspan_words = []
        ref_sent_spans = []
        ref_sent_words = []
        for txt in clean_texts:
            sp_u = [u.display for u in semspan_seg.segment(txt)]
            spans, words = _units_to_word_spans(sp_u)
            ref_semspan_spans.append(spans)
            ref_semspan_words.append(words)

            st_u = [u.display for u in sent_seg.segment(txt)]
            s_spans, s_words = _units_to_word_spans(st_u)
            ref_sent_spans.append(s_spans)
            ref_sent_words.append(s_words)

        mean_semspan_words = float(
            np.mean([e - s for spans in ref_semspan_spans for s, e in spans])
        )
        mean_sent_words = float(
            np.mean([e - s for spans in ref_sent_spans for s, e in spans])
        )
        print(
            f"Mean unit words: semspan={mean_semspan_words:.2f}, "
            f"sentence-nltk={mean_sent_words:.2f}"
        )

        for op_name, ratio, subdir in DEFAULT_OPS:
            if subdir is None:
                att_texts = clean_texts
                att_z = clean_z
            else:
                att_texts = []
                att_z = []
                for shard in args.shards:
                    att_dir = args.data_root / shard / rel_cell / subdir
                    ds = load_from_disk(str(att_dir))
                    att_texts.extend(ds["para_text"])
                    att_z.extend(
                        np.load(att_dir / "para_z_scores.npy").astype(float).tolist()
                    )
                assert len(att_texts) == n_docs, f"Length mismatch in {subdir}"

            for seg_label in ("semspan", "sentence-nltk"):
                doc_rows: list[dict[str, float]] = []
                exact_len_matches = 0
                for idx, txt in enumerate(att_texts):
                    if seg_label == "semspan":
                        ref_sp = ref_semspan_spans[idx]
                        ref_w = ref_semspan_words[idx]
                        if subdir is None:
                            cand_sp, cand_w = ref_sp, ref_w
                        else:
                            cand_u = [u.display for u in semspan_seg.segment(txt)]
                            cand_sp, cand_w = _units_to_word_spans(cand_u)
                    else:
                        ref_sp = ref_sent_spans[idx]
                        ref_w = ref_sent_words[idx]
                        if subdir is None:
                            cand_sp, cand_w = ref_sp, ref_w
                        else:
                            cand_u = [u.display for u in sent_seg.segment(txt)]
                            cand_sp, cand_w = _units_to_word_spans(cand_u)

                    mapped_sp, exact_len = _map_spans_to_ref_coords(
                        cand_sp, ref_w, cand_w
                    )
                    if exact_len:
                        exact_len_matches += 1
                    rec = _score_doc(ref_sp, mapped_sp)
                    rec["z_clean"] = clean_z[idx]
                    rec["z_att"] = att_z[idx]
                    doc_rows.append(rec)

                stats = _bootstrap_ci(doc_rows, n_boot=args.n_boot)
                entry = {
                    "scheme": scheme_name,
                    "segmenter": seg_label,
                    "operation": op_name,
                    "ratio": ratio,
                    "n_docs": n_docs,
                    "exact_word_count_match_rate": exact_len_matches / n_docs,
                    "mean_semspan_words": mean_semspan_words,
                    "metrics": stats,
                }
                full_json["results"].append(entry)

                flat = {
                    "scheme": scheme_name,
                    "segmenter": seg_label,
                    "operation": op_name,
                    "ratio": ratio,
                    "n_docs": n_docs,
                    "exact_len_rate": exact_len_matches / n_docs,
                }
                for mname, vals in stats.items():
                    flat[f"{mname}_mean"] = vals["mean"]
                    flat[f"{mname}_ci_low"] = vals["ci_low"]
                    flat[f"{mname}_ci_high"] = vals["ci_high"]
                summary_rows.append(flat)

                print(
                    f"  {scheme_name:12s} | {seg_label:13s} | {op_name:14s} r={ratio:.1f} | "
                    f"unit_rec={stats['exact_unit_recovery']['mean']:.3f} "
                    f"[{stats['exact_unit_recovery']['ci_low']:.3f},{stats['exact_unit_recovery']['ci_high']:.3f}] | "
                    f"z_ret={stats['z_retention']['mean']:.3f}"
                )

    json_path = args.out_dir / "semspan_recovery_summary.json"
    json_path.write_text(json.dumps(full_json, indent=2) + "\n", encoding="utf-8")

    csv_path = args.out_dir / "semspan_recovery_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
