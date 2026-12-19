#!/usr/bin/env python3
"""Export generalization, budget-sweep, and attacked-fidelity paper data.

Matches ``visualization/compile_results.py`` and ``export_alimark_simmark.py``:
  - Thresholds: ``np.quantile(human_z, 1 - fpr, method="higher")`` (n_null=1,024,
    from ``compute_domain_nulls.py``)
  - Judge aggregation: 3-run mean reconstructed from ``*_repeats`` arrays
    (with empty-row zero override), falling back to persisted headline only if
    ``*_repeats`` arrays are absent.
  - Corpus PPL: ``exp(sum(gen_ppl_total_nll) / sum(gen_ppl_scored_tokens))``
  - Fidelity CIs: two-sided 95% Student-t CI across document means.
  - Attack success: unconditional ``(z <= thresh) & (q >= 0.90)`` over all N
    documents (matching Table 1 / Eq. 2).
  - Attacked fidelity: joins cached 3-run-mean ``llm_quality`` from
    ``results/resubmission/attacked_fidelity/attacked_fidelity_per_sample.parquet``
    against the compiled ``per_sample.parquet`` (1,024 docs pooled) so
    ``detected_at5`` and ``llm_judge`` match Table 1 exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

QUALITY_BAR = 0.90
FID_GATE = 0.75

FID_DIMS = (
    ("llm_quality_fluency", False),
    ("llm_quality_coherence", False),
    ("llm_quality_relevance", False),
    ("llm_quality_informativeness", False),
)
PRES_DIMS = (
    ("llm_judge_content_recall", False),
    ("llm_judge_detail_precision", False),
    ("llm_judge_information_injection", True),
    ("llm_judge_contradiction", True),
)

DIPPER_SHORT = (
    "dipper-l20-o20",
    "dipper-l20-o40",
    "dipper-l20-o80",
    "dipper-l40-o20",
    "dipper-l80-o20",
)
DIPPER_LONG = (
    "dipper-lex20-order20",
    "dipper-lex20-order40",
    "dipper-lex20-order80",
    "dipper-lex40-order20",
    "dipper-lex80-order20",
)
ADP_KS = (1, 2, 4, 8, 16, 32, 64)


def load_judge_3run_mean(
    npz_path: Path, headline_key: str, dims: tuple[tuple[str, bool], ...], n: int
) -> np.ndarray:
    """Reconstruct exact 3-run mean judge headline matching compile_results.py."""
    with np.load(npz_path, allow_pickle=True) as q:
        repeated = []
        for key, lower_is_better in dims:
            rkey = f"{key}_repeats"
            if rkey not in q:
                repeated = []
                break
            vals = np.asarray(q[rkey], dtype=float)
            if vals.ndim != 2 or vals.shape[1] < 3:
                repeated = []
                break
            padded = np.full((n, 3), np.nan)
            rows = min(n, vals.shape[0])
            padded[:rows, :] = vals[:rows, :3]
            repeated.append((lower_is_better, padded))

        if len(repeated) != len(dims):
            arr = np.asarray(q[headline_key], dtype=float)[:n]
            assert len(arr) == n, f"{npz_path} {headline_key} len={len(arr)} != {n}"
            return arr

        adjusted = np.stack([1.0 - v if inv else v for inv, v in repeated])
        complete = np.all(np.isfinite(adjusted), axis=0)
        overall = np.where(complete, np.mean(adjusted, axis=0), np.nan)

        if headline_key in q:
            reduced = np.asarray(q[headline_key], dtype=float)[:n]
            empty_rows = np.flatnonzero(reduced == 0.0)
            if len(empty_rows):
                all_zero = np.all(
                    np.stack([v[empty_rows] for _inv, v in repeated]) == 0.0,
                    axis=(0, 2),
                )
                overall[empty_rows[all_zero], :] = 0.0

        finite_all3 = np.all(np.isfinite(overall), axis=1)
        out = np.where(finite_all3, np.mean(overall, axis=1), np.nan)
        return out


def student_t_ci(vals: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    mean = float(v.mean())
    half = float(scipy_stats.t.ppf(0.975, df=len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return mean, mean - half, mean + half


def load_corpus_ppl(wm_dir: Path) -> float:
    csv_path = wm_dir / "eval_quality.csv"
    if csv_path.exists():
        row = next(csv.DictReader(csv_path.open(encoding="utf-8")))
        if "gen_ppl_total_nll" in row and "gen_ppl_scored_tokens" in row:
            nll = float(row["gen_ppl_total_nll"])
            tok = float(row["gen_ppl_scored_tokens"])
            if tok > 0:
                return math.exp(nll / tok)
    with np.load(wm_dir / "eval_quality_per_sample.npz", allow_pickle=True) as q:
        nll = np.asarray(q["gen_ppl_total_nll"], dtype=float)
        tok = np.asarray(q["gen_ppl_scored_tokens"], dtype=float)
        mask = np.isfinite(nll) & np.isfinite(tok) & (tok > 0)
        return float(math.exp(nll[mask].sum() / tok[mask].sum()))


def load_clean_z(wm_dir: Path, n: int) -> np.ndarray:
    for name in ("z_scores.npy", "para_z_scores.npy"):
        p = wm_dir / name
        if p.exists():
            arr = np.asarray(np.load(p), dtype=float)[:n]
            assert len(arr) == n, f"{p} len={len(arr)} != {n}"
            return arr
    raise FileNotFoundError(f"No clean z_scores.npy in {wm_dir}")


def peak_family_asr(
    sdir: Path, atk_names: tuple[str, ...], t1: float, t5: float, n: int
) -> tuple[float, float, str, str]:
    best1 = (-1.0, "")
    best5 = (-1.0, "")
    for name in atk_names:
        adir = sdir / name
        pz_p = adir / "para_z_scores.npy"
        qp = adir / "eval_quality_per_sample.npz"
        assert pz_p.exists() and qp.exists(), f"Missing files in {adir}"
        pz = np.asarray(np.load(pz_p), dtype=float)[:n]
        q = load_judge_3run_mean(qp, "llm_judge", PRES_DIMS, n)
        ok = np.isfinite(pz) & np.isfinite(q) & (q >= QUALITY_BAR)
        a1 = float(((pz <= t1) & ok).sum() / n)
        a5 = float(((pz <= t5) & ok).sum() / n)
        if a1 > best1[0]:
            best1 = (a1, name)
        if a5 > best5[0]:
            best5 = (a5, name)
    return best1[0], best5[0], best1[1], best5[1]


def export_generalization(
    data_root: Path, ood_npz: np.lib.npyio.NpzFile, ps: pd.DataFrame
) -> list[dict]:
    """Build the 2 models x 2 domains grid."""
    rows: list[dict] = []

    # 1. Anchor row: Llama-3.1-8B x C4 (n=1,024 pooled from compiled per_sample.parquet)
    c4_ds = ps["dataset"].isin(["c4-val-def-256", "c4-val-def-256b", "c4-val-def-512"])
    unwm_c4 = ps[c4_ds & (ps["family"] == "none") & (ps["stage"] == "watermark")]
    assert len(unwm_c4) == 1024
    unwm_fid = float(unwm_c4["llm_quality"].mean())
    unwm_entry = {
        "model": "Llama-3.1-8B",
        "domain": "C4",
        "n": 1024,
        "scheme": "Unwatermarked",
        "fidelity": unwm_fid,
    }
    rows.append(unwm_entry)

    for label, mask, sampling, seg, adp_pat, ood_key in (
        (
            "k-SemStamp",
            "context",
            "rejection",
            "sentence-nltk",
            tuple(f"adaptive-Qwen2.5-3B-Instruct-standard-K{k}-min-surr=bge" for k in ADP_KS),
            "k-SemStamp__c4_cal_1024",
        ),
        (
            "k-SwordStamp",
            "fixed_diverse",
            "best-of-n",
            "semspan-spacy-max15-win5",
            tuple(
                f"adaptive-Qwen2.5-3B-Instruct-standard-K{k}-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5"
                for k in ADP_KS
            ),
            "k-SwordStamp__c4_cal_1024",
        ),
    ):
        hz = np.asarray(ood_npz[ood_key], dtype=float)
        t1 = float(np.quantile(hz, 0.99, method="higher"))
        t5 = float(np.quantile(hz, 0.95, method="higher"))
        sub_wm = ps[
            c4_ds
            & (ps["family"] == "kmeans")
            & (ps["mask"] == mask)
            & (ps["sampling"] == sampling)
            & (ps["segmentation"] == seg)
            & (ps["stage"] == "watermark")
        ]
        assert len(sub_wm) == 1024, f"{label} wm len={len(sub_wm)}"
        tpr1 = float((sub_wm["detected_at1"] > 0.5).mean())
        tpr5 = float((sub_wm["detected_at5"] > 0.5).mean())
        fid = float(sub_wm["llm_quality"].mean())

        sub_att = ps[
            c4_ds
            & (ps["family"] == "kmeans")
            & (ps["mask"] == mask)
            & (ps["sampling"] == sampling)
            & (ps["segmentation"] == seg)
            & (ps["stage"] == "attack")
        ]

        def best_ps(names: tuple[str, ...]) -> tuple[float, float, str, str]:
            b1, b5 = (-1.0, ""), (-1.0, "")
            for nm in names:
                g = sub_att[sub_att["attack"] == nm]
                assert len(g) == 1024, f"{label} {nm} len={len(g)}"
                ok = g["llm_judge"].notna() & (g["llm_judge"] >= QUALITY_BAR)
                a1 = float(((g["detected_at1"] < 0.5) & ok).sum() / 1024)
                a5 = float(((g["detected_at5"] < 0.5) & ok).sum() / 1024)
                if a1 > b1[0]:
                    b1 = (a1, nm)
                if a5 > b5[0]:
                    b5 = (a5, nm)
            return b1[0], b5[0], b1[1], b5[1]

        d1, d5, d1n, d5n = best_ps(DIPPER_LONG)
        e1, e5, e1n, e5n = best_ps(adp_pat)
        rows.append({
            "model": "Llama-3.1-8B",
            "domain": "C4",
            "n": 1024,
            "scheme": label,
            "t1": t1,
            "t5": t5,
            "tpr1": tpr1,
            "tpr5": tpr5,
            "fidelity": fid,
            "dip1": d1,
            "dip5": d5,
            "dip1_atk": d1n,
            "dip5_atk": d5n,
            "edas1": e1,
            "edas5": e5,
            "edas1_atk": e1n,
            "edas5_atk": e5n,
        })

    # 2. Three new generalization cells (n=256, same-dataset n_null=1,024 calibration)
    cells = (
        ("Llama-3.1-8B", "BookSum", "Llama-3.1-8B", "booksum-val-def-256", "booksum_heldout"),
        ("Gemma-3-12B", "C4", "gemma-3-12b-pt", "c4-val-def-256", "c4_cal_1024"),
        ("Gemma-3-12B", "BookSum", "gemma-3-12b-pt", "booksum-val-def-256", "booksum_heldout"),
    )
    n = 256
    for ml, dl, md, dd, nk in cells:
        base = data_root / "generalization" / md / dd
        nqp = base / "none" / "watermarked" / "eval_quality_per_sample.npz"
        if not nqp.exists():
            nqp = base / "none" / "eval_quality_per_sample.npz"
        unwm_fid = float(np.nanmean(load_judge_3run_mean(nqp, "llm_quality", FID_DIMS, n)))
        rows.append({
            "model": ml,
            "domain": dl,
            "n": n,
            "scheme": "Unwatermarked",
            "fidelity": unwm_fid,
        })

        for label, sname, adp_names in (
            ("k-SemStamp", "ksemstamp", tuple(f"adp-K{k}" for k in ADP_KS)),
            ("k-SwordStamp", "kswordstamp", tuple(f"adpbag-K{k}-semspan" for k in ADP_KS)),
        ):
            hz = np.asarray(ood_npz[f"{label}__{nk}"], dtype=float)
            assert len(hz) == 1024, f"{label}__{nk} len={len(hz)}"
            t1 = float(np.quantile(hz, 0.99, method="higher"))
            t5 = float(np.quantile(hz, 0.95, method="higher"))
            sdir = base / sname
            wm_z = load_clean_z(sdir / "watermarked", n)
            tpr1 = float((wm_z > t1).mean())
            tpr5 = float((wm_z > t5).mean())
            fid_arr = load_judge_3run_mean(
                sdir / "watermarked" / "eval_quality_per_sample.npz",
                "llm_quality",
                FID_DIMS,
                n,
            )
            d1, d5, d1n, d5n = peak_family_asr(sdir, DIPPER_SHORT, t1, t5, n)
            e1, e5, e1n, e5n = peak_family_asr(sdir, adp_names, t1, t5, n)
            rows.append({
                "model": ml,
                "domain": dl,
                "n": n,
                "scheme": label,
                "t1": t1,
                "t5": t5,
                "tpr1": tpr1,
                "tpr5": tpr5,
                "fidelity": float(np.nanmean(fid_arr)),
                "dip1": d1,
                "dip5": d5,
                "dip1_atk": d1n,
                "dip5_atk": d5n,
                "edas1": e1,
                "edas5": e5,
                "edas1_atk": e1n,
                "edas5_atk": e5n,
            })

    return rows


def export_budget_sweep(
    data_root: Path, ood_npz: np.lib.npyio.NpzFile
) -> list[dict]:
    """Build N in {8, 16, 32, 64} sweep for k-SwordStamp on c4-val-def-256."""
    hz = np.asarray(ood_npz["k-SwordStamp__c4_cal_1024"], dtype=float)
    t1 = float(np.quantile(hz, 0.99, method="higher"))
    t5 = float(np.quantile(hz, 0.95, method="higher"))
    n = 256
    out = []
    specs = (
        (
            8,
            data_root / "budget_sweep" / "c4-val-def-256" / "kswordstamp-N8",
            DIPPER_SHORT,
            tuple(f"adpbag-K{k}-semspan" for k in ADP_KS),
        ),
        (
            16,
            data_root / "budget_sweep" / "c4-val-def-256" / "kswordstamp-N16",
            DIPPER_SHORT,
            tuple(f"adpbag-K{k}-semspan" for k in ADP_KS),
        ),
        (
            32,
            data_root / "budget_sweep" / "c4-val-def-256" / "kswordstamp-N32",
            DIPPER_SHORT,
            tuple(f"adpbag-K{k}-semspan" for k in ADP_KS),
        ),
        (
            64,
            data_root
            / "c4-val-def-256"
            / "kmeans"
            / "fixed_diverse"
            / "best-of-n"
            / "semspan-spacy-max15-win5"
            / "candidates-64",
            DIPPER_LONG,
            tuple(
                f"adaptive-Qwen2.5-3B-Instruct-standard-K{k}-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5"
                for k in ADP_KS
            ),
        ),
    )
    for budget, sdir, dip_names, adp_names in specs:
        wm_z = load_clean_z(sdir / "watermarked", n)
        fid_arr = load_judge_3run_mean(
            sdir / "watermarked" / "eval_quality_per_sample.npz",
            "llm_quality",
            FID_DIMS,
            n,
        )
        fid_mean, fid_lo, fid_hi = student_t_ci(fid_arr)
        ppl = load_corpus_ppl(sdir / "watermarked")
        d1, d5, d1n, d5n = peak_family_asr(sdir, dip_names, t1, t5, n)
        e1, e5, e1n, e5n = peak_family_asr(sdir, adp_names, t1, t5, n)
        out.append({
            "N": budget,
            "n": n,
            "t1": t1,
            "t5": t5,
            "mean_z": float(np.nanmean(wm_z)),
            "tpr1": float((wm_z > t1).mean()),
            "tpr5": float((wm_z > t5).mean()),
            "fidelity": fid_mean,
            "fid_lo": fid_lo,
            "fid_hi": fid_hi,
            "ppl": ppl,
            "dip1": d1,
            "dip5": d5,
            "dip1_atk": d1n,
            "dip5_atk": d5n,
            "edas1": e1,
            "edas5": e5,
            "edas1_atk": e1n,
            "edas5_atk": e5n,
        })
    return out


def export_attacked_fidelity(
    af_parquet: Path, ps: pd.DataFrame
) -> list[dict]:
    """4-scheme attacked fidelity joined with compiled per_sample.parquet (n=1,024)."""
    af = pd.read_parquet(af_parquet)
    c4_ds = ps["dataset"].isin(["c4-val-def-256", "c4-val-def-256b", "c4-val-def-512"])
    specs = (
        ("SemStamp", "DIPPER (l20,o40)", "lsh", "context", "rejection", "sentence-nltk", "dipper-lex20-order40", r"\semstamp", r"\dipper"),
        ("SemStamp", "EDA-S (K=16)", "lsh", "context", "rejection", "sentence-nltk", "adaptive-Qwen2.5-3B-Instruct-standard-K16-min-surr=bge", r"\semstamp", r"\edas"),
        ("k-SemStamp", "DIPPER (l20,o80)", "kmeans", "context", "rejection", "sentence-nltk", "dipper-lex20-order80", r"\ksemstamp", r"\dipper"),
        ("k-SemStamp", "EDA-S (K=16)", "kmeans", "context", "rejection", "sentence-nltk", "adaptive-Qwen2.5-3B-Instruct-standard-K16-min-surr=bge", r"\ksemstamp", r"\edas"),
        ("SwordStamp", "DIPPER (l40,o20)", "lsh", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5", "dipper-lex40-order20", r"\ourstamp", r"\dipper"),
        ("SwordStamp", "EDA-S (K=16)", "lsh", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5", "adaptive-Qwen2.5-3B-Instruct-standard-K16-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5", r"\ourstamp", r"\edas"),
        ("k-SwordStamp", "DIPPER (l40,o20)", "kmeans", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5", "dipper-lex40-order20", r"\kourstamp", r"\dipper"),
        ("k-SwordStamp", "EDA-S (K=8)", "kmeans", "fixed_diverse", "best-of-n", "semspan-spacy-max15-win5", "adaptive-Qwen2.5-3B-Instruct-standard-K8-min-bag=min-surr=bge-aseg=semspan-nltk-max15-win5", r"\kourstamp", r"\edas"),
    )
    out = []
    for sch, af_atk, fam, mask, samp, seg, ps_atk, sch_tex, atk_tex in specs:
        wm = ps[
            c4_ds
            & (ps["family"] == fam)
            & (ps["mask"] == mask)
            & (ps["sampling"] == samp)
            & (ps["segmentation"] == seg)
            & (ps["stage"] == "watermark")
        ]
        assert len(wm) == 1024
        clean_fid = float(wm["llm_quality"].mean())

        sub_ps = ps[
            c4_ds
            & (ps["family"] == fam)
            & (ps["mask"] == mask)
            & (ps["sampling"] == samp)
            & (ps["segmentation"] == seg)
            & (ps["stage"] == "attack")
            & (ps["attack"] == ps_atk)
        ][["dataset", "sample_id", "detected_at5", "llm_judge"]].copy()
        assert len(sub_ps) == 1024, f"{sch} {ps_atk} ps len={len(sub_ps)}"

        sub_af = af[(af["scheme"] == sch) & (af["attack"] == af_atk)][
            ["shard", "doc_idx", "llm_quality", "fluency"]
        ].copy()
        assert len(sub_af) == 1024, f"{sch} {af_atk} af len={len(sub_af)}"

        merged = sub_ps.merge(
            sub_af, left_on=["dataset", "sample_id"], right_on=["shard", "doc_idx"], how="inner"
        )
        assert len(merged) == 1024, f"{sch} {af_atk} merged len={len(merged)}"

        ev = merged["detected_at5"] < 0.5
        q_ok = merged["llm_judge"].notna() & (merged["llm_judge"] >= QUALITY_BAR)
        f75_ok = merged["llm_quality"].notna() & (merged["llm_quality"] >= FID_GATE)
        q_ev = merged[ev & q_ok]
        out.append({
            "scheme": sch,
            "scheme_tex": sch_tex,
            "attack_label": af_atk,
            "attack_tex": atk_tex,
            "n": 1024,
            "clean_fid": clean_fid,
            "att_fid_all": float(merged["llm_quality"].mean()),
            "att_fid_ev": float(merged.loc[ev, "llm_quality"].mean()),
            "att_fid_q90_ev": float(q_ev["llm_quality"].mean()),
            "att_flu_all": float(merged["fluency"].mean()),
            "att_flu_q90_ev": float(q_ev["fluency"].mean()),
            "raw_ev": float(ev.mean()),
            "asr_q90": float((ev & q_ok).sum() / 1024),
            "asr_q90_f75": float((ev & q_ok & f75_ok).sum() / 1024),
        })
    return out


def pct(x: float) -> str:
    return f"{x * 100.0:.1f}"


def write_outputs(
    out_root: Path,
    gen_rows: list[dict],
    bs_rows: list[dict],
    af_rows: list[dict],
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "generalization": gen_rows,
        "budget_sweep": bs_rows,
        "attacked_fidelity": af_rows,
    }
    (out_root / "generalization_budget_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    # 1. generalization.tex
    # Group by (model, domain)
    by_cell: dict[tuple[str, str], dict[str, dict]] = {}
    for r in gen_rows:
        by_cell.setdefault((r["model"], r["domain"]), {})[r["scheme"]] = r

    order = [
        ("Llama-3.1-8B", "C4"),
        ("Llama-3.1-8B", "BookSum"),
        ("Gemma-3-12B", "C4"),
        ("Gemma-3-12B", "BookSum"),
    ]
    model_tex = {"Llama-3.1-8B": r"\llama", "Gemma-3-12B": r"\gemma"}
    gen_lines = [
        "% Generated by scripts/resubmission/export_generalization_budget.py",
        r"\newcommand{\generalizationrows}{%",
    ]
    for idx, (m, d) in enumerate(order):
        c = by_cell[(m, d)]
        un = c["Unwatermarked"]
        ks = c["k-SemStamp"]
        kw = c["k-SwordStamp"]
        n_str = r"1\,024" if un["n"] == 1024 else "256"
        dom_str = f"{d} ({n_str})"
        if idx > 0:
            gen_lines.append(r"\midrule")
        gen_lines.append(
            f"{model_tex[m]} & {dom_str} & Unwatermarked & "
            f"-- & -- & -- & -- & {pct(un['fidelity'])} \\\\"
        )
        # Bold better TPR / ASR within each cell between k-SemStamp and k-SwordStamp
        def fmt_pair(v1a, v5a, v1b, v5b, higher_better):
            s1 = pct(v1a)
            s5 = pct(v5a)
            if (v1a > v1b) if higher_better else (v1a < v1b):
                s1 = rf"\textbf{{{s1}}}"
            if (v5a > v5b) if higher_better else (v5a < v5b):
                s5 = rf"\textbf{{{s5}}}"
            return f"{s1} / {s5}"

        for sch_tex, a, b in ((r"\ksemstamp", ks, kw), (r"\kourstamp", kw, ks)):
            tpr_s = fmt_pair(a["tpr1"], a["tpr5"], b["tpr1"], b["tpr5"], True)
            thr_s = f"{a['t1']:.2f} / {a['t5']:.2f}"
            dip_s = fmt_pair(a["dip1"], a["dip5"], b["dip1"], b["dip5"], False)
            eda_s = fmt_pair(a["edas1"], a["edas5"], b["edas1"], b["edas5"], False)
            gen_lines.append(
                f" & & {sch_tex} & {tpr_s} & {thr_s} & {dip_s} & {eda_s} & {pct(a['fidelity'])} \\\\"
            )
    gen_lines.append("}")

    # Representative prose macros for generalization (5% FPR, q=90%)
    gb = by_cell[("Gemma-3-12B", "BookSum")]
    gc = by_cell[("Gemma-3-12B", "C4")]
    lb = by_cell[("Llama-3.1-8B", "BookSum")]
    gen_lines.extend([
        rf"\newcommand{{\resultGenGemmaBookKSemEdas}}{{{pct(gb['k-SemStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenGemmaBookKSwordEdas}}{{{pct(gb['k-SwordStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenGemmaCFourKSemEdas}}{{{pct(gc['k-SemStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenGemmaCFourKSwordEdas}}{{{pct(gc['k-SwordStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenLlamaBookKSemEdas}}{{{pct(lb['k-SemStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenLlamaBookKSwordEdas}}{{{pct(lb['k-SwordStamp']['edas5'])}\%}}",
        rf"\newcommand{{\resultGenMinKSwordEdasFive}}{{{pct(min(by_cell[k]['k-SwordStamp']['edas5'] for k in order[1:]))}\%}}",
        rf"\newcommand{{\resultGenMaxKSwordEdasFive}}{{{pct(max(by_cell[k]['k-SwordStamp']['edas5'] for k in order[1:]))}\%}}",
        rf"\newcommand{{\resultGenMinKSemEdasFive}}{{{pct(min(by_cell[k]['k-SemStamp']['edas5'] for k in order[1:]))}\%}}",
        rf"\newcommand{{\resultGenMaxKSemEdasFive}}{{{pct(max(by_cell[k]['k-SemStamp']['edas5'] for k in order[1:]))}\%}}",
    ])
    (out_root / "generalization.tex").write_text("\n".join(gen_lines) + "\n", encoding="utf-8")

    # 2. budget_sweep.tex + .dat
    bs_lines = [
        "% Generated by scripts/resubmission/export_generalization_budget.py",
        r"\newcommand{\budgetsweeprows}{%",
    ]
    for r in bs_rows:
        n_lbl = f"{r['N']} (default)" if r["N"] == 64 else str(r["N"])
        fid_s = f"{pct(r['fidelity'])} [{pct(r['fid_lo'])},{pct(r['fid_hi'])}]"
        bs_lines.append(
            f"{n_lbl} & {r['mean_z']:.2f} & {pct(r['tpr1'])} / {pct(r['tpr5'])} & "
            f"{pct(r['dip1'])} / {pct(r['dip5'])} & {pct(r['edas1'])} / {pct(r['edas5'])} & "
            f"{fid_s} & {r['ppl']:.2f} \\\\"
        )
    bs_lines.append("}")
    r8, r16, r32, r64 = bs_rows
    bs_lines.extend([
        rf"\newcommand{{\resultSweepEightEdasFive}}{{{pct(r8['edas5'])}\%}}",
        rf"\newcommand{{\resultSweepThirtyTwoEdasFive}}{{{pct(r32['edas5'])}\%}}",
        rf"\newcommand{{\resultSweepSixtyFourEdasFive}}{{{pct(r64['edas5'])}\%}}",
        rf"\newcommand{{\resultSweepEightDipFive}}{{{pct(r8['dip5'])}\%}}",
        rf"\newcommand{{\resultSweepThirtyTwoDipFive}}{{{pct(r32['dip5'])}\%}}",
        rf"\newcommand{{\resultSweepSixtyFourDipFive}}{{{pct(r64['dip5'])}\%}}",
        rf"\newcommand{{\resultSweepEightTprFive}}{{{pct(r8['tpr5'])}\%}}",
        rf"\newcommand{{\resultSweepThirtyTwoTprFive}}{{{pct(r32['tpr5'])}\%}}",
        rf"\newcommand{{\resultSweepSixtyFourTprFive}}{{{pct(r64['tpr5'])}\%}}",
        rf"\newcommand{{\resultSweepEightFid}}{{{pct(r8['fidelity'])}\%}}",
        rf"\newcommand{{\resultSweepThirtyTwoFid}}{{{pct(r32['fidelity'])}\%}}",
        rf"\newcommand{{\resultSweepSixtyFourFid}}{{{pct(r64['fidelity'])}\%}}",
    ])
    (out_root / "budget_sweep.tex").write_text("\n".join(bs_lines) + "\n", encoding="utf-8")

    bs_dat_dir = out_root / "budget_sweep"
    bs_dat_dir.mkdir(parents=True, exist_ok=True)
    dat_lines = ["N tpr5 dip5 edas5 fid"]
    for r in bs_rows:
        dat_lines.append(
            f"{r['N']} {r['tpr5']*100:.3f} {r['dip5']*100:.3f} {r['edas5']*100:.3f} {r['fidelity']*100:.3f}"
        )
    (bs_dat_dir / "kswordstamp_c4_256.dat").write_text("\n".join(dat_lines) + "\n", encoding="utf-8")

    # 3. attacked_fidelity.tex
    af_lines = [
        "% Generated by scripts/resubmission/export_generalization_budget.py",
        r"\newcommand{\attackedfidelityrows}{%",
    ]
    for i, r in enumerate(af_rows):
        if i > 0 and i % 2 == 0:
            af_lines.append(r"\midrule")
        sch_col = r["scheme_tex"] if i % 2 == 0 else ""
        clean_col = pct(r["clean_fid"]) if i % 2 == 0 else ""
        af_lines.append(
            f"{sch_col} & {r['attack_tex']} & {clean_col} & "
            f"{pct(r['att_fid_all'])} / {pct(r['att_fid_ev'])} & "
            f"{pct(r['raw_ev'])} & {pct(r['asr_q90'])} & {pct(r['asr_q90_f75'])} \\\\"
        )
    af_lines.append("}")
    by_af = {(r["scheme"], r["attack_label"]): r for r in af_rows}
    kw_e = by_af[("k-SwordStamp", "EDA-S (K=8)")]
    ks_e = by_af[("k-SemStamp", "EDA-S (K=16)")]
    sw_e = by_af[("SwordStamp", "EDA-S (K=16)")]
    sm_e = by_af[("SemStamp", "EDA-S (K=16)")]
    kw_d = by_af[("k-SwordStamp", "DIPPER (l40,o20)")]
    ks_d = by_af[("k-SemStamp", "DIPPER (l20,o80)")]
    af_lines.extend([
        rf"\newcommand{{\resultAfKSwordEdasCleanFid}}{{{pct(kw_e['clean_fid'])}\%}}",
        rf"\newcommand{{\resultAfKSwordEdasAttFid}}{{{pct(kw_e['att_fid_all'])}\%}}",
        rf"\newcommand{{\resultAfKSwordEdasEvFid}}{{{pct(kw_e['att_fid_ev'])}\%}}",
        rf"\newcommand{{\resultAfKSemEdasRawEv}}{{{pct(ks_e['raw_ev'])}\%}}",
        rf"\newcommand{{\resultAfKSwordEdasRawEv}}{{{pct(kw_e['raw_ev'])}\%}}",
        rf"\newcommand{{\resultAfKSemDipRawEv}}{{{pct(ks_d['raw_ev'])}\%}}",
        rf"\newcommand{{\resultAfKSwordDipRawEv}}{{{pct(kw_d['raw_ev'])}\%}}",
        rf"\newcommand{{\resultAfKSemEdasJoint}}{{{pct(ks_e['asr_q90_f75'])}\%}}",
        rf"\newcommand{{\resultAfKSwordEdasJoint}}{{{pct(kw_e['asr_q90_f75'])}\%}}",
        rf"\newcommand{{\resultAfSwordEdasJoint}}{{{pct(sw_e['asr_q90_f75'])}\%}}",
        rf"\newcommand{{\resultAfSemEdasJoint}}{{{pct(sm_e['asr_q90_f75'])}\%}}",
    ])
    (out_root / "attacked_fidelity.tex").write_text("\n".join(af_lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument(
        "--ood-npz",
        type=Path,
        default=Path("results/resubmission/ood_fpr/ood_human_scores.npz"),
    )
    ap.add_argument(
        "--per-sample",
        type=Path,
        default=Path("../SemStamp2.0/latex/results/c4-val-def-1024-pooled-n64/per_sample.parquet"),
    )
    ap.add_argument(
        "--attacked-fidelity",
        type=Path,
        default=Path("results/resubmission/attacked_fidelity/attacked_fidelity_per_sample.parquet"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/resubmission/paper_export"),
    )
    args = ap.parse_args()

    ood_npz = np.load(args.ood_npz, allow_pickle=True)
    ps = pd.read_parquet(args.per_sample)

    gen_rows = export_generalization(args.data_root, ood_npz, ps)
    bs_rows = export_budget_sweep(args.data_root, ood_npz)
    af_rows = export_attacked_fidelity(args.attacked_fidelity, ps)
    write_outputs(args.out_dir, gen_rows, bs_rows, af_rows)

    print("=== GENERALIZATION (3-run mean judge, method=higher) ===")
    for r in gen_rows:
        if r["scheme"] == "Unwatermarked":
            print(f"  {r['model']:12s} | {r['domain']:12s} (n={r['n']:4d}) | Unwm         | fid={pct(r['fidelity'])}%")
        else:
            print(
                f"  {r['model']:12s} | {r['domain']:12s} (n={r['n']:4d}) | {r['scheme']:12s} | "
                f"t={r['t1']:.2f}/{r['t5']:.2f} | TPR={pct(r['tpr1'])}/{pct(r['tpr5'])} | "
                f"Dip={pct(r['dip1'])}/{pct(r['dip5'])} | EDA-S={pct(r['edas1'])}/{pct(r['edas5'])} | "
                f"fid={pct(r['fidelity'])}%"
            )

    print("\n=== BUDGET SWEEP (k-SwordStamp, c4-val-def-256, max15-win5, corpus PPL) ===")
    for r in bs_rows:
        print(
            f"  N={r['N']:2d} | z={r['mean_z']:.2f} | TPR={pct(r['tpr1'])}/{pct(r['tpr5'])} | "
            f"Dip={pct(r['dip1'])}/{pct(r['dip5'])} | EDA-S={pct(r['edas1'])}/{pct(r['edas5'])} | "
            f"fid={pct(r['fidelity'])}% [{pct(r['fid_lo'])},{pct(r['fid_hi'])}] | PPL={r['ppl']:.2f}"
        )

    print("\n=== ATTACKED FIDELITY (4 schemes, n=1024, aligned with Table 1) ===")
    for r in af_rows:
        print(
            f"  {r['scheme']:12s} | {r['attack_label']:16s} | cleanF={pct(r['clean_fid'])} | "
            f"attF(all/ev)={pct(r['att_fid_all'])}/{pct(r['att_fid_ev'])} | "
            f"rawEv={pct(r['raw_ev'])} | ASR(q90)={pct(r['asr_q90'])} | "
            f"ASR(q90&F75)={pct(r['asr_q90_f75'])}"
        )


if __name__ == "__main__":
    main()
