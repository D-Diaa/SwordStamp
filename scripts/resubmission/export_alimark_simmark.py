#!/usr/bin/env python3
"""Export full pooled 1,024-doc AliMark and SimMark paper artifacts.

Matches ``visualization/extractors/{common,teaser,cross_scheme,costs,fidelity_robustness,quality_criteria}.py``
verbatim:
  - Pooled shards: c4-val-def-256 (256) + c4-val-def-256b (256) + c4-val-def-512 (512) = 1,024 docs
  - Quality bars: 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95
  - Paired document bootstrap: 2,000 resamples, ``random.Random(20260812)``, 95% percentile,
    recomputing the maximum across attack settings inside every resample
  - Corpus PPL: ``exp(sum(gen_ppl_total_nll) / sum(gen_ppl_scored_tokens))``
  - Fidelity & sub-criteria CIs: two-sided 95% Student-t CI across 1,024 document means
  - AliMark matched attacker: positional ``adp`` (K=1..64), matching the exact 16-attack pool
    used for other (pos, sent) schemes (PMark, SemStamp, k-SemStamp). Optional ``adpbag``
    (K=4,16,64) diagnostics remain in ``summary.json`` but are excluded from Table 1 (matching
    ``costs.py`` ``scheme_specific=True``) and from the teaser/fidelity-robustness pool.
  - SimMark matched attacker: bag ``adpbag`` (K=1..64); positional ``adp`` (K=4,16,64) plotted as
    dashed ``adaptive-base`` comparison (matching SAMark/SwordStamp/k-SwordStamp).
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

SPLITS = ("c4-val-def-256", "c4-val-def-256b", "c4-val-def-512")
BARS = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260812

SENTENCE_ATKS = ("pegasus", "pegasus-bigram", "parrot", "parrot-bigram")
DIPPER_ATKS = (
    "dipper-l20-o20",
    "dipper-l20-o40",
    "dipper-l20-o80",
    "dipper-l40-o20",
    "dipper-l80-o20",
)
ADP_FULL = tuple(f"adp-K{k}" for k in (1, 2, 4, 8, 16, 32, 64))
ADP_SUB = tuple(f"adp-K{k}" for k in (4, 16, 64))
ADPBAG_FULL = tuple(f"adpbag-K{k}" for k in (1, 2, 4, 8, 16, 32, 64))
ADPBAG_SUB = tuple(f"adpbag-K{k}" for k in (4, 16, 64))

SCHEMES = {
    "alimark": {
        "sub": "alimark/block-8/best-of-n/sentence-nltk/candidates-64",
        "matched": ADP_FULL,
        "base": (),  # positional is already the matched attacker
        "extra_for_max": ADPBAG_SUB,
        "null_cache": "results/resubmission/alimark/human_null_b8_n1024_first12_c4-human-def.npz",
    },
    "simmark": {
        "sub": "simmark/cosine-0.68-0.76/rejection/sentence-nltk/trials-100",
        "matched": ADPBAG_FULL,
        "base": ADP_SUB,
        "extra_for_max": (),
        "null_cache": "results/resubmission/simmark/human_null_cos_0.68_0.76_K250_n1024_first12_c4-human-def.npz",
    },
}


def short_label(atk: str) -> str:
    mapping = {
        "pegasus": "Peg",
        "pegasus-bigram": "Peg+B",
        "parrot": "Par",
        "parrot-bigram": "Par+B",
        "dipper-l20-o20": "O20",
        "dipper-l20-o40": "O40",
        "dipper-l20-o80": "O80",
        "dipper-l40-o20": "L40",
        "dipper-l80-o20": "L80",
    }
    if atk in mapping:
        return mapping[atk]
    if "-K" in atk:
        return "K" + atk.split("-K")[-1]
    return atk


def build_resample_matrix(n: int) -> np.ndarray:
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOTSTRAP_RESAMPLES)]
    return np.asarray(draws, dtype=np.int32)


def bootstrap_envelope(
    atk_names: tuple[str, ...],
    evasion_map: dict[str, np.ndarray],
    quality_map: dict[str, np.ndarray],
    idx_mat: np.ndarray,
) -> list[dict]:
    """Compute max ASR across ``atk_names`` at each quality bar with paired bootstrap CI."""
    n = idx_mat.shape[1]
    out = []
    for bar in BARS:
        # shape (num_atks, n) float32 indicators of (evaded & q >= bar)
        mats = []
        valid_names = []
        for a in atk_names:
            if a in evasion_map and a in quality_map:
                ind = (evasion_map[a] & (quality_map[a] >= bar)).astype(np.float32)
                mats.append(ind)
                valid_names.append(a)
        assert mats, f"No attacks found for {atk_names}"
        M = np.stack(mats, axis=0)  # (A, n)
        means = M.mean(axis=1)
        best_i = int(np.argmax(means))
        y = float(means[best_i])
        owner = valid_names[best_i]

        # Recompute max across attack settings in every bootstrap resample
        # Vectorized via chunking to keep RAM tiny
        boot_max = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float32)
        chunk = 200
        for s in range(0, BOOTSTRAP_RESAMPLES, chunk):
            e = min(BOOTSTRAP_RESAMPLES, s + chunk)
            sub_idx = idx_mat[s:e]  # (C, n)
            # M[:, sub_idx] -> (A, C, n) -> mean over n -> max over A
            vals = M[:, sub_idx].mean(axis=2)  # (A, C)
            boot_max[s:e] = vals.max(axis=0)
        lo = float(np.percentile(boot_max, 2.5))
        hi = float(np.percentile(boot_max, 97.5))
        out.append({
            "bar": bar,
            "y": y,
            "em": max(0.0, y - lo),
            "ep": max(0.0, hi - y),
            "n": n,
            "owner": owner,
            "label": short_label(owner),
        })
    return out


def student_t_ci(vals: np.ndarray) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    mean = float(v.mean())
    sem = float(v.std(ddof=1) / math.sqrt(len(v)))
    half = float(scipy_stats.t.ppf(0.975, df=len(v) - 1) * sem)
    return mean, half


def write_dat(path: Path, rows: list[dict], cols: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(" ".join(cols) + "\n")
        for r in rows:
            parts = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    parts.append(f"{v:.6g}")
                else:
                    parts.append(str(v))
            f.write(" ".join(parts) + "\n")


def write_labels_dat(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("bar y label\n")
        prev = None
        for r in rows:
            lbl = r["label"]
            if lbl != prev:
                f.write(f"{r['bar']:.6g} {r['y']:.6g} {lbl}\n")
                prev = lbl


def main() -> None:
    out_root = Path("results/resubmission/paper_export")
    out_root.mkdir(parents=True, exist_ok=True)

    print("Building shared 2000x1024 bootstrap resample matrix (seed=20260812)...")
    idx_mat = build_resample_matrix(1024)

    summary = {}

    for key, cfg in SCHEMES.items():
        print(f"\n=== Processing {key} ===")
        sub = cfg["sub"]
        null_npz = np.load(cfg["null_cache"])
        hz = null_npz["scores"]
        t5 = float(np.quantile(hz, 0.95, method="higher"))
        t1 = float(np.quantile(hz, 0.99, method="higher"))
        gamma = float(null_npz["gamma"]) if "gamma" in null_npz else None
        print(f"  Null (n={len(hz)}): mean={hz.mean():.4f} t1={t1:.4f} t5={t5:.4f} "
              f"emp_fpr1={(hz>t1).mean():.4f} emp_fpr5={(hz>t5).mean():.4f}")

        # Clean watermarked scores & quality
        wm_z = np.concatenate([np.load(f"data/{s}/{sub}/watermarked/detect/z_scores.npy") for s in SPLITS])
        assert len(wm_z) == 1024, f"{key} wm_z len={len(wm_z)}"
        clean_tpr1 = float((wm_z > t1).mean())
        clean_tpr5 = float((wm_z > t5).mean())

        # Clean quality metrics across 1,024
        tot_nll = 0.0
        tot_tok = 0.0
        rep3s, sdups = [], []
        q_doc_vecs: dict[str, list[np.ndarray]] = {
            k: [] for k in (
                "llm_quality", "llm_quality_fluency", "llm_quality_coherence",
                "llm_quality_relevance", "llm_quality_informativeness",
            )
        }
        draws_total, sents_total, maxouts_total, secs_total = 0.0, 0, 0, 0.0
        for s in SPLITS:
            wdir = Path(f"data/{s}/{sub}/watermarked")
            rcsv = next(csv.DictReader((wdir / "eval_quality.csv").open()))
            n_s = 512 if s.endswith("512") else 256
            tot_nll += float(rcsv["gen_ppl_total_nll"])
            tot_tok += float(rcsv["gen_ppl_scored_tokens"])
            rep3s.append((float(rcsv["rep_3"]), n_s))
            sdups.append((float(rcsv["sent_dup_pct"]), n_s))

            npz = np.load(wdir / "eval_quality_per_sample.npz")
            for k in q_doc_vecs:
                if k in npz:
                    q_doc_vecs[k].append(npz[k])

            # Per-doc generation stats for Draws/sent.
            if key == "simmark":
                for i in range(n_s):
                    j = json.loads((wdir / f"{i}.json").read_text())
                    draws_total += sum(j["trials_per_sent"])
                    sents_total += len(j["trials_per_sent"])
                    maxouts_total += int(j.get("maxouts", 0))
                    secs_total += float(j.get("elapsed_sec", 0.0))
            else:
                gs = json.loads((wdir / "generation_stats.json").read_text())
                secs_total += float(gs["total_wall_sec"])
                draws_total += 64.0 * n_s  # best-of-64 per sentence (same as PMark/SAMark)
                sents_total += n_s

        corpus_ppl = math.exp(tot_nll / tot_tok)
        rep3 = sum(v * n for v, n in rep3s) / 1024.0
        sdup = sum(v * n for v, n in sdups) / 1024.0
        draws_per_sent = 64.0 if key == "alimark" else (draws_total / sents_total)

        crit_stats = {}
        for k, arrs in q_doc_vecs.items():
            if arrs:
                vec = np.concatenate(arrs)
                assert len(vec) == 1024, f"{key} {k} len={len(vec)}"
                m, h = student_t_ci(vec)
                crit_stats[k] = {"mean": m, "ci": h}

        # Load all judged attacks
        all_atks = tuple(dict.fromkeys(
            SENTENCE_ATKS + DIPPER_ATKS + cfg["matched"] + cfg["base"] + cfg["extra_for_max"]
        ))
        ev5_map, ev1_map, q_map = {}, {}, {}
        per_atk_stats = {}
        for a in all_atks:
            zs, qs = [], []
            for s in SPLITS:
                adir = Path(f"data/{s}/{sub}/{a}")
                zp = adir / "detect" / "z_scores.npy"
                qp = adir / "eval_quality_per_sample.npz"
                if zp.exists() and qp.exists():
                    zs.append(np.load(zp))
                    qs.append(np.load(qp)["llm_judge"])
            if len(zs) != 3:
                print(f"  [WARN] {key}/{a} only found {len(zs)}/3 shards — skipping")
                continue
            z = np.concatenate(zs)
            q = np.concatenate(qs)
            assert len(z) == 1024 and len(q) == 1024
            ev5_map[a] = (z <= t5)
            ev1_map[a] = (z <= t1)
            q_map[a] = q
            per_atk_stats[a] = {
                "tpr5": float((z > t5).mean()),
                "tpr1": float((z > t1).mean()),
                "mean_z": float(np.nanmean(z)),
                "mean_q": float(np.nanmean(q)),
                "asr5_q90": float((ev5_map[a] & (q >= 0.90)).mean()),
                "asr1_q90": float((ev1_map[a] & (q >= 0.90)).mean()),
                "asr5_q80": float((ev5_map[a] & (q >= 0.80)).mean()),
                "asr1_q80": float((ev1_map[a] & (q >= 0.80)).mean()),
            }

        # Cross-scheme envelopes (@5% FPR)
        env_sent = bootstrap_envelope(SENTENCE_ATKS, ev5_map, q_map, idx_mat)
        env_dip = bootstrap_envelope(DIPPER_ATKS, ev5_map, q_map, idx_mat)
        env_adp = bootstrap_envelope(cfg["matched"], ev5_map, q_map, idx_mat)
        env_base = bootstrap_envelope(cfg["base"], ev5_map, q_map, idx_mat) if cfg["base"] else None

        # Teaser envelope (@5% FPR, matched + base no-box pool for symmetric coverage across schemes)
        teaser_atks = tuple(dict.fromkeys(SENTENCE_ATKS + DIPPER_ATKS + cfg["matched"] + cfg["base"]))
        env_teaser = bootstrap_envelope(teaser_atks, ev5_map, q_map, idx_mat)

        # Write .dat files
        write_dat(out_root / "teaser" / f"{key}.dat", env_teaser, ("bar", "y", "em", "ep", "n"))
        write_dat(out_root / "cross_scheme" / f"{key}-sentence.dat", env_sent, ("bar", "y", "em", "ep", "n"))
        write_labels_dat(out_root / "cross_scheme" / f"{key}-sentence-labels.dat", env_sent)
        write_dat(out_root / "cross_scheme" / f"{key}-dipper.dat", env_dip, ("bar", "y", "em", "ep", "n"))
        write_labels_dat(out_root / "cross_scheme" / f"{key}-dipper-labels.dat", env_dip)
        write_dat(out_root / "cross_scheme" / f"{key}-adaptive.dat", env_adp, ("bar", "y", "em", "ep", "n"))
        write_labels_dat(out_root / "cross_scheme" / f"{key}-adaptive-labels.dat", env_adp)
        if env_base is not None:
            write_dat(out_root / "cross_scheme" / f"{key}-adaptive-base.dat", env_base, ("bar", "y", "em", "ep", "n"))

        # Table 1 maxima @q=0.90 (1% and 5% FPR)
        def peak(group, metric):
            cands = [(per_atk_stats[a][metric], a) for a in group if a in per_atk_stats]
            return max(cands, key=lambda x: x[0])

        all_adp = tuple(dict.fromkeys(cfg["matched"] + cfg["base"] + cfg["extra_for_max"]))
        t1_sent1, t1_sent1_a = peak(SENTENCE_ATKS, "asr1_q90")
        t1_sent5, t1_sent5_a = peak(SENTENCE_ATKS, "asr5_q90")
        t1_dip1, t1_dip1_a = peak(DIPPER_ATKS, "asr1_q90")
        t1_dip5, t1_dip5_a = peak(DIPPER_ATKS, "asr5_q90")
        # Match extract_costs.py (scheme_specific=True): Table 1 EDA-S uses only cfg["matched"].
        t1_adp1, t1_adp1_a = peak(cfg["matched"], "asr1_q90")
        t1_adp5, t1_adp5_a = peak(cfg["matched"], "asr5_q90")
        # Also matched-only and positional-only (for prose/cross_scheme macros)
        m_adp5, m_adp5_a = peak(cfg["matched"], "asr5_q90")
        b_adp5, b_adp5_a = peak(cfg["base"], "asr5_q90") if cfg["base"] else (m_adp5, m_adp5_a)
        # Positional-only across all available adp-*
        pos_group = tuple(a for a in all_adp if a.startswith("adp-"))
        pos_adp5, pos_adp5_a = peak(pos_group, "asr5_q90")

        # Fidelity-robustness point (@5% FPR, q=0.90, from env_teaser matching existing points.dat)
        q90_row = next(r for r in env_teaser if abs(r["bar"] - 0.90) < 1e-9)

        summary[key] = {
            "n": 1024,
            "gamma": gamma,
            "t1": t1,
            "t5": t5,
            "clean_tpr1": clean_tpr1,
            "clean_tpr5": clean_tpr5,
            "clean_mean_z": float(wm_z.mean()),
            "human_mean_z": float(hz.mean()),
            "corpus_ppl": corpus_ppl,
            "rep3": rep3,
            "sent_dup_pct": sdup,
            "draws_per_sent": draws_per_sent,
            "maxout_rate": (maxouts_total / sents_total) if key == "simmark" else 0.0,
            "sec_per_doc": secs_total / 1024.0,
            "criteria": crit_stats,
            "table1_q90": {
                "sent1": [t1_sent1, t1_sent1_a],
                "sent5": [t1_sent5, t1_sent5_a],
                "dip1": [t1_dip1, t1_dip1_a],
                "dip5": [t1_dip5, t1_dip5_a],
                "adp1": [t1_adp1, t1_adp1_a],
                "adp5": [t1_adp5, t1_adp5_a],
                "matched_adp5": [m_adp5, m_adp5_a],
                "base_adp5": [b_adp5, b_adp5_a],
                "pos_adp5": [pos_adp5, pos_adp5_a],
            },
            "fid_rob_q90": {
                "fidelity": crit_stats["llm_quality"]["mean"] * 100.0,
                "fem": crit_stats["llm_quality"]["ci"] * 100.0,
                "fep": crit_stats["llm_quality"]["ci"] * 100.0,
                "asr": q90_row["y"] * 100.0,
                "aem": q90_row["em"] * 100.0,
                "aep": q90_row["ep"] * 100.0,
                "owner": q90_row["owner"],
            },
            "teaser_owners": {f"q{int(round(r['bar']*100))}": r["owner"] for r in env_teaser},
            "per_attack": per_atk_stats,
        }

        print(f"  Clean TPR@1/5: {clean_tpr1*100:.1f} / {clean_tpr5*100:.1f}  (t={t1:.2f}/{t5:.2f})")
        print(f"  Table 1 ASR@1/5 (q90): sent={t1_sent1*100:.1f}/{t1_sent5*100:.1f} "
              f"dip={t1_dip1*100:.1f}/{t1_dip5*100:.1f} adp={t1_adp1*100:.1f}/{t1_adp5*100:.1f} "
              f"(owners: {t1_adp1_a}, {t1_adp5_a})")
        print(f"  Fidelity: {crit_stats['llm_quality']['mean']*100:.1f} +/- {crit_stats['llm_quality']['ci']*100:.1f} "
              f"[{ (crit_stats['llm_quality']['mean']-crit_stats['llm_quality']['ci'])*100:.1f}, "
              f"{(crit_stats['llm_quality']['mean']+crit_stats['llm_quality']['ci'])*100:.1f}]")
        print(f"  Draws/sent={draws_per_sent:.1f}  PPL={corpus_ppl:.2f}  "
              f"Rep-3={rep3*100:.1f}%  SentDup={sdup:.1f}%")
        print(f"  Teaser q65..q95: " + " ".join(f"{r['y']*100:.1f}" for r in env_teaser))
        print(f"  Teaser owners  : {summary[key]['teaser_owners']}")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nExport complete -> {out_root}")


if __name__ == "__main__":
    main()
