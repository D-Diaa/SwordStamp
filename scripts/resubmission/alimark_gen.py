#!/usr/bin/env python3
"""AliMark generation bridge matching SwordStamp's external comparison format.

Wraps the unmodified upstream ``imethanlee/AliMark`` implementation
(``external/AliMark/watermark/alimark.py``) so it consumes a SwordStamp
HuggingFace prompt dataset, generates with the paper's common decoding
settings and N=64 candidate budget, and exports an HF dataset compatible with
SwordStamp's ``attacks`` and ``quality`` pipelines.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
ALIMARK_ROOT = REPO_ROOT / "external" / "AliMark"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _export_hf_dataset(log_dir: Path) -> None:
    rows = []
    for fname in sorted(os.listdir(log_dir)):
        if not (fname.endswith(".json") and fname[:-5].isdigit()):
            continue
        idx = int(fname[:-5])
        with open(log_dir / fname, "r", encoding="utf-8") as f:
            log = json.load(f)
        rows.append({
            "alimark_idx": idx,
            # Store prompt + generated continuation (matching all other schemes so
            # quality.batch extracts the exact prompt and attacks see the same passage).
            # alimark_detect.py strips the exact prompt prefix when present.
            "text": (log["prompt"] + " " + log["generated_text"]).strip(),
            "original_text": log["original_text"],
            "prompt": log["prompt"],
        })
    if rows:
        rows.sort(key=lambda r: r["alimark_idx"])
        Dataset.from_list(rows).save_to_disk(str(log_dir))
        print(f"Saved HF dataset ({len(rows)} samples) -> {log_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument(
        "--embedder", type=str, default="sentence-transformers/all-mpnet-base-v2"
    )
    parser.add_argument("--embedding-dim", type=int, default=768)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--num-candidates", type=int, default=64)
    parser.add_argument("--min-new-sentences", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    log_dir = args.log_dir.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_from_disk(str(args.data_path))
    end = min(args.end if args.end is not None else len(dataset), len(dataset))
    start = max(0, args.start)

    if all((log_dir / f"{i}.json").exists() for i in range(start, end)):
        print(f"All samples [{start}, {end}) already exist in {log_dir}; re-exporting HF dataset.")
        _export_hf_dataset(log_dir)
        return

    _set_seed(args.seed)

    import nltk
    nltk.download = lambda *a, **kw: True  # punkt already installed; avoid parallel zip race

    # Import upstream AliMark cleanly with its own relative asset paths
    sys.path.insert(0, str(ALIMARK_ROOT))
    prev_cwd = os.getcwd()
    os.chdir(ALIMARK_ROOT)
    try:
        from watermark.alimark import AliMark  # noqa: E402

        am_args = types.SimpleNamespace(
            watermark_algorithm="AliMark",
            watermark_model=args.model,
            watermark_embedder=args.embedder,
            watermark_embedding_dim=args.embedding_dim,
            watermark_block_size=args.block_size,
            watermark_num_next_sentence_candidates=args.num_candidates,
            min_new_sentences=args.min_new_sentences,
            watermark_rs_dropout=0.0,
            vllm_gpu_mem_util=args.vllm_gpu_mem_util,
            device="cuda",
            seed=args.seed,
        )
        # Align decoding hyperparameters with the paper's common generator config
        AliMark._TEMPERATURE = args.temperature
        AliMark._TOP_P = args.top_p
        AliMark._REPEATION_PENALTY = args.repetition_penalty
        alimark = AliMark(am_args, load_llm=True)
    finally:
        os.chdir(prev_cwd)

    (log_dir / "config.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "embedder": args.embedder,
                "embedding_dim": args.embedding_dim,
                "block_size": args.block_size,
                "num_candidates": args.num_candidates,
                "min_new_sentences": args.min_new_sentences,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "seed": args.seed,
                "data_path": str(args.data_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    n_generated = 0
    for i in tqdm(range(start, end), desc="AliMark gen"):
        out_file = log_dir / f"{i}.json"
        if out_file.exists():
            continue
        orig_text = dataset[i]["text"]
        sents = sent_tokenize(orig_text)
        prompt = sents[0] if sents else orig_text[:200]
        t_doc = time.perf_counter()
        gen_text = alimark.generate_watermarked_text(prompt)
        doc_sec = time.perf_counter() - t_doc
        out_file.write_text(
            json.dumps(
                {
                    "prompt": prompt,
                    "generated_text": gen_text,
                    "original_text": orig_text,
                    "elapsed_sec": doc_sec,
                    "n_gen_sentences": len(sent_tokenize(gen_text)),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        n_generated += 1

    total_sec = time.perf_counter() - t0
    _export_hf_dataset(log_dir)
    (log_dir / "generation_stats.json").write_text(
        json.dumps(
            {
                "n_newly_generated": n_generated,
                "total_wall_sec": total_sec,
                "sec_per_doc": (total_sec / n_generated) if n_generated else 0.0,
                "num_candidates": args.num_candidates,
                "block_size": args.block_size,
                "min_new_sentences": args.min_new_sentences,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"AliMark generation complete ({n_generated} new docs in {total_sec:.1f}s)")


if __name__ == "__main__":
    main()
