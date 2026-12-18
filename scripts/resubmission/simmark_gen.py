#!/usr/bin/env python3
"""Cosine-SimMark generation bridge matching SwordStamp's shared pipeline.

Implements exact first-valid rejection sampling under SimMark's consecutive
sentence cosine-similarity interval [a, b] using ``hkunlp/instructor-large``
(EMNLP 2025, Dabiriaghdam & Wang), accelerated via batched vLLM candidate waves
(mathematically identical in distribution to sequential rejection sampling).
Exports an HF dataset with ``text = prompt + " " + generated_text`` compatible
with SwordStamp's attacks, quality, and detection pipelines.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_from_disk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from vllm import LLM, SamplingParams

INSTRUCTION_COSINE = "Represent the sentence for cosine similarity:"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clean_first_sentence(raw: str) -> str:
    txt = raw.replace("\n", " ").replace("\u201c", '"').replace("\u201d", '"').strip()
    if not txt:
        return ""
    sents = sent_tokenize(txt)
    if not sents:
        return ""
    sent = sents[0].strip()
    if not sent:
        return ""
    if sent[-1] not in {".", "?", "!", '"'}:
        sent += "."
    return sent


def _export_hf_dataset(log_dir: Path) -> None:
    rows = []
    for fname in sorted(os.listdir(log_dir)):
        if not (fname.endswith(".json") and fname[:-5].isdigit()):
            continue
        idx = int(fname[:-5])
        with open(log_dir / fname, "r", encoding="utf-8") as f:
            log = json.load(f)
        rows.append({
            "simmark_idx": idx,
            "text": (log["prompt"] + " " + log["generated_text"]).strip(),
            "original_text": log["original_text"],
            "prompt": log["prompt"],
        })
    if rows:
        rows.sort(key=lambda r: r["simmark_idx"])
        Dataset.from_list(rows).save_to_disk(str(log_dir))
        print(f"Saved HF dataset ({len(rows)} samples) -> {log_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--embedder", type=str, default="hkunlp/instructor-large")
    parser.add_argument("--a", type=float, default=0.68)
    parser.add_argument("--b", type=float, default=0.76)
    parser.add_argument("--max-trials", type=int, default=100)
    parser.add_argument("--wave-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--sent-max-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.75)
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
        print(f"All samples [{start}, {end}) exist in {log_dir}; re-exporting HF dataset.")
        _export_hf_dataset(log_dir)
        return

    _set_seed(args.seed)

    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.vllm_gpu_mem_util,
        dtype="bfloat16",
        max_model_len=4096,
        seed=args.seed,
    )
    tokenizer = llm.get_tokenizer()
    embedder = SentenceTransformer(args.embedder, device="cuda")

    (log_dir / "config.json").write_text(
        json.dumps(
            {
                "algorithm": "SimMark",
                "mode": "cosine",
                "model": args.model,
                "embedder": args.embedder,
                "instruction": INSTRUCTION_COSINE,
                "a": args.a,
                "b": args.b,
                "max_trials": args.max_trials,
                "wave_size": args.wave_size,
                "max_new_tokens": args.max_new_tokens,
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
    total_trials_all = 0
    total_sents_all = 0
    total_maxouts_all = 0

    for i in tqdm(range(start, end), desc="SimMark gen"):
        out_file = log_dir / f"{i}.json"
        if out_file.exists():
            continue

        orig_text = dataset[i]["text"]
        sents = sent_tokenize(orig_text)
        prompt = sents[0] if sents else orig_text[:200]
        t_doc = time.perf_counter()

        # Match external/SimMark/detection.py (fix_space=True): prompt has no leading
        # space, while every subsequent sentence is embedded with a leading space.
        prev_emb = embedder.encode(
            [prompt],
            prompt=INSTRUCTION_COSINE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        generated_sents: list[str] = []
        trials_per_sent: list[int] = []
        sims_per_sent: list[float] = []
        maxouts = 0
        curr_text = prompt
        gen_tok_count = 0

        while gen_tok_count < args.max_new_tokens:
            if len(tokenizer.encode(curr_text)) > 4096 - args.sent_max_tokens:
                break

            trials_done = 0
            accepted_sent = None
            accepted_emb = None
            accepted_sim = None
            last_sent = None
            last_emb = None
            last_sim = None

            while trials_done < args.max_trials:
                n_wave = min(args.wave_size, args.max_trials - trials_done)
                sp = SamplingParams(
                    n=n_wave,
                    max_tokens=args.sent_max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                )
                outputs = llm.generate([curr_text], sp, use_tqdm=False)
                raw_cands = [o.text for o in outputs[0].outputs]
                cleaned = [_clean_first_sentence(r) for r in raw_cands]
                valid_idx = [k for k, c in enumerate(cleaned) if c]
                if not valid_idx:
                    trials_done += n_wave
                    continue

                prefixed = [" " + cleaned[k] for k in valid_idx]
                cand_embs = embedder.encode(
                    prefixed,
                    prompt=INSTRUCTION_COSINE,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                sims = cand_embs @ prev_emb

                # First-valid acceptance in candidate order (exact sequential rejection)
                found = False
                for pos, orig_k in enumerate(valid_idx):
                    sim_val = float(sims[pos])
                    last_sent = cleaned[orig_k]
                    last_emb = cand_embs[pos]
                    last_sim = sim_val
                    if args.a <= sim_val <= args.b:
                        accepted_sent = cleaned[orig_k]
                        accepted_emb = cand_embs[pos]
                        accepted_sim = sim_val
                        trials_done += orig_k + 1
                        found = True
                        break
                if found:
                    break
                trials_done += n_wave

            if accepted_sent is None:
                if last_sent is None:
                    break
                accepted_sent = last_sent
                accepted_emb = last_emb
                accepted_sim = last_sim
                maxouts += 1

            generated_sents.append(accepted_sent)
            trials_per_sent.append(trials_done)
            sims_per_sent.append(float(accepted_sim))
            curr_text = curr_text + " " + accepted_sent
            prev_emb = accepted_emb
            gen_tok_count = len(
                tokenizer.encode(" ".join(generated_sents), add_special_tokens=False)
            )

        generated_text = " ".join(generated_sents).strip()
        doc_sec = time.perf_counter() - t_doc
        out_file.write_text(
            json.dumps(
                {
                    "prompt": prompt,
                    "generated_text": generated_text,
                    "original_text": orig_text,
                    "elapsed_sec": doc_sec,
                    "n_gen_sentences": len(generated_sents),
                    "trials_per_sent": trials_per_sent,
                    "sims_per_sent": sims_per_sent,
                    "maxouts": maxouts,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        n_generated += 1
        total_trials_all += sum(trials_per_sent)
        total_sents_all += len(generated_sents)
        total_maxouts_all += maxouts

    total_sec = time.perf_counter() - t0
    _export_hf_dataset(log_dir)
    (log_dir / "generation_stats.json").write_text(
        json.dumps(
            {
                "n_newly_generated": n_generated,
                "total_wall_sec": total_sec,
                "sec_per_doc": (total_sec / n_generated) if n_generated else 0.0,
                "mean_trials_per_sent": (
                    total_trials_all / total_sents_all if total_sents_all else 0.0
                ),
                "maxout_rate": (
                    total_maxouts_all / total_sents_all if total_sents_all else 0.0
                ),
                "a": args.a,
                "b": args.b,
                "max_trials": args.max_trials,
                "max_new_tokens": args.max_new_tokens,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"SimMark generation complete ({n_generated} docs in {total_sec:.1f}s; "
        f"mean trials/sent={total_trials_all / max(1, total_sents_all):.2f})"
    )


if __name__ == "__main__":
    main()
