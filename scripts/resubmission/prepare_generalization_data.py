#!/usr/bin/env python3
"""Prepare book-disjoint BookSum splits for Table 9.

Saves HuggingFace datasets directly under ``--output-dir`` without touching any
existing C4 directories. Every dataset uses the exact ``{"text": ...}`` schema
expected by ``watermarking.generate``, ``watermarking.detect``, ``attacks``,
and ``quality``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from datasets import Dataset, load_dataset

SEED = 42
MIN_WORDS = 220

_MULTI_SPACE_RE = re.compile(r"\s+")


def _det_key(tag: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{tag}".encode("utf-8")).digest()


def _clean_booksum_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def _load_booksum_by_book(min_words: int = MIN_WORDS) -> dict[str, list[str]]:
    """Load unique BookSum summary_text documents grouped by book id (bid)."""
    by_book: dict[str, list[str]] = defaultdict(list)
    seen_texts: set[str] = set()
    for split in ("train", "validation", "test"):
        ds = load_dataset("kmfoda/booksum", split=split)
        for row in ds:
            txt = row.get("summary_text")
            if not isinstance(txt, str):
                continue
            cleaned = _clean_booksum_text(txt)
            if len(cleaned.split()) < min_words or cleaned in seen_texts:
                continue
            seen_texts.add(cleaned)
            bid = str(row.get("bid") or row.get("book_id") or "unknown")
            by_book[bid].append(cleaned)
    return dict(by_book)


def _save_if_missing(out_dir: Path, name: str, data: dict[str, list], force: bool) -> Path:
    target = out_dir / name
    if target.exists() and not force:
        print(f"[skip existing] {target}")
        return target
    Dataset.from_dict(data).save_to_disk(str(target))
    print(f"[saved] {target} ({len(data['text'])} rows)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    manifest: dict[str, object] = {"seed": SEED, "min_words": MIN_WORDS, "datasets": {}}

    # BookSum (book-disjoint across val vs human!)
    print("Loading BookSum summaries grouped by book (bid)...")
    bs_by_book = _load_booksum_by_book()
    book_ids = sorted(bs_by_book.keys(), key=lambda b: _det_key(f"bs-book:{b}"))
    total_bs = sum(len(v) for v in bs_by_book.values())
    print(f"Found {total_bs} unique BookSum summaries across {len(book_ids)} books")

    # Assign whole books to val pool until >= 1024, remaining books to human pool
    val_pool: list[tuple[str, str]] = []
    human_pool: list[tuple[str, str]] = []
    val_books: set[str] = set()
    human_books: set[str] = set()
    for bid in book_ids:
        docs = sorted(bs_by_book[bid], key=lambda t: _det_key(f"bs-doc:{bid}:{t[:80]}"))
        if len(val_pool) < 1024:
            val_books.add(bid)
            val_pool.extend((bid, d) for d in docs)
        else:
            human_books.add(bid)
            human_pool.extend((bid, d) for d in docs)

    assert val_books.isdisjoint(human_books), "BookSum val and human books must be disjoint!"
    if len(val_pool) < 1024 or len(human_pool) < 1024:
        raise RuntimeError(
            f"BookSum book-disjoint pools too small: val={len(val_pool)}, human={len(human_pool)}"
        )

    # Shuffle within val_pool and human_pool deterministically
    val_pool.sort(key=lambda item: _det_key(f"bs-val:{item[0]}:{item[1][:80]}"))
    human_pool.sort(key=lambda item: _det_key(f"bs-hum:{item[0]}:{item[1][:80]}"))

    bs_splits = [
        ("booksum-val-def-256", val_pool[0:256]),
        ("booksum-human-def", human_pool[: min(2048, len(human_pool))]),
    ]
    for name, items in bs_splits:
        texts = [t for _, t in items]
        bids = [b for b, _ in items]
        _save_if_missing(out_dir, name, {"text": texts, "bid": bids}, args.force)
        manifest["datasets"][name] = {
            "rows": len(texts),
            "unique_books": len(set(bids)),
            "disjoint_unit": "book_id (val vs human strictly disjoint)",
        }

    manifest_path = out_dir / "resubmission_generalization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
