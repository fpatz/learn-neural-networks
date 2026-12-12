"""Turn the harvested text collection into a small, clean training set.

Selection: English PDF text from the Zotero library (papers and books) – one consistent
"voice" of technical prose, which a small model learns much faster than a mix of
languages, chats and code.

Cleaning (PDF text is messy): ligatures, page breaks, hyphenation, page headers/footers,
reference lists, number/table debris, hard line breaks → reflowed paragraphs, and
paragraph-level de-duplication. Whole files are held out for validation.

Output (data/corpus/): tokenizer.json, train.bin / val.bin (uint16 token ids),
meta.json (statistics, held-out passages and prompts for the visualisations).

    uv run python -m learn_neural_networks.corpus.prepare [--source DIR] [--vocab 8192]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from ..datasets import DATA_DIR

OUT_DIR = DATA_DIR / "corpus"
DEFAULT_SOURCE = Path(os.environ.get("LNN_CORPUS_SOURCE", Path.home() / "Projects/corpus-harvester/corpus"))
SUBDIR = "Zotero"

STOP_EN = {
    "the", "and", "of", "to", "in", "is", "that", "for", "with", "on",
    "as", "are", "this", "be", "by", "it", "from", "an", "or", "which", "can", "we",
}  # fmt: skip
STOP_DE = {
    "der", "die", "das", "und", "ist", "nicht", "mit", "für", "auf", "ein",
    "eine", "zu", "von", "den", "im", "sich", "auch", "es", "wir",
}  # fmt: skip
PROMPTS = [
    "The main advantage of this approach is",
    "In this paper, we",
    "A digital twin is",
    "The operating system",
    "Machine learning",
]


def progress(path: Path | None, **kw) -> None:
    """Report progress to stdout and (for the web UI) a small JSON file."""
    print(" ".join(f"{k}={v}" for k, v in kw.items()), flush=True)
    if path:
        path.write_text(json.dumps(kw))


# ----------------------------------------------------------------------------- cleaning

_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\u00ad": ""}
_REF_HEADING = re.compile(r"^\s*(references|bibliography|literature cited|literatur)\s*$", re.I | re.M)
_JUNK_LINE = re.compile(r"^[\W\d_]*$|^\s*(page|seite)?\s*\d+\s*(of\s*\d+)?\s*$|^\s*(https?://|doi:|www\.)\S*\s*$", re.I)


def is_english(text: str) -> bool:
    words = re.findall(r"[a-zäöüß]+", text[:100_000].lower())
    en = sum(w in STOP_EN for w in words)
    de = sum(w in STOP_DE for w in words)
    return en > 3 * max(de, 1) and en > 0.08 * max(len(words), 1)


def good_paragraph(p: str) -> bool:
    if len(p) < 120:
        return False
    tokens = p.split()
    words = [t for t in tokens if re.fullmatch(r"[A-Za-z][a-z]+[,.;:]?", t)]
    if len(words) < 0.6 * len(tokens):  # tables, formulas, garbled two-column text
        return False
    single = sum(len(t) == 1 for t in tokens)
    if single > 0.15 * len(tokens):  # "e x t r a c t e d   l i k e   t h i s"
        return False
    stop = sum(t.lower().strip(",.;:") in STOP_EN for t in tokens)
    return stop >= 0.08 * len(tokens)  # real sentences, not keyword lists


def clean(text: str) -> list[str]:
    """PDF text → list of clean paragraphs."""
    for a, b in _LIGATURES.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKC", text).replace("\f", "\n").replace("\ufffd", "")
    # drop the reference list if it is in the last third of the document
    m = list(_REF_HEADING.finditer(text))
    if m and m[-1].start() > 0.66 * len(text):
        text = text[: m[-1].start()]
    lines = text.split("\n")
    # page headers/footers: short lines that repeat many times in the same document
    counts = Counter(ln.strip() for ln in lines if 0 < len(ln.strip()) < 80)
    repeated = {ln for ln, c in counts.items() if c >= 4}
    # keep empty lines: they separate paragraphs
    kept = [ln for ln in lines if not ln.strip() or (ln.strip() not in repeated and not _JUNK_LINE.match(ln))]
    text = "\n".join(kept)
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)  # de-hyphenate across line breaks
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        p = re.sub(r"\s+", " ", block).strip()  # reflow hard line breaks
        p = re.sub(r"\[\d+(?:[,–-]\s*\d+)*\]", "", p)  # citation markers [12], [3-5]
        p = re.sub(r" {2,}", " ", p)
        if good_paragraph(p):
            paragraphs.append(p)
    return paragraphs


# ----------------------------------------------------------------------------- main


def prepare(source: Path, vocab: int, val_frac: float, max_chars: int, status: Path | None) -> dict:
    from tokenizers import (
        Tokenizer,
        decoders,
        models,
        normalizers,
        pre_tokenizers,
        trainers,
    )

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted((source / SUBDIR).rglob("*.txt"))
    if not files:
        raise SystemExit(f"no text files found under {source / SUBDIR}")
    random.Random(0).shuffle(files)

    docs: list[tuple[str, list[str]]] = []
    seen_files: set[bytes] = set()
    seen_paras: set[bytes] = set()
    stats = Counter()
    for k, f in enumerate(files):
        raw = f.read_bytes()
        h = hashlib.blake2b(raw, digest_size=16).digest()  # de-duplication only
        stats["files_total"] += 1
        stats["chars_raw"] += len(raw)
        if h in seen_files:
            stats["files_duplicate"] += 1
            continue
        seen_files.add(h)
        text = raw.decode("utf-8", errors="replace")
        if not is_english(text):
            stats["files_not_english"] += 1
            continue
        paras = []
        for p in clean(text):
            ph = hashlib.blake2b(p.encode(), digest_size=16).digest()
            if ph not in seen_paras:
                seen_paras.add(ph)
                paras.append(p)
        if sum(map(len, paras)) < 2000:
            stats["files_too_little_text"] += 1
            continue
        docs.append((f.name, paras))
        stats["files_used"] += 1
        stats["chars_clean"] += sum(map(len, paras)) + len(paras)
        if k % 100 == 0:
            progress(status, stage="cleaning", done=k, total=len(files))
        if stats["chars_clean"] >= max_chars:
            break

    n_val = max(3, int(len(docs) * val_frac))
    val_docs, train_docs = docs[:n_val], docs[n_val:]
    join = lambda ds: ["\n".join(ps) + "\n" for _, ps in ds]  # noqa: E731  one paragraph per line
    train_texts, val_texts = join(train_docs), join(val_docs)

    progress(status, stage="tokenizer", done=0, total=1)
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, min_frequency=2, special_tokens=["<|doc|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )  # fmt: skip
    tok.train_from_iterator(train_texts[: max(50, len(train_texts) // 2)], trainer)
    tok.save(str(OUT_DIR / "tokenizer.json"))
    doc_id = tok.token_to_id("<|doc|>")

    def encode(texts: list[str], name: str) -> int:
        ids: list[np.ndarray] = []
        for i in range(0, len(texts), 64):
            for enc in tok.encode_batch(texts[i : i + 64]):
                ids.append(np.array([doc_id, *enc.ids], dtype=np.uint16))
            progress(status, stage=f"encoding {name}", done=min(i + 64, len(texts)), total=len(texts))
        arr = np.concatenate(ids)
        arr.tofile(OUT_DIR / f"{name}.bin")
        return len(arr)

    n_train = encode(train_texts, "train")
    n_val_tok = encode(val_texts, "val")

    # held-out passages for the "surprise" heatmap: whole paragraphs of unseen documents
    rng = random.Random(1)
    passages = []
    for _, paras in rng.sample(val_docs, min(len(val_docs), 40)):
        cands = [p for p in paras if 400 <= len(p) <= 900]
        if cands:
            passages.append(rng.choice(cands))
        if len(passages) == 6:
            break

    meta = {
        "source": str(source / SUBDIR),
        "vocab_size": tok.get_vocab_size(),
        "doc_token": doc_id,
        "train_tokens": n_train,
        "val_tokens": n_val_tok,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "chars_per_token": stats["chars_clean"] / max(n_train + n_val_tok, 1),
        "stats": dict(stats),
        "passages": passages,
        "prompts": PROMPTS,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    progress(status, stage="done", done=1, total=1)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare the text corpus for the transformer")
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="harvested corpus folder")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--max-mb", type=float, default=400, help="stop after this much clean text")
    ap.add_argument("--status", type=Path, default=None, help="write progress JSON here")
    a = ap.parse_args(argv)
    meta = prepare(a.source.expanduser(), a.vocab, a.val_frac, int(a.max_mb * 1e6), a.status)
    s = meta["stats"]
    print(
        f"\n{s['files_used']} of {s['files_total']} files used "
        f"({s.get('files_not_english', 0)} not English, {s.get('files_duplicate', 0)} duplicates, "
        f"{s.get('files_too_little_text', 0)} too little clean text)\n"
        f"{s['chars_raw'] / 1e6:.0f} MB raw → {s['chars_clean'] / 1e6:.0f} MB clean → "
        f"{meta['train_tokens'] / 1e6:.1f}M train + {meta['val_tokens'] / 1e6:.2f}M val tokens "
        f"({meta['chars_per_token']:.2f} chars/token), {meta['seconds']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
