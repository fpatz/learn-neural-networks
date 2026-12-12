---
type: pipeline
title: "Corpus mode: data preparation"
description: How corpus/prepare.py turns harvested Zotero PDF text into cleaned English paragraphs, a byte-level BPE tokenizer, uint16 token files and meta.json for the corpus GPT.
tags: [corpus, data-preparation, tokenizer, cleaning, bpe]
verified:
  - by: openwiki/0.9.0
    at: 2026-12-12T21:01:07.034Z
sources:
  - id: openwiki-source-f9da8374d9e55f32200f2aa4
    resource: repo://src/learn_neural_networks/corpus/prepare.py
  - id: openwiki-source-a0c7f80f4081fd86e71e3497
    resource: repo://tests/test_corpus.py
generated: { by: "pi", at: "2026-12-12T21:01:07.034Z" }
---

# Corpus mode: data preparation

`learn_neural_networks.corpus.prepare` is a standalone script that builds the
training set for the [MLX GPT](mlx-model-and-training.md). It runs either from
the command line or as a child process started by the
[corpus web API](web-api-and-runs.md):

```bash
uv run python -m learn_neural_networks.corpus.prepare [--source DIR] [--vocab 8192] \
    [--val-frac 0.02] [--max-mb 400] [--status FILE]
```

## Input selection

- The source folder defaults to `LNN_CORPUS_SOURCE`, or
  `~/Projects/corpus-harvester/corpus` if that is unset. Only `*.txt` files
  under its `Zotero/` subdirectory are used (recursive `rglob`).
- Files are shuffled with a fixed seed (`random.Random(0)`), so the selection
  and train/validation split are reproducible.
- Exact duplicate files are skipped using a BLAKE2b hash of the raw bytes.
- `is_english` keeps a file only if English stop words are more than 3× as
  frequent as German ones and make up more than 8% of all words in the first
  100k characters.
- After cleaning, files with fewer than 2000 characters of usable paragraphs
  are dropped.
- Collection stops once `--max-mb` of clean text has been gathered.

## Cleaning rules (`clean`)

`clean(text)` turns PDF-extracted text into a list of paragraphs:

1. Replace ligatures (ﬀ, ﬁ, ﬂ, …) and soft hyphens, apply NFKC normalisation,
   and turn form feeds into newlines.
2. Cut the reference list: the last heading matching
   *References / Bibliography / Literature cited / Literatur* is removed, together
   with everything after it, but only if it starts in the last third of the
   document.
3. Remove page headers/footers: short lines (< 80 chars) that occur at least
   4 times in the document. Also remove "junk" lines such as bare numbers,
   "page N of M" and lone URLs/DOIs. Blank lines are kept because they
   separate paragraphs.
4. De-hyphenate words split across line breaks (`sched-\nuler` → `scheduler`).
5. Split on blank lines, reflow whitespace, and strip numeric citation markers
   such as `[12]` and `[3-5]`.
6. Keep a paragraph only if `good_paragraph` accepts it: at least 120 chars,
   ≥ 60% word-like tokens, ≤ 15% single-character tokens, and ≥ 8% English stop
   words. This rejects tables, formulas, letter-spaced garbage and keyword
   lists.

Paragraphs are also de-duplicated across the whole corpus by hash, which
removes boilerplate repeated across papers.

## Split, tokenizer and outputs

- **Validation hold-out is by whole document.** The first
  `max(3, len(docs) * val_frac)` shuffled documents become validation, so the
  held-out "surprise" passages are guaranteed to be unseen text.
- Each document becomes one string with one paragraph per line.
- A byte-level BPE tokenizer (HuggingFace `tokenizers`) is trained with
  `min_frequency=2` and one special token `<|doc|>`, on at most half of the
  training documents (but at least 50), to bound time.
- Each document is encoded and prefixed with the `<|doc|>` id. Everything is
  concatenated and written as raw `uint16` arrays to `train.bin` and `val.bin`.
  The vocabulary must therefore stay below 65 536.

All outputs go to `DATA_DIR/corpus/` (see
[running and configuration](../operations/running-and-configuration.md)):

| File | Contents |
|---|---|
| `tokenizer.json` | the trained BPE tokenizer |
| `train.bin`, `val.bin` | `uint16` token ids |
| `meta.json` | vocab size, `<\|doc\|>` id, token/doc counts, chars per token, filter statistics, up to 6 held-out passages (400–900 chars) and the fixed generation prompts |

`meta.json["passages"]` and `meta.json["prompts"]` are what the trainer
evaluates periodically and what the UI uses for the surprise heat map and the
training timeline.

## Progress reporting

`progress(path, **kw)` prints `key=value` pairs and, when `--status` is given,
overwrites a small JSON file. The web API passes
`DATA_DIR/prepare_status.json` and polls it. Stages are `cleaning`,
`tokenizer`, `encoding train` / `encoding val`, and `done`. A missing source
folder aborts with `SystemExit("no text files found …")`. The API then sees a
non-zero exit code.

## Tests

`tests/test_corpus.py` covers the cleaning rules (de-hyphenation and reflow,
citation-marker removal, repeated-header removal, table-debris rejection,
reference-list cut) and the English/German language filter. See the
[test suite](../testing/test-suite.md).
