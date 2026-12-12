# Files

- [Corpus mode: data preparation](data-preparation.md) - How corpus/prepare.py turns harvested Zotero PDF text into cleaned English paragraphs, a byte-level BPE tokenizer, uint16 token files and meta.json for the corpus GPT.
- [Corpus mode: MLX GPT and timed training runs](mlx-model-and-training.md) - The MLX GPT used in corpus mode (presets, tied output layer, atomic checkpoints, score/sample helpers) and the time-budgeted training process that writes status, metrics, evaluations and checkpoints into a run folder.
- [Corpus mode: web API, subprocesses and run monitoring](web-api-and-runs.md) - How corpus_app.py launches the prepare and train scripts as child processes, reads their run folders incrementally, detects dead runs, caches the tokenizer and latest checkpoint, and serves generation, scoring and tokenizer endpoints to corpus/main.js.
