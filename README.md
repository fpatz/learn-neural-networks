# 🧠 Neural Network Playground

A small Python web app that shows **how a neural network learns**. A tiny image
(e.g. a handwritten digit, or a cat/dog photo) is down-sampled to a few pixels,
fed into the input neurons on the left, passed through an architecture you pick,
and classified by the output layer on the right.

The start page (`/`) is a welcome page: a short explanation of what a neural network is,
one illustrated card per experiment (images `/images`, names `/text`, drawing memory
`/drawing`, your library `/corpus`) and a glossary of ideas shared by all pages. Every
experiment page links back to it.

### Image mode (`/images`)

Every stage of training is animated:

1. **Input**: the image is flattened into one number per input neuron.
2. **Forward pass**: weighted sums `z = Σ a·w + b`, activations, softmax.
3. **Loss**: cross-entropy `L = −ln p(correct)` and output errors `δ = p − y`.
4. **Backpropagation**: gradients `∂L/∂w = a·δ` light up the edges, and the
   error signals `δ` flow backwards layer by layer (chain rule).
5. **Weight update**: edges morph from old to new weights (`w ← w − η·∂L/∂w`);
   you see how much the correct class's probability went up.

Two network types, both written from scratch in NumPy so every number you see in the
browser is exactly what the code computed:

- **Fully connected (MLP)** (`network.py`): every pixel is an input neuron.
- **Convolutional (CNN)** (`cnn.py`): a separate visualisation mode showing feature
  maps instead of single neurons. Watch the 3×3 / 5×5 kernels slide over the image,
  max-pooling shrink the maps, the error maps flow back (un-pooling, ReLU′) and every
  kernel collect its gradient from all positions before it is updated.

### Text mode: a tiny transformer (`/text`)

A character-level GPT (`transformer.py`, NumPy with hand-written backprop, trained with
Adam) learns from 32k baby names to invent new ones. Default: width 32, 4 heads,
2 layers, context 16, ~28k parameters; the validation loss gets from 3.30
(random guessing) to ~2.06 in about 30 s, well below the 2.46 of letter-pair
statistics.

- Positions run left to right, layers bottom to top: each character's vector in the
  **residual stream** is a block of coloured cells; attention is drawn as lines from
  earlier positions (one colour per head) – hover a column to isolate it.
- **Animate one training step**: embedding lookup → attention → MLP per layer →
  next-character probabilities at every position → per-position loss → gradients
  flowing down the residual stream and onto the attention links → Adam update.
- **Generate**: watch a name being sampled character by character (temperature,
  optional prefix); names that already exist in the dataset are marked as copied.
- **Inspect**: how surprised is the model by your own name?
- Side panels: loss vs. baselines, live samples, attention maps, a 2-D map of the
  character embeddings (vowels drift together), and all weight matrices.

### Drawing memory: a recurrent network learns a hand (`/drawing`)

An explainer for Sougwen Chung's *Drawing Operations Unit: Generation 2 – MEMORY* (2017),
whose robotic arm drew with a recurrent network trained on two decades of her drawings.
A small RNN or LSTM (`rnn.py`, NumPy with hand-written backpropagation through time) reads
drawings as sequences of pen steps `(dx, dy, pen lifted?)` and predicts each next step as a
"cloud" (mixture density output, as in Graves 2013 / sketch-rnn). It trains in under a
minute on small computer-generated archives (loops, hatching, spirals, waves) – or on
drawings you add yourself.

- **📖 The story behind this page**: the work, why a *recurrent* network, how it learns
  and draws, things to try, sources, and what is (not) known about the original.
- **Animate one training step**: pen steps → reading through time (memory, gates, the
  prediction cloud) → surprise per step → backpropagation through time (with the
  vanishing-gradient "reach" curve) → Adam update.
- **Let it draw** (temperature) and **duet**: draw a stroke, the network reads it and
  answers with a stroke of its own.
- The **memory tape** shows the hidden state at every step; hover to travel in time,
  click a neuron to colour the drawing by it. Click an archive thumbnail to see how
  surprised the network is by a drawing (another "hand" turns red).
- Compare *simple RNN* vs *LSTM* on the spirals archive (long-range memory).

### Your library: a small GPT on your own documents (`/corpus`, Apple silicon)

Trains a real (if small) GPT with a learned BPE tokenizer on the English papers and books
of the harvested Zotero library, in a few minutes on the Mac GPU via
[MLX](https://github.com/ml-explore/mlx). No inner workings here – everything is shown at
the level of tokens:

- **Generate** with confidence colouring; click any token to see the alternatives the
  model considered and **branch** the text from there.
- **Surprise heat map** of held-out documents (never trained on), with a slider/replay
  through all checkpoints of the run – watch the text "cool down" as the model learns.
- **Training timeline**: the same prompt and seed at every checkpoint.
- **Tokenizer explorer** and scoring of any text you paste.

Data preparation (`corpus/prepare.py`, ~40 s): English Zotero PDF text → ligatures,
page headers/footers, hyphenation, reference lists and table debris removed, paragraphs
reflowed and de-duplicated → 8k BPE tokenizer → ~49M training tokens. Source folder:
`~/Projects/corpus-harvester/corpus` (override with `LNN_CORPUS_SOURCE`). Training runs
as a separate process (`corpus/train.py`) and writes checkpoints, losses, samples and
per-token surprise to `data/corpus_runs/<run>/`, so the page can be reloaded at any time.

## Run

```bash
uv run learn-neural-networks          # → http://127.0.0.1:5050
uv run learn-neural-networks --port 8000 --host 0.0.0.0
```

On a Mac without any developer tools, one line in the Terminal app installs
[uv](https://docs.astral.sh/uv/) (no admin password, no Xcode/git needed), downloads the
project from GitHub to `~/learn-neural-networks`, starts it and opens the browser. It also puts a
*Neural Network Playground* launcher on the Desktop, which updates and starts the
playground on a double-click. Running it again is safe:

```bash
curl -fsSL https://raw.githubusercontent.com/fpatz/learn-neural-networks/main/scripts/install-mac.sh | bash
```

The datasets are downloaded on first use, from the UI:

| dataset | classes | download | notes |
|---|---|---|---|
| MNIST | 0–9 | 11 MB | MLP on 6×6 pixels: ~85–90%; CNN on 16×16: ~97% |
| Baby names (makemore) | 27 characters | 0.2 MB | text mode |
| Cats vs dogs (CIFAR-10) | cat, dog | 163 MB once, cached as a ~12 MB `.npz` | MLP plateaus at ~60% at any resolution; CNN reaches ~72–75% |

Cats vs dogs training images are randomly mirrored (data augmentation). The live
test accuracy and confusion matrix use a fixed subset of 2,000 test images.

Data is cached in `./data` (override with `LNN_DATA_DIR`).

## Things to try

- **▶ Animate one training step**: tick *pause after each phase* and use
  *Next phase* (or the space bar) to go through it at your own pace.
- **⏵ Train continuously**: watch the loss curve, the confusion matrix and the
  *"what the first hidden layer looks for"* weight images take shape.
  Switch *edges → last gradient* to see where the corrections happen.
- Hover any neuron to see its `z`, activation, `δ` and bias; hover a
  first-layer neuron to see its incoming weights as an image.
- Draw a digit on the pad (MNIST) or upload a photo (cats vs dogs).
- **MLP vs CNN on cats vs dogs**: train both and compare. The MLP memorises the
  training photos (train accuracy rises, test accuracy stays ~60%); the CNN
  generalises because the same filter detects a pattern at any position.
- Experiments: learning rate too high (oscillation), sigmoid vs ReLU,
  *no hidden layer* (logistic regression), 3×3 input, deep and narrow networks,
  and why cats vs dogs is so much harder than digits.

Keyboard: `s` = animated step, `t` = start/stop training, `space` = next phase,
`g` = generate (text mode), `d` = let it draw (drawing mode). Reloading or switching tabs keeps the current networks.

## Layout

```
src/learn_neural_networks/
  network.py   NumPy MLP: forward, backward (explicit δ per layer), SGD/momentum
  cnn.py       NumPy CNN: conv (im2col via sliding windows), ReLU, max-pool, dense head
  transformer.py  NumPy character-level GPT: attention, LayerNorm, MLP, Adam, sampling
  text_app.py  JSON API of the text mode (/api/text/…)
  rnn.py       NumPy RNN/LSTM with mixture density output, BPTT, Adam, drawing/sampling
  drawings.py  synthetic drawing archives, "My drawings", strokes → pen-step sequences
  drawing_app.py  JSON API of the drawing mode (/api/drawing/…)
  corpus/      prepare.py (cleaning + tokenizer), model.py (MLX GPT), train.py (timed run)
  corpus_app.py  JSON API of the library mode (/api/corpus/…), launches training processes
  datasets.py  download, cache, crop & area-resample to res×res
  app.py       Flask JSON API (one in-memory training session)
  static/      welcome.html, style.css,
               images.html,
               js/{main,netview,animator,cnnview,cnnanimator,panels,common}.js
               text.html, js/text/{main,view,animator,panels}.js
               drawing.html, js/drawing/{main,view,animator}.js
               corpus.html, js/corpus/main.js
```
