# Files

- [NumPy MLP and CNN](mlp-and-cnn.md) - The hand-written fully connected network (network.py) and convolutional network (cnn.py). Covers forward and backward formulas, the trace objects kept for visualisation, initialisation, max-pool gradient routing, SGD with momentum, and the invariants the API relies on.
- [NumPy character-level transformer (TinyGPT)](tiny-transformer.md) - The decoder-only transformer in transformer.py. Covers its parameter dictionary, pre-LayerNorm blocks with causal multi-head attention, hand-written backward pass, padding-mask loss, Adam optimiser, sampling, and the GptTrace fields that the text visualisation draws.
