# mojo-attention

Single-head causal attention written in Mojo, implementing step by step toward a GPU kernel.

- Nested-list version: Q·Kᵀ, scaling, causal mask, softmax, times V
- Flat-array version of Q·Kᵀ (the layout GPU buffers use)
- Both checked against a small worked example (T = 3, d = 2)

Next: move Q·Kᵀ to a GPU kernel, then profile it against PyTorch.
