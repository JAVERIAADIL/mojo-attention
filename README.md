# mojo-attention

Single-head causal attention written in Mojo, implementing step by step toward a GPU kernel.

- Nested-list version: Q·Kᵀ, scaling, causal mask, softmax, times V
- Flat-array version of Q·Kᵀ (the layout GPU buffers use)
- Both checked against a small worked example (T = 3, d = 2)

# mojo QKᵀ and benchmark against pytorch
My naive kernel is 5–34× slower than PyTorch (cuBLAS) on a T4. Two reasons:

Strided reads of K. Neighbouring threads read K values d = 64 floats apart, so a warp's reads can't be combined into one memory transaction.
No reuse. Every value of Q and K is read from global memory each time it's needed. cuBLAS loads blocks into shared memory and reuses them many times.

The gap grows with t because cuBLAS's reuse grows with matrix size (339 → 2,482 GFLOPS), while my kernel stays flat at about 46–74 GFLOPS, around 1% of the T4's FP32 peak.
