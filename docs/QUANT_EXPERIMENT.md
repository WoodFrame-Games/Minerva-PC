# Can MINERVA compress models itself? Measured, 16.12.2026

Question: we have a universal runner - is it worth building an app that
compresses models itself?

Method: Qwen3-4B, BF16 source, wikitext-2 validation (923 KB calibration /
231 KB held-out for perplexity), `llama-imatrix --chunks 200 -c 512`,
`llama-quantize`, `llama-perplexity -c 512`. Same held-out text for every
variant, so the numbers are comparable.

| variant | size MB | PPL | vs plain Q4 |
|---|---:|---:|---:|
| Q5_K_M | 2756 | **17.58** | -3.4% |
| Q4_K_M + attn Q6_K mix | 2602 | 17.85 | -1.9% |
| unsloth Q4_K_M (their dynamic mix) | 2382 | 18.08 | -0.7% |
| plain Q4_K_M | 2382 | 18.20 | - |
| Q4_K_M + imatrix | 2382 | 18.33 | +0.7% |
| Q4_0 | 2260 | 18.41 | +1.2% |
| IQ4_XS + imatrix | 2166 | 18.79 | +3.2% |
| Q2_K | 1592 | 49.35 | 2.7x worse |
| Q4_K_M, 4 of 36 layers pruned | 2139 | 107924 | destroyed |
| TQ2_0 (ternary, no QAT) | 1204 | 1299928 | destroyed |

Readings:

* **imatrix did not help here.** 18.33 against 18.20 plain - inside the
  +-0.42 chunk noise, and not in the helpful direction. Importance matrices
  are usually calibrated on more text and a more diverse corpus; 200 chunks
  of wikitext is thin.
* **IQ4_XS is worse than Q4_K_M** (18.79 vs 18.20) at a smaller size - the
  same thin imatrix, and i-quants lean on it harder than k-quants do.
* **Per-layer precision works but loses to the simple answer.** The
  attention-Q6 mix beats plain Q4 (17.85) yet loses to plain Q5_K_M
  (17.58) - and Q5 costs 154 MB more than the mix, which is within the
  same size class. Spending the budget on a uniform higher quant was
  better than spending it on chosen tensors, at least with this scoring.
* **Unsloth's dynamic mix already sits at 18.08** - slightly better than
  our plain Q4 at the same size - so their allocation captures what our
  hand-made mix captures, and it is already published.
* **Naive compression destroys models.** Ternarization without QAT is a
  million-plus PPL; pruning 4 layers without healing is a hundred
  thousand. Both are established axes, and both need training to work -
  BitNet trains ternary weights, SparseGPT heals pruned ones. Post-hoc
  bit-fiddling is not compression.

Conclusion for the "compressor app": on quality grounds the case is weak.
A MINERVA quantizer would have to beat Unsloth's dynamic quants to be
worth its code, and this experiment says the easy wins are already taken
by them. The differentiated angle is not quality but **budget**: choosing
the bpw that fits *this* device's measured RAM/VRAM (our `ctx_plan` and
`sysinfo`) instead of a fixed average. That is a small planner, not a new
quantizer, and `llama-quantize --target-size` already covers part of it.

Tools: `llama-quantize`, `llama-imatrix`, `llama-perplexity` are built in
`C:\Work\llama.cpp\build-vulkan\bin`.
