# Structure

What each group in [`patches/`](patches) contains, its switches (default in brackets), where its ideas and code come from, and the lossy parts with their
KLD.  What changed when is in [HISTORY.md](HISTORY.md).  Written with Claude (AI).

The patches apply to official llama.cpp `6ea86e841`, in this order ([BUILD.md](BUILD.md)):

- the seven J groups, in the order of inference (`J<n>-6ea-<part>-v<version>.patch`): J1 attention v27.1, J2 prefill v27.1, J3 decode v33, J4 sampling v4.1,
  J5 speculative v11, J6 step v31, J7 state v9.1;
- FW1 (`FW1-6ea-wmma-v13.patch`): the prefill GEMMs on kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma);
- C0001, C0002, C0004, C0006, C0007, C0008 (`C000<n>-6ea-<part>-v1.patch`): defaults and three checks;
- G1-G6 (`G<n>-6ea-<part>-v<version>.patch`), outside the inference steps: model-scan v2, tool-text v1.1, windows-wddm v2, multi-gpu v1.2, server-scheduling v1,
  kv-window v2.1;
- [`kernel-asm/`](kernel-asm/README.md), optional and not a patch: 40 of J1's and J3's kernels as assembly.

A group alone is not guaranteed to build; nearly every part has a switch.  A version with a decimal is a group adapted to a new base.

Types: `speed` = faster, the same output; `memory` = less VRAM, the same output; `speed/diff` = faster, the output differs within the run-to-run floor;
`speed/lossy` = faster, error above the floor; `speed/trade-off` = faster on some workloads, slower on others; `sampling` = changes the sampling rule, not the
logits; `guard` = acts only in a failure case; `fix` = corrects a fault.

## Lossy parts

KLD as multiples of the run-to-run floor (zh / en): Qwen3.8-27B UD-Q5_K_M, 400 teacher-forced tokens after a 48K-token prefix, against the same build with every
switch off.  Generation = the worst of the decode / verify widths 1, 6 and 16; prompt processing = one 400-token batch.  Floor: generation 0.0017 / 0.0005,
prompt processing 0.0057 / 0.0011.  Measured 2026-11-09; the defaults at 8K and 32K: [HISTORY.md](HISTORY.md#2026-11-30-kld-measured-on-r382).

| part | group | KLD, generation | KLD, prompt processing |
|---|---|---|---|
| K1 (fp8 prefill matmuls) | J2 | 1.42× / 1.72× | 4.01× / 4.35× |
| F8 (fp8 prefill attention) | J1 | 1.05× / 1.18× | 1.19× / 1.52× |
| M4 (MXFP4 weights only) | J2 | 0.0021 / 0.0009 (absolute) | 0.0126 / 0.0035 (absolute) |
| mmvk | J3 | 0.82× / 0.59× | 0 |
| 9-16 row verification | J1 | 0.92× / 1.06× | 0 |
| `q8_0r` cache (against `q8_0`) | J1 | 0.84× / 0.53× | 0 |
| **all defaults** | | **1.54× / 1.78×** | **4.54× / 4.72×** |

The prompt-processing column is K1, and applies to tools that score every token of a prompt (perplexity): set `FRANK_KQ_BLAS=f16` there.  In generation the first
token of a reply comes from the prompt tail (J2), not from K1's matmuls, and later tokens read the prompt through the KV cache: the generation column.

Parts that came after the table, on Qwen3.8-27B UD-Q4_K_XL.  "Hard questions" are 22 tool-using questions; "17 positions" are places where replies to them part on
small differences; "copied numbers" are 1,076 positions that copy a number out of a tool result.  In brackets, the same build without the part.

- **Power-of-two fp8 scales** (`FRANK_FP8_POW2`, on): against a clean reference the KLD at the 17 positions is slightly lower than without (0.0066, 0.0074).
- **Output projections in f16** (`FRANK_KQ_BLAS_OUT16`, off): against an all-f16 run the KLD at the 17 positions falls from 0.0092 to 0.0052; prefill is slower.
- **IQ4_XS / IQ4_NL / MXFP4 through mmvk** (`FRANK_MMVK_EXT`, on): 17 positions, KLD 0.00279 (0.00266); 400 tokens of Chinese / English 0.00186 / 0.00076 (0.00210 /
  0.00077); copied numbers 0.000109 (0.000106), top-1 1,076 (1,074) of 1,076.
- **NVFP4 through mmvk** (`FRANK_MMVK_EXT`, on), on an NVFP4 build of the model: 17 positions 0.00306 (0.00319); 400 tokens 0.00293 / 0.00067 (0.00294 / 0.00061); copied
  numbers 0.000127 (0.000131), top-1 1,074 (1,074); hard questions, 18 (18) of 44 replies pass.
- **Q8_1 correction sums** (J3 and RB, as official llama.cpp's [#31247](https://github.com/ggml-org/llama.cpp/pull/31247)): the fused kernels store the scale times the
  sum of the rounded values.  In the batches MMQ takes the KLD is 0.22-0.33 of what it was.
- **K1's activations as f16** (FW1, `FRANK_KQ_BLAS_ACT16`, on): about 0.015 % of the fp8 values differ, all next to 0.  Against official llama.cpp without fp8, one
  400-token batch, mean of four prefill splits: KLD 0.0262 / 0.0019 (0.0253 / 0.0019), where one split differs from another by 0.002 / 0.0004.  17 positions 0.0068
  (0.0069); copied numbers top-1 1,074 of 1,076; hard questions at temperature 1.0, 106 (98) of 176 replies pass.

Models with 16 query heads per KV head (Muse-Glimmer-1.5-30B):

- **F8 with int8 scores** (J1, `FRANK_FA_FP8_G16`, on), from 12288 KV cells: against exact attention (f32 throughout), 400
  teacher-forced tokens after 98K tokens: KLD 0.00219 / 0.00087 (zh / en), where official llama.cpp's f16 attention has 0.00652 / 0.00109.  The f16 kernel sums the values in f16, which loses
  small weights in a long context; F8 sums them in f32.

**The boost of coupled drafts** (J5, `FRANK_SPEC_BOOST`, off) changes which drafts stay, not the logits.  At `1.4286` and temperature 1.0 about 1.8 % of the
probability moves (0.7 % at 0.3); no token becomes more than 1.4286 times as likely, and none the model keeps is dropped.  Greedy decoding is unchanged.

## RB the rdna-boosts code

RB is the code of [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) r453 (`v18-8e821c729-r453`) that these patches keep and maintain
(MIT, Copyright (c) 2026 stew675 and the rdna-boosts contributors: [LICENSE](third_party/rdna-boosts/LICENSE), [NOTICE](third_party/rdna-boosts/NOTICE)), with three later
fixes: r457's for [issue #418](https://github.com/stew675/llama-cpp-rdna-boosts/issues/418), r583's IQ3_S path
([#596](https://github.com/stew675/llama-cpp-rdna-boosts/issues/596)) and r661's 24-bit scale multiply (PR #667).  Each part is in the patch of the group it belongs to, and
every hand-written file it adds or changes says so in its first lines.

- **Kept**, for dense models on RDNA4: its attention kernels, Gated DeltaNet fusions, quantized matvec and matmul kernels, fusions, graph and scheduling changes, the
  DFlash2 and MTP drafters, and the server's slot scheduling and options.
- **Left out**: what it has only for MoE models, for other model families, for other GPUs, for experiments, and what official llama.cpp now does as well or better.
- **Replaced by our own code**: the KV store (J1) and the Gated DeltaNet prefill and convolution (J2); there the switch's `0` arm is official llama.cpp's path.  J3's small
  kernels keep the RB kernels they stand in for as their `0` arm.
- **Its flash-attention kernels** are in files of their own (`fattn-own-*`, `fattn-own-instances/`), a copy of official llama.cpp's with RB's changes.  The official files
  stay as they are but for four lines in `fattn.cu` that hand an op to the copy (`FRANK_FA_OWN=0`: every op to the official ones).

Its switches keep rdna-boosts' names: [SWITCHES-RB.md](SWITCHES-RB.md).

## J1 attention

The KV cache of the full-attention layers and every kernel that reads it, for prefill, decode and draft verification.

| part | what | switch | type |
|---|---|---|---|
| F8 | prefill flash attention in fp8 from a `q8_0` or `q8_0r` cache, for batches of 32 tokens or more over 512 KV cells or more; no f16 staging copy.  The row sum is counted from the rounded fp8 probabilities.  With 16 query heads per KV head (128-dim heads, an `f16` or `q8_0` cache) the scores come from int8 queries and keys and the probabilities times the values from fp8, on batches that read 12288 KV cells or more | `FRANK_FA_FP8` (on), `FRANK_FA_FP8_G16` (on) | speed/lossy |
| `q8_0r` cache | a KV type whose rows hold 256 8-bit codes followed by their 8 scales, with its own decode / verify kernel: one pass over the KV for the whole GQA group, with split points that do not move with the KV length or the number of queries, so decode and verification of a token give the same numbers.  Only the layers the kernel takes get it (head 256, at most 6 query heads per KV head, no attention sinks); the others keep `q8_0`, and the log names them | `-ctk q8_0r -ctv q8_0r`; `FRANK_FA_Q8R` (on) | speed/diff |
| `q8_0r` verification up to 31 rows | a verification batch of 9-31 tokens keeps the packed KQ mask, so the `q8_0r` kernel takes it instead of f16 copies of K and V.  It matters without J6's loop.  `2`: a prompt's 9-31 token tail too | `FRANK_FA_Q8R_PACKED` (1) | speed/diff |
| 9-16 row verification | with a `q8_0` cache, from 8192 KV cells, a verify batch of 9-16 rows runs as two halves through the decode band; each row gets the result a batch of up to 8 rows gives | `FRANK_FA_BAND_SPLIT` (on), `_MIN_KV` (8192) | speed/diff |
| own KV store | the K / V rows written in the kernel that applies the norm and RoPE (and the Hadamard rotation); Q / K pairs in one launch, also for models whose Q has a norm of its own (Gemma 3 / 4, Qwen3 dense) | `FRANK_OWN_KVW` (on) | speed |
| Gemma 4's V norm | runs with the kernel behind it: in the Q / K pair with an `f16` or `f32` cache, with the Hadamard rotation in a quantized one; heads of up to 256 values | `FRANK_KVW_VNORM` (on) | speed |
| the decode / verify band for more shapes | the band's one block of 8 rows costs the same for 1 to 8 rows, the tile kernel's time grows with every row.  Head 128 with 5-7 query heads per KV head, above a work threshold; head 256 from 2048 KV cells while the server drafts; head 128 with 1-4, 8 or 16 query heads per KV head and an `f16` cache while it drafts, for batches of at least 6 rows (4 with 16 query heads) over 4096 cells | `FRANK_FA_BAND_WMMA_H128` (auto), `FRANK_FA_BAND_H256_SPEC` (on), `FRANK_FA_BAND_LOWGQA` (auto) and their thresholds ([SWITCHES.md](SWITCHES.md#tuning-normally-unset)) | speed/diff |
| masked KV groups skipped | the band skips the KV groups every row masks (the other slots' cells of a unified cache) | `FRANK_FA_BAND_SKIP` (on) | speed |
| shared KQ block table | the layers of one graph evaluation share the mask's block table | `FRANK_FA_KQ_BLOCKS_REUSE` (on) | speed |
| derived mask reused | the graph of a hybrid model, or of one with sliding-window layers, that reads the derived KQ mask is reused instead of rebuilt for every batch of more than 8 tokens | `FRANK_KQ_MASK_DERIVED_REUSE` (on) | speed |
| packed mask for 9-16 rows | verify batches and DFlash2 blocks of 9-16 rows read the packed attention mask, as smaller ones do: J6's loop then runs with drafts of 8 or more | `FRANK_KQ_VERIFY_PACKED` (on) | speed/diff |
| the KV cache split over blocks by our own rule | the runtime's occupancy answer, which the attention kernels planned with, depends on the ROCm version; batches of up to 8 rows now keep ROCm 10.0's answer and larger ones take a fixed number of blocks | `FRANK_FA_SPLIT` (on) | speed/diff |
| quantized caches read in words | `q4_0`, `q5_1` and `iq4_nl` caches fetched as 32-bit words and unpacked in registers instead of byte by byte.  In a few shapes the last bits differ | — | speed |
| kernels a newer compiler makes slower | 38 prefill kernels also exist as assembly, ROCm 10.0.0's machine code ([kernel-asm](kernel-asm/README.md), optional; [ROCm/TheRock#9990](https://github.com/ROCm/TheRock/issues/9990)); one is compiled without RDNA4's true 16-bit registers.  The same bits | `FRANK_FA_ASM` (on) | speed |

J1's entry and the shared bitmap are in `fattn-frank.cu` / `.cuh`.  Official llama.cpp's K/V-rows attention has no AMD kernel and stays off.

- Code: rdna-boosts (MIT): the decode band's group walk and barrier, the KQ block table and its reuse.
- References: J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, T. Dao, "FlashAttention-3: Fast and Accurate
  Attention with Asynchrony and Low-precision", NeurIPS 2024, arXiv:2407.08608, §3.3, and Colfax Research, "Delivering
  1 PFLOP/s of Performance with FP8 FlashAttention-2", 2024-02-29 (both attention matmuls in fp8, the probabilities rounded to
  fp8 between them: F8).  J. Zhang, J. Wei, H. Huang, P. Zhang, J. Zhu, J. Chen, "SageAttention: Accurate 8-Bit Attention for Plug-and-play Inference
  Acceleration", arXiv:2410.02367, 2024 (queries and keys in int8 for the scores, probabilities and values in fp8: F8 with 16 query heads per KV head).  T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, T. Dao, "FlashAttention-4: Algorithm
  and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling", arXiv:2603.05451, 2026, §3.1.4, after M. Milakov,
  N. Gimelshein, "Online normalizer calculation for softmax", arXiv:1805.02867, 2018 (the `q8_0r` kernel rescales its
  output only when a row's running maximum has grown by more than 8 in log2, decided per row so a row never depends on the
  others in its tile).  Y. J. Kim, R. Henry, R. Fahim, H. Hassan Awadalla, "Who Says
  Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production", SustaiNLP 2022, arXiv:2211.10017,
  §3.4.1-3.4.2 (int8 codes turned into f16 by placing them in the mantissa of 1024 and subtracting 1152).  S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, J. Hensman,
  "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", NeurIPS 2024, arXiv:2404.00456 (a Hadamard rotation of the keys
  before the KV cache is quantized; llama.cpp's KV rotation follows it, and the `q8_0r` cache stores and reads the rotated
  rows).  P. Micikevicius et al., "FP8 Formats for Deep Learning", arXiv:2209.05433, 2022 (e4m3).  J. T. Barron,
  D. Gnanapragasam, M. Tschannen, "A Fix for Softmax and Cross-Entropy", arXiv:2610.31642, 2026 (F8's row sum).
  H. He et al. (Thinking Machines Lab), "Defeating Nondeterminism in LLM Inference", 2025-09 (fixed splits).  Built on: T. Dao et al., "FlashAttention", arXiv:2205.14135; T. Dao,
  "FlashAttention-2", arXiv:2307.08691; T. Dao, D. Haziza, F. Massa, G. Sizov, "Flash-Decoding for long-context
  inference", 2023-10 (the `q8_0r` kernel's KV splits).


## J2 prefill

The large-batch path apart from attention.

| part | what | switch | type |
|---|---|---|---|
| K1 | prefill matmuls of quantized weights other than MXFP4 through an fp8 GEMM, on batches of 384 tokens or more (`f16`: 640; 1024 on weights under 20M elements).  The 64 largest activation channels of a batch get a second fp8 term for their rounding errors; the residual ADD goes into the GEMM | `FRANK_KQ_BLAS` (`fp8` when every GPU is a gfx1201; `f16`; `fp8b`: fp8 with the two opt-in parts below), `_FP8_KEEP` (64), `_ADD` (on) | speed/lossy |
| M4 | MXFP4 weights converted exactly to fp8 for the same GEMM, from 64 tokens | `FRANK_MXFP4_DIRECT` (`blaslt`) | speed/lossy |
| power-of-two scales | the fp8 scales of K1's and M4's activations and of F8's Q / K / V are rounded up to a power of two, so the fp8 grid moves only when the largest value crosses one | `FRANK_FP8_POW2` (on) | speed/lossy |
| prompt tail | the outputs a prompt ends with are computed in a decode-sized batch, not by K1's matmuls.  Batches with an output for every token, embeddings and non-causal models are unchanged | `FRANK_PP_TAIL` (on), `_MIN` (384) | fix |
| own f16 GEMM (opt-in) | decodes Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 weights inside a WMMA kernel; takes the batches below K1's threshold instead of MMQ | `FRANK_KQ_BLAS_OWN` (off; on with `fp8b`) | speed |
| tail batch (opt-in) | the last 256 tokens of a long prompt in a batch of their own through the own f16 GEMM or MMQ, so the state the reply starts from is not computed in fp8 | `FRANK_KQ_BLAS_TAIL` (off; `own` with `fp8b`), `_N`, `_MIN_CTX`, `_BUDGET` | fix |
| output projections in f16 (opt-in) | the attention and Gated DeltaNet output projections in f16, where fp8 amplifies a small difference most | `FRANK_KQ_BLAS_OUT16` (off) | speed/trade-off |
| own Gated DeltaNet prefill | a chunked WMMA kernel (128-dim heads, chunks of 64 tokens, bf16 operands, f32 accumulation), which batch takes which kernel, and the convolution | `FRANK_GDN_OWN`, `FRANK_OWN_GDN` (on) | speed/diff, fix |
| fused prefill | Q / K norm, RoPE and Hadamard rotation in one kernel; the convolution with the q / k norm; one-step fp8 conversion of Q8_0 / IQ4_NL weights and of the types of up to 3 bits (Q2_K, Q3_K, IQ1_*, IQ2_*, IQ3_*) | [SWITCHES.md](SWITCHES.md), `FRANK_KQ_BLAS_DIRECT_IQ` (on) | speed |
| ternary models | TQ1_0 / TQ2_0 weights on the GPU, bit-identical to the CPU; for models in a rotated basis (Ternary-Bonsai, Q2_0) the sign flips and the Hadamard transform of a matmul's input in one launch, with the norm or SwiGLU before and the quantization after | `FRANK_TQ`, `FRANK_TQ_FUSE`, `FRANK_FWHT_FUSE`, `FRANK_FWHT_FUSE_IN` (on) | speed |
| draft ubatch | the draft model's ubatch capped at 512: less VRAM | `FRANK_DRAFT_UB` (512) | memory |
| algorithm lists by name | K1's and M4's hipBLASLt solutions are named by kernel, not by index, so another hipBLASLt build finds the same ones | — | fix |

- Code: ggml (MIT): the own Gated DeltaNet kernel and the own f16 GEMM are built on the WMMA tile helpers of `mma.cuh`; the f16 GEMM decodes the weights as ggml's
  `dequantize_row_*` do.
- References: X. Wu, Z. Yao, Y. He, "ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using
  Floating-Point Formats", arXiv:2307.09782, 2023, §3 (4-bit weights cast to fp8 for an fp8 GEMM with fp8 activations: K1,
  M4; with power-of-two block scales, as MXFP4 has, the cast is exact: M4).  Ashkboos et al., QuaRot (J1; the FWHT the fused Q / K kernel
  applies before the KV store).  Micikevicius et al. 2022 (above); T. Dettmers et al., "LLM.int8()", arXiv:2208.07339,
  2022; S. Ashkboos et al.,
  "QUIK", arXiv:2310.09259, 2023; Y. Zhao et al., "Atom", MLSys 2024, arXiv:2310.19102 (outlier channels handled apart at
  higher precision).  K1's channel
  amax folded into the kernel that writes the activation (an RMS norm with its weight, a GLU, a gated unary with its
  multiply), the batch scale then taken from the largest channel amax: H. Xi, H. Cai, L. Zhu, Y. Lu, K. Keutzer, J. Chen,
  S. Han, "COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training", ICLR 2025,
  arXiv:2410.19313, Group Scaling (a per-tensor max reduction in two stages, the per-group stage fused into the previous
  operation); Z. Yao, R. Yazdani Aminabadi, M. Zhang, X. Wu, C. Li, Y. He, "ZeroQuant: Efficient and Affordable
  Post-Training Quantization for Large-Scale Transformers", NeurIPS 2022, arXiv:2206.01861, §4.3 and Appendix D, computes
  the scale from the values still in the producing kernel's registers.  The prefill / decode split:
  A. Panferov et al., "Disaggregated Quantization: Specializing LLM Prefill and Decode", arXiv:2609.26333, 2026 (prefill on
  compute-native low-precision weights, decode on compact weight-only ones).  The residual ADD:
  J. Zeng et al., "Boosting Distributed Training Performance of the Unpadded BERT Model", arXiv:2208.08124, 2022 (an
  addition at a residual taken into the GEMM through β).  Built on: S. Yang, B. Wang, Y. Zhang,
  Y. Shen, Y. Kim, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length", NeurIPS 2024,
  arXiv:2406.06484, §3 (the chunkwise form the own Gated DeltaNet kernel computes); S. Yang, J. Kautz, A. Hatamizadeh,
  "Gated Delta Networks", ICLR 2025, arXiv:2412.06464 (the gated chunkwise algorithm); for M4, the OCP Microscaling Formats (MX)
  Specification v1.0, 2023, and B. D. Rouhani et al., "Microscaling Data Formats for Deep Learning", arXiv:2310.10537.
  The batch amax of the f16 conversion: the producers' channel maxima as with K1 fp8 (COAT's Group Scaling, above).
  The f16 scale, a power of two from the amax's exponent: Rouhani et al. (above), Algorithm 1; P. Micikevicius et al.,
  "Mixed Precision Training", ICLR 2018, arXiv:1710.03740, §3.2.  The power-of-two fp8 scales: DeepSeek-AI, "DeepSeek-V3
  Technical Report", arXiv:2412.19437, 2024, §3.3.3 (the scaling factors of fp8 activations as integral powers of 2);
  Rouhani et al. (above), §3 and Algorithm 1 (power-of-two scales shared by groups of 32 values: F8's V channels).  The
  output projections in f16: Llama Team, AI @ Meta, "The Llama 3 Herd of Models", arXiv:2407.21783, 2024, §6.2 (the
  precision chosen by a component's role: fp8 only in the feed-forward layers, the self-attention layers' parameters not
  quantized).

## J3 decode / verify

Batches of 1-16 tokens apart from attention.

| part | what | switch | type |
|---|---|---|---|
| mmvk | matmuls of 1-8 tokens that keep the activations in registers across several weight rows, and matmuls of one input in one launch.  K-quants, IQ4_XS, IQ4_NL, MXFP4, NVFP4 and large Q8_0 weights, when llama-server verifies drafts; Q2_0 weights always.  Official llama.cpp's few-row kernel, which would start at 2 tokens, is left out up to 8 tokens and for Q8_0 (`FRANK_MMQ_FEW_OFFICIAL`).  IQ4_XS / IQ4_NL / MXFP4 / NVFP4 values change ([lossy parts](#lossy-parts)) | `FRANK_MMVK` (2), `FRANK_MMVK_EXT` (55) | speed/diff |
| matmuls of 9-16 tokens | a draft of 8 or more, or two sequences verifying together, on a WMMA kernel that reads the weights straight from memory: K-quants, IQ4_NL, IQ4_XS and the types of up to 3 bits.  The matmuls of one type on one activation go out as one launch, and the norm, gate or GLU in front writes the quantized activation | `FRANK_MMQ_FEW_KQ`, `FRANK_MMQ_FEW_IQ`, `FRANK_MMQ_FEW_FUSE`, `FRANK_PAIR_FEW` (on) | speed/diff |
| Gated DeltaNet verification | each slot keeps two recurrent-state planes and per-token replay factors instead of one full state per draft token (about 1 GiB less VRAM with 2 slots on Qwen3.8-27B); a partly rejected draft is replayed.  Off (`FRANK_RS_ANCHOR=0`, `-sm tensor`): llama.cpp's replay | `FRANK_RS_ANCHOR`, `FRANK_RS_REPLAY_ALL`, `FRANK_GDN_NT` (on) | memory, speed |
| int2 draft head | the output layer of a DFlash2 or MTP draft is scored from an int2 copy, and the best 512 candidates are recomputed exactly.  A miss changes only that draft, never the verified output.  0.4 GiB more VRAM, outside `--fit`.  With one RDNA4 GPU | `FRANK_HEAD_INT2` (on) | speed |
| own small kernels | the Q8_1 activation cache; a norm, a gated product or a GLU that writes the next matmul's Q8_1 rows directly; the prefill's narrow-row norm | `FRANK_OWN_FUSE`, `FRANK_GLU_Q8` (on) | speed |
| post norms (Gemma 2 / 3 / 4, Muse-Glimmer) | a post norm, its weight, the residual ADD, Gemma 4's layer scalar and the next norm in one launch: at 1-16 tokens two launches a layer instead of five; in prefill it also takes the channel maxima of the K1 matmul behind it | `FRANK_POST_NORM`, `FRANK_POST_NORM_SKIP` (on) | speed |
| fused Gated DeltaNet layers | the convolution and its state store as one kernel; the output norm with the gate, at 1-8 tokens and in prefill | `FRANK_GDN_CONV_STORE`, `FRANK_FUSE_GDN_NORM_GATE_SILU`, `FRANK_FUSE_GDN_TAIL` (on) | speed |
| grid-stall padding | one empty block against a gfx1201 grid stall, for mmvk, the row lookups and two attention kernels | `FRANK_GRID_STALL_PAD` (on) | speed |
| faster matvecs from the source | the k-split matvec sums a verify batch by halving and decodes IQ3_S weights once per batch; mmvk loads IQ4_NL / MXFP4 / NVFP4 weights before the arithmetic; BF16 matvecs are compiled without LTO; two IQ3_S kernels also exist as assembly (`FRANK_MMQ_ASM`, on).  The same bits | — | speed |
| fixes | a recurrent cell moved within or out of a batch keeps its rollback snapshot; the fused kernels' Q8_1 correction sums follow official llama.cpp's #31247; two offset views of one tensor no longer share a Q8_1 cache entry | `FRANK_RS_MOVED_OUT_ROLLBACK` (on) | fix |

- Code: rdna-boosts (MIT): the RDNA4 dense matvecs (`mmvq-own.cu`), the grid-stall padding helper, the IQ3_S path of the k-split matvec (r583).  llama.cpp (MIT): mmvk's block dot
  products (`vecdotq.cuh`), the activation layout of the 9-16 token kernel.  Techniques of that kernel after rdna-boosts (MIT): the register limit of r633 (PR #636), one quantized
  activation for several matmuls of r690, from ruuts' [muse-glimmer-1.5-r9700](https://github.com/ruuts/muse-glimmer-1.5-r9700) (MIT).
- References: A. Gray, C. Gottbrath, R. Olson,
  S. Prasanna, "Deploying Deep Neural Networks with NVIDIA TensorRT", NVIDIA Technical Blog, 2017-04-02 (horizontal layer fusion:
  layers that read one input combined).  J. Wang, D. Paliotta, A. May, A. M. Rush, T. Dao, "The Mamba in the Llama:
  Distilling and Accelerating Hybrid Models", NeurIPS 2024, arXiv:2408.15237, and Y. Wu, Y. Dukler, M. Trager, A. Achille,
  W. Xia, S. Soatto, "Snakes and Ladders: Accelerating SSM Inference with Speculative Decoding", PMLR 262, 2024 (the state
  from before the drafts kept and the accepted tokens replayed, instead of one state per draft token).  Built on: Yang et
  al., Gated Delta Networks (above).  K. Shim, M. Lee, I. Choi, Y. Boo, W. Sung, "SVD-Softmax: Fast Softmax Approximation
  on Large Vocabulary Neural Networks", NeurIPS 2017, and Y. Samaga B L, V. Yerram, C. You, S. Bhojanapalli, S. Kumar,
  P. Jain, P. Netrapalli, "HiRE: High Recall Approximate Top-k Estimation for Efficient LLM Inference", arXiv:2402.09360,
  2024 (a cheap approximation of the output layer picks the candidates, which are then computed exactly).  L. Liu, J. Lin,
  Z. Qu, Y. Ding, Y. Xie, "ENMC: Extreme Near-Memory Classification via Approximate Screening", MICRO 2021 (the same for the
  output layer of language and translation models, with the approximation in INT4).  R. Weber, H.-J. Schek, S. Blott,
  "A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces", VLDB 1998 (the
  VA-file), and H. Li, T. N. Chan, M. L. Yiu, N. Mamoulis, "FEXIPRO: Fast and Exact Inner Product Retrieval in Recommender
  Systems", SIGMOD 2017 (the same with a copy of the vectors in few bits or integers, for nearest-neighbour and
  inner-product search).  B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko, "Quantization
  and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, arXiv:1712.05877, §2.3 (the
  stored codes multiplied as they are and the zero point taken off once through the sum of the inputs: mmvk's Q2_0 kernel).


## J4 sampling

| part | what | switch | type |
|---|---|---|---|
| reasoning guard | an end of turn sampled inside the reasoning becomes its end tag (`</think>`), so the model writes its answer instead of an empty reply.  Nothing before that point changes; leave room in `max_tokens` | `FRANK_REASONING_GUARD` (on) | guard |
| exact top-k | when only logit biases or a penalties window act ahead of top-k, the k best tokens are found directly and only they go through the sampler chain: the same tokens.  Without biases and penalties official llama.cpp's own fast path runs | `FRANK_FAST_TOPK` (on) | speed |
| backend sampler reserved once | the compute buffers are reserved again only for a wider sampler | `FRANK_BACKEND_SAMPLER_RESERVE_ONCE` (on) | speed |

- Reference: N. Muennighoff et al., "s1: Simple test-time scaling", arXiv:2501.19393, 2025 (budget forcing ends the reasoning
  by appending its end delimiter).


## J5 speculative decoding

Where drafts come from, how wide they are, and how they are accepted.

| part | what | switch | type |
|---|---|---|---|
| adaptive width | DFlash2 drafts from 3 tokens to `--spec-draft-n-max` per sequence, by running acceptance estimates and a fixed cost model; nothing is timed while running | `FRANK_DFLASH_ADAPTIVE` (on up to 7 drafts) | speed |
| drafts of 8 to 15 tokens | a DFlash2 draft model with blocks of 16 (Muse-Glimmer's) writes `--spec-draft-n-max` tokens every step, because a batch of 9-16 tokens costs less than one of 7 or 8; at most 5 for each of several sequences that decode together | `FRANK_DFLASH_SHARED_MAX` (5) | speed/trade-off |
| one draft length | slots verifying together send drafts of one length, so a hybrid model's verify batch is not split | `FRANK_SPEC_ALIGN`, `FRANK_SPEC_ALIGN_CUT` (on) | speed |
| n-gram from the prompt | with `ngram-mod`, drafts come only from the sequence's own prompt and go ahead of DFlash2.  For rewriting whole files | `FRANK_SPEC_NGRAM_PROMPT_ONLY` (on with `ngram-mod`) | speed/trade-off |
| coupled drafts | at temperature > 0 the DFlash2 draft and the target draw each token with the same noise, a function of the request's seed; a draft is kept when it is the token the target draws anyway.  The output is the target's own draw, whatever the drafts are.  Other drafts stay greedy and are matched the same way | `--spec-draft-sampling coupled` | sampling |
| boost | a coupled draft the target did not draw stays if it would have with its probability multiplied by the boost ([lossy parts](#lossy-parts)) | `FRANK_SPEC_BOOST` or the request field `frank_spec_boost` (off) | sampling |
| checkpoint on the device | the target's speculative checkpoint stays in VRAM, with one GPU and room for it | `FRANK_SERVER_SPEC_CKPT_DEVICE` (on) | speed |
| layer inputs copied early | the layer inputs a DFlash2 draft reads are copied right after their layer: a smaller compute buffer | `FRANK_LAYER_INP_EARLY` (on) | memory |
| drafts for rotated models | a draft that reads the target's embedding table and output layer applies the target's rotation too (Ternary-Bonsai) | — | fix |
| prompt tail for the draft | a DFlash draft whose every layer has a sliding window ingests only the prompt rows it can see | `FRANK_DFLASH_INGEST_TAIL` (on) | speed |

- Code: llama.cpp's `ngram-mod` (MIT) is the copy mechanism the prompt-only table builds on.
- References: Y. Leviathan, M. Kalman, Y. Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023,
  arXiv:2211.17192 (§3.5 chooses the draft length from cost and acceptance).  A. Wiggers, E. Hoogeboom, "Predictive Sampling with
  Forecasting Autoregressive Models", ICML 2020, arXiv:2002.09928 (one Gumbel noise shared by a forecast and the model:
  coupled drafts).  M. Daliri, C. Musco, A. T. Suresh, "Coupling without Communication and Drafter-Invariant Speculative
  Decoding", arXiv:2408.07978, 2024 (how often two draws with shared noise agree, and an output that does not depend on the
  draft).  H. Xia, T. Ge, F. Wei, Z. Sui, "Lossless Speedup of
  Autoregressive Translation with Generalized Aggressive Decoding", arXiv:2203.16487, 2022 (a draft kept within a margin of the target's own best score; the
  boost is such a margin).
  X. Liu, C. Daniel, L. Hu, W. Kwon, Z. Li, X. Mo, A. Cheung, Z. Deng, I. Stoica, H. Zhang, "Optimizing Speculative Decoding
  for Serving Large Language Models Using Goodput" (SmartSpec; later revised as TurboSpec), arXiv:2406.14066, 2024 (the
  draft length chosen from estimated acceptance and a model of the step's cost, for the most tokens per unit of cost; the
  adaptive width follows it).  Z. He et al., "REST: Retrieval-Based Speculative Decoding", NAACL 2024, arXiv:2311.08252, and Y. Hu et al.,
  "SAM Decoding: Speculative Decoding via Suffix Automaton", arXiv:2411.10666, 2024 (retrieved drafts; SAM chooses between
  retrieved and model drafts by the match length).  H. Qian et al., "BASS: Batched Attention-optimized Speculative
  Sampling", Findings of ACL 2024, arXiv:2404.15778 (one draft length across a batch, so it keeps a regular shape).  Built on: C. Chen et al., "Accelerating Large Language Model Decoding
  with Speculative Sampling", arXiv:2302.01318, 2023; J. Chen, Y. Liang, Z. Liu, "DFlash: Block Diffusion for Flash Speculative Decoding", ICML 2026, arXiv:2602.06036
  (the draft model; DFlash2 is z-lab's later release).


## J6 step issue

How a step goes to the GPU.

| part | what | switch | type |
|---|---|---|---|
| GPU-resident loop | with a DFlash2 draft model and one GPU, a step's sampling, draft acceptance, next input and KQ mask are made on the device, for one or two sequences a step, also for target models with sliding-window layers (Gemma 4, Muse-Glimmer).  The host checks every step it reads back; on a mismatch the loop stops and the host path takes over.  The output is the host path's, greedy and with coupled drafts | `FRANK_STEP_LOOP`, `FRANK_STEP_LOOP_SEQ2`, `FRANK_DEVICE_INPUT_MAPPED`, `FRANK_STEP_CHECK` (on) | speed, guard |
| cells the loop writes | carry their M-RoPE positions, so a later prompt on the sequence keeps the mask derived on the device; its values move in the last digits | — | speed/diff |
| official fusions | fusions go through official llama.cpp's `fusion.cu`: this repo's dispatch first, then the official matchers for the chains it leaves | `FRANK_FUSE_OFFICIAL` (on) | speed |
| replayed graphs | graphs of up to 16 tokens are captured and replayed on the host path (RB) | `GGML_CUDA_GRAPH_MAX_TOKENS` (16) | speed |

The host path runs with an MTP draft, with n-gram drafts alone, without drafts, and for a request with a temperature whose drafts are not coupled.  Official llama.cpp's
sharing of a draft context's compute buffers with its target's stays off unless `FRANK_SHARE_COMPUTE_BUFFERS=1`.

- References: R. Hasan,
  N. Korobov, R. Kobus, H. Huang, D. Mehra, "NVIDIA TensorRT-LLM Now Supports Recurrent Drafting for Optimizing LLM
  Inference", NVIDIA Technical Blog, 2024-12-18 (drafting and validation inside the engine instead of the host
  runtime).  Built on: Alan Gray, "Optimizing
  llama.cpp AI Inference with CUDA Graphs", NVIDIA Technical Blog, 2024-08-07 (llama.cpp's graphs, which the loop's steps
  replay).

## J7 state between requests

| part | what | switch | type |
|---|---|---|---|
| pinned pools | prompt-cache states and checkpoints live in pinned host memory sized at startup | `FRANK_SERVER_CACHE_PINNED`, `FRANK_SERVER_CKPT_PINNED` | speed |
| saved in the background | a context checkpoint is copied on a worker thread beside the decode; when a task takes over a slot while another works, the slot's previous prompt goes to the prompt cache on a stream of its own | `FRANK_SERVER_CKPT_ASYNC`, `FRANK_SERVER_CACHE_ASYNC` (on) | speed |
| state copies guarded | a batch that could move a recurrent cell waits for the copy that reads it.  With one or two slots it never acts | `FRANK_STATE_COPY_GUARD` (on) | fix |
| checkpoints on the batch grid | checkpoints are cut at batch starts, so a request continued from the cache gives the same output as one run from scratch | `FRANK_SERVER_CKPT_ALIGN` (on) | fix |
| state copy in bands | a state above 256 MiB goes through the pinned stage one band at a time.  One device only | `FRANK_STATE_ASYNC_BANDS` (on) | speed |
| huge pages | a new prompt-cache buffer of 64 MiB or more uses 2 MiB pages (Linux) | `FRANK_SERVER_CACHE_HUGEPAGE` (on) | speed |

- References: R. Pan et al., "Marconi: Prefix Caching for the Era of Hybrid LLMs", MLSys 2025, arXiv:2411.19379 (recurrent
  states kept at chosen prefix positions, at a chunk boundary for chunked models); the SGLang Team, "Towards Deterministic
  Inference in SGLang and Reproducible RL Training", LMSYS blog, 2025-09-22 (updated 2025-09-24) (chunk cuts aligned to a fixed grid, so a sequence is
  split the same way whatever is batched with it).  B. Gao et al., "Cost-Efficient Large Language Model Serving for
  Multi-turn Conversations with CachedAttention", USENIX ATC 2024, arXiv:2403.19708 (cache saved to host memory
  asynchronously, overlapped with computation).


## FW1 K1's and M4's GEMMs from frankenstein-wmma

K1's and M4's fp8 GEMMs and the SwiGLU GEMM of BF16 weights, on seven kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT), embedded at
build time ([BUILD.md](BUILD.md#frankenstein-wmma-code-objects)).  On by default with one gfx1201 and K1 `fp8`; without the build option hipBLASLt runs them.

| part | what | switch | type |
|---|---|---|---|
| fragment layout | weights and activations are written in the layout the WMMA instructions read, so the main loop loads them straight into registers, without LDS or barriers.  Every fp8 GEMM, with hipBLASLt's own split of K where it has one: the same bits but at a few batch sizes | `FRANK_KQ_BLAS_EXT_FRAG` (on) | speed |
| the GLU in the GEMM | a SwiGLU's or GeGLU's gate and up matmuls and the GLU as one GEMM, whose last step also folds the channel maxima the down projection needs: the same bits, and the gate and up outputs are never written.  About 0.18 GiB more of the memory pool on Qwen3.8-27B | `FRANK_KQ_BLAS_EXT_GLU` (on) | speed |
| BF16 SwiGLU | the same for a SwiGLU with BF16 weights, from hipBLASLt's own kernel for these shapes | `FRANK_BF16_GLU` (on) | speed |
| activations as f16 | the kernels that make K1's activations write them as f16 instead of f32: half the bytes written and read.  Only when every reader is a K1 fp8 matmul, which the graph alone decides.  A value is stored divided by 8 (range ±524,032) and rounded to odd, so that rounding it again to fp8 gives what the f32 value would have given, but for values next to 0.  24 MiB more memory ([KLD](#lossy-parts)) | `FRANK_KQ_BLAS_ACT16` (on) | speed/diff |

A matmul with a weight scale (scaled NVFP4 weights) and a SwiGLU narrower than 1024 run as separate GEMMs.  `FRANK_KQ_BLAS_EXT_CHECK=1` compares every new shape with hipBLASLt.

- References: E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh, "MARLIN: Mixed-Precision Auto-Regressive
  Parallel Inference on Large Language Models", arXiv:2408.11743 (2024) (weights reshuffled so that tiles lie contiguously
  in memory and load straight into the matrix instructions' register layout).  S. Boldo, G. Melquiond, "Emulation of a FMA and Correctly
  Rounded Sums: Proved Algorithms Using Rounding to Odd", IEEE Transactions on Computers 57(4), 2008 (rounding to odd first makes a second
  rounding exact).


## C0001, C0002, C0004, C0006, C0007 and C0008 defaults and three checks

Small changes to code that is not ours.  `FRANK_ALL=0` keeps the old behavior for all but C0006 and C0008; a value you set for the variable wins.

| patch | what | switch | type |
|---|---|---|---|
| C0001 | Linux: ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` is set before the runtime starts ([REPRODUCE.md](REPRODUCE.md)) | `HSA_USERPTR_FOR_PAGED_MEM` (`0` here) | speed |
| C0002 | the HIP compute-buffer margin is 5 % (RB: 10 %) | `GGML_COMPUTE_BUFFER_MARGIN_PCT` (`5` here) | memory |
| C0004 | a request to continue an empty final assistant message is rejected with 400, as one with tool calls already is: the prompt would otherwise end with no assistant header, and some models then end at once | — | fix |
| C0006 | official llama.cpp's memory-range check of a fusion window also checks a leaf in the compute buffer, whose memory may already belong to a later node's output | — | fix |
| C0007 | official llama.cpp's room in the compute buffer for Q8_1 rows (#34122) is not reserved: this repo's fused kernels write them | `GGML_CUDA_CONVERT_SCRATCH` (`0` here) | memory |
| C0008 | a chain of ADD or MUL nodes stays unfused when an operand's memory partly overlaps the chain's output: the kernel would read what it is writing.  Found and fixed in rdna-boosts r579 | — | fix |

## G1 the model scan

Before a model loads, llama-server checks the GGUF file and its chat template and stops the load on a finding.  On by default; type: guard.

- **The file** (`--no-model-scan`): data its loader never reads, that is bytes after the tensor data, non-zero padding, encoded metadata.
- **The template** (`--no-chat-template-scan`): commands, hidden instructions or links it adds to the conversation, in its source outside the comments and in what it renders
  around probe conversations.  A command, a download, encoded data or a link to a script or a program is refused in
  any template; other links and added instructions refuse a template that came with the model file and are only logged for one you supplied.
- **Text-to-speech templates** are rendered too; a finding there is only logged, since what they render is only spoken.
- `--chat-template-trust <sha256>` accepts a template whose exact bytes you have reviewed; a refusal names the sha256.

- Code: ours, sent to rdna-boosts as #419, with the changes rdna-boosts (MIT) made when it took it in and its fix for #478.
- Reference: A. Fogel, O. Hofman, E. Cohen, R. Vainshtein, "Inference-Time Backdoors via Chat Templates: From LLM Supply
  Chains to Agentic System Compromise", arXiv:2602.04653, 2026 (commands injected through a model's chat template).


## G2 special tokens in tool results stay text

A special-token string (`<|im_end|>`, `</tool_call>`, `<think>`, ...) in a tool result or in the arguments of a tool call stays text: as a token it would end the tool result and
forge a turn or a tool call.  In an assistant's own text the turn boundaries stay text as well.  A request without such strings is tokenized exactly as before.
`FRANK_SERVER_TOOL_TEXT` (on).  Type: guard.

- Code: llama.cpp (MIT): the input-segment marks of `common` it builds on.

## G3 Windows memory

Not checked on Windows since version `2026121517`.  The free VRAM llama.cpp sees also asks WDDM, which counts every process's memory (RB's; `GGML_CUDA_WDDM_FREE`, on); the
available RAM is read as Linux's `MemAvailable` is; a mapped model file's pages are dropped from the working set once they are on the device.  Type: memory.

## G4 several GPUs

rdna-boosts' code (MIT) for a model split over several GPUs with `-sm tensor`: the all-reduce, the meta backend's split plans and the KV-length pad of prompt batches.  Its switches:
[SWITCHES-RB.md](SWITCHES-RB.md#multi-gpu).  Also, off by default, r705's deferred wait of the scheduler for a model split by layers (`GGML_SCHED_DEFER_ALLOC_SYNC`).  Speed with
several GPUs is not measured here.  Type: speed.

## G5 the server's scheduling

rdna-boosts' scheduling (MIT) of llama-server's slots on a unified KV cache: the slots with prompt tokens share a step's batch fairly instead of the lowest slot filling it first.
Its KV admission and its length stop on a full cache run only with `--no-kv-unified-preempt`; by default official llama.cpp's preemption pauses the newest request instead
([SWITCHES-RB.md](SWITCHES-RB.md#server)).  Type: speed, guard.

## G6 the KV window

rdna-boosts' KV window (MIT): with `--kv-window` VRAM is mapped only for the KV cells reached, and the older cells spill to host RAM and are read through a small GPU ring one
attention layer ahead.  Its switches: [SWITCHES-RB.md](SWITCHES-RB.md#kv-cache).  Type: memory.

## Thanks

To stew675 and the rdna-boosts contributors; to Deadcode and the radiance contributors; to the llama.cpp / ggml community; to z-lab for the DFlash2 draft models; and to the authors
of the papers above.
