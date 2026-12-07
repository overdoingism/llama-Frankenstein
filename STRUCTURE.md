# Structure

What each group in [`patches/`](patches) contains, its switches (default in brackets), where its ideas and code come
from, and the lossy parts with their KLD.  The short table is in the [README](README.md#structure); the change log is
[HISTORY.md](HISTORY.md).
Written with Claude (AI).

The seven J groups follow the order of inference.  Each is one patch, `J<n>-81a-<part>-v<version>.patch`, except J2, which
is two: `J2-81a-prefill-a-v17.4.patch` and `J2-81a-prefill-b-v17.patch` (J2 v17 is both).  They are applied in number order
on rdna-boosts `v18-81a22ceb7-r440`, with J2's part b after J7: it needs J4-J7's server and state code.  FW1
(`FW1-81a-wmma-v6.patch`) puts K1's and M4's GEMMs on kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma).
C0001-C0004 (`C000<n>-81a-<part>-v1.patch`) change defaults and one server check.  X2 (`X2-81a-moe-prefill-v1.patch`) is the
first group for MoE models only; C0005 (`C0005-81a-qsa-multiseq-mask-v1.patch`), a fix for Qwen4 with several sequences, goes
last.  The files in order: J1 attention v6.1, J2 prefill-a v17.4, J3 decode v7.3, J4
sampling v1, J5 speculative v4, J6 step v13, J7 state v3.3, J2 prefill-b v17, FW1 wmma v6, C0001 hsa-userptr v1, C0002
compute-margin v1, C0003 prefill-duty v1, C0004 empty-continue v1, X2 moe-prefill v1, C0005 qsa-multiseq-mask v1.  A group alone is not guaranteed to
build; every part has a switch.  A version with a decimal (`v4.1`) is
a group adapted to a new base or a small follow-up to the version before; its next change drops the decimal.

Types: `speed` = faster, the same output; `memory` = less VRAM, the same output; `speed/diff` = faster, output not
bit-identical to the stock code but within the run-to-run floor; `speed/lossy` = faster, error above the floor;
`speed/trade-off` = faster on some workloads, slower on others; `sampling` = changes the sampling rule, not the logits;
`guard` = changes behavior only in a failure case; `fix` = corrects a fault.

## Lossy parts

KLD as multiples of the run-to-run floor (zh / en): Qwen3.8-27B official UD-Q5_K_M, 400 teacher-forced tokens after a
48K-token prefix, against the same build with every switch off.  Generation = the largest of the decode / verify widths 1, 6
and 16; prompt processing = one 400-token batch.  Floor: generation 0.0017 / 0.0005, prompt processing 0.0057 / 0.0011.
Speed: the part against the defaults without it (prefill t/s gained; decode time per step saved), 8K / 32K / 110K prompts.
Measured 2026-11-09 on r235 with a 48K prefix (the norm lock, a default from r327 until J2 v13 removed it: below); the defaults on r382 at 8K and 32K:
[HISTORY.md](HISTORY.md#2026-11-30-performance-measured-on-r382).

| part | group | KLD, generation | KLD, prompt processing | speed |
|---|---|---|---|---|
| K1 (fp8 prefill matmuls) | J2 | 1.42× / 1.72× | 4.01× / 4.35× | prefill +115 / +107 / +83 % |
| F8 (fp8 prefill attention) | J1 | 1.05× / 1.18× | 1.19× / 1.52× | prefill +12 / +29 / +65 % |
| M4 (MXFP4 weights only) | J2 | 0.0021 / 0.0009 (absolute) | 0.0126 / 0.0035 (absolute) | prefill +69 / +66 / +53 % |
| mmvk | J3 | 0.82× / 0.59× | 0 | per step −6.5 / −8.2 / −6.1 % |
| 9-16 row verification | J1 | 0.92× / 1.06× | 0 | copying with a `q8_0` cache: per step −12 % (32K), −29 % (110K) |
| `q8_0r` cache (against `q8_0`) | J1 | 0.84× / 0.53× | 0 | per step −2.3 / −3.4 / −7.3 % |
| **all defaults** | | **1.54× / 1.78×** | **4.54× / 4.72×** | prefill +133 / +137 / +152 %, per step −19 / −11 / −22 % |

The prompt-processing column is K1: the fp8 matmuls compute the scored token's logits directly there.  A reply's first
token does not come from there: the prompt tail (J2) computes the logits a prompt ends with in a decode-sized batch (and a
hybrid model with context checkpoints already ends its prompt with a small batch).  The column applies to tools that score
every token of a prompt (perplexity); later tokens read the prompt through the KV cache and see the generation column.  For
prompt scoring set `FRANK_KQ_BLAS=f16` (K1's matmuls in f16: slower, much smaller error).

**The norm lock (J2, on by default from r327, called 6d at first; removed in J2 v13)** was measured another way: the KLD against K1 `f16` on 22 kinds of content (400
tokens each), as a multiple of the default fp8's (per-batch scales), against the floor of the default fp8 run at another
batch split (`-ub 1024`), after a 3,000-token prefix.  With only the normalized residual streams fixed, every kind's KLD
stayed within that floor, also when the scales were fixed on hexdump, base64 or emoji first; so did top-1 agreement but
in one case (hexdump after fixing on classical Chinese poetry: 4.25 points lower; f16 at another batch split moves
hexdump's by 1.75).  qgate passes (zh 1.23×, en 1.19× its floor).  Fixing every K1 input (the earlier opt-in 6d, retired) made
some kinds of content much worse: on hexdump a KLD 10-50× the per-batch default's and top-1 agreement 4.5-8.75 points
lower.  Speed: prefill +1.6 / +2.1 / +1.2 % at 8K / 32K / 110K against the per-batch default (27B UD-Q4_K_XL, 2 slots),
measured 2026-11-21 on r324; decode does not reach K1.  It was removed in J2 v13 (2026-11-24): the scales came from the
first prompts after the server started, and later inputs outside that range were clipped.  In tool-using conversations
whose system prompt is text, the numbers in later tool results lost precision in the keys and values they wrote, and
replies quoting them got worse (22 tool-using questions run twice at temperature 0: 16 of the 44 replies passed with the
lock, 24 without it).  The KLD above stayed within the floor all the same: it averages over every position, and few of
them must recall an exact value from the context.

**Power-of-two fp8 scales (J2 part b, on by default from v15)** came after the table above.  The scales of K1 fp8's and
M4's activations and of F8's Q / K / V are rounded up to a power of two, so the fp8 grid of a batch no longer moves with
every small change of its largest value ([SWITCHES.md](SWITCHES.md)).  Against a clean reference (K1 `f16`, F8 off, an f16
cache, an exact per-token Gated DeltaNet) at 17 positions where replies to hard tool-using questions part on small
differences, the KLD is slightly lower (mean 0.0074 → 0.0066; 11 of the 17 lower); prefill the same (`pp8192`: 2,898 / 2,896
against 2,894 / 2,895 t/s).  Against the scales before, 400 tokens after a 48K-token
prefix (a Q5_K_M of the same model): KLD 1.33× / 1.10× the floor (zh / en), top-1 agreement 1.0 / 0.25 points lower.

**Output projections in f16 (J2 part b, opt-in from v15, `FRANK_KQ_BLAS_OUT16`)**: with K1 fp8, the attention output and
Gated DeltaNet output projections run in f16.  On the same 17 positions the KLD against an all-f16 run falls from 0.0092
to 0.0052 (mean; the largest from 0.052 to 0.016), and two runs of the Gated DeltaNet that differ by 1e-14 at the op part
half as much; prefill -5.0 / -4.4 / -3.4 % at 8K / 32K / 110K (UD-Q4_K_XL, 2 slots).

**IQ4_XS / IQ4_NL / MXFP4 through mmvk (J3, on by default from v5.4; `FRANK_MMVK_EXT=1` keeps the stock kernel for
them)** came after the table above: these weights' 1-8 token matmuls take mmvk's summation order instead of the stock
kernel's.  Measured on UD-Q4_K_XL (its IQ4_XS tensors), the decode path against a clean reference (fp32 attention and an
fp32 Gated DeltaNet); in brackets the same build with `FRANK_MMVK_EXT=1`:
- 17 positions where replies to hard tool-using questions part on small differences: KLD 0.00279 (0.00266), top-1 193
  (195) of 204; 400 tokens of a Chinese / an English text: 0.00186 / 0.00076 (0.00210 / 0.00077).
- 1,076 positions that copy a number out of a tool result: KLD 0.000109 (0.000106), top-1 1,076 (1,074) of 1,076; the
  largest single value 0.035 (0.027).
- 22 hard tool-using questions run twice at temperature 0: 24 of 44 replies pass (fp32 attention: 24; plain llama.cpp:
  24; plain rdna-boosts r359: 23).
- qgate (48K prefix): KLD 1.51× / 1.56× the floor (zh / en; 1.47× / 1.46×), long-range recall chrF 0.891 (0.877), PPL of
  the translations 4.945 (4.762; the base 4.945); 110K tokens greedy: the first different token comes at a near tie (the
  top two 0.093 apart).

Speed: per decode / verify step -0.5 / -0.7 / -0.8 % at widths 1 / 6 / 8 on UD-Q4_K_XL; prefill the same.

**NVFP4 through mmvk (J3, on by default from v5.5; `FRANK_MMVK_EXT=3` keeps the stock kernel for it)**, measured on an
NVFP4 build of Qwen3.8-27B (all 448 tensors of its layers NVFP4) against the same clean reference; in brackets the same
build with `FRANK_MMVK_EXT=3`:
- 17 positions where replies to hard tool-using questions part on small differences: KLD 0.00306 (0.00319), top-1 195
  (194) of 204; 400 tokens of a Chinese / an English text: 0.00293 / 0.00067 (0.00294 / 0.00061), the largest single
  value of the English text 0.024 (0.019).
- 1,076 positions that copy a number out of a tool result: KLD 0.000127 (0.000131), top-1 1,074 (1,074) of 1,076; the
  largest single value 0.040 (0.043).
- 22 hard tool-using questions run twice at temperature 0: 18 of 44 replies pass (18).
- qgate's translation (48K prefix): the same passage, nothing left out or added, other wording; PPL of the translations
  5.523 (5.462, +1.1 %).  110K tokens greedy: the first different token comes at a near tie (the top two 0.090 apart).

Speed: per decode step -9.2 % at 110K on that model (the same text); prefill the same.

**Lenience (J5, sampling, off by default)** changes the rule that accepts sampled drafts, not the logits, so it has no
KLD of the kind above.  Its effect on the sampled distribution can be computed exactly at every verified position: at
`0.8663` and temperature 1.0, 0.005 nats per generated token (1.4 % of the probability moved), about what lowering the
temperature to 0.75-0.8 of its value does; no token the model keeps is ever dropped; greedy decoding is unchanged.  Speed:
+7.3 % on our agentic test set (temperature 1.0, thinking on), with no measurable drop in its pass rate.

## J1 attention

The KV cache of the full-attention layers and every kernel that reads it, for prefill, decode and draft verification.

| part | what | switch | type |
|---|---|---|---|
| F8 | prefill flash attention in fp8 on RDNA4, from a `q8_0` or `q8_0r` cache: batches of 32 tokens or more over 512 KV cells or more; no growing f16 staging copy.  The row sum is counted from the rounded fp8 probabilities (numerator and denominator from the same numbers); barriers order LDS only; WMMAs of two accumulators issued in turn where measured faster | `FRANK_FA_FP8` (on) | speed/lossy |
| `q8_0r` cache | a KV type whose rows hold 256 8-bit codes followed by their 8 scales, written in the same kernel as the KV store, and its own decode / verify kernel: one pass over the KV for the whole GQA group, the split points fixed (they do not move with the KV length or the number of queries), so decode and verification of the same token give the same numbers; every wave loads KV | `-ctk q8_0r -ctv q8_0r`; `FRANK_FA_Q8R` (on) | speed/diff |
| `q8_0r` verification up to 31 rows | on a `q8_0r` cache, a draft's verification batch of 9-31 tokens keeps the ordinary (packed) KQ mask, so the `q8_0r` kernel takes it.  rdna-boosts gives a batch of 9 tokens or more at the start of the cache a mask derived on the device, which the `q8_0r` kernel does not read; such a batch ran on f16 copies of K and V, converted at every call (about 0.37 ms per 1K cells).  It matters without J6's loop (several GPUs, or the loop off): a 103K-token copy task with n-gram drafts decodes 26 % faster; with the loop the output is the same.  `2` also keeps a prompt's 9-31 token tail packed | `FRANK_FA_Q8R_PACKED` (1) | speed/diff |
| 9-16 row verification | with a `q8_0` cache, a verify batch of 9-16 query rows (two slots verifying at once, a long n-gram draft) runs as two halves through the RDNA4 decode band instead of the generic kernel, from 8192 KV cells.  Each row gets the result a batch of 8 rows or fewer gives | `FRANK_FA_BAND_SPLIT` (on), `_MIN_KV` (8192) | speed/diff |
| shared KQ block table | the attention layers of one graph evaluation share the mask's block table: rdna-boosts' (r327), opt-in there, on by default here | `GGML_CUDA_FA_KQ_BLOCKS_REUSE` (on) | speed |
| `q8_0r` by layer | with `-ctk q8_0r -ctv q8_0r`, only the layers the `q8_0r` kernel takes (head 256, at most 6 query heads per KV head, no attention sinks) get the `q8_0r` cache; the others keep `q8_0` and run on its kernels instead of on f16 copies of K and V, and the log names them.  Qwen3.8-27B is unchanged; Qwen3.6-35B-A3B (8 query heads per KV head): decode +2.6-2.8 %, the same text | — | speed |

rdna-boosts' K/V-rows attention (r359, opt-in: `LLAMA_KV_ROWS_DISABLE=0`) stays off while J6's loop is switched on; when it
is on, the `q8_0r` kernel, F8 and the 9-16 row halves step aside.

- Code: rdna-boosts (MIT): the decode band's group walk and barrier, the KQ block table and its reuse.
- References: J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, T. Dao, "FlashAttention-3: Fast and Accurate
  Attention with Asynchrony and Low-precision", NeurIPS 2024, arXiv:2407.08608, §3.3, and Colfax Research, "Delivering
  1 PFLOP/s of Performance with FP8 FlashAttention-2", 2024-02-29 (both attention matmuls in fp8, the probabilities rounded to
  fp8 between them: F8).  T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, T. Dao, "FlashAttention-4: Algorithm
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

The large-batch path apart from attention.  Part a holds everything but the own f16 GEMM, the tail batch, the batch amax of the f16 conversion,
`fp8b`, the algorithm lists by name, the power-of-two scales and the output projections in f16, which are part b.  The GLU in place is rdna-boosts' since r323 (`GGML_GLU_INPLACE`).
Part a v17.1 (rdna-boosts r424): a replay of rdna-boosts' rollback engine (the only one since r417) runs its prefill on
rdna-boosts' bf16 chunked kernel, which starts from the replayed state.  Part a v17.2 (rdna-boosts r440): the Gated
DeltaNet convolution's prefill form, which writes the normalized q / k over its own output for the Gated DeltaNet to read
there, is chosen inside the direct convolution, so every caller takes it, including the one rdna-boosts r437 added for the
replay engine's graph; and only for an input that is one [C, T] tensor (a row view of a wider projection, as the merged
projection of Qwen4-35B-A3B, takes rdna-boosts' direct kernel).  The sizes of the convolution's match and arguments are
checked at compile time, so a new field there stops the build until the prefill form is checked against it.  Part a v17.3: the
prefill form reads x with its row stride, as the direct kernel does, so a row view of a wider projection (the merged qkv + z
projection of Qwen4-35B-A3B) takes it too: Qwen4-35B-A3B prefill +1.2 % at 8K and +1.1 % at 32K, the same bits.  Part a v17.4,
two safety fixes with the same bits: the prefill form no longer declares the convolution state `__restrict__` (a snapshot
may be written to the state row itself, which is why rdna-boosts' direct kernel does not declare it either), and the record
that tells the Gated DeltaNet where to read the normalized q / k is cleared only of its own stream's stale entries, so two
contexts or GPUs in one process no longer drop each other's.

| part | what | switch | type |
|---|---|---|---|
| K1 | prefill matmuls of K-quant weights through hipBLASLt in fp8 (or f16), on batches of 384 tokens or more (f16: 640; 1024 on weights under 20M elements); the largest activation channels of each batch get a second fp8 term for their rounding errors in the same GEMM; the residual ADD goes into the GEMM (in f16 too, unless the algorithms are timed; not for a matmul with a weight scale, from v17); NVFP4 weights convert to fp8 in one step (from v16; the same bytes as through f16) | `FRANK_KQ_BLAS` (`fp8` when every GPU is a gfx1201; `fp8b`: fp8 with the own f16 GEMM and the tail batch on, part b), `_FP8_KEEP` (64), `_ADD` (on) | speed/lossy |
| own f16 GEMM | a WMMA f16 GEMM that decodes Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 weights inside the kernel (the same f16 values as K1 f16's conversion, f32 accumulation): with K1 f16 it replaces hipBLASLt from 128 tokens; with K1 fp8 it takes the batches below K1's threshold instead of MMQ.  Part b | `FRANK_KQ_BLAS_OWN` (off; on with `fp8b`) | speed |
| batch amax | the f16 conversion of K1 f16 and the own f16 GEMM scales a batch by one power of two from its largest activation: the kernels that write the input (an RMS norm with its weight, a GLU, a gated unary with its multiply) fold their channel maxima into a buffer per stream, and a small kernel takes the largest; without such a producer, one pass of float4 loads over the input; the conversion writes eight values a thread.  The same output.  Part b | — | speed |
| tail batch | the last 256 tokens of a long prompt in a batch of their own through the own f16 GEMM (or MMQ), so the state and the keys and values the reply starts from are not computed in fp8; with K1 fp8 only, prompts long enough by a cost measured at load.  Part b | `FRANK_KQ_BLAS_TAIL` (off, `own` with `fp8b`; `own`, `mmq`), `_N` (256), `_MIN_CTX` (`auto`), `_BUDGET` (4.5) | fix |
| power-of-two scales | the fp8 scales of K1 fp8's and M4's activations and of F8's Q / K / V (F8 is J1's; the change is here) are rounded up to a power of two, so a batch's fp8 grid stays put until its largest value crosses one; e4m3 keeps its relative precision.  Part b | `FRANK_FP8_POW2` (on) | speed/lossy |
| output projections in f16 | with K1 fp8, the attention and Gated DeltaNet output projections (`attn_output`, `ssm_out`) run in f16: where fp8 amplifies a small difference most.  `FRANK_KQ_BLAS_F16_SET` runs any set of weights so, for measurements.  Part b | `FRANK_KQ_BLAS_OUT16` (off) | speed/trade-off |
| algorithm lists by name | K1's and M4's gfx1201 algorithm lists name hipBLASLt's solutions by kernel name, not by index, so another hipBLASLt build finds the same kernels (ROCm 10.2's renumbers every solution); the log says how many of each list's kernels the build has.  Part b | — | fix |
| prompt tail | a batch of 384 tokens or more that ends its prompts with output tokens hands those outputs to a decode-sized batch, so the logits a prompt ends with do not come from K1's prefill matmuls.  Batches with an output for every token (perplexity), embeddings and non-causal models are unchanged | `FRANK_PP_TAIL` (on), `_MIN` (384) | fix |
| M4 | MXFP4 weights converted exactly to fp8 for K1's GEMM, from 64 tokens | `FRANK_MXFP4_DIRECT` (`blaslt`) | speed/lossy |
| draft ubatch | the draft model's ubatch capped at 512: about 0.7 GiB less VRAM with `-ub 2048` | `FRANK_DRAFT_UB` (512) | memory |
| fused prefill | the attention output gate reads Q in place; Q / K norm, rope and the FWHT in one kernel; one-step fp8 conversion of Q8_0 / IQ4_NL weights; Gated DeltaNet: the convolution with the q / k norm, the output norm with the SiLU gate, chunked rows in bf16 for the own kernel (from v17 exactly the rows the dispatch runs chunked; a mismatch falls back to f32) | switches in [SWITCHES.md](SWITCHES.md) | speed |
| own Gated DeltaNet kernel | chunked Gated DeltaNet prefill on an own WMMA kernel (128-dim heads): per chunk of 64 tokens and key head, K Kᵀ and Q Kᵀ once for the value heads that share the key head; per 64 value columns the state stays in f32 in the WMMA accumulators, and each 16-token block is solved by forward substitution; bf16 operands, f32 accumulation.  Replaces rdna-boosts' chunked kernel | `FRANK_GDN_OWN` (on; `0` = rdna-boosts' kernel) | speed/diff |

- Code: ggml (MIT): the own Gated DeltaNet kernel and the own f16 GEMM are built on the WMMA tile helpers of `mma.cuh`
  (the f16 GEMM also on its swizzled loads); the f16 GEMM decodes the weights as ggml's `dequantize_row_*` do.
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
| mmvk | Q4_K / Q5_K / Q6_K matmuls of 1-8 tokens keep the activations in registers across several weight rows; the matmuls that read one input go out as one launch.  The dot product of each weight block with the activations is llama.cpp's own (`vecdotq.cuh`, from v6).  On when llama-server verifies drafts.  IQ4_XS / IQ4_NL / MXFP4 take it too (from v5.4), and NVFP4 (from v5.5); their values change: [lossy parts](#lossy-parts) | `FRANK_MMVK` (2), `FRANK_MMVK_EXT` (7) | speed/diff |
| Gated DeltaNet verification | each slot keeps two recurrent-state planes (after its last batch, and the one that batch started from) and per-token replay factors instead of one full state per draft token; a partly rejected draft is replayed.  About 1 GiB less VRAM with 2 slots on Qwen3.8-27B.  After a verify batch the state after it is not written: the next batch always starts from the state the batch started from and replays the accepted tokens, also when all were accepted (0.1-0.5% less time per step).  The verify kernel reads and writes the state with non-temporal hints.  A speculative checkpoint (llama-server's save of the state before a draft longer than the snapshots) replays a pending rollback once, in one graph per device, and asking for the state's size replays nothing (from v7: the save 17.8 → 2.5 ms).  Off with `LLAMA_RS_REPLAY=1` (llama.cpp's replay, rdna-boosts' since r400) | `FRANK_RS_ANCHOR` (on), `FRANK_RS_REPLAY_ALL` (on), `FRANK_GDN_NT` (on) | memory, speed |
| fused decode | the draft model's convolution, the Gated DeltaNet convolution state, the norm before quantization in registers; one empty block against the gfx1201 grid stall on mmvk.  The output norm with the SiLU gate is rdna-boosts' since r353 (sent from here; `GGML_CUDA_FUSE_GDN_NORM_GATE_SILU`) | switches in [SWITCHES.md](SWITCHES.md); `GGML_CUDA_GRID_STALL_PAD` (rdna-boosts') | speed |
| int2 draft head | the DFlash2 draft model's output layer is scored from a resident int2 copy of its weight (asymmetric, 64 values per group); the best 512 of each column are recomputed through mmvk, bit for bit as the plain path computes them, and the rest are set to -inf.  When the true top 16 is not among the 512, only that draft changes, never the verified output.  About 2% less time per step and 0.4 GiB more VRAM (outside `--fit`; if it cannot be allocated the plain path stays).  On with one RDNA4 GPU | `FRANK_HEAD_INT2` (on) | speed |

v7.2 / v7.3 (rdna-boosts r424 / r440): r417 removed the rollback windows of the Gated DeltaNet convolution state, which the
verification above reads; J3 restores them, with the slot order built once per graph and device.  r437 / r438 restored the
same windows upstream with the order built per layer; J3 keeps its own (the same values, three graph nodes fewer per
convolution layer).

- Code: rdna-boosts (MIT): the grid-stall padding helper.  llama.cpp (MIT): mmvk's K-quant and IQ4_XS block dot products (`vec_dot_q4_K_q8_1` and its siblings in `vecdotq.cuh`, called as they are from v6).
- References: A. Gray, C. Gottbrath, R. Olson,
  S. Prasanna, "Deploying Deep Neural Networks with NVIDIA TensorRT", NVIDIA Technical Blog, 2017-04-02 (horizontal layer fusion:
  layers that read one input combined).  J. Wang, D. Paliotta, A. May, A. M. Rush, T. Dao, "The Mamba in the Llama:
  Distilling and Accelerating Hybrid Models", NeurIPS 2024, arXiv:2408.15237, and Y. Wu, Y. Dukler, M. Trager, A. Achille,
  W. Xia, S. Soatto, "Snakes and Ladders: Accelerating SSM Inference with Speculative Decoding", PMLR 262, 2024 (the state
  from before the drafts kept and the accepted tokens replayed, instead of one state per draft token).  Built on: Yang et
  al., Gated Delta Networks (above).  K. Shim, M. Lee, I. Choi, Y. Boo, W. Sung, "SVD-Softmax: Fast Softmax Approximation
  on Large Vocabulary Neural Networks", NeurIPS 2017, and Y. Samaga B L, V. Yerram, C. You, S. Bhojanapalli, S. Kumar,
  P. Jain, P. Netrapalli, "HiRE: High Recall Approximate Top-k Estimation for Efficient LLM Inference", arXiv:2402.09360,
  2024 (a cheap approximation of the output layer picks the candidates, which are then computed exactly).

## J4 sampling

| part | what | switch | type |
|---|---|---|---|
| reasoning guard | an end of turn sampled inside the reasoning becomes the reasoning's end tag (`</think>`), so the model writes its answer instead of leaving it in the reasoning with an empty reply.  Nothing before that point changes; when it fires the model usually writes the answer again (leave room in `max_tokens`) | `FRANK_REASONING_GUARD` (on) | guard |

- Reference: N. Muennighoff et al., "s1: Simple test-time scaling", arXiv:2501.19393, 2025 (budget forcing ends the reasoning
  by appending its end delimiter).

## J5 speculative decoding

Where drafts come from, how wide they are, and how they are accepted.

| part | what | switch | type |
|---|---|---|---|
| adaptive width | DFlash2 drafts each sequence's own width (from 3 to `--spec-draft-n-max`) from running acceptance estimates under a fixed cost model; nothing is timed while running | `FRANK_DFLASH_ADAPTIVE` (on); `_COST`, `_JUMP`, `_JUMP_ROWS` (with a `q8_0r` K cache 0.018 / 0.04 / 6, otherwise 0.035 / 0.08 / 5) | speed |
| one draft length | slots verifying together send drafts of one length (the adaptive width widens, a copying n-gram draft is cut), so a hybrid model's verify batch is not split | `FRANK_SPEC_ALIGN` (on), `FRANK_SPEC_ALIGN_CUT` (on) | speed |
| n-gram from the prompt | with `ngram-mod`, each sequence looks up n-gram drafts only in its current prompt, in a table with a key check; any draft the table gives is used and goes ahead of DFlash2 (ngram-mod's n-min defaults to 1 here instead of the release's 48).  For rewriting whole files | `FRANK_SPEC_NGRAM_PROMPT_ONLY` (on with `ngram-mod`); `--spec-ngram-mod-n-min` still sets the floor | speed/trade-off |
| lenience | sampled drafts accepted with probability min(1, p / (l·q)) instead of min(1, p / q); only at temperature > 0 (see [Lossy parts](#lossy-parts)) | `FRANK_SPEC_LENIENCE` or the request field `frank_spec_lenience` (off; e.g. `0.8663`) | sampling |
| MTP hidden rows on the device (from v4) | with an MTP draft (a model's own MTP layer, as Qwen4's), the draft reads the target's hidden rows in place from a device buffer instead of from a copy read back to the host; rdna-boosts' `LLAMA_MTP_DEV_ROWS`, on by default here | `LLAMA_MTP_DEV_ROWS` (on; `0` or `FRANK_ALL=0`: the host copy) | speed |

- Code: llama.cpp's `ngram-mod` (MIT) is the copy mechanism the prompt-only table builds on.
- References: Y. Leviathan, M. Kalman, Y. Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023,
  arXiv:2211.17192 (the lenience follows its relaxed acceptance; §3.5 chooses the draft length from cost and acceptance).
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
| GPU-resident loop | with a DFlash2 draft model (from v13; with an MTP draft, n-gram drafts alone or no draft model the host path runs), a step's sampling, draft acceptance (with J4's guard, J5's lenience and J3's verification), the next input and the KQ mask are made on the device; server requests and two sequences in one step run in it.  The host checks every step it reads back (the position moved, the last token, the recurrent state's cell; for a greedy sequence also that the emitted tokens are the target's, with end-of-generation tokens masked as the loop masks them for a request with `ignore_eos`); on a mismatch the loop stops and the host path takes over | `FRANK_STEP_LOOP` (on with one GPU, a ROCm one, on Linux and Windows; off with several GPUs), `FRANK_STEP_LOOP_SEQ2` (on), `FRANK_DEVICE_INPUT_MAPPED` (on), `FRANK_STEP_CHECK` (on); rdna-boosts' `LLAMA_DEVICE_INPUT` follows the loop when unset | speed, guard |
| cells the loop writes | the KV cells of the tokens the loop accepts get their M-RoPE positions (both 2-D coordinates equal to the position, as the host path writes a text token).  rdna-boosts derives a prompt's KQ mask on the device only when every cell's 2-D position is its position; before this, a later prompt on a sequence the loop had written fell back to an ordinary mask built at run time (slower, and allocated outside the derived mask's reserve).  Qwen3.8-27B: a 6,001-token second-turn prompt 5.53 → 3.52 s, and no 0.25 GiB VRAM growth.  That prompt's values move in the last digits (the derived and the ordinary mask are not bit-identical), as a first turn's prompt already ran | — | speed/diff |

The loop gives greedy output identical to the host path; at temperature > 0 the draft model's placement can change a token,
as on the host path.  A tied token embedding (a model without an output weight) is not mapped: it stays in VRAM as the
output layer, one copy for both.  Graphs of 9-16 tokens on the host path are rdna-boosts' since r326
(`GGML_CUDA_GRAPH_MAX_TOKENS`).  The step slab's per-sequence ring of sliding-window cells is made only for the draft
model the loop drives; a target model with sliding-window layers keeps llama.cpp's own layout.  rdna-boosts' K/V-rows
attention (r359, opt-in) stays off while the loop or its slab is switched on: they use the dense mask.

- References: R. Hasan,
  N. Korobov, R. Kobus, H. Huang, D. Mehra, "NVIDIA TensorRT-LLM Now Supports Recurrent Drafting for Optimizing LLM
  Inference", NVIDIA Technical Blog, 2024-12-18 (drafting and validation inside the engine instead of the host
  runtime).  Built on: Alan Gray, "Optimizing
  llama.cpp AI Inference with CUDA Graphs", NVIDIA Technical Blog, 2024-08-07 (llama.cpp's graphs, which the loop's steps
  replay).

## J7 state between requests

| part | what | switch | type |
|---|---|---|---|
| state copy in bands | a state above 256 MiB (the prompt cache saving or restoring a long slot) goes through the pinned stage one band at a time.  One device only | `FRANK_STATE_ASYNC_BANDS` (on with one device) | speed |
| checkpoints in the background | a context checkpoint is saved asynchronously: the save returns once the device copies are queued, and the host copy (about 11 ms for Qwen3.8-27B's 150 MiB recurrent state, plus the draft's) runs on a worker thread beside the decode instead of before the request's first token | `FRANK_SERVER_CKPT_ASYNC` (on) | speed |
| prompt cache in the background | when a task takes over a slot while another slot is working, the slot's previous prompt is copied to the prompt cache on a stream of its own, so the other slots go on decoding (switching slots at 30K: their longest stall 222-298 → 128-208 ms); the new task waits for the copy.  The saved data is the same; the new prompt may start an iteration later | `FRANK_SERVER_CACHE_ASYNC` (on) | speed |
| state copies guarded | a prompt-cache save running on the copy stream reads its sequence where it was when the save began, but a batch of two or more other sequences can move that sequence's recurrent cell (the gather of a hybrid model's recurrent memory swaps out the cell in its range) and corrupt the saved state.  Such a batch, and a memory update, first wait for the copy.  With one or two slots it never acts | `FRANK_STATE_COPY_GUARD` (on) | fix |
| pinned pools | prompt-cache states and checkpoints live in pinned host memory sized at startup from the tensor shapes, copied straight to and from the device | `FRANK_SERVER_CACHE_PINNED`, `FRANK_SERVER_CKPT_PINNED` | speed |
| checkpoints on the batch grid | checkpoints are cut at batch starts, so a shared prefix is split the same way whatever follows it: a request continued from the cache gives the same output as one run from scratch | `FRANK_SERVER_CKPT_ALIGN` (on) | fix |

- References: R. Pan et al., "Marconi: Prefix Caching for the Era of Hybrid LLMs", MLSys 2025, arXiv:2411.19379 (recurrent
  states kept at chosen prefix positions, at a chunk boundary for chunked models); the SGLang Team, "Towards Deterministic
  Inference in SGLang and Reproducible RL Training", LMSYS blog, 2025-09-22 (updated 2025-09-24) (chunk cuts aligned to a fixed grid, so a sequence is
  split the same way whatever is batched with it).  B. Gao et al., "Cost-Efficient Large Language Model Serving for
  Multi-turn Conversations with CachedAttention", USENIX ATC 2024, arXiv:2403.19708 (cache saved to host memory
  asynchronously, overlapped with computation).

## FW1 K1's and M4's GEMMs from frankenstein-wmma

K1 fp8's and M4's GEMMs run on three kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT; its
README gives their origin), embedded at build time with `GGML_HIP_FRANK_WMMA_DIR` ([BUILD.md](BUILD.md#frankenstein-wmma-code-objects)).
On by default with one gfx1201 and K1 `fp8`; without the build option nothing changes.  A matmul with a weight scale
(llama.cpp's scaled NVFP4 weights) stays out of the SwiGLU GEMM (v3.1, on r403).

v3 (2026-12-02) is v2's patch text with frankenstein-wmma `2ed6126`'s kernels: the earlier kernels (`9ba570e`, from 2026-11-29)
dropped a wait that keeps a load from overwriting operands an unfinished WMMA still reads, and could give occasional wrong sums
(timing-dependent; seen on 512-row weights, the K and V projections of Qwen3.6-35B-A3B).

v4 (2026-12-04): the SwiGLU GEMM prepares its own input (with the channel maxima its producer, the FFN norm, folded in) before
it registers the channel maxima its last step writes for the down projection; before, the second registration dropped the
first and both inputs got a separate pass of channel maxima (two per FFN).  The same bits; prefill +2.45 / +2.20 % at 8K / 32K
(UD-Q4_K_XL).  v5 (2026-12-04): every K1 / M4 fp8 GEMM in the fragment mode runs on the kernels, and hipBLASLt is no longer
asked which solution it would pick.  The shapes it used to keep, where hipBLASLt splits K into slices (few output tiles: on
Qwen3.8-27B the Gated DeltaNet gate projections, 48 rows, at every prefill batch), run on a third kernel, `frank_v2_gsu.co`:
the GEMM kernel with hipBLASLt's own split of K (from the TensileLite code it was generated from) switched on, the number of
slices from hipBLASLt's rule, then hipBLASLt's sum of the slices.  The same bits as hipBLASLt (all 167 GEMMs checked over 20
prompt lengths, 22 server requests word for word); prefill +0.13 % at 8K and 32K.  Without `frank_v2_gsu.co` in the build
those shapes stay on hipBLASLt.

v6 (2026-12-04) fixes a crash v4 brought in: for a SwiGLU narrower than 1024 (a MoE model's shared expert, e.g.
Qwen3.6-35B-A3B and Qwen4-35B-A3B) the SwiGLU GEMM computed the down projection's activation layout with no KEEP channels and
divided by zero, which stopped llama-server at the first long prefill.  Such a SwiGLU now goes to the separate GEMMs, as
before v4; nothing else changes (the same bits on Qwen3.8-27B).

| part | what | switch | type |
|---|---|---|---|
| fragment layout | the weights (converted at each prefill, as before) and the activations are written in the layout the WMMA instructions read, 512 consecutive bytes per load, so the kernel's main loop reads both straight into registers, without LDS or barriers.  Taken for every fp8 GEMM (v5; before, only where hipBLASLt itself would run one of the solutions the kernel reproduces, without a split of K): the same bits | `FRANK_KQ_BLAS_EXT_FRAG` (on) | speed |
| SwiGLU in the GEMM | a SwiGLU FFN's gate and up matmuls and the GLU as one GEMM over their interleaved rows: the last step computes silu(gate) · up as ggml's GLU kernel does and folds the down projection's channel maxima, so the gate and up outputs are never written | `FRANK_KQ_BLAS_EXT_GLU` (on) | speed |
| split K (from v5) | where hipBLASLt would split K (its rule: min(⌊K / 64 / 3⌋, ⌊CUs / output tiles⌋) slices), the split-K kernel does the same split in one launch over tiles × slices: slice g reads the K blocks g, g + slices, …, with its own loop count; then hipBLASLt's sum of the slices (0 plus each slice in order, times the B scale, times the row scales) | `FRANK_KQ_BLAS_EXT_SPLIT=0`: one pass over K instead (other bits; for measurements) | speed |
| M4 (from v2) | M4's MXFP4 weights are converted straight into the fragment layout, its activations too, under the same rule as K1's; a SwiGLU whose gate and up are MXFP4 runs as the GEMM above, and its channel maxima give the down projection's batch maximum, so that pass over the GLU output is left out (the same scale) | as K1's | speed |

Prefill +2.6 / +2.9 / +2.7 % at 8K / 32K / 110K (UD-Q4_K_XL, 2 slots; against `FRANK_KQ_BLAS_EXT_FRAG=0`), the same text;
the SwiGLU in the GEMM is +1.3 to +1.6 % of it.  M4 (v2): prefill +13.7 / +12.4 / +8.5 % at 8K / 32K / 110K on an MXFP4
Qwen3.8-27B against v1.1, the same logits.  The GLU GEMM holds the gate and up weights at once: about 0.18 GiB more of
the memory pool on Qwen3.8-27B.  `FRANK_KQ_BLAS_EXT_CHECK=1` compares every new shape with hipBLASLt
([SWITCHES.md](SWITCHES.md#diagnostics-normally-unset)).

- References: E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh, "MARLIN: Mixed-Precision Auto-Regressive
  Parallel Inference on Large Language Models", arXiv:2408.11743 (2024) (weights reshuffled so that tiles lie contiguously
  in memory and load straight into the matrix instructions' register layout).

## C0001-C0004 defaults and one server check

Small changes to code that is not ours: three defaults set to the values the measurements above use, and one server check.
`FRANK_ALL=0` keeps rdna-boosts' behavior for all four; a value set for the variable itself still wins.

| patch | what | switch | type |
|---|---|---|---|
| C0001 | Linux: ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` is set before the runtime starts ([README](README.md#run-and-switches)): pinned host buffers are allocated by the driver instead of as pageable pages registered with the GPU, so swapping or compaction no longer stops the process's GPU queues | `HSA_USERPTR_FOR_PAGED_MEM` (`0` here; set it to keep another value) | speed |
| C0002 | the HIP compute-buffer margin defaults to 5 % (rdna-boosts: 10 %): 5 % covered every set of live tensors measured on one gfx1201 card | `GGML_COMPUTE_BUFFER_MARGIN_PCT` (`5` here) | memory |
| C0003 | llama-server's prefill duty defaults to off (rdna-boosts: 16): with 16, a 32K prompt next to a decoding slot took 80 % longer; with it off the prompt runs at full speed and the decoding slot waits for it | `LLAMA_SERVER_PREFILL_DUTY` (`1` here) | speed/trade-off |
| C0004 | a request to continue an empty final assistant message is rejected with 400, as one with tool calls already is: the prompt would otherwise end after the previous turn with no assistant header, and some models (Qwen4-35B-A3B) then end at once | none (`FRANK_ALL=0`: rendered as upstream) | fix |

## C0005 Qwen4: the sparse attention's visibility with several sequences

rdna-boosts' derived visibility keys for qwen4exp's sparse attention (`GGML_QSA_DERIVED_VIS`, on by default) hold one
visibility per KV stream, built for the sequence of the stream's first token.  With a unified KV cache (`--kv-unified`) all
sequences share one stream, so when one batch holds tokens of several sequences (a verification with an MTP draft, a prompt
next to another slot's decode), a token of one sequence reads another sequence's cells: an answer about one prompt talks
about another prompt served at the same time.  C0005 keeps the kq mask (one row per token, with the token's own sequence) in
a context with a unified cache and more than one sequence; other contexts keep the keys.  Without the keys the top-k reads
the mask unstriped, as the tensor itself, so the scheduler's one device copy of the mask serves every layer (one row view
per strip and layer would each be copied to the device: 4.4 GiB at `-c 98304`, ub 2048).  Measured on Qwen4-35B-A3B
UD-Q4_K_XL with 4 slots at `-c 98304`: no request read another's content over 6 rounds of a 16-job mix and 8 rounds of a
public-text check (stock r440: 8 of 8 rounds), the same text one request at a time, about 0.55 GiB more VRAM.  Reported to
rdna-boosts: [stew675/llama-cpp-rdna-boosts#445](https://github.com/stew675/llama-cpp-rdna-boosts/issues/445).

| patch | what | switch | type |
|---|---|---|---|
| C0005 | a qwen4exp context with a unified KV cache and more than one sequence keeps the kq mask instead of the derived visibility keys; the top-k then takes the mask unstriped | none (it fixes a wrong result; `FRANK_ALL=0` does not turn it off); rdna-boosts' `GGML_QSA_DERIVED_VIS=0` turns the keys off for every context | fix |

## X2 MoE prefill: the routed experts' matmuls in f16

On a MoE model, the routed experts' Q4_K / Q5_K / Q6_K matmuls of a prefill batch (`MUL_MAT_ID`, the single path and the
gate / up pair) run on one kernel after the routing, in place of the q8_1 quantization of the activations and rdna-boosts'
routed MMQ kernel.  Each wave reads its weight rows straight into registers and dequantizes them to f16 there: the 4-bit
value becomes the half 1024 + q (`0x6400 | q`, then 1024 subtracted, exact), and the scale pair is applied in one packed
half FMA as `load_tiles_q4_K` computes it; a Q6_K value is (q - 32) times its scale.  The activations are the f32 rows of
the input, rounded once to f16 (gate / up through a small f16 pass, down read in the kernel).  f16 WMMA accumulates in f32
over the whole row.  A workgroup covers 256 rows for the 32 tokens of one rdna-boosts tile descriptor.  On by default with
one RDNA4 GPU; experts kept in host memory (`-cmoe`, `-ncmoe`) do not take this path.

| part | what | switch | type |
|---|---|---|---|
| X2F | the kernel above | `FRANK_X2F` (on with one RDNA4 GPU; `0` or `FRANK_ALL=0`: rdna-boosts' MMQ) | speed/diff |

Qwen4-35B-A3B UD-Q4_K_XL: prefill +6.2 % at 32K and +5.6 % at 8K against `FRANK_X2F=0`, decode unchanged.  Kernel time
per batch of 2,048 tokens: Q4_K gate / up 660 + 37 (quantization) → 550 + 26 (f16 pass) µs, Q5_K down 860 + 79 → 681,
Q6_K down 1,066 + 77 → 793.  The values change, toward an f32 product: on the model's own activations the NMSE against an
f32 product is 1.3e-7 to 5.1e-7 (MMQ, whose activations are int8: 0.9e-4 to 4.7e-4); the KLD against a build whose routed
products are computed in f32 is at the run-to-run floor, as MMQ's (0.79 to 0.97 times the floor, zh / en, 48K-token prefix,
400 tokens).

- Code: llama.cpp (MIT): the routed-expert row ids (`mm_ids_helper`) and the K-quant scale arithmetic (`load_tiles_q4_K`,
  `dequantize_row_q6_K`) the dequantization follows.  rdna-boosts (MIT): the routed tile descriptors.
- References: Y. J. Kim, R. Henry, R. Fahim, H. H. Awadalla, "Who Says Elephants Can't Run: Bringing Large Scale MoE Models
  into Cloud Scale Production", SustaiNLP 2022, arXiv:2211.10017 (expert weights dequantized to FP16 inside the GEMM, the
  integer put into the FP16 mantissa with `0x6400 | Y` and 1024 subtracted).

## Thanks

To stew675 and the rdna-boosts contributors; to Deadcode and the radiance contributors; to the llama.cpp / ggml community;
to z-lab for the DFlash2 draft models; and to the authors of the papers above.

## Change log

Moved to [HISTORY.md](HISTORY.md).
