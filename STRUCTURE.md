# Structure

What each group in [`patches/`](patches) contains, its switches (default in brackets), where its ideas and code come
from, and the lossy parts with their KLD.  The short table is in the [README](README.md#structure); the change log is
[HISTORY.md](HISTORY.md).
Written with Claude (AI).

The patches apply to official llama.cpp `830f776cd`, in this order ([BUILD.md](BUILD.md)):

- The seven J groups, in the order of inference, one patch each (`J<n>-830-<part>-v<version>.patch`): J1 attention v23,
  J2 prefill v24.1, J3 decode v26, J4 sampling v4, J5 speculative v8, J6 step v24, J7 state v8.1.
- FW1 (`FW1-830-wmma-v10.patch`): K1's and M4's GEMMs on kernels from
  [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma).
- C0001, C0002, C0004, C0006, C0007, C0008 (`C000<n>-830-<part>-v1.patch`): defaults and three checks.
- G1-G6 (`G<n>-830-<part>-v<version>.patch`): parts outside the inference steps: G1 model-scan v2, G2 tool-text v1, G3
  windows-wddm v2, G4 multi-gpu v1.1, G5 server-scheduling v1, G6 kv-window v2.1.
- [`kernel-asm/`](kernel-asm/README.md), not a patch and optional: 40 of J1's and J3's kernels as assembly, copied into the tree after the patches.
- RB, the rdna-boosts code the groups build on, is no longer a patch of its own: each part is in the group it belongs to
  ([below](#rb-the-rdna-boosts-code)).

A group alone is not guaranteed to build; every part has a switch.  A version with a decimal (`v4.1`) is a group adapted to
a new base or a small follow-up to the version before; its next change drops the decimal.  The groups' switches that kept
the names they had while rdna-boosts carried those parts are `FRANK_` names from this release; the old names only warn
([SWITCHES.md](SWITCHES.md#old-names)).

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

**Q8_1 correction sums (J3 v9 and RB, a fix after official llama.cpp [#31247](https://github.com/ggml-org/llama.cpp/pull/31247))**:
the fused kernels that write a matmul's Q8_1 activations stored the float sum of the values before rounding; they now store
the scale times the sum of the rounded values, as `quantize_q8_1` does.  It reaches the batches MMQ takes, between mmvk's
(1-8 tokens) and K1's.  Against a reference without int8 activations, 400 tokens of a Chinese / an English text fed 16, 31,
128 or 383 at a time: KLD 0.22-0.33 of before, the largest values 2-6 times lower, top-1 agreement the same or higher; fed
one at a time (mmvk), the same.  22 hard tool-using questions run twice at temperature 0: 30 of 44 replies pass (24 before);
110K tokens greedy: the same 512 tokens.  Measured 2026-12-13 on Qwen3.8-27B UD-Q4_K_XL.

**Lenience (J5, sampling, off by default)** changes the rule that accepts sampled drafts, not the logits, so it has no
KLD of the kind above.  Its effect on the sampled distribution can be computed exactly at every verified position: at
`0.8663` and temperature 1.0, 0.005 nats per generated token (1.4 % of the probability moved), about what lowering the
temperature to 0.75-0.8 of its value does; no token the model keeps is ever dropped; greedy decoding is unchanged.  Speed:
+7.3 % on our agentic test set (temperature 1.0, thinking on), with no measurable drop in its pass rate.

## RB the rdna-boosts code

RB is the code of [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) release r453
(`v18-8e821c729-r453`) that these patches keep, carried as our own code since then (MIT, Copyright (c) 2026 stew675 and the
rdna-boosts contributors: [`third_party/rdna-boosts/LICENSE`](third_party/rdna-boosts/LICENSE),
[`third_party/rdna-boosts/NOTICE`](third_party/rdna-boosts/NOTICE)).  It was one patch on official llama.cpp until it was
split into the groups: each part is now in the patch of the group it belongs to (attention in J1, prefill in J2, decode in
J3, and so on; several GPUs in G4, the server's scheduling in G5, the KV window in G6).  Every hand-written file it adds or changes says so in its first lines; the
FlashAttention instance files in `fattn-own-instances/` are written by its generator there (`generate_fattn_own.py`),
whose header says so.  It includes rdna-boosts r457's fix for
[issue #418](https://github.com/stew675/llama-cpp-rdna-boosts/issues/418): the recurrent state's fill, in-place move and
extra-state copy are emitted only when they have rows, and the row ids are not set when no node reads them
(`LLAMA_RS_KEEP_EMPTY_COPY=1` restores the constant-shape graph), and rdna-boosts r583's IQ3_S path of the RDNA4 k-split
matvec ([issue #596](https://github.com/stew675/llama-cpp-rdna-boosts/issues/596), in J3).

What it keeps, for dense models on RDNA4: its attention kernels (the decode / verify band, the KQ block table, the tile and
WMMA paths), its Gated DeltaNet fusions (the gate / beta chains, the state and convolution-state gathers, the snapshot
writes), its quantized matvec and matmul kernels, its fusions (RMS norm, gated activations and their Q8_1 output), its
graph and scheduling changes, the DFlash2 and MTP drafters, the server's slot scheduling and its command-line options.
Where J1 (the KV store) and J2 (the Gated DeltaNet prefill and convolution) have rewritten RB's code, RB's version is
gone and the switch's `0` arm is official llama.cpp's path; J3's small kernels keep the RB kernels they stand in for as
their `0` arm (the unfused ops where those are gone).

Its flash-attention kernels are in files of their own, in the namespace `fattn_own`: a copy of official llama.cpp's
flash-attention kernels with RB's changes (`fattn-own-common.cuh`, `fattn-own-mma.cuh`, `fattn-own-rdna.cuh`,
`fattn-own-tile.cu` / `.cuh`, `fattn-own.cu` / `.cuh`), the build rules of its instances (`fattn-own.cmake`) and the
instances themselves (`fattn-own-instances/`).  Official llama.cpp's flash-attention files stay as they are but for four
lines in `fattn.cu` that hand an op to the copy; the copy leaves an attention bias, the kv_rows form, the 576 head (MLA)
and the ops its kernel choice gives the vec kernel to the official kernels (`FRANK_FA_OWN=0`: every op,
[SWITCHES.md](SWITCHES.md#ab-switches-normally-unset)).  The build option `FRANK_FA_TYPES` lists the K / V types it has
instances for (default `f16;q4_0;q5_1;q8_0;bf16;iq4_nl`; [BUILD.md](BUILD.md#build-options)).

What it leaves out, so that official llama.cpp's code stays there: what rdna-boosts wrote only for MoE models (the routed
experts' kernels, experts in host memory and their cache), for Qwen4's experimental layers, for RDNA2 / RDNA3, the
experimental tensor split and its unfinished all-reduce fusion, the staging of host weights, the MMB kernels, and the two
chunked Gated DeltaNet kernels ported from libr4d ([NOTICE](third_party/rdna-boosts/NOTICE)).  Since version `2026121621` also: the branches for other GPUs
(RDNA2 / RDNA3 / gfx11 / CDNA / GCN, NVIDIA / MUSA) and for other model families (DeepSeek-V4's hyper-connections, gemma4's
norm fusions), the routed experts' matvec changes, the loader of per-architecture variant libraries, the activation
quantizer's chunking, the switches that only printed or traced, and the fusion that had a gated activation (GLU) write the
next verify-batch matvec's Q8_1 input (measured even); RB's dense matvec dispatch runs on RDNA4 only.  After version
`2026121621` also: the code J1, J2 and J3 had replaced, which only their switches' `0` arms still ran (RB's RoPE and
KV-store fusions, its fp32 chunked Gated DeltaNet kernel and dispatch, its convolution matching), its flash-attention
branches for other GPUs and its K/V-rows arms, its copies of official code that official llama.cpp has changed since
(official's current code instead), its multi-GPU code for MoE models, other model families and other GPUs, its pinned
input ring and its own split-input copies, its server options that were off by default, and its edits to official files
that changed only names, declarations or generated option tables.  Since then also: its 9-16 row MMQ choice (official
llama.cpp's few-row kernels instead), the MTP drafter's adaptive depth, alignment and draft KV window, its prefill duty,
`-ib` and `-of`, its check that K and V share one cache type (J1 refuses only a pair with one of them `q8_0r`), its
shutdown of deferred requests, the Qwen3.x attention gate's copy (official llama.cpp's graph of #35118), and by default its
KV admission and full stop (official llama.cpp's preemption instead, G5).  Changed since r453: the Q8_1 correction sums of its
fused kernels follow official llama.cpp's [#31247](https://github.com/ggml-org/llama.cpp/pull/31247) (the sum of the
rounded values times the scale, as `quantize_q8_1` writes it), and its comments name the groups' switches by their
`FRANK_` names.

Its switches keep rdna-boosts' names: [SWITCHES.md](SWITCHES.md#rb-the-rdna-boosts-code).

## J1 attention

The KV cache of the full-attention layers and every kernel that reads it, for prefill, decode and draft verification.

| part | what | switch | type |
|---|---|---|---|
| F8 | prefill flash attention in fp8 on RDNA4, from a `q8_0` or `q8_0r` cache: batches of 32 tokens or more over 512 KV cells or more; no growing f16 staging copy.  The row sum is counted from the rounded fp8 probabilities (numerator and denominator from the same numbers); barriers order LDS only; WMMAs of two accumulators issued in turn where measured faster | `FRANK_FA_FP8` (on) | speed/lossy |
| `q8_0r` cache | a KV type whose rows hold 256 8-bit codes followed by their 8 scales, written in the same kernel as the KV store, and its own decode / verify kernel: one pass over the KV for the whole GQA group, the split points fixed (they do not move with the KV length or the number of queries), so decode and verification of the same token give the same numbers; every wave loads KV | `-ctk q8_0r -ctv q8_0r`; `FRANK_FA_Q8R` (on) | speed/diff |
| `q8_0r` verification up to 31 rows | on a `q8_0r` cache, a draft's verification batch of 9-31 tokens keeps the ordinary (packed) KQ mask, so the `q8_0r` kernel takes it.  RB gives a batch of 9 tokens or more at the start of the cache a mask derived on the device, which the `q8_0r` kernel does not read; such a batch ran on f16 copies of K and V, converted at every call (about 0.37 ms per 1K cells).  It matters without J6's loop (several GPUs, or the loop off): a 103K-token copy task with n-gram drafts decodes 26 % faster; with the loop the output is the same.  `2` also keeps a prompt's 9-31 token tail packed | `FRANK_FA_Q8R_PACKED` (1) | speed/diff |
| 9-16 row verification | with a `q8_0` cache, a verify batch of 9-16 query rows (two slots verifying at once, a long n-gram draft) runs as two halves through the RDNA4 decode band instead of the generic kernel, from 8192 KV cells.  Each row gets the result a batch of 8 rows or fewer gives | `FRANK_FA_BAND_SPLIT` (on), `_MIN_KV` (8192) | speed/diff |
| shared KQ block table | the attention layers of one graph evaluation share the mask's block table (the KV-group bitmap), built once per evaluation | `FRANK_FA_KQ_BLOCKS_REUSE` (on) | speed |
| `q8_0r` by layer | with `-ctk q8_0r -ctv q8_0r`, only the layers the `q8_0r` kernel takes (head 256, at most 6 query heads per KV head, no attention sinks) get the `q8_0r` cache; the others keep `q8_0` and run on its kernels instead of on f16 copies of K and V, and the log names them.  Qwen3.8-27B is unchanged; Qwen3.6-35B-A3B (8 query heads per KV head): decode +2.6-2.8 %, the same text | — | speed |
| own KV store | the K / V cache rows written in the kernel that applies the norm and RoPE (and the Hadamard rotation), for decode / verify blocks and prefill waves; Q / K pairs in one launch; the `q8_0` / `q8_0r` row writes; their graph matching.  Our own code in place of RB's kernels (the same bits as theirs); off, official llama.cpp's paths run | `FRANK_OWN_KVW` (on) | speed |
| Gemma 4's V norm with the kernel behind it (v23) | Gemma 4 norms every V head, one more launch in each layer.  With an `f16` or `f32` cache the Q / K pair, which writes the V rows too, runs that norm in the same launch; with a quantized cache the norm and the Hadamard rotation after it are one kernel, for decode and prefill.  Heads of up to 256 values (the global layers' 512 stay separate).  Gemma 4 12B at 4K: a step 1.7-2.2 % shorter with an `f16` cache (with the next row), about 0.5 % with `q8_0`, prefill 0.5 % | `FRANK_KVW_VNORM` (on) | speed |
| the Q / K pair for models whose Q has a norm (v23) | with an `f16` or `f32` cache the roped Q of Gemma 3 / 4 and Qwen3 dense lies over its own projection; the pair took that for a conflict and left Q to separate launches.  It reads a row before it writes it, so this is allowed now, as in llama.cpp's own norm + rope | - | speed |
| masked KV groups skipped | the decode / verify band skips the KV groups every row masks (the other slots' cells of a unified cache) | `FRANK_FA_BAND_SKIP` (on) | speed |
| head 128 in the band | 128-dim heads (5-7 query heads per KV head folded to 8) run in the decode / verify band once the KV cells times the passes it saves reach a threshold | `FRANK_FA_BAND_WMMA_H128` (auto), `FRANK_FA_BAND_H128_MIN_WORK` (20000) | speed/diff |
| an f16 cache's prefill kernel without true 16-bit registers (v22) | the prefill flash attention kernel of 256-dim heads with 2 or 5-7 query heads per KV head and an f16 cache (Qwen3.8-27B run without `-ctk` / `-ctv`) sits in a source file of its own, compiled with RDNA4's true 16-bit registers (LLVM's `real-true16`) off: ROCm 10.0.0's clang then makes code that takes 24-27 % less time.  Bit-identical; the other head sizes do not gain and are compiled as before | none (at build time; `MMA_NO_TRUE16` in `generate_fattn_own.py`) | speed |
| kernels a newer compiler makes slower, as assembly (v22) | the clang of ROCm 10.1 and 10.2 makes slower gfx1201 code of many flash attention kernels than ROCm 10.0.0's ([ROCm/TheRock#9990](https://github.com/ROCm/TheRock/issues/9990)).  Where the source could not be changed so that both make fast code, the kernel also exists as assembly, ROCm 10.0.0's machine code, which an assembler only translates: one file a kernel in this repository's [`kernel-asm/`](kernel-asm/README.md), copied into the tree after the patches (optional).  38 attention kernels: `f16` caches (llama.cpp's default) with 64 to 256-dim heads, `bf16` with 64 to 512, `q4_0` with 256, `q8_0` with 96; of each head size those that prompts run on and whose assembly takes at least 2.5 % less time than ROCm 10.2.0's code.  CMake assembles the files it finds with the HIP compiler and embeds them; they run on gfx1201, everything else and the fallback is the compiled kernel, which is always built.  `generate.py` in `ggml/src/ggml-cuda/kernel-asm/` writes the files; CMake compares a hash of the sources each was made from and leaves a file out, with a warning, when it does not match | `FRANK_FA_ASM` (on) | speed |
| quantized caches read in words (v22) | the prefill, decode and verify kernels fetched the 4 and 5-bit values of a `q4_0`, `q5_1` or `iq4_nl` cache byte by byte, and looked up each `iq4_nl` value in a table in memory.  They now fetch two 32-bit words for 8 values and unpack them in registers, the `iq4_nl` table by byte permutes of constants; a `q8_0` cache with 512-dim heads stays packed until the conversion.  The values are the same.  In a few shapes (64-dim heads with 8 query heads per KV head, 96-dim with 1) the kernel is split or adds in another order and the last bits differ, no further from double precision than before | — | speed |
| the KV cache split over blocks by our own rule (v22) | the attention kernels planned how many blocks (workgroups) share the KV cache with the runtime's occupancy answer.  ROCm 10.0 counts half of a WGP's 128 KiB of LDS there and 10.2 all of it, so the split, the speed and the last bits of the output depended on the ROCm version.  Now: batches of up to 8 rows keep ROCm 10.0's answer (64 KiB over the LDS of a block), the same bits on every version; larger batches take 4 blocks per WGP with 128-dim heads, 2 with 256, 3 with 512, whole tiles when they fill the waves, and a number of blocks that divides evenly over the output tiles, which the cheap combining kernel needs.  Attention alone, batches of 9 to 256 rows: 6-13 % less time at 128 dims, 16-18 % at 256, 41-47 % at 512.  F8 and the `q8_0r` decode kernel have splits of their own and do not ask the runtime | `FRANK_FA_SPLIT` (on) | speed/diff |
| the band from 2048 cells with drafts (v22) | 256-dim heads and a plain (`q8_0`, `f16`, ...) cache: while the server does speculative decoding the decode / verify band takes over from the tile kernel at 2048 KV cells (4096 with 8 or 12 query heads per KV head) instead of about 10000, the length where a one-token step crosses.  The tile kernel's time grows with every row of a verify batch, the band's one block of 8 rows does not, so verify batches cross much earlier; every width 1-8 follows, so decode and verify still run one kernel at a given length | `FRANK_FA_BAND_H256_SPEC` (on) | speed/diff |
| low GQA in the band | 128-dim heads with 1-4 or 8 query heads per KV head and an f16 cache run in the decode / verify band while the server does speculative decoding, for verify batches of at least 6 rows (4 from 12288 cells) once the cache holds 4096 cells: the tile kernel's time grows with every row of a verify batch, the band's one block does not; narrower batches, plain decode and shorter caches keep the tile kernel, which is faster there | `FRANK_FA_BAND_LOWGQA` (auto), `FRANK_FA_BAND_LOWGQA_MIN_KV` (4096), `_MIN_W` (6), `_MIN_W_LONG` (4) | speed/diff |
| derived mask reused | a hybrid model's graph that reads the derived KQ mask is reused as a plain model's is, instead of being rebuilt for every batch of more than 8 tokens | `FRANK_KQ_MASK_DERIVED_REUSE` (on) | speed |

J1's flash-attention entry (the `q8_0r` kernel, F8, the op on f16 copies of a `q8_0r` cache) and the shared KV-group
bitmap are in `fattn-frank.cu` / `.cuh`; the 9-16 row halves are a J1 line in RB's `fattn-own.cu`.  Official llama.cpp's
K/V-rows attention, which RB makes opt-in (`LLAMA_KV_ROWS_DISABLE=0`), has no AMD kernel: its probe declines it and the
dense mask stays; it also stays off while J6's loop is switched on.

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

The large-batch path apart from attention, one patch from v18 (the parts a and b of v17 together; their history is in
[HISTORY.md](HISTORY.md)).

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
| own Gated DeltaNet kernel | chunked Gated DeltaNet prefill on an own WMMA kernel (128-dim heads): per chunk of 64 tokens and key head, K Kᵀ and Q Kᵀ once for the value heads that share the key head; per 64 value columns the state stays in f32 in the WMMA accumulators, and each 16-token block is solved by forward substitution; bf16 operands, f32 accumulation.  Replaces rdna-boosts' chunked kernel | `FRANK_GDN_OWN` (on; `0`: the sequential kernel) | speed/diff |
| own Gated DeltaNet prefill | which kernel takes which Gated DeltaNet batch (the chunked kernel, then a sequential tail of 16 tokens; a replay of the rollback engine chunked as well, from the replayed state), the direct convolution kernel and its matching.  Our own code in place of RB's dispatch and convolution (the same bits as theirs); off, official llama.cpp's sequential kernel takes every batch and the convolution runs unfused | `FRANK_OWN_GDN` (on) | speed, fix |
| TQ1_0 / TQ2_0 | ternary weights on the GPU: their matmuls (bit-identical to the CPU backend's x86 path) and row lookups; one-token graphs fuse gate + up + SwiGLU, a matmul with its residual ADD, and the matmuls of one input | `FRANK_TQ`, `FRANK_TQ_FUSE` (on) | speed |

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

**K1 and M4 on several GPUs (from v20; was T0139J2).**  K1's two hipBLASLt paths (fp8 and f16) and M4 kept one hipBLASLt handle, made on the GPU that used it first, so with two
gfx1201 GPUs the second one's GEMM failed (`invalid device ordinal`) and the server stopped.  Now each GPU has its own
handle, made on that GPU, and the fp8 GEMM's shape cache and its readiness checks are keyed by the GPU as well.  On one
GPU nothing changes: the same tokens, log-probabilities and top-3 as before (checked on the 27B, an ERP prompt, 46 tokens).
Type: fix.

## J3 decode / verify

Batches of 1-16 tokens apart from attention.

| part | what | switch | type |
|---|---|---|---|
| mmvk | Q4_K / Q5_K / Q6_K matmuls of 1-8 tokens keep the activations in registers across several weight rows; the matmuls that read one input go out as one launch.  The dot product of each weight block with the activations is llama.cpp's own (`vecdotq.cuh`, from v6).  On when llama-server verifies drafts.  IQ4_XS / IQ4_NL / MXFP4 take it too (from v5.4), and NVFP4 (from v5.5); their values change: [lossy parts](#lossy-parts).  Q8_0 weights with K of 4096 or more and 512 rows or more (from v8), each output summed in the order of the stock k-split kernel | `FRANK_MMVK` (2), `FRANK_MMVK_EXT` (23) | speed/diff |
| Gated DeltaNet verification | each slot keeps two recurrent-state planes (after its last batch, and the one that batch started from) and per-token replay factors instead of one full state per draft token; a partly rejected draft is replayed.  About 1 GiB less VRAM with 2 slots on Qwen3.8-27B.  After a verify batch the state after it is not written: the next batch always starts from the state the batch started from and replays the accepted tokens, also when all were accepted (0.1-0.5% less time per step).  The verify kernel reads and writes the state with non-temporal hints.  A speculative checkpoint (llama-server's save of the state before a draft longer than the snapshots) replays a pending rollback once, in one graph per device, and asking for the state's size replays nothing (from v7: the save 17.8 → 2.5 ms).  Off (`FRANK_RS_ANCHOR=0`, `-sm tensor`): llama.cpp's replay (rdna-boosts' since r400) | `FRANK_RS_ANCHOR` (on), `FRANK_RS_REPLAY_ALL` (on), `FRANK_GDN_NT` (on) | memory, speed |
| fused decode | the draft model's convolution, the Gated DeltaNet convolution state, the norm before quantization in registers; the Gated DeltaNet output norm inside its gate's Q8_1 kernel for a SiLU gate too (Qwen3.x); the convolution and its state store as one kernel per decode / verify step; one empty block against the gfx1201 grid stall for mmvk, the row lookups, the FA stream-k fixup and the q / k norm pair | switches in [SWITCHES.md](SWITCHES.md); `FRANK_FUSE_GDN_NORM_GATE_SILU`, `FRANK_GDN_CONV_STORE`, `FRANK_GRID_STALL_PAD` (on) | speed |
| int2 draft head | the output layer of the DFlash2 draft model, and from v24 of an MTP draft (a model's own MTP layer) whose tokens are sampled on the GPU as by default, is scored from a resident int2 copy of its weight (asymmetric, 64 values per group); the best 512 of each column are recomputed through mmvk, bit for bit as the plain path computes them, and the rest are set to -inf.  When the true top 16 (an MTP draft: top 10) is not among the 512, only that draft changes, never the verified output.  About 2% less time per step with DFlash2, which scores a whole draft at once; about 9% with an MTP draft of 5 tokens, which reads the output layer once a token.  0.4 GiB more VRAM (outside `--fit`; if it cannot be allocated the plain path stays).  On with one RDNA4 GPU | `FRANK_HEAD_INT2` (on) | speed |
| own small kernels | the Q8_1 activation cache, an RMS norm writing the next matmul's Q8_1 rows (with its residual ADD), gated products (UNARY × MUL; a GLU has its own row below) and gated norms writing Q8_1, the Gated DeltaNet gate / beta pair, the prefill's narrow-row norm.  Our own code in place of RB's, with the same bits | `FRANK_OWN_FUSE` (on) | speed |
| a post norm with what follows it (v26) | models with post norms (Gemma 2 / 3 / 4) end each half layer with a norm, its weight and the residual ADD, Gemma 4 then with a layer scalar, and the next half starts with a norm that writes the Q8_1 rows of the matmuls behind it.  At 1-8 tokens these five launches a layer are two now, bit-identical.  Gemma 4 12B at 4K: a step 2.7-3.5 % shorter.  In prefill too, where the same launch takes the channel maxima of the K1 matmul behind it: prefill 1.3-1.6 % shorter | `FRANK_POST_NORM` (on; `2` logs each form once) | speed |
| a GLU straight to Q8_1 (v26) | at 1-8 tokens a GLU that only the down projection reads is written as that matmul's Q8_1 rows, by one kernel instead of two; its F32 output, which nothing else reads, is not written.  J6 v24 finds the reader.  Bit-identical; with Qwen3.8-27B and the DFlash2 draft a step is 0.8 / 0.5 % shorter after 8K / 32K prompts | `FRANK_GLU_Q8` (on; `2` logs it once) | speed |
| k-split verify tail | the k-split matvec of a verify batch sums its partial results by halving, all rows at once | — | speed |
| IQ3_S in the k-split matvec | on RDNA4 each block copies the 512-entry IQ3_S grid to LDS once, and each weight block is decoded once (grid lookup and signs) for every token of the batch and for the fused gate matrix, instead of once per token; the dot products are those of `vec_dot_iq3_s_q8_1` in the same order, so the output is the same bit for bit (rdna-boosts r583) | — | speed |
| mmvk's table types load first (v24) | with IQ4_NL, MXFP4 and NVFP4 weights and up to 4 tokens, mmvk loads the weights of all its rows before the arithmetic.  The loop left at the first row past the end of the matrix, and ROCm 10.2.0's clang waited for each row's load before it issued the next; the output is the same bit for bit | — | speed |
| IQ3_S matmuls of 9-16 tokens as assembly (v24) | the two `mul_mat_q` kernels, ROCm 10.0.0's machine code, embedded like J1's attention kernels ([J1](#j1-attention)); the compiled ones are always built and are the fallback.  The same output | `FRANK_MMQ_ASM` (on) | speed |
| BF16 matvecs without LTO (v24) | ROCm 10.2's clang compiles the device side with link-time optimization by default (10.0's did not), and with it the `mul_mat_vec_f` kernels of BF16 weights and 3 or more tokens compute the addresses of every token's activations again in each iteration (8 tokens: 198 instructions in the loop instead of 152).  `mmvf.cu` is compiled with `-fno-offload-lto` when the compiler knows the option; the other files are the same or better with LTO.  The same output | — (at build time) | speed |
| moved recurrent cells | a recurrent cell moved within or out of a batch keeps its rollback snapshot and bound | `FRANK_RS_MOVED_OUT_ROLLBACK` (on) | fix |
| Q8_1 correction sums | the fused kernels that write Q8_1 rows store the scale times the sum of the rounded values, as `quantize_q8_1` does (official llama.cpp #31247; RB's kernels too) | — | fix |
| Q8_1 cache key | the activation cache takes only views at their source's own address, so two offset views of one tensor no longer share an entry | — | fix |

v7.2 / v7.3 (rdna-boosts r424 / r440): r417 removed the rollback windows of the Gated DeltaNet convolution state, which the
verification above reads; J3 restores them, with the slot order built once per graph and device.  r437 / r438 restored the
same windows upstream with the order built per layer; J3 keeps its own (the same values, three graph nodes fewer per
convolution layer).

- Code: rdna-boosts (MIT): the grid-stall padding helper; the IQ3_S path of the k-split matvec (r583).  llama.cpp (MIT): mmvk's K-quant and IQ4_XS block dot products (`vec_dot_q4_K_q8_1` and its siblings in `vecdotq.cuh`, called as they are from v6).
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
  inner-product search).

## J4 sampling

| part | what | switch | type |
|---|---|---|---|
| reasoning guard | an end of turn sampled inside the reasoning becomes the reasoning's end tag (`</think>`), so the model writes its answer instead of leaving it in the reasoning with an empty reply.  Nothing before that point changes; when it fires the model usually writes the answer again (leave room in `max_tokens`) | `FRANK_REASONING_GUARD` (on) | guard |
| exact top-k | when the samplers ahead of top-k change only a small, known set of tokens (logit biases, a penalties window) and the k-th token is strictly ahead of the next, only those k tokens go through the sampler chain: the same tokens | `FRANK_FAST_TOPK` (on) | speed |
| backend sampler reserved once | setting or removing a backend sampler reserves the compute buffers again only when they were not reserved for one at least as wide | `FRANK_BACKEND_SAMPLER_RESERVE_ONCE` (on) | speed |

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
| speculative checkpoint on the device | the target's speculative checkpoint (saved before a verify whose draft is longer than the rollback window) stays in VRAM with one GPU and room for it: a save and a restore are device copies | `FRANK_SERVER_SPEC_CKPT_DEVICE` (on) | speed |
| layer inputs copied early | the copy of each layer input a DFlash2 draft reads is made right after that layer, so the input is free from there on (the target's compute buffer 757 → 625 MiB at `-ub 2048`); the target's compute buffers are reserved with those copies in place | `FRANK_LAYER_INP_EARLY` (on) | memory |
| prompt tail for the draft | a DFlash draft whose every layer has a sliding window ingests only the prompt rows it can see | `FRANK_DFLASH_INGEST_TAIL` (on) | speed |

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
| official fusions | fusions go through official llama.cpp's `fusion.cu`: this repo's dispatch first, then official matchers for the chains it leaves (yielding to mmvk's weights, K1's matmuls and the Gated DeltaNet anchors).  Official's Gated DeltaNet chain fusions do not run, so this repo's own keep the graph they match | `FRANK_FUSE_OFFICIAL` (on) | speed |

The loop gives greedy output identical to the host path; at temperature > 0 the draft model's placement can change a token,
as on the host path.  A tied token embedding (a model without an output weight) is not mapped: it stays in VRAM as the
output layer, one copy for both.  Graphs of up to 16 tokens on the host path: RB's (`GGML_CUDA_GRAPH_MAX_TOKENS`, 16 by default
here).  With RB's graphs, a verify graph without a recurrent-state copy starts the loop as before.  The step slab's per-sequence ring of sliding-window cells is made only for the draft
model the loop drives; a target model with sliding-window layers keeps llama.cpp's own layout.  The K/V-rows attention
(opt-in) stays off while the loop or its slab is switched on: they use the dense mask.  A graph split's inputs are
copied as official llama.cpp copies them.  Official llama.cpp's sharing of a draft context's compute buffers with its
target's (its #34202) stays off unless `FRANK_SHARE_COMPUTE_BUFFERS=1`: the loop and the draft's second scheduler were
measured with separate buffers.

- References: R. Hasan,
  N. Korobov, R. Kobus, H. Huang, D. Mehra, "NVIDIA TensorRT-LLM Now Supports Recurrent Drafting for Optimizing LLM
  Inference", NVIDIA Technical Blog, 2024-12-18 (drafting and validation inside the engine instead of the host
  runtime).  Built on: Alan Gray, "Optimizing
  llama.cpp AI Inference with CUDA Graphs", NVIDIA Technical Blog, 2024-08-07 (llama.cpp's graphs, which the loop's steps
  replay).
- Files: since v20 its mapped buffer type and the entry points llama reaches by proc address are in
  `ggml-cuda-mapped-buft.inc` and `ggml-cuda-own-procs.inc`, which `ggml-cuda.cu` includes where that code stood (unchanged).

## J7 state between requests

| part | what | switch | type |
|---|---|---|---|
| state copy in bands | a state above 256 MiB (the prompt cache saving or restoring a long slot) goes through the pinned stage one band at a time.  One device only | `FRANK_STATE_ASYNC_BANDS` (on with one device) | speed |
| checkpoints in the background | a context checkpoint is saved asynchronously: the save returns once the device copies are queued, and the host copy (about 11 ms for Qwen3.8-27B's 150 MiB recurrent state, plus the draft's) runs on a worker thread beside the decode instead of before the request's first token | `FRANK_SERVER_CKPT_ASYNC` (on) | speed |
| prompt cache in the background | when a task takes over a slot while another slot is working, the slot's previous prompt is copied to the prompt cache on a stream of its own, so the other slots go on decoding (switching slots at 30K: their longest stall 222-298 → 128-208 ms); the new task waits for the copy.  The saved data is the same; the new prompt may start an iteration later | `FRANK_SERVER_CACHE_ASYNC` (on) | speed |
| state copies guarded | a prompt-cache save running on the copy stream reads its sequence where it was when the save began, but a batch of two or more other sequences can move that sequence's recurrent cell (the gather of a hybrid model's recurrent memory swaps out the cell in its range) and corrupt the saved state.  Such a batch, and a memory update, first wait for the copy.  With one or two slots it never acts | `FRANK_STATE_COPY_GUARD` (on) | fix |
| pinned pools | prompt-cache states and checkpoints live in pinned host memory sized at startup from the tensor shapes, copied straight to and from the device | `FRANK_SERVER_CACHE_PINNED`, `FRANK_SERVER_CKPT_PINNED` | speed |
| checkpoints on the batch grid | checkpoints are cut at batch starts, so a shared prefix is split the same way whatever follows it: a request continued from the cache gives the same output as one run from scratch | `FRANK_SERVER_CKPT_ALIGN` (on) | fix |
| huge pages for the prompt cache | a new prompt-cache buffer of 64 MiB or more is faulted in as 2 MiB transparent huge pages: zero-filling a 3.5 GiB slot state took 1.6-1.7 s in 4 KiB pages, about 0.4 s | `FRANK_SERVER_CACHE_HUGEPAGE` (on, Linux) | speed |

- References: R. Pan et al., "Marconi: Prefix Caching for the Era of Hybrid LLMs", MLSys 2025, arXiv:2411.19379 (recurrent
  states kept at chosen prefix positions, at a chunk boundary for chunked models); the SGLang Team, "Towards Deterministic
  Inference in SGLang and Reproducible RL Training", LMSYS blog, 2025-09-22 (updated 2025-09-24) (chunk cuts aligned to a fixed grid, so a sequence is
  split the same way whatever is batched with it).  B. Gao et al., "Cost-Efficient Large Language Model Serving for
  Multi-turn Conversations with CachedAttention", USENIX ATC 2024, arXiv:2403.19708 (cache saved to host memory
  asynchronously, overlapped with computation).

## FW1 K1's and M4's GEMMs from frankenstein-wmma

K1 fp8's and M4's GEMMs, and from v9 the SwiGLU GEMM of BF16 weights, run on five kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT; its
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
| GeGLU in the GEMM (v10) | the same for a GeGLU FFN (Gemma): the last step computes ggml's gelu(gate) · up, 0.5 x (1 + tanh(√(2/π) x (1 + 0.044715 x²))), with the arithmetic of the compiler's `tanhf` and without its branches: the same bits as ggml's kernel for each of the 2^32 values a gate can have | `FRANK_KQ_BLAS_EXT_GLU` (on) | speed |
| split K (from v5) | where hipBLASLt would split K (its rule: min(⌊K / 64 / 3⌋, ⌊CUs / output tiles⌋) slices), the split-K kernel does the same split in one launch over tiles × slices: slice g reads the K blocks g, g + slices, …, with its own loop count; then hipBLASLt's sum of the slices (0 plus each slice in order, times the B scale, times the row scales) | `FRANK_KQ_BLAS_EXT_SPLIT=0`: one pass over K instead (other bits; for measurements) | speed |
| M4 (from v2) | M4's MXFP4 weights are converted straight into the fragment layout, its activations too, under the same rule as K1's; a SwiGLU whose gate and up are MXFP4 runs as the GEMM above, and its channel maxima give the down projection's batch maximum, so that pass over the GLU output is left out (the same scale) | as K1's | speed |
| BF16 SwiGLU (v9) | a SwiGLU FFN with BF16 gate and up weights as one GEMM: hipBLASLt's own kernel for these shapes with the addresses of the weight rows and the last step changed.  A workgroup takes 64 channels, their gate and their up rows, and starts its sum over K where the separate GEMM's workgroup of those rows does, so each row is summed in the same order; the last step computes silu(gate) · up as ggml's GLU kernel does | `FRANK_BF16_GLU` (on) | speed |

Prefill +2.6 / +2.9 / +2.7 % at 8K / 32K / 110K (UD-Q4_K_XL, 2 slots; against `FRANK_KQ_BLAS_EXT_FRAG=0`), the same text;
the SwiGLU in the GEMM is +1.3 to +1.6 % of it.  The GeGLU in the GEMM (v10): Gemma 4 12B UD-Q4_K_XL, prefill time
-3.7 / -2.9 % at 2K / 8K with an `f16` cache, -3.2 / -2.1 % with `q8_0`.  M4 (v2): prefill +13.7 / +12.4 / +8.5 % at 8K / 32K / 110K on an MXFP4
Qwen3.8-27B against v1.1, the same logits.  The GLU GEMM holds the gate and up weights at once: about 0.18 GiB more of
the memory pool on Qwen3.8-27B.  `FRANK_KQ_BLAS_EXT_CHECK=1` compares every new shape with hipBLASLt
([SWITCHES.md](SWITCHES.md#diagnostics-normally-unset)).

- References: E. Frantar, R. L. Castro, J. Chen, T. Hoefler, D. Alistarh, "MARLIN: Mixed-Precision Auto-Regressive
  Parallel Inference on Large Language Models", arXiv:2408.11743 (2024) (weights reshuffled so that tiles lie contiguously
  in memory and load straight into the matrix instructions' register layout).

## C0001, C0002, C0004, C0006, C0007 and C0008 defaults and three checks

Small changes to code that is not ours: three defaults set to the values the measurements above use, and three checks.
`FRANK_ALL=0` keeps RB's or official llama.cpp's behavior for all but C0006 and C0008; a value set for the variable itself still
wins.

| patch | what | switch | type |
|---|---|---|---|
| C0001 | Linux: ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` is set before the runtime starts ([README](README.md#run-and-switches)): pinned host buffers are allocated by the driver instead of as pageable pages registered with the GPU, so swapping or compaction no longer stops the process's GPU queues | `HSA_USERPTR_FOR_PAGED_MEM` (`0` here; set it to keep another value) | speed |
| C0002 | the HIP compute-buffer margin defaults to 5 % (RB: 10 %): 5 % covered every set of live tensors measured on one gfx1201 card | `GGML_COMPUTE_BUFFER_MARGIN_PCT` (`5` here) | memory |
| C0004 | a request to continue an empty final assistant message is rejected with 400, as one with tool calls already is: the prompt would otherwise end after the previous turn with no assistant header, and some models (Qwen4-35B-A3B) then end at once | none (`FRANK_ALL=0`: rendered as upstream) | fix |
| C0006 | official llama.cpp's memory-range check of a fusion window also checks a leaf in the compute buffer (a scheduler copy of a host weight under op offload), whose memory may already belong to a later node's output, as RB's own check did; a weight leaf is skipped as before (rdna-boosts issue #287) | none | fix |
| C0007 | official llama.cpp's room in the compute buffer for the Q8_1 rows an RMS norm times its weight writes (its #34122) is not reserved: this repo's fused kernels write those rows, so the compute buffer is laid out as before | `GGML_CUDA_CONVERT_SCRATCH` (`0` here; `FRANK_ALL=0`: `1`) | memory |
| C0008 | official llama.cpp fuses a chain of ADD (or MUL) nodes into one kernel that reads every operand and writes the last node's output; an operand whose memory partly overlaps that output (the allocator gave a finished operand's range to the last node) is a read / write race, so such a chain is left unfused, checked with official llama.cpp's `ggml_cuda_check_fusion_memory_ranges`.  A chain whose first input is the output itself (in place) stays fused: each element is read before it is written.  The race was found and fixed in rdna-boosts r579, whose fix also leaves the in-place chain unfused | none | fix |

## G1 the model scan

Before a model loads, llama-server checks the GGUF file and its chat template and stops the load on a finding: data in the
file that its loader never reads (bytes after the tensor data, non-zero padding, encoded metadata), and a chat template
that adds commands or hidden instructions to the conversation (`--no-model-scan`, `--no-chat-template-scan` turn the
checks off; `--chat-template-trust <sha256>` skips the template scan for a template whose exact bytes you have reviewed).  It is our pull request #419 to rdna-boosts as rdna-boosts r476 took it in (block 0018: its r469 metadata rules,
r472's graded template findings and `--chat-template-trust`), with r481's fix for its issue #478 (the rendering probe
per template); both checks are on by default here.  Type: guard.

Version 2 (ours) adds two rules.  A link (an http or https URL whose host looks like one) in a template's own text is a
finding: in its source outside the Jinja comments, where templates cite their sources, and in the text it renders around
the probe conversations.  It is graded like the instructions a template adds when a message holds some words: a
template that came with the model file is refused, one you supplied is logged (a system prompt of your own may hold a
link); a link to a script or a program is refused either way, as before.  And a text-to-speech template, which turns a
text to speak into the prompt of a speech model and may rewrite it (number normalization, text to phonemes), is now
rendered too: for the everyday probe texts with no language and voice, six languages and two voices, and what it renders
must hold no command and no link.  It runs only when the template renders without the model's dictionaries and takes
any text; one that needs its own format is checked on its source alone.  What it renders is only spoken, never part of
the conversation or a tool call, and whoever loads the model hears it when testing, so a finding in it (either half) is
only logged, at INFO, with the template's sha256, which `--chat-template-trust` takes to silence it; the template stays in
use.  A refusal names the sha256 of each template with a finding, and points to `--chat-template-file` only when the chat
template has one.

- Code: rdna-boosts (MIT): the changes it made when it took the scan in, and the fix for #478.
- Reference: A. Fogel, O. Hofman, E. Cohen, R. Vainshtein, "Inference-Time Backdoors via Chat Templates: From LLM Supply
  Chains to Agentic System Compromise", arXiv:2602.04653, 2026 (commands injected through a model's chat template).

## G2 special tokens in tool results stay text

A tool result or the arguments of a tool call is data from outside (a file, a web page, a database row).  A special-token
string in it (`<|im_end|>`, `</tool_call>`, `<think>`, ...) stays that text: as a token it would end the tool result and
forge a turn, a tool call or a tool result of its own.  In an assistant's own text the turn boundaries stay text as well.
The model reads the same characters, and a request without such strings is tokenized exactly as before.
`FRANK_SERVER_TOOL_TEXT` (on); `FRANK_SERVER_TOOL_TEXT_CENSUS=1` logs one line per request.  Type: guard.

- Code: llama.cpp (MIT): the input-segment marks of `common` it builds on.

## G3 Windows memory

Windows only (not checked on Windows from version `2026121517` on).  The free VRAM llama.cpp sees also asks WDDM, which counts every process's memory (RB's query in
`wddm-mem.cu`; `GGML_CUDA_WDDM_FREE`, on): HIP's own figure counts only this process, and past the real limit WDDM moves
memory to shared GPU memory instead of failing.  The available RAM is read as Linux's `MemAvailable` is.  A mapped model
file's pages are dropped from the working set once they are copied to the device.  Type: memory.

## G4 several GPUs

rdna-boosts' code for a model split over several GPUs (`-sm tensor`): the all-reduce (`allreduce-hip.cu`; small tensors
through an internal pipeline, large ones through a copy-engine chain, RCCL brought up only where the copy engine cannot be
set up; `GGML_CUDA_ALLREDUCE`), the meta backend's split plans, by which a split cache's state is copied one device piece at a
time, and the coarser KV-length pad of prompt batches with several GPUs (`LLAMA_KV_N_PAD_PREFILL`, 8192).  Its switches are
rdna-boosts': [SWITCHES-RB.md](SWITCHES-RB.md#multi-gpu).  Speed with several GPUs is not measured here.  Type: speed.

- Code: rdna-boosts (MIT).

## G5 the server's scheduling

rdna-boosts' scheduling of llama-server's slots on a unified KV cache: the slots with prompt tokens share a step's batch
max-min fair instead of the lowest slot filling it first (`LLAMA_SERVER_PREFILL_FAIR`; a request official llama.cpp's
preemption paused gets its share, so it resumes); a request is admitted only when the cells of the running ones, its prompt
and a reserve for each reply fit, and a reply that no longer fits ends with a length stop (`LLAMA_SERVER_KV_ADMIT`,
`LLAMA_SERVER_KV_FULL_STOP`): those two run only with `--no-kv-unified-preempt`, since official llama.cpp's preemption
(`--kv-unified-preempt`, on by default) handles a full cache by pausing the newest request and recomputing it later
([SWITCHES-RB.md](SWITCHES-RB.md#server)).  Type: speed, guard.

- Code: rdna-boosts (MIT).

## G6 the KV window

rdna-boosts' KV window: a growable VMM region that maps memory only for the cells reached, and its windowed form, in which
the newest cells stay in VRAM and the older ones spill to pinned host RAM, read through a small GPU ring one attention
layer ahead (`LLAMA_KV_REGION`, `--kv-window`, `LLAMA_KV_STAGE`, `LLAMA_KV_SPILL_RAM_PCT`); the host-to-device bandwidth
it measures to cost the spill, and `--fit`'s estimate of the prefill staging.  Its switches are rdna-boosts':
[SWITCHES-RB.md](SWITCHES-RB.md#kv-cache).  Type: memory.

- Code: rdna-boosts (MIT).  Since v2 its windowed-KV notice also prints the note it is passed when a RAM budget widened the window.

## Thanks

To stew675 and the rdna-boosts contributors; to Deadcode and the radiance contributors; to the llama.cpp / ggml community;
to z-lab for the DFlash2 draft models; and to the authors of the papers above.

## Change log

Moved to [HISTORY.md](HISTORY.md).
