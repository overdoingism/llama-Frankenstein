# History

Every update of this repository, newest first.  The short table is in the [README](README.md#history).  Written with
Claude (AI).

## 2026-12-26: Official llama.cpp 830f776cd; J1 v23, J3 v26, J6 v24, FW1 v10

Version `2026122600`.  Twenty patch files, all with new names: J1 v23, J2 v24.1, J3 v26, J4 v4, J5 v8, J6 v24, J7 v8.1, FW1 v10, the six C patches v1, G1 v2, G2 v1, G3 v2,
G4 v1.1, G5 v1, G6 v2.1 (a decimal: adapted to the new base).  frankenstein-wmma is pinned at `11955d3` and gives a fifth code object, `frank_v2_geglu.co`;
the other four are the same.  The assembly kernels are the same machine code.  The tree checks in [BUILD.md](BUILD.md#checkpoints) are new.

- **The base** follows official llama.cpp from `6a72ead81` to `830f776cd` (2026-12-24, 147 commits).  Where official llama.cpp and these patches do the same:
  - a GLU computed in its gate's memory (#34944) is official llama.cpp's now, and J2's own with its switch `FRANK_GLU_INPLACE` is gone.  Measured against
    each other: the same GLUs in place, the same compute buffer (142.8 MiB less than without, with the README's command), the same output, speed within 0.4 %;
  - its Gated DeltaNet fusions, one of which now also takes prompt batches (#34386), were measured against ours again: 3.0-3.3 % more time per decode step and
    2.4-3.1 % slower prefill, so ours stay.
- **Faster in the base**: FP8 (E4M3) weights take 7-32 % less time in matmuls of 1-8 tokens; NVFP4 weights between 8 % less and 2 % more, less in most sizes (#33149, #35594;
  single matmuls).
- **J2 v24.1: Q5_K weights at 9-16 tokens** keep the load of their scales that official llama.cpp had before #35431.  On RDNA4 the new one takes 8.7 % more time
  for that kernel: 1.0 % of a batch where two slots verify drafts together with a UD-Q4_K_XL model, which has some Q5_K weights.  The same output.
- **J2 v24.1, a fix**: the fusion of beta's sigmoid into the Gated DeltaNet kernel leaves BF16 q / k / v to official llama.cpp; it stopped the program there.  No model
  makes such activations yet, official llama.cpp's new tests (#34787) do.
- Also from the base: `--kv-offload-dir` (KV of sparse-attention layers in files) next to G6's `--kv-window`; hints about tools in the prompt when a request
  limits them (`--prompt-hints`, on by default); the user configuration moves from `~/.config/llama.cpp` to `~/.config/llama` at the first start.
- Checked on two R9700s against the version on `6a72ead81`: the logits and the KV state of batches of 1-16 tokens and prefills are the same bit for bit (Qwen3.8-27B
  UD-Q4_K_XL and UD-Q5_K_M with `q8_0r`, Gemma 4 12B with `f16` and `q8_0`), and so are the texts of the 22-request smoke, the standard benchmark and 48K-token Chinese and
  English prompts; time per batch of 1-12 tokens within 0.25 %, prefill within 0.8 %.  All switches off gives the text of the rdna-boosts code alone;
  4-slot reliability, several sequences and two overlapping requests as before.  Official llama.cpp's `test-llama-archs` (606 tests) and `test-server-component`
  pass, `test-backend-ops` (29,204) shows only the known failures.

What is new in the groups, measured on the `6a72ead81` base:

- **J1 v23: Gemma 4's V norm** runs with the kernel behind it instead of as a launch of its own: in the Q / K pair with an `f16` / `f32` cache, with the
  V rotation in a quantized cache (`FRANK_KVW_VNORM`, on).  J6 moves that norm to between the Q and the K chain, where the pair takes it.
- **J1 v23: the Q / K pair** now also forms for models whose Q has a norm of its own (Gemma 3 / 4, Qwen3 dense) with an `f16` / `f32` cache; the roped Q lies
  over its own projection there, which the match had refused.
- **J3 v26: a post norm with what follows it.**  Models with post norms (Gemma 2 / 3 / 4) ran five small kernels a layer between their matmuls at 1-8 tokens:
  norm and residual, norm, norm and residual, the layer scalar (Gemma 4), norm.  They are two now, and in prefill the same launch takes the channel maxima
  of the K1 matmul behind it (`FRANK_POST_NORM`, on; its call is in J6 v24).  Gemma 4 12B, prefill time at 2K / 8K: -1.3 / -1.3 % with an `f16` cache, -1.6 / -1.3 % with `q8_0`.
- **J3 v26: a GLU straight to Q8_1.**  At 1-8 tokens a GLU that only the down projection reads writes that matmul's Q8_1 rows, by one kernel instead of two, and no F32 output
  (`FRANK_GLU_Q8`, on; J6 v24 finds the reader).  Qwen3.8-27B with the README's settings and the DFlash2 draft: 0.8 / 0.5 % less time per step after 8K / 32K prompts (mean of two
  cards, one in each order);
  batches of 1-8 tokens 0.4-0.7 % less, with Gemma 4 12B 0.4-1.1 %.
- **FW1 v10: a GeGLU FFN as one GEMM** in prefill, as a SwiGLU FFN already was: gate and up matmuls and the GLU in one launch (`FRANK_KQ_BLAS_EXT_GLU`, on).
  Every K1 and M4 weight type; Gemma 4 12B UD-Q4_K_XL, prefill time: -3.7 / -2.9 % at 2K / 8K with an `f16` cache, -3.2 / -2.1 % with `q8_0`.
- Outputs are the same bit for bit: Gemma 4 12B with `f16`, `f32`, `q8_0` and `q8_0r` caches in batches of 1-16 tokens and prefills (J3 v26 and FW1 v10: `f16` and `q8_0`), Qwen3.8-27B
  with the README's settings; `test-llama-archs` gives the same table.
- The J1 change and J3's post norms at 1-8 tokens, Gemma 4 12B UD-Q4_K_XL at 4K, one R9700 per cache type; first J1, then J3 on top of it:

  | cache | | step of 1 token | 4 tokens | 6 tokens | prefill 8K |
  |---|---|---|---|---|---|
  | `f16` | J1 v23 | -2.2 % | -2.0 % | -1.7 % | 0.0 % |
  | | J3 v26 | -3.4 % | -3.3 % | -3.1 % | 0.0 % |
  | `q8_0` | J1 v23 | -0.6 % | -0.6 % | -0.3 % | -0.5 % |
  | | J3 v26 | -3.5 % | -3.1 % | -2.7 % | -0.2 % |

  Qwen3.8-27B uses none of these but the GLU.

## 2026-12-24: J1 v22, J3 v24, FW1 v9, G1 v2

Version `2026122422`.  The pinned ROCm is 10.2.0 now, and the kernels its compiler makes slower keep their speed.  Twenty patch files:
J1 v22, J3 v24, FW1 v9 and G1 v2 change; in the others only context lines move.  New next to them, and optional:
[`kernel-asm/`](kernel-asm/README.md), 40 kernels as assembly.  frankenstein-wmma is pinned at `14a923f` and gives a fourth code
object, `frank_bf16_glu_f32.co`; the instructions of the other three are the same.  The tree checks in
[BUILD.md](BUILD.md#checkpoints) are new.

Measured on two R9700s, one at 240 W and one at 210 W; every comparison is on one card.  27B is Qwen3.8-27B UD-Q4_K_XL.

**ROCm 10.2.0** instead of 10.0.0, compiler and libraries.

- With the README's command (27B, `q8_0r` cache, DFlash2 draft) nothing changes: the same tokens, at 48K the same log-probabilities bit for
  bit; 39.42 / 48.13 ms a step at 8K / 110K with 10.0.0, 39.45 / 48.10 with 10.2.0; prefill of 32768 tokens within 0.2 %, for UD-Q5_K_M and
  MXFP4 too.
- Elsewhere the new compiler, and in one case the runtime, made some steps slower.  Time against the same code built with 10.0.0:

  | what | before | now | by |
  |---|---|---|---|
  | 27B, prefill, `f16` cache | +7 % | within 1 % | assembly (J1) |
  | 27B, prefill, `iq4_nl` / `q5_1` / `q4_0` cache | +4.7 / +2.6 / +1.0 % | -1.4 / -1.7 / +0.1 % | the caches read in words instead of bytes; two `q4_0` kernels as assembly (J1) |
  | 27B, prefill, `bf16` cache | +1.8 % | 0.0 % | assembly (J1) |
  | Mistral-7B, `f16` cache, steps of 4 / 12 tokens | +7 / +12 % | within 2 % | our own split of the KV cache over blocks (J1) |
  | `BF16` weights, steps of 6 / 8 tokens | +3.5 / +2.0 % | +0.6 / -0.7 % | `mmvf.cu` compiled without LTO on the device side (J3) |
  | `IQ4_NL` weights, one-token steps with a drafter | +5.6 % | -0.2 % | mmvk loads its rows first (J3) |
  | `IQ3_S` weights, 12-token batches | +7.0 % | -0.2 % | assembly (J3) |

  The weight types were measured on Mistral-7B with every matrix in the type.  Each compiled kernel is still there: `FRANK_FA_ASM=0`,
  `FRANK_MMQ_ASM=0`.  How: [STRUCTURE.md](STRUCTURE.md#j1-attention).
- Still slower than with 10.0.0: `BF16` weights in steps of 12 tokens (1 %), starting the server (0.5-1.2 s), and the attention kernel alone with a
  `q4_0` cache, 256-dim heads and whole 2048-token batches (2-10 %; a 27B model 0.1 %).  10.0.0 still works.
- The Windows notes, the workflow and `packaging/windows/` name 10.2.0 too: **not tested**, nothing is built or run on Windows any more.

**Faster**, whatever the ROCm:

- J3: draft verification with one active slot, about 1.5 % a step (27B, DFlash2 draft of 5 tokens, 8K: 38.0 -> 37.5 ms), bit-identical.  Since
  `2026122119` the check that keeps other kernels from folding work into a matmul official llama.cpp's few-row MMQ will run also declined the 3 to 8
  token batches that J3's mmvk runs first; it now asks mmvk first.  Two slots verifying at once (12 tokens a batch) are not affected.
- J3: an MTP draft (`--spec-type draft-mtp`, a model's own MTP layer) scores its output layer from the int2 copy the DFlash2 draft already used
  (`FRANK_HEAD_INT2`).  An MTP draft reads that layer once a token, so drafting takes 1.6 ms a token instead of 2.4.  Same drafts, same output, 0.4 GiB
  more VRAM.  27B, `q8_0r` cache, no DFlash2 draft, tokens/s against llama.cpp's default cap of 3 without it, one request, on two cards:

  | `--spec-draft-n-max` | tool calls | Chinese prose | code | maths |
  |---|---|---|---|---|
  | 3 | +7 / +7 % | +7 / +7 % | +7 / +7 % | +7 / +7 % |
  | 4 | +15 / +14 % | +16 / +15 % | +16 / +15 % | +22 / +22 % |
  | 5 | +15 / +14 % | +22 / +21 % | +15 / +14 % | +32 / +32 % |
  | 6 | +15 / +14 % | +18 / +17 % | +14 / +13 % | +30 / +30 % |
  | 7 | +8 / +7 % | +15 / +13 % | +7 / +5 % | +27 / +25 % |

  Two requests at once gain 4-8 %.  Without the int2 copy a cap of 5 gains 4-20 %.  The DFlash2 draft (5 tokens) gains 6, 27-29, 56-59 and 71-74 % on the four,
  and 24-26 % with two requests: slower than a cap of 5 on the tool calls, faster on the rest.
- J1: 256-dim heads with a `q8_0` or `f16` cache and drafts: the decode / verify band starts at 2048 KV cells instead of about 10000
  (`FRANK_FA_BAND_H256_SPEC`).  27B, prompts of 3000 / 7000 tokens, ms a step: `q8_0` 40.4 -> 39.4 / 42.7 -> 40.0, `f16` 40.3 -> 39.6 / 42.2 -> 40.2.  Other
  sums than before (mean KLD against the tile kernel 0.0002-0.0003 English, 0.0020-0.0021 Chinese, like official llama.cpp's kernels against it); the
  same bits at every width 1 to 8.  A `q8_0r` cache is not affected.
- J1: prefill of 256-dim heads with an `f16` cache, llama.cpp's default: a prompt of 32768 tokens 16.67 -> 16.17 s (27B), bit-identical.  One kernel is
  compiled without RDNA4's true 16-bit registers.
- J1: short pieces of prompt where F8 does not run (an `f16` cache, or fewer than 32 tokens), by the split of the KV cache named above
  (`FRANK_FA_SPLIT`).  27B, `f16` cache, 32768 tokens already in it: 24 / 64 / 256 new tokens 66.9 -> 62.1 / 101.3 -> 89.3 / 277.5 -> 265.1 ms.  Batches
  of up to 8 tokens give the same bits as before; the larger ones other sums (mean KLD against full-precision attention 0.0022 Chinese and 0.0004
  English, 0.0021 and 0.0005 before).
- FW1 v9: a SwiGLU FFN with BF16 weights as one GEMM in prefill (`FRANK_BF16_GLU`), bit-identical.  Mistral-7B in BF16, 8192 tokens: 4682 -> 4882
  tokens/s.

**The model scan** (G1 v2, [STRUCTURE.md](STRUCTURE.md#g1-the-model-scan)):

- A link (an http or https URL whose host looks like one) in a template is a finding now: in its own text, in its source outside the Jinja comments, and
  in what it renders around the probe conversations.  It refuses a template that came with the model file and logs one you supplied; a link to a script
  or a program is refused either way, as before.
- A text-to-speech template is rendered too (a few texts, six languages, two voices).  A finding in it is only logged, at INFO with its sha256: what it
  renders is only spoken, and whoever loads the model hears it when testing.
- A refusal names the sha256 of each template with a finding.  Every template in official llama.cpp's `models/templates` and those of the models we tried
  (Qwen3.x, gpt-oss, phi-4, Mistral, LFM3-Audio and others) pass.

## 2026-12-22: C0008, IQ3_S weights decoded once per batch, low-GQA attention in the band

Version `2026122216`.  Twenty patch files: C0008 is new; J1 v15, J2 v24, J3 v19, J6 v21 and G6 v2 change; the others are the
same (some of them with other line numbers).  The tree checks in [BUILD.md](BUILD.md#checkpoints) are new.

- **C0008** (new, [STRUCTURE.md](STRUCTURE.md#c0001-c0002-c0004-c0006-c0007-and-c0008-defaults-and-three-checks)):
  official llama.cpp fuses a chain of ADD (or MUL) nodes into one kernel that reads every operand and writes the last
  node's output.  When an operand's memory partly overlaps that output, the kernel reads what it is writing; such a chain
  is now left unfused.  A chain whose first input is the output itself (in place) stays fused, since each element is read
  before it is written.  The race was found and fixed in rdna-boosts r579; its fix also leaves the in-place chain unfused.
- **J1 v15**: models with 128-dim heads, 1-4 or 8 query heads per KV head and an f16 KV cache (Mistral-7B, phi-4,
  Llama-3-8B, Qwen3-32B and the like) verify drafts in the decode / verify band while llama-server does speculative
  decoding, for verify batches of at least 6 tokens (4 from 12288 tokens of context) once the cache holds 4096 tokens
  (`FRANK_FA_BAND_LOWGQA`, [SWITCHES.md](SWITCHES.md)).  The tile kernel they stayed on, so that decode and verify share one
  kernel, takes longer with every row of a verify batch; the band's one block does not, but it is slower for one to three
  rows and below 4096 tokens, so those keep the tile kernel (a token's result can now depend on how many draft tokens were
  verified with it).  On gfx1201, f16 KV, `llama-bench` with 8 tokens a step: 1.04-1.07 times the tile kernel's speed at
  4096 tokens of context, 1.20-1.31 times at 16384, Mistral-7B 1.40 and phi-4 1.55 times at 32768.  In llama-server with
  n-gram drafts (chat, copying and code edits, 1K-16K tokens): never slower than the tile kernel, and where drafts hit
  most steps 1-6 % faster for Mistral-7B and 3-11 % for phi-4.  Other sums than the tile
  kernel's, within the noise of the prefill's summation order (Mistral-7B, KL divergence against the tile kernel); the
  widths 1-8 still give the same bits.
- **J3 v19**: J3 passes the speculative-decoding call on to J1's band.  And on RDNA4 the k-split matvec decodes each
  IQ3_S weight block once (the grid in LDS) for every token of the batch and for the fused gate matrix, from rdna-boosts r583
  ([issue #596](https://github.com/stew675/llama-cpp-rdna-boosts/issues/596)).  The dot products are those of
  `vec_dot_iq3_s_q8_1` in the same order: the output is the same bit for bit.  It helps models with IQ3_S weights; the
  Q4_K_XL model these pages measure has one such tensor.
- **J6 v21**: `FRANK_SHARE_COMPUTE_BUFFERS=1` no longer shares the compute buffers while the GPU-resident loop runs (the
  draft's and the target's graphs overwrote each other there; see [SWITCHES.md](SWITCHES.md)); new A / B switch
  `FRANK_GDN_OFFICIAL_FUSE` (off).
- **J1 (v14 in v15), J2 v24, G6 v2, J6 (v20 in v21)**: what they do does not change.  J1 and J2 no longer call functions official llama.cpp
  marks deprecated (J2's prompt-tail measurement builds its batch with `llama_batch_ext` / `llama_process`); G6's notice of
  a windowed KV cache now prints the note it was always passed when a RAM budget widened the window; J6's mapped buffer
  type and its entry points reached by proc address moved from `ggml-cuda.cu` into `ggml-cuda-mapped-buft.inc` and
  `ggml-cuda-own-procs.inc`, unchanged.  The build prints no compiler warnings from these patches any more (it printed six).
- Checked: the 22-request smoke test gives the same output as before, bit for bit; `test-backend-ops` passes the new
  IQ3_S cases (widths 1-8 and a bias case); `test-llama-archs` passes all 456 cases.

## 2026-12-22: The two reduction-order switches

[SWITCHES-RB.md](SWITCHES-RB.md): the row of `GGML_CUDA_RMS_NORM_VEC` still had rdna-boosts' own words (a prefill gain and
approximate fused norms); it now says what this code does (the fused norms follow the switch and give the same bits as
the unfused norm, one fusion stands down) and what it measured on 2026-12-21.  New row: the compile definition
`GGML_HIP_WARP_REDUCE_UPSTREAM` (official llama.cpp's warp sum order), which no document named.  Both stay off by
default.  No patch or build step changed; the version stays `2026122119`.

## 2026-12-21: Timestamps in main

The timestamps of `0c52fb8fe1d9`, `30d68f40145f`, `d0a804a43920` and `82a8a645fa59` moved from the branch `stamps` into
the folder [`stamps/`](stamps/) of `main`, and the branch is gone; from now on the folder of a stamped commit comes in the
commit right after it ([README](README.md#timestamp)).  The OpenTimestamps proofs of `d0a804a43920` and `82a8a645fa59`
now carry their Bitcoin attestations.  No patch or build step changed; the version stays `2026122119`.  The README's History table has one row
for the updates of 2026-12-15 and 2026-12-16 (was three).

## 2026-12-21: Official llama.cpp 6a72ead81, RB inside the groups

Version `2026122119`.  Nineteen patch files; RB's file is gone, its license and notice are in
[`third_party/rdna-boosts/`](third_party/rdna-boosts).

- **The base** follows official llama.cpp from `4f0f9685e` to `6a72ead81` (2026-12-20, 223 commits).  Where official
  llama.cpp now does what these patches do, the two were measured against each other and the faster one kept, official
  llama.cpp's when they measured even:
  - the Qwen3.x attention output gate without its copy (#35118): even, official's graph now;
  - official llama.cpp's flash-attention kernels (with #32741's RDNA4 tuning): prefill 2.4-7.6 % slower than ours, so ours
    stay;
  - a full unified KV cache: official llama.cpp's preemption (#33562, `--kv-unified-preempt`, on by default) pauses the
    newest request and recomputes it later, about 5 % faster than rdna-boosts' KV admission and full stop in a load that
    fills the cache; those two now run only with `--no-kv-unified-preempt` ([SWITCHES-RB.md](SWITCHES-RB.md)), and the
    fair share of the prompt window gives a paused request its share, so it resumes.  The output of such a load changes
    (the requests that run together change); a cache that does not fill is not affected.
- **RB inside the groups.**  RB is no longer a patch of its own: each part of the rdna-boosts code is in the patch of the
  group it belongs to (the attention kernels in J1, the prefill kernels in J2, the matvec kernels in J3, and so on; the
  multi-GPU code in G4, the server's scheduling in G5 and the KV window in G6, new).  Before that, more of it went back to
  official llama.cpp:
  - the multi-GPU code for other models and architectures, the scheduler's input copies and its per-copy events; the
    all-reduce's `auto` is the copy-engine chain, RCCL only where the copy engine cannot be set up;
  - the 9-16 row MMQ choice (official llama.cpp's few-row kernels; where two slots verify together the values change);
  - the MTP drafter's adaptive depth, alignment and draft KV window; the prefill duty (with C0003, removed), `-ib`,
    `-of`, the router preset's environment and `--lazy-mode mlock`;
  - the check that K and V have one cache type (official llama.cpp's own check for MLA models stays, and J1 refuses a
    pair with only one of them `q8_0r`); the shutdown of deferred requests (#33404);
  - code that only printed or timed, and the rdna-boosts flash-attention kernels' branches for other GPUs.  The
    flash-attention kernels kept are in files of their own (`fattn-own-*`), the official ones are official again but for
    four hook lines, and the build option `FRANK_FA_TYPES` lists the cache types they get instances for.
  Kept: the host rows of the target's layer inputs a DFlash draft reads are reserved only when that path is taken (in
  this build official llama.cpp's way reserved 200 MiB more pinned host memory up front).
- **Fixes**: a fused-op probe graph is no larger than the context's ubatch, so a MoE model whose experts only the MoE cache
  serves (official llama.cpp's limit: 32 tokens a ubatch) no longer fails at load; the meta backend's split plan is called directly, so the other backends' interface tables are
  official again.
- **The groups**: J1 v13, J2 v23, J3 v17, J4 v4, J5 v8, J6 v19, J7 v8 (each with its rdna-boosts part); FW1 v8.1 (with
  `FRANK_KQ_BLAS_EXT_FRAG=1` several gfx1201 GPUs each load its kernels); C0001, C0002, C0004 v1 as before; C0006 (the
  fusion-window range check also checks a leaf in the compute buffer) and C0007 (official llama.cpp's convert scratch
  off by default) new; C0003 removed; G1, G2 v1 as before, G3 v2 (rdna-boosts' WDDM free memory), G4, G5, G6 v1 new.
- Checked on two R9700s with Qwen3.8-27B UD-Q4_K_XL at each step against the main line before it: the 22-request smoke
  gives the same tokens (but where the MMQ few-row choice changed), all switches off gives the same tokens as the
  rdna-boosts code alone, decode purity with and without the draft, several sequences, two overlapping requests,
  48K-token Chinese / English greedy generation, 4-slot reliability; official llama.cpp's `test-llama-archs` (456 tests)
  and `test-server-component` pass, `test-backend-ops` shows only the known failures.  [Performance](README.md#performance)
  was not measured again.

## 2026-12-16: Official llama.cpp 4f0f9685e, RB smaller

Version `2026121621`.  Sixteen patch files; T0139J2 is merged into J2 and its file is gone.

- **The base** follows official llama.cpp from `4a32c88fe` to `4f0f9685e` (2026-12-15, 89 commits).  RB follows official
  llama.cpp's moves of its CUDA headers and matmul code (#34725, #34513); where official llama.cpp and RB did the same
  thing, RB keeps its own for now and the two are to be measured against each other: the tile kernel reading `q4_0` /
  `q8_0` K / V (#31234), the RMS norm times weight writing Q8_1 rows (#34122), the BF16 RoPE fusions (#33356).
- **RB v6** gives back to official llama.cpp what these builds do not use, so that less of it is ours to carry:
  - code written only for other GPUs (RDNA2 / RDNA3 / gfx11 / CDNA / GCN branches, NVIDIA / MUSA), for MoE models (the
    routed experts' matvec and its launcher, the shared-expert parameters of the dense kernels), and for other model
    families (DeepSeek-V4's hyper-connections, gemma4's norm fusions, Qwen4's experimental layers);
  - the switches that only printed, timed or traced, or that no code read any more (they leave
    [SWITCHES-RB.md](SWITCHES-RB.md));
  - the loader of per-architecture variant libraries and its architecture probe (our builds make one library for
    gfx1201), the chunk count of the activation quantizer (always 1) and an unused SwiGLU kernel;
  - the dense matvec dispatch of RB runs on RDNA4 only, other GPUs take official llama.cpp's;
  - the fusion that had a gated activation (GLU) write the next verify-batch matvec's Q8_1 input
    (`GGML_CUDA_FUSE_GLU_Q8_1`), with J3's own kernel for it: measured even on Qwen3.8-27B UD-Q4_K_XL, Uncensored
    Q5_K_M and MXFP4, with and without a draft model.
  The same tokens as version `2026121521` on Qwen3.8-27B.
- **The groups**: J1 v8.1, J2 v20 (T0139J2 merged in: one hipBLASLt handle per GPU, the fp8 GEMM's shape cache keyed by
  the GPU), J3 v11 (the GLU entry of its small kernels removed with RB's fusion), J4 v3, J5 v6, J6 v15.2 (official
  llama.cpp's current `fusion.cu` with J6's changes on it), J7 v6 (debug switches removed); FW1 v7 (T0139J2's handle and
  shape-key change in the lines FW1 adds); C0001-C0004, G1, G2, G3 v1 unchanged.
- Checked on two R9700s with Qwen3.8-27B UD-Q4_K_XL against version `2026121521`: the smoke requests, all switches off
  against official llama.cpp with RB alone, decode purity with and without the draft, several sequences, two overlapping
  requests, 48K-token Chinese / English greedy generation (the same tokens and log-probabilities), 4-slot reliability, and
  Qwen3.6-35B-A3B as a MoE smoke test; decode per step within 0.5 % of `2026121521`.  [Performance](README.md#performance)
  was not measured again.

## 2026-12-15: T0139J2: K1 and M4 on several GPUs

Version `2026121521`.  One new patch file, `patches/T0139J2-4a3-multi-gpu.patch`, applied after G3; the other sixteen are
unchanged.

- With two gfx1201 GPUs visible the model is split across both, and K1's fp8 GEMM stopped the server on the second one
  (`invalid device ordinal`): K1 and M4 kept a single hipBLASLt handle, made on the first GPU.  Each GPU now has its own
  handle, and the fp8 GEMM's shape cache is keyed by the GPU.
- Checked on two R9700s: the server loads, K1 warms up on both and answers.  On one GPU the tokens, log-probabilities and
  top-3 are the same as before.  Against one GPU, two give different tokens where the top two are nearly tied: with
  more than one GPU RB pads the prefill's KV length (`LLAMA_KV_N_PAD_PREFILL`, 8192); with it at 0 two GPUs gave the
  same tokens and log-probabilities as one.
- The README's known issue for two GPUs is replaced by these notes.  T0139J2 will be merged into J2 at the next J2.

## 2026-12-15: Official llama.cpp as the base, dense models only

Version `2026121517`.  Every patch file is new.

- **The base is official llama.cpp** `4a32c88fe` instead of an rdna-boosts release.  The rdna-boosts code the groups
  build on is RB (then `patches/rb/`): release r453 for dense models on RDNA4, as one patch, with rdna-boosts'
  license, a notice, and a header in every hand-written file it adds or changes; it includes rdna-boosts r457's fix for
  its issue #418.  Nothing else is fetched ([BUILD.md](BUILD.md)).
- **Dense models only.**  X2 (the MoE experts' prefill) and C0005 (Qwen4 with several sequences) are removed, and
  Qwen4-35B-A3B leaves [Performance](README.md#performance).  For MoE models use rdna-boosts itself, which took X2 in.
  Left out of RB as well: what rdna-boosts wrote only for MoE models, Qwen4's experimental layers, RDNA2 / RDNA3, the
  experimental tensor split, the staging of host weights, the MMB kernels, and two chunked Gated DeltaNet kernels ported
  from libr4d.
- **The groups**: J1 v8, J2 v19 (its parts a and b in one file), J3 v10, J4 v3, J5 v6, J6 v15, J7 v5; FW1 v6 and
  C0001-C0004 v1 as before; G1, G2 and G3 v1 new.  What the groups took in since `2026120721`
  ([STRUCTURE.md](STRUCTURE.md)):
  - Our earlier pull requests to rdna-boosts, which it had taken in, now in the groups: the band skips fully masked KV
    groups and takes 128-dim heads above a work threshold, the KV-group bitmap is built once per graph, a hybrid model's
    derived mask is reused (J1); TQ1_0 / TQ2_0 on the GPU, the GLU in place (J2); the k-split verify tail by halving,
    the Gated DeltaNet convolution store in one kernel, its output norm in the SiLU gate, rollback fixes for recurrent
    cells that move (J3); an exact top-k fast path, a backend sampler reserved once (J4); the target's speculative
    checkpoint on the device, the layer inputs a DFlash draft reads copied early, the prompt tail for a sliding-window
    draft (J5); a large host input copied before its split runs (J6); huge pages for the prompt cache (J7); special-token
    strings in tool data kept as text (G2); Windows memory (G3); and the model scan (G1) as rdna-boosts took it in.
  - Our own code in place of RB's kernels, with the same bits: the KV store fusion (J1), the Gated DeltaNet prefill
    dispatch and convolution (J2), the small fused kernels and the Q8_1 activation cache (J3); RB's code stays as the
    `0` arm of `FRANK_OWN_KVW`, `FRANK_OWN_GDN`, `FRANK_OWN_FUSE`.
  - Fusions go through official llama.cpp's `fusion.cu` (J6).  Mmvk takes Q8_0 weights too (J3).
  - The Q8_1 correction sums of the fused kernels as official llama.cpp's #31247 writes them (J3 and RB): it changes the
    output of the batches MMQ takes ([lossy parts](STRUCTURE.md#lossy-parts)).
- **Windows**: from this version on nothing is built or checked on Windows (the Windows test machine's card has moved to
  the Linux one); the Windows notes, the workflow and the package files come from earlier versions.
- **Switches**: the 24 that kept the names they had while rdna-boosts carried them are `FRANK_*` names now, and an old
  name set only warns; RB's own switches are listed too ([SWITCHES-RB.md](SWITCHES-RB.md)).
- **Checked** (Qwen3.8-27B UD-Q4_K_XL unless named): the big retest of 2026-12-14 on this line (the tree before the
  rename of the switches, which is checked separately below).  Two slots, 16 mixed requests: no error; every group off
  gives the same text as official llama.cpp with RB alone (three ERP-style conversations); 4 slots, 16 requests, in turn
  and at once: no error, no loop, valid tool-call JSON, the same text when run again; two
  prompts in one batch part from one-at-a-time only at near ties; 48K-token Chinese and English greedy decoding against
  the previous line: the first different token at a near tie.  Against the previous line on the same card: prefill
  +1.1 to +2.2 % (ERP 16 / ERP 26 / 32K), decode time per step -0.5 % (8K) and -0.1 % (110K).  The rename of the
  switches: the builds before and after it give the same 48 greedy tokens, log-probs and top-3 on an ERP-style
  request, and each old name set logs its warning.  Performance measured again on 2026-12-15 ([README](README.md#performance)): Qwen3.8-27B
  UD-Q5_K_M prefill 3028 / 2871 t/s and decode 69.9 / 61.6 t/s at 8K / 32K, MXFP4 3274 / 3080 and 87.9 / 75.6.

## 2026-12-07: J2 v17.4 (part a)

Version `2026120721`.  J2 v17.4 (part a); the other files as in `2026120715`.

- J2 v17.4 (part a), two safety fixes in the Gated DeltaNet convolution's prefill form, with the same bits:
  - The kernel no longer declares the convolution state `__restrict__`.  A snapshot of the convolution window may be
    written to the state row itself, so the compiler must not move the state's reads after those writes; rdna-boosts'
    direct kernel leaves it out for the same reason.  Today's compiler kept the order, so nothing changed in the output.
  - The record that tells the Gated DeltaNet where to read the normalized q / k was cleared whole before each entry; now
    only the entries of the same stream are dropped.  Two contexts or GPUs in one process, on different streams, could
    otherwise drop each other's entry, and the Gated DeltaNet would read q / k from where the prefill form does not write
    them.  One context on one GPU, as in the measurements here, never met this.
- Checked: top-5 log-probs of 4 prompts x 48 greedy tokens on Qwen3.8-27B and Qwen4-35B-A3B the same as v17.3; on
  Qwen3.8-27B UD-Q4_K_XL the 22 server requests give the same text as before.

## 2026-12-07: J2 v17.3 (part a), C0005

Version `2026120715`.  J2 v17.3 (part a) and C0005 v1, new; the other files as in `2026120704`.

- J2 v17.3 (part a): the Gated DeltaNet convolution's prefill form (the normalized q / k written over its own output) reads
  x with its row stride, as rdna-boosts' direct kernel does, so a row view of a wider projection takes it too: the merged
  qkv + z projection of Qwen4-35B-A3B, whose prefill gains 1.2 % at 8K and 1.1 % at 32K.  The same bits: top-5 log-probs
  of 4 prompts x 48 greedy tokens on Qwen3.8-27B and on Qwen4-35B-A3B, against v17.2 and against the form turned off.
- C0005, new: rdna-boosts' derived visibility keys for Qwen4's sparse attention hold one visibility per KV stream, built
  for the stream's first sequence; with `--kv-unified` every sequence shares the one stream, so when a batch holds tokens of
  several sequences (a verification with the MTP draft, a prompt next to another slot's decode) a token reads another
  sequence's cells, and requests served together answer each other's prompts (stock r424 and r440 alike; reported as
  [stew675/llama-cpp-rdna-boosts#445](https://github.com/stew675/llama-cpp-rdna-boosts/issues/445)).  C0005 keeps the kq
  mask in a context with a unified cache and more than one sequence, the top-k taking it unstriped so that one device copy
  serves every layer: about 0.55 GiB more VRAM at `-c 98304` with 4 slots, where rdna-boosts' `GGML_QSA_DERIVED_VIS=0`
  costs 4.5 GiB.  `FRANK_ALL=0` does not turn it off (STRUCTURE.md described it until version `2026121517`, when it left with the other MoE parts).
- Checked: on Qwen3.8-27B UD-Q4_K_XL the 22 server requests give the same text as before.  On Qwen4-35B-A3B with 4 slots,
  `--kv-unified` and the MTP draft, no request read another's content over 6 rounds of a 16-job mix and 8 rounds of a
  public-text check (stock r440: 8 of 8 rounds), and one request at a time gives the same text as without C0005.

## 2026-12-07: rdna-boosts r440, X2 for MoE models, C0001-C0004

Version `2026120704`.  On rdna-boosts `v18-81a22ceb7-r440` (the same llama.cpp `81a22ceb7` as r415): J1 v6.1, J2 v17.2 (part a)
and v17 (part b), J3 v7.3, J4 v1, J5 v4, J6 v13, J7 v3.3, FW1 v6, C0001-C0004 v1, X2 v1, with frankenstein-wmma `409c9fe` as
before.  A major update: the first group for MoE models, and Qwen4-35B-A3B in [Performance](README.md#performance).

- r416-r440 are twenty-five releases.  For this set the ones that matter: r417 leaves the Gated DeltaNet rollback to its
  replay engine alone (the snapshot engine and the per-slot rollback windows of the convolution state removed), r420 brings
  the Qwen4 model family (qwen4exp: hyper-connections, sparse attention, the per-layer n-gram table, MTP), and r437 / r438
  restore the convolution-state rollback windows for the models that still roll back by snapshot.  Most others are for
  other hardware and models (the MoE expert store on unified memory, Inkling 2 and gemma4 decode fusions, the low-rank
  hyper-connection path).
- J2 v17.1 (part a): a replay of the rollback engine runs its prefill on rdna-boosts' bf16 chunked kernel, which starts
  from the replayed state.
- J2 v17.2 (part a): the Gated DeltaNet convolution's prefill form (the normalized q / k written over its own output) is
  chosen inside the direct convolution, so the caller r437 added for the replay engine's graph takes it as well, and only for
  an input that is one tensor (Qwen4-35B-A3B's merged projection takes rdna-boosts' kernel).  The sizes of the convolution's
  match and arguments are checked at compile time.  Without it that caller reached the convolution with the prefill form's
  outputs unset, and the GPU faulted at the first prefill on the replay engine (J3's anchors off, `FRANK_ALL=0`, or
  Qwen4-35B-A3B); no published version had it.
- J3 v7.2 / v7.3: J3's Gated DeltaNet verification keeps its two state planes and reads the convolution state's rollback
  windows, which r417 removed; J3 restores them with the slot order built once per graph and device.  r437 / r438 restored the
  same windows upstream with the order built per layer; J3 keeps its own (the same values, three graph nodes fewer per
  convolution layer).
- J5 v4: with an MTP draft (a model's own MTP layer, as Qwen4's) the draft reads the target's hidden rows in place from a
  device buffer: rdna-boosts' `LLAMA_MTP_DEV_ROWS`, on by default here.
- J6 v13: the GPU-resident loop runs only with a DFlash2 draft model.  With an MTP draft the host path is faster (Qwen4-35B-A3B:
  about 3 % per step); with n-gram drafts alone or no draft model it stays off as well.  `FRANK_STEP_LOOP=1` still
  forces it.
- C0001-C0004, new: three defaults of code that is not ours set to the values the measurements use, and one server check
  ([STRUCTURE.md](STRUCTURE.md#c0001-c0002-c0004-c0006-c0007-and-c0008-defaults-and-three-checks)).  C0001: ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` on
  Linux, so the README's command no longer sets it.  C0002: the HIP compute-buffer margin 5 % (rdna-boosts: 10 %).  C0003:
  llama-server's prefill duty off (rdna-boosts: 16).  C0004: a request to continue an empty final assistant message gets 400;
  upstream rendered it with no assistant header, and Qwen4-35B-A3B then ended its answer at the first token.  `FRANK_ALL=0`
  keeps rdna-boosts' behavior.
- X2 v1, new: the routed experts' Q4_K / Q5_K / Q6_K prefill matmuls of a MoE model in f16, in place of the q8_1
  activations and rdna-boosts' routed MMQ kernel (STRUCTURE.md described it until version `2026121517`, when it left with the other MoE parts).
  Qwen4-35B-A3B UD-Q4_K_XL: prefill +6.2 % at 32K and +5.6 % at 8K against `FRANK_X2F=0`, decode unchanged.  The values
  move toward an f32 product (NMSE against it 1.3e-7 to 5.1e-7, MMQ's 0.9e-4 to 4.7e-4); the KLD against a build with the
  routed products in f32 is at the run-to-run floor, as MMQ's.
- Performance: Qwen4-35B-A3B UD-Q4_K_XL added: prefill 4549 / 4256 t/s and decode 108.1 / 99.4 t/s at 8K / 32K.  The Qwen3.8-27B numbers are those of 2026-11-30, not measured again.
- Checked: on Qwen3.8-27B UD-Q4_K_XL the 22 server requests give the same text as `2026120414`, step by step through the
  unpublished builds in between; against the last of them, a full retest's decode runs at 8K and 110K and its 48K greedy
  runs give the same tokens and log-probs.  With every patch off the build gives stock r440's text on Qwen3.8-27B and on
  Qwen4-35B-A3B.  One retest item failed on stock r440 itself: Qwen4-35B-A3B with four requests at once turned one greedy
  continuation into a repeated word; the patched build's three rounds did not.

## 2026-12-04: FW1 v6, a crash on MoE models fixed

Version `2026120414`.  J1-J7 unchanged; FW1 v6.

- FW1 v4 (version `2026120411`) brought in a crash: for a SwiGLU narrower than 1024 the SwiGLU GEMM computed
  the down projection's activation layout with no KEEP channels and divided by zero, so llama-server stopped (SIGFPE) at the
  first prefill of 1,024 or more tokens on a MoE model whose shared expert is that narrow: Qwen3.6-35B-A3B, Qwen4-35B-A3B.
  Dense models with wide FFNs, such as Qwen3.8-27B, never reach it.  v6 sends such a SwiGLU to the separate GEMMs, as before
  v4.
- Checked: Qwen3.6-35B-A3B (UD-Q4_K_M) through prefills of 2,048 and 8,192 tokens, which stopped `2026120411`; on Qwen3.8-27B
  UD-Q4_K_XL the 22 server requests give the same text as `2026120411`.

## 2026-12-04: rdna-boosts r415, J3 v7.1, FW1 v4 and v5

Version `2026120411`.  On rdna-boosts `v18-81a22ceb7-r415` (the same llama.cpp `81a22ceb7` as r403): J1 v6.1, J2 v17, J3 v7.1,
J4 v1, J5 v3.1, J6 v12.1, J7 v3.3, FW1 v5, with frankenstein-wmma `409c9fe`.

- r404-r415 are twelve releases; most changes are for other hardware, MoE and other models (RDNA3's Q5_K fallback, the MoE
  expert gather on Windows, DFlash's `target_layers` read from the loaded draft model, device numbering with several per-arch
  libraries, gemma4 decode fusions, grid-stall padding on by default only on RDNA4, NVFP4 scales in the MMVQ epilogue).  r412
  takes the fix for the rollback bound of a cell moved out of a batch
  ([stew675/llama-cpp-rdna-boosts#414](https://github.com/stew675/llama-cpp-rdna-boosts/pull/414); `LLAMA_RS_MOVED_OUT_ROLLBACK`,
  on by default), so stock r415 no longer stops llama-server with 4 slots as r403 could.
- J3 v7.1: r412's condition and J3's anchors meet in `find_slot`.  With the anchors (the default) nothing changes; with them
  off, r412's rule applies.  The other groups apply with the same changed lines as on r403.
- FW1 v4: the SwiGLU GEMM prepares its own input before it registers the channel maxima its last step writes for the down
  projection.  Before, the second registration dropped the first, and each FFN ran two extra passes of channel maxima.  The
  same bits; prefill +2.45 % at 8K and +2.20 % at 32K (UD-Q4_K_XL).
- FW1 v5: every K1 / M4 fp8 GEMM in the fragment mode runs on frankenstein-wmma's kernels, and hipBLASLt is no longer asked
  which solution it would pick.  The shapes it used to keep are those where hipBLASLt splits K into slices (few output tiles:
  on Qwen3.8-27B the Gated DeltaNet gate projections, 48 rows, at every prefill batch).  They now run on a third code object,
  `frank_v2_gsu.co`: the GEMM kernel with the split of K that its TensileLite origin already had switched on, the number of
  slices from hipBLASLt's own rule, one launch, then hipBLASLt's sum of the slices.  The same bits as hipBLASLt: all 167
  GEMMs compared over 20 prompt lengths (`FRANK_KQ_BLAS_EXT_CHECK=2`), and frankenstein-wmma's new `test/gsucheck.cpp` against
  hipBLASLt for 2 to 10 slices.  Prefill +0.13 % at 8K and 32K.  Without `frank_v2_gsu.co` in the build those shapes stay
  on hipBLASLt.  [BUILD.md](BUILD.md#frankenstein-wmma-code-objects) now makes three code objects.

On r415 these groups gave the same text as version `2026120302` (r403) for 22 server requests (UD-Q4_K_XL, 2 slots, the
GPU-resident loop), before and after FW1 v4 and v5; at 48K (zh / en) the same tokens and top-10 log-probs as on r403.  With 4
slots and 16 requests (UD-Q4_K_XL and Qwen3.6-35B-A3B, one at a time and concurrent): no errors, the same text in the
sequential rounds.  The README's [Performance](README.md#performance) was not measured again.

## 2026-12-03: the n-gram cap of 30 in the README

Documentation only; the version stays `2026120302`.  The README's option table now gives `--spec-ngram-mod-n-max 30`
(it said 15).  A cap above 15 needs this version or later: J2 v17 removed the assert that stopped llama-server above 15.
On Qwen3.8-27B UD-Q4_K_XL with n-gram plus DFlash2 drafts (greedy, one slot), a cap of 30 made a whole-file rewrite
22.3 % faster than 15 (14.57 instead of 10.69 tokens per step); tool-calling requests, code, continuations and sampled
requests stayed within 0.2 %.

## 2026-12-03: rdna-boosts r403, J2 v17 and J3 v7

Version `2026120302`.  On rdna-boosts `v18-81a22ceb7-r403` (llama.cpp `81a22ceb7`, 269 commits after `919794500`): J1 v6.1,
J2 v17, J3 v7, J4 v1, J5 v3.1, J6 v12.1, J7 v3.3, FW1 v3.1.

- rdna-boosts r400 moved to llama.cpp `81a22ceb7`: among its changes llama.cpp's Gated DeltaNet rollback by replay
  (rdna-boosts keeps its snapshots as the default and puts the replay behind `LLAMA_RS_REPLAY=1`), the Inkling-2 models, a
  weight scale applied inside the matmul, and BF16 activations for `MUL_MAT`.  r401-r403 fix MoE and Inkling paths.
- The groups follow those changes; the decimals mark versions changed only for that:
  - J1 v6.1: the attention kernels find rdna-boosts' derived-mask inputs where they moved (llama.cpp's new indexed
    attention bias took their slots); F8 and the 9-16 row halves leave a layer with such a bias to the stock kernels.
  - J3: its anchors and llama.cpp's replay sit side by side; `LLAMA_RS_REPLAY=1` turns the anchors off.
  - J6 v12.1: one call passes llama.cpp's new weight-scale argument.
  - J7 v3.3: the state restore follows llama.cpp's reworked function; a failed prompt-cache restore clears idle slots and
    tries again, as llama.cpp now does.
  - J2 and FW1 v3.1: a matmul with a weight scale (llama.cpp's scaled NVFP4 weights, since r400) is no longer folded with
    the residual ADD (J2) or into the SwiGLU GEMM (FW1), which would have dropped the scale.  Models without weight scales
    are unchanged.
- J2 v17: the Gated DeltaNet prefill writes its bf16 rows for exactly the chunked part the dispatch runs.  Before, with an
  n-gram draft cap above 15 (`--spec-ngram-mod-n-max` above 15, `--spec-type ngram-mod` at llama.cpp's default of 64, or
  ngram-simple's default size of 48), the first prompt longer than the verify batch stopped llama-server at an assert in
  `gated_delta_net.cu`; every earlier version of this repository had it.  A mismatch now falls back to the f32 path with
  one warning.
- J3 v7: llama-server saves the recurrent state before it verifies a draft longer than the Gated DeltaNet snapshots (a
  speculative checkpoint).  The save replayed the pending rollback layer by layer (48 small graphs), and asking for the
  state's size did the same again.  Now only the save replays, once, in one graph per device: the save 17.1-17.8 ms →
  2.1-2.5 ms, a whole-file rewrite with n-gram drafts +20.1 % (greedy, the same text); other requests unchanged.
- Stock rdna-boosts r403 (and `FRANK_ALL=0`, which turns J3's anchors off) can stop llama-server with several slots: with 4
  slots, `--kv-unified` and n-gram plus DFlash2 drafts, `failed to remove sequence ...` in `common.cpp` at the first
  concurrent requests.  A cell moved out of a batch loses its rollback bound there; the defaults here take J3's anchors
  and do not reach it.  A fix is proposed upstream:
  [stew675/llama-cpp-rdna-boosts#414](https://github.com/stew675/llama-cpp-rdna-boosts/pull/414).

On r403 these groups gave the same text as version `2026120204` on r383 for 22 server requests (UD-Q4_K_XL, 2 slots, the
GPU-resident loop), and at 48K (zh / en) the same tokens and top-10 log-probs; decode per step 38.10 ms at 8K and 46.02 ms
at 110K (r383: 38.10 and 45.99).  With 4 slots and 16 requests (UD-Q4_K_XL and Qwen3.6-35B-A3B, one at a time and
concurrent): no errors, the same text in the sequential rounds.  The README's [Performance](README.md#performance) was not
measured again.

## 2026-12-02: FW1 v3, the kernels fixed

Version `2026120204`.  The same patches (FW1's file renamed v3, its text unchanged) with frankenstein-wmma `2ed6126` instead of
`9ba570e` ([BUILD.md](BUILD.md): its commit and the code objects' SHA-256).

- frankenstein-wmma's 2026-11-29 change dropped the wait at all 18 boundaries between two K steps of its main loop.  Six of them
  start a half-block whose loads overwrite the register slot the half before read; in the kernel's expert scheduling mode the
  hardware does not stop a load from overwriting operands that an unfinished WMMA still reads.  The result: occasional wrong sums
  in the last bits, depending on timing.  It showed on 512-row weights (the K and V projections of Qwen3.6-35B-A3B, whose GEMMs put
  few waves on each SIMD): the same request on the same server could give another text at a near tie.  A kernel run alone never
  showed it.  `2ed6126` keeps those six waits and drops only the 12 between the two K steps of one half-block (the hardware handles
  the accumulators).
- With it, that model gave the same text for the same request every time (one slot, each request three times, four server starts),
  every K1 shape's first call was bit-identical to hipBLASLt, and Qwen3.8-27B's 22 server requests were the same as with `9ba570e`.
  Its speed against the earlier kernels was not measured.

## 2026-12-01: rdna-boosts r383, J1 v6 and J6 v12

Version `2026120123`.  On rdna-boosts `v18-919794500-r383` (llama.cpp `919794500`): J1 v6, J2 v16, J3 v6, J4 v1,
J5 v3.1, J6 v12, J7 v3.2, FW1 v2.

- rdna-boosts r383 re-cuts its release into layer blocks and moves code into new source files, with the same function.
  The patch files follow it: J1's per-layer cache types now go through rdna-boosts' `kv_pool_layer_tables()`, and J7's
  state functions sit in `llama-state-pipe.cpp`, where rdna-boosts moved the state copies.  Otherwise the changed lines
  are those of r382, so the other groups keep their versions.
- J1 v6: on a `q8_0r` cache a draft's verification of 9-31 tokens keeps the packed KQ mask and runs on the `q8_0r`
  kernel instead of f16 copies of K and V (`FRANK_FA_Q8R_PACKED`, [STRUCTURE.md](STRUCTURE.md#j1-attention)).  Without
  J6's loop (several GPUs, or the loop off) a 103K-token copy task with n-gram drafts decodes 26 % faster (UD-Q4_K_XL,
  65.5 against 84.2 ms per step); with the loop, the same output.
- J6 v12: the cells the loop writes carry their M-RoPE positions, so a later prompt on the same sequence keeps the mask
  derived on the device ([STRUCTURE.md](STRUCTURE.md#j6-step-issue)): a 6,001-token second-turn prompt 5.53 → 3.52 s
  (-36.5 %), and no 0.25 GiB VRAM growth.  That prompt's values move in the last digits (the derived and the ordinary
  mask are not bit-identical; the text was the same).

On r383 with J1 v6 and J6 v12, 22 server requests (UD-Q4_K_XL, 2 slots, the GPU-resident loop) gave the same text as
version `2026113013` on r382, and at 48K (zh / en) the same tokens and log-probs; decode per step 38.10 ms at 8K and
45.99 ms at 110K, as on r382.  The README's [Performance](README.md#performance) was not measured again.

## 2026-11-30: Performance measured on r382

The README's [Performance](README.md#performance) measured again, on this set (J1 v5, J2 v16, J3 v6, J4 v1, J5 v3.1, J6
v11, J7 v3.2 and FW1 v2 on `v18-919794500-r382`) with the command under [Run and switches](README.md#run-and-switches)
and no switch set.  The README now shows the speed of two models, UD-Q5_K_M and MXFP4; the KLD moved here, and the change
log moved here from [STRUCTURE.md](STRUCTURE.md).  The repository also has a version from now on: the date and hour (24-hour, UTC+8) of
the commit that last changed the patches or the build guide, with `.2` and so on for another such release in the same
hour; an update of the other documents keeps it.  The patches and the build guide are still those of the fresh start,
committed at 13:34, so the version is `2026113013`.

| model | prompt | prefill t/s | decode t/s | ms per decode step | drafts accepted / drafted |
|---|---|---|---|---|---|
| UD-Q5_K_M (official) | 8K | 2982 | 69.9 | 41.30 | 335 / 877 |
| UD-Q5_K_M (official) | 32K | 2797 | 61.6 | 43.42 | 321 / 944 |
| MXFP4 | 8K | 3286 | 88.3 | 33.26 | 338 / 855 |
| MXFP4 | 32K | 3043 | 76.3 | 35.23 | 322 / 935 |

- Speed: the prompts and rounds under the README's table; the 3 rounds gave the same tokens, spread 0.03-0.31 %.
- `FRANK_ALL=0` is stock rdna-boosts r382: with a `q8_0` cache and the draft model (and `ROCBLAS_USE_HIPBLASLT=0` in both,
  as hipBLASLt otherwise draws an F32 GEMM solution per process), the same 512 tokens and the same accepted drafts as stock
  r382 for both prompts.

KLD (UD-Q5_K_M): the mean per token without the largest one, over 400 teacher-forced tokens after an 8K / 32K prefix of a
Chinese and an English text, against `FRANK_ALL=0` (stock r382 gives 0 against it at every width).  In brackets, the
multiple of the floor: the same comparison for one bit of K changed in an emulated build, at the same batch width.
Generation: of the batches of 1, 6 and 16 tokens (decode, DFlash2 verification, n-gram verification) the one furthest above
its floor; prompt processing: one 400-token batch, as in tools that score every token of a prompt.

| prefix | KLD, generation (zh / en) | KLD, prompt processing (zh / en) |
|---|---|---|
| 8K | 0.0042 (1.5×) / 0.0018 (2.3×) | 0.040 (5.1×) / 0.0076 (5.4×) |
| 32K | 0.0035 (1.4×) / 0.0008 (1.4×) | 0.038 (5.4×) / 0.0024 (3.5×) |

Floor, generation: 0.0028 / 0.0008 (8K), 0.0026 / 0.0006 (32K); prompt processing: 0.0079 / 0.0014 (8K), 0.0071 / 0.0007
(32K).

## 2026-11-30: a fresh start

Version `2026113013`.  On rdna-boosts `v18-919794500-r382` (llama.cpp `919794500`): J1 v5, J2 v16, J3 v6, J4 v1,
J5 v3.1, J6 v11, J7 v3.2, FW1 v2.  This repository starts again from this commit; the versions published before it
(2026-10-07 to 2026-11-29) are archived.  Against the last of them:

- J3 v6: mmvk's K-quant and IQ4_XS block dot products are llama.cpp's own `vecdotq.cuh` functions, called as they are
  ([STRUCTURE.md](STRUCTURE.md#j3-decode--verify)); mmvk keeps its layout (1-8 tokens per weight read, several rows per lane group, one launch
  for the matmuls that read one input).  Decode values change in the last bits; per step 0.6 % faster at 8K and 0.2 % at
  110K (UD-Q4_K_XL).
- FW1 v2: M4's GEMMs on the same kernels, and an MXFP4 SwiGLU as the one GEMM ([STRUCTURE.md](STRUCTURE.md#fw1-k1s-and-m4s-gemms-from-frankenstein-wmma));
  bit-identical, prefill +8.5 to +13.7 % on an MXFP4 Qwen3.8-27B.
- rdna-boosts r382: its NVFP4 small-batch matmul (MMB) is faster; bit-identical.

On r382 these groups give the same output as on r381: 22 server requests (UD-Q4_K_XL, 2 slots) word for word, and at 48K
(zh / en) the same tokens and log-probs; decode per step 38.14 / 38.13 ms at 8K and 45.95 / 45.94 ms at 110K (r382 / r381).
Speed: [Performance measured on r382](#2026-11-30-performance-measured-on-r382).
