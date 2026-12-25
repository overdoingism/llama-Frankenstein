# Switches

Written with Claude (AI).  Every switch is an environment variable, read once when `llama-server` starts.  **Everything is on
by default** (the default is under each variable) except the parts marked opt-in: to turn a part off, set its variable to
`0`.  `FRANK_ALL=0` turns off every part that changes values or the order of work ([below](#turning-everything-off)).  Set
the variables in the shell that starts the server (`NAME=value` before the command in bash, `$env:NAME = "value"` in
PowerShell).  An on / off switch reads any number but `0` as on, and `0`, an empty value or text as off, unless its row says
otherwise.  The command the README's numbers were measured with, and the server parameters the parts need:
[README](README.md#run-and-switches).  The groups and what their parts do: [STRUCTURE.md](STRUCTURE.md); the lossy parts
and their KLD: [STRUCTURE.md](STRUCTURE.md#lossy-parts).

## Main switches

### J1 attention

| variable | values | what it does |
|---|---|---|
| `FRANK_FA_FP8`<br>(default on, RDNA4) | `1`, `0` | **Lossy.**  Prefill flash attention in fp8, from a `q8_0` cache (head 64 / 128 / 256) or a `q8_0r` cache (head 256): batches of 32 tokens or more over 512 or more KV cells, GQA 1-8, no sinks / ALiBi / softcap.  Where it runs (every GPU RDNA4) it also makes RB's `GGML_CUDA_FA_STAGE_MAX_MB` default to 1 ([RB](#rb-the-rdna-boosts-code)). |
| `FRANK_FA_Q8R`<br>(default on) | `1`, `0` | The decode / verify attention kernel of the `q8_0r` KV cache (`-ctk q8_0r -ctv q8_0r`; K and V take `q8_0r` together, a pair with only one of them `q8_0r` is refused at start): head 256, GQA up to 6, 1-31 query rows, RDNA4.  Its split points are fixed, so decoding a token and verifying it in a draft give the same numbers.  `0`: the op runs on f16 copies of K and V instead.  Not bit-identical to the `q8_0` kernels (within the floor).  With `-ctk q8_0r -ctv q8_0r`, a layer this kernel does not take (a head size other than 256, more than 6 query heads per KV head, attention sinks) keeps a `q8_0` cache and logs it, so its attention runs on the `q8_0` kernels instead of on f16 copies. |
| `FRANK_FA_Q8R_PACKED`<br>(default `1`) | `1`, `2`, `0` | With a `q8_0r` cache: which batches of 9-31 tokens at the start of the cache keep the ordinary (packed) KQ mask, so the `q8_0r` kernel takes them, instead of RB's mask derived on the device, with which they run on f16 copies of K and V.  `1`: a draft's verification (a batch whose every token is an output; an embedding request's or an MTP model's prompt too); `2`: also a prompt's tail; `0`: none (as before J1 v6).  With J6's loop a verification already runs on the `q8_0r` kernel; without it (several GPUs, `FRANK_STEP_LOOP=0`) `1` gives a long n-gram draft's verification that kernel.  Not bit-identical to the f16 path (within the floor). |
| `FRANK_FA_BAND_SPLIT`<br>(default on) | `1`, `0` | With a `q8_0` cache on RDNA4: a draft-verification batch of 9-16 query rows (two slots of a unified KV cache verifying at once, or a long n-gram draft) runs as two halves of at most 8 rows through the decode / verify kernel instead of the generic one; each row gets the result a batch of 8 rows or fewer gives (not bit-identical to the generic kernel).  From `FRANK_FA_BAND_SPLIT_MIN_KV` KV cells (`8192`; `0` = any length).  A `q8_0r` cache does not need it (its kernel takes up to 31 rows). |
| `FRANK_FA_KQ_BLOCKS_REUSE`<br>(default on) | `1`, `0` | The attention layers of one graph evaluation share one KQ block table (the mask's KV-group bitmap) instead of each building its own.  The same output.  Measured: no difference on Linux; on Windows about +0.3 % decode with 2 slots and a parked 26K-token slot.  `FRANK_ALL=0` turns it off.  `FRANK_FA_KQ_BLOCKS_CENSUS=1` logs how often the table was built and reused ([diagnostics](#diagnostics-normally-unset)). |
| `FRANK_FA_BAND_SKIP`<br>(default on) | `1`, `0` | The decode / verify band skips the KV groups that every row of the batch masks (the other slots' cells of a unified cache).  The same output.  It needs RB's mask scan (`GGML_CUDA_FA_MASK_SKIP`, [RB](#rb-the-rdna-boosts-code)). |
| `FRANK_FA_BAND_WMMA_H128`<br>(default: by the work test) | `0`, `1` | 128-dim heads in the decode / verify band (5-7 query heads per KV head folded to 8): unset, a layer goes there once its KV cells times the passes it saves reach `FRANK_FA_BAND_H128_MIN_WORK` ([tuning](#tuning-normally-unset)); `0` never; `1` for every 128-dim shape it can take.  Other sums than the tile kernel's.  Qwen3.8-27B (head 256) does not use it. |
| `FRANK_FA_BAND_H256_SPEC`<br>(default on) | `1`, `0`, `3` | 256-dim heads (Qwen3.8-27B and the like) with a `q8_0`, `f16` or other plain cache: while llama-server does speculative decoding (a draft model or n-gram drafts) the decode / verify band starts at 2048 KV cells (4096 with 8 or 12 query heads per KV head) instead of about 10000, for every batch of 1 to 8 rows, because a verify batch costs the tile kernel more with every row and the band hardly more.  Other sums than the tile kernel's.  `0`: from about 10000 cells only, as without drafts; `3`: without looking whether the program does speculative decoding, for llama-bench and test programs.  A `q8_0r` cache has its own kernel and is not affected. |
| `FRANK_FA_SPLIT`<br>(default on, RDNA4) | `1`, `0` | How many blocks share the KV cache in the attention kernels other than F8 and the `q8_0r` decode kernel: a rule measured on gfx1201 instead of the ROCm runtime's occupancy answer, which is not the same in ROCm 10.0 and 10.2.  Faster for 9 to 256 new tokens with an `f16` cache (or `q8_0`, below 32 tokens); decode and drafts of up to 8 tokens give the same bits either way (built with ROCm 10.0.0).  `0`: the official rule. |
| `FRANK_FA_ASM`<br>(default on, gfx1201) | `1`, `0` | With the files of [`kernel-asm/`](kernel-asm/README.md) in the build: attention kernels that newer ROCm compilers make slower run as embedded assembly, ROCm 10.0.0's machine code whatever ROCm built the rest: `f16` KV caches (llama.cpp's default) with 64 to 256-dim heads, `bf16` with 64 to 512, `q4_0` with 256, `q8_0` with 96, batches of more than 8 tokens.  `0`: the compiled kernels, the same output, for comparing a newer compiler.  The log says `FRANK_FA_ASM: ...` when they are loaded.  Qwen3.8-27B with a `q8_0` or `q8_0r` cache does not use them. |
| `FRANK_FA_BAND_LOWGQA`<br>(default: auto) | `0`, `1`, `2`, `3` | 128-dim heads with 1-4 or 8 query heads per KV head and an f16 cache (Mistral-7B, phi-4, Llama-3-8B, Qwen3-32B and the like) in the decode / verify band, so a wide verify batch costs about what one row does.  Unset: while llama-server does speculative decoding (a draft model or n-gram drafts), for verify batches of at least 6 rows (4 from 12288 cells) once the cache holds at least 4096 cells ([tuning](#tuning-normally-unset)); narrower batches, plain decode and shorter caches stay on the tile kernel, which is faster there; unset with `FRANK_ALL=0`: off.  So a token can be computed by either kernel depending on how many draft tokens were verified with it, and the text with and without drafts can differ.  `0` never; `1` always (every width and length); `2` also for quantized caches; `3` the unset rule without llama-server's flag, for `llama-bench` and the like (`1`-`3` are measurement settings).  Other sums than the tile kernel's.  Qwen3.8-27B (head 256) does not use it. |

### J2 prefill

| variable | values | what it does |
|---|---|---|
| `FRANK_KQ_BLAS`<br>(default `fp8` when every GPU is a gfx1201; otherwise off) | `fp8`, `fp8b`, `f16`, `0` | Prefill matmuls of quantized weights (not MXFP4; dense layers, not MoE experts) through hipBLASLt (K1).  `fp8`: **lossy**, the fastest.  `fp8b`: `fp8` plus the precision recoveries whose share of the fp8 error taken back (against K1 `f16`) is larger than their share of the time `f16` adds: the tail batch (`FRANK_KQ_BLAS_TAIL=own`) and the own f16 GEMM for the batches below K1's threshold (`FRANK_KQ_BLAS_OWN=1`); set either to `0` to leave it out.  `f16`: weights converted to f16, KLD near the floor, slower.  Batches of 384 tokens or more on weights of 20M elements or more, 1024 or more on smaller weights; decode and draft verification never reach it.  Any other value (also `1`) logs a warning and leaves K1 off; an empty value counts as unset.  On other GPUs set it explicitly (the f16 algorithms are then timed at startup and can change between runs). |
| `FRANK_KQ_BLAS_FP8_KEEP`<br>(default `64`) | a number, `0`-`248`; `0` = off | K1 `fp8` only: per input batch, the channels with the largest activations (rounded up to a multiple of 8) get a second fp8 term for their weight and activation rounding errors, in the same GEMM.  About half of the fp8 error above `f16` goes away for about 1% of prefill speed.  Weights with 1024 or more inputs. |
| `FRANK_KQ_BLAS_ADD`<br>(default on) | `1`, `0` | The residual ADD after a matmul K1 or M4 takes goes into the GEMM.  The same output.  Off while `FRANK_MXFP4_ALGOS=timed`, and for K1 `f16` while its algorithms are timed. |
| `FRANK_KQ_BLAS_PRECONV`<br>(default on in a Windows build; otherwise off) | `1`, `0` | Improves reliability on Windows. |
| `FRANK_MXFP4_DIRECT`<br>(default `blaslt`, RDNA4) | `blaslt`, `0` | **Lossy.**  MXFP4 weights only (M4): prefill converts them exactly to fp8 and runs K1's fp8 GEMM.  Batches of 64 tokens or more.  `fp8` and `f16` select older kernels, a little slower; any other value (also `1` or empty) logs a warning and leaves M4 off. |
| `FRANK_PP_TAIL`<br>(default on) | `1`, `0` | The prompt tail: a ubatch of 384 tokens or more (`FRANK_PP_TAIL_MIN`) that ends a sequence with tokens that need logits gives those tokens back to a small ubatch, so the logits a prompt ends with (a reply's first token) come from the decode-sized path, not from K1.  Batches with logits for every token (perplexity) are unchanged. |
| `FRANK_DRAFT_UB`<br>(default `512`) | a number; `0` = no cap | Caps the draft model's ubatch (only ever lowers it).  With `-ub 2048`, `512` saves about 0.7 GiB of VRAM. |
| `FRANK_KQ_BLAS_OWN`<br>(opt-in, default off; on with `FRANK_KQ_BLAS=fp8b`) | `1`, `0` | Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 prefill matmuls through this repo's own WMMA f16 GEMM, which decodes the weights inside the kernel into the same f16 values as K1 `f16`'s conversion and accumulates in f32 (no f16 copy of the weight per batch).  With K1 `f16` it replaces hipBLASLt and takes batches from 128 tokens (`FRANK_KQ_BLAS_OWN_MIN_T`); with K1 `fp8` it takes only the batches below K1's threshold (128-383 tokens), which otherwise go to MMQ.  Only `1` turns it on (unset with `fp8b`: on). |
| `FRANK_KQ_BLAS_TAIL`<br>(opt-in, default off; `own` with `FRANK_KQ_BLAS=fp8b`) | `own` (or `1`), `mmq`, `0` | **Changes values, toward K1 `f16`.**  K1 `fp8` only: the last 256 tokens (`FRANK_KQ_BLAS_TAIL_N`) of a long prompt run in a batch of their own, below the size K1 takes, so the recurrent state the prompt leaves and the keys and values the first reply token reads are not computed through K1's fp8.  `own`: that batch through the own f16 GEMM (weight types it does not take stay on MMQ); `mmq`: through MMQ.  Long enough: `FRANK_KQ_BLAS_TAIL_MIN_CTX`, `auto` (the default) or a prompt length in tokens; `auto` takes a prompt when the tail costs at most `FRANK_KQ_BLAS_TAIL_BUDGET` percent (`4.5`) of its new tokens' prefill time, from a measurement at load (about 6-8K new tokens on Qwen3.8-27B; 8192 prompt tokens if it could not be measured).  Measured: it takes back 26 % of the fp8 error the generation path sees (KLD against K1 `f16`, 11 segments, UD-Q5_K_M, 8K prompts) for 87.7 ms per prompt. |
| `FRANK_FP8_POW2`<br>(default on) | `1`, `0` | **Changes values.**  The fp8 scales of the prefill activations (K1 `fp8` and M4) and of F8's Q / K / V are powers of two: the largest value a scale is taken from is rounded up to 448·2^k.  With the scale amax / 448, the whole fp8 grid of a batch (K1: every activation of the batch; F8: a KV head, a group of 32 V channels, a query row) moves whenever its largest value moves, so a tiny difference upstream changes the rounding of values far from the one that moved; with a power-of-two scale the grid stays put until the largest value crosses a power of two, and e4m3 keeps its relative precision (the largest value lands in (224, 448] instead of at 448).  The same prefill speed; against a clean reference (K1 `f16`, F8 off, an f16 cache) the KLD at 17 positions where replies part on small differences is slightly lower (mean 0.0074 → 0.0066).  `0`: the scales before J2 v15. |
| `FRANK_KQ_BLAS_OUT16`<br>(opt-in, default off) | `1`, `0` | **Changes values, toward K1 `f16`.**  K1 `fp8` only: the output projections of both attentions (`attn_output`, and Gated DeltaNet's `ssm_out`) run in f16, through the own f16 GEMM where it takes the weight type and K1 `f16`'s hipBLASLt GEMM otherwise.  Their inputs are the attention outputs, rounded to fp8 just before they are added to the residual stream: the place where K1 fp8 amplifies a small difference most.  In f16 that amplification is about halved, and the KLD against an all-f16 run at the same 17 positions falls from 0.0092 to 0.0052 (mean); prefill -5.0 / -4.4 / -3.4 % at 8K / 32K / 110K (Qwen3.8-27B UD-Q4_K_XL, 2 slots); decode does not reach K1. |
| `FRANK_GDN_OWN`<br>(default on) | `1`, `0` | Chunked Gated DeltaNet prefill (RDNA4, 128-dim heads) on this repo's own WMMA kernel; values differ within the floor.  `0`: the batches it would take run on the sequential kernel (exact, slower).  With `FRANK_OWN_GDN=0` or `FRANK_ALL=0` official llama.cpp's sequential kernel takes every batch. |
| `FRANK_TQ`<br>(default on) | `1`, `0` | TQ1_0 / TQ2_0 (ternary) weights on the GPU: their matmuls (bit-identical to the CPU backend's x86 AVX2 path) and row lookups.  `0`: the weights stay in host memory and the CPU runs them. |
| `FRANK_TQ_FUSE`<br>(default on) | `1`, `0` | One-token TQ1_0 / TQ2_0 graphs: gate + up + SwiGLU as one launch, a matmul with its residual ADD as one launch, two or three matmuls of one input as one launch (the V / K projections move next to the Q projection so they can join).  The same output. |

### J3 decode / verify

| variable | values | what it does |
|---|---|---|
| `FRANK_MMVK`<br>(default `2`) | `0`-`4` | Q4_K / Q5_K / Q6_K matmuls of 1 to 8 tokens (decode and draft verification) run a kernel that keeps the activations in registers across several weight rows.  `2`: also launches the matmuls that read the same input (gate + up, q + k + v, DeltaNet qkv + z) as one kernel; `1`: one launch each (same numbers, about 1% slower).  `1` and `2` are on only when llama-server verifies drafts (a draft model, MTP or an n-gram type): one-token decode alone is 1-1.6% faster on the stock kernel.  `3` / `4` are the same, always.  RDNA4 only.  The log prints `mmvk on (...)` or `mmvk off (...)`.  Not bit-identical to the stock kernel (float summation order); decode and verification give the same results as each other. |
| `FRANK_MMVK_EXT`<br>(default `23`) | bit mask | `1`: grouped launches may mix weight types (bit-identical to same-type groups).  `2`: IQ4_XS / IQ4_NL / MXFP4 through mmvk too (values change; on UD-Q4_K_XL -0.5 to -0.8 % per decode / verify step; the measurements under [STRUCTURE.md](STRUCTURE.md#lossy-parts)).  `4`: NVFP4 through mmvk too (values change).  `16`: Q8_0 weights with K of 4096 or more and 512 rows or more, each output summed as the stock k-split kernel sums it (the same output).  `7` keeps Q8_0 on its stock kernel (the default of J3 v7), `3` NVFP4 too, `1` all five types (the default before J3 v5.4). |
| `FRANK_MMQ_ASM`<br>(default on, gfx1201) | `1`, `0` | With the files of [`kernel-asm/`](kernel-asm/README.md) in the build: matmuls of 9 to 16 tokens with IQ3_S weights run as embedded assembly, ROCm 10.0.0's machine code (10.2.0's is 6-7 % slower for a whole step).  `0`: the compiled kernel, the same output. |
| `FRANK_RS_ANCHOR`<br>(default on) | `1`, `0` | qwen35 / qwen35moe with drafts: each slot keeps two recurrent-state planes (after its last batch, and the one that batch started from) and per-token replay factors instead of one full state per draft token; a partly rejected draft is replayed.  Same output; about 1 GiB less VRAM with 2 slots (0.5 GiB with 1).  Off when a recurrent layer is on a device other than the CPU or a CUDA / ROCm GPU, and with `-sm tensor` (the state split over the GPUs): llama.cpp's replay then runs.  The log says `anchored rollback (FRANK_RS_ANCHOR)` when it is on. |
| `FRANK_RS_REPLAY_ALL`<br>(default on) | `1`, `0` | With `FRANK_RS_ANCHOR`: after a verify batch that keeps replay factors, the state after the batch is not written; the next batch always starts from the state the batch started from and replays the accepted tokens, also when all were accepted.  Same output; 0.1-0.5% less time per step (less memory traffic). |
| `FRANK_GDN_NT`<br>(default on) | `1`, `0` | The Gated DeltaNet verify kernel reads the recurrent state and writes its per-token snapshots with non-temporal hints, so they do not push the next matmuls' weights out of the cache.  Same values. |
| `FRANK_HEAD_INT2`<br>(default on with one GPU, an RDNA4 one) | `1`, `0` | The output layer of the DFlash2 draft model, or of an MTP draft (`--spec-type draft-mtp`, from J3 v24; with the drafts sampled on the GPU, llama.cpp's default), is scored from an int2 copy of its weight; the best 512 of each column (`FRANK_HEAD_INT2_R`) are recomputed through mmvk, bit for bit as the plain path computes them.  When the true top 16 (an MTP draft: top 10) is not among them, only that draft changes, never the verified output.  About 2% less time per step with DFlash2, about 9% with an MTP draft of 5 tokens; about 0.4 GiB more VRAM, **outside `--fit`** (if it cannot be allocated, the plain path stays and the log says so).  Acts only where mmvk runs (with `FRANK_MMVK=0` it builds no copy).  `1` forces it with several GPUs. |
| `FRANK_FUSE_GDN_NORM_GATE_SILU`<br>(default on) | `1`, `0` | The Gated DeltaNet output norm is computed inside its gate's Q8_1 kernel for a SiLU gate too (Qwen3.x), not only for a sigmoid one.  The same output.  `0` keeps the fusion to the sigmoid gate. |
| `FRANK_GRID_STALL_PAD`<br>(default on, RDNA4) | `0`, `1` | One empty block for the launches of mmvk, the row lookups, the flash-attention stream-k fixup and the q / k norm pair whose block count is a multiple of 256 or whose work-item count is a multiple of 65536, which on gfx1201 wait 6-10 µs before they start.  No value changes.  Any value but `0` pads on every HIP GPU; `FRANK_ALL=0`: never.  RB's `GGML_CUDA_GRID_STALL_PAD` covers RB's own launches ([RB](#rb-the-rdna-boosts-code)). |
| `FRANK_RS_MOVED_OUT_ROLLBACK`<br>(default on) | `1`, `0` | A recurrent cell moved out of a batch's range keeps its rollback bound, so a later rollback of it is accepted.  `0`: upstream's rule. |

### J4 sampling

| variable | values | what it does |
|---|---|---|
| `FRANK_REASONING_GUARD`<br>(default on) | `1`, `0` | When the model samples an end of turn inside its reasoning block, the block's end tag (`</think>`) is emitted instead and generation goes on, so the answer lands in the reply instead of the reasoning.  Nothing before that point changes; it never shortens the reasoning, and a reply cut by `max_tokens` is left as it is.  When it fires the model usually writes its answer again after the reasoning (leave room in `max_tokens`), and the log prints `emitting the end tag`.  Needs a template whose reasoning end tag ends with one token (Qwen's `</think>`); otherwise the log says it is off. |
| `FRANK_FAST_TOPK`<br>(default on) | `1`, `0` | Exact top-k: when the samplers ahead of top-k change only a small, known set of tokens (the logit biases and a penalties window) and the k-th best token is strictly above the next, only those k tokens go to the sampler chain (with their raw logits: the chain still applies the bias and penalties itself) instead of the whole vocabulary.  The same tokens; otherwise the full path.  `FRANK_ALL=0` leaves it on. |
| `FRANK_BACKEND_SAMPLER_RESERVE_ONCE`<br>(default on) | `1`, `0` | Setting or removing a backend sampler (`--backend-sampling`) reserves the compute buffers again only when they were not reserved with a sampler at least as wide for that sequence.  `0`: every time. |

### J5 speculative decoding

| variable | values | what it does |
|---|---|---|
| `FRANK_DFLASH_ADAPTIVE`<br>(default on) | `1`, `2`, `0` | DFlash2 drafts each sequence's own width (from 3 to `--spec-draft-n-max`) from running acceptance estimates and a fixed cost model; the output does not change.  `2` also logs the width changes and, per request, the verifications per width.  `0`: the fixed width.  Cost constants: [tuning](#tuning-normally-unset). |
| `FRANK_SPEC_ALIGN`<br>(default on) | `1`, `0` | Hybrid / recurrent models only: sequences that verify drafts in the same batch send drafts of one length (DFlash2's width rises to the widest, a longer draft is cut to the shortest), so the verify batch is not split into ubatches.  (`LLAMA_SPEC_ALIGN` is no longer read.) |
| `FRANK_SPEC_ALIGN_CUT`<br>(default on) | `1`, `0` | The cut to the shortest draft, and the raise of DFlash2's width to a draft another drafter already made, which it relies on.  `0`: unequal drafts are left to the ubatch split, as in the release. |
| `FRANK_SPEC_NGRAM_PROMPT_ONLY`<br>(default on) | `1`, `0` | Only with `ngram-mod`.  Each sequence looks up n-gram drafts only in its current prompt, in its own table with a key check; generated tokens are not added.  With it, `--spec-ngram-mod-n-min` defaults to 1 (any draft the table gives is used).  `0`: upstream's shared table without the check (and its n-min default). |
| `FRANK_SPEC_LENIENCE`<br>(opt-in, default `1` = exact) | a number between 0 and 1 | **Lossy.**  With sampled drafts (llama.cpp's own `--spec-draft-sampling probabilistic`) and a request temperature above 0, a drafted token is accepted with probability min(1, p / (l·q)) instead of min(1, p / q); the rest of the verification is unchanged, so no token becomes more than 1/l times as likely as under the model.  The request field `frank_spec_lenience` sets it per request.  No effect at temperature 0 or with greedy drafts.  What `0.8663` did to speed and quality: [STRUCTURE.md](STRUCTURE.md#lossy-parts). |
| `FRANK_SERVER_SPEC_CKPT_DEVICE`<br>(default on) | `1`, `0` | The target's speculative checkpoint (the one saved before a verify whose draft is longer than the rollback window) is kept in VRAM when the target is on exactly one GPU and that GPU has the state's size plus 512 MiB free at the slot's first checkpoint; a save and a restore are then device copies (about 0.15 ms for Qwen3.8-27B's 150 MiB).  Otherwise, or with `0`, host memory.  Context checkpoints are not touched. |
| `FRANK_LAYER_INP_EARLY`<br>(default on) | `1`, `0` | The copy of each layer input a DFlash2 draft reads is made right after that layer instead of at the end of the graph, so the input is free from there on (the target's compute buffer 757 → 625 MiB on Qwen3.8-27B at `-ub 2048`).  The same values.  `0`: at the end, as upstream. |
| `FRANK_DFLASH_INGEST_TAIL`<br>(default on) | `1`, `0` | A DFlash draft whose every layer has a sliding window ingests only the prompt rows it can see.  The same drafts.  `0`: every prompt row. |

### J6 step issue

| variable | values | what it does |
|---|---|---|
| `FRANK_STEP_LOOP`<br>(default on with one GPU, a ROCm one, and a DFlash2 draft model; off with several GPUs) | `1`, `0` | The GPU-resident speculative loop: with a DFlash2 draft model (from J6 v13; with an MTP draft, n-gram drafts alone or no draft model it stays off unless set to `1`), each step's sampling, draft acceptance (with the reasoning guard, lenience and the Gated DeltaNet verification), the next input and the KQ mask are made on the device, and the steps replay captured graphs.  Per step 5.7-5.9% faster at 8K and 110K on Linux, 6.2-7.7% at 8K-110K on Windows.  Greedy output is the same as on the host path; at temperature > 0 a token can change, as it can between two host-path runs.  With several GPUs it is untested, so it stays off unless you set `1`.  It needs some VRAM outside `--fit` (0.13 GiB with the mapped token embedding, 0.95 GiB without, on Qwen3.8-27B). |
| `FRANK_STEP_LOOP_SEQ2`<br>(default on) | `1`, `0` | With the loop: two sequences are verified in one step. |
| `FRANK_STEP_CHECK`<br>(default on) | `1`, `0` | With the loop: the host checks every step it reads back: the position moved by the tokens emitted, the last token, the recurrent state's parity, rows and cell; for a greedy sequence without a reasoning-guard replacement also that the emitted tokens are the target's and the step ended at the first draft that differs.  A mismatch is logged (`... the loop issues no more steps`), the loop issues no more steps and the host path takes over.  Same output and speed. |
| `FRANK_DEVICE_INPUT_MAPPED`<br>(default on) | `1`, `0` | With the loop: the token embedding stays in pinned host memory that the GPU reads in place, so its lookup runs in the GPU graph without a VRAM copy (0.66 GiB less VRAM on Qwen3.8-27B).  Same bytes.  A tied embedding (a model without an output weight, such as Gemma 4) is not mapped: it stays in VRAM as the output layer, one copy for both. |
| `FRANK_SHARE_COMPUTE_BUFFERS`<br>(opt-in, default off) | `1`, `0` | Official llama.cpp lets a draft context (DFlash2, MTP, a draft model) allocate its graphs in its target's compute buffers (its #34202).  Off here.  `1`: shared, as in official llama.cpp (not with `-sm tensor`), but never while the GPU-resident loop runs (one GPU with a DFlash2 draft, by default): there the draft's and the target's graphs overwrite each other (Qwen3.8-27B, measured: 17 of 22 test texts changed and the draft's accepted tokens fell to a third), so the switch keeps the draft's own buffers and says so once.  With the loop off (`FRANK_STEP_LOOP=0`, or several GPUs) it gives the same texts and saves 70-80 MiB on the 27B with DFlash2. |

### J7 state between requests

| variable | values | what it does |
|---|---|---|
| `FRANK_STATE_ASYNC_BANDS`<br>(default on with one device) | `1`, `0` | A state above RB's `LLAMA_STATE_ASYNC_MAX_MIB` (256) is copied through the pinned stage one band at a time instead of tensor by tensor.  Same bytes.  `1` forces it with several devices, where a `-sm tensor` split may not serve the bands. |
| `FRANK_SERVER_CKPT_ASYNC`<br>(default on) | `1`, `0` | Context checkpoints are copied to host memory on a worker thread; every task waits for the copy before it touches the slot. |
| `FRANK_SERVER_CACHE_ASYNC`<br>(default on) | `1`, `0` | When a task takes over a slot while another slot is working, the slot's previous prompt is copied to the prompt cache (pinned entries) on a stream of its own, so the other slots go on decoding instead of waiting for the copy; the new task waits for it.  The data saved is the same; the new prompt may start an iteration later, so the batches it shares, and with K1 `fp8` a word, can change.  With a recurrent state (Qwen3.x and other hybrid models) and three or more slots the next switch keeps the save safe (J7 v3 saved synchronously there; J7 v3.1 no longer does). |
| `FRANK_STATE_COPY_GUARD`<br>(default on) | `1`, `0` | While a state save is still copying on its own stream, a batch of two or more sequences, or a memory update, waits for the copy first: such a batch can move the saving sequence's recurrent cell and corrupt the save.  It changes no value and stays on with `FRANK_ALL=0`; with one or two slots it never acts. |
| `FRANK_SERVER_CACHE_PINNED`, `FRANK_SERVER_CKPT_PINNED`<br>(default `100%` each) | `N%`, a number (MiB), `N%,MiB` (the smaller), `0` = off | At startup (on a background thread) the server allocates one pinned host-memory pool for the prompt cache (`N%` of `--cache-ram`) and for the context checkpoints (`N%` of all the checkpoints the context can hold), and saves and restores straight between them and the GPU.  **It takes host RAM**: with the README's command ([Run and switches](README.md#run-and-switches)) on Qwen3.8-27B, 8 GiB for the prompt cache and 5.3 GiB for the checkpoints, capped to the smaller of half the RAM minus 2 GiB and three quarters of the free RAM.  Same text and draft counts with the pools on and off. |
| `FRANK_SERVER_CKPT_ALIGN`<br>(default on) | `1`, `0` | The checkpoint near the end of a prompt (4 + `n_ubatch` tokens before it) is made at the start of the batch that holds it, so a prompt is cut into batches only at the batch size, at user-message breaks and before its last 4 tokens: a request continued from the prompt cache gives the same output as one run from scratch.  `0`: the release's cut (the batches, and so a long prompt's numbers, depend on where the cache ends). |
| `FRANK_SERVER_CACHE_HUGEPAGE`<br>(default on, Linux) | `1`, `0` | A new prompt-cache state buffer of 64 MiB or more is faulted in as 2 MiB transparent huge pages (madvise) instead of 4 KiB pages: a 3.5 GiB slot state took 1.6-1.7 s to zero-fill on a Ryzen 9 3900X, about 0.4 s in huge pages.  `0`: 4 KiB pages. |

### FW1 K1's and M4's GEMMs from frankenstein-wmma

Only in a build configured with `GGML_HIP_FRANK_WMMA_DIR` ([BUILD.md](BUILD.md#frankenstein-wmma-code-objects)); without
it the three switches do nothing.

| variable | values | what it does |
|---|---|---|
| `FRANK_KQ_BLAS_EXT_FRAG`<br>(default on with one gfx1201 and K1 `fp8`) | `1`, `0` | K1 `fp8`'s GEMMs (and, from FW1 v2, M4's) on frankenstein-wmma's fp8 kernel, the weights (converted at each prefill, as before) and the activations written in its fragment layout, so its main loop reads them without LDS.  The same bits as hipBLASLt where hipBLASLt runs the split the kernel reproduces; at some batch sizes that are not a multiple of its tile (e.g. M=48, N=1601) hipBLASLt picks another solution and the last bits differ.  From FW1 v5 it takes every such GEMM without asking hipBLASLt; where hipBLASLt would split K, the split-K kernel (`frank_v2_gsu.co`) does the same split in one launch (the log names each such shape once; without that kernel those shapes stay on hipBLASLt).  Before v5 it took only the shapes where hipBLASLt itself would run one of the solutions the kernel reproduces, in one piece.  Prefill +2.6 to +2.9 % with `FRANK_KQ_BLAS_EXT_GLU` (UD-Q4_K_XL, 8K / 32K / 110K).  From FW1 v8 `1` also works with several gfx1201 devices (each loads its own copy of the kernels), so a model split over them computes as on one; with more than one device visible the default stays off.  `0`: hipBLASLt for every K1 GEMM. |
| `FRANK_KQ_BLAS_EXT_GLU`<br>(default on with `FRANK_KQ_BLAS_EXT_FRAG`) | `1`, `0` | A SwiGLU FFN's (from FW1 v10 also a GeGLU FFN's, `frank_v2_geglu.co`) gate and up matmuls and the GLU as one GEMM (gate and up rows interleaved), whose last step writes the GLU output and the down projection's channel maxima: the same bits as the two GEMMs and the GLU kernel, and one GEMM output less to write and read.  With MXFP4 gate and up (M4, FW1 v2) the channel maxima also give the down projection's batch maximum, so that pass is left out (the same scale).  Gemma 4 12B (GeGLU): prefill time -2 to -4 %.  `0`: off. |
| `FRANK_BF16_GLU`<br>(default on, one or several gfx1201) | `1`, `0` | From FW1 v9: a SwiGLU FFN whose gate and up weights are BF16 runs as one GEMM (`frank_bf16_glu_f32.co`) that writes the GLU output, instead of two hipBLASLt GEMMs and the GLU kernel.  The same bits; taken where hipBLASLt would run the kernel it is made from (rows of at least 4096 columns, weights of at least 39M elements, 96 to 8192 tokens a batch), otherwise the three run as before.  Mistral-7B in BF16: prefill +4.3 % at 8K.  `0`: off. |

### C0001, C0002, C0004, C0006, C0007 and C0008 defaults and three checks

Three defaults of code that is not ours, set to the values the measurements use, and three checks.  Each variable set by
you wins; `FRANK_ALL=0` keeps RB's or official llama.cpp's default for the variable you leave unset, and the behavior
before C0004.  C0006 and C0008 have no switch.

| variable | values | what it does |
|---|---|---|
| `HSA_USERPTR_FOR_PAGED_MEM`<br>(ROCm's; `0` by default here on Linux, C0001) | `0`, `1` | Set before the runtime starts.  `0`: pinned host buffers are allocated by the driver and stay put, so swapping or compaction no longer stops the process's GPU queues ([README](README.md#run-and-switches)).  Not on Windows. |
| `GGML_COMPUTE_BUFFER_MARGIN_PCT`<br>(RB's; `5` by default here, C0002) | a percentage | The margin added to the HIP compute buffer (RB: 10). |
| (none; C0004) | | A request to continue an empty final assistant message is rejected with 400, as one with tool calls is.  `FRANK_ALL=0`: rendered as upstream (the prompt then ends with no assistant header). |
| (none; C0006) | | Official llama.cpp's memory-range check of a fusion window also checks a leaf in the compute buffer (a scheduler copy of a host weight under op offload), whose memory may already belong to a later node's output: such a window is not fused, as RB's own check decided.  A weight leaf is skipped as before. |
| (none; C0008) | | Official llama.cpp fuses a chain of ADD (or MUL) nodes into one kernel.  When an operand's memory partly overlaps the chain's output, the chain is left unfused, because the kernel would read what it is writing.  A chain whose first input is the output itself stays fused. |
| `GGML_CUDA_CONVERT_SCRATCH`<br>(official llama.cpp's; off by default here, C0007) | `1`, `0` | Official llama.cpp reserves room in the compute buffer for the Q8_1 rows an RMS norm times its weight writes for the matmuls that read it (its #34122).  Here this repository's fused kernels write those rows, so the room is not reserved and the compute buffer is laid out as before.  `1` or `FRANK_ALL=0`: reserved, as in official llama.cpp. |

### G1-G6 outside the inference steps

G4 (several GPUs), G5 (the server's scheduling) and G6 (the KV window) are rdna-boosts code; their switches keep its names
and are in [SWITCHES-RB.md](SWITCHES-RB.md) (Multi-GPU, Server, KV cache).

| variable | values | what it does |
|---|---|---|
| `--no-model-scan`, `--no-chat-template-scan`, `--chat-template-trust SHA256[,...]`<br>(command-line options, G1; both scans on) | | Before a model loads, its file is scanned for data its loader never reads, and its templates (the chat template, a tool-use template and a text-to-speech template) for commands, links and hidden instructions; a finding stops the load (one in the text-to-speech template is only logged).  The options turn a scan off, or skip the template scan for a template whose exact bytes you have reviewed (its sha256).  Their environment forms are llama.cpp's `LLAMA_ARG_MODEL_SCAN`, `LLAMA_ARG_CHAT_TEMPLATE_SCAN`, `LLAMA_ARG_CHAT_TEMPLATE_TRUST`. |
| `FRANK_SERVER_TOOL_TEXT`<br>(default on, G2) | `1`, `0` | A special-token string (`<\|im_end\|>`, `</tool_call>`, `<think>`, ...) in a tool result or a tool call's arguments, and a control-token string in assistant text (unless `--special`), stays text: it cannot end the tool result or forge a turn.  The model reads the same characters; a request without such strings is tokenized as before.  Where the marks cannot reach the tokenizer (a multimodal prompt, a vocab that is not byte-level BPE, a template that rewrote them) the string is broken with a space after its first character.  `0`: off. |
| `GGML_CUDA_WDDM_FREE`<br>(RB's; default on, Windows, G3) | `1`, `0` | The free VRAM llama.cpp sees is the smaller of HIP's figure (this process only) and WDDM's (every process).  `0`: HIP's figure. |

## Turning everything off

`FRANK_ALL=0` (exactly `0`): every switch above that you leave unset defaults to off, so every part that changes values
or the order of work is off; a switch you set still wins (`FRANK_ALL=0 FRANK_FA_FP8=1` turns on F8 alone).  It also turns
off the shared KQ block table (`FRANK_FA_KQ_BLOCKS_REUSE`), this repo's grid-stall padding (`FRANK_GRID_STALL_PAD`), the
prompt cache in the background (`FRANK_SERVER_CACHE_ASYNC`), and this repo's own code in place of RB's (`FRANK_OWN_KVW`,
`FRANK_OWN_GDN`, `FRANK_OWN_FUSE`, [below](#ab-switches-normally-unset)), so official llama.cpp's paths (for the small
kernels, the ones they stand in for) run there.  What stays on is
bit-identical: the fused kernels and A/B switches listed below, the checkpoint copies in the background, the state copies
in bands, the pinned pools, and `FRANK_FAST_TOPK`, `FRANK_TQ`, `FRANK_TQ_FUSE`,
`FRANK_FUSE_GDN_NORM_GATE_SILU`, `FRANK_LAYER_INP_EARLY`, `FRANK_KQ_MASK_DERIVED_REUSE`,
`FRANK_BACKEND_SAMPLER_RESERVE_ONCE`, `FRANK_SERVER_TOOL_TEXT`, `FRANK_SERVER_SPEC_CKPT_DEVICE`,
`FRANK_SERVER_CACHE_HUGEPAGE`, `FRANK_FUSE_OFFICIAL`, `FRANK_FA_BAND_SKIP`, `FRANK_RS_MOVED_OUT_ROLLBACK`,
`FRANK_DFLASH_INGEST_TAIL`.  RB's own defaults (`GGML_CUDA_GRAPH_MAX_TOKENS` and the others in [RB](#rb-the-rdna-boosts-code))
stay as they are.  `FRANK_FA_Q8R` stays on too, but only acts on a `q8_0r` cache, which the rdna-boosts code alone does
not have.  With a `q8_0` cache and every group off, the server gives the same text as official llama.cpp with only the
rdna-boosts code of these patches (three ERP-style conversations, 2026-12-14, again on 2026-12-21 after the RB parts
moved into the groups, and on 2026-12-25 on official llama.cpp `830f776cd`).

## Tuning (normally unset)

| variable | default | what it does |
|---|---|---|
| `FRANK_KQ_BLAS_ALGOS` | built-in list on gfx1201 | K1 `f16` only: how hipBLASLt algorithms are picked.  `def.gfx1201v1`: the built-in gfx1201 list (refused on other GPUs, where the default is `tune`).  `K1a2.<...>`: reuse a table the log printed earlier.  `tune`: time the candidates at startup (about 9 s; the choice, and so the output, can change between runs).  `0`: hipBLASLt's own first choice.  The log prints the table in use as `FRANK_KQ_BLAS_ALGOS=K1a2.<...>`. |
| `FRANK_MXFP4_ALGOS` | built-in gfx1201 fp8 list | Every fp8 GEMM (K1 `fp8` and M4).  `heur`: hipBLASLt's first choice.  `timed`: time the candidates on the first full batch (can change between runs; turns the residual ADD into the GEMM off). |
| `FRANK_KQ_BLAS_CHUNK_MB` | `0` (whole) | K1 `f16` only: converts weights in pieces of that many MB.  Saves little VRAM; prefill gets slower and the output changes.  Not recommended. |
| `FRANK_KQ_BLAS_MIN_T` (384; f16: 640, at least 256), `FRANK_KQ_BLAS_OWN_MIN_T` (128), `FRANK_MXFP4_MIN_T` (64), `FRANK_FA_FP8_MIN_T` (32), `FRANK_FA_FP8_MIN_KV` (512), `FRANK_PP_TAIL_MIN` (384), `FRANK_FA_BAND_SPLIT_MIN_KV` (8192), `FRANK_FA_BAND_LOWGQA_MIN_KV` (4096), `FRANK_FA_BAND_LOWGQA_MIN_W` (6), `FRANK_FA_BAND_LOWGQA_MIN_W_LONG` (4 from `FRANK_FA_BAND_LOWGQA_LONG_KV`, 12288) | in brackets | The smallest batch (tokens) or KV length each path takes.  K1's applies to weights of 20M elements or more (smaller ones: at least 1024). |
| `FRANK_KQ_BLAS_OWN_SHAPE` | unset | The own f16 GEMM: `TMxTN/WMxWN`, with `a2` for two activation stages, fixes the block shape to one of the built shapes (e.g. `4x4/4x2a2`: 256 tokens × 128 weight rows in 8 waves); unset: chosen by the batch size (diagnostics). |
| `FRANK_KQ_BLAS_TAIL_N` (256), `_TAIL_MIN_CTX` (`auto`), `_TAIL_BUDGET` (4.5) | in brackets | `FRANK_KQ_BLAS_TAIL`: the tail's length (under 384, so K1 does not take it); the prompt length it starts at; the cost limit of `auto` in percent. |
| `FRANK_FA_FP8_QB` | `4` | F8, head 256: how many 16-token groups of a block share one K / V tile (`2` or `4`; anything else 1).  Bit-identical. |
| `FRANK_FA_Q8R_SPLIT` | `24` | `q8_0r` kernel: KV splits per head.  Another value gives other split points, so other numbers. |
| `FRANK_HEAD_INT2_R` | `512` | Candidates recomputed exactly per column (16-4096). |
| `FRANK_DFLASH_ADAPTIVE_COST` (0.035; 0.018 with `q8_0r`), `_JUMP` (0.08; 0.04), `_JUMP_ROWS` (5; 6) | in brackets | The adaptive width's cost model: the cost of one more verified position as a fraction of a step; the extra cost from `_JUMP_ROWS` rows at 110K, scaled with the context. |
| `FRANK_STEP_KV_HEADROOM` | `1024` | With the loop and a `q8_0r` cache: verify graphs span that many free cells past the used ones, so the loop runs longer before handing back to the host.  `0` = off. |
| `FRANK_FA_BAND_H128_MIN_WORK` | `20000` | 128-dim heads: the decode / verify band takes a layer once its KV cells times the passes it saves reach this (the crossover measured on gfx1201 sits at 16-25K); `FRANK_FA_BAND_WMMA_H128=1` takes every shape. |
| `FRANK_GDN_CHUNKED` | the dispatch's rules | `0`: Gated DeltaNet prefill on the sequential kernel only (exact, slower); any other value: chunked wherever the rules allow it. |

## A/B switches (normally unset)

Each turns off one bit-identical change (or, for the M4 `fp8` mode, sets an experiment); `0` gives the earlier code path
with the same output, for comparisons: `FRANK_FA_FP8_CONV`, `FRANK_FA_FP8_COMBINE4`, `FRANK_FA_Q8R_SW` (`2` = two
staging warps), `FRANK_KQ_BLAS_SHARE`, `FRANK_KQ_BLAS_DIRECT`, `FRANK_KQ_BLAS_DIRECT_B32`, `FRANK_KQ_BLAS_DIRECT_NVFP4`,
`FRANK_MXFP4_SHARE`, `FRANK_MXFP4_AMAX` /
`FRANK_MXFP4_CONV` (`row` = the older kernel), `FRANK_FUSE_CONT_GATE_F32`, `FRANK_GDN_CONV_NORM_INPLACE`,
`FRANK_GDN_BF16_IN`, `FRANK_NORM_PAIR_WAVE`, `FRANK_NORM_ROWS_ROPE_FWHT`, `FRANK_ROPE_FWHT_WAVE`,
`FRANK_DFLASH_CONV_FUSED`, `FRANK_RMS_Q8_1_REGS`, `FRANK_STEP_ONE_STREAM`,
`FRANK_STEP_GRAPH_WIDE`, `FRANK_STEP_SLAB` (on whenever the loop is), `FRANK_SPEC_TRIGGER_STOP` (follows the loop),
`FRANK_SERVER_CKPT_ALIGN_NEXT`, `FRANK_KQ_MASK_DERIVED_REUSE` (a hybrid model's graph that reads the derived
KQ mask is reused as a plain model's is), and the parts of the own KV store and Gated DeltaNet convolution:
`FRANK_KVW_NORM_ROPE`, `FRANK_KVW_MROPE`, `FRANK_KVW_ROT`, `FRANK_KVW_ROT_WRITE`, `FRANK_KVW_ROPE_SET_ROWS`,
`FRANK_KVW_PLAIN_V`, `FRANK_KVW_QK_PAIR`, `FRANK_KVW_VNORM` (Gemma 4), `FRANK_GDN_CONV_FUSION` (the family: no direct convolution and no convolution
store), `FRANK_GDN_CONV_VERIFY`, `FRANK_GDN_CONV_REPLAY`, `FRANK_GDN_CONV_SNAP`, `FRANK_GDN_CONV_DECODE`,
`FRANK_GDN_CONV_NORM`, `FRANK_GDN_CONV_STORE`.  `FRANK_MXFP4_CFG` and `FRANK_MXFP4_SPLITK` are experiments of M4's `fp8`
mode.  Do not set `FRANK_SLAB_SYNC=0`: it is racy (A/B only).

Three parts are this repo's own code in place of RB's (with the same bits as RB's had); RB's versions are gone, and with
the own part on, a set `GGML_CUDA_*` switch of theirs logs that it has no effect
([SWITCHES-RB.md](SWITCHES-RB.md#changed-by-this-repository)).  For these three, `0` (or `FRANK_ALL=0`) runs the path
their row names.  The last row chooses whether official llama.cpp's fusion matchers run:

| variable | what it does |
|---|---|
| `FRANK_OWN_KVW` (on) | The K / V cache-write fusions: the Q / K RMS norm and RoPE kernels with or without the KV rotation and the K / V cache rows, their graph matching, and the `q8_0` / `q8_0r` cache-row write.  `0`: official llama.cpp's paths (its norm + rope fusions or separate launches, SET_ROWS on its generic kernel). |
| `FRANK_OWN_GDN` (on) | The Gated DeltaNet prefill dispatch (which kernel takes which batch), the Gated DeltaNet convolution kernels and their matching.  `0`: official llama.cpp's sequential kernel for every batch (exact, slower prefill) and the unfused convolution chain. |
| `FRANK_OWN_FUSE` (on) | The fused small kernels (an RMS norm or a gated product writing the next matmul's Q8_1 rows, the Gated DeltaNet gate / beta pair, the narrow-row norm) and the per-graph Q8_1 activation cache.  `0`: the kernels they stand in for, with the same bits; the RMS norm with Q8_1 rows and the verify band's gate / beta as unfused ops. |
| `FRANK_POST_NORM` (on) | Models with post norms (Gemma 2 / 3 / 4): a post norm, the residual ADD (and Gemma 4's layer scalar) and the next norm in one launch, the same bits; at 1-8 tokens with the next matmuls' Q8_1 rows, in prefill with the channel maxima of the K1 matmul behind it.  `0`: separate launches; `2`: on, with one log line per form.  Off with `FRANK_OWN_FUSE=0` too. |
| `FRANK_GLU_Q8` (on) | At 1-8 tokens a GLU (SwiGLU, GeGLU, ReGLU) whose only reader is a quantized matmul writes that matmul's Q8_1 rows instead of its F32 output, the same bits.  `0`: the GLU, then the conversion by the matmul; `2`: on, with one log line.  Off with `FRANK_OWN_FUSE=0` too. |
| `FRANK_FUSE_OFFICIAL` (on) | Official llama.cpp's fusion matchers run after this repo's own (where none of ours matched).  `0`: not tried; what they would fuse runs unfused.  Its Gated DeltaNet chain fusions (its #33868 / #34076) never run, so this repo's own Gated DeltaNet fusions keep the graph they match. |

`FRANK_FA_OWN` (on) chooses the flash-attention kernels.  On: this repository's copy of the official kernels with RB's
changes (`fattn-own*.cu`) takes every op except an attention bias, the kv_rows form, the 576 head (MLA) and the ops its
kernel choice gives the vec kernel, which the official kernels (`fattn.cu`) take.  The K / V types the copy has
instances for are a build option, `FRANK_FA_TYPES` ([BUILD.md](BUILD.md#build-options)).  `0`: the official kernels take
every op, with other numbers; RB's flash-attention switches ([RB](#rb-the-rdna-boosts-code)) then have no effect, the
derived KQ mask stays off (its probe fails) and the 9-16 row halves (`FRANK_FA_BAND_SPLIT`) do not run.  J1's `q8_0r`
kernel and F8 run either way.  `FRANK_ALL=0` leaves it on: the all-off set is official llama.cpp with RB, and RB's
changes to the kernels are in the copy.

## Diagnostics (normally unset)

| variable | what it does |
|---|---|
| `FRANK_KQ_BLAS_F16_SET=<list>` (`FRANK_KQ_BLAS_F16_SET_OWN=0`: hipBLASLt only) | For measurements: with K1 `fp8`, the K1 matmuls of the weights in the list run in f16 (the same token thresholds), as `FRANK_KQ_BLAS_OUT16` does for the output projections.  A comma-separated list of groups and name parts: `state` (the keys and values, Gated DeltaNet's q / k / v and gates: what generation reads back from the prompt), `state-noab` (without the gates), `out` (the output projections, the same as `FRANK_KQ_BLAS_OUT16=1`), or a part of a weight's name (`blk.53.`, `ffn_down`).  The log lists the weights it takes. |
| `FRANK_KQ_BLAS_LOG=1` (`2`: with timings) | One line per GEMM shape with its algorithm: K1 and every fp8 GEMM, M4's too. |
| `FRANK_MXFP4_LOG=1` | Per MXFP4 weight on first use: the blocks outside the exact fp8 range (synchronizes). |
| `FRANK_KQ_BLAS_CHECK=1` | Every weight conversion also runs the reference kernel and logs differing bytes (slow). |
| `FRANK_KQ_BLAS_EXT_CHECK=1` (`2`: no non-finite value and max \|diff\| ≤ 1e-5 max \|ref\|) | FW1: the first call of every GEMM shape and token count also runs the hipBLASLt path into scratch and compares (for the GLU GEMM: the two GEMMs and the GLU kernel, outputs and channel maxima), and logs the result.  On a mismatch the reference's result is used, and a plain GEMM's shape goes back to hipBLASLt for the rest of the run. |
| `FRANK_KQ_BLAS_EXT_CO=<code object>` (`_SHAPES=<M x K list>`, `_GLU_CO=<code object>`, `_FRAG_BLT=<M x K list>` or `auto`) | FW1, for comparing GEMM kernels in a real prefill (frankenstein-wmma's `docs/ABI.md`): the GEMMs of the listed weight shapes from a kernel in that file instead of hipBLASLt, the GLU GEMM from a file, the listed shapes kept on hipBLASLt in the fragment mode (`auto`: the rule before v5, which asks hipBLASLt and keeps on it every shape it would split or run on another solution).  Also without the embedded kernels. |
| `FRANK_KQ_BLAS_EXT_SPLIT=0` | FW1: one pass over K where hipBLASLt would split it, instead of the split-K kernel (other bits; for measurements). |
| `FRANK_FA_FP8_CONV_CHECK`, `FRANK_FA_FP8_ATTN_CHECK`, `FRANK_FA_FP8_COMBINE_CHECK`, `FRANK_FA_Q8R_COMBINE_CHECK`, `FRANK_FUSE_CONT_GATE_CHECK`, `FRANK_NORM_PAIR_WAVE_CHECK`, `FRANK_NORM_ROWS_ROPE_CHECK`, `FRANK_SSM_GATE_CHECK` | `1`: the fused or faster kernel is compared, bit for bit, with the one it replaces (testing only, slow). |
| `FRANK_GDN_CONV_NORM_DEBUG`, `FRANK_RS_ANCHOR_DEBUG` | `1`: log why a fusion was or was not taken. |
| `FRANK_HEAD_INT2_CHECK=1` (`_CHECK_K`, 16) | Every int2 head call also computes the exact logits and logs, every 64 calls, the columns whose exact top-K was not all among the candidates (with `GGML_CUDA_DISABLE_GRAPHS=1`). |
| `FRANK_STEP_AUDIT=1` | With the loop on, the device-side acceptance is always re-run for greedy host steps and compared (a mismatch is logged).  `1` also has the device write each host step's inputs for the step slab to compare, logs the counts every 64 steps, and works with the loop off. |
| `FRANK_STEP_DEBUG=1` (`2`, `3`: more) | The loop's bound inputs, hand-backs and run counts (WARN level).  Without it, a lasting reason the loop does not run (the drafter, a sampler) is logged once at INFO; `2` logs every reason, also the ones that come and go between steps (the prompt being processed, a pending draft). |
| `FRANK_FA_KQ_BLOCKS_CENSUS=1` | Logs, per GPU context when it is freed, how often the KQ block table was built, reused and declined. |
| `FRANK_OWN_KVW_PARTS=<mask>`, `FRANK_OWN_GDN_PARTS=<mask>`, `FRANK_OWN_FUSE_PARTS=<mask>` | Narrow an own part to some of its pieces, to bisect a difference (KVW: 1 rotation kernels, 2 plain norm and RoPE kernels, 4 cache-row write, 8 matching; GDN: 1 dispatch, 4 convolution matching and kernels; FUSE: 1 norm → Q8_1, 2 gated product → Q8_1, 4 gate / beta, 8 narrow-row norm, 16 Q8_1 cache).  The log prints the mask in use. |
| `FRANK_GDN_TAIL=0` | Tests only: the chunked Gated DeltaNet batch keeps no sequential tail (a rollback into such a batch would read a slot nothing wrote). |
| `FRANK_KVW_DEBUG=1`, `FRANK_GDN_CONV_DEBUG=1` | One line per fused form and shape (KVW), or why a Gated DeltaNet convolution was or was not fused. |
| `FRANK_FUSE_OFFICIAL_TRACE=1` | One warning per distinct op chain an official matcher took. |
| `FRANK_GDN_OFFICIAL_FUSE=1` | The A / B arm of official llama.cpp's Gated DeltaNet chain fusions (conv history, conv state, the prologue): their vetoes lifted and official llama.cpp's graph-optimize gathers run.  With `FRANK_OWN_GDN_PARTS=1` (this repo's convolution off) it compares the two; on Qwen3.8-27B (one GPU, DFlash2) this repo's was 2.5-3.5 % faster in prefill and 3 % per decode step, the texts the same (again on official llama.cpp `830f776cd`, whose fusions had changed). |
| `FRANK_FUSE_GDN_NORM_GATE_CENSUS=1`, `FRANK_TQ_CENSUS=1`, `FRANK_SERVER_TOOL_TEXT_CENSUS=1` | Counts: the norm-gate decisions and the TQ paths per GPU context when it is freed; one tool-text line per request. |
| `FRANK_FAST_TOPK_SELFCHECK=1` (`2`: control arm) | The exact top-k fast path is checked against a full-vocabulary pass and a mismatch is logged; `2` swaps the two best tokens so the check must fire.  `FRANK_FAST_TOPK_CENSUS=1`: per sampler, how many samples took the fast path. |
| `FRANK_GRID_STALL_PAD_DEBUG=1` | One line per padded or refused launch, naming the site. |
| `FRANK_SHARE_SLOT_REV=0` | The rollback's slot-reverse constant of the Gated DeltaNet convolution store is built per layer again instead of once per graph and device (the same values; for an A/B or a bisect). |

## Old names

Before 2026-11 (llama-cpp-overdoing, patches 0001-0015) the switches were named `GGML_LF_*`, `GGML_CUDA_*` and `LLAMA_*`:
the same name after the prefix became `FRANK_*` (`GGML_LF_KQ_BLAS` → `FRANK_KQ_BLAS`, `GGML_CUDA_MMVK` → `FRANK_MMVK`,
`LLAMA_RS_ANCHOR` → `FRANK_RS_ANCHOR`, `GGML_LF_ALL` → `FRANK_ALL`).  An old name is no longer read; the server warns at
startup when one is set.

On r327 (2026-11-21) `FRANK_GRAPH_MAX_TOKENS` → `GGML_CUDA_GRAPH_MAX_TOKENS` (RB's now; the server warns when the old one
is set).  Removed with what they switched (the server warns when one is set): 6g's `FRANK_KQ_BLAS_GLU16` and
`FRANK_KQ_BLAS_GLU16_ALGOS`, and `FRANK_GDN_NORM_SILU_FP8` / `_DEBUG` (the Gated DeltaNet output norm and SiLU gate kernel
that wrote fixed fp8 activations).

On J2 v10 (2026-11-22) `FRANK_KQ_BLAS_OWN_BMF` and `FRANK_KQ_BLAS_OWN_TN` are no longer read (no warning): the rewritten
own f16 GEMM takes `FRANK_KQ_BLAS_OWN_SHAPE` instead.

On J2 v13 (2026-11-24) `FRANK_KQ_BLAS` takes `fp8b` (above) and `FRANK_KQ_BLAS_OWN` takes Q8_0 weights too.  The norm lock
(K1 fp8's fixed scales of the normalized inputs, called 6d before) is removed with its switches, and the server warns
when one is set: `FRANK_KQ_BLAS_FIXED`, `_FIXED_N`, `_FIXED_MIN_B`, `_FIXED_MIN_T`, `_FIXED_MARGIN`, `_FIXED_KEEP`,
`_FIXED_PRODUCER`, `_FIXED_NOF32`.  Every K1 batch takes its own scales, as `FRANK_KQ_BLAS_FIXED=0` did (why:
[STRUCTURE.md](STRUCTURE.md#lossy-parts)).

On 2026-12-14 the switches that kept the names they had while rdna-boosts carried those parts (R0004-R0028 and two
earlier pull requests) are `FRANK_*` names again, and the server warns when an old name is set:
`GGML_CUDA_FA_KQ_BLOCKS_REUSE` / `_CENSUS` → `FRANK_FA_KQ_BLOCKS_REUSE` / `_CENSUS`, `GGML_CUDA_FUSE_GDN_NORM_GATE_SILU` /
`_CENSUS` → `FRANK_FUSE_GDN_NORM_GATE_SILU` / `_CENSUS`, `GGML_CUDA_TQ`, `_TQ_CENSUS`, `_TQ_FUSE` → `FRANK_TQ`,
`FRANK_TQ_CENSUS`, `FRANK_TQ_FUSE`, `GGML_HIP_FA_BAND_H128_MIN_WORK`, `GGML_HIP_FA_BAND_WMMA_H128` →
`FRANK_FA_BAND_H128_MIN_WORK`, `FRANK_FA_BAND_WMMA_H128`, `GGML_CUDA_FA_BAND_SKIP` → `FRANK_FA_BAND_SKIP`,
`GGML_LF_FAST_TOPK`, `_CENSUS`, `_SELFCHECK` → `FRANK_FAST_TOPK`,
`FRANK_FAST_TOPK_CENSUS`, `FRANK_FAST_TOPK_SELFCHECK`, `LLAMA_BACKEND_SAMPLER_RESERVE_ONCE`,
`LLAMA_KQ_MASK_DERIVED_REUSE`, `LLAMA_LAYER_INP_EARLY`, `LLAMA_DFLASH_INGEST_TAIL`, `LLAMA_RS_MOVED_OUT_ROLLBACK` →
`FRANK_` and the same, `LLAMA_SERVER_CACHE_HUGEPAGE`, `LLAMA_SERVER_SPEC_CKPT_DEVICE`, `LLAMA_SERVER_TOOL_TEXT`,
`_CENSUS` → `FRANK_SERVER_` and the same.  The `GGML_CUDA_*` switches of the RB code that `FRANK_OWN_KVW` /
`FRANK_OWN_GDN` replace are no longer read; with the own part on, a warning names the `FRANK_*` switch
([SWITCHES-RB.md](SWITCHES-RB.md#changed-by-this-repository)).

Also no longer read, each with a warning when set: `FRANK_PP_TAIL_N`, `_N_MIN_CTX`, `_N_BUDGET` and `_N_OWN` (the prompt tail is
`FRANK_KQ_BLAS_TAIL` and its `_N`, `_MIN_CTX`, `_BUDGET`), `FRANK_GDN_CONV_PRE_VIEW`, `GGML_CUDA_FA_Q8R_FAST`, and rdna-boosts'
`LLAMA_SERVER_PREFILL_CHUNK` / `LLAMA_ARG_INTERACTIVE_BATCH_SIZE`.

On 2026-12-20, with the parts they switched back to official llama.cpp, `LLAMA_SERVER_PREFILL_DUTY` (C0003's default, the
prefill duty) and `LLAMA_MTP_DEV_ROWS` are no longer read; the server warns when one is set.

With the base `830f776cd` (J2 v24.1) `FRANK_GLU_INPLACE` (`GGML_GLU_INPLACE` before 2026-12-14) is gone: official llama.cpp computes a GLU in
place itself (#34944), and has no switch for it.

## RB the rdna-boosts code

RB's own switches keep rdna-boosts' names; every one of them, what it does and which defaults this repository changes:
[SWITCHES-RB.md](SWITCHES-RB.md).  The ones closest to this repository's parts:

| variable | what it does |
|---|---|
| `GGML_CUDA_FA_STAGE_MAX_MB` | Cap (MiB) of the flash-attention F16 staging copy, which only grows.  Where F8 runs (every GPU RDNA4) and the variable is unset, J1 sets it to 1: the batches F8 does not take (9-31 tokens) then read the cache directly, with the same result and speed, and the copy (about 1.2 GB at 240K context; on Windows it ends up in shared memory) is never made.  An explicit value still wins; `0` means no cap. |
| `GGML_CUDA_GRAPH_MAX_TOKENS` | The most tokens a batch may have and still be captured as a HIP graph: 16 here (J6; RB's own default is 8), so 9-16-token verify batches (two slots, n-gram drafts) and prefill ubatches are replayed too.  J6's loop captures its step graphs above that. |
| `GGML_CUDA_FA_MASK_SKIP` | The flash-attention kernels skip 256-cell KV groups that every query row of a tile masks (on; `0` turns it off, for the `q8_0r` kernel too).  `FRANK_FA_BAND_SKIP` needs it. |
| `LLAMA_KV_ROWS_DISABLE` | With `--kv-unified`, `0` asks for official llama.cpp's K/V-rows attention (each sequence reads only its own cells), after a probe; unset or any other value keeps the dense mask (official llama.cpp's default is the other way round).  On an AMD GPU no flash-attention kernel reads the rows form (this repository's kernels leave it to the official ones, which take it on NVIDIA only), so the probe declines it there and the dense mask stays.  While J6's loop (`FRANK_STEP_LOOP`, by default with one ROCm GPU and a DFlash2 draft model) or its step slab (`FRANK_STEP_SLAB`) is on, this repo keeps it off without a probe, since they use the dense mask, and logs it. |
| `LLAMA_DFLASH_DEV` | With a DFlash draft the target model's features stay on the GPU (on by default).  `0` forces the host path. |
| `LLAMA_DEVICE_INPUT` | The input layer on the GPU.  Presence-only (any value, even `0`, turns it on); unset, it follows the GPU-resident loop (J6), which needs it. |
| `LLAMA_STATE_ASYNC`, `LLAMA_STATE_ASYNC_MAX_MIB` | State copies through a pinned stage (on); with J7 the second is the band size of a large state's copy (256 MiB). |
| `GGML_CUDA_GRID_STALL_PAD` | The empty blocks against the gfx1201 grid stall for RB's own launches (mul_mat_vec_f, the k-split matvec; on).  This repository's launches read `FRANK_GRID_STALL_PAD` ([J3](#j3-decode--verify)). |

## Related, not from this repo

| variable | what it does |
|---|---|
| `HIPBLASLT_TENSILE_LIBPATH` | hipBLASLt's own: where its kernels are.  Not needed when they are where hipBLASLt looks (on Windows, a `gfx1201` folder next to `llama-server.exe`): [BUILD.md](BUILD.md#pitfalls). |
| `HIP_VISIBLE_DEVICES` | HIP's own: which GPUs the program sees.  K1's default needs every visible GPU to be a gfx1201, J3's int2 draft head and J6's loop one GPU ([README](README.md#run-and-switches)). |
| `HSA_USERPTR_FOR_PAGED_MEM` | ROCm's own, Linux.  C0001 sets it to `0` by default ([above](#c0001-c0002-c0004-c0006-c0007-and-c0008-defaults-and-three-checks)): ROCm then allocates pinned host memory (`hipHostMalloc`, the `ROCm_Host` buffers) through the driver instead of as pageable pages registered with the GPU, which the kernel may swap out or move, stopping every GPU queue of the process until the page is back.  See the [README](README.md#run-and-switches).  Not needed on Windows. |
