# Switches

Written with Claude (AI).  Every switch is an environment variable, read once when `llama-server` starts.  **Everything is on by default** except the parts
marked opt-in: set a part's variable to `0` to turn it off, or `FRANK_ALL=0` for every part that changes values or the order of work
([below](#turning-everything-off)).  An on / off switch reads any number but `0` as on, and `0`, an empty value or text as off, unless its row says otherwise.
What the parts are: [STRUCTURE.md](STRUCTURE.md); the lossy ones and their KLD: [STRUCTURE.md](STRUCTURE.md#lossy-parts); the command the measurements use:
[REPRODUCE.md](REPRODUCE.md).

## Main switches

### J1 attention

| variable | values | what it does |
|---|---|---|
| `FRANK_FA_FP8`<br>(on, RDNA4) | `1`, `0` | **Lossy.**  Prefill flash attention in fp8, from a `q8_0` cache (head 64 / 128 / 256) or a `q8_0r` one (head 256): batches of 32 tokens or more over 512 or more KV cells, 1-8 query heads per KV head.  Where it runs, `GGML_CUDA_FA_STAGE_MAX_MB` defaults to 1 ([RB](#rb-the-rdna-boosts-code)). |
| `FRANK_FA_FP8_G16`<br>(on, RDNA4) | `1`, `0` | **Changes values, toward the exact attention.**  The same kernel for 128-dim heads with 16 query heads per KV head (Muse-Glimmer's global layers) and an `f16` or `q8_0` cache, with int8 scores, on batches that read `FRANK_FA_FP8_G16_MIN_KV` cells (12288) or more.  `0`: the f16 kernel. |
| `FRANK_FA_Q8R`<br>(on) | `1`, `0` | The decode / verify kernel of the `q8_0r` KV cache (`-ctk q8_0r -ctv q8_0r`, both together): head 256, up to 6 query heads per KV head, 1-31 rows, RDNA4.  Decoding a token and verifying it in a draft give the same numbers.  A layer it does not take keeps a `q8_0` cache and logs it.  `0`: the op runs on f16 copies of K and V. |
| `FRANK_FA_Q8R_PACKED`<br>(`1`) | `1`, `2`, `0` | Which batches of 9-31 tokens the `q8_0r` kernel takes at the start of the cache: `1` a draft's verification, `2` also a prompt's tail, `0` none (they run on f16 copies).  It matters without J6's loop. |
| `FRANK_FA_BAND_SPLIT`<br>(on) | `1`, `0` | With a `q8_0` cache: a verify batch of 9-16 rows runs as two halves through the decode / verify band, so each row gets the result a batch of up to 8 rows gives.  From `FRANK_FA_BAND_SPLIT_MIN_KV` KV cells. |
| `FRANK_FA_BAND_WMMA_H128`<br>(by the work test) | `0`, `1` | 128-dim heads with 5-7 query heads per KV head in the band: unset, once the KV cells times the passes saved reach `FRANK_FA_BAND_H128_MIN_WORK`; `0` never; `1` every shape it can take.  Other sums than the tile kernel's. |
| `FRANK_FA_BAND_H256_SPEC`<br>(on) | `1`, `0`, `3` | 256-dim heads with a plain cache (`q8_0`, `f16`, ...): while the server drafts, the band starts at 2048 KV cells (4096 with 8 or 12 query heads per KV head) instead of about 10000.  Other sums than the tile kernel's.  `3`: also outside llama-server (llama-bench).  A `q8_0r` cache is not affected. |
| `FRANK_FA_BAND_LOWGQA`<br>(auto) | `0`-`3` | 128-dim heads with 1-4, 8 or 16 query heads per KV head and an `f16` cache (Mistral-7B, phi-4, Llama-3-8B, Qwen3-32B, Muse-Glimmer) in the band: unset, while the server drafts, for verify batches of at least 6 rows (4 with 16 query heads) over 4096 cells ([tuning](#tuning-normally-unset)).  A token can then depend on how many drafts were verified with it.  `0` never; `1`-`3` are measurement settings (`1` always, `2` quantized caches too, `3` the unset rule outside llama-server). |
| `FRANK_FA_BAND_SKIP`<br>(on) | `1`, `0` | The band skips the KV groups every row masks.  The same output.  Needs `GGML_CUDA_FA_MASK_SKIP`. |
| `FRANK_FA_KQ_BLOCKS_REUSE`<br>(on) | `1`, `0` | The layers of one graph evaluation share the mask's block table.  The same output. |
| `FRANK_KQ_VERIFY_PACKED`<br>(on) | `1`, `0` | Verify batches and DFlash2 blocks of 9-16 rows read the packed attention mask, as smaller ones do, so J6's loop runs with drafts of 8 or more.  `0`: the derived mask from 9 rows, and no loop there. |
| `FRANK_FA_SPLIT`<br>(on, RDNA4) | `1`, `0` | How many blocks share the KV cache, by a fixed rule instead of the ROCm runtime's answer, which differs between ROCm versions.  Batches of up to 8 tokens keep the split ROCm 10.0.0 gives.  `0`: the official rule, with other last bits.  F8 and the `q8_0r` kernel have splits of their own. |
| `FRANK_FA_ASM`<br>(on, gfx1201) | `1`, `0` | With the files of [`kernel-asm/`](kernel-asm/README.md) in the build: 38 prefill attention kernels run as embedded assembly (for which caches: its README).  `0`: the compiled ones, the same output. |

### J2 prefill

| variable | values | what it does |
|---|---|---|
| `FRANK_KQ_BLAS`<br>(`fp8` when every GPU is a gfx1201; otherwise off) | `fp8`, `fp8b`, `f16`, `0` | K1, the prefill matmuls of quantized weights.  `fp8`: **lossy**, the fastest.  `f16`: KLD near the floor, slower.  `fp8b`: `fp8` with `FRANK_KQ_BLAS_TAIL=own` and `FRANK_KQ_BLAS_OWN=1`.  Batches of 384 tokens or more (1024 on weights under 20M elements); decode never reaches it.  Any other value, also `1`, leaves K1 off with a warning; an empty one counts as unset.  Set it explicitly on other GPUs. |
| `FRANK_MXFP4_DIRECT`<br>(`blaslt`, RDNA4) | `blaslt`, `0` | **Lossy.**  M4: MXFP4 weights converted exactly to fp8 for the same GEMM, from 64 tokens.  `fp8` and `f16` select older, slower kernels; any other value, also `1` or an empty one, leaves M4 off with a warning. |
| `FRANK_KQ_BLAS_FP8_KEEP`<br>(`64`) | `0`-`248` | K1 `fp8`: that many of a batch's largest activation channels get a second fp8 term for their rounding errors, which takes back about half of the fp8 error above `f16`.  `0`: off. |
| `FRANK_FP8_POW2`<br>(on) | `1`, `0` | **Changes values.**  The fp8 scales of K1, M4 and F8 are rounded up to a power of two, so the fp8 grid of a batch moves only when its largest value crosses one. |
| `FRANK_PP_TAIL`<br>(on) | `1`, `0` | The tokens a prompt ends with get their logits from a decode-sized batch, not from K1.  Batches with logits for every token are unchanged. |
| `FRANK_KQ_BLAS_TAIL`<br>(opt-in; `own` with `fp8b`) | `own`, `mmq`, `0` | **Changes values, toward K1 `f16`.**  K1 `fp8`: the last 256 tokens of a long prompt run in a batch of their own, not through fp8, so the state the reply starts from is more exact.  `own`: through the own f16 GEMM; `mmq`: through MMQ. |
| `FRANK_KQ_BLAS_OWN`<br>(opt-in; on with `fp8b`) | `1`, `0` | Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 matmuls through this repo's own f16 GEMM: with K1 `fp8` the batches of 128-383 tokens, with K1 `f16` everything from 128.  Only `1` turns it on. |
| `FRANK_KQ_BLAS_OUT16`<br>(opt-in) | `1`, `0` | **Changes values, toward K1 `f16`.**  K1 `fp8`: the attention and Gated DeltaNet output projections run in f16, where fp8 amplifies a small difference most.  Prefill is slower. |
| `FRANK_KQ_BLAS_ADD`<br>(on) | `1`, `0` | The residual ADD after a K1 or M4 matmul goes into the GEMM.  The same output. |
| `FRANK_KQ_BLAS_DIRECT_IQ`<br>(on) | `1`, `0` | K1 `fp8` converts weights of up to 3 bits (Q2_K, Q3_K, IQ1_*, IQ2_*, IQ3_*) in one step, and FW1's GLU GEMM takes them.  The converted weights are the same; a GLU in the GEMM moves values within the floor. |
| `FRANK_KQ_BLAS_PRECONV`<br>(on in a Windows build) | `1`, `0` | Improves reliability on Windows. |
| `FRANK_GDN_OWN`<br>(on) | `1`, `0` | Chunked Gated DeltaNet prefill on this repo's own kernel (128-dim heads); values differ within the floor.  `0`: the sequential kernel, exact and slower. |
| `FRANK_DRAFT_UB`<br>(`512`) | a number; `0` = no cap | Caps the draft model's ubatch: about 0.7 GiB less VRAM with `-ub 2048`. |
| `FRANK_TQ`, `FRANK_TQ_FUSE`<br>(on) | `1`, `0` | TQ1_0 / TQ2_0 weights on the GPU, bit-identical to the CPU; and their one-token graphs in fewer launches.  `FRANK_TQ=0`: the CPU runs them. |

### J3 decode / verify

| variable | values | what it does |
|---|---|---|
| `FRANK_MMVK`<br>(`2`) | `0`-`4` | Matmuls of 1 to 8 tokens on a kernel that keeps the activations in registers across several weight rows.  `2`: the matmuls that read one input go out as one launch; `1`: one launch each.  Both act only when llama-server verifies drafts, except on Q2_0 weights, which always use it; `3` is `1` and `4` is `2` without that condition.  Not bit-identical to the stock kernel; decode and verification give the same results as each other.  The log prints `mmvk on (...)`. |
| `FRANK_MMVK_EXT`<br>(`55`) | bit mask | Which weights besides Q4_K / Q5_K / Q6_K: `1` launches may mix types; `2` IQ4_XS / IQ4_NL / MXFP4 and `4` NVFP4 (their values change, [STRUCTURE.md](STRUCTURE.md#lossy-parts)); `16` large Q8_0 and `32` Q2_0 weights (the same output). |
| `FRANK_MMQ_FEW_KQ`, `FRANK_MMQ_FEW_IQ`<br>(on, RDNA4) | `1`, `0` | Matmuls of 9-16 tokens (a draft of 8 or more, or two sequences verifying together) on this repo's kernel, whose matmuls share one quantized activation: `_KQ` Q4_K / Q5_K / Q6_K / IQ4_NL / IQ4_XS, `_IQ` the types of up to 3 bits.  `0`: official llama.cpp's few-row kernel, or MMQ for the types it does not take.  Other last bits than theirs. |
| `FRANK_MMQ_FEW_FUSE`<br>(`3`) | bit mask | Fewer launches around that kernel: `1` the matmuls of one type on one activation go out as one launch, `2` the norm, gate or GLU in front writes the quantized activation.  The same output. |
| `FRANK_PAIR_FEW`<br>(on) | `1`, `0` | A gate / up pair of 9-16 tokens goes to the few-row kernel instead of RB's shared-activation MMQ pair.  Other last bits. |
| `FRANK_MMQ_FEW_OFFICIAL`<br>(off, RDNA4) | `1`, `0` | `1`: official llama.cpp's own choice of when its few-row kernel (#33411) runs, from 2 tokens and with Q8_0 too.  Off, batches of up to 8 tokens stay on the kernel that decodes one token, so a result does not depend on the batch, and Q8_0 stays on MMQ, which takes half the time (Mistral-7B Q8_0, 12 tokens: 16.5 ms a batch against 33.4). |
| `FRANK_RS_ANCHOR`<br>(on) | `1`, `0` | Gated DeltaNet models with drafts: each slot keeps two recurrent-state planes instead of one per draft token, and a partly rejected draft is replayed.  The same output, about 1 GiB less VRAM with 2 slots.  `0`, or `-sm tensor`: llama.cpp's replay. |
| `FRANK_RS_REPLAY_ALL`, `FRANK_GDN_NT`<br>(on) | `1`, `0` | With it: the state after a verify batch is not written but always replayed; the state is read and written with non-temporal hints.  The same output. |
| `FRANK_HEAD_INT2`<br>(on with one RDNA4 GPU) | `1`, `0` | The output layer of a DFlash2 or MTP draft is scored from an int2 copy, and the best `FRANK_HEAD_INT2_R` candidates are recomputed exactly.  A miss changes only that draft, never the verified output.  About 0.4 GiB of VRAM, **outside `--fit`**.  Needs mmvk.  `1` forces it with several GPUs. |
| `FRANK_FUSE_GDN_NORM_GATE_SILU`<br>(on) | `1`, `0` | The Gated DeltaNet output norm is computed inside its SiLU gate's kernel.  The same output. |
| `FRANK_GRID_STALL_PAD`<br>(on, RDNA4) | `0`, `1` | One empty block for launches whose size makes gfx1201 wait before they start.  No value changes.  RB's own launches read `GGML_CUDA_GRID_STALL_PAD`. |
| `FRANK_RS_MOVED_OUT_ROLLBACK`<br>(on) | `1`, `0` | A recurrent cell moved out of a batch's range keeps its rollback bound.  `0`: upstream's rule. |
| `FRANK_MMQ_ASM`<br>(on, gfx1201) | `1`, `0` | With the files of [`kernel-asm/`](kernel-asm/README.md) in the build: matmuls of 9-16 tokens with IQ3_S weights as embedded assembly.  The same output. |

### J4 sampling

| variable | values | what it does |
|---|---|---|
| `FRANK_REASONING_GUARD`<br>(on) | `1`, `0` | An end of turn sampled inside the reasoning becomes the reasoning's end tag (`</think>`), so the answer lands in the reply.  Nothing before that point changes.  When it fires, the model usually writes its answer again: leave room in `max_tokens`.  Needs a template whose end tag ends with one token. |
| `FRANK_FAST_TOPK`<br>(on) | `1`, `0` | When only logit biases or a penalties window act ahead of top-k, the sampler chain gets the k best tokens instead of the whole vocabulary.  The same tokens.  Without them official llama.cpp's own fast path runs, which this switch does not turn off. |
| `FRANK_BACKEND_SAMPLER_RESERVE_ONCE`<br>(on) | `1`, `0` | A backend sampler reserves the compute buffers again only when it is wider than the one before. |

### J5 speculative decoding

| variable | values | what it does |
|---|---|---|
| `FRANK_DFLASH_ADAPTIVE`<br>(on) | `1`, `2`, `0` | DFlash2 drafts each sequence's own width, from 3 to `--spec-draft-n-max`, by its acceptance and a fixed cost model.  The output does not change.  `2` logs the widths; `0`: the fixed width.  Off unless you set it when `--spec-draft-n-max` is 8 or more: a batch of 9-16 tokens costs less than one of 7 or 8. |
| `FRANK_DFLASH_SHARED_MAX`<br>(`5`) | a number; `0` = no cap | With `--spec-draft-n-max` of 8 or more: the most drafts a sequence gets while several decode together, so their batch stays within 16 tokens for two of them. |
| `FRANK_SPEC_ALIGN`, `FRANK_SPEC_ALIGN_CUT`<br>(on) | `1`, `0` | Hybrid models: sequences verifying in one batch send drafts of one length, so the batch is not split; `_CUT` cuts the longer ones. |
| `FRANK_SPEC_NGRAM_PROMPT_ONLY`<br>(on) | `1`, `0` | With `ngram-mod`: n-gram drafts come only from the sequence's current prompt, and `--spec-ngram-mod-n-min` defaults to 1.  `0`: upstream's shared table. |
| `FRANK_SPEC_BOOST`<br>(opt-in, `1` = off) | a number above 1 | **Lossy.**  With `--spec-draft-sampling coupled`, a DFlash2 draft model and a temperature above 0: a draft also stays when it would be the target's draw with its probability multiplied by the boost.  The request field `frank_spec_boost` sets it per request.  What `1.4286` does: [STRUCTURE.md](STRUCTURE.md#lossy-parts). |
| `FRANK_SERVER_SPEC_CKPT_DEVICE`<br>(on) | `1`, `0` | The target's speculative checkpoint stays in VRAM with one GPU and 512 MiB to spare; otherwise in host memory. |
| `FRANK_LAYER_INP_EARLY`<br>(on) | `1`, `0` | The layer inputs a DFlash2 draft reads are copied right after their layer: a smaller compute buffer, the same values. |
| `FRANK_DFLASH_INGEST_TAIL`<br>(on) | `1`, `0` | A DFlash draft whose every layer has a sliding window ingests only the prompt rows it can see.  The same drafts. |

### J6 step issue

| variable | values | what it does |
|---|---|---|
| `FRANK_STEP_LOOP`<br>(on with one ROCm GPU and a DFlash2 draft model) | `1`, `0` | The GPU-resident loop: a step's sampling, draft acceptance and next input are made on the device.  At a temperature above 0 it takes requests with coupled drafts; others run on the host path.  Target models with sliding-window layers (Gemma 4, Muse-Glimmer) run in it too.  The output is the host path's; with `FRANK_SPEC_BOOST` a token can change.  0.13 GiB of VRAM outside `--fit`.  Not tested with several GPUs. |
| `FRANK_STEP_LOOP_SEQ2`<br>(on) | `1`, `0` | With the loop: two sequences are verified in one step. |
| `FRANK_STEP_CHECK`<br>(on) | `1`, `0` | With the loop: the host checks every step it reads back; on a mismatch, which is logged, the host path takes over. |
| `FRANK_DEVICE_INPUT_MAPPED`<br>(on) | `1`, `0` | With the loop: the token embedding stays in pinned host memory that the GPU reads in place (0.66 GiB less VRAM on Qwen3.8-27B).  A tied embedding stays in VRAM. |
| `FRANK_SHARE_COMPUTE_BUFFERS`<br>(opt-in) | `1`, `0` | Official llama.cpp's sharing of a draft context's compute buffers with its target's: 70-80 MiB less on the 27B with DFlash2.  Never while the loop runs, whose graphs would overwrite each other. |

### J7 state between requests

| variable | values | what it does |
|---|---|---|
| `FRANK_SERVER_CACHE_PINNED`, `FRANK_SERVER_CKPT_PINNED`<br>(`100%` each) | `N%`, MiB, `N%,MiB`, `0` | Pinned host-memory pools for the prompt cache (`N%` of `--cache-ram`) and the context checkpoints, allocated at startup.  **They take host RAM**: about 13 GiB with the README's command, at most half the RAM minus 2 GiB and three quarters of the free RAM. |
| `FRANK_SERVER_CKPT_ASYNC`, `FRANK_SERVER_CACHE_ASYNC`<br>(on) | `1`, `0` | Context checkpoints are copied on a worker thread; a slot's previous prompt goes to the prompt cache while the other slots go on decoding.  The saved data is the same; a new prompt may start an iteration later, so the batches it shares, and with K1 a word, can change. |
| `FRANK_STATE_COPY_GUARD`<br>(on) | `1`, `0` | A batch that could move a recurrent cell waits for the copy that reads it.  With one or two slots it never acts. |
| `FRANK_SERVER_CKPT_ALIGN`<br>(on) | `1`, `0` | Checkpoints are made at batch starts, so a request continued from the prompt cache gives the same output as one run from scratch. |
| `FRANK_STATE_ASYNC_BANDS`<br>(on with one device) | `1`, `0` | A state above `LLAMA_STATE_ASYNC_MAX_MIB` is copied one band at a time instead of tensor by tensor.  Same bytes. |
| `FRANK_SERVER_CACHE_HUGEPAGE`<br>(on, Linux) | `1`, `0` | A new prompt-cache buffer of 64 MiB or more uses 2 MiB pages. |

### FW1 K1's and M4's GEMMs from frankenstein-wmma

In a build with `GGML_HIP_FRANK_WMMA_DIR` ([BUILD.md](BUILD.md#frankenstein-wmma-code-objects)); without it the first three do nothing, and
`FRANK_KQ_BLAS_ACT16` acts on every activation but a GLU's.

| variable | values | what it does |
|---|---|---|
| `FRANK_KQ_BLAS_EXT_FRAG`<br>(on with one gfx1201 and K1 `fp8`) | `1`, `0` | K1's and M4's fp8 GEMMs on frankenstein-wmma's kernels, with hipBLASLt's own split of K.  The same bits as hipBLASLt but at a few batch sizes that are not a multiple of its tile.  `1` also works with several gfx1201 GPUs.  `0`: hipBLASLt. |
| `FRANK_KQ_BLAS_EXT_GLU`<br>(on with the one above) | `1`, `0` | A SwiGLU's or GeGLU's gate and up matmuls and the GLU as one GEMM.  The same bits. |
| `FRANK_BF16_GLU`<br>(on) | `1`, `0` | The same for a SwiGLU with BF16 weights, where hipBLASLt would run the kernel it is made from.  The same bits. |
| `FRANK_KQ_BLAS_ACT16`<br>(on with K1 `fp8`) | `1`, `0`, `2` | An activation that only K1 reads is handed over as f16 instead of f32: divided by 8 (range ±524,032), rounded to odd.  24 MiB more memory.  Values change within the floor, so a long text can take another word at a near tie.  `2`: a slow check that logs the fp8 values that differ. |

### C0001, C0002, C0004, C0006, C0007 and C0008 defaults and three checks

A value you set wins.  C0004, C0006 and C0008 have no switch of their own ([STRUCTURE.md](STRUCTURE.md#c0001-c0002-c0004-c0006-c0007-and-c0008-defaults-and-three-checks)).

| variable | values | what it does |
|---|---|---|
| `HSA_USERPTR_FOR_PAGED_MEM`<br>(ROCm's; `0` here on Linux, C0001) | `0`, `1` | `0`: the driver allocates pinned host buffers and they stay put, so memory pressure no longer stops the GPU queues ([REPRODUCE.md](REPRODUCE.md)). |
| `GGML_COMPUTE_BUFFER_MARGIN_PCT`<br>(RB's; `5` here, C0002) | a percentage | The margin added to the HIP compute buffer (RB: 10). |
| `GGML_CUDA_CONVERT_SCRATCH`<br>(official llama.cpp's; off here, C0007) | `1`, `0` | Room in the compute buffer for Q8_1 rows that this repository's fused kernels write themselves. |

### G1-G6 outside the inference steps

The switches of G4 (several GPUs), G5 (the server's scheduling) and G6 (the KV window) are rdna-boosts': [SWITCHES-RB.md](SWITCHES-RB.md).

| variable | values | what it does |
|---|---|---|
| `--no-model-scan`, `--no-chat-template-scan`, `--chat-template-trust SHA256[,...]`<br>(options, G1; both scans on) |  | Turn a scan off, or accept a template whose exact bytes you have reviewed.  As environment variables: `LLAMA_ARG_MODEL_SCAN`, `LLAMA_ARG_CHAT_TEMPLATE_SCAN`, `LLAMA_ARG_CHAT_TEMPLATE_TRUST`. |
| `FRANK_SERVER_TOOL_TEXT`<br>(on, G2) | `1`, `0` | Special-token strings in tool results, tool-call arguments and assistant text stay text.  Where the marks cannot reach the tokenizer (a multimodal prompt, some vocabularies and templates) the string is broken with a space after its first character. |
| `GGML_CUDA_WDDM_FREE`<br>(RB's; on, Windows, G3) | `1`, `0` | The free VRAM is the smaller of HIP's figure (this process) and WDDM's (every process). |

## Turning everything off

`FRANK_ALL=0` (exactly `0`): every switch above that you leave unset is off, but for those listed below, so every part that changes values or the order of work is; the C patches' variables go back to RB's,
official llama.cpp's or ROCm's default; a switch you set still wins
(`FRANK_ALL=0 FRANK_FA_FP8=1` turns on F8 alone).  This repo's own code in place of RB's (`FRANK_OWN_KVW`, `FRANK_OWN_GDN`, `FRANK_OWN_FUSE`) is off too.  With a `q8_0` cache the
server then gives the same text as official llama.cpp with only the rdna-boosts code of these patches.

What stays on does not change values (`FRANK_FA_BAND_WMMA_H128` keeps its work test, for 128-dim heads): the fused kernels and A/B switches below, the background checkpoint copies, the state copies in bands, the pinned pools,
`FRANK_FAST_TOPK`, `FRANK_TQ`, `FRANK_TQ_FUSE`, `FRANK_FUSE_GDN_NORM_GATE_SILU`, `FRANK_LAYER_INP_EARLY`, `FRANK_KQ_MASK_DERIVED_REUSE`,
`FRANK_BACKEND_SAMPLER_RESERVE_ONCE`, `FRANK_SERVER_TOOL_TEXT`, `FRANK_SERVER_SPEC_CKPT_DEVICE`, `FRANK_SERVER_CACHE_HUGEPAGE`, `FRANK_FUSE_OFFICIAL`, `FRANK_FA_BAND_SKIP`,
`FRANK_RS_MOVED_OUT_ROLLBACK`, `FRANK_DFLASH_INGEST_TAIL`, `FRANK_STATE_COPY_GUARD`, `FRANK_FA_OWN`; `FRANK_FA_Q8R`, which acts on a `q8_0r` cache only; and RB's own defaults.

## Tuning (normally unset)

| variable | default | what it does |
|---|---|---|
| `FRANK_KQ_BLAS_ALGOS` | built-in list on gfx1201 | K1 `f16` only: how hipBLASLt algorithms are picked.  `def.gfx1201v1`: the built-in gfx1201 list (refused on other GPUs, where the default is `tune`).  `K1a2.<...>`: reuse a table the log printed earlier.  `tune`: time the candidates at startup (the choice, and so the output, can change between runs).  `0`: hipBLASLt's own first choice.  The log prints the table in use as `FRANK_KQ_BLAS_ALGOS=K1a2.<...>`. |
| `FRANK_MXFP4_ALGOS` | built-in gfx1201 fp8 list | Every fp8 GEMM (K1 `fp8` and M4).  `heur`: hipBLASLt's first choice.  `timed`: time the candidates on the first full batch (can change between runs; turns the residual ADD into the GEMM off). |
| `FRANK_KQ_BLAS_CHUNK_MB` | `0` (whole) | K1 `f16` only: converts weights in pieces of that many MB.  Not recommended. |
| `FRANK_KQ_BLAS_MIN_T` (384; f16: 640, at least 256), `FRANK_KQ_BLAS_OWN_MIN_T` (128), `FRANK_MXFP4_MIN_T` (64), `FRANK_FA_FP8_MIN_T` (32), `FRANK_FA_FP8_MIN_KV` (512), `FRANK_PP_TAIL_MIN` (384), `FRANK_FA_BAND_SPLIT_MIN_KV` (8192), `FRANK_FA_BAND_LOWGQA_MIN_KV` (4096), `FRANK_FA_BAND_LOWGQA_MIN_W` (6), `FRANK_FA_BAND_LOWGQA_MIN_W_LONG` (4 from `FRANK_FA_BAND_LOWGQA_LONG_KV`, 12288; with 16 query heads per KV head 4 rows, 2 from 12288 cells), `FRANK_FA_FP8_G16_MIN_KV` (12288) | in brackets | The smallest batch (tokens) or KV length each path takes.  K1's applies to weights of 20M elements or more (smaller ones: at least 1024). |
| `FRANK_KQ_BLAS_OWN_SHAPE` | unset | The own f16 GEMM: `TMxTN/WMxWN`, with `a2` for two activation stages, fixes the block shape to one of the built shapes (e.g. `4x4/4x2a2`: 256 tokens × 128 weight rows in 8 waves); unset: chosen by the batch size (diagnostics). |
| `FRANK_KQ_BLAS_TAIL_N` (256), `_TAIL_MIN_CTX` (`auto`), `_TAIL_BUDGET` (4.5) | in brackets | `FRANK_KQ_BLAS_TAIL`: the tail's length (under 384, so K1 does not take it); the prompt length it starts at; the cost limit of `auto` in percent. |
| `FRANK_FA_FP8_QB` | `4` | F8, head 256: how many 16-token groups of a block share one K / V tile (`2` or `4`; anything else 1).  Bit-identical. |
| `FRANK_FA_Q8R_SPLIT` | `24` | `q8_0r` kernel: KV splits per head.  Another value gives other split points, so other numbers. |
| `FRANK_HEAD_INT2_R` | `512` | Candidates recomputed exactly per column (16-4096). |
| `FRANK_DFLASH_ADAPTIVE_COST` (0.035; 0.018 with `q8_0r`), `_JUMP` (0.08; 0.04), `_JUMP_ROWS` (5; 6) | in brackets | The adaptive width's cost model: the cost of one more verified position as a fraction of a step; the extra cost from `_JUMP_ROWS` rows at 110K, scaled with the context. |
| `FRANK_STEP_KV_HEADROOM` | `1024` | With the loop and a `q8_0r` cache: verify graphs span that many free cells past the used ones, so the loop runs longer before handing back to the host.  `0` = off. |
| `FRANK_FA_BAND_H128_MIN_WORK` | `20000` | 128-dim heads: the decode / verify band takes a layer once its KV cells times the passes it saves reach this; `FRANK_FA_BAND_WMMA_H128=1` takes every shape. |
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
`FRANK_SERVER_CKPT_ALIGN_NEXT`, `FRANK_KQ_MASK_DERIVED_REUSE` (the graph of a hybrid model or of one with sliding
windows that reads the derived KQ mask is reused as a plain model's is), and the parts of the own KV store and Gated DeltaNet convolution:
`FRANK_KVW_NORM_ROPE`, `FRANK_KVW_MROPE`, `FRANK_KVW_ROT`, `FRANK_KVW_ROT_WRITE`, `FRANK_KVW_ROPE_SET_ROWS`,
`FRANK_KVW_PLAIN_V`, `FRANK_KVW_QK_PAIR`, `FRANK_KVW_VNORM` (Gemma 4), `FRANK_GDN_CONV_FUSION` (the family: no direct convolution and no convolution
store), `FRANK_GDN_CONV_VERIFY`, `FRANK_GDN_CONV_REPLAY`, `FRANK_GDN_CONV_SNAP`, `FRANK_GDN_CONV_DECODE`,
`FRANK_GDN_CONV_NORM`, `FRANK_GDN_CONV_STORE`.  `FRANK_MXFP4_CFG` and `FRANK_MXFP4_SPLITK` are experiments of M4's `fp8`
mode.  Do not set `FRANK_SLAB_SYNC=0`: it is racy (A/B only).

The parts below have a row of their own:

| variable | what it does |
|---|---|
| `FRANK_OWN_KVW` (on) | This repo's K / V cache writes: norm, RoPE, KV rotation and the cache rows in one kernel.  `0`: official llama.cpp's paths. |
| `FRANK_OWN_GDN` (on) | This repo's Gated DeltaNet prefill dispatch and convolution.  `0`: official llama.cpp's sequential kernel (exact, slower) and the unfused convolution. |
| `FRANK_OWN_FUSE` (on) | The fused small kernels and the Q8_1 activation cache.  `0`: the kernels they stand in for; `FRANK_POST_NORM` and `FRANK_GLU_Q8` are off with it. |
| `FRANK_POST_NORM` (on) | Models with post norms (Gemma 2 / 3 / 4): a post norm, the residual ADD, the layer scalar and the next norm in one launch.  `2` logs each form once. |
| `FRANK_POST_NORM_SKIP` (on) | With it: the next norm's F32 row is left out where it would lie across an input and only quantized matmuls read it, so the launch need not be split. |
| `FRANK_GLU_Q8` (on) | At 1-8 tokens a GLU that only a quantized matmul reads writes that matmul's Q8_1 rows directly.  `2` logs it once. |
| `FRANK_FWHT_FUSE` (on), `FRANK_FWHT_FUSE_IN` (`3`) | Models in a rotated basis (Ternary-Bonsai): a matmul's rotated input in one launch; `_IN`: what it also takes in front, `1` a SwiGLU, `2` a norm, `3` both, `0` neither. |
| `FRANK_FUSE_GDN_TAIL` (on) | Prefill: the output norm and gate of a Gated DeltaNet layer in one launch, where K1 takes the output projection. |
| `FRANK_FUSE_OFFICIAL` (on) | Official llama.cpp's fusion matchers run where none of ours matched.  Its Gated DeltaNet chain fusions never do. |
| `FRANK_FA_OWN` (on) | The flash-attention kernels with RB's changes (`fattn-own*`).  `0`: the official ones take every op, with other numbers; RB's flash-attention switches, the derived KQ mask and `FRANK_FA_BAND_SPLIT` then have no effect.  J1's `q8_0r` kernel and F8 run either way. |

RB's versions of the first two are gone; a set `GGML_CUDA_*` switch of theirs logs that it has no effect ([SWITCHES-RB.md](SWITCHES-RB.md#changed-by-this-repository)).

## Diagnostics (normally unset)

| variable | what it does |
|---|---|
| `FRANK_KQ_BLAS_F16_SET=<list>` (`FRANK_KQ_BLAS_F16_SET_OWN=0`: hipBLASLt only) | For measurements: with K1 `fp8`, the K1 matmuls of the weights in the list run in f16 (the same token thresholds), as `FRANK_KQ_BLAS_OUT16` does for the output projections.  A comma-separated list of groups and name parts: `state` (the keys and values, Gated DeltaNet's q / k / v and gates: what generation reads back from the prompt), `state-noab` (without the gates), `out` (the output projections, the same as `FRANK_KQ_BLAS_OUT16=1`), or a part of a weight's name (`blk.53.`, `ffn_down`).  The log lists the weights it takes. |
| `FRANK_KQ_BLAS_LOG=1` (`2`: with timings) | One line per GEMM shape with its algorithm: K1 and every fp8 GEMM, M4's too. |
| `FRANK_MXFP4_LOG=1` | Per MXFP4 weight on first use: the blocks outside the exact fp8 range (synchronizes). |
| `FRANK_KQ_BLAS_CHECK=1` | Every weight conversion also runs the reference kernel and logs differing bytes (slow). |
| `FRANK_KQ_BLAS_EXT_CHECK=1` (`2`: no non-finite value and max \|diff\| ≤ 1e-5 max \|ref\|) | FW1: the first call of every GEMM shape and token count also runs the hipBLASLt path into scratch and compares (for the GLU GEMM: the two GEMMs and the GLU kernel, outputs and channel maxima), and logs the result.  On a mismatch the reference's result is used, and a plain GEMM's shape goes back to hipBLASLt for the rest of the run. |
| `FRANK_KQ_BLAS_EXT_CO=<code object>` (`_SHAPES=<M x K list>`, `_GLU_CO=<code object>`, `_FRAG_BLT=<M x K list>` or `auto`) | FW1, for comparing GEMM kernels in a real prefill (frankenstein-wmma's `docs/ABI.md`): the GEMMs of the listed weight shapes from a kernel in that file instead of hipBLASLt, the GLU GEMM from a file, the listed shapes kept on hipBLASLt in the fragment mode (`auto`: every shape hipBLASLt would split or run on another solution).  Also without the embedded kernels. |
| `FRANK_KQ_BLAS_EXT_SPLIT=0` | FW1: one pass over K where hipBLASLt would split it, instead of the split-K kernel (other bits; for measurements). |
| `FRANK_FA_FP8_CONV_CHECK`, `FRANK_FA_FP8_ATTN_CHECK`, `FRANK_FA_FP8_COMBINE_CHECK`, `FRANK_FA_Q8R_COMBINE_CHECK`, `FRANK_FUSE_CONT_GATE_CHECK`, `FRANK_NORM_PAIR_WAVE_CHECK`, `FRANK_NORM_ROWS_ROPE_CHECK`, `FRANK_SSM_GATE_CHECK` | `1`: the fused or faster kernel is compared, bit for bit, with the one it replaces (testing only, slow). |
| `FRANK_Q8_CACHE_MIB=<n>` | The smallest size (MiB, 32) of the GPU buffer that holds quantized activations; a small one makes it grow often, to test that. |
| `FRANK_GDN_CONV_NORM_DEBUG`, `FRANK_RS_ANCHOR_DEBUG` | `1`: log why a fusion was or was not taken. |
| `FRANK_HEAD_INT2_CHECK=1` (`_CHECK_K`, 16) | Every int2 head call also computes the exact logits and logs, every 64 calls, the columns whose exact top-K was not all among the candidates (with `GGML_CUDA_DISABLE_GRAPHS=1`). |
| `FRANK_STEP_AUDIT=1` | With the loop on, the device-side acceptance is always re-run for greedy host steps and compared (a mismatch is logged).  `1` also has the device write each host step's inputs for the step slab to compare, logs the counts every 64 steps, and works with the loop off. |
| `FRANK_STEP_DEBUG=1` (`2`, `3`: more) | The loop's bound inputs, hand-backs and run counts (WARN level).  Without it, a lasting reason the loop does not run (the drafter, a sampler) is logged once at INFO; `2` logs every reason, also the ones that come and go between steps (the prompt being processed, a pending draft). |
| `FRANK_FA_KQ_BLOCKS_CENSUS=1` | Logs, per GPU context when it is freed, how often the KQ block table was built, reused and declined. |
| `FRANK_OWN_KVW_PARTS=<mask>`, `FRANK_OWN_GDN_PARTS=<mask>`, `FRANK_OWN_FUSE_PARTS=<mask>` | Narrow an own part to some of its pieces, to bisect a difference (KVW: 1 rotation kernels, 2 plain norm and RoPE kernels, 4 cache-row write, 8 matching; GDN: 1 dispatch, 4 convolution matching and kernels; FUSE: 1 norm → Q8_1, 2 gated product → Q8_1, 4 gate / beta, 8 narrow-row norm, 16 Q8_1 cache).  The log prints the mask in use. |
| `FRANK_GDN_TAIL=0` | Tests only: the chunked Gated DeltaNet batch keeps no sequential tail (a rollback into such a batch would read a slot nothing wrote). |
| `FRANK_KVW_DEBUG=1`, `FRANK_GDN_CONV_DEBUG=1` | One line per fused form and shape (KVW), or why a Gated DeltaNet convolution was or was not fused. |
| `FRANK_FUSE_OFFICIAL_TRACE=1` | One warning per distinct op chain an official matcher took. |
| `FRANK_GDN_OFFICIAL_FUSE=1` | The A / B arm of official llama.cpp's Gated DeltaNet chain fusions (conv history, conv state, the prologue): their vetoes lifted and official llama.cpp's graph-optimize gathers run.  With `FRANK_OWN_GDN_PARTS=1` (this repo's convolution off) it compares the two; this repo's is faster, with the same texts. |
| `FRANK_FUSE_GDN_NORM_GATE_CENSUS=1`, `FRANK_TQ_CENSUS=1`, `FRANK_SERVER_TOOL_TEXT_CENSUS=1` | Counts: the norm-gate decisions and the TQ paths per GPU context when it is freed; one tool-text line per request. |
| `FRANK_FAST_TOPK_SELFCHECK=1` (`2`: control arm) | The exact top-k fast path is checked against a full-vocabulary pass and a mismatch is logged; `2` swaps the two best tokens so the check must fire.  `FRANK_FAST_TOPK_CENSUS=1`: per sampler, how many samples took the fast path. |
| `FRANK_GRID_STALL_PAD_DEBUG=1` | One line per padded or refused launch, naming the site. |
| `FRANK_SHARE_SLOT_REV=0` | The rollback's slot-reverse constant of the Gated DeltaNet convolution store is built per layer again instead of once per graph and device (the same values; for an A/B or a bisect). |

## Old names

An old name is no longer read, and the server warns at startup when one is set.

- Until 2026-11 the prefixes were `GGML_LF_*`, `GGML_CUDA_*` and `LLAMA_*`; the rest of the name is the same (`GGML_LF_KQ_BLAS` → `FRANK_KQ_BLAS`, `GGML_CUDA_MMVK` →
  `FRANK_MMVK`, `LLAMA_RS_ANCHOR` → `FRANK_RS_ANCHOR`).  Since 2026-12-14 this also holds for the parts rdna-boosts carried (`GGML_CUDA_TQ`, `GGML_LF_FAST_TOPK`,
  `LLAMA_LAYER_INP_EARLY`, `LLAMA_SERVER_TOOL_TEXT` and others).  Three differ: `GGML_HIP_FA_BAND_H128_MIN_WORK` → `FRANK_FA_BAND_H128_MIN_WORK`, `GGML_HIP_FA_BAND_WMMA_H128` →
  `FRANK_FA_BAND_WMMA_H128`, `FRANK_GRAPH_MAX_TOKENS` → `GGML_CUDA_GRAPH_MAX_TOKENS`.
- Removed with what they switched: `FRANK_SPEC_LENIENCE` (and the request field `frank_spec_lenience`; coupled drafts with `FRANK_SPEC_BOOST` take its place), `FRANK_KQ_BLAS_FIXED` and
  `_FIXED_N`, `_FIXED_MIN_B`, `_FIXED_MIN_T`, `_FIXED_MARGIN`, `_FIXED_KEEP`, `_FIXED_PRODUCER`, `_FIXED_NOF32`, `FRANK_KQ_BLAS_GLU16` and `_GLU16_ALGOS`, `FRANK_GDN_NORM_SILU_FP8` and
  `_DEBUG`, `FRANK_GDN_CONV_PRE_VIEW`, `GGML_CUDA_FA_Q8R_FAST`, `LLAMA_SERVER_PREFILL_DUTY`, `LLAMA_MTP_DEV_ROWS`, `LLAMA_SERVER_PREFILL_CHUNK`, `LLAMA_ARG_INTERACTIVE_BATCH_SIZE`.
- `FRANK_PP_TAIL_N`, `_N_MIN_CTX`, `_N_BUDGET`, `_N_OWN` → `FRANK_KQ_BLAS_TAIL` and its `_N`, `_MIN_CTX`, `_BUDGET`.
- Without a warning: `FRANK_KQ_BLAS_OWN_BMF`, `FRANK_KQ_BLAS_OWN_TN` (now `FRANK_KQ_BLAS_OWN_SHAPE`), `FRANK_GLU_INPLACE` (official llama.cpp's own way, without a switch).

## RB the rdna-boosts code

RB's own switches keep rdna-boosts' names: [SWITCHES-RB.md](SWITCHES-RB.md).  The ones closest to this repository's parts:

| variable | what it does |
|---|---|
| `GGML_CUDA_FA_STAGE_MAX_MB` | Cap (MiB) of the flash-attention F16 staging copy; `1` where F8 runs, so the copy (about 1.2 GB at 240K context) is never made.  `0`: no cap. |
| `GGML_CUDA_GRAPH_MAX_TOKENS` | The most tokens a batch may have and still be replayed as a captured graph: 16 here (RB: 8). |
| `GGML_CUDA_FA_MASK_SKIP` | The attention kernels skip 256-cell KV groups that every row masks (on). |
| `LLAMA_KV_ROWS_DISABLE` | `0` asks for official llama.cpp's K/V-rows attention; no AMD kernel reads it, so the dense mask stays. |
| `LLAMA_DFLASH_DEV` | With a DFlash draft the target's features stay on the GPU (on). |
| `LLAMA_DEVICE_INPUT` | The input layer on the GPU; unset, it follows J6's loop.  Any value, even `0`, turns it on. |
| `LLAMA_STATE_ASYNC`, `LLAMA_STATE_ASYNC_MAX_MIB` | State copies through a pinned stage (on), and the band size of a large state's copy (256 MiB). |
| `GGML_CUDA_GRID_STALL_PAD` | The empty blocks of `FRANK_GRID_STALL_PAD` for RB's own launches (on). |

## Related, not from this repo

| variable | what it does |
|---|---|
| `HIPBLASLT_TENSILE_LIBPATH` | Where hipBLASLt's kernels are, if not next to its library ([BUILD.md](BUILD.md#pitfalls)). |
| `HIP_VISIBLE_DEVICES` | Which GPUs the program sees.  K1 needs every visible GPU to be a gfx1201; the int2 draft head and J6's loop need one GPU. |
