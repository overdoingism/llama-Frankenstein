# Switches of RB (the rdna-boosts code)

Written with Claude (AI).  RB is the code of rdna-boosts release r453 that these patches keep and carry as their own,
inside the J and G patches (MIT,
Copyright (c) 2026 stew675 and the rdna-boosts contributors; [STRUCTURE.md](STRUCTURE.md#rb-the-rdna-boosts-code)).  Its
switches keep rdna-boosts' names.  Every variable is read when the program starts, or the first time its code runs,
unless its row says otherwise.  The defaults are those of this repository's build: our groups change a few of them
([below](#changed-by-this-repository)), and those rows also give RB's default.  A row without a scope note can act on one
RDNA4 GPU with a dense model.  This repository's own switches: [SWITCHES.md](SWITCHES.md).

## Reading the values

- An on / off switch that is on by default turns off with `0`, an empty value or text (`true` and `yes` too); any other
  integer leaves it on.  One that is off by default turns on only with a non-zero integer.
- **Presence-only** switches turn on with any value, even `0` or an empty one, so `NAME=0` does the opposite of what it
  looks like: unset them instead.  Among them are the kill switches `GGML_CUDA_DISABLE_FWHT_Q8_1`, `_MMVQ_DENSE_BAND`,
  `_VERIFY_GRAPHS`, `GGML_PAIR_OFF`, `GGML_PAIR_DENSE_OFF` and `GGML_CPU_DISABLE_TINY_GRAPH_SINGLE_THREAD`, the opt-in
  `LLAMA_DEVICE_INPUT`, `GGML_HIP_GRAPH_FORCE_UPDATE` and `GGML_FORCE_NO_INTEGRATED`, and most diagnostics; their rows
  say so.  The other `GGML_CUDA_DISABLE_*` need a non-zero integer, so for them `=0` does nothing.
- Some compare text: only exactly `0` turns off `LLAMA_KV_REGION` and `LLAMA_KV_REGION_QUARANTINE` (an empty value
  leaves them on).
- An empty value reads as `0` in most numeric switches, with some odd results: `GGML_CUDA_FA_STAGE_MAX_MB=` means no
  cap, `GGML_FORCE_N_RS_SEQ=` forces 0.  `GGML_META_SS_SCRATCH` reads an empty value as set, that is off.
  `LLAMA_KV_REGION`, `_QUARANTINE`, `_UNIT_MIB`, `_MAP_MAX_MIB`, `LLAMA_KV_STAGE_MLOCK`, `LLAMA_KV_SPILL_RAM_PCT`,
  `LLAMA_KV_RESIDENT_CELLS` and the `GGML_CUDA_AR_*` read an empty value as unset.
- A negative size wraps to a huge one: no cap in `GGML_CUDA_AR_CE_SCRATCH_MIB` and `GGML_CUDA_FA_STAGE_MAX_MB`, off in
  `GGML_CUDA_BOUNCE_MIN`, and a huge number in the other `GGML_CUDA_AR_*`.
- Official llama.cpp's `GGML_CUDA_DISABLE_FUSION` (a non-zero integer) also switches off the fusions RB adds to the fusion
  dispatcher, RB's graph reorders and its Gated DeltaNet state and convolution-gather skips.  RB also inverts the default
  of official llama.cpp's `LLAMA_KV_ROWS_DISABLE` ([SWITCHES.md](SWITCHES.md#rb-the-rdna-boosts-code)) and changes the
  default and the values of its `GGML_CUDA_ALLREDUCE` ([below](#multi-gpu)).

## Changed by this repository

These RB switches act differently here; every other one acts as in RB.  `FRANK_ALL=0` brings back RB's default where the
list says so, and turns the own parts off ([SWITCHES.md](SWITCHES.md#turning-everything-off)).

**Defaults**
- `GGML_COMPUTE_BUFFER_MARGIN_PCT`: `5` (C0002; RB and `FRANK_ALL=0`: `10`).
- `GGML_CUDA_GRAPH_MAX_TOKENS`: `16` (J6; RB `8`).  J6 also captures its GPU-resident loop's step graphs above that,
  unless `FRANK_STEP_GRAPH_WIDE=0` or `GGML_CUDA_DISABLE_VERIFY_GRAPHS` is set.
- `LLAMA_DEVICE_INPUT`: unset, it follows J6's GPU-resident loop (on by default with one ROCm GPU and a DFlash2 draft
  model), so the input layer is on the GPU there.  The read is presence-only, so `LLAMA_DEVICE_INPUT=0` cannot turn it
  off; `FRANK_STEP_LOOP=0` or `FRANK_ALL=0` does.
- `GGML_CUDA_FA_STAGE_MAX_MB`: `1` where F8 runs (`FRANK_FA_FP8` and `FRANK_ALL` not `0`, every GPU RDNA4), else `512`
  (J1; RB `512`).
- `LLAMA_SERVER_KV_ADMIT`, `LLAMA_SERVER_KV_FULL_STOP`: unset, they run only with `--no-kv-unified-preempt` (RB: on).
  Official llama.cpp's `--kv-unified-preempt` (#33562, on by default, as in official) handles a full unified cache
  instead: the newest request is paused and recomputed later.  `1` turns either on, `0` off, whatever the flag says.
  `LLAMA_SERVER_PREFILL_FAIR` gives a paused request its share of the prompt window, so it resumes.
- `LLAMA_STATE_ASYNC_MAX_MIB` (J7) has another meaning.  In RB it is the largest state the batched copy takes (larger
  states are copied tensor by tensor; `0`: never batched).  Here it is the band size: larger states are copied batched,
  one band at a time (`FRANK_STATE_ASYNC_BANDS=0` brings back the per-tensor copies for them), and `0` means 1 MiB bands.
  The per-device stage (several GPUs) still uses it as a cap.
- `GGML_CUDA_WDDM_FREE` (G3): in RB nothing calls the code that reads it; here it acts on Windows (see its row).
- `GGML_CUDA_ALLREDUCE`: unset or `auto` no longer brings up RCCL next to the copy engine, as rdna-boosts r453 did; RCCL
  comes up there only when the copy engine cannot be set up ([its row](#multi-gpu)).

**Replaced by this repository's code** (`FRANK_OWN_GDN`, `FRANK_OWN_KVW`)
- RB's Gated DeltaNet prefill dispatch (with its fp32 chunked kernel) and convolution matching, and its K / V
  cache-write fusions, are gone: this repository's code takes their place, and with the own part off (`FRANK_OWN_GDN=0`,
  `FRANK_OWN_KVW=0`, or `FRANK_ALL=0`) official llama.cpp's paths run
  ([SWITCHES.md](SWITCHES.md#ab-switches-normally-unset)).  Their switches are no longer read; while the own part is on,
  each one that is set logs a warning that names the switch in its place: `GGML_CUDA_GDN_CHUNKED` → `FRANK_GDN_CHUNKED`,
  `GGML_CUDA_GDN_TAIL` → `FRANK_GDN_TAIL`, `GGML_CUDA_DISABLE_GDN_CONV_SNAP` → `FRANK_GDN_CONV_SNAP=0`,
  `GGML_CUDA_FUSE_GDN_CONV_DECODE`, `_NORM`, `_VERIFY` and `GGML_CUDA_GDN_CONV_REPLAY` → `FRANK_GDN_CONV_DECODE`,
  `_NORM`, `_VERIFY`, `_REPLAY`; `GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE` → `FRANK_KVW_NORM_ROPE=0`,
  `_DISABLE_ROPE_MROPE_FUSE` → `FRANK_KVW_MROPE=0`, `_DISABLE_ROPE_FWHT` → `FRANK_KVW_ROT=0`,
  `_DISABLE_ROPE_FWHT_SET_ROWS` → `FRANK_KVW_ROT_WRITE=0`, `GGML_CUDA_ROPE_QK_PAIR` → `FRANK_KVW_QK_PAIR`,
  `GGML_CUDA_QK_PAIR_CENSUS` → `FRANK_KVW_DEBUG`.  `GGML_CUDA_GDN_CHUNKED_BF16`, `GGML_CUDA_FUSE_ROPE_FWHT`,
  `_FUSE_V_FWHT`, `_QK_PAIR_FWHT`, `_ROPE_SET_ROWS_V`, `_QK_PAIR_VNORM`, `_KV_FOLD_Q4_0`, `_KV_FOLD_Q5_0` and
  `_KV_FOLD_IQ4_NL` warn that they have no effect, and so does `GGML_CUDA_DISABLE_ROPE_SET_ROWS`: official llama.cpp's
  ROPE → SET_ROWS fusion has no switch of its own (`GGML_CUDA_DISABLE_FUSION` turns off every fusion), and the norm +
  rope forms with an F16 / F32 cache row read `FRANK_KVW_ROPE_SET_ROWS=0`.
- `GGML_CUDA_DISABLE_CONV_FUSION`, `GGML_CUDA_CONV_DEBUG` and `GGML_CUDA_FUSE_GDN_CONV_STORE` are read only with
  `FRANK_OWN_GDN=0`, by J3's one-kernel convolution step (the rows of the first two); with it on,
  `FRANK_GDN_CONV_FUSION=0`, `FRANK_GDN_CONV_DEBUG=1` and `FRANK_GDN_CONV_STORE=0` act instead, and the old names warn.
- `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN` still steers the graph reorder, but the pair matching always looks past a plain
  RMS norm (a warning when it is set).
- `GGML_CUDA_DISABLE_GDN_CPY`: the plain Gated DeltaNet → CPY snapshot fusion is the official matcher's (not switched by
  this variable); the variable covers J3's anchored form and the beta-sigmoid path.
- `GGML_PAIR_OFF`, `GGML_PAIR_DENSE_OFF`: the dense pairs K1 / M4 take are not pair-fused.

**Wider**
- `GGML_CUDA_FUSE_GDN_NORM_GATE`: `FRANK_FUSE_GDN_NORM_GATE_SILU` (on) extends the fusion to SiLU gates, so it fires on
  Qwen3.5 / 3.8 and `GGML_CUDA_FUSE_GDN_NORM_GATE=0` turns it off there too (in RB it fires only on sigmoid gates).
- `GGML_CUDA_FA_MASK_SKIP`: the `q8_0r` kernel reads it too, so `0` also stops its masked-group skip.
- `LLAMA_STATE_TIMING`: J7 adds more log lines.

**FRANK_ twins** (the RB name is unchanged)
- `GGML_CUDA_GRID_STALL_PAD` drives RB's padded launches (`mul_mat_vec_f`, the k-split matvec); this repository's
  launches read `FRANK_GRID_STALL_PAD` and `FRANK_GRID_STALL_PAD_DEBUG` (a warning when the old name is set).

## Attention / flash attention

The flash-attention kernels with RB's changes are this repository's copy of the official kernels (`fattn-own*.cu`,
`fattn-own-instances/`); the official kernels (`fattn.cu`) take the ops it leaves: an attention bias, the kv_rows form,
the 576 head (MLA) and the ops its kernel choice gives the vec kernel.  The switches below act on the copy only.
`FRANK_FA_OWN=0` ([SWITCHES.md](SWITCHES.md#ab-switches-normally-unset)) sends every op to the official kernels, so they
then have no effect.  The K / V types the copy compiles direct-read instances for are the build's `FRANK_FA_TYPES` list
(default `f16;q4_0;q5_1;q8_0;bf16;iq4_nl`, [BUILD.md](BUILD.md#build-options)); official llama.cpp's
`GGML_CUDA_FA_QUANTS` sets only the official kernels'.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_FA_COMBINE_FWHT` | on | Quantized KV cache, 1 token: when the attention output goes through the 64-wide output rotation into a quantized matvec, the FA combine kernel also applies the rotation and writes the matvec's Q8_1 input, so the rotation's launch goes away.  Only where the combine kernel runs (several parallel blocks, not stream-k). |
| `GGML_CUDA_FA_KV_NATIVE` | on (q8_0, q4_0, q5_1, iq4_nl, bf16) | FA reads a quantized or bf16 K / V cache directly, dequantizing as it stages its tiles, instead of a whole-cache F16 copy.  `0`: the F16 copy (a conversion pass per ubatch, more scratch); with a quantized cache, decode / verify then also leave the RDNA4 band for the tile kernel (other values).  `1` is the same as unset. |
| `GGML_CUDA_FA_MASK_SKIP` | on (changed here: also the `q8_0r` kernel) | Skips 256-cell KV groups that every query row of a tile masks (for example the other slots' cells of a unified KV cache in a prefill).  The same output.  `FRANK_FA_BAND_SKIP` needs it. |
| `GGML_CUDA_FA_STAGE_MAX_MB` | `1` where F8 runs, else `512` (changed here: J1; RB `512`) | Cap (MiB per operand) on the prefill F16 staging copy of a directly readable K / V cache (q8_0, bf16); a larger operand is read in place, a slower prefill with the same result.  `0` or empty: no cap.  Also bounds the arena growth hint and the `--fit` reserve (twice the cap). |
| `GGML_CUDA_FA_STAGE_PREALLOC` | `1` | How the per-stream prefill staging arena grows: `0` in 1.25x steps (16 MiB floor); `1` up to 4x the request, capped by the hint; `2` or more the whole hint at the first request (meant for Windows, where freed memory stays committed). |
| `GGML_HIP_FA_BAND_FETCH_AHEAD` | on | RDNA4 band with q8_0 K and V read directly: the variant that loads raw K / V bytes ahead into registers.  The same output. |
| `GGML_HIP_FA_BAND_WIDE` | on | In the band, 5-8 query rows over 4096 or more KV cells run as one 64-column block in one KV pass instead of two tiles, so they give the same numbers as 1-4 rows.  `0`: two tiles. |
| `GGML_HIP_FA_BAND_WMMA` | on (`4`) | The RDNA4 decode / verify band (up to 8 rows): the whole GQA group in one WMMA block, one configuration and a fixed KV split for every width, so decode and verify give the same numbers.  Head 256, GQA 5-12, a mask, no ALiBi / softcap, KV cells a multiple of 256, an f16 cache or a q8_0 / bf16 / q4_0 / q5_1 / iq4_nl one read directly.  `0`: off (the tile kernel, other values); `2`: 2 columns per block (turns `_BAND_WIDE` off). |
| `GGML_HIP_FA_BAND_WMMA_H256` | by the work gate | The head-256 band: unset or negative, by the work gate (a layer takes the band once its padded KV cells times the passes it saves reach 20000; GQA 6: from 10000 cells; below, the tile kernel, so the kernel changes with the KV length); `0`: off, the same as `GGML_HIP_FA_BAND_WMMA=0`; positive: always (what the band's tests use). |
| `LLAMA_KQ_MASK_DERIVED` | on (after a probe) | With `-fa on` and one KV stream (one sequence or `--kv-unified`): for prefill batches (more than 8 tokens; no ALiBi, M-RoPE positions equal to the position) the FA kernel derives the KQ mask from compact per-cell state; the f16 mask is then not allocated when nothing else reads it (no VRAM, host copy or per-ubatch fill).  `0`: off; another value: on if the probe passes.  Only this repository's copy of the kernels reads it, so the probe fails, and the mask stays off, with `FRANK_FA_OWN=0` or for attention the official kernels take (above). |
| `LLAMA_KQ_MASK_DERIVED_MULTISEQ` | on | Lets a ubatch of several sequences on a `--kv-unified` cache use the derived mask too (valid when no cell is shared by two of them).  `0`: such batches use the packed mask.  Needs `LLAMA_KQ_MASK_DERIVED`. |

## Gated DeltaNet

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_CONCAT_VERIFY` | on | A dim-0 CONCAT with a transposed second input (the convolution input) uses the tiled-transpose kernel from 2 tokens instead of 32.  The same output.  Matters only where the direct convolution does not take that CONCAT. |
| `GGML_CUDA_FUSE_GATE_BETA_BF16` | on | Decode / verify with BF16 `ssm_alpha` / `ssm_beta`: the gate chain (alpha matmul, ADD dt, SOFTPLUS, MUL a) and the beta matmul as one matvec launch.  The same output. |
| `GGML_CUDA_FUSE_GATE_BETA_F32` | on | The same for F32 `ssm_alpha` / `ssm_beta` (some GGUFs store them so).  The same output. |
| `GGML_CUDA_FUSE_GATE_BETA_MERGED` | on | The same for a merged `ssm_beta_alpha` weight (Q8_0, BF16, F32).  The same output.  Its Q8_0 verify batches also need `GGML_CUDA_FUSE_GATE_BETA_VERIFY`. |
| `GGML_CUDA_FUSE_GATE_BETA_VERIFY` | on | Extends the Q8_0 gate / beta fusion from decode to verify batches (2-8 tokens).  `0`: verify runs unfused. |
| `GGML_CUDA_FUSE_GDN_CONV_GATHER` | on | Skips the GET_ROWS that gathers a convolution state from the recurrent cache; the direct convolution reads the cache row itself.  One sequence, up to 16 tokens, the decode / verify band.  Needs `GGML_CUDA_FUSE_GDN_STATE_GATHER` and `GGML_CUDA_GDN_GATHER_INDEX` not `0`. |
| `GGML_CUDA_FUSE_GDN_EPI` | on | The gate / beta chains run as the epilogue of the joined matvec launch (decode: alpha, beta and z; verify: a paired launch), with the larger z projection ordered first.  Gate / beta weights in Q4_K, Q5_K, Q6_K, IQ4_XS or MXFP4; decode also needs `GGML_CUDA_MMVQ_ROW_CONCAT`. |
| `GGML_CUDA_FUSE_GDN_GATE` | on | The gate chain ADD(dt), SOFTPLUS, MUL(a), broadcast per head, as one kernel.  The same output. |
| `GGML_CUDA_FUSE_GDN_NORM_GATE` | on (changed here: also SiLU gates) | The 128-wide output RMS norm times its weight, later gated into a quantized matvec, is computed inside the gate-to-Q8_1 kernel instead of at its own node.  In RB only sigmoid gates (MoE models only); here also SiLU, so Qwen3.5 / 3.8 too. |
| `GGML_CUDA_FUSE_GDN_STATE_GATHER` | on | Skips the GET_ROWS that gathers a Gated DeltaNet input state from the recurrent cache; the kernel reads the rows itself (one copy less).  One sequence, up to 16 tokens.  Also off with `GGML_CUDA_DISABLE_FUSION`.  Gates `_GDN_GATHER_INDEX` and `_FUSE_GDN_CONV_GATHER`. |
| `GGML_CUDA_GDN_GATHER_INDEX` | `1` | How the state-gather skip is decided: `1` one pass that indexes the graph; `0` a walk per gather (also stops skipping the convolution-state gather); `2` both, aborting if they disagree. |
| `GGML_FORCE_N_RS_SEQ` | from the context | Any value forces the rollback snapshot depth (`n_rs_seq`) of every context, to compare the plain (`0`) and MTP (more) paths; with more than 0, qwen35-family models take the replay rollback.  Context creation fails when `-ub` is below the value plus 2. |
| `LLAMA_RS_KEEP_EMPTY_COPY` | off | A non-zero integer brings back official llama.cpp's constant-shape graph: the recurrent state's fill, in-place move and extra-state copy are emitted even when they have no rows (on Qwen3.8-27B they were 867 of the 4350 nodes of an in-place decode graph).  Node count only: the same output.  Recurrent / hybrid models. |

## Matmul and quantized kernels

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND` | off | Presence-only.  Turns off the dense matvec band: on RDNA4, a quantized matmul of 9-16 columns whose row count is not a multiple of 128 runs the k-split matvec instead of MMQ's non-128-row configuration (about 3x slower per launch).  Also sets the band of the dense pair-MMQ fusion. |
| `GGML_CUDA_GRID_STALL_PAD` | on (RDNA4) | Works around the gfx1201 grid-size dispatch stall: a launch of a multiple of 256 blocks or 65536 work items gets one empty block more; the arithmetic is unchanged.  `0`: off; another integer: on every HIP GPU.  RB's launches only; this repository's read `FRANK_GRID_STALL_PAD`. |
| `GGML_CUDA_MMF32` | on (RDNA4) | Skinny F32 x F32 prefill GEMMs (up to 256 output rows, for example F32 `ssm_alpha` / `ssm_beta`) on a split-K kernel with a fixed reduction tree instead of rocBLAS / hipBLASLt: faster, and the same result in every run.  `0`: off. |
| `GGML_CUDA_MMQ_J_MAX` | none | Caps the MMQ tile width J (from 8, at most 128; smaller values are ignored).  For prefill tuning. |
| `GGML_CUDA_MMVQ_ROW_CONCAT` | on | Two or three 1-token matmuls of one input and K (V / K / Q, or beta / alpha / z) as one k-split matvec launch, each row keeping its own dot product.  The same output.  RDNA4 only (even row counts). |
| `GGML_CUDA_MMVQ_ROW_CONCAT_MIXED` | on | Lets the row concat join a Q4_K / Q5_K / IQ4_XS launch with a Q6_K segment (the `attn_v` of K-quant "M" mixes).  RDNA4, decode. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4` | on | `0` turns the row concat off on RDNA4; it runs nowhere else, so this is the same as `GGML_CUDA_MMVQ_ROW_CONCAT=0`. |
| `GGML_CUDA_MMVQ_SCALE_FOLD` | on | A matmul with a per-channel weight scale (as NVFP4's): the matvec / few-row MMQ launch applies the scale in its epilogue instead of a separate pass. |
| `GGML_CUDA_Q8_1_CACHE_EXACT` | off | Presence-only.  The per-graph cache of Q8_1 matmul inputs matches on the exact shape and strides instead of the canonical layout; canonical matches are the same bytes, so this only lowers the hit rate. |
| `GGML_CUDA_WMMA_MMVQ` | off | The environment form of `--wmma-verify off\|auto\|N` (wins over the option): verify batches of N-16 columns run their dense matvecs (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) on a WMMA iu8 kernel that dequantizes each weight once for all columns.  `auto`: a floor per type (5 for Q4_K / Q5_K, else 8).  Verify then differs from decode (changes values).  RDNA4 only. |

## Fusion

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_DISABLE_CONV_FUSION` | off | Read only with `FRANK_OWN_GDN=0`: a non-zero integer turns off J3's one-kernel convolution step of decode / verify (the convolution, its state store and the q / k norm pair), so the unfused chain runs; `GGML_CUDA_FUSE_GDN_CONV_STORE=0` turns off that kernel alone.  With `FRANK_OWN_GDN` on, `FRANK_GDN_CONV_FUSION=0` and `FRANK_GDN_CONV_STORE=0` act instead ([above](#changed-by-this-repository)). |
| `GGML_CUDA_DISABLE_FWHT_Q8_1` | off | Presence-only.  Turns off: with a quantized KV cache, the attention-output Hadamard rotation also writes the next quantized matvec's Q8_1 input (the same rounding as the quantize kernel), so the matvec skips its quantize launch. |
| `GGML_CUDA_DISABLE_GDN_CPY` | off (changed here: J3's form only) | A non-zero integer turns off the Gated DeltaNet → CPY fusion (the kernel writes its state snapshot straight into the cache slot).  Here the plain form is official llama.cpp's matcher's; the variable covers J3's anchored form and the beta-sigmoid path. |
| `GGML_CUDA_DISABLE_NORM_PAIR` | off | A non-zero integer turns off: a second RMS_NORM + SCALE over a view of the same parent with the same parameters (the Gated DeltaNet q / k L2 norm) in the launch of the first.  The same output. |
| `GGML_CUDA_DISABLE_NORM_Q8_1` | off | A non-zero integer turns off: an RMS norm times weight feeding a quantized matvec within 32 nodes also writes the matvec's Q8_1 input, so the matvec skips its quantize.  The same output. |
| `GGML_CUDA_DISABLE_NORM_ROWS` | off | A non-zero integer turns off: a narrow-row RMS norm times weight (up to 256 columns, 4096 or more rows: prefill), optionally with a sigmoid gate, at 8 rows per block.  The same output.  Qwen3.x takes only the plain form. |
| `GGML_CUDA_DISABLE_SSM_CONV_IN` | off | A non-zero integer turns off: the convolution-input CONCAT (states and the `qkv_mixed` matmul output) written by the matvec epilogue, where the direct convolution does not take it.  Decode and small verify batches, RDNA4 only (from version `2026121621` the epilogue is in RDNA4's own matvec kernel only). |
| `GGML_CUDA_FA_COMBINE_Q8` | on | The FA combine step also writes the Q8_1 copy of the attention output that the next quantized matmul needs (made as the quantize kernel makes it), so that matmul skips its quantize.  Only where the combine kernel runs (several parallel blocks, not stream-k); `GGML_CUDA_FA_COMBINE_FWHT` takes precedence. |
| `GGML_CUDA_FUSE_ADD_RMS_Q8` | on | A residual ADD (up to 8 rows), RMS_NORM and MUL feeding a quantized matvec: one kernel writes the ADD and MUL outputs and the Q8_1 cache.  The same output. |
| `GGML_CUDA_FUSE_CONT_GATE_Q8_1` | on | CONT of a row-strided view, SIGMOID, MUL, then a quantized matvec (the attention output gate): the gate-to-Q8_1 kernel reads the view itself, so the CONT launches nothing.  The same output.  Official llama.cpp's Qwen3.x graph has no such CONT since #35118 (the sigmoid reads the view), so it does not run there. |
| `GGML_CUDA_FUSE_CPY_BATCH` | on | 2-16 consecutive f32 copies with one source and one destination shape (the per-position convolution-state snapshots of a verify batch) as one launch.  The same output.  RDNA4. |
| `GGML_CUDA_FUSE_GDN_BETA_SIGMOID` | on | The sigmoid on beta runs inside the sequential Gated DeltaNet kernel (one sequence, up to 16 tokens, F32 q / k / v; never the chunked kernels). |
| `GGML_CUDA_FUSE_GET_ROWS_BATCH` | on | 2-4 consecutive F32 GET_ROWS with one index tensor (the replay layer's pending-input gathers) as one launch.  The same output. |
| `GGML_CUDA_FUSE_Q8_1_VERIFY` | on | Lets the fused matvec arms run for verify batches (2-8 tokens), not only for 1 token: the MUL → Q8_1 arena, the rotation → Q8_1 and FA-output Hadamard folds, the Gated DeltaNet verify epilogue.  RDNA4. |
| `GGML_CUDA_FUSE_SWIGLU_MMQ` | on | Prefill: a SWIGLU followed by an MMQ matmul (the FFN down projection): MMQ's activation quantize computes silu(gate) × up itself, and the GLU output is not written.  Not for weight-scaled matmuls. |
| `GGML_CUDA_MMVQ_CONCAT_REORDER` | on | Graph reorder: later matmuls with the same input, weight type and K as a small quantized (non-Q8_0) one move right behind it, so the row concat runs them as one launch (`ssm_beta`, `ssm_alpha`, `attn_gate`).  Node order only: the same output.  RDNA4; off with `GGML_CUDA_DISABLE_FUSION`. |
| `GGML_CUDA_QK_DEFER_PLAIN` | on | 1-token graphs, extends `GGML_CUDA_QK_ROTATE`: a plain RMS norm between the V and K projections (gemma4's V norm) moves behind the Q chain so V, K and Q join one row concat.  The same output.  Needs `_QK_ROTATE` and `_ROPE_QK_PAIR_SKIP_PLAIN`.  Other model architectures only (gemma4). |
| `GGML_CUDA_QK_ROTATE` | on | Graph reorder for attention with a Q norm (Qwen3 style): the V / K projections move in front of Q so Q joins their row concat and the Q / K norm + rope pair is not broken.  The same output.  Gates `_QK_ROTATE_HADAMARD` and `_QK_DEFER_PLAIN`; off with `GGML_CUDA_DISABLE_FUSION`. |
| `GGML_CUDA_QK_ROTATE_HADAMARD` | on | Quantized KV cache, 1-token graphs: the reorder takes Q's rotation into the Q chain and moves V's rotation behind it, so the row concat still matches.  The same output.  Needs `GGML_CUDA_QK_ROTATE`. |
| `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN` | on (changed here: reorder only) | The QK-rotate reorder steps over a plain RMS norm without a weight MUL (gemma4's V norm).  In RB the K chain search of the Q / K pair read it too; here the pair matching (`FRANK_OWN_KVW`) always steps over such a norm. |
| `GGML_PAIR_DENSE_OFF` | off | Presence-only.  Turns off the dense MMQ pair fusion: two same-shape prefill matmuls over one input share one activation quantize.  The pairs K1 / M4 take are not pair-fused here anyway. |
| `GGML_PAIR_OFF` | off | Presence-only.  The same as `GGML_PAIR_DENSE_OFF`. |

## Graphs and scheduling

| variable | default | what it does |
|---|---|---|
| `GGML_CPU_DISABLE_TINY_GRAPH_SINGLE_THREAD` | off | Presence-only.  Turns off running a tiny CPU graph (up to 32 nodes and 16 MiB) on one thread, which spares a thread fork for small CPU splits of a GPU run such as the input-embedding lookup. |
| `GGML_CUDA_DISABLE_VERIFY_GRAPHS` | off | Presence-only.  Only 1-token graphs use HIP graphs; verify and small prefill graphs run directly.  Overrides `GGML_CUDA_GRAPH_MAX_TOKENS` (and here J6's wide step graphs). |
| `GGML_CUDA_GRAPH_KEY_DATA` | on | Keys the HIP-graph cache on the first node's data pointer and the token count instead of its tensor object, whose address changes on every rebuild under the tensor split (gain measured with `-sm tensor` on several GPUs).  A collision only costs a recapture. |
| `GGML_CUDA_GRAPH_KEY_WEIGHT` | on | Adds the first weight's data pointer and a hash of the graph's shape to that key, so the per-layer subgraphs of a split graph get separate entries (several GPUs, experts in host memory).  Inert with `GGML_CUDA_GRAPH_KEY_DATA=0`. |
| `GGML_CUDA_GRAPH_MAX_TOKENS` | `16` (changed here: J6; RB `8`) | The most tokens a graph may have and still be captured and replayed as a HIP graph (at most 32, with a warning); larger graphs (prefill) run directly.  9-16 pays where a verify width repeats; each new width costs a capture.  Ignored with `GGML_CUDA_DISABLE_VERIFY_GRAPHS`. |
| `GGML_CUDA_GRAPH_MEM_GEN` | on | After warm-up, a captured HIP graph is captured again when memory it baked in (pool temporaries, scratch, the FA staging arena) was freed since.  `0` skips the check, so a replay is not protected against freed addresses. |
| `GGML_HIP_GRAPH_FORCE_UPDATE` | off | Presence-only.  A recaptured graph updates its executable in place (`hipGraphExecUpdate`) instead of destroying and re-instantiating it; for a ROCm with the driver fix (10.0 and older leak a kernel-argument slot per update). |
| `GGML_READBACK_SYNC` | on | Between the ubatches of one multi-ubatch decode, waits for the async reads of logits, embeddings and other outputs before the next ubatch overwrites them (seen on ROCm / Windows: rows holding a later ubatch's data).  `0`: no wait. |
| `LLAMA_DEVICE_INPUT` | follows J6's loop (changed here; RB off) | Presence-only.  The input layer on the output layer's device, so the token-embedding lookup runs inside the GPU graph.  Unset, it follows J6's GPU-resident loop here, and only `FRANK_STEP_LOOP=0` or `FRANK_ALL=0` turns it off there. |

## KV cache

| variable | default | what it does |
|---|---|---|
| `LLAMA_KV_N_PAD_MIN` | `256` | Raises the floor of the KV-length padding for every batch (the pad is the larger of 256 and this), so fewer captured graphs go stale as the context grows; meant for the tensor split.  Must be a power of two (not rounded).  A coarse pad slows every decode step and changes its values. |
| `LLAMA_KV_N_PAD_PREFILL` | off (`8192` with several GPUs) | A coarser KV-length pad (a power of two) for prompt ubatches of more than 64 tokens once the padded length passes `_PREFILL_FROM`, so consecutive prompt ubatches reuse one graph; decode keeps its pad.  Off on one GPU (-0.35 % on a dense 27B). |
| `LLAMA_KV_N_PAD_PREFILL_FROM` | `4096` | The KV length from which `LLAMA_KV_N_PAD_PREFILL` applies. |
| `LLAMA_KV_REGION` | on | The KV region: a growable VMM region that maps memory only for the cells reached, and its windowed form (newest cells in VRAM, older ones in pinned host RAM).  Used only with a KV window (`--kv-window`) or the `--fit` probe, on a GPU with VMM.  Exactly `0`: a plain device buffer. |
| `LLAMA_KV_REGION_MAP_MAX_MIB` | no cap | Cap (MiB) on how far into the region it may map; a growth past it is refused with an error (the batch is refused) instead of faulting the GPU.  Windowed KV only. |
| `LLAMA_KV_REGION_QUARANTINE` | on | Before each map in a region, holds an allocation of the same size, so memory just unmapped is not reused at once (a driver hazard that zeroed host mappings).  Exactly `0`: off, and the spill is no longer exact.  Windowed KV only. |
| `LLAMA_KV_REGION_UNIT_MIB` | `4` | Map unit of the KV region in MiB (rounded up to the VMM granularity); the spill boundary moves in whole units.  Windowed KV only. |
| `LLAMA_KV_RESIDENT_CELLS` | off | The older name of `--kv-window` (the option wins; a deprecation warning): the last W cells stay in VRAM and the earlier ones spill to pinned host RAM, read in place over PCIe.  `auto`: `--fit` sizes it.  A non-empty value, even `0`, also sets `LLAMA_LOAD_ANON_MLOCK=1` when that is unset.  Needs `LLAMA_KV_REGION`. |
| `LLAMA_KV_SPILL_RAM_PCT` | `85` | Ceiling, in percent of MemAvailable, on the pinned host RAM the windowed KV's spill and stage take, shared by every cache of the process; going past it is refused with an error instead of an OOM kill.  `0`: no ceiling.  Linux only. |
| `LLAMA_KV_STAGE` | on | Windowed KV: a pinned mirror of the spilled cells, from which the copy engine fills a small GPU ring one attention layer ahead, so attention reads that part from the ring instead of over PCIe.  The same output.  `0`: attention reads the spill in place. |
| `LLAMA_KV_STAGE_AHEAD` | `1` | How many attention layers ahead the stage fill goes (1-3). |
| `LLAMA_KV_STAGE_ALIAS` | off | Presence-only.  The fill copies from the mirror's device alias instead of its host pointer (the host pointer is the fast path). |
| `LLAMA_KV_STAGE_HOSTALLOC` | off | A non-zero integer: the mirror comes from the driver's host pool (`cudaMallocHost`) instead of a locked and registered anonymous huge-page mapping.  Linux only (elsewhere it always does). |
| `LLAMA_KV_STAGE_MLOCK` | on | Locks the anonymous mirror in RAM before registering it (registering alone does not pin on ROCm); a failed lock only warns.  Linux only. |
| `LLAMA_KV_STAGE_SLOTS` | `2` | GPU ring slots (1-4, at least `LLAMA_KV_STAGE_AHEAD` + 1), each holding one layer's staged K and V. |

## Speculative decoding

| variable | default | what it does |
|---|---|---|
| `LLAMA_DRAFT_SCHED2` | on | A draft context (DFlash, DFlash2, MTP) runs its second graph (DFlash: the KV injection; MTP: the ingest) on a second scheduler, so both graphs are kept instead of rebuilt on every verify step.  `0`: one scheduler. |
| `LLAMA_SPEC_DRAFT_N_MAX_CLAMP` | on | `--spec-draft-n-max` above 15 is clamped to 15 with a warning: a deeper verify batch is not covered by the recurrent rollback.  `0`: the depth is kept (an error is logged). |

## Server

| variable | default | what it does |
|---|---|---|
| `LLAMA_SERVER_CACHE_REUSE` | on | The prompt cache keeps freed state buffers as spares and reuses the smallest that fits; spares count toward the cache limit (the smallest dropped first). |
| `LLAMA_SERVER_CKPT_REUSE` | on | A context checkpoint is not saved again at the position it was just restored from, and dropped checkpoints' buffers are kept for the next one of the same size (150 MiB each on Qwen3.8-27B).  Recurrent / hybrid models. |
| `LLAMA_SERVER_KV_ADMIT` | with `--no-kv-unified-preempt` ([here](#changed-by-this-repository)) | With `--kv-unified`, a task waits (as when no slot is free) unless the running slots' cells, its prompt and a reply reserve for each fit the context, which prevents "Context size has been exceeded" errors.  `0`: every task is admitted. |
| `LLAMA_SERVER_KV_ADMIT_RESERVE` | context / slots | Cells reserved per admitted request for its reply (its `n_predict` caps it further); a heuristic, not a bound.  `-1` gives 0, not the default. |
| `LLAMA_SERVER_KV_FULL_STOP` | with `--no-kv-unified-preempt` | With `--kv-unified`, the next tokens of the generating slots (1 + draft) must fit the free cells before each step: idle slots are cleared first, then the slot that has generated most ends with finish reason `length`; prompt tokens are capped to the cells left. |
| `LLAMA_SERVER_LAZY_IDLE_SLOTS` | on | With `--kv-unified`, an idle slot keeps its context when another task starts; it is saved to the prompt cache and cleared only when the KV cache runs out of room.  `0`: every idle slot is saved and cleared at each new task. |
| `LLAMA_SERVER_PARK_IDLE_SLOTS` | on | When a task starts, resident idle slots move to the top of the KV cache and running slots to the low cells, so a sequence's output does not depend on which other conversations stay resident; idle slots that cannot move are saved and cleared.  Needs `--kv-unified` and lazy idle slots. |
| `LLAMA_SERVER_PREFILL_FAIR` | on | Slots with prompt tokens get a max-min fair share of a step's batch instead of the lowest slot filling `n_batch` first. |

## Memory and allocation

| variable | default | what it does |
|---|---|---|
| `GGML_COMPUTE_BUFFER_MARGIN_PCT` | `5` (changed here: C0002; RB `10`) | Pads every compute-buffer chunk by this percentage, so a slightly larger later graph reuses the buffer instead of freeing it and allocating a larger one, which fails once VRAM is taken.  `0`: off. |
| `GGML_CUDA_BOUNCE_MIN` | `1` | Copies of at least this many bytes between the GPU and pageable host memory go through a reused 64 MiB pinned chunk per GPU (pageable copies are slow on ROCm at any size; checkpoints and prompt-cache saves take this path).  `0`: off. |
| `GGML_CUDA_MIN_FREE_MIB` | off | Refuses a GPU allocation that would leave less than this much VRAM (MiB) free, as out of memory with one warning, so the fallbacks run; meant for Windows, which pages an over-commit into shared memory instead of refusing it. |
| `GGML_CUDA_POOL_MIN_FREE_MIB` | off | The legacy pool's first try at 1 MiB or more is refused if it would leave less than this free; the pool then flushes its cache, invalidates captured graphs and retries. |
| `GGML_CUDA_Q8_1_ARENA_FREE_OLD` | off | Presence-only.  A growing Q8_1 activation-cache arena frees the old one at once instead of at context end, although captured graphs still point into it (a page fault with `-sm tensor -ub 2048`).  For bisection only. |
| `GGML_CUDA_STAGE_PIN` | on | 2-D host-to-GPU uploads reuse a grow-only pinned staging buffer per GPU (up to 64 MiB) instead of allocating and freeing one per call (3.3 s on a tensor-split load); also the staged path of the windowed-KV row restore. |
| `GGML_META_COMPUTE_HEADROOM` | `128` | First size (view slots per tensor) of the tensor-split backend's compute containers; they grow past it, and it never changes an output.  Multi-GPU only. |
| `LLAMA_KQ_MASK_PACKED_RESERVE` | auto | Whether the compute buffer reserves the packed KQ mask (2 bytes per KV cell per ubatch token: 860 MiB of VRAM and as much pinned host memory at `-c 220160 -ub 2048`).  Unset: only when it can be needed (M-RoPE with 2-D positions, multi-sequence batches the derived mask cannot serve, ALiBi); `1`: always; `0`: never for an M-RoPE context. |
| `LLAMA_LOAD_ANON_MLOCK` | off (set by a KV window) | Experimental.  Non-mmap loads read device tensors through a locked anonymous huge-page buffer instead of the CPU-buffer staging (no async upload ring).  Set to `1` when a KV window is requested and it is unset; an explicit `0` wins.  Linux only (elsewhere a non-mmap load then fails). |
| `LLAMA_LOAD_RELEASE_MMAP` | on | mmap loads: each tensor's range of the file mapping is unmapped once the tensor is on the GPU, so a large offload need not hold the mapping and the host pool at once; also skips the up-front prefetch.  Not with `--mlock`, tensor checks or lazy tensors. |
| `LLAMA_LOAD_STAGE_MB` | `4` | Size (MiB) of each of the 4 pinned buffers of the loader's upload ring (non-mmap loads; not with direct I/O or `LLAMA_LOAD_ANON_MLOCK`). |
| `LLAMA_STATE_ASYNC` | on | Batched state reads (checkpoints, prompt cache): every tensor read is queued into one pinned stage per context, each backend synced once; also gates the batched restore.  `0`: synchronous copies tensor by tensor. |
| `LLAMA_STATE_ASYNC_MAX_MIB` | `256` (changed here: J7, now the band size) | In RB the largest state the batched copy takes.  Here the size of the bands in which larger states are copied batched (`0`: 1 MiB bands); the per-device stage (several GPUs) still uses it as a cap ([above](#changed-by-this-repository)). |
| `LLAMA_STATE_ASYNC_READ` | on | Batched restore: pieces packed into the pinned stage, queued as async writes, each backend synced once.  Needs `LLAMA_STATE_ASYNC`. |
| `LLAMA_STATE_COPY_THREADS` | `2` | Host copies between the pinned stage and the caller's buffer: `0` one memcpy per piece; `1` streaming stores on one thread; N on N threads (streaming stores on x86 only; states under 16 MiB always use memcpy). |
| `LLAMA_STATE_PIPE_GROUPS` | `8` | Cuts a batched state copy into up to N groups (1-8) so the host copy of one overlaps the GPU copies of another; `1`: one piece. |

## Multi-GPU

The `GGML_CUDA_AR_*` switches tune RB's all-reduce for `-sm tensor` (its kernel pipeline and its copy-engine path), which
official llama.cpp's `GGML_CUDA_ALLREDUCE` selects (its row below).

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_ALLREDUCE` | `auto` (changed by RB; official llama.cpp: RCCL on Linux) | Official llama.cpp's choice of the `-sm tensor` all-reduce, with RB's values.  Unset or `auto` (Linux): RB's kernel pipeline for small tensors and the copy engine for large ones, without RCCL (rdna-boosts r453 also brought RCCL up next to the copy engine); RCCL is brought up only when the copy engine cannot be set up, then without peer access (`NCCL_P2P_DISABLE`).  `ce`: the same chain.  `hybrid` (the kernel pipeline for small tensors, RCCL for large ones) and `nccl` (RCCL for every tensor, official llama.cpp's Linux default) bring up RCCL in any case.  `internal`: the kernel pipeline for every tensor (the default on Windows).  `q8ce`: **lossy**, the copy-engine chain with an 8-bit wire on the large tensors (q8_0 blocks of Hadamard-rotated values, mean KLD about 0.011).  `none` or `meta`: the tensor-split backend's butterfly; an unknown value warns and takes it too.  Multi-GPU only. |
| `GGML_CUDA_AR_CE_PEER` | off | A non-zero integer enables peer access between every pair of GPUs for the copy-engine all-reduce.  Off because peer access slows host submission (3 R9700s, 27B: 42.25 → 38.77 t/s) and a staged peer copy is as fast; for xGMI / NVLink-like links.  Multi-GPU only. |
| `GGML_CUDA_AR_CE_SCRATCH_MIB` | no cap | Budget (MiB) for the copy-engine scratch; past it, or when an allocation fails, that path is off for the rest of the run (one warning) and the kernel pipeline takes over.  Multi-GPU only. |
| `GGML_CUDA_AR_CE_SINGLE` | on | Two GPUs on the bf16 copy-engine wire: one exchange of the whole partials instead of reduce-scatter plus all-gather.  The same output.  Multi-GPU only (2 GPUs). |
| `GGML_CUDA_AR_P2P` | off | The kernel all-reduce writes into the peer's fine-grained VRAM instead of staging through mapped host memory; host staging (a warning) if setup fails.  Multi-GPU only (2 GPUs). |
| `GGML_CUDA_AR_P2P_LARGE` | off | Large reductions (from `GGML_CUDA_AR_COPY_THRESHOLD`, 1 MiB) pull the peer's part straight into GPU memory with a peer copy: one PCIe crossing instead of two.  Multi-GPU only (2 GPUs). |
| `GGML_CUDA_AR_P2P_LITE` | on | With `GGML_CUDA_AR_P2P` up: publishes data with a store wait and a release flag instead of a system fence per wave (RDNA4 builds only).  Multi-GPU only. |
| `GGML_CUDA_AR_SLEEP` | on | The peer-arrival wait sleeps between polls; `0`: a short spin.  Work in progress.  Multi-GPU only. |
| `GGML_CUDA_AR_SMALL_BLOCKS` | `4` | Blocks (1-8) the kernel all-reduce launches for a chunk of at most `_SMALL_BYTES` (larger chunks use 8); fewer cut the latency of decode / verify-sized reductions.  Multi-GPU only. |
| `GGML_CUDA_AR_SMALL_BYTES` | `65536` | The chunk size (bytes) up to which `GGML_CUDA_AR_SMALL_BLOCKS` applies.  Multi-GPU only. |
| `GGML_CUDA_AR_SPIN_HARD_MS` | `20000` | Hard cap (ms) on one peer-arrival wait: past it the call is dropped and the next one runs through the tensor-split backend's butterfly to re-sync the GPUs.  `0`: never; checked only while `_SPIN_TIMEOUT_MS` is not `0`.  Multi-GPU only. |
| `GGML_CUDA_AR_SPIN_TIMEOUT_MS` | `2000` | Soft budget (ms) for a peer-arrival wait: a longer one logs one warning and keeps waiting.  `0`: no check (and no hard cap).  Multi-GPU only. |
| `GGML_CUDA_SPLICE_GATHER` | on | A compacted strided upload of the tensor split is gathered on the host into a pinned ring slot and sent as one 1-D copy; `0`: a 2-D copy (5-7x slower).  Multi-GPU only. |
| `GGML_META_SEG_ASYNC` | on | Row-aligned ranges of segmented split tensors upload asynchronously (2-D copies per GPU and a tail guard); `0`: the synchronous splice.  Multi-GPU only. |
| `GGML_META_SEG_DRAIN` | on | Before a synchronous splice of a segmented tensor, waits for a pending async segmented upload into a weights buffer, so a queued tail guard cannot land after the real bytes.  `0`: the older, racy order.  Multi-GPU only. |
| `GGML_META_SPLIT_COPY` | `1` | A per-split copy of a host weight that reaches the tensor split takes the split of the weight it copies instead of being mirrored, so the whole tensor is not uploaded to every GPU.  `0`: mirrored.  Multi-GPU only, with weights in host memory. |
| `GGML_META_SS_SCRATCH` | on | The split-state walk's containers use a reused 1 MiB arena per thread; `0` or empty: the heap.  The same states; for A/B only.  Multi-GPU only. |
| `LLAMA_META_VIEW_SLOT_ROLE` | off | Reproduces an old bug (a target and its drafter sharing one view slot pair) for a test; never a configuration.  Multi-GPU only. |
| `LLAMA_OUTPUT_PINNED` | on | With the tensor split's output device, the output buffer uses the first GPU's pinned host buffer type, so per-step output reads do not land in pageable memory.  Multi-GPU only. |
| `LLAMA_STATE_STAGE_MIB` | `64` | A state copy between two tensor-split buffers goes through the pinned stage in bands of up to this many MiB (150x faster than the pageable fallback, which `0` selects).  Multi-GPU only. |
| `LLAMA_STATE_STAGE_PER_DEVICE` | on | Batched state reads and restores use one pinned region per GPU (1-D copies, interleaved on the host) instead of one region with 2-D copies.  The same output.  Multi-GPU only. |
| `LLAMA_TP_FFN_EVEN` | off | **Lossy.**  `-sm tensor` with even shares: the FFN is split in finer steps so it divides evenly (mean KLD 0.0140 on two GPUs); a gate / up slice that is not a multiple of 128 loses the fused gate / up prefill kernel.  Multi-GPU only. |
| `NCCL_P2P_DISABLE` | `1` (set by RB when unset) | RCCL's own variable: RB sets it (Linux, `GGML_CUDA_ALLREDUCE` unset or `auto`) so that RCCL, when it is brought up there (only if the copy engine cannot be set up), does not enable peer access, which slows host submission (dense decode 42.2 vs 38.6 t/s).  A value you set wins; `0` keeps RCCL's peer access.  Multi-GPU only. |

## Windows

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_WDDM_FREE` | on (changed here: G3; RB never reads it) | The free VRAM the program sees is the smaller of HIP's figure and WDDM's.  `0`: HIP's figure.  In RB nothing calls the code that reads it; G3 makes it act.  Windows only. |

## Diagnostics

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_CONV_DEBUG` | off | Presence-only.  Read only with `FRANK_OWN_GDN=0`: one line for each sequence count J3's one-kernel convolution step runs with.  With `FRANK_OWN_GDN` on, `FRANK_GDN_CONV_DEBUG=1` logs instead. |
| `GGML_CUDA_GCDBG` | off | Presence-only.  Host-side timing of graph compute, ops, fusion, matmul branches and pool allocations, printed at exit as `CUDAGC*` lines; adds timer calls on hot paths. |
| `GGML_CUDA_GRAPH_TRACE` | off | Presence-only: a warning on every HIP-graph capture.  A non-empty value also prints the counts of direct, replayed and captured graph computes at exit. |
| `GGML_CUDA_LOW_FREE_MIB` | `512` | Warns once per GPU when an allocation of 16 MiB or more leaves less than this much VRAM (MiB) free; nothing is refused.  `0`: off. |
| `GGML_CUDA_NORM_ROWS_DEBUG` | off | A line for each NORM_ROWS candidate, fused or declined with the reason, every graph evaluation. |
| `GGML_CUDA_VMM_REGION_SELFTEST` | off | At the first GPU start, runs the VMM region selftest on that GPU (PASS as a warning, FAIL as an error).  Needs a GPU with VMM. |
| `GGML_CUDA_WORK_ALLOC_DEBUG` | off | No caller in this build. |
| `GGML_META_SS_VERIFY` | off | Presence-only.  On every split-state cache hit, computes the state again and aborts on a mismatch.  Multi-GPU only. |
| `LLAMA_KV_PARK_DEBUG` | off | Every sequence park, unpark and move, and why one is refused.  Server idle-slot parking (`--kv-unified`). |
| `LLAMA_KV_REGION_SPILL_SKIP` | none | Region tensor indices (in creation order, comma- or space-separated) that never spill; a bisection tool.  Windowed KV only. |
| `LLAMA_KV_STAGE_MIRROR_FAULT` | off | Test hook: every mirror fill is refused, to prove the stage falls back to the in-place read.  Windowed KV only. |
| `LLAMA_KV_STAGE_NO_SERVE` | off | Test hook: fills run, but FA is never given a slot.  Read at every staged launch.  Windowed KV only. |
| `LLAMA_KV_STAGE_POISON` | off | Test hook: sets each ring slot to `0xFF` after its fill; the output is wrong wherever the stage is read.  Read at every fill.  Windowed KV only. |
| `LLAMA_KV_STAGE_VERIFY` | off | After each mirror fill, reads the region again and counts mismatching bytes (a second pass).  Windowed KV only. |
| `LLAMA_RS_ROLLBACK_DEBUG` | off | Presence-only.  One `RSPREP` warning per prepared ubatch of the recurrent memory (token counts, sequences, positions).  Recurrent / hybrid models. |
| `LLAMA_STATE_TIMING` | off (changed here: J7 adds lines) | Presence-only.  Where the time of a batched state copy goes (enqueue, copy, wait, GiB/s, the stage allocation; per-GPU lines with several GPUs). |

## Other

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_RMS_NORM_VEC` | off | A non-zero integer switches `rms_norm` to official llama.cpp's float4 grouping of the sums (its #29720), and this repository's fused norm kernels follow it: each gives the same bits as the unfused `rms_norm` in that grouping.  The one fusion that stands down is the RMS norm that also writes K1's channel maxima (K1 then takes them in a pass of its own).  Changes values (only the order of the sums).  Measured on gfx1201 with this repository's defaults, Qwen3.8-27B UD-Q4_K_XL (2026-12-21): prefill and decode within about 2 % of off, faster in some workloads and slower in others; the token KL against an all-f32 reference (teacher-forced: 16 of the 17 divergence points, leaving out one near-tie that flips under any change, and long Chinese and English texts) is 0.67-1.16 times the default's mean, and 1.45 times at the tool-result copying positions, where changing only the prefill split gives 1.40-1.49. |
| `GGML_HIP_WARP_REDUCE_UPSTREAM` (a compile definition: build with `-DCMAKE_HIP_FLAGS=-DGGML_HIP_WARP_REDUCE_UPSTREAM`) | not defined | Defined, the warp sums of the shared header (`warp_reduce_sum`) take official llama.cpp's order (its DPP / swizzle arm), and so do this repository's hand-written warp sums (MMVQ and its K-split epilogue, mmvk, the int2 output head, the row norms, the Q / K pair and Gated DeltaNet convolution waves); not defined, all of them keep rdna-boosts r453's `__shfl_xor` order. Changes values (only the order of the sums).  Measured as above: speed within about 2 % either way; the token KL is 0.68-1.05 times the default's mean on the divergence points and the long texts, but 3.86 times at the tool-result copying positions (1.53 without the one case where most of it is), so the default stays rdna-boosts' order. |
| `GGML_FORCE_NO_INTEGRATED` | off | Presence-only.  Treats an integrated GPU (APU) as discrete, which turns off the zero-copy host-buffer handling; no effect on a discrete GPU such as the R9700. |

## Test programs

Read only by test programs (`test-backend-ops`, `test-logits-width-probe`): `FA`, `KV`, `LLAMA_TEST_OP_NMSE`,
`LLAMA_TEST_SEED`, `NSEQ`, `RS`, `SPLIT`.
