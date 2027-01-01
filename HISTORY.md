# History

What changed in each update, newest first; the short table is in the [README](README.md#history).  The speed of the current version is in the
[README](README.md#reproduce-and-performance).  Written with Claude (AI).

Unless an entry says otherwise, an update gives the same output as the one before it, or differs only in the last bits and at near ties.  Recent
updates were checked with: the logits and the KV state of small batches and prefills, a set of server requests, 4 slots with 16 requests at once,
official llama.cpp's `test-llama-archs`, `test-server-component` and `test-backend-ops` (only known failures), and all switches off against the
rdna-boosts code alone.

## 2027-01-01: Official llama.cpp 6ea86e841, Muse-Glimmer, weights of up to 3 bits, 9 to 16 tokens a batch

Version `2027010115`.  Twenty patch files, all with new names: J1 v27.1, J2 v27.1, J3 v33, J4 v4.1, J5 v11, J6 v31, J7 v9.1, FW1 v13, the six C patches v1, G1 v2, G2 v1.1,
G3 v2, G4 v1.2, G5 v1, G6 v2.1.  The assembly kernels are the same.

**A fix for models with sliding-window layers** (Gemma 4, Muse-Glimmer) with a DFlash2 draft model: since the version of 2026-11-30 their output was wrong in the GPU-resident loop,
and two requests at once could fail with HTTP 500.  In an older version set `FRANK_STEP_LOOP=0`.  The loop now runs for these models and gives the host path's output (J6).

- **Base**: official llama.cpp `6ea86e841`, 134 commits after `52fa5cbd2`.  The server saves a conversation to the prompt cache before another one takes its slot (#35898), and a speculative
  step no longer waits for an idle thread (#36248).
- **Batches of 9 to 16 tokens** (a draft of 8 or more, or two sequences verifying their drafts together) are faster: K-quants, IQ4_NL, IQ4_XS and the types of up to 3 bits have a kernel
  of this repository, the matmuls that read one input go out as one launch, and the norm, gate or GLU in front writes their quantized input (J3, `FRANK_MMQ_FEW_KQ`, `FRANK_MMQ_FEW_IQ`,
  `FRANK_MMQ_FEW_FUSE`, `FRANK_PAIR_FEW`).
- **Drafts of 8 to 15 tokens** (J5, J1): with a DFlash2 draft model that writes blocks of 16, such as Muse-Glimmer's, `--spec-draft-n-max` of 8 or more drafts that many tokens every step
  and runs in the loop.  Sequences that decode together draft at most 5 each (`FRANK_DFLASH_SHARED_MAX`).
- **Prefill with weights of up to 3 bits** (Q2_K, Q3_K, IQ1_*, IQ2_*, IQ3_*): converted to fp8 in one step, and the SwiGLU GEMM takes them (J2, FW1, `FRANK_KQ_BLAS_DIRECT_IQ`).
- **Prefill attention with 16 query heads per KV head** (Muse-Glimmer's global layers) in fp8 with int8 scores from 12288 KV cells on: faster, and closer to exact attention than the f16
  kernel (J1, `FRANK_FA_FP8_G16`; [lossy parts](STRUCTURE.md#lossy-parts)).  Their verify batches use the decode band (`FRANK_FA_BAND_LOWGQA`).
- **Sliding-window models** reuse the graphs of batches of more than 8 tokens (J1, `FRANK_KQ_MASK_DERIVED_REUSE`).
- **One model over several GPUs by layers**: rdna-boosts r705's deferred scheduler wait, off by default (G4, `GGML_SCHED_DEFER_ALLOC_SYNC`).
- Official llama.cpp's new few-row kernel for RDNA4 (#33411) is held back where it is slower here or would make a result depend on the batch: up to 8 tokens, and Q8_0 weights, which
  it takes twice as long for (J3, `FRANK_MMQ_FEW_OFFICIAL=1` gives its own choice back).
- The RDNA4 dense matvecs moved out of official llama.cpp's `mmvq.cu`, whose configuration was rewritten (#36068), into `mmvq-own.cu` (J3).
- **[Suggested settings per model](REPRODUCE.md#suggested-settings-per-model)**, new.  The README has building, reproducing and the speeds in one section.

## 2026-12-28: Official llama.cpp 52fa5cbd2, ternary models, coupled drafts, K1's activations as f16

Version `2026122823`.  Twenty patch files, all with new names: J1 v23.1, J2 v25.1, J3 v29, J4 v4.1, J5 v10, J6 v26.1, J7 v9, FW1 v12, the six C patches v1, G1 v2, G2 v1,
G3 v2, G4 v1.1, G5 v1, G6 v2.1.  The assembly kernels are the same.

**Two things change the output:** K1's activations as f16 (a long text can take another word at a near tie; `FRANK_KQ_BLAS_ACT16=0` gives the old
values), and the sampling of requests with a temperature.

- **Base**: official llama.cpp `52fa5cbd2`, 36 commits after `830f776cd`; our kernels compile to the same GPU code.  `--act-type bf16` (#33975) falls
  back to f32 on AMD GPUs.
- **frankenstein-wmma is no longer pinned**: the build takes its latest `main` ([BUILD.md](BUILD.md)).  Two new code objects, `frank_v2_glu16.co` and
  `frank_v2_geglu16.co`.
- **Faster prefill.**  The kernels that make K1's activations hand them over as f16 instead of f32 (FW1 v12, `FRANK_KQ_BLAS_ACT16`; how much the values
  move: [STRUCTURE.md](STRUCTURE.md#lossy-parts)).  The output norm and gate of a Gated DeltaNet layer run as one kernel (J3 v29,
  `FRANK_FUSE_GDN_TAIL`).
- **Ternary models** (Ternary-Bonsai: weights of -1, 0 or +1 times a scale, in a rotated basis) are faster in every part: the rotated inputs in one launch
  (J2, `FRANK_FWHT_FUSE`, `FRANK_FWHT_FUSE_IN`), Q2_0 weights in mmvk (J3, `FRANK_MMVK_EXT` bit `32`), in K1 and in the SwiGLU GEMM (FW1).  DFlash2 drafts
  work with them (J5): the draft model applies the target's rotation; before, no draft was accepted.  Best cap here: `--spec-draft-n-max 3`.
- **Coupled drafts take the place of the lenience** (J5 v10, J6).  With `--spec-draft-sampling coupled` and a temperature above 0, draft and target draw
  each token with the same noise, and a draft is kept when both drew the same one.  The output follows the model's distribution exactly, and with a seed the
  text is the same with and without drafts.  Fewer drafts are kept than with the lenience.
  - `FRANK_SPEC_BOOST` or the request field `frank_spec_boost` (off by default, lossy) keeps more drafts.
  - `FRANK_SPEC_LENIENCE` and `frank_spec_lenience` are gone; the server warns when the variable is set.
  - `--spec-draft-sampling probabilistic` is official llama.cpp's own again and no longer runs in the GPU-resident loop at a temperature above 0.
- **Two slots verifying drafts together** (9 to 16 tokens a batch) are a little faster: the 24-bit scale multiply of rdna-boosts r661 (PR #667 by
  briansp2020), for Q6_K weights too (J3).
- **Sampling on the host** (J4 v4.1): without penalties or biases official llama.cpp's own top-k fast path (#32458) runs; with them, ours.
- **Performance** measured again for the README, which is shorter now: the command and its parameters are in [REPRODUCE.md](REPRODUCE.md).  A logo.  The timestamp
  proofs are kept outside this repository.  The unused Windows package files and the GitHub Actions workflow are removed.

## 2026-12-26: Official llama.cpp 830f776cd; J1 v23, J3 v26, J6 v24, FW1 v10

Version `2026122600`.

- **Base**: official llama.cpp `830f776cd`, 147 commits after `6a72ead81`.  A GLU computed in its gate's memory is official llama.cpp's now (#34944), and
  J2's own with `FRANK_GLU_INPLACE` is gone.  Its Gated DeltaNet fusions were measured against ours again; ours are faster and stay.
- **Gemma 3 / 4 and other models with post norms**: fewer small kernels per layer.  Gemma 4's V norm runs with the kernel behind it (J1,
  `FRANK_KVW_VNORM`), a Q with a norm of its own joins the Q / K pair (J1), a post norm runs with the residual and the next norm (J3, `FRANK_POST_NORM`),
  and a GeGLU FFN is one GEMM in prefill (FW1, `FRANK_KQ_BLAS_EXT_GLU`).
- **All models with a GLU**: at 1-8 tokens the GLU writes the next matmul's Q8_1 rows directly (J3, `FRANK_GLU_Q8`).
- **J2 v24.1**: Q5_K weights at 9-16 tokens keep the load of their scales from before #35431, which is slower on RDNA4.  A fix: the fusion of beta's sigmoid
  leaves BF16 q / k / v to official llama.cpp.
- From the base: `--kv-offload-dir`; `--prompt-hints` (on); the user configuration moves from `~/.config/llama.cpp` to `~/.config/llama` at the first start.

## 2026-12-24: J1 v22, J3 v24, FW1 v9, G1 v2

Version `2026122422`.

- **ROCm 10.2.0** instead of 10.0.0.  Its compiler makes some kernels slower; those keep their speed through [`kernel-asm/`](kernel-asm/README.md) (new,
  optional: 40 kernels as assembly) and changes in J1 and J3.  Still slower than with 10.0.0: BF16 weights in steps of 12 tokens and the start of the server,
  both slightly.
- **J3**: a fix for draft verification with one active slot, which had lost a fusion since `2026122119`.  An MTP draft scores its output layer from the int2
  copy as a DFlash2 draft does (`FRANK_HEAD_INT2`); a cap of 5 is then the best on average.
- **J1**: 256-dim heads with a `q8_0` or `f16` cache and drafts take the decode / verify band from 2048 KV cells (`FRANK_FA_BAND_H256_SPEC`), and the split of
  the KV cache over blocks no longer depends on the ROCm version (`FRANK_FA_SPLIT`).  Both sum in another order: other last bits.
- **FW1 v9**: a SwiGLU FFN with BF16 weights as one GEMM in prefill (`FRANK_BF16_GLU`).
- **G1 v2, the model scan**: links in a chat template are findings; text-to-speech templates are rendered too; a refusal names the template's sha256
  ([STRUCTURE.md](STRUCTURE.md#g1-the-model-scan)).

## 2026-12-22: C0008, IQ3_S weights decoded once per batch, low-GQA attention in the band

Version `2026122216`.

- **C0008** (new): a chain of ADD or MUL nodes stays unfused when an operand's memory partly overlaps the chain's output.
- **J1 v15**: models with 128-dim heads and 1-4 or 8 query heads per KV head (Mistral-7B, phi-4, Llama-3-8B, Qwen3-32B) verify drafts in the decode / verify
  band on an `f16` cache (`FRANK_FA_BAND_LOWGQA`).  Other sums than before, so a token can depend on how many drafts were verified with it.
- **J3 v19**: the k-split matvec decodes IQ3_S weights once for every token of a batch.

## 2026-12-21: Official llama.cpp 6a72ead81, RB inside the groups

Version `2026122119`.

- **Base**: official llama.cpp `6a72ead81`, 223 commits after `4f0f9685e`.  A full KV cache is handled by official llama.cpp's preemption
  (`--kv-unified-preempt`, on); rdna-boosts' admission and full stop run only with `--no-kv-unified-preempt`.
- **RB is no longer a patch of its own**: each part of the rdna-boosts code is in the group it belongs to (G4, G5 and G6 are new), and what these builds do not
  use went back to official llama.cpp.
- C0006 and C0007 are new, C0003 is removed.  FW1 v8.1: with `FRANK_KQ_BLAS_EXT_FRAG=1` several gfx1201 GPUs each load its kernels.
- Where two slots verify together the values change (official llama.cpp's few-row kernels).

## 2026-12-16: Official llama.cpp 4f0f9685e, RB smaller

Version `2026121621`.  Base: official llama.cpp `4f0f9685e`.  RB gives back code for other GPUs, for MoE models and for other model families.

## 2026-12-15: T0139J2: K1 and M4 on several GPUs

Version `2026121521`.  K1 and M4 keep one hipBLASLt handle per GPU; before, a model split over two gfx1201 GPUs stopped the server.  With more than one GPU the
prefill's KV length is padded (`LLAMA_KV_N_PAD_PREFILL`), so tokens can differ from one GPU's at near ties.

## 2026-12-15: Official llama.cpp as the base, dense models only

Version `2026121517`.  Every patch file is new.

- **The base is official llama.cpp** (`4a32c88fe`) instead of an rdna-boosts release; the rdna-boosts code the groups build on (RB, from r453) comes with the
  patches.
- **Dense models only.**  X2 and C0005, the parts for MoE models, are gone; use rdna-boosts for those.
- Our earlier pull requests to rdna-boosts are in the groups now, and our own kernels stand in for RB's in the KV store, the Gated DeltaNet prefill and the
  small fused kernels (`FRANK_OWN_KVW`, `FRANK_OWN_GDN`, `FRANK_OWN_FUSE`).
- The fused kernels' Q8_1 correction sums follow official llama.cpp's #31247; this changes the output ([lossy parts](STRUCTURE.md#lossy-parts)).
- All switches are `FRANK_*` names; an old name only warns ([SWITCHES.md](SWITCHES.md#old-names)).
- From this version on nothing is built or checked on Windows.

## 2026-12-07: J2 v17.4 (part a)

Versions `2026120704`, `2026120715` and `2026120721`, on rdna-boosts r440.  C0001-C0004 and, for MoE models, X2 and C0005 are new (X2 and C0005 left with
`2026121517`).  The GPU-resident loop runs only with a DFlash2 draft model (J6 v13); an MTP draft reads the target's hidden rows on the device (J5 v4).  J2 v17.1
to v17.4: the Gated DeltaNet convolution's prefill form in more cases, and two safety fixes in it.

## 2026-12-04: rdna-boosts r415, J3 v7.1, FW1 v4 to v6

Versions `2026120411` and `2026120414`.  The SwiGLU GEMM no longer takes a second pass over the channel maxima (v4); every K1 / M4 GEMM runs on
frankenstein-wmma's kernels, the split of K included (v5); v6 fixes a crash v4 brought in on models with a SwiGLU narrower than 1024.

## 2026-12-03: rdna-boosts r403, J2 v17 and J3 v7

Version `2026120302`.  J2 v17 fixes an assert that stopped llama-server with an n-gram draft cap above 15; J3 v7 replays a pending rollback once instead of twice
when a long draft is saved.

## 2026-12-02: FW1 v3, the kernels fixed

Version `2026120204`.  The kernels of 2026-11-29 could give occasional wrong sums, depending on timing: a load could overwrite operands that an unfinished matrix
instruction still read.  Fixed in frankenstein-wmma `2ed6126`.

## 2026-12-01: rdna-boosts r383, J1 v6 and J6 v12

Version `2026120123`.  On a `q8_0r` cache the verification of 9-31 tokens runs on the `q8_0r` kernel (J1 v6, `FRANK_FA_Q8R_PACKED`); the cells the loop writes carry
their M-RoPE positions, so the next prompt keeps the derived mask (J6 v12).

## 2026-11-30: KLD measured on r382

UD-Q5_K_M: the mean KLD per token without the largest one, over 400 teacher-forced tokens after an 8K / 32K prefix of a Chinese and an English text, against
`FRANK_ALL=0`.  In brackets, the multiple of the run-to-run floor.  Generation: the worst of batches of 1, 6 and 16 tokens; prompt processing: one 400-token batch,
as in tools that score every token of a prompt.

| prefix | KLD, generation (zh / en) | KLD, prompt processing (zh / en) |
|---|---|---|
| 8K | 0.0042 (1.5×) / 0.0018 (2.3×) | 0.040 (5.1×) / 0.0076 (5.4×) |
| 32K | 0.0035 (1.4×) / 0.0008 (1.4×) | 0.038 (5.4×) / 0.0024 (3.5×) |

## 2026-11-30: a fresh start

Version `2026113013`, on rdna-boosts r382: J1 v5, J2 v16, J3 v6, J4 v1, J5 v3.1, J6 v11, J7 v3.2, FW1 v2.  This repository starts again here; the versions before it
are archived.
