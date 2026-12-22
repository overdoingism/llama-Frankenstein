# Llama-Frankenstein

**Latest: 2026122216**

Patches for official [llama.cpp](https://github.com/ggml-org/llama.cpp) on AMD RDNA4 (gfx1201, Radeon AI PRO R9700),
**for dense models**.  They sew techniques from published papers, and code from
[llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts), onto llama.cpp, a body sewn together from the
parts of others: hence the name.  Every part targets dense models (Gated DeltaNet hybrids such as Qwen3.8-27B included),
with every layer on the GPU or some of them in host memory.

**MoE models:** these patches do not target them.  Use [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
itself, which carries the MoE work, ours included.

**Pinned target (recommended).**  What the patches are built and measured on; other versions are not tested.  Full SHAs,
trees and where to get each: [BUILD.md](BUILD.md).

| | version |
|---|---|
| Llama-Frankenstein (these patches) | `2026122216` |
| llama.cpp | master `6a72ead81` (2026-12-20) |
| llama-cpp-rdna-boosts code (in the J and G patches) | `v18-8e821c729-r453`, with `v18-8e821c729-r457`'s fix for issue #418 |
| ROCm | 10.0.0 (AMD's TheRock packages; the libraries loaded at run time come from it too) |
| HIP compiler | the clang ROCm 10.0.0 ships: AMD clang 23.0.0git (ROCm llvm-project `8f497e0992fb`) |

| code from | license | what it gave |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT | the engine; the WMMA tile helpers (`mma.cuh`) of J2's own Gated DeltaNet kernel and own f16 GEMM; the K-quant and IQ4_XS block dot products (`vecdotq.cuh`) J3's mmvk calls; the fusion matchers of `fusion.cu` J6 dispatches through |
| [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | MIT | RB: the rdna-boosts code these patches keep, inside the J and G patches (each part in the group it belongs to), with its license and a notice in [`third_party/rdna-boosts/`](third_party/rdna-boosts), every hand-written file it adds or changes headed with its origin; in the groups, its decode-attention band, KQ block table and the table's reuse across layers (J1), the GLU in place (J2), grid-stall padding (J3), graphs of up to 16 tokens (J6), and the behaviour J1-J3's own rewrites of its kernels reproduce |
| [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) | MIT | FW1's fp8 GEMM kernels for K1 and M4: the GEMM, the SwiGLU GEMM and the split-K GEMM (code objects made from that repository and embedded at build time) |

The papers each part follows, and thanks: [STRUCTURE.md](STRUCTURE.md).  Patches only; MIT.  Written with Claude (AI).

## Structure

The seven J groups follow the order of inference, one patch each.  FW1, a separate group, puts K1's and M4's GEMMs on
kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma).  C0001, C0002, C0004, C0006, C0007 and
C0008 are small changes to defaults and to three checks of code that is not ours; G1-G6 are parts outside the inference steps
(model loading, the server's text handling, Windows memory, several GPUs, the server's scheduling, the KV window).  The
rdna-boosts code these patches keep (RB) is inside them, each part in the group it belongs to; the table says what each
group took from it.  The order: J1, J2, J3, J4, J5, J6, J7, FW1, C0001, C0002, C0004, C0006, C0007, C0008, G1, G2, G3,
G4, G5, G6.

| group | part of the engine | what changes | type |
|---|---|---|---|
| J1 | attention | the full-attention layers' KV cache and every kernel that reads it: fp8 prefill attention, a `q8_0r` cache with a batch-invariant decode / verify kernel (for the layers it takes; a draft's verification of up to 31 rows included), 9-16 row verification through the decode kernel, the KV store fused with the norm and RoPE in our own kernel, fully masked KV groups skipped in the band, the band for head 128; from rdna-boosts: the flash-attention kernels (the decode / verify band, the tile and WMMA paths, in our own files) and the KQ mask derived on the device | speed/lossy, speed/diff, speed |
| J2 | prefill | large-batch matmuls in fp8 (K1 and M4; K-quant, MXFP4 and NVFP4 weights), our own Gated DeltaNet prefill (dispatch, convolution and chunked kernel), the logits a prompt ends with from a decode-sized batch, TQ1_0 / TQ2_0 weights on the GPU, the GLU in place; opt-in: an own WMMA f16 GEMM and an f16 batch for a long prompt's last tokens (both on with `FRANK_KQ_BLAS=fp8b`), the output projections in f16; one hipBLASLt handle per GPU, so a model split across two gfx1201 GPUs runs; from rdna-boosts: its MMQ, f32 and WMMA matmul kernels and Gated DeltaNet kernels | speed/lossy, memory, speed, fix |
| J3 | decode / verify | 1-16 token matmuls (mmvk, Q8_0 too); our own fused small kernels (the Q8_1 activation cache, RMS norm and gated activations straight to Q8_1); Gated DeltaNet draft verification with two state planes instead of one per draft token, its convolution state stored in one kernel; fused decode ops; the draft model's output layer scored from an int2 copy, its best candidates recomputed exactly; rollback fixes for recurrent cells that move; from rdna-boosts: its quantized matvec kernels (MMVQ with the RDNA4 k-split, its IQ3_S weights decoded once for every token of a batch, MMVF) | speed/diff, memory, speed, fix |
| J4 | sampling | an end of turn sampled inside the reasoning becomes the reasoning's end tag; an exact top-k fast path; a backend sampler reserves its buffers once per width; from rdna-boosts: the penalties' read API | guard, speed |
| J5 | speculative decoding | the draft width from the acceptance, drafts of one length for slots verifying together, n-gram drafts from the prompt, an opt-in lenience for sampled drafts; an MTP draft reads the target's hidden rows on the device; the target's speculative checkpoint kept on the device; a DFlash draft whose every layer has a sliding window reads only the prompt's tail; from rdna-boosts: the draft's reserve width, KV alignment and preload | speed, speed/trade-off, sampling, memory |
| J6 | step issue | the speculative loop on the GPU, with a DFlash2 draft model: sampling, draft acceptance and the next step's input on the device, two sequences in one step, each step checked by the host; the cells it writes keep their M-RoPE positions, so the next prompt keeps the derived mask; graphs replayed up to 16 tokens; fusions dispatched through official llama.cpp's `fusion.cu`; a large host input copied before the step that reads it; from rdna-boosts: its fusions, graph keys and scheduling, and the backend's device allocation | speed, guard, fix |
| J7 | state between requests | prompt cache and context checkpoints in pinned memory, saved in the background, cut on the batch grid; new prompt-cache buffers of 64 MiB or more on huge pages; from rdna-boosts: batched pinned state copies, KV parking and idle slots kept, checkpoint and prompt-cache buffer reuse | speed |
| FW1 | prefill (K1's and M4's GEMMs) | K1's and M4's fp8 GEMMs on frankenstein-wmma's kernels, all of them (hipBLASLt is not asked), their operands written in the WMMA fragment layout (no LDS in the main loop); where hipBLASLt would split K, its split-K kernel does the same split in one launch; a SwiGLU's gate and up matmuls and the GLU as one GEMM.  Bit-identical to hipBLASLt; on by default with one gfx1201, and with `FRANK_KQ_BLAS_EXT_FRAG=1` on several | speed |
| C0001-C0008 | defaults and three checks | C0001 sets ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` by default on Linux; C0002 the HIP compute-buffer margin to 5 % (rdna-boosts' default: 10 %); C0004 rejects a request to continue an empty final assistant message (400); C0006 has official llama.cpp's memory-range check of a fusion window also check a leaf in the compute buffer; C0007 turns official llama.cpp's convert scratch (#34122) off by default; C0008 leaves a chain of ADD / MUL nodes unfused when an operand's memory partly overlaps the chain's output.  `FRANK_ALL=0` keeps the behaviour of the code C0001, C0002, C0004 and C0007 change | speed, memory, guard, fix |
| G1 | model loading | the model scan: data in a GGUF file that no loader reads, and a chat template that injects commands, stop the load (on by default; `--no-model-scan`, `--no-chat-template-scan`) | guard |
| G2 | server text | special-token strings in tool results, tool-call arguments and assistant text stay text | guard |
| G3 | Windows memory | the free VRAM from WDDM (rdna-boosts'), the available RAM, and the working set released after the weights are uploaded | memory |
| G4 | several GPUs | rdna-boosts' all-reduce for a tensor split (internal pipeline, copy engine, RCCL only where the copy engine cannot be set up) and the meta backend's split plans | speed |
| G5 | server scheduling | rdna-boosts' max-min fair share of the prompt window between prefilling slots; its KV admission and full stop, which run only with `--no-kv-unified-preempt` (official llama.cpp's preemption handles a full cache by default) | speed, guard |
| G6 | KV window | rdna-boosts' KV window: a VMM region and KV cells spilled to host memory, its H2D bandwidth calibration and `--fit`'s staging estimate | memory |

What each group contains, its switches, sources and references, and the lossy parts with their KLD:
[STRUCTURE.md](STRUCTURE.md).

## Performance

Qwen3.8-27B on a Radeon AI PRO R9700, Linux: this repo's defaults and the command under
[Run and switches](#run-and-switches) (for MXFP4 only the model changes).

| model | prefill t/s, 8K / 32K | decode t/s, 8K / 32K |
|---|---|---|
| UD-Q5_K_M (official) | 3028 / 2871 | 69.9 / 61.6 |
| MXFP4 | 3274 / 3080 | 87.9 / 75.6 |

A public-domain novel (PG-19 #4047, *The Leavenworth Case*) and a request for a review, 8,163 and 32,709 tokens; prefill
without the prompt cache, decode 512 greedy tokens with the DFlash2 draft; median of 3 rounds after a warm-up
(the rounds gave the same tokens; spread under 0.9 %).  Measured 2026-12-15 on version `2026121517`, with the server
seeing one of the machine's two R9700 cards.

## History

| date | update |
|---|---|
| 2026&#8209;11&#8209;30 | [A fresh start](HISTORY.md#2026-11-30-a-fresh-start), version `2026113013`: J1-J7 and FW1 on `v18-919794500-r382` |
| 2026&#8209;12&#8209;07 | Updates from 2026-12-01 on, the last of them [J2 v17.4 (part a)](HISTORY.md#2026-12-07-j2-v174-part-a), version `2026120721`; among them [rdna-boosts r415, J3 v7.1, FW1 v4 and v5](HISTORY.md#2026-12-04-rdna-boosts-r415-j3-v71-fw1-v4-and-v5), [FW1 v6, a crash on MoE models fixed](HISTORY.md#2026-12-04-fw1-v6-a-crash-on-moe-models-fixed), [rdna-boosts r440, X2 for MoE models, C0001-C0004](HISTORY.md#2026-12-07-rdna-boosts-r440-x2-for-moe-models-c0001-c0004) and [J2 v17.3 (part a), C0005](HISTORY.md#2026-12-07-j2-v173-part-a-c0005) |
| 2026&#8209;12&#8209;15/16 | Official llama.cpp as the base, dense models only, in three updates, the last of them [Official llama.cpp 4f0f9685e, RB smaller](HISTORY.md#2026-12-16-official-llamacpp-4f0f9685e-rb-smaller), version `2026121621`: the base follows official llama.cpp to `4f0f9685e`; RB v6 gives back to official llama.cpp what our builds do not use and drops a fusion that measured even; T0139J2 merged into J2 (v20) and FW1 (v7); sixteen patch files.  Before it: [Official llama.cpp as the base, dense models only](HISTORY.md#2026-12-15-official-llamacpp-as-the-base-dense-models-only), version `2026121517` (RB carries the rdna-boosts code the groups need; X2 and C0005 removed; G1-G3 new; Performance measured again), and [T0139J2: K1 and M4 on several GPUs](HISTORY.md#2026-12-15-t0139j2-k1-and-m4-on-several-gpus), version `2026121521` (one hipBLASLt handle per GPU, so a model split across two gfx1201 GPUs no longer stops on the second one) |
| 2026&#8209;12&#8209;21/22 | Official llama.cpp 6a72ead81, RB inside the groups, in two updates, the last of them [C0008, IQ3_S weights decoded once per batch, low-GQA attention in the band](HISTORY.md#2026-12-22-c0008-iq3_s-weights-decoded-once-per-batch-low-gqa-attention-in-the-band), version `2026122216`: [the first](HISTORY.md#2026-12-21-official-llamacpp-6a72ead81-rb-inside-the-groups) (`2026122119`) follows official llama.cpp to `6a72ead81`; RB gives back more to official llama.cpp and is split into the groups (no RB patch file any more; G4-G6 new); a full KV cache is handled by official llama.cpp's preemption; the second adds C0008 (a fused ADD / MUL chain that overlaps its output) and rdna-boosts r583's IQ3_S matvec (J3), low-GQA models' verify batches in the band (J1) and clears the compiler warnings; twenty patch files |

The version is the date and hour (24-hour, UTC+8) of the commit that last changed the patches or the build guide, with
`.2` and so on for another such release in the same hour; an update of the other documents keeps it.  Every update in
detail: [HISTORY.md](HISTORY.md).

## Reproduction conditions

What follows records how the numbers above were obtained (the pinned sources, the build, the command and the switches) so
that the measurements can be repeated.  It is not a recommendation to run these patches, and no binaries are published
here.

### Build

| what | pinned at |
|---|---|
| llama.cpp | commit `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (master, 2026-12-20); the same commit is the tag `pin/llama.cpp-6a72ead81` in [overdoingism/llama-cpp-rdna-boosts](https://github.com/overdoingism/llama-cpp-rdna-boosts), kept in case the original goes away |
| this repository | the twenty patch files in [`patches/`](patches), all of them, in the order J1 to J7, FW1, the C patches, G1 to G6 (rdna-boosts' license and notice in [`third_party/rdna-boosts/`](third_party/rdna-boosts)) |
| frankenstein-wmma | commit `409c9fe40b240a621de3d422920b9f4710851067`: the code objects `frank_v2.co`, `frank_v2_glu.co` and `frank_v2_gsu.co`, embedded with `GGML_HIP_FRANK_WMMA_DIR` |
| ROCm | 10.0.0 with hipBLASLt, the HIP code compiled for gfx1201 |

The method, the principles, a tree hash to check after each stage and the pitfalls, for Linux and Windows:
[BUILD.md](BUILD.md).  It states conditions to meet rather than a script, for a person or an AI agent.  A group alone is
not guaranteed to build: turn parts off with their switches instead.  On another release check with `git apply --check`
first; a new llama.cpp base needs a new set.  The [GitHub Actions workflow](.github/workflows/windows-gfx1201.yml)
can build a Windows package when run by hand (none is published here), with
[`run-server-sample.ps1`](packaging/windows/run-server-sample.ps1): the command below, with the two model paths to fill in.

**Windows:** from version `2026121517` on, nothing is built or checked on Windows: the Windows test machine's card has
moved to the Linux one.  The Windows notes in [BUILD.md](BUILD.md), the workflow and `packaging/windows/` were written for
earlier versions and are not checked against this one.

Tested on gfx1201 only.  On RDNA3 the RDNA4 paths stay off: use rdna-boosts itself, as for MoE models.  gfx1200 (RX 9060 XT) takes them but is
untested (build with `GPU_TARGETS=gfx1200`).

### Run and switches

The command behind the [Performance](#performance) numbers (Linux; on Windows the same in PowerShell):

```bash
./llama-server -m Qwen3.8-27B-UD-Q5_K_M.gguf -ngl 99 -c 131072 --kv-unified \
  -ub 2048 -b 2048 -fa on -ctk q8_0r -ctv q8_0r \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 5 \
  --spec-type draft-dflash \
  --spec-draft-sampling probabilistic
```

| parameter | why |
|---|---|
| `-ub 2048 -b 2048` | J2's prefill matmuls are fastest on 2048-token batches (and take small weights only from 1024 tokens).  The compute buffer grows by about 1.1 MiB per ubatch token: lower it (e.g. 1536) if a long context does not fit. |
| `-fa on -ctk q8_0r -ctv q8_0r` | J1's `q8_0r` cache (the same memory as `q8_0`) and its decode / verify kernel.  The fp8 prefill attention runs on `q8_0r` and `q8_0`, the 9-16 row halves only on `q8_0`; on `q8_0r` a draft's verification of up to 31 rows runs on the `q8_0r` kernel (`FRANK_FA_Q8R_PACKED`).  A layer the `q8_0r` kernel does not take (a head size other than 256, as the DFlash2 draft model's; more than 6 query heads per KV head; attention sinks) keeps `q8_0` and logs it. |
| `-md ... -ngld 99 --spec-draft-n-max 5`, `--spec-type draft-dflash` | The DFlash2 draft model, for Qwen3.8-27B only ([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M).  The adaptive width, the int2 draft head and the GPU-resident loop act only with it; mmvk's default and the Gated DeltaNet verification act with any drafts.  With any other model leave out the last three lines. |
| `--spec-draft-sampling probabilistic` | llama.cpp's own: sampled drafts, verified exactly by rejection sampling (it matters at temperature > 0).  J5's lenience (lossy, off by default) builds on it. |
| `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-max 30 --spec-ngram-mod-n-match 30` | Not in the command above.  J5's n-gram drafts from the prompt act only with an n-gram type, put before DFlash2; with them the n-min defaults to 1.  A cap above 15 needs version `2026120302` or later (J2 v17; earlier versions stop llama-server at an assert): here a cap of 30 made a whole-file rewrite 22 % faster than 15 and left other requests unchanged. |
| `--poll` | Nothing to set.  Windows builds have no OpenMP, so at llama.cpp's default `--poll 50` the CPU thread pool would spin after the CPU part of every step (4.2-4.4 cores on a Ryzen 7 5700G while generating, 0.85-0.91 at 0, the same speed and text): J6 makes `--poll 0` the default there. |

**Environment.**  `HSA_USERPTR_FOR_PAGED_MEM=0` is ROCm's own variable, Linux only; C0001 sets it by default before the
runtime starts (a value you set is kept, and `FRANK_ALL=0` leaves ROCm's default).  By default ROCm allocates pinned host
memory (`hipHostMalloc`, llama.cpp's `ROCm_Host` buffers) as pageable pages registered with the GPU; when the kernel swaps
out or moves one (memory pressure, compaction), the driver stops every GPU queue of the process until the page is back
(5-440 ms at a time, often several in a row).  With `0` the driver allocates them instead and they stay put: under the same
memory pressure, 23 stalls (1.16 s over 19 requests) became none, with the same output and speed.  The cost: those buffers
(about 0.7 GB with every layer on the GPU) stay in RAM, and with large weights in host memory (partial offload without
mmap) they count against the driver's limit.

**Switches.**  Every part has an environment variable, read once at startup.  Everything is on by default, the lossy K1,
F8 and M4 included (they are part of what the numbers above measure), except the parts marked opt-in.
`0` turns a part off; `FRANK_ALL=0` turns off every part that changes values or the order of work, and that build is the
reference of the KLD figures ([STRUCTURE.md](STRUCTURE.md#lossy-parts), [HISTORY.md](HISTORY.md)).  Every switch, its values and its default: [SWITCHES.md](SWITCHES.md); RB's own: [SWITCHES-RB.md](SWITCHES-RB.md).

**What to check at run time:**

- The startup log shows `mmvk on (...)`, `FRANK_KQ_BLAS: hipBLASLt found; K1 prefill GEMM in fp8` and
  `K1 warm-up (2048 tokens, ...): fp8 GEMM ready for 8 shapes`, and with the draft model
  `int2 coarse head for output.weight (...)`.  `hipBLASLt has no ... kernels` means hipBLASLt did not find its gfx1201
  kernels and K1 stays off ([BUILD.md](BUILD.md#pitfalls)).
- K1 is on by default only when every GPU the program sees is a gfx1201, and J3's int2 draft head and J6's loop only with
  one GPU: if HIP also sees a CPU's integrated GPU (`found 2 ROCm devices`), hide it with `HIP_VISIBLE_DEVICES`.
- Several GPUs: K1 and M4 keep one hipBLASLt handle per GPU (J2 from v20, before that T0139J2), so a model split across two gfx1201 GPUs runs
  (checked on two R9700s: the server loads, K1 warms up on both and answers).  With more than one GPU, FW1, J3's int2 draft
  head and J6's loop are off by default, and G4 (rdna-boosts' code) pads the prefill's KV length to a multiple of 8192
  (`LLAMA_KV_N_PAD_PREFILL`), which changes how the attention is split: the tokens can then differ from one GPU's where
  the top two are nearly tied.  With `LLAMA_KV_N_PAD_PREFILL=0`, two GPUs gave the same tokens and log-probabilities as
  one.  To keep the program on one GPU, show it one (`HIP_VISIBLE_DEVICES`, or `ROCR_VISIBLE_DEVICES` with the GPU's
  UUID from `rocminfo`).  Speed with several GPUs is not measured here.
- Two things sit outside `--fit`: J3's int2 draft head (about 0.4 GiB with the DFlash2 draft model) and J6's loop
  (0.13 GiB).  On Windows a device allocation that does not fit does not fail: it lands in shared GPU memory and everything
  slows down (the first prefill is far below its usual speed).  Task Manager's shared GPU memory also counts pinned host
  memory, which is RAM, not spilled VRAM: J7's prompt-cache and checkpoint pools (about 13 GiB with this command) and the
  mapped token embedding (0.8 GiB).

## Timestamp

Some commits of `main` are timestamped: a manifest of the sha256 of the commit's `git archive` and of each of its files
carries RFC 3161 timestamps (FreeTSA, DigiCert) and an OpenTimestamps proof, in [`stamps/`](stamps/) (one folder per
commit; [`stamps/README.md`](stamps/README.md) says how to check them).  A commit cannot carry its own digest, so the
folder of a stamped commit is added by the commit right after it.  Stamped so far:
`0c52fb8fe1d9` (the first commit of this history; the manifest's sha256
`c00eb793b147159093f46ed436aa7ec03117dc1f4c065460c3b58c6c45ad17fd`), `30d68f40145f`, `d0a804a43920`, `82a8a645fa59`.

## Notice

These patches are offered for research and evaluation.  Every part can be turned off with its switch
([SWITCHES.md](SWITCHES.md)).  Code from other projects is credited under its license in the file headers and in
[STRUCTURE.md](STRUCTURE.md), which also lists the papers each part follows.

## Thanks

To stew675 and the rdna-boosts contributors, to Deadcode and the radiance contributors, and to the llama.cpp / ggml
community.  The authors of the papers we follow are listed in [STRUCTURE.md](STRUCTURE.md).

## Note

Issues and pull requests may not get an answer here.  For problems, try a frontier cloud model first.
