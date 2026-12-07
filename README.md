# Llama-Frankenstein

**Latest: 2026120721**

Patches for [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) on AMD RDNA4 (gfx1201, Radeon AI PRO
R9700).  They sew techniques from published papers onto llama.cpp and rdna-boosts, a body sewn together from the parts of
others: hence the name.  Most optimizations target dense models; on a MoE model, X2 takes the routed experts' prefill
matmuls of Q4_K, Q5_K and Q6_K weights, and the experts' decode matmuls stay on the rdna-boosts paths.

**Pinned target (recommended).**  What the patches are built and measured on; other versions are not tested.  Full SHAs,
trees and where to get each: [BUILD.md](BUILD.md).

| | version |
|---|---|
| Llama-Frankenstein (these patches) | `2026120721` |
| llama.cpp | master `81a22ceb7` (build `b12866`) |
| llama-cpp-rdna-boosts | `v18-81a22ceb7-r440` |
| ROCm | 10.0.0 (AMD's TheRock packages; the libraries loaded at run time come from it too) |
| HIP compiler | the clang ROCm 10.0.0 ships: AMD clang 23.0.0git (ROCm llvm-project `8f497e0992fb`) |

| code from | license | what it gave |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT | the engine; the WMMA tile helpers (`mma.cuh`) of J2's own Gated DeltaNet kernel and own f16 GEMM; the K-quant and IQ4_XS block dot products (`vecdotq.cuh`) J3's mmvk calls; the routed-expert row ids (`mm_ids_helper`) and the K-quant scale arithmetic (`load_tiles_q4_K`) X2 builds on |
| [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | MIT | the RDNA4 base these patches apply to; its decode-attention band, KQ block table and the table's reuse across layers (J1), the GLU in place (J2), grid-stall padding (J3), graphs of up to 16 tokens (J6), the routed-expert tile descriptors X2 reuses |
| [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) | MIT | FW1's fp8 GEMM kernels for K1 and M4: the GEMM, the SwiGLU GEMM and the split-K GEMM (code objects made from that repository and embedded at build time) |

The papers each part follows, and thanks: [STRUCTURE.md](STRUCTURE.md).  Patches only; MIT.  Written with Claude (AI).

## Structure

The patches are seven groups, numbered in the order of inference.  Each is one patch, except J2, which is two (J2 v17 is
both files): its part b is applied after J7, because it needs J4-J7's server and state code.  FW1, a separate group, puts
K1's and M4's GEMMs on kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma).  C0001-C0004 are
small changes to defaults and to one server check, and C0005 a fix for Qwen4 with several sequences.  X2 is the first group
for MoE models only.  The order: J1, J2 part a, J3, J4, J5, J6, J7, J2 part b, FW1, C0001, C0002, C0003, C0004, X2, C0005.

| group | part of the engine | what changes | type |
|---|---|---|---|
| J1 | attention | the full-attention layers' KV cache and every kernel that reads it: fp8 prefill attention, a `q8_0r` cache with a batch-invariant decode / verify kernel (for the layers it takes; a draft's verification of up to 31 rows included), 9-16 row verification through the decode kernel | speed/lossy, speed |
| J2 | prefill | part a: large-batch matmuls in fp8 through hipBLASLt (K-quant, MXFP4 and NVFP4 weights), fused Gated DeltaNet prefill on an own chunked kernel, the logits a prompt ends with from a decode-sized batch; part b (applied last): an own WMMA f16 GEMM and an f16 batch for a long prompt's last tokens (both opt-in; both on with `FRANK_KQ_BLAS=fp8b`), the f16 conversion's batch amax from the kernels that write its input, fp8 scales as powers of two, the output projections in f16 (opt-in) | speed/lossy, memory, speed, fix |
| J3 | decode / verify | 1-16 token matmuls; Gated DeltaNet draft verification with two state planes instead of one per draft token; fused decode ops; the draft model's output layer scored from an int2 copy, its best candidates recomputed exactly | speed/diff, memory, speed |
| J4 | sampling | an end of turn sampled inside the reasoning becomes the reasoning's end tag | guard |
| J5 | speculative decoding | the draft width from the acceptance, drafts of one length for slots verifying together, n-gram drafts from the prompt, an opt-in lenience for sampled drafts; an MTP draft reads the target's hidden rows on the device | speed, speed/trade-off, sampling |
| J6 | step issue | the speculative loop on the GPU, with a DFlash2 draft model: sampling, draft acceptance and the next step's input on the device, two sequences in one step, each step checked by the host; the cells it writes keep their M-RoPE positions, so the next prompt keeps the derived mask | speed, guard |
| J7 | state between requests | prompt cache and context checkpoints in pinned memory, saved in the background, cut on the batch grid | speed |
| FW1 | prefill (K1's and M4's GEMMs) | K1's and M4's fp8 GEMMs on frankenstein-wmma's kernels, all of them (hipBLASLt is not asked), their operands written in the WMMA fragment layout (no LDS in the main loop); where hipBLASLt would split K, its split-K kernel does the same split in one launch; a SwiGLU's gate and up matmuls and the GLU as one GEMM.  Bit-identical to hipBLASLt; on by default with one gfx1201 when built with `GGML_HIP_FRANK_WMMA_DIR` | speed |
| C0001-C0004 | defaults and one server check | C0001 sets ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` by default on Linux; C0002 the HIP compute-buffer margin to 5 % (rdna-boosts: 10 %); C0003 llama-server's prefill duty to off (rdna-boosts: 16, which lets a decoding slot slow a long prefill); C0004 rejects a request to continue an empty final assistant message (400).  `FRANK_ALL=0` keeps rdna-boosts' behavior | speed, memory, speed/trade-off, fix |
| X2 | prefill, MoE only (the routed experts' matmuls) | the Q4_K / Q5_K / Q6_K routed experts' prefill matmuls in f16: the weights dequantized in registers, the f32 activations rounded once to f16, f16 WMMA with f32 sums, in place of the q8_1 activations and rdna-boosts' routed MMQ kernel; closer to an f32 product than MMQ; on by default with one RDNA4 GPU | speed/diff |
| C0005 | attention, qwen4exp only | with a unified KV cache and more than one sequence, Qwen4's sparse attention keeps the kq mask instead of rdna-boosts' derived visibility keys, which hold one visibility per stream and let a token of one sequence read another sequence's cells; the top-k then reads the mask unstriped, so one device copy serves every layer (about 0.5 GiB more at `-c 98304` with 4 slots) | fix |

What each group contains, its switches, sources and references, and the lossy parts with their KLD:
[STRUCTURE.md](STRUCTURE.md).

## Performance

Qwen3.8-27B on a Radeon AI PRO R9700, Linux: this repo's defaults and the command under
[Run and switches](#run-and-switches) (for MXFP4 only the model changes).

| model | prefill t/s, 8K / 32K | decode t/s, 8K / 32K |
|---|---|---|
| UD-Q5_K_M (official) | 2982 / 2797 | 69.9 / 61.6 |
| MXFP4 | 3286 / 3043 | 88.3 / 76.3 |

A public-domain novel (PG-19 #4047, *The Leavenworth Case*) and a request for a review, 8,163 and 32,709 tokens; prefill
without the prompt cache, decode 512 greedy tokens with the DFlash2 draft; median of 3 rounds after a warm-up (the rounds
gave the same tokens; spread under 0.4 %).  Measured 2026-11-30 on `v18-919794500-r382` (version `2026113013`); not measured
again since.

Qwen4-35B-A3B, a MoE model, on the same card: this repo's defaults with the model's own MTP layer as the draft
(`--spec-type draft-mtp --spec-draft-n-max 3`), the per-layer embedding table on the host (`-ot per_layer_token_embd=CPU`),
q8_0 KV, one slot, `-c 40960`, `-ub 2048 -b 2048`, `--jinja`.

| model | prefill t/s, 8K / 32K | decode t/s, 8K / 32K |
|---|---|---|
| UD-Q4_K_XL (Unsloth) | 4549 / 4256 | 108.1 / 99.4 |

The same two texts in Qwen4's own chat template, 8,133 and 32,679 tokens, measured the same way (the rounds gave the same
tokens; spread under 0.4 % in prefill and 3.2 % in decode).  Measured 2026-12-07 on `v18-81a22ceb7-r440` (version
`2026120704`).

## History

| date | update |
|---|---|
| 2026&#8209;11&#8209;30 | [A fresh start](HISTORY.md#2026-11-30-a-fresh-start), version `2026113013`: J1-J7 and FW1 on `v18-919794500-r382` |
| 2026&#8209;12&#8209;04 | Minor updates, the last of them: [FW1 v6, a crash on MoE models fixed](HISTORY.md#2026-12-04-fw1-v6-a-crash-on-moe-models-fixed), after [rdna-boosts r415, J3 v7.1, FW1 v4 and v5](HISTORY.md#2026-12-04-rdna-boosts-r415-j3-v71-fw1-v4-and-v5), version `2026120414` |
| 2026&#8209;12&#8209;07 | [rdna-boosts r440, X2 for MoE models, C0001-C0004](HISTORY.md#2026-12-07-rdna-boosts-r440-x2-for-moe-models-c0001-c0004), version `2026120704`: the first group for MoE models, and Qwen4-35B-A3B in [Performance](#performance) |
| 2026&#8209;12&#8209;07 | Minor updates, the last of them: [J2 v17.4 (part a)](HISTORY.md#2026-12-07-j2-v174-part-a), after [J2 v17.3 (part a), C0005](HISTORY.md#2026-12-07-j2-v173-part-a-c0005), version `2026120721` |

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
| llama.cpp | commit `81a22ceb7bf3026860664cc08d8918849c7ad65d` (master, build `b12866`) |
| llama-cpp-rdna-boosts | release `v18-81a22ceb7-r440`, commit `c1a73e4fcb8eb63ac021e6e7435520a9b2e89b58`, applied with its own `scripts/apply-all.sh`; the same commit is the tag `pin/v18-81a22ceb7-r440` in [overdoingism/llama-cpp-rdna-boosts](https://github.com/overdoingism/llama-cpp-rdna-boosts), kept in case the original goes away |
| this repository | the fifteen patch files in [`patches/`](patches), all of them, in the order J1, J2 part a, J3 to J7, J2 part b, FW1, C0001 to C0004, X2, C0005 |
| frankenstein-wmma | commit `409c9fe40b240a621de3d422920b9f4710851067`: the code objects `frank_v2.co`, `frank_v2_glu.co` and `frank_v2_gsu.co`, embedded with `GGML_HIP_FRANK_WMMA_DIR` |
| ROCm | 10.0.0 with hipBLASLt, the HIP code compiled for gfx1201 |

The method, the principles, a tree hash to check after each stage and the pitfalls, for Linux and Windows:
[BUILD.md](BUILD.md).  It states conditions to meet rather than a script, for a person or an AI agent.  A group alone is
not guaranteed to build: turn parts off with their switches instead.  On another release check with `git apply --check`
first; a release on a new llama.cpp base needs a new set.  The [GitHub Actions workflow](.github/workflows/windows-gfx1201.yml)
can build a Windows package when run by hand (none is published here), with
[`run-server-sample.ps1`](packaging/windows/run-server-sample.ps1): the command below, with the two model paths to fill in.

Tested on gfx1201 only.  On RDNA3 the RDNA4 paths stay off: use rdna-boosts itself.  gfx1200 (RX 9060 XT) takes them but is
untested (build with `GPU_TARGETS=gfx1200`).

### Run and switches

The command behind the Qwen3.8-27B [Performance](#performance) numbers (Linux; on Windows the same in PowerShell; the
Qwen4-35B-A3B command is under [Performance](#performance)):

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
reference of the KLD figures ([STRUCTURE.md](STRUCTURE.md#lossy-parts), [HISTORY.md](HISTORY.md)).  Every switch, its values and its default: [SWITCHES.md](SWITCHES.md).

**What to check at run time:**

- The startup log shows `mmvk on (...)`, `FRANK_KQ_BLAS: hipBLASLt found; K1 prefill GEMM in fp8` and
  `K1 warm-up (2048 tokens, ...): fp8 GEMM ready for 8 shapes`, and with the draft model
  `int2 coarse head for output.weight (...)`.  `hipBLASLt has no ... kernels` means hipBLASLt did not find its gfx1201
  kernels and K1 stays off ([BUILD.md](BUILD.md#pitfalls)).
- K1 is on by default only when every GPU the program sees is a gfx1201, and J3's int2 draft head and J6's loop only with
  one GPU: if HIP also sees a CPU's integrated GPU (`found 2 ROCm devices`), hide it with `HIP_VISIBLE_DEVICES`.
- Two things sit outside `--fit`: J3's int2 draft head (about 0.4 GiB with the DFlash2 draft model) and J6's loop
  (0.13 GiB).  On Windows a device allocation that does not fit does not fail: it lands in shared GPU memory and everything
  slows down (the first prefill is far below its usual speed).  Task Manager's shared GPU memory also counts pinned host
  memory, which is RAM, not spilled VRAM: J7's prompt-cache and checkpoint pools (about 13 GiB with this command) and the
  mapped token embedding (0.8 GiB).

## Timestamp

The first commit of this history, `0c52fb8fe1d970ca84296cf4468e52ebd334807a`, is timestamped: a manifest of the sha256 of
its `git archive` and of each of its files carries RFC 3161 timestamps (FreeTSA, DigiCert) and an OpenTimestamps proof, all
in the branch [`stamps`](https://github.com/overdoingism/llama-Frankenstein/tree/stamps/stamps/0c52fb8fe1d9).  The
manifest's sha256: `c00eb793b147159093f46ed436aa7ec03117dc1f4c065460c3b58c6c45ad17fd`.

## Notice

These patches are offered for research and evaluation.  Every part can be turned off with its switch
([SWITCHES.md](SWITCHES.md)).  Code from other projects is credited under its license in the file headers and in
[STRUCTURE.md](STRUCTURE.md), which also lists the papers each part follows.

## Thanks

To stew675 and the rdna-boosts contributors, to Deadcode and the radiance contributors, and to the llama.cpp / ggml
community.  The authors of the papers we follow are listed in [STRUCTURE.md](STRUCTURE.md).

## Note

Issues and pull requests may not get an answer here.  For problems, try a frontier cloud model first.
