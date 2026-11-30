# Llama-Frankenstein

Patches for [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) on AMD RDNA4 (gfx1201, Radeon AI PRO
R9700).  They sew techniques from published papers onto llama.cpp and rdna-boosts, a body sewn together from the parts of
others: hence the name.  The optimizations target dense models: on a MoE model the experts' matmuls stay on the
rdna-boosts paths, and only the parts outside them gain.

**Pinned target (recommended).**  What the patches are built and measured on; other versions are not tested.  Full SHAs,
trees and where to get each: [BUILD.md](BUILD.md).

| | version |
|---|---|
| llama.cpp | master `919794500` (build `b12597`) |
| llama-cpp-rdna-boosts | `v18-919794500-r382` |
| ROCm | 10.0.0 (AMD's TheRock packages; the libraries loaded at run time come from it too) |
| HIP compiler | the clang ROCm 10.0.0 ships: AMD clang 23.0.0git (ROCm llvm-project `8f497e0992fb`) |

| code from | license | what it gave |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT | the engine; the WMMA tile helpers (`mma.cuh`) of J2's own Gated DeltaNet kernel and own f16 GEMM; the K-quant and IQ4_XS block dot products (`vecdotq.cuh`) J3's mmvk calls |
| [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) | MIT | the RDNA4 base these patches apply to; its decode-attention band, KQ block table and the table's reuse across layers (J1), the GLU in place (J2), grid-stall padding (J3), graphs of up to 16 tokens (J6) |
| [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) | MIT | FW1's two fp8 GEMM kernels for K1 and M4 (code objects made from that repository and embedded at build time) |

The papers each part follows, and thanks: [STRUCTURE.md](STRUCTURE.md).  Patches only; MIT.  Written with Claude (AI).

## Structure

The patches are seven groups, numbered in the order of inference.  Each is one patch, except J2, which is two (J2 v16 is
both files): its part b is applied after J7, because it needs J4-J7's server and state code.  FW1, a separate group, puts
K1's and M4's GEMMs on kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) and goes last.  The
order: J1, J2 part a, J3, J4, J5, J6, J7, J2 part b, FW1.

| group | part of the engine | what changes | type |
|---|---|---|---|
| J1 | attention | the full-attention layers' KV cache and every kernel that reads it: fp8 prefill attention, a `q8_0r` cache with a batch-invariant decode / verify kernel (for the layers it takes), 9-16 row verification through the decode kernel | speed/lossy, speed |
| J2 | prefill | part a: large-batch matmuls in fp8 through hipBLASLt (K-quant, MXFP4 and NVFP4 weights), fused Gated DeltaNet prefill on an own chunked kernel, the logits a prompt ends with from a decode-sized batch; part b (applied last): an own WMMA f16 GEMM and an f16 batch for a long prompt's last tokens (both opt-in; both on with `FRANK_KQ_BLAS=fp8b`), the f16 conversion's batch amax from the kernels that write its input, fp8 scales as powers of two, the output projections in f16 (opt-in) | speed/lossy, memory, speed, fix |
| J3 | decode / verify | 1-16 token matmuls; Gated DeltaNet draft verification with two state planes instead of one per draft token; fused decode ops; the draft model's output layer scored from an int2 copy, its best candidates recomputed exactly | speed/diff, memory, speed |
| J4 | sampling | an end of turn sampled inside the reasoning becomes the reasoning's end tag | guard |
| J5 | speculative decoding | the draft width from the acceptance, drafts of one length for slots verifying together, n-gram drafts from the prompt, an opt-in lenience for sampled drafts | speed, speed/trade-off, sampling |
| J6 | step issue | the speculative loop on the GPU: sampling, draft acceptance and the next step's input on the device, two sequences in one step, each step checked by the host | speed, guard |
| J7 | state between requests | prompt cache and context checkpoints in pinned memory, saved in the background, cut on the batch grid | speed |
| FW1 | prefill (K1's and M4's GEMMs) | K1's and M4's fp8 GEMMs on frankenstein-wmma's kernels, their operands written in the WMMA fragment layout (no LDS in the main loop); a SwiGLU's gate and up matmuls and the GLU as one GEMM.  Bit-identical to hipBLASLt; on by default with one gfx1201 when built with `GGML_HIP_FRANK_WMMA_DIR` | speed |

What each group contains, its switches, sources and references, the lossy parts with their KLD, and the change log:
[STRUCTURE.md](STRUCTURE.md).

## Performance

Qwen3.8-27B, official UD-Q5_K_M, R9700, Linux; this repo's defaults and the command under
[Run and switches](#run-and-switches).

| prompt | prefill t/s | decode t/s | KLD, generation (zh / en) | KLD, prompt processing (zh / en) |
|---|---|---|---|---|
| 8K | 2938 | 71.0 | 0.0043 (1.6×) / 0.0026 (3.3×) | 0.038 (4.8×) / 0.0075 (5.3×) |
| 32K | 2742 | 63.5 | 0.0043 (1.7×) / 0.0007 (1.7×) | 0.037 (5.2×) / 0.0027 (3.9×) |

- Speed: a public-domain novel (PG-19 #4047, *The Leavenworth Case*) and a request for a review, 8,163 and 32,709 tokens;
  prefill without the prompt cache, decode 512 greedy tokens with the DFlash2 draft; median of 3 rounds after a warm-up
  (the rounds gave the same tokens; spread under 0.6 %).  Measured 2026-11-13.
- KLD: the mean per token (without the largest one) over 400 teacher-forced tokens after an 8K / 32K prefix of a Chinese and
  an English text, against the same build with every switch off.  That build is plain rdna-boosts: its 512 decoded tokens
  are the same as stock r269's with the draft, and its KLD to stock r269 is 0.  In brackets, the multiple of the floor: the
  same comparison for one bit of K changed in an emulated build, at the same batch width.  Generation: batches of 1, 6 and
  16 tokens (decode, DFlash2 verification, n-gram verification), the one furthest above its floor; here always 1 and 6,
  which give the same bits.  Prompt processing: one 400-token batch, as in tools that score every token of a prompt (a
  reply's first token comes from a decode-sized batch: the prompt tail, J2).  Floor, generation: 0.0028 / 0.0008 (8K),
  0.0026 / 0.0004 (32K); prompt processing: 0.0079 / 0.0014 (8K), 0.0071 / 0.0007 (32K).

### Since the table

The table above was measured on r269 (2026-11-13), with the groups as they were then.  The set now is J1 v5, J2 v16, J3 v6,
J4 v1, J5 v3.1, J6 v11, J7 v3.2 and FW1 v2 on r382; the details are in the [change log](STRUCTURE.md#change-log) and in
each group's section of [STRUCTURE.md](STRUCTURE.md).  What differs from the table's set:

- Output: the fp8 scales of K1, M4 and F8 are powers of two (J2 v15; qgate passes, KLD 1.33× / 1.10× the floor, zh / en;
  `FRANK_FP8_POW2=0` gives the earlier text); IQ4_XS / IQ4_NL / MXFP4 / NVFP4 weights take mmvk (J3 v5.4, v5.5) and
  mmvk's block dot products are llama.cpp's (J3 v6): decode values change in the last bits ([lossy parts](STRUCTURE.md#lossy-parts)).
- Speed: FW1 (K1's GEMMs on frankenstein-wmma's kernels) prefill +2.6 to +2.9 % on UD-Q4_K_XL, and with M4 (FW1 v2)
  +8.5 to +13.7 % on an MXFP4 model; a Gated DeltaNet prefill kernel of our own (J2 v10); decode per step a few tenths of
  a percent faster (J3 v5.4 to v6).
- The 32K prompt (UD-Q5_K_M, prefill / decode t/s, as in the table): 2798 / 61.3 on r382 (43.4 ms per decode step; the last version before, on r381: 2799 / 62.4 at 44.0 ms; the text differs, and decode t/s also follows the draft acceptance).  An MXFP4 Qwen3.8-27B: 3045 / 75.4 (r381: 2770 / 75.2).

### History

| date | build | prefill 8K / 32K | decode 8K / 32K | KLD 32K, generation / prompt processing (zh / en) |
|---|---|---|---|---|
| 2026&#8209;11&#8209;30 | J1-J7 + FW1 on `v18-919794500-r382` | — / 2798 | — / 61.3 | — |

The versions published here before (2026-10-07 to 2026-11-29, including the 2026-11-13 set the table was measured on) are
archived.

## Reproduction conditions

What follows records how the numbers above were obtained (the pinned sources, the build, the command and the switches) so
that the measurements can be repeated.  It is not a recommendation to run these patches, and no binaries are published
here.

### Build

| what | pinned at |
|---|---|
| llama.cpp | commit `919794500475862f6768c353255469dc661cb734` (master, build `b12597`) |
| llama-cpp-rdna-boosts | release `v18-919794500-r382`, commit `07745adc4dd31de987cfb4481255a98c3f4f8ff6`, applied with its own `scripts/apply-all.sh`; the same commit is the tag `pin/v18-919794500-r382` in [overdoingism/llama-cpp-rdna-boosts](https://github.com/overdoingism/llama-cpp-rdna-boosts), kept in case the original goes away |
| this repository | the nine patch files in [`patches/`](patches), all of them, in the order J1, J2 part a, J3 to J7, J2 part b, FW1 |
| frankenstein-wmma | commit `9ba570e4fdabb73a816caf2e34d7c7930623e115`: the code objects `frank_v2.co` and `frank_v2_glu.co`, embedded with `GGML_HIP_FRANK_WMMA_DIR` |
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

The command behind the [Performance](#performance) numbers (Linux; on Windows the same in PowerShell, without
`HSA_USERPTR_FOR_PAGED_MEM`):

```bash
HSA_USERPTR_FOR_PAGED_MEM=0 ./llama-server -m Qwen3.8-27B-UD-Q5_K_M.gguf -ngl 99 -c 131072 --kv-unified \
  -ub 2048 -b 2048 -fa on -ctk q8_0r -ctv q8_0r \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 5 \
  --spec-type draft-dflash \
  --spec-draft-sampling probabilistic
```

| parameter | why |
|---|---|
| `-ub 2048 -b 2048` | J2's prefill matmuls are fastest on 2048-token batches (and take small weights only from 1024 tokens).  The compute buffer grows by about 1.1 MiB per ubatch token: lower it (e.g. 1536) if a long context does not fit. |
| `-fa on -ctk q8_0r -ctv q8_0r` | J1's `q8_0r` cache (the same memory as `q8_0`) and its decode / verify kernel.  The fp8 prefill attention runs on `q8_0r` and `q8_0`, the 9-16 row halves only on `q8_0`.  A layer the `q8_0r` kernel does not take (a head size other than 256, as the DFlash2 draft model's; more than 6 query heads per KV head; attention sinks) keeps `q8_0` and logs it. |
| `-md ... -ngld 99 --spec-draft-n-max 5`, `--spec-type draft-dflash` | The DFlash2 draft model, for Qwen3.8-27B only ([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M).  The adaptive width, the int2 draft head and the GPU-resident loop act only with it; mmvk's default and the Gated DeltaNet verification act with any drafts.  With any other model leave out the last three lines. |
| `--spec-draft-sampling probabilistic` | llama.cpp's own: sampled drafts, verified exactly by rejection sampling (it matters at temperature > 0).  J5's lenience (lossy, off by default) builds on it. |
| `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-max 15 --spec-ngram-mod-n-match 30` | Not in the command above.  J5's n-gram drafts from the prompt act only with an n-gram type, put before DFlash2; with them the n-min defaults to 1. |
| `--poll` | Nothing to set.  Windows builds have no OpenMP, so at llama.cpp's default `--poll 50` the CPU thread pool would spin after the CPU part of every step (4.2-4.4 cores on a Ryzen 7 5700G while generating, 0.85-0.91 at 0, the same speed and text): J6 makes `--poll 0` the default there. |

**Environment.**  `HSA_USERPTR_FOR_PAGED_MEM=0` is ROCm's own variable, Linux only.  By default ROCm allocates pinned host
memory (`hipHostMalloc`, llama.cpp's `ROCm_Host` buffers) as pageable pages registered with the GPU; when the kernel swaps
out or moves one (memory pressure, compaction), the driver stops every GPU queue of the process until the page is back
(5-440 ms at a time, often several in a row).  With `0` the driver allocates them instead and they stay put: under the same
memory pressure, 23 stalls (1.16 s over 19 requests) became none, with the same output and speed.  The cost: those buffers
(about 0.7 GB with every layer on the GPU) stay in RAM, and with large weights in host memory (partial offload without
mmap) they count against the driver's limit.

**Switches.**  Every part has an environment variable, read once at startup.  Everything is on by default, the lossy K1,
F8 and M4 included (they are part of what the numbers above measure), except the parts marked opt-in.
`0` turns a part off; `FRANK_ALL=0` turns off every part that changes values or the order of work, and that build is the
KLD reference above.  Every switch, its values and its default: [SWITCHES.md](SWITCHES.md).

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
