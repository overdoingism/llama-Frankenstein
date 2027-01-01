# Llama-Frankenstein

## For AMD gfx1201 (RDNA4) + dense models

**Latest: 2027010115**

<img src="assets/logo.svg" alt="The Llama-Frankenstein logo: a cute stitched-together monster with llama ears" width="200" align="right">

Patches for official [llama.cpp](https://github.com/ggml-org/llama.cpp) on the Radeon AI PRO R9700.  They sew techniques from published papers, and
code from [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts), onto llama.cpp, a body sewn together from the parts of others:
hence the name.  They target dense models, Gated DeltaNet hybrids such as Qwen3.8-27B included, with every layer on the GPU or some of them in host
memory.

**MoE models:** use [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) itself, which carries the MoE work, ours included.

What the patches are built and measured on; other versions are not tested ([BUILD.md](BUILD.md) has the full SHAs):

| | version |
|---|---|
| Llama-Frankenstein (these patches) | `2027010115` |
| llama.cpp | master `6ea86e841` (2026-12-31) |
| llama-cpp-rdna-boosts code (in the J and G patches) | `v18-8e821c729-r453`, with three later fixes ([NOTICE](third_party/rdna-boosts/NOTICE)) |
| ROCm | 10.2.0 (AMD's TheRock packages), with its own clang (AMD clang 24.0.0git, llvm-project `bdc35841c97f`) |

Built on [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), with code from [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts)
([license and notice](third_party/rdna-boosts)) and kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma): all MIT, as are these patches.  Written with
Claude (AI).

## Structure

Twenty patches for official llama.cpp:

| patches | for |
|---|---|
| J1-J7 | the steps of inference, in order: attention, prefill, decode, sampling, speculative decoding, step issue, state between requests |
| FW1 | the prefill matmuls, on kernels from frankenstein-wmma |
| C0001-C0008 | defaults and safety checks |
| G1-G6 | everything around inference: a scan of model files, tool text, Windows memory, several GPUs, server scheduling, the KV window |

What each one does, its switches, its papers and what it costs in accuracy: [STRUCTURE.md](STRUCTURE.md).

## Build, Reproduce and Performance

### How to build

Apply the twenty patches to the pinned llama.cpp commit and build it with ROCm 10.2.0 for gfx1201, on Linux: [BUILD.md](BUILD.md).  No binaries are published.

### Reproduce and Performance

On one Radeon AI PRO R9700, Linux, with the suggested settings:

| model | prefill t/s, 8K / 32K | decode t/s, 8K / 32K |
|---|---|---|
| Qwen3.8-27B, `UD-Q5_K_M` (Unsloth) | 3160 / 2941 | 74.7 / 64.4 |
| Qwen3.8-27B, `MXFP4` (FreedomAISVR) | 3288 / 3062 | 88.2 / 75.9 |
| Muse-Glimmer-1.5-30B, `INT4-Q4_K` (Meta) | 2787 / 2708 | 105.8 / 75.1 |

A public-domain novel (PG-19 #4047, *The Leavenworth Case*) and a request for a review: 8,163 and 32,709 tokens for Qwen3.8, 8,195 and 32,400 for
Muse-Glimmer.  Prefill without the prompt cache, decode 512 greedy tokens with the DFlash2 draft; median of 3 rounds after a warm-up, spread under 0.7 %,
the same tokens in every round.  Measured 2027-01-01 with this version.

The commands and their parameters, the suggested settings per model, and what to check at run time: [REPRODUCE.md](REPRODUCE.md).  It records how the numbers
were obtained; it is not a recommendation to run these patches.

## History

| date | update |
|---|---|
| 2026&#8209;11&#8209;30 | [A fresh start](HISTORY.md#2026-11-30-a-fresh-start), version `2026113013` |
| 2026&#8209;12&#8209;07 | [rdna-boosts r383 to r440](HISTORY.md#2026-12-07-j2-v174-part-a), version `2026120721` |
| 2026&#8209;12&#8209;15/16 | [Official llama.cpp as the base, dense models only](HISTORY.md#2026-12-15-official-llamacpp-as-the-base-dense-models-only) (`2026121517`), [K1 and M4 on several GPUs](HISTORY.md#2026-12-15-t0139j2-k1-and-m4-on-several-gpus) (`2026121521`), [llama.cpp 4f0f9685e](HISTORY.md#2026-12-16-official-llamacpp-4f0f9685e-rb-smaller) (`2026121621`) |
| 2026&#8209;12&#8209;21/24 | [llama.cpp 6a72ead81, RB split into the groups](HISTORY.md#2026-12-21-official-llamacpp-6a72ead81-rb-inside-the-groups) (`2026122119`), [low-GQA attention in the band](HISTORY.md#2026-12-22-c0008-iq3_s-weights-decoded-once-per-batch-low-gqa-attention-in-the-band) (`2026122216`), [ROCm 10.2.0, MTP drafts from the int2 copy](HISTORY.md#2026-12-24-j1-v22-j3-v24-fw1-v9-g1-v2) (`2026122422`) |
| 2026&#8209;12&#8209;26 | [llama.cpp 830f776cd, Gemma 4 faster](HISTORY.md#2026-12-26-official-llamacpp-830f776cd-j1-v23-j3-v26-j6-v24-fw1-v10), version `2026122600` |
| 2026&#8209;12&#8209;28 | [llama.cpp 52fa5cbd2, ternary models, coupled drafts, faster prefill](HISTORY.md#2026-12-28-official-llamacpp-52fa5cbd2-ternary-models-coupled-drafts-k1s-activations-as-f16), version `2026122823` |
| 2027&#8209;01&#8209;01 | [llama.cpp 6ea86e841, Muse-Glimmer, weights of up to 3 bits, 9 to 16 tokens a batch](HISTORY.md#2027-01-01-official-llamacpp-6ea86e841-muse-glimmer-weights-of-up-to-3-bits-9-to-16-tokens-a-batch), version `2027010115` |

The version is the date and hour (24-hour, UTC+8) of the commit that last changed the patches or the build guide; an update of the other documents keeps
it.  In detail: [HISTORY.md](HISTORY.md).

## Timestamp

Stamped so far: `0c52fb8fe1d9` (the first commit of this history; the manifest's sha256
`c00eb793b147159093f46ed436aa7ec03117dc1f4c065460c3b58c6c45ad17fd`), `30d68f40145f`, `d0a804a43920`, `82a8a645fa59`, `56bbfd3dcc6f`
(version `2026122600`), `8c4bc7661486` (version `2026122823`).
