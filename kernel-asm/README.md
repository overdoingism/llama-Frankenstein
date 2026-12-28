# kernel-asm: 40 GPU kernels as assembly

Written with Claude (AI).

ROCm 10.1's and 10.2's compilers turn some of this repository's GPU kernels into slower gfx1201 (RDNA4) code than ROCm 10.0.0's did, from the
same source ([ROCm/TheRock#9990](https://github.com/ROCm/TheRock/issues/9990)).  The files in [`asm/`](asm) are ROCm 10.0.0's machine code of those
kernels, written as assembly text.  An assembler only translates it, so the kernels run at the same speed whatever ROCm builds them.

**They are optional.**  Every kernel here is also in the patches as C++ and is always compiled; without a `.s` file that one runs: the same output, slower
with ROCm 10.2.0.  They matter for prompts with an `f16` cache (64 to 256-dim heads), `bf16` (64 to 512), `q4_0` (256) or `q8_0` (96), and for IQ3_S weights;
Qwen3.8-27B with a `q8_0` or `q8_0r` cache does not use them.

| folder | what |
|---|---|
| [`asm/`](asm) | 40 files, one a kernel, 0.05 to 1.7 MB each; 38 MB of text, 6.7 MB once assembled (the backend library is about 500 MB).  This is the only folder a build uses |
| [`source/`](source) | the C++ they were made from, for reading and for comparing with a newer compiler.  Copies: the build uses the same files from the patched llama.cpp tree |

## Using them

After the patches and before configuring, from the llama.cpp checkout:

```
cp <this repository>/kernel-asm/asm/*.s ggml/src/ggml-cuda/kernel-asm/
```

The configure log then says `Kernels embedded as assembly: 40 files of kernel-asm/`.  Both versions of each kernel are in the library, and the choice
is made when the program runs: on a gfx1201 the assembly, with `FRANK_FA_ASM=0` (attention) or `FRANK_MMQ_ASM=0` (IQ3_S weights) the compiled
kernel.  A build with a newer ROCm shows in two runs whether its compiler has caught up.

## The names

`fattn-<cache type>-<head size>-<tokens>x<query heads>.s`: flash attention in prefill, for that type of KV cache and head size, a block working on
that many tokens and query heads at a time.  All 38 are one C++ template, `flash_attn_ext_f16` in `source/fattn-own-mma.cuh`, with other parameters.
`mmq-iq3_s-16.s` and `mmq-iq3_s-16-fallback.s`: matmuls of 9 to 16 tokens with IQ3_S weights, `mul_mat_q` in `source/mmq.cuh`.

## Where they come from

`ggml/src/ggml-cuda/kernel-asm/generate.py` in the patched tree holds the list and writes the files with ROCm 10.0.0's clang:

```
python3 ggml/src/ggml-cuda/kernel-asm/generate.py <a build directory configured with ROCm 10.0.0>
python3 ggml/src/ggml-cuda/kernel-asm/generate.py <the same> --check      # compares instead of writing
```

Each file names its compiler and the SHA-256 of the sources it was made from.  When those sources change, CMake says so, leaves the file out, and the
compiled kernel runs.

## License

The kernels' source is code copied or modified from llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors) and from rdna-boosts r453 (MIT,
Copyright (c) 2026 stew675 and the rdna-boosts contributors; [`third_party/rdna-boosts/`](../third_party/rdna-boosts)).
