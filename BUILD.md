# Build

How the build behind the [README](README.md#reproduce-and-performance)'s numbers was made, as conditions to meet rather than a script, for a person or an AI agent:
the sources, the versions, a tree hash to check after each stage, and the pitfalls.  Written with Claude (AI).

The result is a HIP build of llama.cpp for gfx1201: official llama.cpp at one commit, this repository's twenty patch files, its assembly kernels (optional)
and seven GEMM kernels from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma).  Nothing else is fetched: the code taken from
[llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) is in the patches (MIT; [`third_party/rdna-boosts/`](third_party/rdna-boosts)).

## Versions

| what | version |
|---|---|
| llama.cpp | commit `6ea86e84164929ef675bc0dbbfaef131f9117427` of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (master, 2026-12-31; build tag `b13876`) |
| frankenstein-wmma | the latest `main`; a code object keeps its name, its arguments and what it computes from version to version.  Checked with `fc7ab04` |
| ROCm | 10.2.0 with hipBLASLt.  Linux: AMD's TheRock Python packages `rocm[libraries,devel,device-gfx1201]==10.2.0`; run `rocm-sdk init` once, which unpacks the ROCm root (`_rocm_sdk_devel`).  Compiler: its clang (`AMD clang version 24.0.0git`, llvm-project `bdc35841c97f`).  10.0.0 works too, with the same output |
| build tools | Linux: GCC 13.3, CMake 3.28, make.  Windows (not tested): the SDK's clang, Visual Studio 2022, CMake 4.3, Ninja |
| GPU | gfx1201 (Radeon AI PRO R9700); gfx1200 takes the same paths but is untested |

## Method

1. Check out llama.cpp at the commit: `git checkout --detach 6ea86e84164929ef675bc0dbbfaef131f9117427`.
2. Apply the twenty patch files with `git apply`, in the order J1, J2, J3, J4, J5, J6, J7, FW1, C0001, C0002, C0004, C0006, C0007, C0008, G1, G2, G3, G4,
   G5, G6.  Run `git apply --check` right before each one, not on all of them up front: each builds on the ones before it.
3. Optional: `cp <this repository>/kernel-asm/asm/*.s ggml/src/ggml-cuda/kernel-asm/`.  Without them the compiled version of those 40 kernels runs, some of
   them slower ([kernel-asm](kernel-asm/README.md)).
4. Make frankenstein-wmma's code objects ([below](#frankenstein-wmma-code-objects)).
5. Configure and build with the [options](#build-options) below.  Configure after steps 2 and 3: the patches add source files, and the assembly is read then.
6. [Check the result](#checking-the-result).

What to hold on to:

- **Check the tree after each stage.**  On a mismatch stop and fix the base instead of building.
- **Never merge by hand.**  A patch that does not apply means a wrong base or converted line endings: no fuzz, no `--3way`, no `--reject`, no edits, and no patch
  left out.  Parts are turned off at run time with their switches.
- **One ROCm** for the compiler, the CMake packages and the libraries loaded at run time.  A second one on the machine (`/opt/rocm-*`, an old `HIP_PATH`) is
  picked up without a message.

## Checkpoints

After the checkout `git rev-parse HEAD^{tree}`, after the others `git add -A` and `git write-tree`:

| after | tree |
|---|---|
| the llama.cpp checkout | `804fe80538d47f8d7aa58a180b38af414bf2b79a` |
| J1 to J7 | `6f5f9bc13c7f5c7cef6062b83cb520a82a861ad8` |
| FW1 | `a12e4f7369588a29db4440df45d0c4c68c6037a6` |
| C0001 to C0008 | `0e47bd70014000ebc97446f7691132815a8c36f3` |
| G1 to G6 | `3adf9604b38293cb34f388629fdd71cd4bee83f6` |
| the assembly kernels copied in | `27aeb82c2ab25717dce1cee9dfd242a3c4e6310c` |

## frankenstein-wmma code objects

From a checkout of its `main`, with the ROCm's clang as `$CL` and Python 3 (on Windows the same commands in PowerShell):

```bash
mkdir -p build
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2.s --frag
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu.s --frag --glu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_geglu.s --frag --glu --gelu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu16.s --frag --glu --act16
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_geglu16.s --frag --glu --gelu --act16
python3 tools/mkvar.py build/frank_v2.s build/frank_v2_gsu.s --gsu
python3 tools/mkbf16gluf32.py kernels/refbss/tensile_bss.s build/frank_bf16_glu_f32.s
for k in frank_v2 frank_v2_glu frank_v2_geglu frank_v2_glu16 frank_v2_geglu16 frank_v2_gsu frank_bf16_glu_f32; do
  $CL -x assembler -target amdgcn-amd-amdhsa -mcode-object-version=4 -mcpu=gfx1201 -c -o build/$k.o build/$k.s
  $CL -target amdgcn-amd-amdhsa -mcpu=gfx1201 -fno-rtlib-add-rpath -o build/$k.co build/$k.o
done
sha256sum build/*.co
```

For reference, the SHA-256 of `fc7ab04`'s files.  They depend on the ROCm, not on the machine; without `-fno-rtlib-add-rpath` they differ and the kernels are the
same.  A later version can give others: `FRANK_KQ_BLAS_EXT_CHECK=1` compares every GEMM shape of a real prefill with hipBLASLt
([SWITCHES.md](SWITCHES.md#diagnostics-normally-unset)).

| file | ROCm 10.2.0 | ROCm 10.0.0 |
|---|---|---|
| `frank_v2.co` | `ff5c25c01f132ca6a61babb8aa9d870100c781b1fe29d03b3c79527d80373d06` | `af5de0cb175c106736e34eee2814d4647dfac098de0ec2a0bbbd0ba63e5b157d` |
| `frank_v2_glu.co` | `71215faca036c5360b1e337572185aacf369e3f496f778cf4469c706c7cf8ff1` | `e87ee543816ce2d1b12a968ff7976f8589feb3fa9decac9d8329778e02b29a91` |
| `frank_v2_geglu.co` | `aba4f07e08f094222d360784d595a232da628ca72d16c0ab789a3de17e13da07` | `ec3eb159819ee9dc2b7e3da912d909988f045b97a77973e34eecc36766e417ac` |
| `frank_v2_glu16.co` | `f4ea117856b7427cff1909ac58e9acdd1659037bdb4be8a4386da2ef5e2c4571` | `3da9a534be53f7dd427ef33da4c56fa883c65e0caa755f05fe5b3a0bd885407d` |
| `frank_v2_geglu16.co` | `4292915aafdd436e60bd04348ec4ea25a4f5018c4f6b2830b31349ca7918f9cc` | `b5c6f3ef8062d8b0e443e7e63618c4646484dc67b54ce49732f48cfd01b5752b` |
| `frank_v2_gsu.co` | `36624334f118b86c63aae4a798df082b3b957c6b882959e9c9ec1dcd464c8216` | `eba3bdfddac058fb63ffdf4ce4618d80e3857f1cdbee18fe723ea8f23feef093` |
| `frank_bf16_glu_f32.co` | `800328534e24e10251e89bec63524be450af9e5dc07fc782d7f0244c7531df40` | `737dac665187f55340d58efc5d2a782215dfd97266c9b1a377cd75d8d74863b6` |

## Build options

| option | value | why |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | |
| `GGML_HIP` | `ON` | |
| `GPU_TARGETS` (and its older name `AMDGPU_TARGETS`) | `gfx1201` | |
| `CMAKE_HIP_COMPILER` | the ROCm's `lib/llvm/bin/clang` | otherwise CMake may find another ROCm's |
| `CMAKE_PREFIX_PATH` | the ROCm root | the CMake packages of the same ROCm |
| `GGML_HIP_FRANK_WMMA_DIR` | the folder of the `.co` files (step 4) | embeds FW1's kernels.  Without it K1's GEMMs stay on hipBLASLt: the same output but for the last bits, slower.  Read when configuring |
| `FRANK_HIPBLASLT` | `ON` (the default) | links hipBLASLt for the fp8 prefill |
| `GGML_HIP_NO_VMM` | `ON` (the default) | with `OFF` a long context overflows into shared GPU memory on Windows |
| `FRANK_FA_TYPES` | `f16;q4_0;q5_1;q8_0;bf16;iq4_nl` (the default) | the KV cache types that get attention kernels of their own; another type runs on the `f16` ones, slower |
| `GGML_HIP_RCCL` | either on Linux (we used `1`); leave it out on Windows | only for some tensor splits over several GPUs ([SWITCHES-RB.md](SWITCHES-RB.md#multi-gpu)) |
| `LLAMA_USE_PREBUILT_UI` | `OFF` (optional) | otherwise configure tries to download the web UI |
| `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` | Windows only: the SDK's `clang.exe`, `clang++.exe` | |

Leave everything else at llama.cpp's defaults.  The measurements need `llama-server` only (`llama-bench` for speed alone).

## Checking the result

- The tree hashes above.
- The configure log says `FRANK_HIPBLASLT: hipBLASLt found, FRANK_KQ_BLAS available`, `GGML_HIP_FRANK_WMMA_DIR: K1's frankenstein-wmma kernels embedded from ...`,
  one line `... embedded too` for each of the other five code objects, and with step 3 `Kernels embedded as assembly: 40 files of kernel-asm/`.
- The binary loads the libraries of the ROCm it was built with (Linux: `ldd`; Windows: the DLLs next to the `.exe` or in `PATH`).
- With a model, the startup lines under [REPRODUCE.md](REPRODUCE.md#what-to-check-at-run-time).
- The KLD reference ([STRUCTURE.md](STRUCTURE.md#lossy-parts)) is the same binary with `FRANK_ALL=0`.

## Pitfalls

Messages that are harmless:

- `git apply` warns about a new blank line at the end of seven files, in J2, J3 and J6.  Do not pipe its output into something that stops reading early
  (`| head`): that ends `git apply` before it writes the files.
- `loop not unrolled`, 13 times, from official llama.cpp's `softmax.cu` and `ssm-scan.cu`; one unused variable (`n_batch_decode`); `'-real-true16' is not a
  recognized feature` five times for one attention file.
- `UI: no assets available`, or a failed download of the UI.

Not harmless, but the build works:

- `kernel-asm/<file>.s was generated from other versions of ...` while configuring: the tree is not the one above, or a source was edited; that kernel runs its
  compiled version.
- llama.cpp uses `ccache` when it is installed.  If you edit HIP sources, turn it off (`GGML_CCACHE=OFF`): it hashes only the host half of a HIP file and can
  return an old object.

The HIP sources take long to compile and a lot of memory per job (about 16 minutes with 14 jobs on a 12-core Ryzen 9 3900X, with a partly filled ccache); lower the
job count if the machine starts to swap.

Linux: with the Python-package ROCm, `libggml-hip.so` records no path to its libraries, so a system ROCm in the loader's path is loaded without a message.  Run with
`LD_LIBRARY_PATH=<build>/bin:<rocm root>/lib` and check with `ldd <build>/bin/libggml-hip.so`.  hipBLASLt finds its kernels next to the `libhipblaslt.so` that is
loaded; if the log says `hipBLASLt has no ... kernels`, the wrong one is, and K1 stays off.

Windows (**not tested** since version `2026121517`; these notes come from builds with ROCm 10.0.0):

- `git config --global core.autocrlf false` before cloning: with converted line endings the patches do not apply.
- Build in a Developer PowerShell for VS 2022, not 2026.  The linker calls `mt.exe` from `PATH`; put the Windows SDK's `bin\<version>\x64` there.
- Copy the SDK's `hipblaslt\library\gfx1201` folder next to `llama-server.exe`; without it K1 stays off.  Elsewhere it needs `HIPBLASLT_TENSILE_LIBPATH`.
- Put the SDK's `bin` first in `PATH`, or copy its DLLs next to the `.exe`.
