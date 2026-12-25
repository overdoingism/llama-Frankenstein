# Build

Written with Claude (AI).  How the build behind the [README](README.md#reproduction-conditions)'s numbers was made, as
conditions to meet rather than a script: what the source tree must be, the versions, the principles, a tree hash to check
after each stage, and the pitfalls we ran into on Linux and Windows.  It is meant to be enough for a person or an AI agent
to repeat the build on either system.

## The result

A HIP build of llama.cpp for gfx1201 whose source tree is official llama.cpp at the pinned commit with this repository's
twenty patch files applied and its assembly kernels copied in, built with five GEMM kernels from
[frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) embedded.  Nothing else is fetched: the code these
patches take from [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) is in the J and G patches
(MIT; its license and a notice in [`third_party/rdna-boosts/`](third_party/rdna-boosts)).  `llama-server` is all the measurements need
(`llama-bench` for speed alone).

## Pinned versions

| what | version |
|---|---|
| llama.cpp | commit `830f776cda5508e407b4fe307090337060b7b63e` of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (master, 2026-12-24; it carries no build tag) |
| this repository | all twenty patch files, in this order: `J1-*` to `J7-*`, `FW1-*`, the `C*` patches, `G1-*` to `G6-*`; then the 40 files of [`kernel-asm/asm/`](kernel-asm/asm) (optional) |
| frankenstein-wmma | commit `11955d3c8450fac9c92a48087e6a6f1b58b62d5a` of [overdoingism/frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma): its code objects `frank_v2.co`, `frank_v2_glu.co`, `frank_v2_geglu.co`, `frank_v2_gsu.co` and `frank_bf16_glu_f32.co`, assembled with the ROCm below ([checkpoints](#checkpoints) for their SHA-256) |
| ROCm | 10.2.0 with hipBLASLt.  Linux: AMD's TheRock Python packages `rocm[libraries,devel,device-gfx1201]==10.2.0`; run `rocm-sdk init` once after installing them, which unpacks the `_rocm_sdk_devel` folder, the ROCm root.  HIP compiler: that release's clang (`AMD clang version 24.0.0git`, llvm-project `bdc35841c97f`).  10.0.0 (clang `23.0.0git`, `8f497e0992fb`), the version of earlier releases, works too: with the README's command the output is the same and so is the speed ([HISTORY.md](HISTORY.md) lists where they differ).  Windows: TheRock's `therock-dist-windows-gfx120X-all-10.2.0`, **not tested** (nothing was built or run with it; [pitfalls](#pitfalls)) |
| compilers, build tools | Linux: GCC 13.3 for C / C++, CMake 3.28, make.  Windows: the SDK's clang for C, C++ and HIP, Visual Studio 2022 (not 2026) for the libraries and tools, CMake 4.3, Ninja, Git for Windows |
| GPU | gfx1201 (Radeon AI PRO R9700).  gfx1200 takes the same paths but is untested |

## Method

1. A clean llama.cpp checkout at the pinned commit.
2. This repository's twenty patch files with `git apply`, in the order J1, J2, J3, J4, J5, J6, J7, FW1, C0001,
   C0002, C0004, C0006, C0007, C0008, G1, G2, G3, G4, G5, G6, each checked with `git apply --check` right before it is applied:
   each patch builds on the ones before it, so checking them all up front fails.  They are plain diffs; nothing is
   committed.
3. The assembly kernels: `cp <this repository>/kernel-asm/asm/*.s ggml/src/ggml-cuda/kernel-asm/`.  This step is optional: without
   them the build runs the compiled version of those 40 kernels, some of which are slower with ROCm 10.2.0
   ([kernel-asm](kernel-asm/README.md)).
4. frankenstein-wmma's five code objects, made from its pinned commit with the same ROCm's clang
   ([below](#frankenstein-wmma-code-objects)).
5. A HIP build for gfx1201 with the ROCm 10.2.0 compiler and libraries, configured after steps 2 and 3, with
   `GGML_HIP_FRANK_WMMA_DIR` naming the folder of step 4.
6. The checks below.

## Principles

- **Pin by commit, check by tree.**  A tag can move or disappear; a tree hash says whether the files are exactly the ones
  that were measured.  Check the tree after each stage ([checkpoints](#checkpoints)); on a mismatch stop there and fix the
  base instead of building.
- **Never merge by hand.**  A patch that does not apply means a wrong base or converted line endings.  Do not use fuzz,
  `--3way`, `--reject` or edits to the patches, and do not leave a patch out: a group alone is not guaranteed to build.
  Parts are turned off at run time with their switches, never by building without them.
- **One ROCm.**  The HIP compiler, the CMake packages it finds and the libraries loaded at run time all come from the same
  ROCm 10.2.0.  A second ROCm on the machine (a distribution's `/opt/rocm-*`, an older SDK in `HIP_PATH`) gets picked up
  silently when nothing says otherwise.
- **The measured configuration is the default one.**  Set the build options below and leave everything else at the
  llama.cpp defaults.  The switches are environment variables read when the server starts, not build options.
- **Configure after applying.**  The assembly kernels are read when configuring, and the patches add source files (among them the flash-attention kernels `fattn-own-*`,
  `fattn-frank.*` and their instances in `ggml/src/ggml-cuda/fattn-own-instances/`), which the build lists only when it
  is configured.

## Checkpoints

| after | command | tree |
|---|---|---|
| the llama.cpp checkout | `git rev-parse HEAD^{tree}` | `4141ed69d5b49a4bf10f78c313cb5d39af46df72` |
| J1 to J7 | `git add -A`, then `git write-tree` | `879164c8d051fc840a37fcb736606007cbe6f5f1` |
| FW1 | `git add -A`, then `git write-tree` | `da4cf1bfe6232867de14c44e8e10b327f9a6cb24` |
| C0001 to C0008 | `git add -A`, then `git write-tree` | `b6bc57fdcb89df9390b26b11adb8cd02ceb5d655` |
| G1 to G6 (all twenty files) | `git add -A`, then `git write-tree` | `0a99eb0bb443ef0f471c0ac4676a9fe34eaedd6d` |
| the assembly kernels copied in (40 files) | `git add -A`, then `git write-tree` | `7de0de9675b9dd1bd7c7a06afdea903ebcb05d4a` |
| frankenstein-wmma's code objects | `sha256sum` | with ROCm 10.2.0's clang: `frank_v2.co` `ff5c25c01f132ca6a61babb8aa9d870100c781b1fe29d03b3c79527d80373d06`, `frank_v2_glu.co` `71215faca036c5360b1e337572185aacf369e3f496f778cf4469c706c7cf8ff1`, `frank_v2_geglu.co` `aba4f07e08f094222d360784d595a232da628ca72d16c0ab789a3de17e13da07`, `frank_v2_gsu.co` `36624334f118b86c63aae4a798df082b3b957c6b882959e9c9ec1dcd464c8216`, `frank_bf16_glu_f32.co` `800328534e24e10251e89bec63524be450af9e5dc07fc782d7f0244c7531df40`.  With 10.0.0's (the same instructions, another linker name in the file): `af5de0cb175c106736e34eee2814d4647dfac098de0ec2a0bbbd0ba63e5b157d`, `e87ee543816ce2d1b12a968ff7976f8589feb3fa9decac9d8329778e02b29a91`, `ec3eb159819ee9dc2b7e3da912d909988f045b97a77973e34eecc36766e417ac`, `eba3bdfddac058fb63ffdf4ce4618d80e3857f1cdbee18fe723ea8f23feef093`, `737dac665187f55340d58efc5d2a782215dfd97266c9b1a377cd75d8d74863b6` |

`git apply` leaves the new files untracked, so the checks after it stage everything first (that changes no file).  A
build folder named `build*` at the top is ignored by llama.cpp's `.gitignore`; check before configuring if it lives
elsewhere inside the tree.

## frankenstein-wmma code objects

FW1's five GEMM kernels come from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT) as gfx1201
code objects, made from assembly by its tools and embedded into `ggml-hip` at build time.  From a checkout of the pinned
commit, with the ROCm 10.2.0 clang (`$CL` below) and Python 3:

```bash
mkdir -p build
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2.s --frag
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu.s --frag --glu
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_geglu.s --frag --glu --gelu
python3 tools/mkvar.py build/frank_v2.s build/frank_v2_gsu.s --gsu
python3 tools/mkbf16gluf32.py kernels/refbss/tensile_bss.s build/frank_bf16_glu_f32.s
for k in frank_v2 frank_v2_glu frank_v2_geglu frank_v2_gsu frank_bf16_glu_f32; do
  $CL -x assembler -target amdgcn-amd-amdhsa -mcode-object-version=4 -mcpu=gfx1201 -c -o build/$k.o build/$k.s
  $CL -target amdgcn-amd-amdhsa -mcpu=gfx1201 -fno-rtlib-add-rpath -o build/$k.co build/$k.o
done
sha256sum build/frank_v2.co build/frank_v2_glu.co build/frank_v2_geglu.co build/frank_v2_gsu.co build/frank_bf16_glu_f32.co
```

These are the commands of its `tools/build.sh` for the five files (the script also builds other kernels and test
programs that need hipBLASLt; `ROCM_PATH` points it at the ROCm root), plus `-fno-rtlib-add-rpath`: without it ROCm
10.2.0's clang writes the folder it is installed in into the file.  On Windows run the same commands in PowerShell with
`python` and the SDK's `lib\llvm\bin\clang.exe`.  The hashes must equal those under [checkpoints](#checkpoints): they do
not depend on the machine, only on the ROCm (made on Linux; not tested with the Windows SDK).  Without the flag the
hash differs and the kernels are the same.  Then configure with
`-DGGML_HIP_FRANK_WMMA_DIR=<checkout>/build`.

## Build options

| option | value | why |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | |
| `GGML_HIP` | `ON` | |
| `GPU_TARGETS` (we also set its older name `AMDGPU_TARGETS`) | `gfx1201` | the GPU the measurements ran on |
| `GGML_HIP_NO_VMM` | `ON` (the default) | with `OFF` a long context overflows into shared GPU memory on Windows and prefill drops to about a quarter |
| `FRANK_HIPBLASLT` | `ON` (the default) | links hipBLASLt for the fp8 prefill matmuls (J2's K1 and M4).  The configure log must say `FRANK_HIPBLASLT: hipBLASLt found, FRANK_KQ_BLAS available`; `not found, FRANK_KQ_BLAS compiled out` means the build lacks them |
| `GGML_HIP_FRANK_WMMA_DIR` | the folder holding `frank_v2.co`, `frank_v2_glu.co`, `frank_v2_geglu.co`, `frank_v2_gsu.co` and `frank_bf16_glu_f32.co` (step 4) | embeds FW1's GEMM kernels into `ggml-hip`.  The configure log must say `GGML_HIP_FRANK_WMMA_DIR: K1's frankenstein-wmma kernels embedded from ...` and `GGML_HIP_FRANK_WMMA_DIR: frank_v2_gsu.co embedded too` (without it the GEMMs hipBLASLt would split stay on hipBLASLt, the same output), `GGML_HIP_FRANK_WMMA_DIR: frank_v2_geglu.co embedded too` (without it a GeGLU runs as a kernel of its own, the same output) and `GGML_HIP_FRANK_WMMA_DIR: the BF16 gate / up / SwiGLU kernel frank_bf16_glu_f32.co embedded too` (without it BF16 weights keep hipBLASLt's GEMMs, the same output); without the option FW1's code is built but has no kernels, and K1's GEMMs all stay on hipBLASLt (the same output, prefill 2.5-2.8 % slower).  Read when configuring: configure again after changing the files |
| `FRANK_FA_TYPES` | `f16;q4_0;q5_1;q8_0;bf16;iq4_nl` (the default) | the K / V cache types this repository's flash-attention kernels (`fattn-own-*`) compile instances for, read by `ggml/src/ggml-cuda/fattn-own.cmake`; `f16` is always built.  A type left out, a mixed K / V pair and an f8_e4m3 cache run on the f16 instances with K and V converted to f16 (slower; the log names the type to add).  The configure log says `FlashAttention (fattn-own) K/V types: ...`.  Official llama.cpp's `GGML_CUDA_FA_QUANTS` sets only the official kernels' list |
| `CMAKE_HIP_COMPILER` | ROCm 10.2.0's `lib/llvm/bin/clang` (`clang.exe` on Windows) | otherwise CMake may find another ROCm's compiler |
| `CMAKE_PREFIX_PATH` | the ROCm root | the HIP, hipBLAS and hipBLASLt CMake packages of the same ROCm |
| `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` | Windows only: the SDK's `clang.exe`, `clang++.exe` | the MSVC ABI build the SDK expects |
| `GGML_HIP_RCCL` | Linux: either (we built with `1`); Windows: leave it out | it matters only with several GPUs and `-sm tensor`, and there only for `GGML_CUDA_ALLREDUCE=hybrid` or `nccl`, or when the copy engine cannot be set up ([SWITCHES-RB.md](SWITCHES-RB.md#multi-gpu)); the Windows SDK may not have RCCL (configure then fails) |
| `LLAMA_USE_PREBUILT_UI` | `OFF` (we built with it; optional) | otherwise configure tries to download the web UI |

The CI workflow adds `GGML_BACKEND_DL`, `GGML_NATIVE=OFF` and a C flag for a portable package; a local build does not need
them.

## Pitfalls

All systems:

- Check out the commit, not a branch: `git checkout --detach 830f776cda5508e407b4fe307090337060b7b63e`, then compare
  `git rev-parse HEAD^{tree}` with the first checkpoint.
- `git apply` warns about a new blank line at the end of seven files: two in J2 (`ggml/src/ggml-cuda/gated_delta_net.cuh`,
  `ggml/src/ggml-cuda/lf-kq-blas.cuh`), two in J3 (`ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/mmvq.cu`) and three
  in J6 (`ggml/src/ggml-cuda/norm.cuh`, `ggml/src/ggml-cuda/spec-step.cu`, `src/llama-context-mask.cpp`).  Harmless: the patches are
  applied as they are, and the tree checks include those lines.  When a script applies them, do not pipe `git apply`'s
  output into something that stops reading early (`| head`): the broken pipe ends `git apply` before it writes the files.
- Compiling `fattn-own-mma-f16-ncols1_32-ncols2_2-no_true16.cu` prints `'-real-true16' is not a recognized feature for this target (ignoring feature)` five times.  It comes from
  the x86 half of that file and is harmless; the flag is meant for its GPU half.
- ROCm 10.2.0's clang warns `loop not unrolled` 13 times, 12 in `softmax.cu` and one in `ssm-scan.cu`, both official llama.cpp's (10.0.0's does not),
  and GCC of one unused variable in `tools/server/server-context.cpp` (`n_batch_decode`).  Harmless.
- `kernel-asm/<file>.s was generated from other versions of ...` while configuring: the tree is not the pinned one, or a source was edited.  The build works;
  that kernel runs its compiled version.
- Configure logs `UI: no assets available - building without an embedded UI` with `LLAMA_USE_PREBUILT_UI=OFF`, and may
  log `UI: download dist.tar.gz... failed` without it.  Harmless: the build works offline, and `llama-server
  --no-webui` does not need the web UI.
- llama.cpp uses `ccache` by itself when it is installed (`GGML_CCACHE=OFF` turns that off); harmless for a build from these files.  When you edit the
  HIP sources yourself, turn it off: ccache looks at the host half of a HIP file only, so an edit inside an `#if` that only the GPU half takes, with the
  same number of lines, can give back the object from before it.
- The HIP sources take long to compile and a lot of memory per job: for an earlier release (on rdna-boosts r440) all
  the default targets (679 files) took about 17 minutes with 12 jobs on a 12-core Ryzen 9 3900X.  Lower the job count if
  the machine starts to swap.  The longest single files are `mmvf.cu`, the tile instances in `fattn-own-instances/` and
  `mmvq.cu`; the build starts them first.

Linux:

- With the Python-package ROCm, `libggml-hip.so` records no path to its libraries: when a system ROCm is in the loader's
  path (`/etc/ld.so.conf.d`), `libamdhip64` and `libhipblaslt` come from there without any message.  Run with
  `LD_LIBRARY_PATH=<build>/bin:<rocm root>/lib` and check with `ldd <build>/bin/libggml-hip.so` (or, while it runs,
  `/proc/<pid>/maps`) that every ROCm library is the 10.2.0 one.
- hipBLASLt loads its kernels from the `hipblaslt/library/gfx1201` folder next to `libhipblaslt.so`: nothing to copy as
  long as the 10.2.0 `libhipblaslt.so` is the one loaded.  Otherwise the log says `hipBLASLt has no ... kernels` and K1
  stays off; `HIPBLASLT_TENSILE_LIBPATH` can point at the folder.
- `HSA_USERPTR_FOR_PAGED_MEM=0` is set by default (C0001; [README](README.md#run-and-switches)).

Windows (**not tested** from version `2026121517` on: nothing is built or run on Windows any more.  These notes come from
earlier versions, built with ROCm 10.0.0; the 10.2.0 named here has never been tried on Windows):

- `git config --global core.autocrlf false` before cloning: with converted line endings the patches do not apply.
- Build in a Developer PowerShell for VS 2022 (it provides `rc.exe`, `mt.exe` and the Windows SDK libraries).  Not the
  2026 toolset (MSVC 14.51): every HIP file failed to compile with it.  The linker embeds an application manifest in every
  `.exe` and calls `mt.exe` from `PATH`: without it the DLLs build and the `.exe` files fail (`unable to find mt.exe in
  PATH`); put the Windows SDK's `bin\<version>\x64` folder in `PATH` and build again.
- Copy the SDK's `hipblaslt\library\gfx1201` folder (in the tarball under `bin\`; with the Python packages it may sit in
  a neighbouring package folder: look for a `gfx1201` folder whose parents are `library` and `hipblaslt`) into the folder
  of `llama-server.exe` (`build\bin`): hipBLASLt looks for it there.  Without it the log says `hipBLASLt has no ...
  kernels` and K1 stays off.  Elsewhere it needs `HIPBLASLT_TENSILE_LIBPATH`.
- Which ROCm DLLs load depends on the folder of the `.exe` and on `PATH`; a system-wide `HIP_PATH` may name another SDK.
  Put the 10.2.0 SDK's `bin` first in `PATH`, or copy its runtime DLLs next to the `.exe` as
  [`package.ps1`](packaging/windows/package.ps1) does.

## Checking the result

- The tree hashes above, and the configure lines of `FRANK_HIPBLASLT` and `GGML_HIP_FRANK_WMMA_DIR` ([build options](#build-options)); with step 3 also
  `Kernels embedded as assembly: 40 files of kernel-asm/`.
- The ROCm libraries the binary loads (Linux: `ldd`; Windows: the DLLs found next to the `.exe` or in `PATH`) are the
  ones of the ROCm the build was made with.
- With a model, the startup log lines listed under [Run and switches](README.md#run-and-switches).
- The KLD reference ([STRUCTURE.md](STRUCTURE.md#lossy-parts), [HISTORY.md](HISTORY.md)) is the same binary with
  `FRANK_ALL=0`, which turns this repository's own parts off and keeps the rdna-boosts code they build on.
