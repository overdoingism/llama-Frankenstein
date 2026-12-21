# Build

Written with Claude (AI).  How the build behind the [README](README.md#reproduction-conditions)'s numbers was made, as
conditions to meet rather than a script: what the source tree must be, the versions, the principles, a tree hash to check
after each stage, and the pitfalls we ran into on Linux and Windows.  It is meant to be enough for a person or an AI agent
to repeat the build on either system.

## The result

A HIP build of llama.cpp for gfx1201 whose source tree is official llama.cpp at the pinned commit with this repository's
nineteen patch files applied, built with three GEMM kernels from
[frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) embedded.  Nothing else is fetched: the code these
patches take from [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) is in the J and G patches
(MIT; its license and a notice in [`third_party/rdna-boosts/`](third_party/rdna-boosts)).  `llama-server` is all the measurements need
(`llama-bench` for speed alone).

## Pinned versions

| what | version |
|---|---|
| llama.cpp | commit `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (master, 2026-12-20; it carries no build tag).  If the commit is gone: the tag `pin/llama.cpp-6a72ead81` in [overdoingism/llama-cpp-rdna-boosts](https://github.com/overdoingism/llama-cpp-rdna-boosts), the same commit |
| this repository | all nineteen patch files, in this order: `J1-*` to `J7-*`, `FW1-*`, the `C*` patches, `G1-*` to `G6-*` |
| frankenstein-wmma | commit `409c9fe40b240a621de3d422920b9f4710851067` of [overdoingism/frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma): its code objects `frank_v2.co`, `frank_v2_glu.co` and `frank_v2_gsu.co`, assembled with the ROCm below ([checkpoints](#checkpoints) for their SHA-256) |
| ROCm | 10.0.0 with hipBLASLt.  Linux: AMD's TheRock Python packages `rocm[libraries,devel,device-gfx1201]==10.0.0`, whose `_rocm_sdk_devel` folder is the ROCm root.  Windows: TheRock's `therock-dist-windows-gfx120X-all-10.0.0` (URL and SHA-256 in the [CI workflow](.github/workflows/windows-gfx1201.yml)).  HIP compiler: that release's clang (`AMD clang version 23.0.0git`, llvm-project `8f497e0992fb`) |
| compilers, build tools | Linux: GCC 13.3 for C / C++, CMake 3.28, make.  Windows: the SDK's clang for C, C++ and HIP, Visual Studio 2022 (not 2026) for the libraries and tools, CMake 4.3, Ninja, Git for Windows |
| GPU | gfx1201 (Radeon AI PRO R9700).  gfx1200 takes the same paths but is untested |

## Method

1. A clean llama.cpp checkout at the pinned commit.
2. This repository's nineteen patch files with `git apply`, in the order J1, J2, J3, J4, J5, J6, J7, FW1, C0001,
   C0002, C0004, C0006, C0007, G1, G2, G3, G4, G5, G6, each checked with `git apply --check` right before it is applied:
   each patch builds on the ones before it, so checking them all up front fails.  They are plain diffs; nothing is
   committed.
3. frankenstein-wmma's three code objects, made from its pinned commit with the same ROCm's clang
   ([below](#frankenstein-wmma-code-objects)).
4. A HIP build for gfx1201 with the ROCm 10.0.0 compiler and libraries, configured after step 2, with
   `GGML_HIP_FRANK_WMMA_DIR` naming the folder of step 3.
5. The checks below.

## Principles

- **Pin by commit, check by tree.**  A tag can move or disappear; a tree hash says whether the files are exactly the ones
  that were measured.  Check the tree after each stage ([checkpoints](#checkpoints)); on a mismatch stop there and fix the
  base instead of building.
- **Never merge by hand.**  A patch that does not apply means a wrong base or converted line endings.  Do not use fuzz,
  `--3way`, `--reject` or edits to the patches, and do not leave a patch out: a group alone is not guaranteed to build.
  Parts are turned off at run time with their switches, never by building without them.
- **One ROCm.**  The HIP compiler, the CMake packages it finds and the libraries loaded at run time all come from the same
  ROCm 10.0.0.  A second ROCm on the machine (a distribution's `/opt/rocm-*`, an older SDK in `HIP_PATH`) gets picked up
  silently when nothing says otherwise.
- **The measured configuration is the default one.**  Set the build options below and leave everything else at the
  llama.cpp defaults.  The switches are environment variables read when the server starts, not build options.
- **Configure after applying.**  The patches add source files (among them the flash-attention kernels `fattn-own-*`,
  `fattn-frank.*` and their instances in `ggml/src/ggml-cuda/fattn-own-instances/`), which the build lists only when it
  is configured.

## Checkpoints

| after | command | tree |
|---|---|---|
| the llama.cpp checkout | `git rev-parse HEAD^{tree}` | `ad1374cb99ebff22069537737abc469c39f47fc1` |
| J1 to J7 | `git add -A`, then `git write-tree` | `f6641b3e4deae1618099cea1a8a6136986ee51da` |
| FW1 | `git add -A`, then `git write-tree` | `5f8b9d87e94e0e4af47fc9d7c1ac8bdddd500938` |
| C0001 to C0007 | `git add -A`, then `git write-tree` | `3b1c0d317cdbac218f57aad6f01a76db222b7046` |
| G1 to G6 (all nineteen files) | `git add -A`, then `git write-tree` | `42e8b66354b45820776c5893c0f1cf66948718cc` |
| frankenstein-wmma's code objects | `sha256sum` | `frank_v2.co` `af5de0cb175c106736e34eee2814d4647dfac098de0ec2a0bbbd0ba63e5b157d`, `frank_v2_glu.co` `e87ee543816ce2d1b12a968ff7976f8589feb3fa9decac9d8329778e02b29a91`, `frank_v2_gsu.co` `eba3bdfddac058fb63ffdf4ce4618d80e3857f1cdbee18fe723ea8f23feef093` |

`git apply` leaves the new files untracked, so the checks after it stage everything first (that changes no file).  A
build folder named `build*` at the top is ignored by llama.cpp's `.gitignore`; check before configuring if it lives
elsewhere inside the tree.

## frankenstein-wmma code objects

FW1's three GEMM kernels come from [frankenstein-wmma](https://github.com/overdoingism/frankenstein-wmma) (MIT) as gfx1201
code objects, made from assembly by its tools and embedded into `ggml-hip` at build time.  From a checkout of the pinned
commit, with the ROCm 10.0.0 clang (`$CL` below) and Python 3:

```bash
mkdir -p build
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2.s --frag
python3 tools/mkv1.py kernels/ref626/frank626.s build/frank_v2_glu.s --frag --glu
python3 tools/mkvar.py build/frank_v2.s build/frank_v2_gsu.s --gsu
for k in frank_v2 frank_v2_glu frank_v2_gsu; do
  $CL -x assembler -target amdgcn-amd-amdhsa -mcode-object-version=4 -mcpu=gfx1201 -c -o build/$k.o build/$k.s
  $CL -target amdgcn-amd-amdhsa -mcpu=gfx1201 -o build/$k.co build/$k.o
done
sha256sum build/frank_v2.co build/frank_v2_glu.co build/frank_v2_gsu.co
```

These are the commands of its `tools/build.sh` for the three files (the script also builds the reference kernel and a test
program that needs hipBLASLt; `ROCM_PATH` points it at the ROCm root).  On Windows run the same commands in PowerShell with
`python` and the SDK's `lib\llvm\bin\clang.exe`.  The hashes must equal those under [checkpoints](#checkpoints): the
code objects are the same bytes on every machine with this ROCm.  Then configure with
`-DGGML_HIP_FRANK_WMMA_DIR=<checkout>/build`.

## Build options

| option | value | why |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | |
| `GGML_HIP` | `ON` | |
| `GPU_TARGETS` (we also set its older name `AMDGPU_TARGETS`) | `gfx1201` | the GPU the measurements ran on |
| `GGML_HIP_NO_VMM` | `ON` (the default) | with `OFF` a long context overflows into shared GPU memory on Windows and prefill drops to about a quarter |
| `FRANK_HIPBLASLT` | `ON` (the default) | links hipBLASLt for the fp8 prefill matmuls (J2's K1 and M4).  The configure log must say `FRANK_HIPBLASLT: hipBLASLt found, FRANK_KQ_BLAS available`; `not found, FRANK_KQ_BLAS compiled out` means the build lacks them |
| `GGML_HIP_FRANK_WMMA_DIR` | the folder holding `frank_v2.co`, `frank_v2_glu.co` and `frank_v2_gsu.co` (step 3) | embeds FW1's GEMM kernels into `ggml-hip`.  The configure log must say `GGML_HIP_FRANK_WMMA_DIR: K1's frankenstein-wmma kernels embedded from ...` and `GGML_HIP_FRANK_WMMA_DIR: the split-K kernel frank_v2_gsu.co embedded too` (without `frank_v2_gsu.co` in the folder the GEMMs hipBLASLt would split stay on hipBLASLt, the same output); without the option FW1's code is built but has no kernels, and K1's GEMMs all stay on hipBLASLt (the same output, prefill 2.5-2.8 % slower).  Read when configuring: configure again after changing the files |
| `FRANK_FA_TYPES` | `f16;q4_0;q5_1;q8_0;bf16;iq4_nl` (the default) | the K / V cache types this repository's flash-attention kernels (`fattn-own-*`) compile instances for, read by `ggml/src/ggml-cuda/fattn-own.cmake`; `f16` is always built.  A type left out, a mixed K / V pair and an f8_e4m3 cache run on the f16 instances with K and V converted to f16 (slower; the log names the type to add).  The configure log says `FlashAttention (fattn-own) K/V types: ...`.  Official llama.cpp's `GGML_CUDA_FA_QUANTS` sets only the official kernels' list |
| `CMAKE_HIP_COMPILER` | ROCm 10.0.0's `lib/llvm/bin/clang` (`clang.exe` on Windows) | otherwise CMake may find another ROCm's compiler |
| `CMAKE_PREFIX_PATH` | the ROCm root | the HIP, hipBLAS and hipBLASLt CMake packages of the same ROCm |
| `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` | Windows only: the SDK's `clang.exe`, `clang++.exe` | the MSVC ABI build the SDK expects |
| `GGML_HIP_RCCL` | Linux: either (we built with `1`); Windows: leave it out | it matters only with several GPUs and `-sm tensor`, and there only for `GGML_CUDA_ALLREDUCE=hybrid` or `nccl`, or when the copy engine cannot be set up ([SWITCHES-RB.md](SWITCHES-RB.md#multi-gpu)); the Windows SDK may not have RCCL (configure then fails) |
| `LLAMA_USE_PREBUILT_UI` | `OFF` (we built with it; optional) | otherwise configure tries to download the web UI |

The CI workflow adds `GGML_BACKEND_DL`, `GGML_NATIVE=OFF` and a C flag for a portable package; a local build does not need
them.

## Pitfalls

All systems:

- Check out the commit, not a branch: `git checkout --detach 6a72ead8115d17ffe8d37bd32d49cd1135548f96`, then compare
  `git rev-parse HEAD^{tree}` with the first checkpoint.
- `git apply` warns about a new blank line at the end of seven files: two in J2 (`ggml/src/ggml-cuda/gated_delta_net.cuh`,
  `ggml/src/ggml-cuda/lf-kq-blas.cuh`), two in J3 (`ggml/src/ggml-cuda/mmvf.cu`, `ggml/src/ggml-cuda/mmvq.cu`) and three
  in J6 (`ggml/src/ggml-cuda/norm.cuh`, `ggml/src/ggml-cuda/spec-step.cu`, `src/llama-context-mask.cpp`).  Harmless: the patches are
  applied as they are, and the tree checks include those lines.  When a script applies them, do not pipe `git apply`'s
  output into something that stops reading early (`| head`): the broken pipe ends `git apply` before it writes the files.
- The patches are large (4.6 MB together, 406 files; J1 alone about 1.1 MB): the rdna-boosts code these patches keep is
  inside them, each part in the group it belongs to.
- Configure logs `UI: no assets available - building without an embedded UI` with `LLAMA_USE_PREBUILT_UI=OFF`, and may
  log `UI: download dist.tar.gz... failed` without it.  Harmless: the build works offline, and `llama-server
  --no-webui` does not need the web UI.
- llama.cpp uses `ccache` by itself when it is installed (`GGML_CCACHE=OFF` turns that off); harmless.
- The HIP sources take long to compile and a lot of memory per job: for the previous release (on rdna-boosts r440) all
  the default targets (679 files) took about 17 minutes with 12 jobs on a 12-core Ryzen 9 3900X.  Lower the job count if
  the machine starts to swap.  The longest single files are `mmvf.cu`, the tile instances in `fattn-own-instances/` and
  `mmvq.cu`; the build starts them first.

Linux:

- With the Python-package ROCm, `libggml-hip.so` records no path to its libraries: when a system ROCm is in the loader's
  path (`/etc/ld.so.conf.d`), `libamdhip64` and `libhipblaslt` come from there without any message.  Run with
  `LD_LIBRARY_PATH=<build>/bin:<rocm root>/lib` and check with `ldd <build>/bin/libggml-hip.so` (or, while it runs,
  `/proc/<pid>/maps`) that every ROCm library is the 10.0.0 one.
- hipBLASLt loads its kernels from the `hipblaslt/library/gfx1201` folder next to `libhipblaslt.so`: nothing to copy as
  long as the 10.0.0 `libhipblaslt.so` is the one loaded.  Otherwise the log says `hipBLASLt has no ... kernels` and K1
  stays off; `HIPBLASLT_TENSILE_LIBPATH` can point at the folder.
- `HSA_USERPTR_FOR_PAGED_MEM=0` is set by default (C0001; [README](README.md#run-and-switches)).

Windows (not verified from version `2026121517` on: nothing is built or checked on Windows any more; these notes come
from earlier versions):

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
  Put the 10.0.0 SDK's `bin` first in `PATH`, or copy its runtime DLLs next to the `.exe` as
  [`package.ps1`](packaging/windows/package.ps1) does.

## Checking the result

- The tree hashes above, and the configure line of `FRANK_HIPBLASLT`.
- The ROCm libraries the binary loads (Linux: `ldd`; Windows: the DLLs found next to the `.exe` or in `PATH`) are the
  10.0.0 ones.
- With a model, the startup log lines listed under [Run and switches](README.md#run-and-switches).
- The KLD reference ([STRUCTURE.md](STRUCTURE.md#lossy-parts), [HISTORY.md](HISTORY.md)) is the same binary with
  `FRANK_ALL=0`, which turns this repository's own parts off and keeps the rdna-boosts code they build on.
