# Reproduction conditions

How the numbers under [Performance](README.md#performance) were obtained, so that they can be measured again.  Not a recommendation to run these patches; no binaries are published here.
Written with Claude (AI).

| what | version |
|---|---|
| llama.cpp | commit `52fa5cbd29649a4d9e6df87725ff3d2b9fd9ce19` (master, 2026-12-28), with the twenty files of [`patches/`](patches) and, optional, those of [`kernel-asm/`](kernel-asm/README.md) |
| frankenstein-wmma | the latest `main` |
| ROCm | 10.2.0, compiled for gfx1201 |
| system | Linux, one Radeon AI PRO R9700 |

The build, step by step: [BUILD.md](BUILD.md).  Tested on gfx1201 only.  gfx1200 (RX 9060 XT) takes the same paths but is untested; on RDNA3 use rdna-boosts.  Windows is not tested.

## Run

The command behind the numbers:

```bash
./llama-server -m Qwen3.8-27B-UD-Q5_K_M.gguf -ngl 99 -c 131072 --kv-unified \
  -ub 2048 -b 2048 -fa on -ctk q8_0r -ctv q8_0r \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 5 \
  --spec-type draft-dflash \
  --spec-draft-sampling coupled
```

| parameter | why |
|---|---|
| `-ub 2048 -b 2048` | J2's prefill matmuls are fastest on 2048-token batches.  If a long context does not fit, lower it (e.g. 1536): about 1.1 MiB of compute buffer per token. |
| `-fa on -ctk q8_0r -ctv q8_0r` | J1's cache: the memory of `q8_0`, with its own decode / verify kernel.  A layer that kernel does not take (a head size other than 256, more than 6 query heads per KV head) keeps `q8_0` and logs it. |
| `-md ... -ngld 99 --spec-draft-n-max 5`, `--spec-type draft-dflash` | The DFlash2 draft model, for Qwen3.8-27B only ([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M).  With any other model leave out the last three lines. |
| `--spec-draft-sampling coupled` | At a temperature above 0, draft and target draw each token with the same noise, and a draft is kept when both drew the same one: more drafts are kept than with llama.cpp's default, and the output still follows the model's distribution exactly. |

Not in the command above:

- `--spec-type draft-mtp --spec-draft-n-max 5`, without `-md`: for a model with its own MTP layer and no DFlash2 draft.  A cap of 5 was the best on average.
- `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-max 30 --spec-ngram-mod-n-match 30`: adds n-gram drafts from the prompt; much faster when the
  model rewrites a file it was given.

## Environment

C0001 sets ROCm's `HSA_USERPTR_FOR_PAGED_MEM=0` on Linux (a value you set is kept): the driver then allocates pinned host memory itself,
and memory pressure no longer stops the GPU queues for up to half a second at a time.  The cost: those buffers, about
0.7 GB with every layer on the GPU, stay in RAM; with large weights in host memory they count against the driver's limit.

## Switches

Nearly every part has an environment variable, read once at startup, and is on by default, the lossy K1, F8 and M4 included; the parts marked opt-in
are off.  `0` turns a part off; `FRANK_ALL=0` turns off everything that changes values or the order of work, which is the reference of the KLD figures.  All of
them: [SWITCHES.md](SWITCHES.md); RB's own: [SWITCHES-RB.md](SWITCHES-RB.md).

## What to check at run time

- The startup log shows `mmvk on (...)`, `FRANK_KQ_BLAS: hipBLASLt found; K1 prefill GEMM in fp8`, `K1 warm-up (2048 tokens, ...): fp8 GEMM ready for 8
  shapes`, and with a draft `int2 coarse head for output.weight (...)`.  `hipBLASLt has no ... kernels` means K1 stays off ([BUILD.md](BUILD.md#pitfalls)).
- Hide a CPU's integrated GPU (`HIP_VISIBLE_DEVICES`): K1 needs every visible GPU to be a gfx1201, and FW1, the int2 draft head and J6's loop are on by
  default with one GPU only.
- Several gfx1201 GPUs work.  The prefill's KV length is then padded, so tokens can differ from one GPU's at near ties
  (`LLAMA_KV_N_PAD_PREFILL=0` turns the padding off).  Speed with several GPUs is not measured here.
- J7's prompt-cache and checkpoint pools pin about 13 GiB of host RAM with this command; `FRANK_SERVER_CACHE_PINNED` and `FRANK_SERVER_CKPT_PINNED` lower it.
- `--fit` does not count the int2 draft head (about 0.4 GiB) and J6's loop (0.13 GiB).
