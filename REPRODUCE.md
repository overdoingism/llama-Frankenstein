# Reproduction conditions and suggested settings

How the numbers in the [README](README.md#reproduce-and-performance) were obtained, so that they can be measured again, and [settings for other models](#suggested-settings-per-model).  Not a
recommendation to run these patches; no binaries are published here.  Written with Claude (AI).

| what | version |
|---|---|
| llama.cpp | commit `6ea86e84164929ef675bc0dbbfaef131f9117427` (master, 2026-12-31), with the twenty files of [`patches/`](patches) and, optional, those of [`kernel-asm/`](kernel-asm/README.md) |
| frankenstein-wmma | the latest `main` |
| ROCm | 10.2.0, compiled for gfx1201 |
| system | Linux, one Radeon AI PRO R9700 |

The build, step by step: [BUILD.md](BUILD.md).  Tested on gfx1201 only.  gfx1200 (RX 9060 XT) takes the same paths but is untested; on RDNA3 use rdna-boosts.  Windows is not tested.

## Run

The command for Qwen3.8-27B (here `UD-Q5_K_M`; for another file of it only `-m` changes).  Muse-Glimmer's is [below](#suggested-settings-per-model):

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
| `-md ... -ngld 99 --spec-draft-n-max 5`, `--spec-type draft-dflash` | The DFlash2 draft model, for Qwen3.8-27B only ([z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M).  Another model needs its own, such as [Muse-Glimmer's](#suggested-settings-per-model); without one leave out the last three lines. |
| `--spec-draft-sampling coupled` | At a temperature above 0, draft and target draw each token with the same noise, and a draft is kept when both drew the same one: more drafts are kept than with llama.cpp's default, and the output still follows the model's distribution exactly. |

Not in the command above:

- `--spec-type draft-mtp --spec-draft-n-max 5`, without `-md`: for a model with its own MTP layer and no DFlash2 draft.  A cap of 5 was the best on average.
- `--spec-type ngram-mod,draft-dflash --spec-ngram-mod-n-max 30 --spec-ngram-mod-n-match 30`: adds n-gram drafts from the prompt; much faster when the
  model rewrites a file it was given.

## Suggested settings per model

Measured with these patches on one Radeon AI PRO R9700.  Another file of the same model takes the same settings.  *Last update* (YYYYMMDD) is the day a row's speeds were last measured.

| model | DFlash2 draft model | `--spec-draft-n-max` | `-ctk`, `-ctv` | `FRANK_SPEC_BOOST` (optional, lossy) | prefill t/s, 8K / 32K | decode t/s, 8K / 32K | last update |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B, `UD-Q5_K_M` (Unsloth) | [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M | 5 | `q8_0r` | 1.43 | 3160 / 2941 | 74.7 / 64.4 | 20270101 |
| Qwen3.8-27B, `UD-Q4_K_XL` (Unsloth) | [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M | 5 | `q8_0r` | 1.43 | 3160 / 2958 | 73.4 / 67.0 | 20270101 |
| Qwen3.8-27B, `MXFP4` (FreedomAISVR) | [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF), Q4_K_M | 5 | `q8_0r` | 1.43 | 3288 / 3062 | 88.2 / 75.9 | 20270101 |
| Muse-Glimmer-1.5-30B, `INT4-Q4_K` (Meta) | Meta, `INT4-Q4_K` | 8 | `f16` | 1.3 | 2787 / 2708 | 105.8 / 75.1 | 20270101 |

All with `--spec-draft-sampling coupled`.  The speeds are measured like the [README](README.md#reproduce-and-performance)'s: one request at a time, greedy, where the boost does nothing.

Qwen3.8-27B runs with the command above.  Muse-Glimmer-1.5-30B (while several requests decode together, each drafts at most 5 tokens):

```bash
./llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngl 99 -c 245760 --parallel 2 --kv-unified \
  -ub 2048 -b 2048 -fa on -ctk f16 -ctv f16 \
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngld 99 --spec-draft-n-max 8 \
  --spec-type draft-dflash --spec-draft-sampling coupled --jinja
```

### Why these settings

- **Draft length.**  A longer draft is right less often, and what a step costs depends on the batch: 1 to 8 tokens and 9 to 16 tokens run on different kernels, and a batch of 9 to 16
  costs less than one of 7 or 8.  The 27B's draft model writes at most 7 tokens, and 5 was the best cap on average.  Muse-Glimmer's writes up to 15; 8 was better than 5, 11 or 15.
- **KV cache.**  `q8_0r` has the size of `q8_0` and its own decode kernel, for models with a head size of 256 and at most 6 query heads per KV head: Qwen3.8-27B.  Muse-Glimmer has
  128-dim heads with 16 query heads per KV head, so few KV rows that `f16` fits.
- **Boost.**  With coupled drafts and a temperature above 0, `FRANK_SPEC_BOOST` keeps drafts that the model nearly drew: more tokens a step, and a few tokens the model would not have
  drawn.  It is off unless you set it.  At temperature 1.0:

  | boost | tokens a step | tokens replaced |
  |---|---|---|
  | 1.1 | +1.2 to 1.5 % | 0.4 to 0.6 % |
  | 1.2 | +2.3 to 2.9 % | 0.8 to 1.2 % |
  | 1.3 | +3.3 to 4.2 % | 1.2 to 1.7 % |
  | 1.43 | +4.4 to 5.7 % | 1.6 to 2.3 % |
  | 1.67 | +6.2 to 8.0 % | 2.2 to 3.2 % |
  | 2.0 | +8.2 to 10.6 % | 3.0 to 4.2 % |

  The figures come from `UD-Q4_K_XL` and `INT4-Q4_K`, computed from recorded probabilities on reasoning, tool-calling and general prompts; the two models gave nearly the same figures.  A large boost also makes it a little
  harder to leave a repetition: from 1.43 on this could be measured, up to 1.3 not.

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
