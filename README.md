# Infernix

A from-scratch C++20/CUDA single-GPU inference engine retuned for the **NVIDIA DGX Spark** (`NVIDIA GB10`, `sm_121a`, 128 GB unified LPDDR5X, 64-bit Linux `aarch64`), based on [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer).

## Features

- **Native `sm_121a` Execution**: Retuned CUDA kernels (`NVFP4 A4` TMA, `1:1` FP32 Tensor Core accumulation, 24 MiB L2 CTA rasterization) with unified-memory MoE residency and streaming Per-Layer Embedding (PLE) n-gram tables.
- **OpenAI & Anthropic HTTP Server**: `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/decide` with streaming, reasoning controls, tolerant tool-call recovery, and constrained decoding (JSON Schema, regex, GBNF, choice grammars).
- **Multimodal Vision**: Built-in vision encoder support via `--vision`.
- **Speculative Decoding**: Multi-Token Prediction (`--spec mtp`), DFlash2 companion drafting (`--spec dflash2 --draft-model`), and n-gram copy drafting.
- **LoRA Adapters**: Runtime Hugging Face PEFT LoRA loading via `--lora <dir|adapter_model.safetensors>` with adjustable strength via `--lora-scale <float>` (supports `Qwen4ExpForCausalLM` `lm_head` adapters and Inkling 2).
- **Hybrid Prefix Cache & Quantized KV**: Content-addressed 64-token KV + GDN/conv state snapshots across GPU, host RAM, and disk, with 7 KV cache formats (`bf16`, `fp8`, `int8`, `k8v4`, `nvfp4`, `k4v2`, `vq2`).

## Supported Models

| Model | Architecture | Artifact / Download | Notes |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | `FastQ-RHT16` (`69.999 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP. |
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) | `FastQ-RHT16` (`21.2 GiB`), `--vision`, `--expert-a4-activations`, PLE n-gram volume, MTP, DFlash2. |
| **Qwen4-35B-A3B DFlash2** | `Qwen4ExpForCausalLM` (draft) | [eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix) | Companion DFlash2 draft artifact (`525 MiB`) for `Qwen4-35B-A3B` via `--spec dflash2 --draft-model`. |
| **Inkling 2 Mini** | — | [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | Pre-converted `.infernix` artifact. |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | [huggingface.co/wallawalla47](https://huggingface.co/wallawalla47) | Dense and MoE checkpoints. |

Other `.infernix` artifacts for **Qwen3.5**, **Qwen3.6**, and **Qwen3.8** can be found at [https://huggingface.co/wallawalla47](https://huggingface.co/wallawalla47).

## Quick Start

### Prerequisites

Ubuntu 24.04 LTS (`aarch64`), CUDA 13.0, GCC 13.3:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

### Build

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench
```

> [`Dockerfile`](Dockerfile) is untested; native host builds are recommended.

### Run

Start the server with any `.infernix` artifact:

```bash
./build-native/apps/infernix-serve /path/to/model.infernix \
  --chat-template tools/chat_templates/qwen3_8.jinja \
  --host 0.0.0.0 --port 8000
```

Or launch the `Qwen3.8-Flash-Next` (`FastQ-RHT16`) or `Qwen4-35B-A3B` (`FastQ-RHT16`) preset via [`tools/run_server.sh`](tools/run_server.sh) or [`tools/run_qwen4_35b.sh`](tools/run_qwen4_35b.sh):

```bash
./tools/run_server.sh fastq
./tools/run_qwen4_35b.sh
SPEC_BACKEND=dflash2 ./tools/run_qwen4_35b.sh
```

See [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md) and [HTTP Serving](docs/serving.md) for concurrency queueing (`--pending-timeout-ms`, `--max-pending-requests`), PLE cache sizing (`--ngram-cache-mib`), and `INFERNIX_DRAFT_EXPERT_PRUNE`.

### LoRA Adapters (`Qwen4-35B-A3B` Multilingual Fix)

Infernix supports loading a single Hugging Face PEFT LoRA adapter at startup via `--lora` and scaling its strength with `--lora-scale` (default `1.0`).

For `Qwen4-35B-A3B`, the [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) adapter (`lm_head`, rank 29, 16 MiB VRAM) eliminates Simplified Chinese Hanzi leakage in non-Chinese languages (such as Thai, Korean, Japanese, and European languages) and works alongside DFlash2 speculative decoding without decode slowdown. Pass the `peft/` folder (containing `adapter_config.json` and `adapter_model.safetensors`, not the `.gguf` file):

```bash
./build-native/apps/infernix /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix \
  --spec dflash2 --draft-model /path/to/Qwen4-35B-A3B-DFlash2-Infernix.infernix \
  --draft-tokens auto \
  --lora /path/to/Qwen4-35B-A3B-Multilingual-LORA \
  --lora-scale 0.8 \
  --prompt "..."
```

> **Tip:** `--lora-scale 0.8` was measured as the lowest scale that eliminates Simplified Chinese Hanzi leakage on multilingual prompts while minimizing logit perturbation relative to the unadapted base model. Both `infernix` and `infernix-serve` accept `--lora` and `--lora-scale`.

### RTX 5090 (`sm_120a`, x86-64)

The same sources build and run on a single GeForce RTX 5090 (32 GB). Kernels and route tables are
the GB10 ones: a cold-cache sweep found faster bit-exact 5090 routes for a few Qwen4 projections, but
they lost 3.5% in end-to-end decode, so they are not used. CPU experts take the AVX2 / AVX-VNNI /
AVX-512 VNNI routes on x86-64 hosts. Ubuntu 26.04 `x86_64`, CUDA 13.4:

```bash
sudo apt-get install -y libjpeg-turbo8-dev   # the repository pins the aarch64 libjpeg-turbo only
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
ninja -C build-native -j "$(nproc)" infernix-serve
```

On a discrete GPU the Qwen4 routed experts are uploaded to VRAM when they all fit with 4 GiB to
spare (`INFERNIX_EXPERTS_ON_GPU=0` keeps them in pinned host memory instead). The defaults of
`run_qwen4_35b.sh` size the KV cache for GB10's 128 GB; on 32 GB use one 262K request:

```bash
KV_CAPACITY=262144 MAX_CONCURRENCY=1 ./tools/run_qwen4_35b.sh
```

Measured with `Qwen4-35B-A3B` `FastQ-RHT16` (converted with `--components text,vision,mtp
--screen-heads --proposal` from `RadixArk/Qwen4-35B-A3B-NVFP4`), int8 KV, MTP + LM-head draft, `c1`:
11.5 s startup, 20.3 GiB weights + 3.0 GiB KV in VRAM, n-gram table in RAM (19.1 GiB);
greedy decode 425-602 tok/s on 600-700 token answers (prose / code / summary / French);
138K-token prompt prefill 6.0 s cold, 0.1 s from the prefix cache.

## Performance Snapshot (`NVIDIA GB10`)

Measured on `Qwen3.8-Flash-Next` (`FastQ-RHT16`, `int8` KV cache, `68.8 GiB` GPU weights, `~14–16s` startup):

| Benchmark | Result |
|---|---|
| **`llama-benchy` (`pp2048 tg128 @ d0`, `c1 / c2 / c4`)** | `107.2` / `155.1` / `220.0 tok/s` |
| **Greedy decode (`c1`, real prompts, MTP)** | `101.6–122.5 tok/s` (`76.9–82.0%` acceptance) |
| **`262K` NIAH Gate (`2048` needles)** | **PASS (`2048/2048`)** at `163.4–365.6 tok/s` |
| **`tool-eval-bench` (`HC4-W4Dense`)** | **99 / 100** (`68` passed, `0` partial, `1` failed) |

## Documentation

Notice: Correct documentation for DGX Spark is in progress. Join the [Discord channel](https://discord.gg/4c5ZJ8rjtw) if you have a question.


**User Guides**
- [CLI Guide](docs/cli.md)
- [HTTP Serving & API Reference](docs/serving.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md)
- [Weight Conversion Guide](docs/weight-conversion.md)
- [Perplexity & Quality Evaluation](docs/perplexity.md)

**Engineering & Architecture**
- [Performance Overview](docs/performance.md)
- [GB10 Optimization Roadmap](docs/gb10_roadmap.md)
- [Engine Architecture](docs/maintainer/engine-architecture.md)
- [Numerical Acceptance Policy](docs/maintainer/model-quality.md)
- [Documentation Map](docs/README.md)

## Credits

- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8-Flash-Next`
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221)) — single-GPU `Qwen3.8-Flash-Next` execution
- [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, the Qwen team, and NVIDIA
