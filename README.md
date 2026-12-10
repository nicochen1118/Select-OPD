# OPSA: Output-Preserving Visual Token Selection and Adaptation

This repository implements the two-stage method in *OPSA: Output-Preserving Visual Token Selection and Adaptation for Efficient Multimodal Large Language Models*. It includes Qwen3-VL and InternVL3.5 HF backbones, training and controlled ablations, full-token and compressed generation, a nine-benchmark evaluation adapter, and latency and JSD diagnostics.

## Install and prepare data

Use Python 3.11 or 3.12 and a matching PyTorch/torchvision pair. Install the CUDA build appropriate for your system, then install OPSA. A CPU setup can run the miniature-backbone tests.

```bash
python -m pip install -e '.[eval]'
python -m unittest discover -s tests -v
```

Prepare [LT-OPD-14K](https://huggingface.co/datasets/yyy051007/LT-OPD-14K) with the upstream verifier. Keep the source data and Git checkout outside your Git history. The following example uses an isolated Python 3.12 environment for the upstream CLI because its modeling dependencies target a different Transformers version.

```bash
git clone https://github.com/Yrxxxxxxxx1007/LT-OPD.git data/lt-opd
git -C data/lt-opd checkout bfaafbaca89cfeb64dea8dd56d31d2faf7b0a6a0
python3.12 -m venv data/lt-env
data/lt-env/bin/pip install -e data/lt-opd
data/lt-env/bin/lt-opd data --dataset yyy051007/LT-OPD-14K --output data/LT-OPD-14K
opsa convert-lt --parquet data/LT-OPD-14K/train.parquet --output data/lt14k.jsonl
```

The converter preserves the public release's sample order, canonical query, and answer-delimiter protocol. The selector receives the question and options. The MLLM receives its own chat template with the image, release prompt, and prompt-owned opening answer tag. OPD does not read annotated answers. For custom data, use a UTF-8 JSONL manifest with one object per line:

```json
{"id":"example-1","image":"images/001.jpg","query":"What color is the cup?","prompt":"What color is the cup? Answer in one word.","answer":"blue"}
```

Image paths are relative to the manifest. Supply `answer` for SFT, Offline-KD, or the reference-prefix diagnostic. A manifest for inference can also store a list of image paths.

## Train both stages

```bash
MODEL=Qwen/Qwen3-VL-2B-Instruct
DATA=data/lt14k.jsonl
RUN=runs/qwen2b-vis-25

torchrun --standalone --nproc-per-node=4 -m opsa.cli train \
  --model "$MODEL" --data "$DATA" --stage 1 --variant vis --ratio 0.25 \
  --output "$RUN/stage1"

torchrun --standalone --nproc-per-node=4 -m opsa.cli train \
  --model "$MODEL" --data "$DATA" --stage 2 --selector "$RUN/stage1/selector.pt" \
  --output "$RUN/stage2"
```

Use `--revision` to pin the same model commit for training and inference. Stage I freezes the backbone, generates hard-pruned rollouts, and fits the selector and denoiser via full-vocabulary JSD on those prefixes. Stage II freezes the selector and fits rank-16 LoRA on physically gathered visual embeddings. The frozen teacher uses the full prompt and disables LoRA. Both stages use four examples per optimizer update, one pass, seed 42, BF16 backbone on CUDA, and SDPA. Default AdamW settings, response caps, temperature annealing and adaptive bounds follow Appendix A and Table 5. Checkpoints are written at every 500 global samples and on the last step. Pass `--resume` with the original command to continue from `last.pt`.

| Experiment | Training settings |
| --- | --- |
| Vision-only / fusion / adaptive, Tables 1 and 3 | `--variant vis`, `fusion`, or `adaptive` in Stage I. Use `--ratio 0.25`. |
| Budget sweep, Tables 2 and 6 | Train separate runs with `--ratio 0.25`, `0.15`, or `0.05`. The corresponding Adaptive hard bounds are 10–50%, 5–30%, and 1–15%. |
| Objective ablations, Tables 2 and 7 | Pass the same `--objective opd`, `offline-kd`, or `sft` to both stages. Evaluate Stage I and both stages separately. |
| Joint versus sequential, Table 2 | Add `--joint` to the Stage I command. That run exports both `selector.pt` and `lora/`. |
| Backbone scaling, Table 3 | Set `--model` in all commands to `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`, or `OpenGVLab/InternVL3_5-4B-HF`. InternVL uses the HF processor's native dynamic tiling. |
| CDPruner and fixed-pruner OPD | Run inference with `--cdpruner-ratio 0.25`. For the adaptation control, run Stage II with `--cdpruner-ratio 0.25 --cdpruner-min 32` in place of `--selector`. Use the same pruning arguments for inference. |

For a short hardware check, append `--limit 4 --max-new-tokens 4` to both training commands and use fresh output directories. Full experiments require sufficient GPU VRAM for the selected backbone and its replay activations.

## Evaluate

Use the [upstream benchmark preparation guide](https://github.com/Yrxxxxxxxx1007/LT-OPD/blob/bfaafbaca89cfeb64dea8dd56d31d2faf7b0a6a0/src/evaluation/README.md) to prepare the benchmark datasets, their `datasets.json` manifest, and scorer source files. The OPSA adapter runs the same decoder and pixel bounds for all variants and writes records for the pinned upstream scoring functions. Multi-image questions use independent image budgets. To distribute inference across GPUs, use separate processes with `--rank` and `--world-size`, each with the appropriate `CUDA_VISIBLE_DEVICES`.

```bash
opsa benchmark --model "$MODEL" --upstream data/lt-opd \
  --data-config data/benchmarks/datasets.json --output "$RUN/full"

opsa benchmark --model "$MODEL" --upstream data/lt-opd \
  --data-config data/benchmarks/datasets.json --output "$RUN/compressed" \
  --selector "$RUN/stage1/selector.pt" --lora "$RUN/stage2/lora"

for split in full compressed; do
  for task in gqa mmbench_circular mme mmmu pope hrbench4k vstar textvqa ocrbench; do
    opsa score --upstream data/lt-opd --dataset "$task" \
      --predictions "$RUN/$split/$task" --sources data/scorers \
      --output "$RUN/$split-scores/$task.json"
  done
done

opsa retention --full "$RUN/full-scores" --compressed "$RUN/compressed-scores"
```

Omit `--lora` to evaluate the selector-only checkpoint. Retention is the unweighted average of the nine score ratios. For the paper's metrics, POPE averages accuracy across its three categories and MME adds Perception and Cognition scores.

For custom prompts, `opsa predict` accepts the JSONL manifest and writes predictions with original and retained visual-token counts. For a Figure 1-style analysis, use a fixed manifest of OCRBench rows with reference answers and run `opsa diagnose` with each pruning/adaptation setting. This reports JSD on the reference and greedy student prefixes. Supply the same rows to every run.

```bash
opsa profile --model Qwen/Qwen3-VL-8B-Instruct --data data/profile.jsonl \
  --output runs/8b-profile.json --selector runs/qwen8b-vis-25/stage1/selector.pt \
  --lora runs/qwen8b-vis-25/stage2/lora
```

Profiling uses batch size one, forces exactly 32 decode tokens, and uses CUDA synchronization for TTFT and total latency. It includes vision encoding, selection, prefill, and cached decoding. The CPU preprocessing and host-to-device transfer precede the timer. Use separate manifests for native- and high-resolution inputs and run the full-token control on the same inputs. Peak GPU memory is `max_memory_allocated`.

## Reproduction scope

- The paper specifies the selector width and objective but leaves some implementation choices open. This code uses a 256-wide GELU MLP for the adaptive threshold and residual denoiser, uses the public training order, and uses the pinned upstream evaluation prompt templates and token caps. The joint control uses hard student rollouts and the Stage I surrogate for a single joint pass.
- CDPruner here is a conditional-DPP port using cosine relevance in Qwen's embedding space. It supports a fixed budget and minimum token count. The paper's LT-OPD port-specific `r=8` setting and the original seven other external baseline ports are unavailable in this repository. Their Table 1 rows and the FastV profiling row require the original or independently validated ports.
- The exact Figure 1 and Table 4 sample lists, paper-era checkpoint commits, and trained OPSA weights were unavailable. This repository provides the experiment drivers and CPU regression checks. Full 14K training, nine-benchmark scores, and A800 timings have not been measured here.
- LT-OPD data and external benchmark tools retain their respective attribution and terms. This repository contains no model weights, training images, generated benchmark scores, or submission PDF.
