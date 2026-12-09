# GeoRoute

**Sparse cross-view feature routing for Qwen3-VL.** GeoRoute uses a frozen VGGT to connect patches that track the same point across images. At four visual readouts, two lightweight transport blocks gather Qwen features from corresponding patches before the DeepStack or final merger. The original vision states continue through the backbone. All Qwen and routing parameters are optimized on spatial question answering.

| Model | Benchmark | Input | Score |
|---|---|---|---:|
| GeoRoute · Qwen3-VL-2B | VSI-Bench, 5,130 questions | 32 ordered images, letterboxed to 448 × 448 | **69.431** |

The score is the task macro-average of the original final branch run under the independent-image evaluation protocol. The repository contains the method, its graph builder, a full-parameter SFT entry point and the VSI-Bench / ReVSI evaluators. [Final weights](https://huggingface.co/bangpu/GeoRoute-Qwen3-VL-2B) · [Interactive project page](https://chenbangpu.github.io/GeoRoute/)

[Training and validation sample manifest, counts and dataset links](data/README.md)

## Quickstart

### 1. Install and fetch the two starting models

Use Python 3.12, Linux and a BF16-capable CUDA GPU. Install the CUDA build of PyTorch 2.7.1 and torchvision 0.22.1 suitable for your driver, then run:

```bash
git clone https://github.com/chenbangpu/GeoRoute.git
cd GeoRoute
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p assets
git clone https://github.com/facebookresearch/vggt.git assets/vggt
git -C assets/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir assets/Qwen3-VL-2B-Instruct
hf download facebook/VGGT-1B model.pt --local-dir assets/VGGT-1B
```

Paths and graph settings live in [config.json](config.json). The Qwen download initializes SFT. The VGGT download supplies tracks. To evaluate trained GeoRoute weights, pass a final directory exported by the training command below.

### 2. Prepare frames and cache graphs

Supply one JSON object per line. A training example looks like this:

```json
{"id":"room-01-q1","media":["frames/01.jpg","frames/02.jpg"],"question":"Which chair is closer to the window?","choices":{"A":"Red chair","B":"Blue chair"},"answer":"B"}
```

Use 1–32 RGB images in temporal order and paths resolvable from the repository root. Training requires an answer. For benchmark rows, supply the official question, choices, instructions, ground truth and original `question_type`. For a full VSI comparison use the same 32 ordered frames per item and all 5,130 question IDs. The original spatial QA mixture and decoded benchmark media are separately supplied inputs.

```bash
python run.py cache --manifest data/train.jsonl
python run.py cache --manifest data/vsi.jsonl
```

On multiple GPUs, replace `python` with `torchrun --standalone --nproc-per-node=4` for cache construction. Each ordered media group is built once and reused across questions. Cache lookup includes absolute frame paths, file metadata, teacher identity and graph settings. Rebuild after relocating inputs. The default cache writer reserves 100 GiB of free disk; set `graph.cache_min_free_bytes` and `graph.cache_max_bytes` for your storage.

### 3. Fine-tune

```bash
torchrun --standalone --nproc-per-node=4 run.py train \
  --manifest data/train.jsonl --output work/sft
```

One epoch, effective batch 64, microbatch 2 per GPU, sample-mean completion loss, AdamW, learning rate 1e-5, cosine decay and 3% warmup. With four ranks the default accumulates eight microbatches. The launcher selects full sharding on one multi-GPU node and hybrid sharding across nodes. Multi-node runs need a shared cache and output directory. To resume with the same configuration and rank layout, repeat the command with `--resume`. Periodic checkpoints retain optimizer state. The final inference export, including the processor, is written to `work/sft/final`.

### 4. Evaluate

```bash
python run.py eval --checkpoint work/sft/final --benchmark vsibench \
  --manifest data/vsi.jsonl --output work/vsi
```

To evaluate the published checkpoint, run `hf download bangpu/GeoRoute-Qwen3-VL-2B --local-dir work/pretrained` and use `--checkpoint work/pretrained`.

For ReVSI, cache its manifest and set `--benchmark revsi`. Each evaluation writes raw responses, parsed answers and per-question scores to `predictions.jsonl`, and aggregate scores to `scores.json`. The strict column scores raw output strings; the extracted column scores the parsed answers. Use a fresh output directory for each run.

## Implementation

| File | Responsibility |
|---|---|
| [model.py](georoute/model.py) | Patch order, weighted directed edges, transport blocks and four pre-merger hooks |
| [inputs.py](georoute/inputs.py) | Shared pixel canvas, VGGT tracking and reusable geometry cache |
| [run.py](run.py) | Cache construction, full-parameter training and checkpoint evaluation |
| [scoring.py](georoute/scoring.py) | VSI and ReVSI answer scoring and aggregation |

Code is distributed under the [MIT license](LICENSE). Weights and datasets retain their upstream terms. [Qwen backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [VGGT teacher](https://huggingface.co/facebook/VGGT-1B) · [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)
