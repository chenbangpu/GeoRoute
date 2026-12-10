# GeoRoute
### Geometry Routes Visual Semantics for Spatial Reasoning · AAAI 2027

Bangpu Chen, Xu Li, Tianyou Li, Qi Lei, Zhihao Mao

[Paper (PDF)](https://chenbangpu.github.io/GeoRoute/GeoRoute.pdf) · [Project page](https://chenbangpu.github.io/GeoRoute/) · [Model weights](https://huggingface.co/bangpu/GeoRoute-Qwen3-VL-2B) · [Training splits](data/README.md) · [Predictions](results/branch/README.md)

![GeoRoute architecture: VGGT supplies the graph and Qwen visual features carry the messages at four mergers.](docs/figures/architecture.png)

GeoRoute uses cross-view point tracks to decide which visual patches can exchange evidence. A frozen VGGT builds a directed graph. At each Qwen3-VL visual readout, two independently learned Sparse Transport Blocks aggregate native visual features along its edges. Three DeepStack mergers and the final visual merger receive the updates. The main vision stream continues to the next layer on its original path.

| Model | VSI-Bench | ReVSI | VSTI | MMSI | MindCube | ViewSpatial | SPAR | Six-benchmark avg.¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GeoRoute-2B | **69.4** | 48.5 | 70.0 | 26.9 | 70.3 | 41.1 | 66.5 | **53.9** |

¹ Equal weight across the six columns from ReVSI through SPAR. The released run scores 69.431 on the full 5,130-question VSI-Bench. [All comparison rows, ablations and examples](https://chenbangpu.github.io/GeoRoute/#benchmarks).

## Quickstart

The following commands reproduce the **evaluation pipeline for the released checkpoint**. Run them from the cloned repository on Linux with Python 3.12, an NVIDIA GPU with BF16 support and enough disk for the three benchmark archives, decoded frames and cached graphs.

### 1. Install the environment

```bash
git clone https://github.com/chenbangpu/GeoRoute.git
cd GeoRoute
python3.12 -m venv .venv
source .venv/bin/activate
# CUDA 12.6 example; choose the PyTorch 2.7.1 wheel compatible with your driver.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt pyarrow==18.1.0 opencv-python-headless==4.11.0.86
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

### 2. Fetch the checkpoint and geometry teacher

```bash
mkdir -p assets
git clone https://github.com/facebookresearch/vggt.git assets/vggt
git -C assets/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
hf download facebook/VGGT-1B model.pt --local-dir assets/VGGT-1B
hf download bangpu/GeoRoute-Qwen3-VL-2B --local-dir work/pretrained
```

The released checkpoint includes the trained Qwen parameters, routing blocks and processor. VGGT supplies the graph. Keep its path stable between caching and evaluation.

### 3. Download VSI-Bench and prepare frames

```bash
hf download nyu-visionx/VSI-Bench --repo-type dataset \
  --revision bdcadb3fea447621a828a24911801faba3587c12 \
  --include '*.zip' 'test_debiased.parquet' 'test_pruned.parquet' --local-dir assets/vsi
python scripts/prepare_vsibench.py --dataset assets/vsi --output work/vsi-data
```

The script joins both annotation files, samples up to 32 evenly spaced frames including the endpoints of each video, and writes PNG frames and `work/vsi-data/manifest.jsonl`. Expect **5,130 questions across 288 scenes**. For a first run, append `--scene scene0565_00` and use a separate output directory throughout. A single-scene score is a pipeline check.

### 4. Build the graphs, evaluate and check the score

```bash
python run.py cache --manifest work/vsi-data/manifest.jsonl
python run.py eval --checkpoint work/pretrained --benchmark vsibench \
  --manifest work/vsi-data/manifest.jsonl --output work/vsi-eval
python -c 'import json; s=json.load(open("work/vsi-eval/scores.json")); print(s["count"], s["extracted"]["overall_score"])'
```

Compare the **extracted** task macro-average against 69.431 and inspect `predictions.jsonl` by question ID. Use a fresh evaluation output directory. Graphs are cached per ordered frame set and reused across its questions. To distribute the cache stage across four GPUs, replace `python run.py cache` with `torchrun --standalone --nproc-per-node=4 run.py cache`. Evaluation above is single-process. The cache writer reserves 100 GiB of free space by default; size limits are configurable in [config.json](config.json).

To inspect what the tracker supplied, render a sample of cached edges on the actual letterboxed images. Run this module from the repository root after cache construction:

```bash
python -m scripts.draw_graph --manifest work/vsi-data/manifest.jsonl --id 5098 --output work/graph-5098.png
```

The tool selects the directed view pair with the most retained edges and samples up to 16 links with a fixed seed. Figure 3 in the paper also compares Qwen and GeoRoute feature matches across three views; [see the figure](https://chenbangpu.github.io/GeoRoute/#visualization).

For ReVSI, prepare the prescribed 32 views in order with the official question, instruction, choices, `ground_truth` and `question_type`. Run the same cache and eval commands with that manifest and `--benchmark revsi`. The released ReVSI evaluation covers 6,158 questions.

## Reproduce training

1. Complete the environment and VGGT setup above. Fetch the Qwen initialization for full-parameter SFT:

   ```bash
   hf download Qwen/Qwen3-VL-2B-Instruct --local-dir assets/Qwen3-VL-2B-Instruct
   ```

2. Use the [six-source split manifest and upstream links](data/README.md) to assemble `data/train.jsonl` from source annotations and media. It identifies **1,321,623 training examples** and **11,823 validation examples**. The public manifest provides membership; source media and corrected training text must be supplied separately. Each training row requires a unique ID, ordered RGB image paths, a question and an answer. Example schema:

   ```json
   {"id":"room-01-q1","media":["frames/01.jpg","frames/02.jpg"],"question":"Which chair is closer to the window?","choices":{"A":"Red chair","B":"Blue chair"},"answer":"B"}
   ```

3. Cache the training graphs before starting SFT. Start all commands from the same repository directory so relative paths resolve consistently.

   ```bash
   torchrun --standalone --nproc-per-node=4 run.py cache --manifest data/train.jsonl
   torchrun --standalone --nproc-per-node=4 run.py train --manifest data/train.jsonl --output work/sft
   ```

4. Evaluate your final export by replacing `work/pretrained` with `work/sft/final` in step 4 of the quickstart.

The training recipe uses one epoch, effective batch 64, microbatch 2, AdamW, peak learning rate 1e-5, cosine decay and 3% warmup. Four GPUs accumulate eight microbatches per optimizer step. The launcher uses FSDP full sharding within a single multi-GPU node and hybrid sharding across nodes. Multi-node runs require shared cache and output directories. For same-layout resume, repeat the training command with `--resume`. The trainer checkpoints every 100 steps and retains the latest two.

## Implementation

| Entry point | Responsibility |
|---|---|
| [model.py](georoute/model.py) | Patch order, edge weights, sparse transport blocks and merger hooks |
| [inputs.py](georoute/inputs.py) | Shared pixel canvas, VGGT tracking and graph cache |
| [prepare_vsibench.py](scripts/prepare_vsibench.py) | Full benchmark manifest, ordered frames and answer prompts |
| [run.py](run.py) | Cache, full-parameter SFT and checkpoint evaluation |
| [scoring.py](georoute/scoring.py) | Answer extraction, benchmark grouping and macro-average |

[Code license](LICENSE) · [Qwen backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [VGGT teacher](https://huggingface.co/facebook/VGGT-1B) · [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)
