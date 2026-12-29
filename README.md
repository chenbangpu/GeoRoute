# GeoRoute

**Geometry Routes Visual Semantics for Spatial Reasoning** · AAAI 2027<br>
Bangpu Chen, Xu Li, Tianyou Li, Qi Lei, Zhihao Mao

[v1.0.0](https://github.com/chenbangpu/GeoRoute/releases/tag/v1.0.0) · [Two-view demo](#two-view-demo) · [Project page](https://chenbangpu.github.io/GeoRoute/) · [Paper](https://chenbangpu.github.io/GeoRoute/GeoRoute.pdf) · [Model weights](https://huggingface.co/bangpu/GeoRoute-Qwen3-VL-2B) · [Predictions](results/branch/README.md) · [Citation](#citation)

GeoRoute uses VGGT point tracks to connect patches across views. Sparse Transport Blocks pass visual features along these links before each of the four Qwen3-VL mergers.

![VGGT tracks and feature matches from Qwen3 and GeoRoute across three views.](docs/figures/correspondences.png)

## Quickstart

### 1. Install

Linux · Python 3.12 · NVIDIA GPU with BF16 support · CUDA 12.6 example

```bash
git clone --branch v1.0.0 https://github.com/chenbangpu/GeoRoute.git
cd GeoRoute
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt pyarrow==18.1.0 opencv-python-headless==4.11.0.86
```

### 2. Set up VGGT and GeoRoute

```bash
mkdir -p assets work
git clone https://github.com/facebookresearch/vggt.git assets/vggt
git -C assets/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
hf download facebook/VGGT-1B model.pt --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 --local-dir assets/VGGT-1B
hf download bangpu/GeoRoute-Qwen3-VL-2B --revision 20780b948f04e2cc1639f17d6d195daa890f7666 --local-dir work/pretrained
```

## Two-view demo

Run this from the repository root after the two setup steps above. The demo uses [two photos](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce/examples/kitchen/images) included in the VGGT checkout. It builds one graph in memory, releases VGGT and then loads GeoRoute. No benchmark download or training is required.

```bash
python demo.py
```

Example from a single A100 with the released checkpoint

```json
{
  "images": ["assets/vggt/examples/kitchen/images/00.png", "assets/vggt/examples/kitchen/images/08.png"],
  "question": "Which view shows more of the rear of the yellow bulldozer, the first or the second?",
  "edges": 261,
  "response": "second"
}
```

For your own scene, supply two overlapping views in the order referenced by the question.

```bash
python demo.py --images left.jpg right.jpg --question "Which view shows more of the chair behind the table?"
```

`edges` counts directed cross-view patch connections. A zero count means that the answer used no cross-view transport. The model returns its raw response. Counts and wording can vary with hardware and software versions.

## Full VSI-Bench

```bash
python scripts/download_benchmark.py vsibench
python scripts/prepare_vsibench.py --dataset assets/vsibench --output work/vsi-data
python run.py cache --manifest work/vsi-data/manifest.jsonl
python run.py eval --manifest work/vsi-data/manifest.jsonl --checkpoint work/pretrained \
  --benchmark vsibench --output work/vsi-eval
```

The released model scores **69.43** on 5,130 questions across 288 scenes. Read `extracted.overall_score` in `work/vsi-eval/scores.json`. Each run writes `predictions.jsonl` and requires a fresh output directory.

### Benchmark downloads

Run `python scripts/download_benchmark.py <id>` to download any benchmark below to `assets/<id>/`. Click a dataset name to browse the source files or a GeoRoute score to inspect the predictions.

| Dataset | ID | Questions | Qwen3-VL-2B | GeoRoute-2B |
|---|---|---:|---:|---:|
| [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench/tree/main) | `vsibench` | 5,130 | 50.3 | [69.4](results/branch/vsibench.jsonl) |
| [ReVSI](https://huggingface.co/datasets/3dlg-hcvc/ReVSI/tree/main) | `revsi` | 6,158 | 43.9 | [48.5](results/branch/revsi.jsonl) |
| [VSTI-Bench](https://huggingface.co/datasets/Journey9ni/vstibench/tree/main) | `vsti` | 5,292 | 47.2 | [70.0](results/branch/vsti.jsonl) |
| [MMSI-Bench](https://huggingface.co/datasets/RunsenXu/MMSI-Bench/tree/main) | `mmsi` | 1,000 | 26.4 | [26.9](results/branch/mmsi.jsonl) |
| [MindCube-Tiny](https://huggingface.co/datasets/MLL-Lab/MindCube/tree/main) | `mindcube_tiny` | 1,050 | 34.6 | [70.3](results/branch/mindcube_tiny.jsonl) |
| [ViewSpatial-Bench](https://huggingface.co/datasets/lidingm/ViewSpatial-Bench/tree/main) | `viewspatial` | 5,712 | 35.5 | [41.1](results/branch/viewspatial.jsonl) |
| [SPAR-Bench](https://huggingface.co/datasets/jasonzhango/SPAR-Bench/tree/main) | `sparbench` | 7,211 | 32.0 | [66.5](results/branch/sparbench.jsonl) |

Question counts refer to the [evaluated splits](results/branch/README.md). The evaluator accepts `--benchmark vsibench` or `--benchmark revsi`. ReVSI requires a prepared JSONL manifest with 32 ordered views per question. [All results and ablations](https://chenbangpu.github.io/GeoRoute/#benchmarks).

## Reproduce training

![GeoRoute architecture showing the frozen tracker and sparse feature transport at four visual exits.](docs/figures/architecture.png)

1. Install the environment and VGGT from steps 1–2. Skip the GeoRoute checkpoint download. Start from the original Qwen weights.

   ```bash
   hf download Qwen/Qwen3-VL-2B-Instruct --local-dir assets/Qwen3-VL-2B-Instruct
   ```

2. Use the [split manifest and upstream links](data/README.md) to assemble `data/train.jsonl`. The manifest identifies 1,321,623 training examples and 11,823 validation examples across six sources. Obtain the media and annotation text separately. The split file contains sample identifiers and excludes corrected prompt text. Give each row a globally unique ID, 1–32 ordered RGB image paths, a question and an answer. Paths resolve from the working directory.

   ```json
   {"id":"room-01-q1","media":["frames/01.jpg","frames/02.jpg"],"question":"Which chair is closer to the window?","choices":{"A":"Red chair","B":"Blue chair"},"answer":"B"}
   ```

3. Cache the graphs, then tune the vision encoder, mergers, transport blocks and language model together.

   ```bash
   torchrun --standalone --nproc-per-node=4 run.py cache --manifest data/train.jsonl
   torchrun --standalone --nproc-per-node=4 run.py train --manifest data/train.jsonl --output work/sft
   ```

4. Evaluate `work/sft/final` with the [full benchmark commands](#full-vsi-bench). Replace `--checkpoint work/pretrained` with `--checkpoint work/sft/final` and choose a new output directory.

The default recipe uses one epoch, AdamW, a peak learning rate of 1e-5, 3% warmup and cosine decay. Four GPUs with a microbatch of 2 accumulate eight microbatches per optimizer step for an effective batch of 64. FSDP uses full sharding on one multi-GPU node and hybrid sharding across nodes. Multi-node runs need shared cache and output directories.

Checkpoints are saved every 100 optimizer steps. The latest two are retained. To resume with the same distributed layout, repeat the training command with `--resume`.

## Implementation

| Entry point | Responsibility |
|---|---|
| [demo.py](demo.py) | Two-view inference with a question and optional user images |
| [model.py](georoute/model.py) | Patch order, edge weights, sparse transport blocks and merger hooks |
| [inputs.py](georoute/inputs.py) | Shared pixel canvas, VGGT tracking and graph cache |
| [prepare_vsibench.py](scripts/prepare_vsibench.py) | Full benchmark manifest, ordered frames and answer prompts |
| [run.py](run.py) | Cache, full-parameter SFT and checkpoint evaluation |
| [scoring.py](georoute/scoring.py) | Answer extraction, benchmark grouping and macro-average |

## Citation

[Download the BibTeX entry](https://chenbangpu.github.io/GeoRoute/GeoRoute.bib)

```bibtex
@inproceedings{chen2027georoute,
  title     = {Geometry Routes Visual Semantics for Spatial Reasoning},
  author    = {Bangpu Chen and Xu Li and Tianyou Li and Qi Lei and Zhihao Mao},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  url       = {https://chenbangpu.github.io/GeoRoute/GeoRoute.pdf}
}
```

## License and acknowledgments

[Code license](LICENSE) · [Qwen backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [VGGT teacher](https://huggingface.co/facebook/VGGT-1B) · [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)
