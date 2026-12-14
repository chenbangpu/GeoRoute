# GeoRoute

**Geometry Routes Visual Semantics for Spatial Reasoning** · AAAI 2027<br>
Bangpu Chen, Xu Li, Tianyou Li, Qi Lei, Zhihao Mao

[Project page](https://chenbangpu.github.io/GeoRoute/) · [Paper](https://chenbangpu.github.io/GeoRoute/GeoRoute.pdf) · [Model weights](https://huggingface.co/bangpu/GeoRoute-Qwen3-VL-2B) · [Predictions](results/branch/README.md) · [Citation](#citation)

GeoRoute connects visual patches that observe the same surface across views. A frozen VGGT builds a sparse graph from point tracks. Two Sparse Transport Blocks at each visual exit pass Qwen3-VL features along those connections before the three DeepStack mergers and the final visual merger. The main vision stream continues along its original path.

![The same source patches followed across three views with VGGT tracks, Qwen3 feature matches and GeoRoute feature matches.](docs/figures/correspondences.png)

| Model | VSI-Bench | ReVSI | VSTI | MMSI | MindCube | ViewSpatial | SPAR | Six-bench avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 50.3 | 43.9 | 47.2 | 26.4 | 34.6 | 35.5 | 32.0 | 36.6 |
| **GeoRoute-2B** | **69.4** | 48.5 | 70.0 | 26.9 | 70.3 | 41.1 | 66.5 | **53.9** |

The last column weights the six benchmarks from ReVSI through SPAR equally. See the [full comparison tables](https://chenbangpu.github.io/GeoRoute/#benchmarks) and [per-task scores](results/branch/summary.json).

## Quickstart

- **Check the released scores on CPU** with the first two commands below and the [score check](#check-the-released-score). No model or dataset download is needed.
- **Run one scene on GPU** with steps 1–3. This covers frame sampling, graph construction, inference, scoring and visualization.
- **Run the entire benchmark** with [Full VSI-Bench](#full-vsi-bench). To train a new model, see [Reproduce training](#reproduce-training).

### 1. Install

```bash
git clone https://github.com/chenbangpu/GeoRoute.git
cd GeoRoute
```

Run all commands from the repository root. For inference, use Linux, Python 3.12 and an NVIDIA GPU with BF16 support. This example uses the CUDA 12.6 build of PyTorch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt pyarrow==18.1.0 opencv-python-headless==4.11.0.86
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
```

### 2. Download the checkpoint and tracker

```bash
mkdir -p assets work
git clone https://github.com/facebookresearch/vggt.git assets/vggt
git -C assets/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
hf download facebook/VGGT-1B model.pt --local-dir assets/VGGT-1B
hf download bangpu/GeoRoute-Qwen3-VL-2B --local-dir work/pretrained
```

The released checkpoint includes the trained backbone, transport blocks and processor. Use `run.py eval` to load the routing modules. VGGT is used during graph construction. Keep its weights in place because the cache key includes the file path, size and modification time.

### 3. Run one scene

The example uses the ScanNet archive and both annotation files from the pinned [VSI-Bench release](https://huggingface.co/datasets/nyu-visionx/VSI-Bench/tree/bdcadb3fea447621a828a24911801faba3587c12). The scene filter limits decoding and inference. The download still includes the entire ScanNet archive. The graph writer reserves **100 GiB of free space** by default. To adjust this, set `graph.cache_min_free_bytes` in [config.json](config.json).

```bash
hf download nyu-visionx/VSI-Bench --repo-type dataset \
  --revision bdcadb3fea447621a828a24911801faba3587c12 \
  --include 'scannet.zip' 'test_debiased.parquet' 'test_pruned.parquet' --local-dir assets/vsi
python scripts/prepare_vsibench.py --dataset assets/vsi --output work/demo --scene scene0565_00
python run.py cache --manifest work/demo/manifest.jsonl
python run.py eval --manifest work/demo/manifest.jsonl --checkpoint work/pretrained \
  --benchmark vsibench --output work/demo-eval
python -m scripts.draw_graph --manifest work/demo/manifest.jsonl --id 5098 --output work/graph-5098.png
```

| Output | What to check |
|---|---|
| `work/demo/manifest.jsonl` | 11 questions sharing one ordered set of 32 RGB frames |
| `work/graphs/` | One reusable geometry graph for the scene |
| `work/demo-eval/predictions.jsonl` | One response, extracted answer and item score per question |
| `work/demo-eval/scores.json` | Scene-level diagnostic in `extracted.overall_score` |
| `work/graph-5098.png` | Up to 16 sampled VGGT edges between the pair of views with the most retained links |

Use a fresh evaluation output directory for every run. The evaluator protects existing predictions from being overwritten. The [three-view comparison](https://chenbangpu.github.io/GeoRoute/#visualization) additionally shows nearest-neighbor matches in Qwen3 and GeoRoute features.

## Full VSI-Bench

After steps 1–2, run the following commands. The download reuses files already in `assets/vsi`. Preparation samples up to 32 evenly spaced frames including both endpoints of each video. The evaluator passes them as ordered images.

```bash
hf download nyu-visionx/VSI-Bench --repo-type dataset \
  --revision bdcadb3fea447621a828a24911801faba3587c12 \
  --include '*.zip' 'test_debiased.parquet' 'test_pruned.parquet' --local-dir assets/vsi
python scripts/prepare_vsibench.py --dataset assets/vsi --output work/vsi-data
python run.py cache --manifest work/vsi-data/manifest.jsonl
python run.py eval --manifest work/vsi-data/manifest.jsonl --checkpoint work/pretrained \
  --benchmark vsibench --output work/vsi-eval
python -c 'import json; s=json.load(open("work/vsi-eval/scores.json")); print(s["count"], s["extracted"]["overall_score"])'
```

The released run covers **5,130 questions across 288 scenes** and scores **69.431**. To build graphs on four GPUs, replace the cache command with `torchrun --standalone --nproc-per-node=4 run.py cache --manifest work/vsi-data/manifest.jsonl`. Run evaluation in one process.

### Check the released score

The following Python 3 snippet uses the item scores shipped with the repository. It averages the three relative-direction difficulty levels first, then weights the eight tasks equally.

```bash
python3 - <<'PY'
import json
from collections import defaultdict
from statistics import mean

groups = defaultdict(list)
with open("results/branch/vsibench.jsonl") as predictions:
    for row in map(json.loads, predictions):
        groups[row["task"]].append(row["score"])
tasks = {task: mean(values) for task, values in groups.items()}
tasks["object_rel_direction"] = mean(
    tasks.pop("object_rel_direction_" + level) for level in ("easy", "medium", "hard")
)
print(f"{sum(map(len, groups.values()))} questions, {len(tasks)} tasks, {100 * mean(tasks.values()):.3f}")
PY
```

Expected output: `5130 questions, 8 tasks, 69.431`. This checks aggregation using stored scores. The GPU workflow generates fresh responses.

For **ReVSI**, supply a JSONL manifest with `id`, `media` (32 ordered views), `question`, `instruction`, `choices`, `ground_truth` and `question_type`. Cache it and run `eval` with `--benchmark revsi` and a new output directory. The [prediction archive](results/branch/README.md) covers all seven benchmarks. The evaluation CLI supports VSI-Bench and ReVSI.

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
  author    = {Chen, Bangpu and Li, Xu and Li, Tianyou and Lei, Qi and Mao, Zhihao},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  url       = {https://chenbangpu.github.io/GeoRoute/GeoRoute.pdf}
}
```

## License and acknowledgments

[Code license](LICENSE) · [Qwen backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [VGGT teacher](https://huggingface.co/facebook/VGGT-1B) · [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench)
