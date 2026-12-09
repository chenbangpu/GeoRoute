# GeoRoute spatial instruction mixture

[Download the sample manifest](./split-membership.jsonl.gz). Each JSON line identifies one example in the final training or validation split. The manifest preserves input-list order within each split. The training loader may shuffle examples.

| Source | Training | Validation | Upstream annotations and media |
|---|---:|---:|---|
| SPAR-7M subset | 232,314 | 1,706 | [234K annotations](https://huggingface.co/datasets/zd11024/VG-LLM-Data/blob/main/train/spar_234k.json) · [SPAR-7M](https://huggingface.co/datasets/jasonzhango/SPAR-7M) |
| LLaVA-Hound subset | 63,087 | 663 | [64K annotations](https://huggingface.co/datasets/zd11024/VG-LLM-Data/blob/main/train/llava_hound_64k.json) · [video data](https://huggingface.co/datasets/ShareGPTVideo/train_video_and_instruction) |
| VLM-3R subset | 332,670 | 2,428 | [GeoThinker subset annotations](https://huggingface.co/lihy285/GeoThinker/tree/main/train) · [VLM-3R data](https://huggingface.co/datasets/Journey9ni/VLM-3R-DATA) |
| MindCube subset | 9,977 | 23 | [10K annotations](https://huggingface.co/lihy285/GeoThinker/blob/main/train/mindcube_10k.json) · [MindCube](https://huggingface.co/datasets/MLL-Lab/MindCube) |
| VSI-590K | 583,575 | 7,003 | [VSI-590K](https://huggingface.co/datasets/nyu-visionx/VSI-590K) |
| OpenSpatial, ARKitScenes subset | 100,000 | 0 | [OpenSpatial](https://huggingface.co/datasets/jdopensource/JoyAI-Image-OpenSpatial) |
| **Total** | **1,321,623** | **11,823** | |

Use `(dataset, id)` as the unique sample key and `split` for membership. The manifest includes original source identifiers, filenames or row indices where the prepared records retain them. These fields vary by source. Download the annotations and media under their respective upstream terms. The manifest records sample selection and split assignment. It does not contain prompts, corrected annotation text or media.
