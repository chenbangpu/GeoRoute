# GeoRoute-2B branch-model predictions

These are the final branch-model results with normal geometric routing from Tables 1 and 2. Each JSONL file follows benchmark manifest order. Use the benchmark question ID to join a prediction to the corresponding dataset. Each record contains the question ID, task, decoded model response, and item score on a scale of 0 to 1. Numerical tasks can award fractional credit. The summary reports benchmark scores on a scale of 0 to 100.

| Benchmark | Questions | Score (%) | Aggregation |
|---|---:|---:|---|
| VSI-Bench | 5,130 | 69.4 | Eight task groups |
| ReVSI | 6,158 | 48.5 | Seven task groups |
| VSTI-Bench | 5,292 | 70.0 | Five task groups on the 312-scene, 32-frame evaluation subset |
| MMSI | 1,000 | 26.9 | Question accuracy |
| MindCube-Tiny | 1,050 | 70.3 | Question accuracy |
| ViewSpatial | 5,712 | 41.1 | Question accuracy |
| SPAR-Bench | 7,211 | 66.5 | Task macro-average |

For VSI-Bench and ReVSI, we score the extracted answer and average the question scores within each fine-grained task. We average related task variants within each benchmark group, then weight the groups equally. VSTI follows the same hierarchy, grouping the three camera-to-object relative-distance variants together and the three object-to-object relative-position variants together. SPAR weights each task equally. The six-benchmark average in Table 2 excludes VSI-Bench.

[Full-precision benchmark and task scores](summary.json)
