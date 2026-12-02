# Heterophily: When Neighbors Mislead

This DKR course project compares a feature-only MLP, GCN, GAT, and a local
H2GCN-inspired variant on three five-class node classification benchmarks.
The question is whether message passing improves on node features alone, and
whether that advantage persists across benchmark conditions. Chameleon and
Squirrel use the original and the published filtered graphs. Actor uses two
split protocols on the same graph.

## Results

Test accuracy (%), mean ± sample standard deviation over ten splits.

| Dataset condition | MLP | GCN | GAT | Hop variant |
|---|---:|---:|---:|---:|
| Chameleon raw | 50.09 ± 1.93 | 62.46 ± 1.82 | 63.14 ± 3.20 | 60.48 ± 2.87 |
| Chameleon filtered | 37.57 ± 4.63 | 35.92 ± 6.66 | 38.75 ± 3.57 | 41.33 ± 3.53 |
| Squirrel raw | 33.29 ± 0.99 | 46.26 ± 2.20 | 43.16 ± 1.33 | 42.12 ± 1.63 |
| Squirrel filtered | 34.74 ± 1.48 | 34.68 ± 1.71 | 34.42 ± 1.56 | 37.89 ± 1.71 |
| Actor raw | 35.14 ± 0.90 | 29.78 ± 0.97 | 29.36 ± 1.06 | 35.70 ± 0.77 |
| Actor alternate splits | 35.77 ± 0.94 | 30.07 ± 0.65 | 29.64 ± 0.97 | 36.33 ± 0.83 |

- **Original Chameleon and Squirrel.** All three graph models beat MLP by
  8.84–13.05 percentage points. All six gains survive Holm correction.
- **Filtered Chameleon and Squirrel.** The only positive gain that survives
  correction is the local hop variant on Squirrel (+3.15 points, adjusted
  *p* = 0.0058).
- **Actor.** GCN and GAT trail MLP by 5.36–6.13 points across both split
  protocols. On the original splits, MLP also leads in macro-F1 (31.90%,
  compared with 29.52% for the hop variant and about 20–21% for GCN and GAT).
- **Branch ablations.** Removing the one-hop branch from the local variant
  costs 10.64 points on raw Chameleon and 5.76 on raw Squirrel. Removing the
  two-hop branch changes mean accuracy by at most 1.18 points across the four
  tested conditions. Dropping a branch also reduces the embedding width.

The feature audit found that 4.21–22.34% of test nodes, averaged by condition,
had a training node with the same feature vector. Many groups contained mixed
labels, so this measures exposure to repeated features. The published filtered
graphs differ in nodes, edges, class balance, and splits. The raw-to-filtered
performance changes therefore cannot isolate the effect of leakage.

## Model architecture

| Model | Architecture |
|---|---|
| MLP | Features only. A 64-unit linear layer, layer normalization, ReLU, and dropout feed a linear classifier. |
| GCN | Two PyG graph convolution layers with self-loops and symmetric degree normalization. The hidden layer has 64 channels and uses ReLU and dropout. |
| GAT | Eight attention heads with eight channels each produce a 64-channel hidden representation. ELU and dropout precede a single output attention head. |
| Hop variant | A 64-channel feature projection feeds two rounds of row-normalized propagation through separate one-hop and exact two-hop operators. The classifier receives a 576-channel concatenation of the projected features and neighbor representations. |

The hop variant's two-hop operator excludes self-connections and direct
neighbors. Each branch ablation leaves one operator active in both rounds,
giving a 256-channel classifier input. The code and stored runs identify this
local variant as `H2GCN`. Its propagation and concatenation scheme differ
from the [published H2GCN architecture](https://arxiv.org/abs/2006.11468).

All models expose `forward(x, edge_index)` for node-class logits and
`get_embeddings(x, edge_index)` for classifier inputs. The MLP accepts
`edge_index` for interface compatibility and uses only `x`.

## Evaluation

The experiment includes 240 primary runs (four models, six conditions, ten
splits) and 80 branch ablation runs. The models see the full graph and node
features and use only training labels for the loss. Training uses full-batch
cross-entropy, Adam (learning rate 0.01, weight decay 0.0005), and dropout 0.5.
Each split starts a fresh model with seed `42 + split_id`. Validation loss
selects the checkpoint, with patience 50 and a maximum of 1,000 epochs.

Accuracy on test nodes is the primary endpoint. Model differences from MLP are
paired on the same ten splits within each condition, with Holm correction
across 18 tests. Macro-F1 is a secondary descriptive endpoint.

## Repository layout

| Path | Role |
|---|---|
| [`data/`](data) | Downloads the pinned graphs, standardizes PyG tensors, and validates split masks. |
| [`models/`](models) and [`engine/`](engine) | Implement the classifiers, train each split, and store the selected checkpoints. |
| [`analysis/`](analysis) and [`viz/`](viz) | Compute homophily, feature overlap, paired statistics, and visualizations. |
| [`scripts/`](scripts) | Provides the pipeline entry points. `run_all.py` runs data preparation, graph and feature audits, training, ablations, and evaluation. |
| [`configs/full.json`](configs/full.json) | Defines the datasets, splits, model settings, and training hyperparameters. |

## Run from a fresh clone

Prerequisites are Git and 64-bit Python 3.12. Run in Windows PowerShell:

```powershell
git clone https://github.com/Haron-2/DKR_A2.git
Set-Location DKR_A2
py -3.12 -m venv .venv
$venvPython = ".\.venv\Scripts\python.exe"
& $venvPython -m pip install -r requirements.txt
```

For the full experiment, run this command from the same PowerShell session:

```powershell
& $venvPython -m scripts.run_all --threads 8
```

On Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` for the
installation and run commands.

The pipeline downloads the pinned datasets, audits feature overlap, trains
models and ablations, and writes analysis tables and figures. 

For a short end-to-end check on Chameleon raw, split 0, run:

```powershell
& $venvPython -m scripts.run_all --smoke --threads 4
```

## Tests

After installing the dependencies, run the suite from the repository root.

```powershell
& $venvPython -m pytest -q tests
```

The tests cover model shapes and gradients, exact one-hop and two-hop
neighborhoods, split masks, homophily and duplicate audits, checkpoint
selection, paired statistics, and figure generation. Most tests use small
synthetic graphs and records. The dataset checks use local files and skip
conditions that have not been prepared. To enable those checks on a fresh
checkout, run:

```powershell
& $venvPython -m scripts.prepare_data
& $venvPython -m pytest -q tests/test_datasets.py
```

## Artifacts and sources

- [Primary runs](results/results.json) and [ablation runs](results/ablation_results.json)
- [Accuracy summary](results/analysis/aggregate_accuracy.csv) and
  [macro-F1 summary](results/analysis/aggregate_macro_f1.csv)
- [Paired accuracy comparisons](results/analysis/paired_tests_accuracy.csv),
  [feature overlap audit](results/analysis/duplicate_audit.json), and
  [per-class summary](results/analysis/per_class_summary.csv)
- [Graph statistics](reports/dataset_summary.csv) and
  [dataset source revisions and checksums](reports/data_manifest.json)

Data sources are [Geom-GCN](https://github.com/graphdml-uiuc-jlu/geom-gcn/tree/f1fc0d14b3b019c562737240d06ec83b07d16a8f)
for the original benchmark and [Platonov et al.](https://github.com/yandex-research/heterophilous-graphs/tree/a431395582e929d88271309716bea4fe24ce6318/data)
for the released NPZ files. Actor's alternate splits use the legacy mode name
`actor/filtered` in the stored results.
