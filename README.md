# Artist Dependence in Deep Music Genre Classification

CS415 term project, Group 19, Sabancı University.
İpek Gezer, Deniz Barçatayın, Ömer Faruk Kocatmaz, Berkay Akyurt

Do genre classifiers learn the genre, or do they recognise the artist? We compare a CNN trained
from scratch with a frozen [MERT](https://huggingface.co/m-a-p/MERT-v1-95M) encoder and a small
adapter on [FMA-small](https://github.com/mdeff/fma), and we try to reduce the artist information
with a genre-conditional gradient reversal layer (GRL).

![Overview of the method](docs/report/figures/method.png)

## Main results

Test accuracy (%), three random and three artist-disjoint splits, three seeds:

| Model | Random split | Unseen artists | Gap [95% CI] |
|---|---|---|---|
| Log-mel + logistic regression | 48.4 | 43.3 | 5.1 [-0.2, 9.9] |
| CNN | 66.6 | 60.1 | 6.5 [1.0, 11.5] |
| MERT + adapter | 70.0 | 58.8 | 11.1 [5.9, 16.1] |

- **The drop comes from the artist.** On the same test tracks, removing the test artists from
  training costs the CNN 7.8 points and MERT 9.6 points, compared with removing a similar number of
  other tracks.
- **Conditional GRL reduces artist information on MERT.** At lambda = 3 the artist probe falls from
  47.9% to 34.7% and accuracy stays the same (-0.1 points, 95% CI [-1.7, 1.6]). Standard GRL loses
  9.9 points.
- **It does not improve accuracy on unseen artists.** On the CNN, every GRL setting lowered the
  accuracy (one split, one seed).

## Setup

```bash
git clone https://github.com/heli4n/CS415-TermProject.git
cd CS415-TermProject
pip install -r requirements.txt
python -m pytest -q
```

## Demo

Open [`notebooks/CS415_G19_demo.ipynb`](notebooks/CS415_G19_demo.ipynb) in Colab, give it a song and
it returns the probability of each of the eight genres. A CPU is enough. It needs the trained CNN
(`model.pt`), which is not in the repository. PART A of `CS415_G19_CNN_final.ipynb` creates it.

## Reproduce the numbers

The test predictions are in `results/`, so these commands need no audio and no GPU:

```bash
python scripts/final_tables.py --out /tmp/final_tables   # CNN and MERT accuracy, gaps, 95% CIs
python scripts/artist_removal_stats.py                   # artist-removal test
python scripts/mert_stats.py                             # GRL on MERT, all lambda values
python scripts/make_report_figures.py                    # figures of the report
```

The log-mel row of the table also needs the cached log-mel statistics (`--logmel logmel_stats.npz`).

## Run the experiments

Training runs on a Colab T4 GPU. The notebooks download FMA-small if it is missing.

| Notebook | What it does |
|---|---|
| `cache_fma_small.ipynb` | Log-mel cache for all tracks |
| `CS415_G19_CNN_final.ipynb` | CNN: PART A = baseline seeds, B = GRL, C = artist removal |
| `CS415_G19_MERT_layers.ipynb` | MERT features and the best layer for each split |
| `CS415_G19_demo.ipynb` | Demo |
| `CS415_G19_CNN_v2.ipynb`, `CS415_G19_MERT.ipynb` | Runs of the progress report |

With the MERT features (`mert_layers_sel.npz`), the adapter experiments run on a CPU:

```bash
python scripts/mert_cond_grl.py --features mert_layers_sel.npz --out runs/mert_grl
python scripts/mert_artist_removal.py --features mert_layers_sel.npz --out runs/artist_removal
python scripts/mert_adapter_ablation.py --features mert_layers_sel.npz --out runs/adapter_ablation
```

## Repository

| Path | Content |
|---|---|
| `src/models/` | CNN, gradient reversal layer, conditional artist head |
| `src/eval/` | Accuracy, macro-F1, GP@k, artist similarity margin, plots |
| `src/baselines/`, `src/data/`, `src/demo.py` | Baseline, audio settings, demo code |
| `scripts/` | Splits, features, experiments, tables and figures |
| `splits/` | Three random and three artist-disjoint splits (frozen) |
| `results/` | Metrics and test predictions behind the report |
| `docs/` | Data format and report figures |
| `audit_report.md` | Data audit: 7,994 usable tracks, 2,307 artists |
| `tests/` | Unit tests |

New files in `results/` are ignored by git, so add them with `git add -f`.
