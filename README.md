# Tabular Foundation Models and Multimodal Tables with `lazy`

Materials for the two-day hands-on workshop hosted by the University of Arizona Theoretical Astrophysics Program (TAP), **15–16 December 2026** (Steward Observatory, Room 550, 11:00 to 12:30 MST).

**Instructor:** Joshua S. Speagle (David A. Dunlap Department of Astronomy & Astrophysics and Department of Statistical Sciences, University of Toronto)

**Package documentation:** [lazy-tfm.readthedocs.io](https://lazy-tfm.readthedocs.io) | [biprateep/lazy-tfm](https://github.com/biprateep/lazy-tfm)

## Notebooks

| Session | Status | Launch | Topics |
|---|---|---|---|
| **Day 1: Tabular Foundation Models, Uncertainty, and Interpretability** | Ready | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joshspeagle/tap-2026-lazy-workshop/blob/main/day1_tabular_foundation_models.ipynb) [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/joshspeagle/tap-2026-lazy-workshop/blob/main/day1_tabular_foundation_models.ipynb) | In-context inference (`chirp`), `predict_distribution()`, proper scoring rules, pinned `TabArena` / `OpenML-CTR23` splits, `lazy.Grid` log transforms, covariate-shift repair, and `lazy.interp` |
| **Day 2: Multimodal Tables, Embeddings, and Pretrained Encoders** | Coming next | `day2_multimodal_tables.ipynb` (in preparation) | Pretrained encoders, embedding geometry, `Tabularizer`, `AdaptiveReducer`, density pooling, `MulTaBench`, multimodal row cards, and astronomical cutout scaling |

## Running on Google Colab (Free T4 GPU)

1. Click the **Open in Colab** badge for the session above.
2. Select **Runtime -> Change runtime type -> T4 GPU** before running the first cell (a free 15 GB T4 fits all live exercises comfortably).
3. Run the top installation cell (`if "google.colab" in sys.modules: %pip install ...`), which installs `lazy-tfm` and the required backends automatically.

## Day 1 Schedule (90 Minutes)

| Time | Block | Focus |
|---|---|---|
| `0:00 to 0:08` | **0. Setup and Helpers** | T4 runtime switch, `lazy-tfm` install, hardware diagnostics, and estimator registry |
| `0:08 to 0:28` | **1. How TFMs Work** | Chirp gap puzzle, `predict_distribution()`, SCM pretraining, proper scores, extrapolation limit, and **Explore 1** |
| `0:28 to 0:46` | **2. `lazy` API and Grids** | Pinned `TabArena` / `CTR23` benchmarks, 5-model `tabarena_houses` pool, log-grid transforms *(Optional Skip A)*, and **Explore 2** |
| `0:46 to 1:05` | **3. Shift and Efficiency** | Sample-efficiency learning curve vs. GBT, covariate-shift diagnosis, 150-row in-context repair, and **Explore 3** |
| `1:05 to 1:27` | **4. Interpretability (`lazy.interp`)** | `houses` permutation, groups, and `buildup`; method guide; `concrete` LOCO, Shapley, IG, and `explain_context`; **Explore 4** *(Optional Skip B)* |
| `1:27 to 1:30` | **6. Recap and Bridge** | Takeaways, `lazy` quick reference, and preview of Day 2 (plus optional LSST DC1 photo-$z$ extension) |

## Authoring and Syncing Workflow

Each notebook is stored as paired Jupytext `py:percent` source (`.py`) and generated `.ipynb` so diffs stay clean and Colab badges launch the current `main` branch directly:

```bash
jupytext --to ipynb day1_tabular_foundation_models.py
```

If edits are made directly in Colab, save a copy back to GitHub and sync the `.py` source with:

```bash
jupytext --to py:percent day1_tabular_foundation_models.ipynb
```
