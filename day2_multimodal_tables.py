# ---
# jupyter:
#   accelerator: GPU
#   colab:
#     gpuType: T4
#     provenance: []
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: accelerator,colab
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Day 2: Multimodal Tables, Embeddings, and Pretrained Encoders with `lazy`
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joshspeagle/tap-2026-lazy-workshop/blob/main/day2_multimodal_tables.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/joshspeagle/tap-2026-lazy-workshop/blob/main/day2_multimodal_tables.ipynb)
#
# **University of Arizona TAP Workshop (Day 2 of 2), 16 December 2026 (90 minutes)**
#
# > **TL;DR:** Fold image cutouts, text fields, and light curves straight into
# > `lazy` without fine-tuning a multimodal transformer: extract frozen
# > embeddings, balance each source in `lazy.Tabularizer`, adapt projections
# > with `AdaptiveReducer`, weight ensembles cleanly, and attribute back to
# > raw pixels and word tokens.
#
# Day 1 stayed inside tidy numeric and categorical tables, whereas real data
# catalogs mix images, text blurbs, and time series beside numbers. Today we
# embed non-tabular columns once with frozen **encoders**, fuse those vectors
# cleanly inside `lazy.Tabularizer`, inspect where `AdaptiveReducer` and
# weighted pooling improve predictions, trace attributions back to pixels and
# tokens, and see where astronomical flux dynamic range breaks natural image
# backbones.
#
# %% [markdown]
# ## Workshop Roadmap (90 Minutes)
#
# | Block | Time | Core Focus | Key Artifact |
# |---|---|---|---|
# | **0. Setup and Helpers** | 0:00 to 0:08 | Colab T4 switch, install, guards, and shared display helpers | Hardware check and plotting helpers |
# | **1. Exploring MulTaBench** | 0:08 to 0:16 | 40-table suite, Letterboxd (`poster` + 3 texts + table), missingness, `plot_rows` | **Fig 1A, Fig 1B** (`N=3,000` context) |
# | **2. Embedding Geometry** | 0:16 to 0:34 | `lazy.encoders`, disk cache, $1/\sqrt{d}$ cosine shell, PCA scree + t-SNE, 25-NN probe, **Explore 1** | **Fig 2A to 2E** (DINOv2 vs CLIP/SigLIP2) |
# | **3. `Tabularizer` & Baselines** | 0:34 to 0:46 | Equal-variance PCA fusion, single-modality and classical ablations, **Explore 2** | **Table 1, Fig 3A, Fig 3B** |
# | **4. Design Choices** | 0:46 to 1:06 | `n_columns` sweep, episodic `AdaptiveReducer`, pooling intuition + `1:2` ensembles, `bag_size` *(Skip A)* | **Table 2, Fig 4A to 4F** |
# | **5. Multimodal `lazy.interp`** | 1:06 to 1:20 | `groups_by(by="modality")`, end-to-end `plot_row` pixels & tokens, `plot_neighbors` | **Fig 5A to 5C** |
# | **6. Full Split & Astronomy** | 1:20 to 1:28 | Full `8,376` context run, galaxy flux `stretch` pitfalls + Zoobot, `plasticc_ddf`, **Explore 3** *(Skip B)* | **Table 3, Fig 6A to 6D** |
# | **7. Wrapping Up** | 1:28 to 1:30 | Practical checklist and multimodal `lazy` quick reference | Checklist and cheat sheet |
#
# Cells labeled **Explore** are short 5-minute detours: make a quick guess before
# hitting run, edit the uppercase `EX_*` settings, and compare outputs.

# %% [markdown]
# ## 0. Setup, Hardware Check, and Helpers
#
# Switch your Google Colab runtime to a T4 GPU (*Runtime -> Change runtime type -> T4 GPU*)
# before starting. Its 15 GB of VRAM fits every cell comfortably, while on-disk
# encoder caching keeps repeated ablations fast once the first run downloads
# `'scikit-learn<1.10'` (pinned for `tabpfn 10.3.0`) and the backbone weights
# (~88 MB for DINOv2-small, ~134 MB for E5-small, ~599 MB for CLIP in Explore 1,
# and ~60 MB for Zoobot).
#
# > **Side note:** If Colab prompts you to restart after `%pip` installs
# > `scikit-learn<1.10`, or if you re-run the install cell after hitting a setup
# > error, click *Runtime -> Restart session* and start back from the **Imports**
# > cell so `SCIPY_ARRAY_API=1` is set before `scipy` or `sklearn` loads.

# %% Install lazy-tfm with backends, encoders, and MulTaBench on Colab
import os
import sys

# Required by TabPFN + scikit-learn before scipy or sklearn is imported.
os.environ["SCIPY_ARRAY_API"] = "1"

if "google.colab" in sys.modules:
    # Jupytext uncomments %pip automatically when converting to .ipynb.
    # %pip install -q 'scikit-learn<1.10' 'lazy-tfm[tabpfn,encoders,multabench] @ git+https://github.com/biprateep/lazy-tfm'
    pass

# %% Imports, seed, and hardware diagnostics
import os
import sys

# Preserve Array API mode across Colab restarts before scipy/sklearn load.
if "scipy" in sys.modules and os.environ.get("SCIPY_ARRAY_API") != "1":
    print(
        "WARNING: scipy was already imported without SCIPY_ARRAY_API=1. "
        "Select Runtime -> Restart session and re-run from this cell."
    )
os.environ["SCIPY_ARRAY_API"] = "1"

from collections.abc import Mapping, Sequence
import gc
import time

try:
    from IPython import display as ipython_display
except ImportError:  # Running as a plain terminal script without IPython.
    ipython_display = None

# Core lazy modules alongside sklearn manifold/k-NN helpers and PIL.
import lazy
from lazy import datasets
from lazy import encoders
from lazy import interp
from lazy import metrics
from lazy import plotting
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image
import sklearn
from sklearn import decomposition
from sklearn import manifold
from sklearn import model_selection
from sklearn import neighbors
import tabpfn
from tabpfn import utils as tabpfn_utils  # Needed by lazy TabPFN device lookup.
import torch

# Fix deterministic RNG state and configure Okabe-Ito colorblind-safe plots.
SEED = 42  # Shared deterministic seed across splits, models, and draws.
rng = np.random.default_rng(SEED)

OKABE_ITO = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
]
plotting.use_style(palette=OKABE_ITO)
plt.rcParams["figure.dpi"] = 110

# Check GPU availability, installed versions, and registered image encoders.
device_name = (
    f"{torch.cuda.get_device_name(0)} "
    f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)"
    if torch.cuda.is_available()
    else "CPU (switch Colab runtime to T4 GPU if available)"
)
print(
    f"lazy {lazy.__version__} | sklearn {sklearn.__version__} | "
    f"tabpfn {tabpfn.__version__} | device: {device_name}"
)
print(
    "TabPFN infer_devices bound:",
    hasattr(tabpfn_utils, "infer_devices"),
    "| Registered encoders (image):",
    ", ".join(encoders.list_encoders("image")),
)

# %% [markdown]
# All display, `score_distribution`, CUDA cleanup (`release_models`), and figure
# functions stay tucked inside the next cell using Day 1's scoring rules
# (`cde_loss` lower is better). Colab hides it behind a form toggle; click
# *Show code* whenever you want to inspect the plotting helpers.

# %% Workshop display, scoring, and plotting helpers cellView="form"
#@title Workshop display, scoring, and plotting helpers
def rmse(y_pred: npt.ArrayLike, y_true: npt.ArrayLike) -> float:
    """Computes root-mean-square error in target units.

    Args:
        y_pred: Point predictions, shape (n_samples,).
        y_true: Ground-truth targets, shape (n_samples,).

    Returns:
        Scalar RMSE in the units of ``y_true``.
    """
    pred = np.asarray(y_pred, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.float64)
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def empirical_coverage(
    y_true: npt.ArrayLike,
    lower: npt.ArrayLike,
    upper: npt.ArrayLike,
) -> float:
    """Computes the fraction of targets inside predictive intervals.

    Args:
        y_true: Ground-truth targets, shape (n_samples,).
        lower: Lower interval bounds, shape (n_samples,).
        upper: Upper interval bounds, shape (n_samples,).

    Returns:
        Empirical containment fraction in [0.0, 1.0].
    """
    truth = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return float(np.mean((lo <= truth) & (truth <= hi)))


def show_table(frame: pd.DataFrame | pd.Series, decimals: int = 4) -> None:
    """Displays a rounded table cleanly in Colab or terminal output.

    Args:
        frame: Table or Series to print (arbitrary shape).
        decimals: Number of decimal places to round floats to.
    """
    rounded = frame.round(decimals)
    if ipython_display is not None:
        ipython_display.display(rounded)
    else:
        print(rounded.to_string())


def estimator_grid(estimator: object) -> lazy.Grid:
    """Returns the output Grid for either a LazyModel or a LazyPipeline.

    Args:
        estimator: Fitted ``LazyModel``, ``LazyEnsembleModel``, or pipeline.

    Returns:
        Default evaluation ``lazy.Grid`` attached to the final estimator.
    """
    final = getattr(estimator, "_final_estimator", estimator)
    return final.grid_


def free_gpu_memory() -> None:
    """Clears lazy's in-process checkpoint cache and reclaims CUDA memory."""
    lazy.clear_model_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_models(
    namespace: dict[str, object],
    names: Sequence[str],
) -> None:
    """Drops named model bindings safely, then clears CUDA and lazy caches.

    Args:
        namespace: Calling scope mapping (such as ``globals()``).
        names: Variable names to remove without raising ``NameError``.
    """
    for name in names:
        namespace.pop(name, None)
    free_gpu_memory()


def score_distribution(
    dist: lazy.distributions.Distribution,
    grid: lazy.Grid,
    y_true: npt.ArrayLike,
    label: str,
    elapsed_s: float = 0.0,
    point: str = "median",
) -> tuple[dict[str, float | str], npt.NDArray[np.float64]]:
    """Extracts binned scores, intervals, and PIT in one pass.

    Args:
        dist: Predicted distribution from ``predict_distribution``.
        grid: Evaluation grid for proper scoring rules.
        y_true: Ground-truth targets, shape (n_samples,).
        label: Row label in the output summary table.
        elapsed_s: Wall-clock runtime in seconds to log.
        point: Point estimate name passed to ``metrics.summarize``.

    Returns:
        Tuple ``(summary_row, pit_values)``.
    """
    pdfs = dist.on_grid(grid)
    point_pred = metrics.grid_point_estimate(grid, pdfs, point)
    lo68, hi68 = dist.interval(0.68).T
    lo95, hi95 = dist.interval(0.95).T
    pit_vals = np.asarray(dist.pit(y_true), dtype=np.float64)
    ev = metrics.summarize(y_true, grid, pdfs, point=point, label=label)
    row: dict[str, float | str] = {
        "model": label,
        "seconds": elapsed_s,
        "rmse": rmse(point_pred, y_true),
        "cde_loss": float(ev["cde_loss"].iloc[0]),
        "crps": float(ev["crps"].iloc[0]),
        "nll": float(ev["nll"].iloc[0]),
        "cov_68": empirical_coverage(y_true, lo68, hi68),
        "cov_95": empirical_coverage(y_true, lo95, hi95),
        "pit_ks": float(ev["pit_ks"].iloc[0]),
    }
    return row, pit_vals


def cosine_neighbors(
    embedding: npt.ArrayLike,
    query_row: int,
    k: int = 5,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Finds the k nearest neighbors by cosine similarity, excluding query.

    Args:
        embedding: Feature matrix, shape (n_items, n_dim).
        query_row: Zero-based row index of the query item.
        k: Number of neighbors to retrieve.

    Returns:
        Tuple ``(indices, similarities)``, each of shape ``(k,)``.
    """
    mat = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = np.divide(mat, np.maximum(norms, 1e-12))
    sims = unit @ unit[query_row]
    order = np.argsort(-sims)
    neighbors_idx = order[order != query_row][:k]
    return neighbors_idx, sims[neighbors_idx]


def show_posters(
    frame: pd.DataFrame,
    targets: npt.ArrayLike,
    rows: list[int],
    sims: npt.ArrayLike | None,
    title: str,
) -> None:
    """Displays film posters safely inside file context managers.

    Args:
        frame: Table holding ``poster`` file paths and ``name`` strings.
        targets: Star ratings aligned with ``frame``, shape (n_rows,).
        rows: Ordered integer positions to draw (query first).
        sims: Optional cosine similarities aligned with ``rows``.
        title: Figure title.
    """
    fig, axes = plt.subplots(
        1, len(rows), figsize=(10.5, 2.8), layout="constrained"
    )
    for idx, (ax, row_i) in enumerate(zip(axes, rows, strict=True)):
        with Image.open(frame["poster"].iloc[row_i]) as img:
            ax.imshow(img.copy())
        sim_txt = (
            "" if sims is None or idx == 0 else f"\ncos={float(sims[idx]):.2f}"
        )
        title_txt = (
            f"{str(frame['name'].iloc[row_i])[:16]}\n"
            f"{float(targets[row_i]):.2f}*{sim_txt}"
        )
        ax.set_title(title_txt, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.show()


def plot_calibration_trio(pit_by_model: Mapping[str, npt.ArrayLike]) -> None:
    """Plots PIT histogram, PIT Q-Q, and empirical vs nominal coverage."""
    fig, (ax_pit, ax_qq, ax_cov) = plt.subplots(
        1, 3, figsize=(11.0, 3.3), layout="constrained"
    )
    for name, pit_vals in pit_by_model.items():
        plotting.plot_pit(pit_vals, ax=ax_pit, label=name)
        plotting.plot_pit_qq(pit_vals, ax=ax_qq, label=name)
        plotting.plot_coverage(pit_vals, ax=ax_cov, label=name)
    ax_pit.set_title("PIT histogram")
    ax_qq.set_title("PIT Q-Q")
    ax_cov.set_title("Empirical vs. nominal coverage")
    for ax in (ax_pit, ax_qq, ax_cov):
        ax.legend(fontsize=8, frameon=False)
    plt.show()


def plot_missingness(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: Sequence[str],
) -> None:
    """Plots non-null completeness across modalities in train and test."""
    tr_pct = [100.0 * float(train_df[c].notna().mean()) for c in cols]
    te_pct = [100.0 * float(test_df[c].notna().mean()) for c in cols]
    y_pos = np.arange(len(cols))
    height = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    ax.barh(y_pos - height / 2, tr_pct, height, color="#0072B2", label="Train")
    ax.barh(y_pos + height / 2, te_pct, height, color="#D55E00", label="Test")
    ax.set_yticks(y_pos, cols)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("Non-null completeness (%)")
    ax.set_title("Modality completeness across Letterboxd split")
    ax.legend(fontsize=8, frameon=False)
    plt.show()


def plot_cosine_concentration(
    embedding: npt.NDArray[np.float64],
    max_rows: int = 500,
) -> None:
    """Plots empirical pairwise cosines against the 1/sqrt(d) Gaussian null."""
    n_sub = min(max_rows, len(embedding))
    sub = embedding[:n_sub]
    norms = np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)
    unit = sub / norms
    upper_cos = (unit @ unit.T)[np.triu_indices(n_sub, k=1)]
    sigma_iso = 1.0 / np.sqrt(embedding.shape[1])
    grid_cos = np.linspace(-0.35, 0.85, 250)
    theo_pdf = np.exp(-0.5 * (grid_cos / sigma_iso) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma_iso
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
    ax.hist(
        upper_cos, bins=50, density=True, color="#0072B2",
        alpha=0.65, label=f"DINOv2 pairs ({n_sub} films)",
    )
    ax.plot(
        grid_cos, theo_pdf, "k--", lw=1.4,
        label=f"Isotropic null N(0, {sigma_iso:.3f}^2)",
    )
    ax.set_xlabel("Pairwise cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title("Cosine similarity deviates strongly from isotropic shell")
    ax.legend(fontsize=8, frameon=False)
    plt.show()


def plot_embedding_manifold(
    cum_var: npt.NDArray[np.float64],
    pcs: npt.NDArray[np.float64],
    xy_tsne: npt.NDArray[np.float64],
    targets: npt.ArrayLike,
) -> None:
    """Plots cumulative PCA variance beside 2-D PCA and t-SNE maps."""
    fig, (ax_scree, ax_pca, ax_tsne) = plt.subplots(
        1, 3, figsize=(11.4, 3.5), layout="constrained"
    )
    n_pcs = np.arange(1, len(cum_var) + 1)
    ax_scree.plot(n_pcs, cum_var, color="#0072B2", lw=1.8)
    for k_mark in (k for k in (2, 30, 60, 120) if k <= len(cum_var)):
        val = float(cum_var[k_mark - 1])
        ax_scree.plot(k_mark, val, "o", color="#D55E00", ms=5)
        ax_scree.annotate(
            f"{k_mark}: {val:.0%}", (k_mark, val),
            textcoords="offset points", xytext=(4, -10), fontsize=8,
        )
    ax_scree.set_xlabel("Principal components")
    ax_scree.set_ylabel("Cumulative variance explained")
    ax_scree.set_title("DINOv2 scree curve")
    ax_pca.scatter(pcs[:, 0], pcs[:, 1], c=targets, s=6, alpha=0.75)
    ax_pca.set_xlabel("PC 1")
    ax_pca.set_ylabel("PC 2")
    ax_pca.set_title(f"Linear 2-D PCA ({cum_var[1]:.1%} var)")
    sc_tsne = ax_tsne.scatter(
        xy_tsne[:, 0], xy_tsne[:, 1], c=targets, s=6, alpha=0.75
    )
    ax_tsne.set_xlabel("t-SNE 1")
    ax_tsne.set_ylabel("t-SNE 2")
    ax_tsne.set_title("2-D t-SNE (from top PCs)")
    fig.colorbar(sc_tsne, ax=[ax_pca, ax_tsne], label="Rating (stars)")
    plt.show()


def plot_knn_signal(
    y_true_img: npt.ArrayLike,
    y_pred_img: npt.ArrayLike,
    img_r2: float,
    y_true_txt: npt.ArrayLike,
    y_pred_txt: npt.ArrayLike,
    txt_r2: float,
) -> None:
    """Plots cosine k-NN predicted vs true rating for poster and tagline."""
    fig, (ax_i, ax_t) = plt.subplots(
        1, 2, figsize=(9.2, 3.4), layout="constrained"
    )
    panels = [
        (ax_i, y_true_img, y_pred_img, img_r2, "#0072B2", "Poster DINOv2 k-NN"),
        (ax_t, y_true_txt, y_pred_txt, txt_r2, "#D55E00", "Tagline E5 k-NN"),
    ]
    for ax, yt, yp, r2_val, color, title in panels:
        ax.scatter(yt, yp, s=12, alpha=0.45, color=color)
        plotting.one_to_one(ax, 0.5, 5.0)
        ax.set_xlabel("True rating (stars)")
        ax.set_ylabel("25-NN mean rating (stars)")
        ax.set_title(f"{title} ($R^2={r2_val:.3f}$)")
    plt.show()


def plot_modality_ablation(ablation_df: pd.DataFrame, title: str) -> None:
    """Plots CRPS and RMSE horizontal bars across modality combinations."""
    fig, (ax_crps, ax_rmse) = plt.subplots(
        1, 2, figsize=(9.6, 3.2), layout="constrained"
    )
    y_pos = np.arange(len(ablation_df))
    colors = [
        "gray" if n == "table" else (
            "#D55E00" if "classical" in n else "#0072B2"
        )
        for n in ablation_df.index
    ]
    ax_crps.barh(y_pos, ablation_df["crps"], color=colors)
    ax_crps.set_yticks(y_pos, ablation_df.index)
    ax_crps.invert_yaxis()
    ax_crps.set_xlabel("CRPS (stars, lower is better)")
    ax_crps.set_title(title)

    ax_rmse.barh(y_pos, ablation_df["rmse"], color=colors)
    ax_rmse.set_yticks(y_pos, [""] * len(ablation_df))
    ax_rmse.invert_yaxis()
    ax_rmse.set_xlabel("RMSE (stars, lower is better)")
    ax_rmse.set_title("Point RMSE across modality arms")
    plt.show()


def plot_budget_sweep(budget_df: pd.DataFrame) -> None:
    """Plots CRPS and RMSE across Tabularizer n_columns budgets."""
    fig, (ax_sc, ax_tm) = plt.subplots(
        1, 2, figsize=(9.2, 3.2), layout="constrained"
    )
    cols = budget_df["n_columns"].to_numpy()
    ax_sc.plot(cols, budget_df["crps"], "o-", color="#0072B2", lw=1.8)
    ax_sc.set_xlabel("Tabularizer width (n_columns)")
    ax_sc.set_ylabel("CRPS (stars, lower is better)")
    ax_sc.set_title("Density error vs. column budget")

    ax_tm.plot(cols, budget_df["rmse"], "s--", color="#D55E00", lw=1.6)
    ax_tm.set_xlabel("Tabularizer width (n_columns)")
    ax_tm.set_ylabel("RMSE (stars, lower is better)")
    ax_tm.set_title("Point error vs. column budget")
    plt.show()


def plot_reducer_history(
    hist_df: pd.DataFrame,
    best_step: int,
    comp_df: pd.DataFrame,
) -> None:
    """Plots AdaptiveReducer training history beside PCA vs MLP bars."""
    train_col = next(c for c in hist_df.columns if c.startswith("train_"))
    obj = train_col.removeprefix("train_")
    val_col = f"validation_{obj}"
    fig, (ax_hist, ax_cmp) = plt.subplots(
        1, 2, figsize=(9.6, 3.3), layout="constrained"
    )
    ax_hist.plot(
        hist_df.index, hist_df[train_col], color="#0072B2", alpha=0.65,
        label=f"Train episode {obj.upper()}",
    )
    val_pts = hist_df[val_col].dropna()
    ax_hist.plot(
        val_pts.index, val_pts.to_numpy(), "o-", color="#D55E00", ms=4,
        label=f"Validation {obj.upper()}",
    )
    ax_hist.axvline(
        best_step, color="black", ls="--", lw=1.1,
        label=f"Best step={best_step}",
    )
    ax_hist.set_xlabel("Adam step (step 0 = PCA)")
    ax_hist.set_ylabel(obj.upper())
    ax_hist.set_title("Episodic AdaptiveReducer training history")
    ax_hist.legend(fontsize=8, frameon=False)

    y_pos = np.arange(len(comp_df))
    ax_cmp.barh(
        y_pos, comp_df["crps"], color=["gray", "#009E73"][: len(comp_df)]
    )
    ax_cmp.set_yticks(y_pos, comp_df.index)
    ax_cmp.invert_yaxis()
    ax_cmp.set_xlabel("Test CRPS (stars, lower is better)")
    ax_cmp.set_title("Held-out PCA-16 vs. AdaptiveReducer")
    plt.show()


def plot_ensemble_pdfs(
    grid: lazy.Grid,
    pdfs_by_name: Mapping[str, npt.NDArray[np.float64]],
    y_true: npt.ArrayLike,
    titles: Sequence[str],
    y_bounds: tuple[float, float] = (0.5, 5.0),
) -> None:
    """Plots zoomed rating densities across arms and pooling rules."""
    keep = (grid.centers >= y_bounds[0]) & (grid.centers <= y_bounds[1])
    c_win = grid.centers[keep]
    styles = [
        ("Classical", "gray", ":", 1.4),
        ("Pretrained", "#0072B2", "--", 1.5),
        ("Geometric pool (1:2)", "#D55E00", "-", 1.8),
        ("Linear pool (1:2)", "#009E73", "-", 1.6),
    ]
    n_films = len(titles)
    fig, axes = plt.subplots(
        1, n_films, figsize=(9.6, 3.4), layout="constrained"
    )
    truth = np.asarray(y_true, dtype=np.float64)
    for j, ax in enumerate(np.atleast_1d(axes)):
        for label, color, ls, lw in styles:
            ax.plot(
                c_win, pdfs_by_name[label][j, keep], color=color, ls=ls, lw=lw,
                label=label,
            )
        ax.axvline(
            truth[j], color="black", ls="--", lw=1.1,
            label=f"True={truth[j]:.2f}",
        )
        ax.set_xlim(*y_bounds)
        ax.set_xlabel("Rating (stars)")
        ax.set_ylabel("Density")
        ax.set_title(f"{str(titles[j])[:24]} ({truth[j]:.2f}*)")
        ax.legend(fontsize=7, frameon=False)
    plt.show()


def plot_bag_tradeoff(bag_df: pd.DataFrame) -> None:
    """Plots CRPS and fit+eval wall-clock time across bag_size values."""
    fig, (ax_c, ax_t) = plt.subplots(
        1, 2, figsize=(9.0, 3.1), layout="constrained"
    )
    x_pos = np.arange(len(bag_df))
    ax_c.bar(x_pos, bag_df["crps"], color="#0072B2", width=0.48)
    ax_c.set_xticks(x_pos, bag_df.index)
    ax_c.set_ylabel("CRPS (stars, lower is better)")
    ax_c.set_title("Context bagging preserves accuracy")

    ax_t.bar(x_pos, bag_df["seconds"], color="#D55E00", width=0.48)
    ax_t.set_xticks(x_pos, bag_df.index)
    ax_t.set_ylabel("Fit + predict time (s)")
    ax_t.set_title("Smaller bags accelerate attention")
    plt.show()


def plot_uncertain_films(
    frame: pd.DataFrame,
    targets: npt.ArrayLike,
    grid: lazy.Grid,
    pdfs: npt.NDArray[np.float64],
    lo68: npt.ArrayLike,
    hi68: npt.ArrayLike,
    y_bounds: tuple[float, float] = (0.5, 5.0),
) -> None:
    """Draws the 4 test films with widest 68% intervals and zoomed PDFs."""
    widths = np.asarray(hi68) - np.asarray(lo68)
    widest = np.argsort(widths)[-4:]
    keep = (grid.centers >= y_bounds[0]) & (grid.centers <= y_bounds[1])
    c_win = grid.centers[keep]
    fig, axes_w = plt.subplots(
        2, 4, figsize=(10.5, 5.0), layout="constrained",
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    for col_i, idx_w in enumerate(widest):
        with Image.open(frame["poster"].iloc[idx_w]) as img:
            axes_w[0, col_i].imshow(img.copy())
        film_title = str(frame["name"].iloc[idx_w])[:18]
        axes_w[0, col_i].set_title(
            f"{film_title}\n68% width={widths[idx_w]:.2f}",
            fontsize=8,
        )
        axes_w[0, col_i].axis("off")
        axes_w[1, col_i].plot(c_win, pdfs[idx_w, keep], color="#0072B2", lw=1.6)
        axes_w[1, col_i].axvline(
            targets[idx_w], color="black", ls="--", lw=1.1, label="True"
        )
        axes_w[1, col_i].set_xlim(*y_bounds)
        axes_w[1, col_i].set_xlabel("Rating (stars)")
    axes_w[1, 0].set_ylabel("$p(y \\mid x)$")
    axes_w[1, 0].legend(fontsize=8, frameon=False)
    plt.show()


def make_synthetic_galaxy_cutouts(
    n_galaxies: int,
    gen: np.random.Generator,
) -> tuple[list[npt.NDArray[np.float32]], npt.NDArray[np.float64]]:
    """Generates 64x64x3 float32 gri galaxy cutouts across 3 flux decades.

    Args:
        n_galaxies: Number of galaxy cutouts to generate.
        gen: Explicit NumPy random generator.

    Returns:
        Tuple ``(cutouts, peak_fluxes)`` where ``cutouts`` holds ``(64, 64, 3)``
        float32 arrays and ``peak_fluxes`` has shape ``(n_galaxies, 3)``.
    """
    yy, xx = np.mgrid[:64, :64]
    coords = np.stack([xx - 31.5, yy - 31.5], axis=0)
    cutouts: list[npt.NDArray[np.float32]] = []
    peaks = np.zeros((n_galaxies, 3), dtype=np.float64)
    for i in range(n_galaxies):
        log_flux = -1.2 + 2.8 * (i / max(n_galaxies - 1, 1))
        base_amp = float(10.0 ** log_flux)
        r_scale = float(gen.uniform(3.5, 9.5))
        q_axis = float(gen.uniform(0.45, 0.95))
        theta = float(gen.uniform(0.0, np.pi))
        c_th, s_th = np.cos(theta), np.sin(theta)
        u_rot = c_th * coords[0] + s_th * coords[1]
        v_rot = (-s_th * coords[0] + c_th * coords[1]) / q_axis
        profile = np.exp(-np.sqrt(u_rot**2 + v_rot**2) / r_scale)
        band_scale = np.array([0.75, 1.0, 1.35]) * base_amp
        bands = [
            band_scale[b] * profile + gen.normal(0.0, 0.01, (64, 64))
            for b in range(3)
        ]
        img = np.stack(bands, axis=-1).astype(np.float32)
        cutouts.append(img)
        peaks[i] = img.max(axis=(0, 1))
    return cutouts, peaks


def asinh_stretch(
    img: npt.NDArray[np.floating],
    low: npt.NDArray[np.floating],
    high: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Applies lazy.image.Pretrained's asinh(20x)/asinh(20) band stretch.

    Args:
        img: Single cutout array, shape (H, W, 3).
        low: Lower percentile bounds per band, shape (3,).
        high: Upper percentile bounds per band, shape (3,).

    Returns:
        Stretched RGB array in [0.0, 1.0], shape (H, W, 3).
    """
    denom = np.maximum(np.asarray(high) - np.asarray(low), 1e-12)
    x_norm = (np.asarray(img, dtype=np.float64) - np.asarray(low)) / denom
    return np.clip(np.arcsinh(20.0 * x_norm) / np.arcsinh(20.0), 0.0, 1.0)


def plot_galaxy_stretches(
    cutouts: Sequence[npt.NDArray[np.float32]],
    ctx_low: npt.NDArray[np.float64],
    ctx_high: npt.NDArray[np.float64],
) -> None:
    """Plots faint vs bright galaxies under log, item, and context stretches."""
    fig, axes_g = plt.subplots(2, 3, figsize=(9.2, 5.2), layout="constrained")
    demo_gals = [(1, "Faint galaxy"), (len(cutouts) - 2, "Bright galaxy")]
    for row_k, (gal_idx, gal_label) in enumerate(demo_gals):
        cut = cutouts[gal_idx]
        item_lo = np.percentile(cut, 1.0, axis=(0, 1))
        item_hi = np.percentile(cut, 99.0, axis=(0, 1))
        log_norm = (np.log10(np.maximum(cut, 1e-3)) + 2.0) / 4.0
        log_vis = np.clip(log_norm, 0.0, 1.0)
        axes_g[row_k, 0].imshow(log_vis)
        axes_g[row_k, 0].set_title(f"{gal_label}: log10 flux", fontsize=9)
        axes_g[row_k, 1].imshow(asinh_stretch(cut, item_lo, item_hi))
        axes_g[row_k, 1].set_title("stretch='item' (per-galaxy)", fontsize=9)
        axes_g[row_k, 2].imshow(asinh_stretch(cut, ctx_low, ctx_high))
        axes_g[row_k, 2].set_title("stretch='context' (core clips)", fontsize=9)
        for ax_p in axes_g[row_k]:
            ax_p.axis("off")
    plt.show()


def has_poster_size(
    path: object,
    target_size: tuple[int, int] = (230, 345),
) -> bool:
    """Checks whether a poster file exists and matches target dimensions.

    Args:
        path: Poster path entry (or ``NaN``/``None`` if missing).
        target_size: Expected ``(width, height)`` in pixels.

    Returns:
        ``True`` if the image exists and matches ``target_size``.
    """
    if pd.isna(path):
        return False
    with Image.open(str(path)) as img:
        return img.size == target_size


def run_multimodal_arm(
    columns: dict[str, str],
    x_ctx: pd.DataFrame,
    y_ctx_arr: npt.ArrayLike,
    x_qry: pd.DataFrame,
    y_qry_arr: npt.ArrayLike,
    modalities: Mapping[str, str],
    *,
    n_estimators: int = 4,
    seed: int = 42,
    **tabularizer_kwargs: object,
) -> dict[str, float | str]:
    """Fits a TabPFN pipeline on selected columns and scores queries once.

    Args:
        columns: Mapping ``column -> encoder`` passed to ``Tabularizer``.
            Empty dict drops item columns and fits plain ``LazyModel``.
        x_ctx: Context feature table.
        y_ctx_arr: Context targets, shape (n_ctx,).
        x_qry: Query feature table.
        y_qry_arr: Query targets, shape (n_qry,).
        modalities: Mapping of all registered multimodal column names.
        n_estimators: TabPFN ensemble size.
        seed: Random seed passed to ``Tabularizer`` and ``LazyModel``.
        **tabularizer_kwargs: Extra arguments forwarded to ``Tabularizer``.

    Returns:
        Summary dictionary matching ``score_distribution`` columns.
    """
    unused = [col for col in modalities if col not in columns]
    x_fit = x_ctx.drop(columns=unused).copy()
    x_new = x_qry.drop(columns=unused).copy()

    if columns:
        est = lazy.make_pipeline(
            lazy.Tabularizer(columns, random_state=seed, **tabularizer_kwargs),
            lazy.LazyModel(
                "tabpfn", n_estimators=n_estimators, random_state=seed
            ),
        )
    else:
        cat_cols = x_fit.select_dtypes(include=["object", "string"]).columns
        x_fit = x_fit.astype({c: "category" for c in cat_cols})
        x_new = x_new.astype({c: x_fit[c].dtype for c in cat_cols})
        est = lazy.LazyModel(
            "tabpfn", n_estimators=n_estimators, random_state=seed
        )

    t0 = time.perf_counter()
    est.fit(x_fit, y_ctx_arr)
    dist = est.predict_distribution(x_new)
    elapsed = time.perf_counter() - t0
    row, _ = score_distribution(
        dist, estimator_grid(est), y_qry_arr, "arm",
        elapsed_s=elapsed, point="median",
    )
    return row


def plot_full_split_diagnostics(
    y_true: npt.ArrayLike,
    y_med: npt.ArrayLike,
    pit_vals: npt.NDArray[np.float64],
) -> None:
    """Plots full-split median scatter, PIT histogram, and coverage curve."""
    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, figsize=(11.2, 3.4), layout="constrained"
    )
    ax0.scatter(y_true, y_med, s=5, alpha=0.35, color="#0072B2")
    plotting.one_to_one(ax0, 0.5, 5.0)
    ax0.set_xlabel("True rating (stars)")
    ax0.set_ylabel("Predicted median (stars)")
    ax0.set_title("Median vs. truth")

    plotting.plot_pit(pit_vals, ax=ax1)
    ax1.set_title("PIT calibration")
    plotting.plot_coverage(pit_vals, ax=ax2)
    ax2.set_title("Empirical vs. nominal coverage")
    plt.show()


def _prepare_tabular_splits(
    tr_x: pd.DataFrame,
    te_x: pd.DataFrame,
    item_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extracts aligned pure-tabular splits with shared categorical dtypes.

    Args:
        tr_x: Raw training feature DataFrame including modality columns.
        te_x: Raw test feature DataFrame including modality columns.
        item_cols: Modality column names to drop before table-only fitting.

    Returns:
        Tuple ``(x_tab_tr, x_tab_te)`` with ``datetime`` columns excluded and
        string/object columns cast to matching training categoricals.
    """
    x_tab_tr = (
        tr_x.drop(columns=item_cols)
        .select_dtypes(exclude=["datetime", "datetimetz"])
        .copy()
    )
    x_tab_te = te_x[x_tab_tr.columns].copy()
    cat_cols = x_tab_tr.select_dtypes(include=["object", "string"]).columns
    x_tab_tr = x_tab_tr.astype({c: "category" for c in cat_cols})
    x_tab_te = x_tab_te.astype({c: x_tab_tr[c].dtype for c in cat_cols})
    return x_tab_tr, x_tab_te


def _fit_and_score_arm(
    model: object,
    x_tr: pd.DataFrame,
    y_tr: object,
    x_te: pd.DataFrame,
    y_te: object,
    label: str,
) -> dict[str, object]:
    """Fits one MulTaBench arm and returns its summary distribution metrics.

    Args:
        model: Unfitted ``LazyModel`` or pipeline exposing ``fit`` and
            ``predict_distribution``.
        x_tr: Training feature table with shapes matching the arm inputs.
        y_tr: Training targets aligned with ``x_tr``.
        x_te: Evaluation feature table matching ``x_tr`` columns.
        y_te: Held-out targets aligned with ``x_te``.
        label: Row label for the summary metrics table.

    Returns:
        Dictionary of predictive and calibration metrics from
        ``score_distribution``.
    """
    model.fit(x_tr, y_tr)
    row, _ = score_distribution(
        model.predict_distribution(x_te),
        estimator_grid(model),
        y_te,
        label,
        point="median",
    )
    return row


def benchmark_multabench_dataset(
    dataset_name: str,
    seed: int = 42,
    image_encoder: object | None = None,
) -> tuple[pd.DataFrame, object, object]:
    """Compares table-only vs. multimodal TabPFN on a MulTaBench split.

    Args:
        dataset_name: Registered ``multabench_*`` dataset identifier.
        seed: Random seed passed to ``Tabularizer`` and ``LazyModel``.
        image_encoder: Optional image encoder instance; defaults to
            ``dinov2-with-registers-small``.

    Returns:
        Tuple ``(summary_df, mm_pipe, test_ds)`` with indexed scores, the
        fitted multimodal pipeline, and the loaded test dataset.
    """
    tr_ex, te_ex = datasets.load_dataset(dataset_name, split=True)
    enc = (
        image_encoder
        if image_encoder is not None
        else encoders.get_encoder("image", model="dinov2-with-registers-small")
    )
    ex_items = {
        col: enc if kind == "image" else kind
        for col, kind in tr_ex.modalities.items()
    }
    x_tab_tr, x_tab_te = _prepare_tabular_splits(
        tr_ex.X, te_ex.X, list(ex_items)
    )

    rows = []
    if x_tab_tr.shape[1] > 0:
        m_tab = lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed)
        rows.append(
            _fit_and_score_arm(
                m_tab, x_tab_tr, tr_ex.y, x_tab_te, te_ex.y,
                f"{dataset_name}: table",
            )
        )
        del m_tab
        free_gpu_memory()

    mm_pipe = lazy.make_pipeline(
        lazy.Tabularizer(ex_items, random_state=seed),
        lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed),
    )
    rows.append(
        _fit_and_score_arm(
            mm_pipe, tr_ex.X, tr_ex.y, te_ex.X, te_ex.y,
            f"{dataset_name}: multimodal",
        )
    )
    return pd.DataFrame(rows).set_index("model"), mm_pipe, te_ex


def gaussian_pdf(
    x: npt.NDArray[np.float64],
    mean: float,
    std: float,
) -> npt.NDArray[np.float64]:
    """Evaluates a 1-D Gaussian density on grid ``x``."""
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2.0 * np.pi))


def plot_pooling_rules_demo(
    y_grid: npt.NDArray[np.float64],
    p1: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    p_geo: npt.NDArray[np.float64],
    p_lin: npt.NDArray[np.float64],
) -> None:
    """Plots geometric vs. linear mixture pooling for two disagreeing PDFs.

    Args:
        y_grid: 1-D target evaluation grid, shape (n_y,).
        p1: First component density, shape (n_y,).
        p2: Second component density, shape (n_y,).
        p_geo: Normalized geometric pool density, shape (n_y,).
        p_lin: Normalized linear mixture density, shape (n_y,).
    """
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(9.4, 3.2), sharex=True, sharey=True, layout="constrained"
    )
    panels = [
        (ax0, p_geo, "#0072B2", "Geometric pool (consensus peak)"),
        (ax1, p_lin, "#D55E00", "Linear pool (bimodal mixture)"),
    ]
    for ax, pooled, col, title in panels:
        ax.plot(
            y_grid, p1, color="0.45", ls="--", lw=1.4, label="Arm 1 (w=1/3)"
        )
        ax.plot(y_grid, p2, color="0.20", ls=":", lw=1.6, label="Arm 2 (w=2/3)")
        ax.plot(y_grid, pooled, color=col, lw=2.2, label="Pooled density")
        ax.fill_between(y_grid, pooled, color=col, alpha=0.16)
        ax.set(xlabel="y", title=title)
        ax.legend(fontsize=8, frameon=False)
    ax0.set_ylabel("Density")
    plt.show()

# %% [markdown]
# ---
# ## 1. Multimodal Data and Exploring MulTaBench
#
# [MulTaBench](https://arxiv.org/abs/2605.10616) (Arazi et al. 2026) bundles 40
# multimodal regression tables (20 image + table, 20 text + table) on pinned
# splits. Our playground is `multabench_letterboxd_movies`: an 8-bit RGB
# `poster` (100% present), `name` (100%), `tagline` (36% present, 64% missing),
# `themes` (18% present, 82% missing), two language categoricals, and 21 numeric
# or binary columns (`date`, `minute`, `genre_*`). Target $y \in [0.5, 5.0]$ is
# each film's mean rating. Inspect Table/Fig 1A for missingness, then six film
# strips in Figure 1B.

# %% Browse MulTaBench suites without downloading data
# List MulTaBench regression tables sorted by dataset size.
catalog = datasets.list_datasets()
mtb = catalog[catalog.index.str.startswith("multabench_")][
    ["n_rows", "n_features", "target", "description"]
]
print(f"Total MulTaBench datasets in lazy: {len(mtb)}")
show_table(mtb.sort_values("n_rows").head(12), decimals=0)

# %% Load Letterboxd movies and inspect modality completeness (Fig 1A)
# 1. Fetch pinned Letterboxd train/test split (~400 MB cached after first run).
train, test = datasets.load_dataset("multabench_letterboxd_movies", split=True)
print(train.description)
print(
    f"Train: {len(train):,} films | Test: {len(test):,} films | "
    f"Modalities: {train.modalities}"
)

# 2. Measure non-null completeness across text, poster, and core numeric fields.
stat_cols = [*train.modalities.keys(), "date", "minute"]
missing_stats = pd.DataFrame({
    "dtype": train.X.dtypes.astype(str),
    "train_pct": (100.0 * train.X.notna().mean()).round(1),
    "test_pct": (100.0 * test.X.notna().mean()).round(1),
})
show_table(missing_stats.loc[stat_cols], decimals=1)

# %% [markdown]
# Plotting completeness side by side (`Figure 1A`) confirms whether train and
# test splits share the same missingness profile before modeling.

# %% Plot train vs. test missingness bars across columns (Fig 1A)
# Visualize non-null percentages across image, text, and tabular columns.
plot_missingness(train.X, test.X, stat_cols)

# %% [markdown]
# Rather than wiring custom Matplotlib loops whenever you want to inspect raw
# inputs, `lazy.plotting.plot_rows` lays out compact strips combining 256 px
# thumbnails, wrapped text strings, formatted numbers, and targets (`Figure 1B`).
# Just match `targets=` to your selected `rows` slice rather than passing the
# full table.

# %% Render 6 multimodal catalog strips using lazy.plotting.plot_rows (Fig 1B)
# Draw six random film strips pairing poster thumbnails, text, and targets.
sample_idx = [int(i) for i in rng.choice(len(train), size=6, replace=False)]
strips = plotting.plot_rows(
    train.X,
    sample_idx,
    columns=["poster", "name", "tagline", "date", "minute"],
    targets=train.y[sample_idx],
    modalities=train.modalities,
)
plt.show()

# %% [markdown]
# To keep Sections 2 through 5 snappy during live runs, we slice out 3,000
# training context films and 1,000 test query films (and pin
# `dinov2-with-registers-small` as `IMAGE_MODEL` so the embedding geometry
# stays reproducible even if `lazy`'s default encoder changes). In Section 6A we
# scale back up to all 8,376 context films.

# %% Draw working subsample for interactive experiments
# 1. Sample 3,000 context films and 1,000 held-out queries for fast ablations.
N_CONTEXT = 3_000
N_TEST = 1_000

ctx_pos = rng.choice(len(train), size=N_CONTEXT, replace=False)
qry_pos = rng.choice(len(test), size=N_TEST, replace=False)
X_ctx = train.X.iloc[ctx_pos].reset_index(drop=True)
y_ctx = train.y[ctx_pos]
X_qry = test.X.iloc[qry_pos].reset_index(drop=True)
y_qry = test.y[qry_pos]

# 2. Pin DINOv2-small so embedding dimensions match the narrative stably.
IMAGE_MODEL = "dinov2-with-registers-small"
IMAGE_ENCODER = encoders.get_encoder("image", model=IMAGE_MODEL)
MODALITIES = {
    col: IMAGE_ENCODER if kind == "image" else kind
    for col, kind in train.modalities.items()
}

# 3. Also store numeric-only remainders needed later by AdaptiveReducer/grad.
cat_dtypes = ["category", "object", "string"]
non_item_cats = [
    col
    for col in X_ctx.select_dtypes(include=cat_dtypes).columns
    if col not in MODALITIES
]
X_ctx_num = X_ctx.drop(columns=non_item_cats)
X_qry_num = X_qry.drop(columns=non_item_cats)
print(
    f"Interactive slice -> context: {len(X_ctx):,} | queries: {len(X_qry):,} "
    f"(numeric remainder: {X_ctx_num.shape[1] - len(MODALITIES)} cols)"
)

# %% [markdown]
# ---
# ## 2. Encoders and Embedding Space Geometry
#
# An encoder $E: \mathcal{X}_{\text{raw}} \to \mathbb{R}^d$ in `lazy.encoders`
# follows scikit-learn's `TransformerMixin` API: calling `transform` maps file
# paths, image arrays, strings, or 1-D series to a `float64` array of shape
# `(n_items, d_out)`, putting all-`NaN` rows wherever an item is missing:
#
# - **Image (`"image"`, pinned `dinov2-with-registers-small`, $d=384$):** plus
#   `dinov2-large` (1024), `siglip2-base-patch16-224` (768),
#   `clip-vit-base-patch16` (512), `zoobot-encoder-convnext_nano` (640), and
#   weight-free `"image_statistics"` (24) / `"image_pixels"`.
# - **Text (`"text"`, default `e5-small-v2`, $d=384$):** plus `bge-small-en-v1.5`,
#   `all-MiniLM-L6-v2`, `gte-modernbert-base`, `Qwen3-Embedding-0.6B`, and
#   `"text_hashing"` / `"text_statistics"`.
# - **Time series (`"time"`, default `chronos-t5-tiny`, $d=256$):** plus
#   `chronos-bolt-small`, `chronos-2`, `timesfm-2.5-200m`, and
#   `"time_statistics"` / `"time_spectrum"`.
#
# %% [markdown]
# > **Side note on `image.Pretrained` output width and caching:** Non-8-bit float
# > cutouts trigger dynamic-range `stretch` bounds (`low0` through `high2`
# > under `"item"`), while 8-bit posters append fixed `[0, 255]` bounds
# > (`384 + 6 = 390` columns), which we strip next to isolate DINOv2 vectors.
# > `lazy` caches embeddings on disk keyed by encoder version and arguments so
# > repeated runs reload in milliseconds.

# %% Inspect registered encoders and compute cached DINOv2 poster embeddings
# 1. List available built-in encoders per modality.
for mod in ("image", "text", "time"):
    print(f"{mod:5s} encoders:", encoders.list_encoders(mod))

# 2. Measure cold encoding time vs. warm on-disk cache reload.
image_encoder = encoders.get_encoder("image", model=IMAGE_MODEL)
t0 = time.perf_counter()
poster_full = image_encoder.fit_transform(X_ctx["poster"])
cold_s = time.perf_counter() - t0

t0 = time.perf_counter()
_ = image_encoder.transform(X_ctx["poster"])
warm_s = time.perf_counter() - t0

# 3. Split raw 384-D network embeddings from 6 appended stretch bounds.
feat_names = image_encoder.get_feature_names_out()
is_network_col = np.array(
    [name.rsplit("_", 1)[-1].isdigit() for name in feat_names]
)
poster_emb = poster_full[:, is_network_col]
stretch_cols = poster_full[:, ~is_network_col]

print(
    f"Poster matrix: {poster_full.shape} ({poster_emb.shape[1]} network + "
    f"{stretch_cols.shape[1]} stretch cols)"
)
print(f"Timing -> cold encode: {cold_s:.2f} s | cached reload: {warm_s:.3f} s")

# %% [markdown]
# ### High-Dimensional Geometry and Cosine Similarity
#
# Because embedding vector norms vary across images, normalizing onto the unit
# hypersphere $\hat{e}_i = e_i / \lVert e_i \rVert_2 \in \mathbb{S}^{d-1}$ lets
# cosine similarity track semantic direction cleanly:
# $\cos\theta_{ij} = \hat{e}_i \cdot \hat{e}_j$. For independent isotropic
# vectors $u, v \in \mathbb{S}^{d-1}$, symmetry gives $\mathbb{E}[u_m^2] = 1/d$,
# so dot products concentrate tightly in an approximately Gaussian shell of
# width $\sigma = 1/\sqrt{d}$ ($\approx 0.051$ at $d = 384$). In Figure 2A,
# empirical DINOv2 pairs spread well past that dashed null Gaussian, while
# Figure 2B places query film 0 beside its top-5 visual nearest neighbors.

# %% Check high-dimensional cosine concentration of posters (Fig 2A)
# Compare poster cosine histogram against the isotropic 1/sqrt(d) null.
plot_cosine_concentration(poster_emb, max_rows=500)

# %% [markdown]
# Retrieving query film 0's top-5 nearest neighbors (`Figure 2B`) verifies whether
# those off-null cosine similarities correspond to visually coherent posters.

# %% Display query poster beside top-5 DINOv2 nearest neighbors (Fig 2B)
# Rank cosine neighbors in DINOv2 space and render poster comparison strip.
query_idx = 0
nn_idx, nn_sim = cosine_neighbors(poster_emb, query_idx, k=5)
show_posters(
    X_ctx,
    y_ctx,
    [query_idx, *nn_idx.tolist()],
    [1.0, *nn_sim.tolist()],
    "Query poster and top-5 DINOv2 nearest neighbors",
)

# %% [markdown]
# ### Intrinsic Dimensionality: Scree Plot, 2-D PCA, and t-SNE
#
# Why not squash 384 DINOv2 dimensions down to two columns? On the left scree
# curve in Figure 2C, vermilion dots show how little variance two axes keep
# compared with `30`, `60`, and `120` components. Even when t-SNE clusters
# poster styles cleanly, star ratings vary across dozens of latent axes, so
# `Tabularizer` preserves dozens of PCs rather than two.

# %% Scree plot alongside 2-D PCA and t-SNE maps of poster embeddings (Fig 2C)
# 1. Fit up to 120 principal components to inspect cumulative variance scree.
n_pca_comp = min(120, len(poster_emb) - 1)
pca_120 = decomposition.PCA(n_components=n_pca_comp, random_state=SEED)
pcs = pca_120.fit_transform(poster_emb)
cum_var = np.cumsum(pca_120.explained_variance_ratio_)

# 2. Compute 2-D t-SNE over top 30 PCs and plot scree beside 2-D projections.
n_tsne_in = min(30, pcs.shape[1])
perplexity_val = min(30, max(5, (len(poster_emb) - 1) // 4))
tsne_2 = manifold.TSNE(
    n_components=2,
    perplexity=perplexity_val,
    init="pca",
    learning_rate="auto",
    random_state=SEED,
)
xy_tsne = tsne_2.fit_transform(pcs[:, :n_tsne_in])
plot_embedding_manifold(cum_var, pcs, xy_tsne, y_ctx)

# %% [markdown]
# Text embeddings follow the same pattern through `e5-small-v2` (384
# normalized coordinates). Next, a fast cosine 25-NN regression probe tests how
# much rating signal sits in poster DINOv2 vectors vs. non-null `tagline`
# embeddings (`has_tagline`, Figure 2D).

# %% Embed film taglines and run cosine k-NN signal probe (Fig 2D)
# 1. Encode non-null film taglines with default E5 text encoder.
text_encoder = encoders.get_encoder("text")
has_tagline = X_ctx["tagline"].notna().to_numpy()
tagline_emb = text_encoder.fit_transform(X_ctx["tagline"])

# 2. Inspect cosine nearest tagline neighbors on valid non-null rows.
valid_rows = np.flatnonzero(has_tagline)
valid_embs = tagline_emb[valid_rows]
first_valid = int(valid_rows[0])
k_txt_nn = min(4, len(valid_rows) - 1)
nn_rel, nn_t_sim = cosine_neighbors(valid_embs, 0, k=k_txt_nn)
print(f"Query tagline: {X_ctx['tagline'].iloc[first_valid]!r}")
for r_rel, sim_v in zip(nn_rel, nn_t_sim, strict=True):
    r_abs = int(valid_rows[r_rel])
    print(f"  cos={sim_v:.3f} | {X_ctx['tagline'].iloc[r_abs]!r}")

# 3. Embed test posters/taglines and score 25-NN regression R^2 on each.
poster_qry = image_encoder.transform(X_qry["poster"])[:, is_network_col]
tagline_qry = text_encoder.transform(X_qry["tagline"])

k_img = min(25, max(1, len(poster_emb) - 1))
knn_img = neighbors.KNeighborsRegressor(
    n_neighbors=k_img, metric="cosine"
).fit(poster_emb, y_ctx)
pred_knn_img = knn_img.predict(poster_qry)
img_r2 = float(knn_img.score(poster_qry, y_qry))

qry_valid = X_qry["tagline"].notna().to_numpy()
k_txt = min(25, max(1, len(valid_embs) - 1))
knn_txt = neighbors.KNeighborsRegressor(
    n_neighbors=k_txt, metric="cosine"
).fit(valid_embs, y_ctx[valid_rows])
pred_knn_txt = knn_txt.predict(tagline_qry[qry_valid])
txt_r2 = float(knn_txt.score(tagline_qry[qry_valid], y_qry[qry_valid]))
print(
    f"{k_img}-NN R^2 -> poster DINOv2: {img_r2:.3f} | "
    f"tagline E5 (non-null): {txt_r2:.3f}"
)
plot_knn_signal(
    y_qry, pred_knn_img, img_r2, y_qry[qry_valid], pred_knn_txt, txt_r2
)

# %% [markdown]
# **Explore 1 (5 min): Vision vs. Vision-Language Embeddings (`clip` vs. `siglip2`)**
#
# DINOv2 learns purely from image patches, whereas CLIP (`clip-vit-base-patch16`)
# and SigLIP 2 (`siglip2-base-patch16-224`) match posters to text captions.
# Swap `EX_IMAGE_MODEL` below while keeping `EX_QUERY_ROW = 0` to compare Figure 2E
# directly against Figure 2B, and check whether vision-language alignment pulls
# matches based on poster typography and titles or keeps visual composition.

# %% Explore 1: swap image encoder and inspect retrieved semantic neighbors (Fig 2E)
EX_IMAGE_MODEL = "clip-vit-base-patch16"  # Try "siglip2-base-patch16-224".
EX_QUERY_ROW = 0

# Encode posters with selected vision-language backbone and display neighbors.
alt_enc = encoders.get_encoder("image", model=EX_IMAGE_MODEL)
alt_full = alt_enc.fit_transform(X_ctx["poster"])
alt_names = alt_enc.get_feature_names_out()
alt_net = alt_full[:, [n.rsplit("_", 1)[-1].isdigit() for n in alt_names]]
alt_nn, alt_sim = cosine_neighbors(alt_net, EX_QUERY_ROW, k=5)
show_posters(
    X_ctx,
    y_ctx,
    [EX_QUERY_ROW, *alt_nn.tolist()],
    [1.0, *alt_sim.tolist()],
    f"Neighbors under {EX_IMAGE_MODEL} (shape={alt_net.shape})",
)

# %% [markdown]
# ---
# ## 3. `Tabularizer`: Equal-Variance Fusion and Baselines
#
# Concatenating three 384-D text embeddings plus a 390-D image embedding beside
# 23 tabular columns creates 1,565 raw columns, slowing attention and drowning
# compact predictors like `date` and `minute`. `lazy.Tabularizer` balances
# every source before the TFM sees it:
#
# 1. **Per-source standardization:** Item blocks and the tabular remainder
#    (indexed $k = 0, \dots, K$, scaling each $c$-category one-hot block, $c > 1$,
#    by $1/\sqrt{c-1}$ so it weighs like one numeric feature) standardize apart.
# 2. **Per-source PCA:** Separate PCAs extract eigenvalues $\{\lambda_{ki}\}$
#    across source $k$'s $m_k$ non-constant columns.
# 3. **Equal-variance ranking:** `Tabularizer` scores component $i$ of source $k$
#    via:
#
# $$
# s_{ki} = \frac{v_k}{m_k}\,\lambda_{ki}.
# $$
#
# %% [markdown]
# Default `weights="equal"` sets $v_k = 1$ (keeping each source's first varying
# PC at $+\infty$ so no modality drops), selecting the top `n_columns=120`
# features (`NaN` preserves missing items; tabular missing values map to `0`).
# Next `evaluate_multimodal` tests frozen neural backbones against the table
# alone and weight-free classical encoders (`image_statistics`, `text_hashing`)
# in Table 1 and Figure 3A.

# %% Define single-pass modality evaluator and baseline column maps
def evaluate_multimodal(
    columns: dict[str, str],
    n_estimators: int = 4,
    **tabularizer_kwargs: object,
) -> dict[str, float | str]:
    """Fits a TabPFN arm on selected item columns and scores queries once."""
    return run_multimodal_arm(
        columns, X_ctx, y_ctx, X_qry, y_qry, MODALITIES,
        n_estimators=n_estimators, seed=SEED, **tabularizer_kwargs,
    )


# Compare frozen neural encoders against weight-free hashing/image stats.
text_cols = {c: kind for c, kind in MODALITIES.items() if kind == "text"}
classical_map = {
    c: ("text_hashing" if kind == "text" else "image_statistics")
    for c, kind in MODALITIES.items()
}

# %% Fit tabular, single-modality, classical, and neural arms (Table 1)
# Evaluate all five arms on identical 3,000-context / 1,000-query splits.
arms = {
    "table": {},
    "table + text": text_cols,
    "table + poster": {"poster": IMAGE_ENCODER},
    "table + classical": classical_map,
    "table + text + poster": MODALITIES,
}
ablation_df = pd.DataFrame(
    {name: evaluate_multimodal(cols) for name, cols in arms.items()}
).T.drop(columns=["model"])
show_table(ablation_df, decimals=4)

# %% [markdown]
# Figure 3A plots `CRPS` and `NLL` across all five arms so you can compare how
# much each frozen modality and classical baseline improves density accuracy.

# %% Plot modality ablation comparison bars (Fig 3A)
# Display paired CRPS and NLL bars across all five feature combinations.
plot_modality_ablation(
    ablation_df, "Pretrained vs. classical multimodal fusion"
)

# %% [markdown]
# **Explore 2 (5 min): Individual Text Columns and Variance Weighting**
#
# Does a 100%-present film title (`name`) beat sparser fields like `tagline`
# (64% missing) and `themes` (82% missing), and how much do `crps` and `nll`
# shift when switching from equal variance (`weights="equal"`) to raw
# dimension-proportional weighting (`weights=None`)? Edit `EX_ARMS` and compare
# all five configurations in Figure 3B.

# %% Explore 2: tabulate individual text column and weighting scores
EX_ARMS = {
    "name_only": ({"name": "text"}, {"weights": "equal"}),
    "tagline_only": ({"tagline": "text"}, {"weights": "equal"}),
    "themes_only": ({"themes": "text"}, {"weights": "equal"}),
    "all_equal_wt": (MODALITIES, {"weights": "equal"}),
    "all_width_wt": (MODALITIES, {"weights": None}),
}

# Run each modality/weighting setting and print summary table.
ex_ablation = pd.DataFrame({
    label: evaluate_multimodal(col_map, **kw)
    for label, (col_map, kw) in EX_ARMS.items()
}).T.drop(columns=["model"])
show_table(ex_ablation, decimals=4)

# %% [markdown]
# Plotting the five ablation arms side by side (`Figure 3B`) highlights the cost
# of unscaled high-dimensional concatenation (`weights=None`).

# %% Plot text-column and variance-weighting ablation bars (Fig 3B)
# Compare CRPS and NLL across individual text columns and weighting schemes.
plot_modality_ablation(ex_ablation, "Text column & variance-weighting ablation")

# %% [markdown]
# ---
# ## 4. Design Choices: Budget, Adaptive Reducer, Ensembles, and Bagging
#
# With poster and text embeddings cached on disk, fitting downstream TFM
# pipelines takes just seconds per run. That speed makes it easy to test the
# main architectural choices inside `lazy`.
#
# ### 4A. The Column Budget (`n_columns`)
#
# Widening the fused table increases in-context attention cost quadratically in
# feature count while trailing PCs eventually inject noise. Sweeping `n_columns`
# across `(16, 30, 60, 120)` shows where density accuracy saturates (`Figure 4A`:
# CRPS in blue on the left, RMSE in dashed vermilion on the right).

# %% Sweep Tabularizer total column budget (Fig 4A)
# Sweep total retained PC count across (16, 30, 60, 120).
BUDGET_WIDTHS = (16, 30, 60, 120)
budget_rows = []
for n_col in BUDGET_WIDTHS:
    row_b = evaluate_multimodal(MODALITIES, n_columns=n_col)
    row_b["n_columns"] = n_col
    budget_rows.append(row_b)

budget_df = pd.DataFrame(budget_rows).set_index("model")
budget_df.index = [f"n_columns={c}" for c in BUDGET_WIDTHS]
show_table(budget_df, decimals=4)

# %% [markdown]
# `Figure 4A` tracks how `CRPS` (left axis) and `RMSE` (right dashed axis) level
# off as more principal components enter the fused table.

# %% Plot Tabularizer column-budget sweep (Fig 4A)
# Plot CRPS beside RMSE across retained component widths.
plot_budget_sweep(budget_df)

# %% [markdown]
# ### 4B. Episodic Adaptive Reducer (`AdaptiveReducer`)
#
# Unsupervised PCA keeps high-variance directions even when they miss film
# ratings $y$. `encoders.AdaptiveReducer` starts at PCA coordinates $h = W[z, t] - c$
# and adds a residual MLP correction initialized at $(B, b) = (0, 0)$ (so step
# 0 matches PCA), updating $\theta = (W, A, a, B, b)$ via Adam (`reducer="mlp"`):
#
# $$
# f_\theta(z, t, m) = (W[z, t] - c) + B \tanh(Ax + a) + b.
# $$
#
# Here $x = [z, t, m]$ stacks embeddings $z$, tabular columns $t$, and item
# missingness $m \in \{0, 1\}^K$. Each step draws `query_size=256` queries $Q$
# against support $S$ (`block_dropout=0.1`) and minimizes `NLL` through the
# frozen TFM on $Q$.
#
# %% [markdown]
# We set `n_steps=40, validate_every=5, patience=4` (`n_estimators=2`) so early
# stopping finishes fast on T4 while keeping step 0 eligible (`best_step_`).
# Dynamic adapted coordinates require `transforms=("none",)` and
# `outlier_threshold=None` on numeric-only remainders (`X_ctx_num`). Figure 4B
# shows the train/validation trajectory (blue train, vermilion validation) and
# compares PCA-16 against Adaptive MLP.

# %% Fit PCA-16 baseline on the numeric-remainder slice
# Fit plain PCA-16 on the identical numeric-remainder slice as a control.
pca_16_num = lazy.make_pipeline(
    lazy.Tabularizer(
        MODALITIES, n_columns=16, reducer="pca", random_state=SEED
    ),
    lazy.LazyModel(
        "tabpfn", n_estimators=2, transforms=("none",),
        outlier_threshold=None, random_state=SEED,
    ),
)
t0 = time.perf_counter()
pca_16_num.fit(X_ctx_num, y_ctx)
row_pca16, _ = score_distribution(
    pca_16_num.predict_distribution(X_qry_num),
    estimator_grid(pca_16_num), y_qry, "PCA-16",
    elapsed_s=time.perf_counter() - t0, point="median",
)

# %% Train episodic AdaptiveReducer and plot validation curve (Fig 4B)
# 1. Build 16-column episodic adaptive projection trained through frozen TabPFN.
adaptive_pipe = lazy.make_pipeline(
    lazy.Tabularizer(
        MODALITIES, n_columns=16,
        reducer=encoders.AdaptiveReducer(
            n_steps=40, validate_every=5, patience=4, random_state=SEED
        ),
        random_state=SEED,
    ),
    lazy.LazyModel(
        "tabpfn", n_estimators=2, transforms=("none",),
        outlier_threshold=None, random_state=SEED,
    ),
)
t0 = time.perf_counter()
adaptive_pipe.fit(X_ctx_num, y_ctx)

# 2. Score adaptive reducer at best validation checkpoint and plot history.
row_mlp16, _ = score_distribution(
    adaptive_pipe.predict_distribution(X_qry_num),
    estimator_grid(adaptive_pipe), y_qry,
    f"Adaptive MLP (step {adaptive_pipe[0].best_step_})",
    elapsed_s=time.perf_counter() - t0, point="median",
)
comp_reducer_df = pd.DataFrame([row_pca16, row_mlp16]).set_index("model")
show_table(comp_reducer_df, decimals=4)

# %% [markdown]
# `Figure 4B` plots validation `NLL` against episodic gradient steps beside the
# final `PCA-16` vs. `Adaptive MLP` density score bars.

# %% Plot AdaptiveReducer validation trajectory and PCA-16 comparison (Fig 4B)
# Inspect optimization curve, best checkpoint marker, and CRPS/RMSE bars.
plot_reducer_history(
    pd.DataFrame(adaptive_pipe[0].history_),
    adaptive_pipe[0].best_step_, comp_reducer_df,
)

# %% [markdown]
# ### 4C. Density Ensembles (`LazyEnsembleModel`: Geometric vs. Linear Pooling)
#
# Classical text hashing / image stats and frozen neural pipelines extract
# complementary clues. `LazyEnsembleModel` blends predicted densities under two
# rules (check how they behave on disagreeing Gaussians in Figure 4C):
#
# - **Geometric pooling (`pooling="geometric"`, default):** multiplies weighted
#   densities $p_{\text{geo}}(y) \propto \prod_k (p_k(y) + \epsilon)^{w_k}$ to
#   sharpen consensus peaks.
# - **Linear mixture pooling (`pooling="linear"`):** averages weighted densities
#   $p_{\text{lin}}(y) = \sum_k w_k\, p_k(y)$, preserving uncertainty across
#   distinct hypotheses (ideal for `lazy.augment.Dihedral` flip averaging).

# %% Illustrate geometric vs. linear pooling on two disagreeing Gaussians (Fig 4C)
# 1. Construct two disagreeing Gaussian densities over y in [0.5, 5.0].
y_pool = np.linspace(0.5, 5.0, 400)
p1_demo = gaussian_pdf(y_pool, 2.3, 0.45)
p2_demo = gaussian_pdf(y_pool, 3.6, 0.40)

# 2. Compute 1:2 weighted geometric (renormalized) and linear pools.
w1, w2 = 1.0 / 3.0, 2.0 / 3.0
p_geo_demo = ((p1_demo + 1e-10) ** w1) * ((p2_demo + 1e-10) ** w2)
p_geo_demo = p_geo_demo / np.sum(p_geo_demo * (y_pool[1] - y_pool[0]))
p_lin_demo = w1 * p1_demo + w2 * p2_demo
plot_pooling_rules_demo(y_pool, p1_demo, p2_demo, p_geo_demo, p_lin_demo)

# %% [markdown]
# Because the pretrained arm outperforms the classical arm on Letterboxd,
# setting `weights=[1, 2]` lets `Geometric pool (1:2)` edge past both single
# arms on `RMSE` (`0.3403` vs. `0.3415`), `CRPS` (`0.1812` vs. `0.1816`), `NLL`
# (`0.2459` vs. `0.2463`), and `CDE loss` (`-1.0013` vs. `-1.0008`), trading
# ~12x prediction latency (`8.5 s` vs. `0.70 s` due to classical hashing), with
# `Linear pool (1:2)` tracking closely (`Table 2`, `Figure 4D`, `Figure 4E`).

# %% Fit classical + pretrained geometric and linear ensembles
# 1. Reclaim VRAM from Section 4B models before fitting multi-arm pools.
release_models(globals(), ["pca_16_num", "adaptive_pipe"])


def build_pool(pooling_rule: str) -> lazy.LazyEnsembleModel:
    """Builds a 2-arm classical + pretrained TabPFN ensemble pipeline."""
    members = [
        lazy.make_pipeline(
            lazy.Tabularizer(classical_map, random_state=SEED),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        ),
        lazy.make_pipeline(
            lazy.Tabularizer(MODALITIES, random_state=SEED),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        ),
    ]
    return lazy.LazyEnsembleModel(
        members, pooling=pooling_rule, weights=[1, 2], random_state=SEED
    )


# 2. Fit geometric and linear pools, then unpack fitted classical/neural arms.
ens_geo = build_pool("geometric").fit(X_ctx, y_ctx)
ens_lin = build_pool("linear").fit(X_ctx, y_ctx)
pipe_classical, pipe_pretrained = ens_geo.named_estimators_.values()

# %% [markdown]
# `Table 2` scores all four arms (`Classical`, `Pretrained`, `Geometric pool`,
# `Linear pool`) on the shared `ens_geo.grid_` without refitting.

# %% Score all four ensemble arms on the shared pool grid (Table 2)
# Evaluate individual arms and both 1:2 pools on common_grid, caching PDFs.
ens_rows, ens_pit, ens_pdfs = [], {}, {}
common_grid = ens_geo.grid_
film_idx = [0, 1]
for label, est in [
    ("Classical", pipe_classical),
    ("Pretrained", pipe_pretrained),
    ("Geometric pool (1:2)", ens_geo),
    ("Linear pool (1:2)", ens_lin),
]:
    t0 = time.perf_counter()
    dist_e = est.predict_distribution(X_qry)
    row_e, pit_e = score_distribution(
        dist_e, common_grid, y_qry, label,
        elapsed_s=time.perf_counter() - t0, point="median",
    )
    ens_rows.append(row_e)
    ens_pit[label] = pit_e
    ens_pdfs[label] = dist_e.on_grid(common_grid)[film_idx]

show_table(pd.DataFrame(ens_rows).set_index("model"), decimals=4)

# %% [markdown]
# Applying Day 1's UQ guide (`PIT histogram`, `PIT Q-Q`, and empirical coverage
# in `Figure 4D`), watch how `Geometric pool` stays tightly calibrated near the
# 1:1 line while tracking `Pretrained`.

# %% Plot calibration trio across ensemble arms (Fig 4D)
# Render PIT histogram, Q-Q diagonal, and coverage curves from cached arrays.
plot_calibration_trio(ens_pit)

# %% [markdown]
# `Figure 4E` zooms into two individual test films so you can compare how the
# `Geometric pool` sharpens consensus probability mass relative to the `Linear`
# mixture and weaker `Classical` density.

# %% Overlay predicted PDFs for two test films across ensemble arms (Fig 4E)
# Plot conditional rating PDFs for test rows 0 and 1 on common_grid.
plot_ensemble_pdfs(
    common_grid, ens_pdfs, y_qry[film_idx],
    list(X_qry["name"].iloc[film_idx]),
)

# %% [markdown]
# ### 4D. Context Bagging (`bag_size`) *(Optional Skip A)*
#
# Because self-attention scales quadratically with context rows, large tables
# slow down fast. Setting `bag_size` draws a random subset without replacement
# per ensemble estimator (`n_estimators` bags total), cutting runtime while
# trading a little single-bag capacity (`Figure 4F`).

# %% Test runtime vs accuracy trade-off of context bagging
# Free pools first, then sweep bag_size in (None, 1000, 500).
release_models(
    globals(),
    ["ens_geo", "ens_lin", "pipe_classical", "pipe_pretrained"],
)
BAG_SIZES: tuple[int | None, ...] = (None, 1_000, 500)
bag_rows = []
for bag in BAG_SIZES:
    bag_pipe = lazy.make_pipeline(
        lazy.Tabularizer(MODALITIES, random_state=SEED),
        lazy.LazyModel(
            "tabpfn", bag_size=bag, n_estimators=4, random_state=SEED
        ),
    )
    t0 = time.perf_counter()
    bag_pipe.fit(X_ctx, y_ctx)
    dist_b = bag_pipe.predict_distribution(X_qry)
    row_bag, _ = score_distribution(
        dist_b, estimator_grid(bag_pipe), y_qry,
        f"bag_size={bag}", elapsed_s=time.perf_counter() - t0, point="median",
    )
    bag_rows.append(row_bag)

bag_df = pd.DataFrame(bag_rows).set_index("model")
show_table(bag_df, decimals=4)

# %% [markdown]
# > **Reading Figure 4F:** Watch wall-clock fit-plus-predict latency drop left to
# > right across `bag_size` while checking how lightly `CRPS` rises.

# %% Plot context bagging runtime vs. CRPS trade-off (Fig 4F)
# Plot runtime beside distributional accuracy across context bag sizes.
plot_bag_tradeoff(bag_df)

# %% [markdown]
# ---
# ## 5. Multimodal Visualization and Interpretability
#
# Everything in Day 1's `lazy.interp` toolbox carries straight onto multimodal
# `LazyPipeline` models. Calling `interp.stages(pipe)` lists traversable
# pipeline boundaries (`"input"`, `"tabularizer['name']"`,
# `"tabularizer['tagline']"`, `"tabularizer['themes']"`,
# `"tabularizer['poster']"`, `"tabularizer"`), while
# `interp.groups_by(pipe, X, by="modality")` bundles columns by modality.
#
# Just as grouping California coordinates kept `Latitude` and `Longitude`
# together in Day 1, shuffling an entire `"image"`, `"text"`, or `"tabular"`
# block at once (`Figure 5A`) measures how much removing that whole information
# channel worsens held-out `CRPS` and `NLL`.

# %% Reclaim VRAM, inspect stages, and tabulate modality importance
# 1. Free Section 4 objects and fit unified multimodal baseline on 3,000 rows.
release_models(
    globals(),
    ["ens_geo", "ens_lin", "pipe_classical", "pipe_pretrained",
     "pca_16_num", "adaptive_pipe", "bag_pipe"],
)

base_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
).fit(X_ctx, y_ctx)

# 2. List pipeline boundaries and compute modality-grouped permutation scores.
print("Pipeline stages:", interp.stages(base_pipe))
mod_groups = interp.groups_by(base_pipe, X_qry, by="modality")
print("Modality groups:", {k: len(v) for k, v in mod_groups.items()})

mod_expl = interp.explain(
    base_pipe,
    X_qry.iloc[:300],
    y_qry[:300],
    metric=["cde_loss", "crps", "nll"],
    method="permutation",
    groups=mod_groups,
    random_state=SEED,
)
show_table(mod_expl.importance(), decimals=4)

# %% [markdown]
# Figure 5A plots the modality ranking with bootstrap confidence intervals over
# the 300 test films (`positive = keeps that modality helpful`).

# %% Plot modality-level permutation importance bars (Fig 5A)
# Bar height shows CRPS and NLL drop when each modality stays unshuffled.
mod_plot = mod_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

# %% [markdown]
# For pixel- and word-level query attribution (`plotting.plot_row`, `Figure 5B`),
# setting `transforms=("none",)` and `outlier_threshold=None` on `LazyModel`
# (with `mixed_precision=False`, `N_GRAD_CTX = 300`, `n_columns=30`) lets
# autograd differentiate a single query back through TabPFN, PCA, DINOv2
# patches, and E5 tokens inside 15 GB T4 VRAM. Since 15 Letterboxd posters have
# shape `(230, 344)` instead of `(230, 345)`, we filter to `(230, 345)` first.

# %% Fit differentiable multimodal pipeline on uniform-size posters
# 1. Release base_pipe and keep uniform (230, 345) context posters for baseline.
release_models(globals(), ["base_pipe"])
N_GRAD_CTX = 300
uniform_ctx = X_ctx_num["poster"].map(has_poster_size).to_numpy()
X_ctx_grad = X_ctx_num[uniform_ctx].iloc[:N_GRAD_CTX].reset_index(drop=True)
y_ctx_grad = y_ctx[uniform_ctx][:N_GRAD_CTX]

# 2. Fit smooth full-precision TabPFN so autograd flows end to end.
grad_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, n_columns=30, random_state=SEED),
    lazy.LazyModel(
        "tabpfn", n_estimators=2, transforms=("none",),
        outlier_threshold=None, mixed_precision=False, random_state=SEED,
    ),
).fit(X_ctx_grad, y_ctx_grad)

# %% [markdown]
# On `Figure 5B`, warm-shaded `14x14` poster regions and highlighted words push
# predicted rating **up** while cool-shaded regions pull it **down**, alongside
# standard tabular feature bars.

# %% Render end-to-end pixel and token attribution card (Fig 5B)
# 1. Select a held-out query film with uniform poster shape and present text.
uniform_qry = X_qry_num["poster"].map(has_poster_size).to_numpy()
all_present = (
    uniform_qry
    & X_qry_num[["poster", "name", "tagline", "themes"]].notna().all(
        axis=1
    ).to_numpy()
)
fallback_present = (
    uniform_qry
    & X_qry_num[["poster", "name", "tagline"]].notna().all(axis=1).to_numpy()
)
candidates = np.flatnonzero(
    all_present if all_present.any()
    else (fallback_present if fallback_present.any() else uniform_qry)
)
demo_row = int(candidates[0])
pred_mean_demo = float(
    grad_pipe.predict(X_qry_num.iloc[[demo_row]], method="mean")[0]
)
print(
    f"Explaining test row {demo_row}: {X_qry_num['name'].iloc[demo_row]!r} "
    f"(true={y_qry[demo_row]:.2f}*, pred_mean={pred_mean_demo:.2f}*)"
)

# 2. Differentiate prediction back to raw 14x14 poster patches and E5 tokens.
row_expl = interp.explain(
    grad_pipe, X_qry_num.iloc[[demo_row]], y_qry[demo_row : demo_row + 1],
    X_ctx_grad, y_ctx_grad, metric="mean", method="gradient",
)
card = plotting.plot_row(
    row_expl, 0, X=X_qry_num.iloc[[demo_row]], model=grad_pipe, patch=14,
)
print(card.caption)
plt.show()
free_gpu_memory()

# %% [markdown]
# Printing `card.summary` tabulates the aggregated gradient totals across images,
# text fields, and tabular predictors backing Figure 5B.

# %% Tabulate per-modality summary for the explained test film
# Display per-source gradient attribution totals from card.summary.
show_table(card.summary, decimals=4)

# %% [markdown]
# Just like `plot_neighbors` on concrete mixes in Day 1, `explain_context`
# (`Figure 5C`) ranks which historical context films pull the query prediction
# upward or downward. Setting `through_encoders=False` computes gradients at
# the frozen embedding boundary so the query poster and top three positive/negative
# films display fast.

# %% Attribute query prediction to training context films (Fig 5C)
# Compute embedding-level context gradients for speed and plot strips.
ctx_expl = interp.explain_context(
    grad_pipe, X_qry_num.iloc[[demo_row]], y_qry[demo_row : demo_row + 1],
    X_ctx_grad, y_ctx_grad, metric="mean", method="gradient",
    through_encoders=False,
)
nb_plot = ctx_expl.plot_neighbors(
    0, X=X_qry_num.iloc[[demo_row]], X_context=X_ctx_grad,
    metric="mean", columns=["poster", "name", "tagline", "date", "minute"],
    max_neighbors=3,
)
plt.show()

# %% [markdown]
# ---
# ## 6. Full-Split Evaluation and the Astronomy Multimodal Bridge
#
# ### 6A. Fitting Every Training Film (8,376 Context to 4,188 Queries)
#
# Freeing the earlier pipelines first, we scale `final_pipe` (`n_estimators=4`)
# up to all 8,376 training films and score all 4,188 test films in one
# `predict_distribution()` forward pass (`Table 3`). Figure 6A puts median
# predictions beside truth alongside the PIT histogram and empirical coverage,
# while Figure 6B shows the four test films carrying the widest 68% credible
# intervals.

# %% Fit full-split multimodal TabPFN and score 4,188 queries (Table 3)
# 1. Free gradient pipeline and fit on all 8,376 training films.
release_models(globals(), ["base_pipe", "grad_pipe"])

final_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
)
t0 = time.perf_counter()
final_pipe.fit(train.X, train.y)
fit_s = time.perf_counter() - t0

# 2. Score all 4,188 held-out queries in one forward pass.
t0 = time.perf_counter()
dist_full = final_pipe.predict_distribution(test.X)
pred_s = time.perf_counter() - t0
grid_full = estimator_grid(final_pipe)

row_full, pit_full = score_distribution(
    dist_full, grid_full, test.y, "Full multimodal TabPFN",
    elapsed_s=pred_s, point="median",
)
print(f"Full split fit: {fit_s:.1f} s | single pass: {pred_s:.1f} s")
show_table(pd.DataFrame([row_full]).set_index("model"), decimals=4)

# %% Plot full-split parity and PIT calibration diagnostics (Fig 6A)
# Compute medians and 68% intervals, then plot parity and calibration curves.
pdfs_full = dist_full.on_grid(grid_full)
med_full = metrics.grid_point_estimate(grid_full, pdfs_full, "median")
lo_full, hi_full = dist_full.interval(0.68).T

plot_full_split_diagnostics(test.y, med_full, pit_full)

# %% [markdown]
# `Figure 6B` inspects the four held-out films carrying the widest 68% credible
# intervals so you can see whether ambiguous posters or missing text drove
# broader uncertainty.

# %% Inspect the four most uncertain test films and reclaim VRAM (Fig 6B)
# Plot PDFs for the widest 68% intervals and free GPU checkpoints.
plot_uncertain_films(test.X, test.y, grid_full, pdfs_full, lo_full, hi_full)
release_models(globals(), ["final_pipe"])

# %% [markdown]
# ### 6B. Astronomy Bridge I: Dynamic Range on Galaxy Cutouts
#
# Frozen vision encoders work well on 8-bit movie posters, yet raw astronomical
# cutouts expose their limits. Defining normalized residual
# $e_i = (\hat{z}_i - z_i)/(1 + z_i)$ and scatter
# $\sigma_{\mathrm{NMAD}} = 1.4826\,\mathrm{median}(|e_i - \mathrm{median}(e_i)|)$,
# image-only models in our companion SDSS photo-$z$ benchmark stall around
# $\sigma_{\mathrm{NMAD}} \approx 0.021$ to $0.027$ ($\approx 0.025$ for
# unclipped DINOv2). Pairing frozen Zoobot with catalog photometry reaches
# $\approx 0.014$, and training a domain CNN bottleneck reaches $\approx 0.011$.
#
# %% [markdown]
# Astronomical cutouts span orders of magnitude in flux between bright cores
# and faint outskirts. Figure 6C contrasts `lazy.image.Pretrained`'s two modes on
# 20 synthetic `64x64x3` $gri$ galaxies:
#
# - **`stretch="item"` (default):** Rescales each galaxy independently to its 1st
#   and 99th flux percentiles and appends 6 per-band `("low", "high")` bounds so
#   brightness stays visible to the TFM.
# - **`stretch="context"`:** Fits one shared 1st to 99th box across training
#   cutouts (`zoobot_ctx.bounds_`), clipping bright cores (`zoobot_ctx.clipped_`).
#
# Once labeled samples reach $N \gtrsim 3{,}000$ and flux drives signal, switch
# to `lazy.encoders.Network` + `lazy.encoders.Supervised`.

# %% Visualize per-galaxy item stretch vs. clipped context stretch (Fig 6C)
# Generate 20 synthetic 64x64x3 gri cutouts across 3 dex and plot stretches.
syn_cutouts, syn_peaks = make_synthetic_galaxy_cutouts(20, rng)
ctx_stack = np.stack(syn_cutouts, axis=0)
ctx_low = np.percentile(ctx_stack, 1.0, axis=(0, 1, 2))
ctx_high = np.percentile(ctx_stack, 99.0, axis=(0, 1, 2))
plot_galaxy_stretches(syn_cutouts, ctx_low, ctx_high)

# %% [markdown]
# Checking `Zoobot`'s numeric stretch metadata table confirms how `"item"` keeps
# brightness bounds cleanly while `"context"` saturates bright cores.

# %% Check Zoobot dynamic-range metadata and clipping fractions
# Contrast per-galaxy ("item") vs. global ("context") Zoobot output bounds.
cutout_series = pd.Series(syn_cutouts, dtype=object)
zoobot_item = encoders.get_encoder(
    "image", model="zoobot-encoder-convnext_nano", stretch="item"
)
zoo_item_out = zoobot_item.fit_transform(cutout_series)

zoobot_ctx = encoders.get_encoder(
    "image", model="zoobot-encoder-convnext_nano", stretch="context"
)
zoo_ctx_out = zoobot_ctx.fit_transform(cutout_series)

print(
    f"Zoobot item shape: {zoo_item_out.shape} (640 + 6 bounds) | "
    f"context shape: {zoo_ctx_out.shape} (640 + 9 stats/clipped)"
)
print(
    "stretch='context' fraction clipped per band:",
    zoobot_ctx.clipped_.round(4),
)

zoo_df = pd.DataFrame({
    "peak_r_true": syn_peaks[:, 1],
    "item_low1": zoo_item_out[:, -5],
    "item_high1": zoo_item_out[:, -2],
    "ctx_clipped1": zoo_ctx_out[:, -2],
})
show_table(zoo_df.iloc[[0, 5, 10, 15, 19]], decimals=4)

# %% [markdown]
# ### 6C. Astronomy Bridge II: Time Series and `plasticc_ddf`
#
# `lazy` also includes `plasticc_ddf`, which holds 32,699 simulated LSST Deep
# Drilling Field transients with six 1-D light curves (`flux_u` through
# `flux_y`), host photometry, and true redshift `true_z` (~306 MB on first
# download). Set `RUN_PLASTICC = True` after the workshop to compare
# `time_statistics` against `chronos-bolt-small` under `cde_loss`.
#
# Unlike MulTaBench, `plasticc_ddf` has no fixed suite split (`split=True`
# raises an error, so split manually with `train_test_split`). `lazy.time`
# currently encodes light curves as evenly spaced 1-D arrays, leaving irregular
# cadences and flux uncertainties to hand-crafted domain features.

# %% Optional PLAsTiCC DDF light-curve benchmark (off by default)
# 1. Clear prior fitted pipelines before optional time-series download
release_models(globals(), ["final_pipe"])
RUN_PLASTICC = False

if RUN_PLASTICC:
    # 2. Load LSST DDF transients and draw a fixed-size train/test split
    pl_ds = datasets.load_dataset("plasticc_ddf")
    x_pl_tr, x_pl_te, y_pl_tr, y_pl_te = model_selection.train_test_split(
        pl_ds.X, pl_ds.y, train_size=3_000, test_size=1_000, random_state=SEED
    )

    # 3. Map the six bandpass columns to classical vs. foundation encoders
    time_cols = {c: "time" for c in pl_ds.modalities}
    stat_cols = {c: "time_statistics" for c in pl_ds.modalities}
    chronos_cols = {
        c: encoders.get_encoder("time", model="chronos-bolt-small")
        for c in time_cols
    }

    # 4. Define the tabular-only, summary-statistic, and Chronos arms
    pl_models = [
        (
            "table only",
            x_pl_tr.drop(columns=list(time_cols)),
            x_pl_te.drop(columns=list(time_cols)),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        ),
        (
            "table + time_statistics",
            x_pl_tr,
            x_pl_te,
            lazy.make_pipeline(
                lazy.Tabularizer(stat_cols, random_state=SEED),
                lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
            ),
        ),
        (
            "table + chronos-bolt-small",
            x_pl_tr,
            x_pl_te,
            lazy.make_pipeline(
                lazy.Tabularizer(chronos_cols, random_state=SEED),
                lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
            ),
        ),
    ]

    # 5. Fit, score full predictive densities, and release GPU state
    pl_rows = []
    for pl_label, xtr, xte, pl_clf in pl_models:
        t0 = time.perf_counter()
        pl_clf.fit(xtr, y_pl_tr)
        dist_pl = pl_clf.predict_distribution(xte)
        row_pl, _ = score_distribution(
            dist_pl,
            estimator_grid(pl_clf),
            y_pl_te,
            pl_label,
            elapsed_s=time.perf_counter() - t0,
            point="median",
        )
        pl_rows.append(row_pl)
    show_table(pd.DataFrame(pl_rows).set_index("model"), decimals=4)
    release_models(globals(), ["pl_clf", "pl_models"])

# %% [markdown]
# **Explore 3 (5 min, *Optional Skip B*): Benchmark Another MulTaBench Table**
#
# Swap `EX_MTB_DATASET` between text-plus-table datasets
# (`"multabench_chocolate_bar_ratings"`, 1,795 rows of structured maker and bean
# notes, or `"multabench_rotten_tomatoes"`) and product photos
# (`"multabench_mango_mass"`, 546 rows) to test whether `Tabularizer` fusion beats
# tabular columns alone and see which modality drives `groups_by` in Figure 6D.

# %% Explore 3: benchmark another MulTaBench table
# Clear prior models and run the shared MulTaBench comparison helper.
release_models(globals(), ["final_pipe", "m_tab_ex", "m_mm_ex"])
EX_MTB_DATASET = "multabench_chocolate_bar_ratings"

ex_summary, m_mm_ex, te_ex = benchmark_multabench_dataset(
    EX_MTB_DATASET, seed=SEED
)
show_table(ex_summary, decimals=4)

# %% [markdown]
# > **Reading Figure 6D:** Group predictors by modality and check whether
# > `"text"` or `"tabular"` accounts for the density improvement on this dataset.

# %% Plot modality-level permutation importance for Explore 3 (Fig 6D)
# Group predictors by modality, plot bootstrap bars, and free temporary state.
ex_groups = interp.groups_by(m_mm_ex, te_ex.X, by="modality")
ex_expl = interp.explain(
    m_mm_ex,
    te_ex.X.iloc[:300],
    te_ex.y[:300],
    metric=["crps", "nll"],
    method="permutation",
    groups=ex_groups,
    random_state=SEED,
)
ex_bar = ex_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()
release_models(globals(), ["m_mm_ex"])

# %% [markdown]
# ---
# ## 7. Wrapping Up
#
# Frozen pretrained embeddings work well once you check their geometry and balance
# how they enter the tabular context. On Letterboxd, equal-variance scaling in
# `Tabularizer` keeps wide embeddings from crowding out tabular features, weighted
# pooling (`weights=[1, 2]`) edges ahead of the pretrained arm alone, and
# `AdaptiveReducer` recovers nonlinear target signal at tight column budgets
# without tuning the encoder backbone.
#
# **Checklist before trusting a multimodal `lazy` pipeline:**
# - **Inspect embeddings before modeling:** Check cosine concentration against $1/\sqrt{d}$, plot variance scree across PCs, and run a fast $k$-NN probe so you know where the signal sits.
# - **Balance modalities before tuning ensembles:** Use `Tabularizer` with `weights="equal"`, sweep `n_columns`, try `AdaptiveReducer` (`reducer="mlp"`) at tight budgets, and weight ensemble members (`weights=[1, 2]` on Letterboxd) when one arm leads.
# - **Audit domain physics and attribution shapes:** Verify uniform pixel shapes before query-gradient `plot_row`, use `groups_by` and `explain_context(..., through_encoders=False)` for cheap context attribution, and switch to `stretch` metadata or `encoders.Network` + `Supervised` on astronomical images once $N \gtrsim 3{,}000$.
#
# %% [markdown]
# ### Day 2 API Reference
#
# Keep these six entry points handy when adapting `lazy` to your own multimodal
# tables:
#
# | Call | Purpose |
# |---|---|
# | `encoders.get_encoder("image" / "text" / "time")` | Pretrained or classical encoder with disk embedding cache |
# | `lazy.Tabularizer(modalities, n_columns=120, weights="equal")` | Equal-variance PCA fusion of items + table |
# | `encoders.AdaptiveReducer(n_steps=40)` (`reducer="mlp"`) | Episodic projection + residual MLP trained through frozen TFM (`transforms=("none",), outlier_threshold=None`) |
# | `interp.groups_by(pipe, X, by="modality")` | Group attributions by `"image"`, `"text"`, `"time"`, and `"tabular"` |
# | `plotting.plot_row(...)` / `ctx.plot_neighbors(...)` | Pixel patches, shaded tokens, tabular bars, and influential context strips |
# | `encoders.Network(cnn, train=encoders.Supervised())` | Wrap and train a custom domain PyTorch backbone inside `Tabularizer` |
#
# Additional examples for custom PyTorch encoders, time series, and multimodal
# benchmarks are collected in the
# [lazy encoders guide](https://lazy-tfm.readthedocs.io/en/latest/guide/encoders.html).
