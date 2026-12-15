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
# Yesterday we treated tabular foundation models (TFMs) on purely numerical
# and categorical columns. Scientific and commercial catalogs routinely pair
# numbers with non-tabular measurements: an image cutout, a short note or
# observer log, or a photometric time series. Today we work through two
# guiding questions:
#
# 1. **Representation and fusion (Minutes 0 to 55):** How do frozen pretrained
#    encoders, high-dimensional embedding geometry, equal-variance `Tabularizer`
#    fusion, episodic `AdaptiveReducer`, density pooling, and `bag_size` turn
#    mixed image, text, and tabular columns into calibrated conditional densities
#    $p(y \mid x)$ without fine-tuning a multimodal transformer?
# 2. **Attribution, scaling, and domain limits (Minutes 55 to 90):** How do we
#    trace multimodal predictions back to individual modalities, pixels, word
#    tokens, and training context rows, scale to full splits, and recognize when
#    astronomical flux dynamic range demands domain-trained encoders?
#
# `lazy`'s multimodal pipeline mirrors Monday's colloquium architecture: pass
# each non-tabular column through a frozen **encoder** $E$ to extract a fixed
# vector **embedding**, compress embeddings alongside the numerical table using
# `lazy.Tabularizer` to respect TFM context width limits, and feed the compact
# table to `LazyModel` or `LazyEnsembleModel`. At the end of the session, we
# connect this workflow directly to astronomical image dynamic range
# (`stretch="item"` vs. `stretch="context"`) and time-series redshift estimation
# (`plasticc_ddf`).
#
# ## Workshop Roadmap (90 Minutes)
#
# | Block | Time | Core Focus | Key Artifact |
# |---|---|---|---|
# | **0. Setup and Helpers** | 0:00 to 0:08 | Colab T4 switch, install, guards, and shared display helpers | Hardware check and plotting helpers |
# | **1. Exploring MulTaBench** | 0:08 to 0:16 | 40-table suite, Letterboxd (`poster` + 3 texts + table), missingness, `plot_rows` | **Fig 1A, Fig 1B** (`N=3,000` context) |
# | **2. Embedding Geometry** | 0:16 to 0:34 | `lazy.encoders`, disk cache, $1/\sqrt{d}$ cosine shell, PCA scree + t-SNE, 25-NN probe, **Explore 1** | **Fig 2A to 2E** (DINOv2 vs CLIP/SigLIP2) |
# | **3. `Tabularizer` & Baselines** | 0:34 to 0:46 | Equal-variance PCA fusion, single-modality and classical ablations, **Explore 2** | **Table 1, Fig 3A, Fig 3B** |
# | **4. Design Choices** | 0:46 to 1:06 | `n_columns` sweep, episodic `AdaptiveReducer`, geometric vs linear pooling, `bag_size` *(Skip A)* | **Fig 4A to 4E, Table 2** |
# | **5. Multimodal `lazy.interp`** | 1:06 to 1:20 | `groups_by(by="modality")`, end-to-end `plot_row` pixels & tokens, `plot_neighbors` | **Fig 5A to 5C** |
# | **6. Full Split & Astronomy** | 1:20 to 1:28 | Full `8,376` context run, galaxy flux `stretch` pitfalls + Zoobot, `plasticc_ddf`, **Explore 3** *(Skip B)* | **Table 3, Fig 6A to 6D** |
# | **7. Recap & Next Steps** | 1:28 to 1:30 | Core Day 2 takeaways and multimodal `lazy` quick reference | Reference summary |
#
# Cells labeled **Explore** are short 5-minute hands-on checks. Predict what
# will happen before running each one, edit the uppercase `EX_*` settings,
# and inspect both the table and accompanying figure.

# %% [markdown]
# ## 0. Setup, Hardware Check, and Helpers
#
# On Google Colab, select *Runtime -> Change runtime type -> T4 GPU* before
# running the first cell. A free T4 provides 15 GB of VRAM, which fits every
# live run cleanly while encoder disk caching keeps repeated ablations fast
# (`scikit-learn<1.10` is pinned for `tabpfn 10.3.0` compatibility; first-time
# checkpoint downloads fetch ~88 MB for DINOv2-small, ~134 MB for E5-small,
# ~599 MB for CLIP in Explore 1, and ~60 MB for Zoobot). If Colab prompts to
# restart after `%pip` installs `scikit-learn<1.10`, or if you re-run Cell 1
# after hitting a setup error, select *Runtime -> Restart session* and run
# from the next cell (**Imports**) downward so `SCIPY_ARRAY_API=1` stays set
# before `scipy` or `sklearn` load.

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
from tabpfn import utils as tabpfn_utils
import torch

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
# Helper functions share the same scoring convention (`cde_loss` lower is
# better, matching Day 1), safe model cleanup (`release_models`), single-pass
# `score_distribution`, and Okabe-Ito visualizations across all seven sections.
# The helper cell below starts collapsed in Colab (click *Show code* to open).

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
        ("Geometric pool", "#D55E00", "-", 1.8),
        ("Linear pool", "#009E73", "-", 1.6),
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


def benchmark_multabench_dataset(
    dataset_name: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, object, object]:
    """Compares table-only vs. multimodal TabPFN on a MulTaBench split.

    Args:
        dataset_name: Registered ``multabench_*`` dataset identifier.
        seed: Random seed passed to ``Tabularizer`` and ``LazyModel``.

    Returns:
        Tuple ``(summary_df, mm_pipe, test_ds)`` with indexed scores, the
        fitted multimodal pipeline, and the loaded test dataset.
    """
    tr_ex, te_ex = datasets.load_dataset(dataset_name, split=True)
    ex_items = {
        col: IMAGE_ENCODER if kind == "image" else kind
        for col, kind in tr_ex.modalities.items()
    }
    x_tab_tr = tr_ex.X.drop(columns=list(ex_items)).select_dtypes(
        exclude=["datetime", "datetimetz"]
    ).copy()
    x_tab_te = te_ex.X[x_tab_tr.columns].copy()
    cat_cols = x_tab_tr.select_dtypes(include=["object", "string"]).columns
    x_tab_tr = x_tab_tr.astype({c: "category" for c in cat_cols})
    x_tab_te = x_tab_te.astype({c: x_tab_tr[c].dtype for c in cat_cols})

    rows = []
    if x_tab_tr.shape[1] > 0:
        m_tab = lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed)
        m_tab.fit(x_tab_tr, tr_ex.y)
        row_tab, _ = score_distribution(
            m_tab.predict_distribution(x_tab_te),
            estimator_grid(m_tab),
            te_ex.y,
            f"{dataset_name}: table",
            point="median",
        )
        rows.append(row_tab)
        del m_tab
        free_gpu_memory()

    mm_pipe = lazy.make_pipeline(
        lazy.Tabularizer(ex_items, random_state=seed),
        lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed),
    ).fit(tr_ex.X, tr_ex.y)
    row_mm, _ = score_distribution(
        mm_pipe.predict_distribution(te_ex.X),
        estimator_grid(mm_pipe),
        te_ex.y,
        f"{dataset_name}: multimodal",
        point="median",
    )
    rows.append(row_mm)
    return pd.DataFrame(rows).set_index("model"), mm_pipe, te_ex

# %% [markdown]
# ---
# ## 1. Multimodal Data and Exploring MulTaBench
#
# [MulTaBench](https://arxiv.org/abs/2605.10616) (Arazi et al. 2026) packages 40
# multimodal regression tables (20 image + table, 20 text + table) with fixed
# train/test splits. We focus on `multabench_letterboxd_movies` because it pairs
# four distinct data types simultaneously:
#
# - **1 image column (`poster`):** 8-bit RGB film poster paths (100% present).
# - **3 text columns:** `name` (title, 100% present), `tagline` (~64% missing),
#   and `themes` (~82% missing), resembling incomplete multi-survey catalogs in
#   observational astronomy.
# - **2 categorical columns:** `Primary language` and `Spoken language`.
# - **21 numeric and binary columns:** release year (`date`), runtime
#   (`minute`), and 19 binary genre indicators (`genre_*`).
#
# The target $y \in [0.5, 5.0]$ is each film's community mean star rating.
# Loading with `split=True` downloads the table and poster archive (~400 MB on
# first run) and returns split 0 (`8,376` training films, `4,188` test films).
# Notice in Figure 1A how starkly completeness varies across columns before we
# inspect six film strips (`Figure 1B`) rendered via `lazy.plotting.plot_rows`.

# %% Browse MulTaBench suites without downloading data
catalog = datasets.list_datasets()
mtb = catalog[catalog.index.str.startswith("multabench_")][
    ["n_rows", "n_features", "target", "description"]
]
print(f"Total MulTaBench datasets in lazy: {len(mtb)}")
show_table(mtb.sort_values("n_rows").head(12), decimals=0)

# %% Load Letterboxd movies and inspect modality completeness (Fig 1A)
train, test = datasets.load_dataset("multabench_letterboxd_movies", split=True)
print(train.description)
print(
    f"Train: {len(train):,} films | Test: {len(test):,} films | "
    f"Modalities: {train.modalities}"
)

stat_cols = [*train.modalities.keys(), "date", "minute"]
missing_stats = pd.DataFrame({
    "dtype": train.X.dtypes.astype(str),
    "train_pct": (100.0 * train.X.notna().mean()).round(1),
    "test_pct": (100.0 * test.X.notna().mean()).round(1),
})
show_table(missing_stats.loc[stat_cols], decimals=1)
plot_missingness(train.X, test.X, stat_cols)

# %% [markdown]
# Rather than writing ad-hoc plotting loops for mixed images and text,
# `lazy.plotting.plot_rows` draws compact strips (thumbnails up to 256 px,
# wrapped strings, and formatted tabular values beside targets). Pass
# `targets=` matching `len(rows)`, not the entire table (`Figure 1B`).

# %% Render 6 multimodal catalog strips using lazy.plotting.plot_rows (Fig 1B)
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
# For interactive speed across Sections 2 through 5 on T4, we draw a
# deterministic subsample (`3,000` training context films, `1,000` test query
# films), then evaluate on all `8,376` training films in Section 6A.

# %% Draw working subsample for interactive experiments
N_CONTEXT = 3_000
N_TEST = 1_000

ctx_pos = rng.choice(len(train), size=N_CONTEXT, replace=False)
qry_pos = rng.choice(len(test), size=N_TEST, replace=False)
X_ctx = train.X.iloc[ctx_pos].reset_index(drop=True)
y_ctx = train.y[ctx_pos]
X_qry = test.X.iloc[qry_pos].reset_index(drop=True)
y_qry = test.y[qry_pos]
# This notebook's text describes DINOv2-small, so pin it rather than rely
# on lazy's default image network, which may change.
IMAGE_MODEL = "dinov2-with-registers-small"
IMAGE_ENCODER = encoders.get_encoder("image", model=IMAGE_MODEL)
MODALITIES = {
    col: IMAGE_ENCODER if kind == "image" else kind
    for col, kind in train.modalities.items()
}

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
# satisfies scikit-learn's `TransformerMixin` contract: `transform` maps a
# column of raw items (file paths, image arrays, strings, or 1-D series) into a
# `float64` matrix of shape `(n_items, d_out)`, emitting all-`NaN` rows where
# an item is missing.
#
# `lazy`'s built-in pretrained and classical encoders span three modalities:
#
# - **Image (`"image"`; this notebook pins `dinov2-with-registers-small`
#   as `IMAGE_MODEL`, $d=384$):** plus
#   `dinov2-large` ($1024$), `siglip2-base-patch16-224` ($768$),
#   `clip-vit-base-patch16` ($512$), and galaxy morphology backbone
#   `zoobot-encoder-convnext_nano` ($640$), alongside weight-free
#   `"image_statistics"` ($24$) and `"image_pixels"`.
# - **Text (`"text"` -> `e5-small-v2`, $d=384$):** plus `bge-small-en-v1.5`,
#   `all-MiniLM-L6-v2`, `gte-modernbert-base`, and `Qwen3-Embedding-0.6B`,
#   alongside classical `"text_hashing"` and `"text_statistics"`.
# - **Time series (`"time"` -> `chronos-t5-tiny`, $d=256$):** plus
#   `chronos-bolt-small`, `chronos-2`, `timesfm-2.5-200m`, and weight-free
#   `"time_statistics"` and `"time_spectrum"`.
#
# Note two details when running `image.Pretrained`: first, non-8-bit float
# cutouts trigger `stretch` and append bound metadata (`low0..high2` under
# `"item"`), whereas 8-bit film posters simply append fixed `[0, 255]` bounds
# (`384 + 6 = 390` columns) that we filter out below when examining pure DINOv2
# geometry; second, `lazy` caches embeddings to disk by encoder version and
# preprocessing settings so repeated ablations reload in milliseconds.

# %% Inspect registered encoders and compute cached DINOv2 poster embeddings
for mod in ("image", "text", "time"):
    print(f"{mod:5s} encoders:", encoders.list_encoders(mod))

image_encoder = encoders.get_encoder("image", model=IMAGE_MODEL)
t0 = time.perf_counter()
poster_full = image_encoder.fit_transform(X_ctx["poster"])
cold_s = time.perf_counter() - t0

t0 = time.perf_counter()
_ = image_encoder.transform(X_ctx["poster"])
warm_s = time.perf_counter() - t0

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
# Because embedding norms vary with contrast, normalizing each vector onto the
# unit hypersphere $\hat{e}_i = e_i / \lVert e_i \rVert_2 \in \mathbb{S}^{d-1}$
# lets cosine similarity measure semantic alignment directly:
#
# $$\cos\theta_{ij} = \hat{e}_i \cdot \hat{e}_j = 1 - \frac{1}{2}\bigl\lVert \hat{e}_i - \hat{e}_j \bigr\rVert_2^2.$$
#
# **Null concentration benchmark:** If $u, v \in \mathbb{S}^{d-1}$ are drawn
# independently and isotropically, $\mathbb{E}[u \cdot v] = 0$ and
# $\mathrm{Var}(u \cdot v) = d\,(1/d)^2 = 1/d$. Thus in $d = 384$ dimensions,
# two random directions almost always sit within $\sigma = 1/\sqrt{384} \approx 0.051$
# of orthogonal. In Figure 2A, the blue histogram of empirical DINOv2 poster pairs
# shifts right and widens far beyond the dashed isotropic null curve, while
# Figure 2B displays the query film beside its top-5 visual cosine neighbors.

# %% Check high-dimensional cosine concentration and nearest posters (Fig 2A, 2B)
plot_cosine_concentration(poster_emb, max_rows=500)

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
# Why not compress all 384 DINOv2 coordinates down to two dimensions and pass
# two columns into TabPFN? Figure 2C evaluates that question across three views:
#
# - **Left (Cumulative variance scree):** Orange markers highlight variance
#   retained at 2, 30, 60, and 120 principal components; two directions discard
#   most visual structure.
# - **Center and Right (2-D PCA vs. 2-D t-SNE colored by star rating):** Smooth
#   stylistic clusters appear under nonlinear t-SNE while high and low ratings
#   spread across many directions, showing why `Tabularizer` keeps dozens of PCs.

# %% Scree plot alongside 2-D PCA and t-SNE maps of poster embeddings (Fig 2C)
n_pca_comp = min(120, len(poster_emb) - 1)
pca_120 = decomposition.PCA(n_components=n_pca_comp, random_state=SEED)
pcs = pca_120.fit_transform(poster_emb)
cum_var = np.cumsum(pca_120.explained_variance_ratio_)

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
# Text embeddings behave identically via `e5-small-v2` (`384` normalized
# dimensions). Before fitting a TFM, a fast cosine $k$-NN regression probe
# tests how much raw target signal sits directly in each embedding space
# (`Figure 2D`), while verifying how `lazy` maps missing `tagline` rows cleanly
# to `NaN` rows without failing.

# %% Embed film taglines and run cosine k-NN signal probe (Fig 2D)
text_encoder = encoders.get_encoder("text")
has_tagline = X_ctx["tagline"].notna().to_numpy()
tagline_emb = text_encoder.fit_transform(X_ctx["tagline"])

valid_rows = np.flatnonzero(has_tagline)
valid_embs = tagline_emb[valid_rows]
first_valid = int(valid_rows[0])
k_txt_nn = min(4, len(valid_rows) - 1)
nn_rel, nn_t_sim = cosine_neighbors(valid_embs, 0, k=k_txt_nn)
print(f"Query tagline: {X_ctx['tagline'].iloc[first_valid]!r}")
for r_rel, sim_v in zip(nn_rel, nn_t_sim, strict=True):
    r_abs = int(valid_rows[r_rel])
    print(f"  cos={sim_v:.3f} | {X_ctx['tagline'].iloc[r_abs]!r}")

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
# **Explore 1 (5 min): Vision vs. Vision-Language Embeddings (`clip` vs `siglip2`)**
#
# - **Predict first:** DINOv2 learns purely from image structure, whereas CLIP
#   (`clip-vit-base-patch16`) and SigLIP 2 (`siglip2-base-patch16-224`) align
#   images with text captions. Does switching `EX_IMAGE_MODEL` pull neighbors
#   matched by poster typography/title cues or visual composition (`Figure 2E`)?
# - **Edit & Run:** Swap `EX_IMAGE_MODEL`, keeping `EX_QUERY_ROW = 0` to
#   compare directly against Figure 2B (or change `EX_QUERY_ROW` to inspect
#   another film).
# - **Check:** Compare both cosine similarity magnitudes and retrieved film
#   genres across encoders.

# %% Explore 1: swap image encoder and inspect retrieved semantic neighbors (Fig 2E)
EX_IMAGE_MODEL = "clip-vit-base-patch16"  # Try "siglip2-base-patch16-224".
EX_QUERY_ROW = 0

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
# 23 tabular columns yields $1{,}565$ raw features. That width slows row/column
# attention and lets high-dimensional embedding variance drown compact tabular
# cues like release year (`date`) and runtime (`minute`).
#
# `lazy.Tabularizer` prevents high-dimensional domination via variance-equalized
# cross-source PCA:
#
# 1. Each source (every encoded item column $k \in \{0, \dots, K-1\}$, plus the
#    tabular remainder with each $c$-category one-hot column, $c > 1$, scaled
#    by $1/\sqrt{c-1}$) is standardized independently.
# 2. Separate PCA yields eigenvalues $\{\lambda_{ki}\}$ for source $k$ across
#    its $m_k$ varying columns.
# 3. `Tabularizer` ranks principal components across all sources jointly via
#    $$s_{ki} = \frac{v_k}{m_k}\,\lambda_{ki}.$$
#    Under `weights="equal"` (default), $v_k = 1$ gives every source equal prior
#    variance budget regardless of dimensionality (assigning each first varying
#    PC score $+\infty$ so no modality gets starved), keeping the top `n_columns`
#    (default `120`) components for `LazyModel`. Missing items stay `NaN` in
#    their own PCs while tabular missing cells map to `0`.
#
# Using a single `predict_distribution()` pass inside `evaluate_multimodal`, we
# pit frozen neural networks against the tabular catalog alone and weight-free
# **classical encoders** (`image_statistics` and `text_hashing`) in `Table 1` and
# `Figure 3A` (all scores follow Day 1's convention where lower `cde_loss`,
# `crps`, `nll`, and `rmse` are better).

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


text_cols = {c: kind for c, kind in MODALITIES.items() if kind == "text"}
classical_map = {
    c: ("text_hashing" if kind == "text" else "image_statistics")
    for c, kind in MODALITIES.items()
}

# %% Fit tabular, single-modality, classical, and neural arms (Table 1, Fig 3A)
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
plot_modality_ablation(
    ablation_df, "Pretrained vs. classical multimodal fusion"
)

# %% [markdown]
# **Explore 2 (5 min): Individual Text Columns and Variance Weighting**
#
# - **Predict first:** Does `name` (100% present) beat `tagline` (~64% missing)
#   and `themes` (~82% missing), and does equal-variance weighting
#   (`weights="equal"`) outperform raw dimension-proportional weighting
#   (`weights=None`)?
# - **Edit & Run:** Add or reorder `EX_ARMS` and run to compare both the
#   summary table and `Figure 3B`.
# - **Check:** Compare `crps` and `nll` between `all_equal_wt` and `all_width_wt`.

# %% Explore 2: test individual text columns and weighting rules (Fig 3B)
EX_ARMS = {
    "name_only": ({"name": "text"}, {"weights": "equal"}),
    "tagline_only": ({"tagline": "text"}, {"weights": "equal"}),
    "themes_only": ({"themes": "text"}, {"weights": "equal"}),
    "all_equal_wt": (MODALITIES, {"weights": "equal"}),
    "all_width_wt": (MODALITIES, {"weights": None}),
}
ex_ablation = pd.DataFrame({
    label: evaluate_multimodal(col_map, **kw)
    for label, (col_map, kw) in EX_ARMS.items()
}).T.drop(columns=["model"])
show_table(ex_ablation, decimals=4)
plot_modality_ablation(ex_ablation, "Text column & variance-weighting ablation")

# %% [markdown]
# ---
# ## 4. Design Choices: Budget, Adaptive Reducer, Ensembles, and Bagging
#
# With cached embeddings on disk, fitting new pipelines takes only seconds per
# run. Below we examine four core architectural design levers in `lazy`.
#
# ### 4A. The Column Budget (`n_columns`)
#
# In-context row/feature attention costs grow with table width, whereas trailing
# principal components eventually inject noise. Sweeping `n_columns` across
# `(16, 30, 60, 120)` exposes the accuracy vs. width sweet spot (`Figure 4A`:
# left shows CRPS in blue; right shows RMSE in vermilion dashed).

# %% Sweep Tabularizer total column budget (Fig 4A)
BUDGET_WIDTHS = (16, 30, 60, 120)
budget_rows = []
for n_col in BUDGET_WIDTHS:
    row_b = evaluate_multimodal(MODALITIES, n_columns=n_col)
    row_b["n_columns"] = n_col
    budget_rows.append(row_b)

budget_df = pd.DataFrame(budget_rows).set_index("model")
budget_df.index = [f"n_columns={c}" for c in BUDGET_WIDTHS]
show_table(budget_df, decimals=4)
plot_budget_sweep(budget_df)

# %% [markdown]
# ### 4B. Episodic Adaptive Reducer (`AdaptiveReducer`)
#
# Unsupervised PCA keeps directions of maximal variance across embeddings, which
# need not correlate best with the target $y$. `encoders.AdaptiveReducer`
# freezes the centering offset $c$, pretrained encoders, and TFM weights,
# initializes a block-sparse linear projection $W$ at PCA and residual weights
# at $(B, b) = (0, 0)$ so step 0 equals exact PCA, and jointly optimizes
# $\theta = (W, A, a, B, b)$ under Adam:
#
# $$f_\theta(z, t, m) = (W[z, t] - c) + B \tanh(Ax + a) + b,$$
#
# where $x = [z, t, m]$ concatenates standardized embeddings $z$, standardized
# tabular columns $t$, and a binary missingness mask $m \in \{0, 1\}^K$
# (using shorthand `reducer="mlp"` selects default hyperparameters).
# Inside `LazyPipeline.fit`, each Adam episode draws `query_size=256` training
# queries $Q$ against cached support rows $S$ (`block_dropout=0.1` simulates
# missing items) and minimizes the frozen TFM's proper score on $Q$ (NLL for
# TabPFN, CRPS for TabICL). We set `n_steps=40, validate_every=5, patience=4`
# (`n_estimators=2`) so early stopping can trigger cleanly on T4 while leaving
# step 0 eligible (`best_step_`). Because $f_\theta$ shifts context coordinates
# during training, the downstream `LazyModel` requires `transforms=("none",)`
# and `outlier_threshold=None`, and all non-item tabular columns must be numeric
# (`float64` compatible). Figure 4B pairs the episode train/validation curve
# (`#0072B2` train, `#D55E00` validation, black dashed `best_step`) beside
# held-out test CRPS bars (gray PCA-16 vs. teal Adaptive MLP).

# %% Fit PCA-16 baseline on the numeric-remainder slice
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
row_mlp16, _ = score_distribution(
    adaptive_pipe.predict_distribution(X_qry_num),
    estimator_grid(adaptive_pipe), y_qry,
    f"Adaptive MLP (step {adaptive_pipe[0].best_step_})",
    elapsed_s=time.perf_counter() - t0, point="median",
)
comp_reducer_df = pd.DataFrame([row_pca16, row_mlp16]).set_index("model")
show_table(comp_reducer_df, decimals=4)
plot_reducer_history(
    pd.DataFrame(adaptive_pipe[0].history_),
    adaptive_pipe[0].best_step_, comp_reducer_df,
)

# %% [markdown]
# ### 4C. Density Ensembles (`LazyEnsembleModel`: Geometric vs. Linear Pooling)
#
# Classical hash/statistics pipelines and pretrained transformer pipelines view
# complementary features. `LazyEnsembleModel` pools full predicted densities
# under two primary rules:
#
# - **Geometric pooling (`pooling="geometric"`, default):**
#   $$p_{\text{geo}}(y) \propto \prod_k \bigl(p_k(y) + \epsilon\bigr)^{w_k},$$
#   multiplying densities to sharpen consensus peaks.
# - **Linear mixture pooling (`pooling="linear"`):**
#   $$p_{\text{lin}}(y) = \sum_k w_k\, p_k(y),$$
#   preserving uncertainty across distinct hypotheses (and ideal for test-time
#   rotation/flip averaging with `lazy.augment.Dihedral`).
#
# Notice we unpack the fitted single arms directly from `ens_geo.named_estimators_`
# instead of refitting identical pipelines separately, evaluate all four with
# one `predict_distribution()` call each (`Table 2`), check joint calibration
# (`Figure 4C`), and inspect two zoomed test film PDFs (`Figure 4D`).

# %% Fit classical + pretrained geometric and linear ensembles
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
        members, pooling=pooling_rule, random_state=SEED
    )


ens_geo = build_pool("geometric").fit(X_ctx, y_ctx)
ens_lin = build_pool("linear").fit(X_ctx, y_ctx)
pipe_classical, pipe_pretrained = ens_geo.named_estimators_.values()

# %% Score all four arms on a shared grid and plot PDFs (Table 2, Fig 4C, 4D)
ens_rows, ens_pit, ens_pdfs = [], {}, {}
common_grid = ens_geo.grid_
film_idx = [0, 1]
for label, est in [
    ("Classical", pipe_classical),
    ("Pretrained", pipe_pretrained),
    ("Geometric pool", ens_geo),
    ("Linear pool", ens_lin),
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
plot_calibration_trio(ens_pit)
plot_ensemble_pdfs(
    common_grid, ens_pdfs, y_qry[film_idx],
    list(X_qry["name"].iloc[film_idx]),
)

# %% [markdown]
# ### 4D. Context Bagging (`bag_size`) *(Optional Skip A)*
#
# Full self-attention grows quadratically with context size across ensemble
# members. Passing `bag_size` samples a random subset of context rows without
# replacement per ensemble member (`n_estimators` bags total), cutting runtime
# while adding ensemble diversity (`Figure 4E`).

# %% Test runtime vs accuracy trade-off of context bagging (Fig 4E)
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
plot_bag_tradeoff(bag_df)

# %% [markdown]
# ---
# ## 5. Multimodal Visualization and Interpretability
#
# Day 1's `lazy.interp` tools transfer directly onto multimodal `LazyPipeline`
# objects:
#
# - `interp.stages(pipe)` inspects traversable pipeline boundaries (`"input"`,
#   `"tabularizer['poster']"`, `"tabularizer[*]"`, `"tabularizer"`).
# - `interp.groups_by(pipe, X, by="modality")` partitions raw columns into
#   `"tabular"`, `"image"`, and `"text"` so permutation importance measures the
#   gain contributed by each modality (`Figure 5A`).
# - **End-to-end differentiable pixel and token cards (`plotting.plot_row`):**
#   When the final `LazyModel` uses `transforms=("none",)` and
#   `outlier_threshold=None` on numeric remainder columns, autograd propagates
#   through TabPFN (cached constant context), PCA, DINOv2 pixel patches, and E5
#   word tokens (`Figure 5B`). Because `image.Pretrained` builds its pixel-wise
#   context-mean baseline over uniform image shapes (and Letterboxd mixes 15
#   posters sized `(230, 344)` into 12,549 sized `(230, 345)`), we filter
#   `X_ctx_grad` and `demo_row` to `(230, 345)` posters and call
#   `explain(..., method="gradient")` **one row at a time** (`iloc[[demo_row]]`)
#   to keep autograd VRAM small. Setting `through_encoders=False` in
#   `explain_context` differentiates at cached embeddings rather than keeping
#   thousands of raw context posters in VRAM (`Figure 5C`).

# %% Reclaim VRAM, inspect stages, and attribute scores by modality (Fig 5A)
release_models(
    globals(),
    ["ens_geo", "ens_lin", "pipe_classical", "pipe_pretrained",
     "pca_16_num", "adaptive_pipe", "bag_pipe"],
)

base_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
).fit(X_ctx, y_ctx)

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
print("Modality-level permutation importance (positive = improves score):")
show_table(mod_expl.importance(), decimals=4)
mod_plot = mod_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

# %% [markdown]
# Now we release `base_pipe`, fit a smooth numeric-remainder pipeline
# `grad_pipe` (`N_GRAD_CTX = 300`, `n_columns=30`, `n_estimators=2`,
# `mixed_precision=False`) sized cleanly for 15 GB T4 VRAM during uncached
# context backpropagation, and draw two diagnostic exhibits on a held-out film
# whose poster and text columns are populated:
#
# - **Figure 5B (`plotting.plot_row`):** Top summary bars decompose positive
#   (solid), negative (hatched), and net (dark tick) modality impacts; lower
#   panels shade $14\times 14$-pixel image patches, E5 word/token boxes, and
#   tabular feature bars in diverging positive/negative colors.
# - **Figure 5C (`ctx_expl.plot_neighbors`):** Compares the same film against
#   up to three positive and three negative training context films (up to six
#   neighbor strips total). Notice `lazy` warns under TabPFN v3.5 that context
#   ranks have zero gradient, so gradient attributions trace continuous values
#   while exact leave-one-out (`method="loo"`) captures rank effects too.

# %% Fit differentiable multimodal pipeline on uniform-size posters
release_models(globals(), ["base_pipe"])
N_GRAD_CTX = 300
uniform_ctx = X_ctx_num["poster"].map(has_poster_size).to_numpy()
X_ctx_grad = X_ctx_num[uniform_ctx].iloc[:N_GRAD_CTX].reset_index(drop=True)
y_ctx_grad = y_ctx[uniform_ctx][:N_GRAD_CTX]

grad_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, n_columns=30, random_state=SEED),
    lazy.LazyModel(
        "tabpfn", n_estimators=2, transforms=("none",),
        outlier_threshold=None, mixed_precision=False, random_state=SEED,
    ),
).fit(X_ctx_grad, y_ctx_grad)

# %% Render end-to-end pixel and token attribution card (Fig 5B)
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
row_expl = interp.explain(
    grad_pipe, X_qry_num.iloc[[demo_row]], y_qry[demo_row : demo_row + 1],
    X_ctx_grad, y_ctx_grad, metric="mean", method="gradient",
)
card = plotting.plot_row(
    row_expl, 0, X=X_qry_num.iloc[[demo_row]], model=grad_pipe, patch=14,
)
print(card.caption)
show_table(card.summary, decimals=4)
plt.show()
free_gpu_memory()

# %% Attribute query prediction to training context films (Fig 5C)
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
# ### 6A. Fitting Every Training Film (`8,376` Context -> `4,188` Queries)
#
# Clearing earlier models first, we fit `final_pipe` (`n_estimators=4`) across
# all `8,376` training films, score all `4,188` queries in a **single**
# `predict_distribution()` forward pass (`Table 3`), verify full-split median
# agreement and calibration (`Figure 6A`: left median vs. truth, center PIT
# histogram, right empirical coverage), and inspect the four test films
# receiving the widest 68% credible intervals (`Figure 6B`).

# %% Fit full-split multimodal TabPFN and score 4,188 queries (Table 3)
release_models(globals(), ["base_pipe", "grad_pipe"])

final_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
)
t0 = time.perf_counter()
final_pipe.fit(train.X, train.y)
fit_s = time.perf_counter() - t0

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

# %% Plot full-split diagnostics, uncertain films, and reclaim VRAM (Fig 6A, 6B)
pdfs_full = dist_full.on_grid(grid_full)
med_full = metrics.grid_point_estimate(grid_full, pdfs_full, "median")
lo_full, hi_full = dist_full.interval(0.68).T

plot_full_split_diagnostics(test.y, med_full, pit_full)
plot_uncertain_films(test.X, test.y, grid_full, pdfs_full, lo_full, hi_full)
release_models(globals(), ["final_pipe"])

# %% [markdown]
# ### 6B. Astronomy Bridge I: Dynamic Range on Galaxy Cutouts
#
# Why do frozen vision encoders work well out of the box on 8-bit posters yet
# stall near **image-only** normalized median absolute deviation scatter
# $\sigma_{\mathrm{NMAD}} = 1.4826\,\mathrm{median}(|e_i - \mathrm{median}(e_i)|) \approx 0.021$
# to $0.027$ (where $e_i = (\hat{z}_i - z_i)/(1+z_i)$) on SDSS photometric
# redshifts without catalog photometry or a domain-trained encoder (compared
# with $\approx 0.014$ combining frozen Zoobot with catalog colors and $\approx
# 0.011$ with a trained CNN bottleneck on the same split)? Two separate
# mechanisms limit frozen cutout embeddings:
#
# 1. **Global flux clipping (`stretch="context"`):** Astronomical fluxes span
#    orders of magnitude between compact galaxy cores and faint outskirts, so
#    shared percentile scaling clips bright cores and degrades core photometry.
# 2. **Natural-image pretraining mismatch:** Even without clipping (`stretch="item"`,
#    or unclipped DINOv2 near image-only $\sigma_{\mathrm{NMAD}} \approx 0.025$),
#    generic encoders were never trained to preserve calibrated multi-band flux
#    ratios and subtle color gradients.
#
# Inspect `lazy.image.Pretrained`'s two float-cutout scaling modes on 20
# synthetic `64x64x3` $gri$ cutouts spanning three decades in flux (`Figure 6C`:
# left shows $\log_{10}$ flux, center applies `stretch="item"` per galaxy, and
# right applies `stretch="context"` globally):
#
# - **`stretch="item"` (default):** Scales each galaxy independently to its own
#   1st and 99th flux percentiles and appends `("low", "high")` per band (`6`
#   metadata columns) so overall flux and color remain visible to the TFM even
#   though the image tower sees contrast-normalized patterns.
# - **`stretch="context"`:** Fits one shared 1st to 99th percentile range
#   across all context images (`zoobot_ctx.bounds_`), preserving relative galaxy
#   brightness inside the image tower while clipping bright cores (recorded by
#   default appended `("mean", "std", "clipped")` columns and
#   `zoobot_ctx.clipped_`).
#
# Notice in the comparison table below how `zoobot-encoder-convnext_nano` tracks
# `item_high1` under `"item"` while exposing exact per-band `clipped_` saturation
# fractions under `"context"`. When labeled astronomy samples reach $N \gtrsim
# 3\text{k}$ and raw linear/asinh fluxes drive the signal, `lazy.encoders.Network`
# paired with `lazy.encoders.Supervised` trains a custom CNN bottleneck directly
# on the cutouts before handing embeddings to a frozen TFM.

# %% Synthetic galaxy cutout dynamic-range comparison + Zoobot stretch check (Fig 6C)
syn_cutouts, syn_peaks = make_synthetic_galaxy_cutouts(20, rng)
ctx_stack = np.stack(syn_cutouts, axis=0)
ctx_low = np.percentile(ctx_stack, 1.0, axis=(0, 1, 2))
ctx_high = np.percentile(ctx_stack, 99.0, axis=(0, 1, 2))
plot_galaxy_stretches(syn_cutouts, ctx_low, ctx_high)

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
# `lazy` also ships `plasticc_ddf` (`32,699` simulated extragalactic LSST Deep
# Drilling Field transients with six 1-D flux arrays `flux_u..flux_y` plus
# host galaxy photometry and true redshift `true_z`, ~306 MB cached download on
# first use). Toggle `RUN_PLASTICC = True` after the workshop to compare
# `time_statistics` against `chronos-bolt-small` under consistent `cde_loss`,
# keeping two domain constraints in mind:
#
# 1. `load_dataset("plasticc_ddf")` has no suite split (`split=True` is unsupported;
#    use `sklearn.model_selection.train_test_split`).
# 2. `lazy.time` currently treats series as evenly sampled 1-D arrays, leaving
#    irregular MJD cadences and measurement errors for domain-specific feature
#    engineering.

# %% Optional PLAsTiCC DDF light-curve benchmark (off by default)
release_models(globals(), ["final_pipe"])
RUN_PLASTICC = False

if RUN_PLASTICC:
    pl_ds = datasets.load_dataset("plasticc_ddf")
    x_pl_tr, x_pl_te, y_pl_tr, y_pl_te = model_selection.train_test_split(
        pl_ds.X, pl_ds.y, train_size=3_000, test_size=1_000, random_state=SEED
    )
    time_cols = {c: "time" for c in pl_ds.modalities}
    stat_cols = {c: "time_statistics" for c in pl_ds.modalities}
    chronos_cols = {
        c: encoders.get_encoder("time", model="chronos-bolt-small")
        for c in time_cols
    }

    pl_models = [
        ("table only", x_pl_tr.drop(columns=list(time_cols)),
         x_pl_te.drop(columns=list(time_cols)),
         lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED)),
        ("table + time_statistics", x_pl_tr, x_pl_te, lazy.make_pipeline(
            lazy.Tabularizer(stat_cols, random_state=SEED),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        )),
        ("table + chronos-bolt-small", x_pl_tr, x_pl_te, lazy.make_pipeline(
            lazy.Tabularizer(chronos_cols, random_state=SEED),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        )),
    ]
    pl_rows = []
    for pl_label, xtr, xte, pl_clf in pl_models:
        t0 = time.perf_counter()
        pl_clf.fit(xtr, y_pl_tr)
        dist_pl = pl_clf.predict_distribution(xte)
        row_pl, _ = score_distribution(
            dist_pl, estimator_grid(pl_clf), y_pl_te, pl_label,
            elapsed_s=time.perf_counter() - t0, point="median",
        )
        pl_rows.append(row_pl)
    show_table(pd.DataFrame(pl_rows).set_index("model"), decimals=4)
    release_models(globals(), ["pl_clf", "pl_models"])

# %% [markdown]
# **Explore 3 (5 min, *Optional Skip B*): Benchmark Another MulTaBench Table**
#
# - **Predict first:** Does adding encoded text (`"multabench_chocolate_bar_ratings"`,
#   1,795 rows) or product photos (`"multabench_mango_mass"`, 546 rows) beat the
#   plain tabular columns once you normalize modalities via `Tabularizer`?
# - **Edit & Run:** Change `EX_MTB_DATASET` below (also try `"multabench_rotten_tomatoes"`)
#   and inspect the score table alongside modality permutation importance bars
#   (`Figure 6D`, CRPS on left and NLL on right).
# - **Check:** Verify both whether multimodal fusion lowers CRPS and which
#   modality (`text`/`image` vs. `tabular`) dominates `groups_by`.

# %% Explore 3: benchmark another MulTaBench table and modality importance (Fig 6D)
release_models(globals(), ["final_pipe", "m_tab_ex", "m_mm_ex"])
EX_MTB_DATASET = "multabench_chocolate_bar_ratings"

ex_summary, m_mm_ex, te_ex = benchmark_multabench_dataset(
    EX_MTB_DATASET, seed=SEED
)
show_table(ex_summary, decimals=4)

ex_groups = interp.groups_by(m_mm_ex, te_ex.X, by="modality")
ex_expl = interp.explain(
    m_mm_ex, te_ex.X.iloc[:300], te_ex.y[:300],
    metric=["crps", "nll"], method="permutation",
    groups=ex_groups, random_state=SEED,
)
show_table(ex_expl.importance(), decimals=4)
ex_bar = ex_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()
release_models(globals(), ["m_mm_ex"])

# %% [markdown]
# ---
# ## 7. Recap and Multimodal Quick Reference
#
# ### Four Takeaways From Day 2
#
# 1. **High-dimensional embeddings need geometry checks:** Real frozen image
#    and text vectors depart sharply from the $1/\sqrt{d}$ isotropic shell and
#    spread predictive signal across many principal components rather than two.
# 2. **`Tabularizer` balances modalities without weight fine-tuning:** Equal-variance
#    cross-source PCA (`weights="equal"`) prevents wide embeddings from drowning
#    tabular features while propagating missing items cleanly as `NaN`s.
# 3. **Targeted adaptation and pooling sharpen densities:** `AdaptiveReducer`
#    jointly adapts its PCA-initialized linear projection and residual MLP
#    through the frozen TFM (falling back to PCA at step 0 if validation loss
#    does not improve), `LazyEnsembleModel` pools
#    complementary arms geometrically or linearly, and `groups_by` + `plot_row`
#    attribute predictions right back to pixels and tokens.
# 4. **Domain physics governs encoder choice:** Frozen vision/text backbones
#    boost natural multimodal tables right away, whereas wide astronomical flux
#    dynamic range requires checking `stretch="item"` vs. `"context"` metadata
#    and switching to `lazy.encoders.Network` + `Supervised` once labeled samples
#    reach $N \gtrsim 3\text{k}$.
#
# ### Day 2 API Reference
#
# | Call | Purpose |
# |---|---|
# | `encoders.get_encoder("image" / "text" / "time")` | Pretrained or classical encoder with disk embedding cache |
# | `lazy.Tabularizer(modalities, n_columns=120, weights="equal")` | Equal-variance PCA fusion of items + table |
# | `encoders.AdaptiveReducer(n_steps=40)` (`reducer="mlp"`) | Episodic residual MLP trained through frozen TFM (`transforms=("none",), outlier_threshold=None`) |
# | `interp.groups_by(pipe, X, by="modality")` | Group attributions cleanly into `image`, `text`, `time`, and `tabular` |
# | `plotting.plot_row(...)` / `ctx.plot_neighbors(...)` | Pixel patches, shaded tokens, tabular bars, and influential context strips |
# | `encoders.Network(cnn, train=encoders.Supervised())` | Wrap and train a custom domain PyTorch backbone cleanly inside `Tabularizer` |
#
# Further details on custom networks, time series, and multimodal benchmarks
# live in the [lazy encoders guide](https://lazy-tfm.readthedocs.io/en/latest/guide/encoders.html).
