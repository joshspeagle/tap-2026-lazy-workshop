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
#     language: python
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
# > **TL;DR:** Fold images, text fields, and light curves straight into `lazy`
# > without fine-tuning a giant multimodal model: inspect frozen encoder
# > geometry first, balance sources inside `lazy.Tabularizer`, adapt tight
# > budgets with `AdaptiveReducer`, pool backends cleanly, trace attributions to
# > raw pixels and tokens, and handle astronomical flux dynamic range.
#
# Day 1 focused on tidy numeric and categorical tables, whereas real scientific
# catalogs mix cutouts, free-form text, and time series beside numbers. Today
# we embed each non-tabular column once with frozen encoders, see how `lazy`
# allocates columns across sources, test when adaptive projections and ensemble
# pooling pay off, attribute predictions back to image patches and words, and
# examine where astronomical dynamic range breaks natural image backbones.
#
# %% [markdown]
# ## Workshop Roadmap (90 Minutes)
#
# | Block | Time | Core Focus | Key Output |
# |---|---|---|---|
# | **0. Setup** | 0:00 to 0:08 | Colab T4, install, plotting helpers | Hardware check |
# | **1. MulTaBench** | 0:08 to 0:16 | `letterboxd`, missingness, `plot_rows` | Fig 1A, Fig 1B |
# | **2. Geometry** | 0:16 to 0:34 | $1/\sqrt{d}$ shell, PCA/t-SNE, 25-NN, Explore 1 | Fig 2A to Fig 2E |
# | **3. `Tabularizer`** | 0:34 to 0:46 | Variance scaling, `table="corr"`, ablations | Fig 3A to Fig 3C, Table 1 |
# | **4. Design Choices** | 0:46 to 1:06 | `n_columns`, `AdaptiveReducer`, pooling, `bag_size` *(Skip A)* | Fig 4A to Fig 4F, Table 2 |
# | **5. `lazy.interp`** | 1:06 to 1:20 | `groups_by`, `plot_row`, `plot_neighbors` | Fig 5A to Fig 5C |
# | **6. Astronomy** | 1:20 to 1:28 | Full split, Zoobot `stretch`, `plasticc_ddf`, Explore 3 *(Skip B)* | Table 3, Fig 6A to Fig 6D |
# | **7. Recap** | 1:28 to 1:30 | Checklist and Day 2 API | Reference summary |
#
# Inside **Explore** cells, predict the result first, edit `EX_*` settings,
# and re-run to compare outputs.
#
# %% [markdown]
# ## 0. Setup, Hardware Check, and Helpers
#
# Switch your Google Colab runtime to a free T4 GPU (*Runtime -> Change runtime
# type -> T4 GPU*) before running anything. Its 15 GB of VRAM fits every
# cell when earlier models are released cleanly, and on-disk caching keeps
# repeated ablations fast once the first pass downloads Letterboxd (~400 MB),
# CLIP ViT-B/16 (~599 MB), E5-small-v2 (~134 MB), DINOv2-small (~88 MB in
# Explore 1), Zoobot (~60 MB), and the TabPFN and TabICL checkpoints.
#
# > **Side note:** If Colab prompts you to restart after `%pip` installs
# > `scikit-learn<1.10`, or if you re-run the install cell after an error, click
# > *Runtime -> Restart session* and start back at the **Pre-import guard**
# > cell so `SCIPY_ARRAY_API=1` is active before `scipy` or `sklearn` loads.
#
# %% Install lazy-tfm with backends, encoders, and MulTaBench on Colab
import os
import sys

# Required by TabPFN + scikit-learn before scipy or sklearn is imported.
os.environ["SCIPY_ARRAY_API"] = "1"

if "google.colab" in sys.modules:
    # Tracking main while upstream settles; pin verified SHA before workshop.
    # %pip install -q 'scikit-learn<1.10' 'lazy-tfm[tabpfn,tabicl,encoders,multabench] @ git+https://github.com/biprateep/lazy-tfm'
    pass

# %% Pre-import guard and standard library imports
import os
import sys

# Preserve Array API mode across Colab restarts before scipy/sklearn load.
if "scipy" in sys.modules and os.environ.get("SCIPY_ARRAY_API") != "1":
    print(
        "WARNING: scipy loaded without SCIPY_ARRAY_API=1. "
        "Click Runtime -> Restart session and start from this cell."
    )
os.environ["SCIPY_ARRAY_API"] = "1"

from collections.abc import Mapping, Sequence
import gc
import time

try:
    from IPython import display as ipython_display
except ImportError:  # Running as a plain terminal script without IPython.
    ipython_display = None

# %% Scientific, ML, and lazy imports
# 1. Core lazy modules alongside numerical and image libraries.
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

# 2. Scikit-learn manifold/probe helpers, backends, and PyTorch runtime.
import sklearn
from sklearn import decomposition
from sklearn import manifold
from sklearn import model_selection
from sklearn import neighbors
import tabpfn
import torch

# %% Configuration, palette, and hardware diagnostics
# Fix deterministic RNG state and Okabe-Ito colorblind-safe defaults.
SEED = 42
rng = np.random.default_rng(SEED)

OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000",
]
plotting.use_style(palette=OKABE_ITO)
plt.rcParams["figure.dpi"] = 110

# Print installed versions, active GPU capacity, and registered encoders.
device_name = (
    f"{torch.cuda.get_device_name(0)} "
    f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)"
    if torch.cuda.is_available()
    else "CPU (switch Colab runtime to T4 GPU if available)"
)
print(
    f"lazy {lazy.__version__} | sklearn {sklearn.__version__} | "
    f"tabpfn {tabpfn.__version__} | device: {device_name}\n"
    f"Image encoders: {', '.join(encoders.list_encoders('image'))}"
)

# %% [markdown]
# Display helpers, CUDA memory reclamation (`release_models`), scoring wrappers,
# and multi-panel figures live in the collapsed cell below so walkthrough cells
# expose concise `lazy` calls directly. Click *Show code* anytime to inspect
# them.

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
    """Returns the output Grid for a LazyModel, ensemble, or pipeline.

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
    """Drops named bindings safely, then clears CUDA and lazy caches.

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
        elapsed_s: Wall-clock runtime in seconds to record.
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
    anchor_row: int,
    k: int = 5,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Finds the k nearest neighbors by cosine similarity, excluding anchor.

    Args:
        embedding: Feature matrix, shape (n_items, n_dim).
        anchor_row: Zero-based row index of the anchor item.
        k: Number of neighbors to retrieve.

    Returns:
        Tuple ``(indices, similarities)``, each of shape ``(k,)``.
    """
    mat = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    unit = np.divide(mat, np.maximum(norms, 1e-12))
    sims = unit @ unit[anchor_row]
    order = np.argsort(-sims)
    neighbors_idx = order[order != anchor_row][:k]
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
        rows: Ordered integer positions to draw (anchor first).
        sims: Optional cosine similarities aligned with ``rows``.
        title: Figure title.
    """
    fig, axes = plt.subplots(
        1, len(rows), figsize=(10.8, 3.0), layout="constrained"
    )
    for idx, (ax, row_i) in enumerate(
        zip(np.atleast_1d(axes), rows, strict=True)
    ):
        with Image.open(frame["poster"].iloc[row_i]) as img:
            ax.imshow(img.copy())
        sim_txt = (
            "" if sims is None or idx == 0 else f"\ncos={float(sims[idx]):.2f}"
        )
        title_txt = (
            f"{str(frame['name'].iloc[row_i])[:16]}\n"
            f"{float(targets[row_i]):.2f} stars{sim_txt}"
        )
        ax.set_title(title_txt, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=11.5)
    plt.show()


def plot_calibration_trio(pit_by_model: Mapping[str, npt.ArrayLike]) -> None:
    """Plots PIT histogram, PIT Q-Q, and empirical vs nominal coverage."""
    fig, (ax_pit, ax_qq, ax_cov) = plt.subplots(
        1, 3, figsize=(11.4, 3.5), layout="constrained"
    )
    for name, pit_vals in pit_by_model.items():
        plotting.plot_pit(pit_vals, ax=ax_pit, label=name)
        plotting.plot_pit_qq(pit_vals, ax=ax_qq, label=name)
        plotting.plot_coverage(pit_vals, ax=ax_cov, label=name)
    ax_pit.set_title("PIT histogram", fontsize=11)
    ax_qq.set_title("PIT Q-Q", fontsize=11)
    ax_cov.set_title("Empirical vs. nominal coverage", fontsize=11)
    for ax in (ax_pit, ax_qq, ax_cov):
        ax.legend(fontsize=9, frameon=False)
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
    fig, ax = plt.subplots(figsize=(7.4, 3.3), layout="constrained")
    ax.barh(y_pos - height / 2, tr_pct, height, color="#0072B2", label="Train")
    ax.barh(y_pos + height / 2, te_pct, height, color="#D55E00", label="Test")
    ax.set_yticks(y_pos, cols)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 108.0)
    ax.set_xlabel("Non-null completeness (%)")
    ax.set_title("Modality completeness across Letterboxd split", fontsize=11)
    ax.legend(fontsize=9.5, frameon=False)
    plt.show()


def plot_cosine_concentration(
    embedding: npt.NDArray[np.float64],
    backbone_label: str = "CLIP",
    max_rows: int = 500,
) -> None:
    """Compares raw and mean-centered pairwise cosines against the null shell.

    Args:
        embedding: Raw embedding matrix, shape (n_items, n_dim).
        backbone_label: Legend label identifying the backbone.
        max_rows: Maximum items sampled for pairwise upper-triangle checks.
    """
    n_sub = min(max_rows, len(embedding))
    sub = np.asarray(embedding[:n_sub], dtype=np.float64)
    tri = np.triu_indices(n_sub, k=1)

    row_norms = np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-12)
    unit_raw = sub / row_norms
    upper_raw = (unit_raw @ unit_raw.T)[tri]

    centered = sub - sub.mean(axis=0, keepdims=True)
    c_norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    unit_ctr = centered / c_norms
    upper_ctr = (unit_ctr @ unit_ctr.T)[tri]

    sigma_iso = 1.0 / np.sqrt(embedding.shape[1])
    x_lo = min(-0.35, float(min(upper_raw.min(), upper_ctr.min())) - 0.05)
    x_hi = max(0.85, float(max(upper_raw.max(), upper_ctr.max())) + 0.05)
    grid_cos = np.linspace(x_lo, x_hi, 300)
    theo_pdf = np.exp(-0.5 * (grid_cos / sigma_iso) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma_iso
    )

    fig, ax = plt.subplots(figsize=(7.6, 3.5), layout="constrained")
    ax.hist(
        upper_raw, bins=55, density=True, color="#0072B2", alpha=0.55,
        label=f"{backbone_label} raw (mean={upper_raw.mean():.3f})",
    )
    ax.hist(
        upper_ctr, bins=55, density=True, histtype="step", lw=2.0,
        color="#D55E00",
        label=f"{backbone_label} mean-centered (mean={upper_ctr.mean():.3f})",
    )
    ax.plot(
        grid_cos, theo_pdf, "k--", lw=1.5,
        label=rf"Isotropic null $\mathcal{{N}}(0, {sigma_iso:.3f}^2)$",
    )
    ax.set_xlabel("Pairwise cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title("Anisotropy vs. semantic spread on unit sphere", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    plt.show()


def plot_embedding_manifold(
    cum_var: npt.NDArray[np.float64],
    pcs: npt.NDArray[np.float64],
    xy_tsne: npt.NDArray[np.float64],
    targets: npt.ArrayLike,
    backbone_label: str = "CLIP",
) -> None:
    """Plots cumulative PCA variance beside 2-D PCA and t-SNE maps."""
    fig, (ax_scree, ax_pca, ax_tsne) = plt.subplots(
        1, 3, figsize=(11.6, 3.7), layout="constrained"
    )
    n_pcs = np.arange(1, len(cum_var) + 1)
    ax_scree.plot(n_pcs, cum_var, color="#0072B2", lw=2.0)
    for k_mark in (k for k in (2, 30, 60, 120) if k <= len(cum_var)):
        val = float(cum_var[k_mark - 1])
        ax_scree.plot(k_mark, val, "o", color="#D55E00", ms=5.5)
        ax_scree.annotate(
            f"{k_mark}: {val:.0%}", (k_mark, val),
            textcoords="offset points", xytext=(4, -12), fontsize=9,
        )
    ax_scree.set_xlabel("Principal components")
    ax_scree.set_ylabel("Cumulative variance explained")
    ax_scree.set_title(f"{backbone_label} scree curve", fontsize=11)

    ax_pca.scatter(
        pcs[:, 0], pcs[:, 1], c=targets, vmin=0.5, vmax=5.0, s=7, alpha=0.75
    )
    ax_pca.set_xlabel("PC 1")
    ax_pca.set_ylabel("PC 2")
    ax_pca.set_title(f"Linear 2-D PCA ({cum_var[1]:.1%} var)", fontsize=11)

    sc_tsne = ax_tsne.scatter(
        xy_tsne[:, 0], xy_tsne[:, 1], c=targets,
        vmin=0.5, vmax=5.0, s=7, alpha=0.75,
    )
    ax_tsne.set_xlabel("t-SNE 1 (arbitrary)")
    ax_tsne.set_ylabel("t-SNE 2 (arbitrary)")
    ax_tsne.set_title("2-D t-SNE (from top PCs)", fontsize=11)
    fig.colorbar(sc_tsne, ax=[ax_pca, ax_tsne], label="Rating (stars)")
    plt.show()


def plot_knn_signal(
    y_true_img: npt.ArrayLike,
    y_pred_img: npt.ArrayLike,
    img_r2: float,
    y_true_txt: npt.ArrayLike,
    y_pred_txt: npt.ArrayLike,
    txt_r2: float,
    image_label: str = "Poster CLIP k-NN",
) -> None:
    """Plots cosine k-NN predicted vs true rating for poster and tagline."""
    fig, (ax_i, ax_t) = plt.subplots(
        1, 2, figsize=(9.6, 3.6), layout="constrained"
    )
    panels = [
        (ax_i, y_true_img, y_pred_img, img_r2, "#0072B2", image_label),
        (ax_t, y_true_txt, y_pred_txt, txt_r2, "#D55E00", "Tagline E5 k-NN"),
    ]
    for ax, yt, yp, r2_val, color, title in panels:
        y_arr = np.asarray(yt, dtype=np.float64)
        mean_y = float(np.mean(y_arr))
        ax.scatter(y_arr, yp, s=14, alpha=0.45, color=color)
        plotting.one_to_one(ax, 0.5, 5.0)
        ax.axhline(
            mean_y, color="0.4", ls=":", lw=1.3,
            label=f"Global mean ({mean_y:.2f})",
        )
        ax.set_xlabel("True rating (stars)")
        ax.set_ylabel("25-NN mean rating (stars)")
        ax.set_title(f"{title} ($R^2={r2_val:.3f}$)", fontsize=11)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
    plt.show()


def _format_source_key(
    key: tuple[str, object],
    method_map: Mapping[tuple[str, object], tuple[str, int | None]],
) -> str:
    """Formats a Tabularizer ``methods_`` key into a readable source label."""
    kind, col = key
    if kind == "table":
        method = (method_map.get(key) or ("corr", 0))[0]
        return f"table ({method})"
    if kind == "statistics":
        return f"{col} (image stats)"
    return f"{col} ({kind})"


def plot_tabularizer_allocation(
    equal_methods: Mapping[tuple[str, object], tuple[str, int | None]],
    width_methods: Mapping[tuple[str, object], tuple[str, int | None]],
) -> None:
    """Compares per-source allocated columns for weights='equal' vs None."""
    keys = list(dict.fromkeys([*equal_methods.keys(), *width_methods.keys()]))
    labels = [_format_source_key(k, equal_methods) for k in keys]
    eq_counts = [
        int((equal_methods.get(k) or (None, 0))[1] or 0) for k in keys
    ]
    raw_counts = [
        int((width_methods.get(k) or (None, 0))[1] or 0) for k in keys
    ]
    total_cols = sum(eq_counts)

    y_pos = np.arange(len(keys))
    height = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 3.6), layout="constrained")
    bars_eq = ax.barh(
        y_pos - height / 2, eq_counts, height,
        color="#0072B2", label="weights='equal' (variance-balanced)",
    )
    bars_raw = ax.barh(
        y_pos + height / 2, raw_counts, height,
        color="#D55E00", label="weights=None (unscaled pool)",
    )
    for bars in (bars_eq, bars_raw):
        for bar in bars:
            val = int(bar.get_width())
            ax.text(
                val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val}",
                va="center", fontsize=9,
            )
    ax.set_yticks(y_pos, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(*eq_counts, *raw_counts) * 1.16)
    ax.set_xlabel(f"Allocated output columns (n_columns={total_cols} total)")
    ax.set_title("Tabularizer column budget per source", fontsize=11)
    ax.legend(fontsize=9, frameon=False)
    plt.show()


def plot_modality_ablation(ablation_df: pd.DataFrame, title: str) -> None:
    """Plots CRPS and RMSE horizontal bars across modality combinations."""
    fig, (ax_crps, ax_rmse) = plt.subplots(
        1, 2, figsize=(10.2, 3.7), layout="constrained"
    )
    y_pos = np.arange(len(ablation_df))
    colors = []
    for name in ablation_df.index:
        low = str(name).lower()
        if low == "table":
            colors.append("gray")
        elif any(tok in low for tok in ("classical", "width_wt", "pca_table")):
            colors.append("#D55E00")
        else:
            colors.append("#0072B2")

    for ax, metric_col, xlabel, panel_title in [
        (ax_crps, "crps", "CRPS (stars, lower better)", "Density CRPS"),
        (ax_rmse, "rmse", "RMSE (stars, lower better)", "Point RMSE"),
    ]:
        vals = ablation_df[metric_col].to_numpy(dtype=np.float64)
        bars = ax.barh(y_pos, vals, color=colors)
        ax.invert_yaxis()
        ax.set_xlim(0.0, float(vals.max()) * 1.18)
        ax.set_xlabel(xlabel)
        ax.set_title(panel_title, fontsize=11)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                val + 0.008 * float(vals.max()),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9,
            )
    ax_crps.set_yticks(y_pos, ablation_df.index)
    ax_rmse.set_yticks(y_pos, [""] * len(ablation_df))
    fig.suptitle(title, fontsize=11.5)
    plt.show()


def plot_budget_sweep(budget_df: pd.DataFrame) -> None:
    """Plots CRPS, RMSE, and wall-clock time across Tabularizer budgets."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), layout="constrained")
    cols = budget_df["n_columns"].to_numpy()
    panels = [
        (axes[0], "crps", "o-", "#0072B2", "CRPS (stars)", "CRPS vs. width"),
        (axes[1], "rmse", "s--", "#D55E00", "RMSE (stars)", "RMSE vs. width"),
        (axes[2], "seconds", "^-", "#009E73", "Time (s)", "Latency vs. width"),
    ]
    for ax, col_name, fmt, color, ylabel, title in panels:
        ax.plot(cols, budget_df[col_name], fmt, color=color, lw=1.9, ms=5.5)
        ax.set_xlabel("Tabularizer width (n_columns)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
    plt.show()


def _plot_reducer_bars(ax_cmp: plt.Axes, comp_df: pd.DataFrame) -> None:
    """Draws horizontal CRPS comparison bars with value labels."""
    y_pos = np.arange(len(comp_df))
    palette = ["#56B4E9", "#0072B2", "#009E73"][: len(comp_df)]
    crps_vals = comp_df["crps"].to_numpy(dtype=np.float64)
    bars = ax_cmp.barh(y_pos, crps_vals, color=palette)
    ax_cmp.set_yticks(y_pos, comp_df.index)
    ax_cmp.invert_yaxis()
    ax_cmp.set_xlim(0.0, float(crps_vals.max()) * 1.18)
    ax_cmp.set_xlabel("Test CRPS (stars, lower is better)")
    ax_cmp.set_title("Default-16 vs. Adaptive MLP vs. Default-120", fontsize=11)
    for bar, val in zip(bars, crps_vals, strict=True):
        ax_cmp.text(
            val + 0.008 * float(crps_vals.max()),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9,
        )


def plot_reducer_history(
    hist_df: pd.DataFrame,
    best_step: int,
    default_loss: float,
    kept: str,
    comp_df: pd.DataFrame,
) -> None:
    """Plots AdaptiveReducer trajectory with safety floor beside CRPS bars."""
    fig, (ax_hist, ax_cmp) = plt.subplots(
        1, 2, figsize=(10.4, 3.6), layout="constrained"
    )
    if not hist_df.empty:
        train_col = next(c for c in hist_df.columns if c.startswith("train_"))
        obj = train_col.removeprefix("train_")
        val_col = f"validation_{obj}"
        ax_hist.plot(
            hist_df.index, hist_df[train_col], color="#0072B2", alpha=0.65,
            label=f"Train episode {obj.upper()}",
        )
        val_pts = hist_df[val_col].dropna()
        if not val_pts.empty:
            ax_hist.plot(
                val_pts.index, val_pts.to_numpy(), "o-", color="#D55E00",
                ms=4.5, label=f"Validation {obj.upper()}",
            )
        if np.isfinite(default_loss):
            ax_hist.axhline(
                default_loss, color="#009E73", ls=":", lw=1.8,
                label=f"Default floor={default_loss:.3f}",
            )
        ax_hist.axvline(
            best_step, color="black", ls="--", lw=1.2,
            label=f"Best step={best_step}",
        )
        ax_hist.set_ylabel(obj.upper())
        ax_hist.legend(fontsize=9, frameon=False)
    else:
        ax_hist.text(
            0.5, 0.5, "Adaptive training skipped", ha="center", va="center",
            transform=ax_hist.transAxes,
        )
    ax_hist.set_xlabel("AdamW step")
    ax_hist.set_title(f"AdaptiveReducer curve (kept={kept})", fontsize=11)
    _plot_reducer_bars(ax_cmp, comp_df)
    plt.show()


def plot_ensemble_pdfs(
    grid: lazy.Grid,
    pdfs_by_name: Mapping[str, npt.NDArray[np.float64]],
    y_true: npt.ArrayLike,
    titles: Sequence[str],
    y_bounds: tuple[float, float] = (0.5, 5.0),
) -> None:
    """Plots zoomed rating densities across backends and pooling rules."""
    keep = (grid.centers >= y_bounds[0]) & (grid.centers <= y_bounds[1])
    c_win = grid.centers[keep]
    styles = [
        ("TabPFN", "#0072B2", "--", 1.6),
        ("TabICL", "#009E73", ":", 1.8),
        ("Geometric pool", "#D55E00", "-", 2.0),
        ("Linear pool", "#CC79A7", "-.", 1.7),
    ]
    n_films = len(titles)
    fig, axes = plt.subplots(
        1, n_films, figsize=(10.2, 3.6), layout="constrained"
    )
    truth = np.asarray(y_true, dtype=np.float64)
    for j, ax in enumerate(np.atleast_1d(axes)):
        for label, color, ls, lw in styles:
            if label in pdfs_by_name:
                ax.plot(
                    c_win, pdfs_by_name[label][j, keep], color=color, ls=ls,
                    lw=lw, label=label,
                )
        ax.axvline(
            truth[j], color="black", ls="--", lw=1.2,
            label=f"True={truth[j]:.2f}",
        )
        ax.set_xlim(*y_bounds)
        ax.set_xlabel("Rating (stars)")
        ax.set_ylabel("Density ($\\mathrm{stars}^{-1}$)")
        title_txt = f"{str(titles[j])[:22]} ({truth[j]:.2f} stars)"
        ax.set_title(title_txt, fontsize=11)
        ax.legend(fontsize=9, frameon=False)
    plt.show()


def plot_bag_tradeoff(bag_df: pd.DataFrame) -> None:
    """Plots CRPS and fit+eval attention runtime across bag_size values."""
    fig, (ax_c, ax_t) = plt.subplots(
        1, 2, figsize=(9.6, 3.5), layout="constrained"
    )
    x_pos = np.arange(len(bag_df))
    tick_labels = [
        "All" if str(lbl).endswith("None")
        else str(lbl).removeprefix("bag_size=")
        for lbl in bag_df.index
    ]
    ax_c.plot(x_pos, bag_df["crps"], "o-", color="#0072B2", lw=2.0, ms=6)
    ax_c.set_xticks(x_pos, tick_labels)
    ax_c.set_xlabel("Context bag_size (rows)")
    ax_c.set_ylabel("CRPS (stars, lower is better)")
    ax_c.set_title("Density accuracy vs. bag size", fontsize=11)

    ax_t.plot(x_pos, bag_df["seconds"], "s--", color="#D55E00", lw=2.0, ms=6)
    ax_t.set_xticks(x_pos, tick_labels)
    ax_t.set_xlabel("Context bag_size (rows)")
    ax_t.set_ylabel("TabPFN fit + predict time (s)")
    ax_t.set_title("Attention latency vs. bag size", fontsize=11)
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
        2, 4, figsize=(10.8, 5.2), layout="constrained",
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    for col_i, idx_w in enumerate(widest):
        with Image.open(frame["poster"].iloc[idx_w]) as img:
            axes_w[0, col_i].imshow(img.copy())
        film_title = str(frame["name"].iloc[idx_w])[:18]
        axes_w[0, col_i].set_title(
            f"{film_title}\n68% width={widths[idx_w]:.2f} stars",
            fontsize=9,
        )
        axes_w[0, col_i].axis("off")
        axes_w[1, col_i].plot(c_win, pdfs[idx_w, keep], color="#0072B2", lw=1.7)
        axes_w[1, col_i].axvline(
            targets[idx_w], color="black", ls="--", lw=1.2, label="True"
        )
        axes_w[1, col_i].set_xlim(*y_bounds)
        axes_w[1, col_i].set_xlabel("Rating (stars)")
    axes_w[1, 0].set_ylabel("$p(y \\mid x)$")
    axes_w[1, 0].legend(fontsize=9, frameon=False)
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
    fig, axes_g = plt.subplots(2, 3, figsize=(9.6, 5.4), layout="constrained")
    demo_gals = [
        (1, "Faint galaxy", "stretch='context' (faint fades out)"),
        (len(cutouts) - 2, "Bright galaxy", "stretch='context' (core clips)"),
    ]
    for row_k, (gal_idx, gal_label, ctx_title) in enumerate(demo_gals):
        cut = cutouts[gal_idx]
        item_lo = np.percentile(cut, 1.0, axis=(0, 1))
        item_hi = np.percentile(cut, 99.0, axis=(0, 1))
        log_norm = (np.log10(np.maximum(cut, 1e-3)) + 2.0) / 4.0
        log_vis = np.clip(log_norm, 0.0, 1.0)
        axes_g[row_k, 0].imshow(log_vis)
        axes_g[row_k, 0].set_title(f"{gal_label}: log10 flux", fontsize=10)
        axes_g[row_k, 1].imshow(asinh_stretch(cut, item_lo, item_hi))
        axes_g[row_k, 1].set_title("stretch='item' (per-galaxy)", fontsize=10)
        axes_g[row_k, 2].imshow(asinh_stretch(cut, ctx_low, ctx_high))
        axes_g[row_k, 2].set_title(ctx_title, fontsize=10)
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


def select_uniform_rows(
    frame: pd.DataFrame,
    max_rows: int,
    required_cols: Sequence[str] = (),
    target_size: tuple[int, int] = (230, 345),
) -> list[int]:
    """Finds up to max_rows row indices matching poster dimensions lazily.

    Args:
        frame: Table holding ``poster`` paths and optional required columns.
        max_rows: Stop as soon as this many matching rows are collected.
        required_cols: Columns that must be non-null on selected rows.
        target_size: Required ``(width, height)`` poster dimensions.

    Returns:
        Ordered list of integer positional indices in ``frame``.
    """
    selected: list[int] = []
    for pos in range(len(frame)):
        if required_cols and frame.iloc[pos][list(required_cols)].isna().any():
            continue
        if has_poster_size(frame["poster"].iloc[pos], target_size=target_size):
            selected.append(pos)
            if len(selected) >= max_rows:
                break
    return selected


def run_multimodal_arm(
    columns: Mapping[str, str],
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
    """Fits one TabPFN pipeline arm, scores queries once, and frees GPU cache.

    Args:
        columns: Mapping ``column -> encoder`` passed to ``Tabularizer``.
            Empty mapping drops item columns and fits plain ``LazyModel``.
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
    del est
    free_gpu_memory()
    return row


def plot_full_split_diagnostics(
    y_true: npt.ArrayLike,
    y_med: npt.ArrayLike,
    pit_vals: npt.NDArray[np.float64],
) -> None:
    """Plots full-split median scatter, PIT histogram, and coverage curve."""
    fig, (ax0, ax1, ax2) = plt.subplots(
        1, 3, figsize=(11.4, 3.5), layout="constrained"
    )
    ax0.scatter(y_true, y_med, s=6, alpha=0.35, color="#0072B2")
    plotting.one_to_one(ax0, 0.5, 5.0)
    ax0.set_xlabel("True rating (stars)")
    ax0.set_ylabel("Predicted median (stars)")
    ax0.set_title("Median vs. truth", fontsize=11)

    plotting.plot_pit(pit_vals, ax=ax1)
    ax1.set_title("PIT calibration", fontsize=11)
    plotting.plot_coverage(pit_vals, ax=ax2)
    ax2.set_title("Empirical vs. nominal coverage", fontsize=11)
    plt.show()


def _prepare_bench_splits(
    tr_x: pd.DataFrame,
    tr_y: npt.NDArray[np.float64],
    te_x: pd.DataFrame,
    te_y: npt.NDArray[np.float64],
    item_cols: list[str],
    max_train: int = 3_000,
    max_test: int = 1_000,
    seed: int = 42,
) -> tuple[
    pd.DataFrame, npt.NDArray[np.float64],
    pd.DataFrame, npt.NDArray[np.float64],
    pd.DataFrame, pd.DataFrame,
]:
    """Caps split sizes and aligns datetime-free multimodal and tabular tables.

    Args:
        tr_x: Raw training feature DataFrame.
        tr_y: Training target array.
        te_x: Raw test feature DataFrame.
        te_y: Test target array.
        item_cols: Registered multimodal column names.
        max_train: Maximum training context rows kept for live T4 timing.
        max_test: Maximum held-out query rows scored.
        seed: Deterministic sampling seed.

    Returns:
        Tuple ``(x_mm_tr, y_tr, x_mm_te, y_te, x_tab_tr, x_tab_te)``.
    """
    gen_sub = np.random.default_rng(seed)
    tr_idx = (
        np.arange(len(tr_x)) if len(tr_x) <= max_train
        else gen_sub.choice(len(tr_x), size=max_train, replace=False)
    )
    te_idx = (
        np.arange(len(te_x)) if len(te_x) <= max_test
        else gen_sub.choice(len(te_x), size=max_test, replace=False)
    )
    x_mm_tr = tr_x.iloc[tr_idx].reset_index(drop=True)
    y_tr_sub = tr_y[tr_idx]
    x_mm_te = te_x.iloc[te_idx].reset_index(drop=True)
    y_te_sub = te_y[te_idx]

    dt_types = ["datetime", "datetimetz"]
    dt_cols = [
        c for c in x_mm_tr.select_dtypes(include=dt_types).columns
        if c not in item_cols
    ]
    if dt_cols:
        x_mm_tr = x_mm_tr.drop(columns=dt_cols)
        x_mm_te = x_mm_te.drop(columns=dt_cols)

    x_tab_tr = x_mm_tr.drop(columns=item_cols).copy()
    x_tab_te = x_mm_te[x_tab_tr.columns].copy()
    cat_cols = x_tab_tr.select_dtypes(include=["object", "string"]).columns
    x_tab_tr = x_tab_tr.astype({c: "category" for c in cat_cols})
    x_tab_te = x_tab_te.astype({c: x_tab_tr[c].dtype for c in cat_cols})
    return x_mm_tr, y_tr_sub, x_mm_te, y_te_sub, x_tab_tr, x_tab_te


def benchmark_multabench_dataset(
    dataset_name: str,
    seed: int = 42,
    max_train: int = 3_000,
    max_test: int = 1_000,
) -> tuple[pd.DataFrame, object, pd.DataFrame, npt.NDArray[np.float64]]:
    """Compares table-only vs. multimodal TabPFN on a MulTaBench split.

    Args:
        dataset_name: Registered ``multabench_*`` dataset identifier.
        seed: Random seed passed to ``Tabularizer`` and ``LazyModel``.
        max_train: Cap on context rows to keep live runs fast on T4.
        max_test: Cap on test rows.

    Returns:
        Tuple ``(summary_df, mm_pipe, x_mm_te, y_mm_te)`` with indexed scores,
        fitted multimodal pipeline, and matching aligned test splits.
    """
    tr_ex, te_ex = datasets.load_dataset(dataset_name, split=True)
    ex_items = dict(tr_ex.modalities)
    x_mm_tr, y_tr_sub, x_mm_te, y_te_sub, x_tab_tr, x_tab_te = (
        _prepare_bench_splits(
            tr_ex.X, tr_ex.y, te_ex.X, te_ex.y, list(ex_items),
            max_train=max_train, max_test=max_test, seed=seed,
        )
    )

    rows = []
    if x_tab_tr.shape[1] > 0:
        m_tab = lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed)
        t0 = time.perf_counter()
        m_tab.fit(x_tab_tr, y_tr_sub)
        dist_tab = m_tab.predict_distribution(x_tab_te)
        row_tab, _ = score_distribution(
            dist_tab, estimator_grid(m_tab), y_te_sub,
            f"{dataset_name}: table", elapsed_s=time.perf_counter() - t0,
        )
        rows.append(row_tab)
        del m_tab
        free_gpu_memory()

    mm_pipe = lazy.make_pipeline(
        lazy.Tabularizer(ex_items, random_state=seed),
        lazy.LazyModel("tabpfn", n_estimators=4, random_state=seed),
    )
    t0 = time.perf_counter()
    mm_pipe.fit(x_mm_tr, y_tr_sub)
    dist_mm = mm_pipe.predict_distribution(x_mm_te)
    row_mm, _ = score_distribution(
        dist_mm, estimator_grid(mm_pipe), y_te_sub,
        f"{dataset_name}: multimodal", elapsed_s=time.perf_counter() - t0,
    )
    rows.append(row_mm)
    return pd.DataFrame(rows).set_index("model"), mm_pipe, x_mm_te, y_te_sub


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
    """Plots equal-weight geometric vs. linear pooling for disagreeing PDFs.

    Args:
        y_grid: 1-D target evaluation grid, shape (n_y,).
        p1: First component density, shape (n_y,).
        p2: Second component density, shape (n_y,).
        p_geo: Normalized geometric pool density, shape (n_y,).
        p_lin: Normalized linear mixture density, shape (n_y,).
    """
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(9.6, 3.4), sharex=True, sharey=True, layout="constrained"
    )
    panels = [
        (ax0, p_geo, "#0072B2", "Geometric pool (consensus peak)"),
        (ax1, p_lin, "#D55E00", "Linear pool (bimodal mixture)"),
    ]
    for ax, pooled, col, title in panels:
        ax.plot(
            y_grid, p1, color="0.45", ls="--", lw=1.5, label="Member 1 (w=0.5)"
        )
        ax.plot(
            y_grid, p2, color="0.20", ls=":", lw=1.7, label="Member 2 (w=0.5)"
        )
        ax.plot(y_grid, pooled, color=col, lw=2.3, label="Pooled density")
        ax.fill_between(y_grid, pooled, color=col, alpha=0.16)
        ax.set(xlabel="y (rating units)", title=title)
        ax.legend(fontsize=9, frameon=False)
    ax0.set_ylabel("Density ($\\mathrm{units}^{-1}$)")
    plt.show()

# %% [markdown]
# ---
# ## 1. Multimodal Data and Exploring MulTaBench
#
# [MulTaBench](https://arxiv.org/abs/2605.10616) (Arazi et al. 2026) bundles 40
# multimodal regression tables (20 image + table, 20 text + table) on fixed
# train/test splits. First let's inspect the MulTaBench catalog bundled inside
# `lazy` before fetching any files.

# %% Browse MulTaBench suites sorted by dataset size
# List registered MulTaBench regression tables sorted from smallest to largest.
catalog = datasets.list_datasets()
mtb = catalog[catalog.index.str.startswith("multabench_")][
    ["n_rows", "n_features", "target", "description"]
]
show_table(mtb.sort_values("n_rows").head(12), decimals=0)

# %% [markdown]
# Our working playground is `multabench_letterboxd_movies` (12,564 films): an
# 8-bit RGB `poster`, film title `name`, optional `tagline` and `themes`, two
# language categoricals, and 21 numeric/binary columns (`date`, `minute`,
# `genre_*`), predicting mean rating $y \in [0.5, 5.0]$ stars. Next we load
# the pinned train/test split and check completeness across fields.

# %% Load Letterboxd split and inspect modality completeness
# 1. Fetch pinned Letterboxd train/test split (~400 MB cached after first run).
train, test = datasets.load_dataset("multabench_letterboxd_movies", split=True)

# 2. Measure non-null completeness across item columns and key numeric fields.
stat_cols = [*train.modalities.keys(), "date", "minute"]
missing_stats = pd.DataFrame({
    "dtype": train.X.dtypes.astype(str),
    "train_pct": (100.0 * train.X.notna().mean()).round(1),
    "test_pct": (100.0 * test.X.notna().mean()).round(1),
})
show_table(missing_stats.loc[stat_cols], decimals=1)

# %% [markdown]
# **How to read Figure 1A:** Horizontal bars show the percentage of non-null
# entries in train (blue) vs. test (vermilion). Matching lengths mean the
# train/test split shares the same missingness rate before modeling.

# %% Plot train vs. test missingness bars across columns (Fig 1A)
# Compare non-null completeness across posters, text fields, and tabular cols.
plot_missingness(train.X, test.X, stat_cols)

# %% [markdown]
# Both splits share similar completeness: `poster` and `name` sit near 100%,
# `tagline` appears roughly a third of the time, and `themes` appears for less
# than a fifth of films. Rather than writing custom Matplotlib loops for raw
# catalog items, `lazy.plotting.plot_rows` builds compact catalog strips
# (Figure 1B).
#
# **How to read Figure 1B:** Each strip places one film's resized poster above
# wrapped text columns, numeric attributes, and its target star rating (blank
# cells mark missing `NaN` fields automatically). Pass `targets=` matching the
# exact sliced `rows` indices.

# %% Render 6 multimodal catalog strips using lazy.plotting.plot_rows (Fig 1B)
# Sample six training films and render posters alongside text and targets.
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
# Missing text columns render as empty slots without crashing, while posters
# carry decade typography and genre tropes that numbers miss. To keep Sections
# 2 through 5 fast during live sessions, let's draw 3,000 training context
# films and 1,000 held-out test queries (scaling back up to all 8,376 context
# films in Section 6A), reusing `lazy`'s default modality map (`"image"` and
# `"text"`).

# %% Draw 3,000-context / 1,000-query subsample for live experiments
# 1. Sample 3,000 context rows and 1,000 test queries deterministically.
N_CONTEXT = 3_000
N_TEST = 1_000

ctx_pos = rng.choice(len(train), size=N_CONTEXT, replace=False)
qry_pos = rng.choice(len(test), size=N_TEST, replace=False)
X_ctx = train.X.iloc[ctx_pos].reset_index(drop=True)
y_ctx = train.y[ctx_pos]
X_qry = test.X.iloc[qry_pos].reset_index(drop=True)
y_qry = test.y[qry_pos]

# 2. Reuse lazy's default modality map ("image" -> CLIP ViT-B/16, "text" -> E5).
MODALITIES = dict(train.modalities)
print(
    f"Working slice -> context: {len(X_ctx):,} | queries: {len(X_qry):,} | "
    f"modalities: {MODALITIES}"
)

# %% [markdown]
# Later in Section 5B, end-to-end gradient attribution at the raw `"input"`
# stage requires numeric non-item tabular columns alongside image pixels and
# text tokens. Setting up that numeric-remainder view (`X_ctx_num`,
# `X_qry_num`) here keeps Sections 4 and 5 safe under optional skips.

# %% Build numeric-remainder slice for Section 5B gradient attribution
# Drop non-item string, category, or datetime cols for numeric autograd.
non_num = ["category", "object", "string", "datetime", "datetimetz"]
non_item_cats = [
    col
    for col in X_ctx.select_dtypes(include=non_num).columns
    if col not in MODALITIES
]
X_ctx_num = X_ctx.drop(columns=non_item_cats)
X_qry_num = X_qry.drop(columns=non_item_cats)
print(
    f"Dropped non-item categoricals {non_item_cats}; "
    f"numeric tabular remainder: {X_ctx_num.shape[1] - len(MODALITIES)} cols"
)

# %% [markdown]
# ---
# ## 2. Encoders and Embedding Space Geometry
#
# Tabular models expect fixed numeric columns. A pretrained **encoder** runs a
# frozen vision, language, or time-series network once per item and emits a
# dense dimensionless feature vector per row (putting `NaN`s on missing items).
# Under scikit-learn's `transform` protocol, an encoder defines a map
# $E: \mathcal{X}_{\text{raw}} \to \mathbb{R}^d$ mapping `n_items` posters or
# strings to a `(n_items, d)` `float64` matrix (width 512 for CLIP ViT-B/16,
# 384 for DINOv2-small and E5-small-v2, 768 for SigLIP 2 base, 640 for Zoobot).
#
# > **Side note on `image.Pretrained` output bounds and caching:** Under default
# > `stretch="item"`, 8-bit posters append six `[0, 255]` stretch bounds
# > (`512 + 6 = 518` columns), which we strip below to isolate raw CLIP
# > vectors. Embeddings cache on disk automatically so reloads take
# > milliseconds.

# %% List available built-in encoders per modality
# Inspect image, text, and time-series encoder names registered in lazy.
for mod in ("image", "text", "time"):
    print(f"{mod:5s} encoders:", encoders.list_encoders(mod))

# %% [markdown]
# Calling `fit_transform` downloads CLIP ViT-B/16 once and stores every
# poster's vector on disk; calling `transform` immediately afterward measures
# how fast the on-disk cache reloads those 3,000 vectors.

# %% Compute cached CLIP poster embeddings and separate raw network vectors
# 1. Measure cold encoding time vs. warm on-disk cache reload.
image_encoder = encoders.get_encoder("image")
t0 = time.perf_counter()
poster_full = image_encoder.fit_transform(X_ctx["poster"])
cold_s = time.perf_counter() - t0

t0 = time.perf_counter()
_ = image_encoder.transform(X_ctx["poster"])
warm_s = time.perf_counter() - t0

# 2. Separate 512-D CLIP embeddings from the 6 appended stretch bounds.
feat_names = image_encoder.get_feature_names_out()
is_network_col = np.array(
    [name.rsplit("_", 1)[-1].isdigit() for name in feat_names]
)
poster_emb = poster_full[:, is_network_col]
stretch_cols = poster_full[:, ~is_network_col]
print(
    f"Poster matrix: {poster_full.shape} ({poster_emb.shape[1]} network + "
    f"{stretch_cols.shape[1]} stretch cols) | cold={cold_s:.2f}s, "
    f"cached={warm_s:.3f}s"
)

# %% [markdown]
# ### High-Dimensional Geometry: Anisotropy vs. Cosine Shell
#
# In hundreds of dimensions, independent random unit directions almost never
# align. Normalizing each poster embedding onto the unit sphere
# $\hat{e}_i = e_i / \lVert e_i \rVert_2 \in \mathbb{S}^{d-1}$ lets dot products
# measure angle via $\cos\theta_{ij} = \hat{e}_i \cdot \hat{e}_j$. For random
# isotropic vectors, symmetry gives variance $1/d$ per axis, clustering cosines
# inside a Gaussian shell of width $\sigma = 1/\sqrt{d}$ ($\approx 0.044$ at
# $d = 512$).
#
# > **How to read Figure 2A (3 signatures):**
# > - **Black dashed Gaussian ($\mathcal{N}(0, 1/d)$):** Zero-mean random null.
# > - **Right-shifted blue peak:** Real pretrained embeddings point inside a
# >   shared anisotropy cone, lifting raw cosines above zero.
# > - **Centered vermilion tail:** Subtracting the dataset mean exposes semantic
# >   spread past the dashed random shell.

# %% Compare raw and mean-centered poster cosines against 1/sqrt(d) null (Fig 2A)
# Overlay raw vs. anisotropy-removed pairwise cosines against isotropic null.
plot_cosine_concentration(poster_emb, backbone_label="CLIP", max_rows=500)

# %% [markdown]
# In Figure 2A, notice how CLIP vectors share a pronounced positive anisotropy
# offset, while centering across films restores a symmetric distribution whose
# broader tails exceed the $\sigma = 1/\sqrt{512}$ random shell. Next let's
# inspect an anchor film beside its top-5 CLIP cosine neighbors (Figure 2B) to
# check what those high-cosine neighbors share visually and semantically.

# %% Display anchor film beside top-5 CLIP nearest neighbors (Fig 2B)
# Rank cosine neighbors in CLIP space and render poster comparison strip.
anchor_idx = 0
nn_idx, nn_sim = cosine_neighbors(poster_emb, anchor_idx, k=5)
show_posters(
    X_ctx,
    y_ctx,
    [anchor_idx, *nn_idx.tolist()],
    [1.0, *nn_sim.tolist()],
    "Anchor poster and top-5 CLIP nearest neighbors",
)

# %% [markdown]
# Notice from Figure 2B whether CLIP groups posters by color palette and
# layout or by era and genre cues learned from text captions. Before reducing
# dimensionality inside `Tabularizer`, let's check how many linear axes those
# 512 dimensions actually use (Figure 2C).
#
# > **How to read Figure 2C:** Left shows cumulative variance across principal
# > components (a gradual rise means no 2-D bottleneck keeps enough signal). Right
# > colors 2-D PCA and t-SNE points on a shared 0.5 to 5.0 star scale. Remember
# > that t-SNE coordinates carry no physical units, whereas distances between
# > far-apart clusters reflect local perplexity neighborhoods rather than true
# > Euclidean separation.

# %% Plot CLIP scree curve alongside 2-D PCA and t-SNE maps (Fig 2C)
# 1. Fit up to 120 principal components to inspect cumulative variance scree.
n_pca_comp = min(120, len(poster_emb) - 1)
pca_120 = decomposition.PCA(n_components=n_pca_comp, random_state=SEED)
pcs = pca_120.fit_transform(poster_emb)
cum_var = np.cumsum(pca_120.explained_variance_ratio_)

# 2. Project top 30 PCs into 2-D t-SNE and plot alongside scree and 2-D PCA.
n_tsne_in = min(30, pcs.shape[1])
perplexity_val = min(30, max(5, (len(poster_emb) - 1) // 4))
tsne_2 = manifold.TSNE(
    n_components=2, perplexity=perplexity_val, init="pca",
    learning_rate="auto", random_state=SEED,
)
xy_tsne = tsne_2.fit_transform(pcs[:, :n_tsne_in])
plot_embedding_manifold(cum_var, pcs, xy_tsne, y_ctx, backbone_label="CLIP")

# %% [markdown]
# Notice from Figure 2C how little variance the first two principal components
# retain, while 60 to 120 components capture over half the signal. Passing only
# two projections to a downstream TFM would discard dozens of informative
# visual directions.
#
# Text embeddings follow the same pattern through `e5-small-v2` (384 unit-norm
# coordinates). First let's embed context `tagline` strings and inspect four
# cosine neighbors on non-null rows.

# %% Embed context taglines and print nearest semantic neighbors
# 1. Encode non-null context taglines with E5-small-v2 (cached on disk).
text_encoder = encoders.get_encoder("text")
has_tagline = X_ctx["tagline"].notna().to_numpy()
tagline_emb = text_encoder.fit_transform(X_ctx["tagline"])

# 2. Retrieve top-4 cosine tagline neighbors for the first non-null context row.
valid_rows = np.flatnonzero(has_tagline)
valid_embs = tagline_emb[valid_rows]
first_valid = int(valid_rows[0])
k_txt_nn = min(4, len(valid_rows) - 1)
nn_rel, nn_t_sim = cosine_neighbors(valid_embs, 0, k=k_txt_nn)
print(f"Anchor tagline: {X_ctx['tagline'].iloc[first_valid]!r}")
for r_rel, sim_v in zip(nn_rel, nn_t_sim, strict=True):
    r_abs = int(valid_rows[r_rel])
    print(f"  cos={sim_v:.3f} | {X_ctx['tagline'].iloc[r_abs]!r}")

# %% [markdown]
# How much rating signal sits in poster CLIP vectors alone vs. short taglines?
# Let's fit cosine 25-NN probes on context rows, compare posters on both all
# 1,000 queries and the exact non-null tagline subset, and release the
# standalone `image_encoder` and `text_encoder` objects to keep VRAM free.

# %% Transform held-out items and fit 25-NN rating probes
# 1. Encode queries, release standalone encoders from VRAM, and fit k-NNs.
poster_qry = image_encoder.transform(X_qry["poster"])[:, is_network_col]
tagline_qry = text_encoder.transform(X_qry["tagline"])
release_models(globals(), ["image_encoder", "text_encoder"])

qry_ok = X_qry["tagline"].notna().to_numpy()
knn_img = neighbors.KNeighborsRegressor(
    min(25, len(poster_emb)), metric="cosine"
).fit(poster_emb, y_ctx)
knn_txt = neighbors.KNeighborsRegressor(
    min(25, len(valid_embs)), metric="cosine"
).fit(valid_embs, y_ctx[valid_rows])
pred_img = knn_img.predict(poster_qry)
pred_txt = knn_txt.predict(tagline_qry[qry_ok])
print(f"Non-null taglines in query split: {int(qry_ok.sum())} / {len(y_qry)}")

# %% [markdown]
# Compare poster probes across all 1,000 queries and the matched non-null
# tagline subset alongside the text-only tagline probe.

# %% Compare poster vs. tagline 25-NN metrics on all and matched rows
probe_names = [
    "Poster CLIP (all)",
    "Poster CLIP (taglines)",
    "Tagline E5 (taglines)",
]
n_ok = int(qry_ok.sum())
probe_df = pd.DataFrame({
    "n_eval": [len(y_qry), n_ok, n_ok],
    "r2": [
        knn_img.score(poster_qry, y_qry),
        knn_img.score(poster_qry[qry_ok], y_qry[qry_ok]),
        knn_txt.score(tagline_qry[qry_ok], y_qry[qry_ok]),
    ],
    "rmse": [
        rmse(pred_img, y_qry),
        rmse(pred_img[qry_ok], y_qry[qry_ok]),
        rmse(pred_txt, y_qry[qry_ok]),
    ],
}, index=probe_names)
show_table(probe_df, decimals=3)

# %% [markdown]
# **How to read Figure 2D:** Dots hugging the black 1:1 diagonal mean nearest
# neighbors predict rating accurately; dots collapsing into a flat horizontal
# band along the dotted global mean show heavy shrinkage when local cosine
# similarity carries weak rating signal on its own.

# %% Plot held-out 25-NN rating predictions against truth (Fig 2D)
# Visualize poster CLIP vs. tagline E5 nearest-neighbor regression fit.
plot_knn_signal(
    y_qry, pred_img, float(probe_df.loc["Poster CLIP (all)", "r2"]),
    y_qry[qry_ok], pred_txt, float(probe_df.loc["Tagline E5 (taglines)", "r2"]),
    image_label="Poster CLIP k-NN",
)

# %% [markdown]
# Figure 2D and the matched subset scores show that frozen single-modality
# embeddings remain weak predictors alone, even though posters retain slightly
# stronger local rating signal than sparse taglines on the exact same films.
#
# **Explore 1 (5 min): Self-Supervised Vision (DINOv2) vs. Vision-Language (CLIP)**
#
# - **Predict:** CLIP learns from web captions, whereas DINOv2 learns purely
#   from image patches (88 MB). Which backbone pulls neighbors matching poster
#   typography/genre vs. pure color and framing on anchor row 0?
# - **Run:** Swap `EX_IMAGE_MODEL` below (`"dinov2-with-registers-small"`,
#   `"siglip2-base-patch16-224"`, or weight-free `"image_statistics"`) over a
#   fast 600-poster gallery so it finishes in a few seconds (Figure 2E).

# %% Explore 1: swap image encoder on a fast 600-poster slice (Fig 2E)
EX_IMAGE_MODEL = "dinov2-with-registers-small"  # Or "siglip2-base-patch16-224".
EX_ANCHOR_ROW = 0
N_EXPLORE1 = 600  # Keeps live Colab Explore compute under ~10 s.
# 1. Encode 600 posters and keep raw network cols (or all image_statistics).
alt_enc = (
    encoders.get_encoder(EX_IMAGE_MODEL)
    if EX_IMAGE_MODEL in encoders.list_encoders("image")
    else encoders.get_encoder("image", model=EX_IMAGE_MODEL)
)
alt_full = alt_enc.fit_transform(X_ctx["poster"].iloc[:N_EXPLORE1])
alt_names = list(alt_enc.get_feature_names_out())
net_cols = [
    i for i, n in enumerate(alt_names) if n.rsplit("_", 1)[-1].isdigit()
]
alt_vecs = alt_full[:, net_cols] if net_cols else alt_full
# 2. Retrieve top-5 neighbors on clamped anchor index and free VRAM.
anchor_row = min(EX_ANCHOR_ROW, len(alt_vecs) - 1)
alt_nn, alt_sim = cosine_neighbors(alt_vecs, anchor_row, k=5)
show_posters(
    X_ctx, y_ctx, [anchor_row, *alt_nn.tolist()], [1.0, *alt_sim.tolist()],
    f"Neighbors under {EX_IMAGE_MODEL} (dim={alt_vecs.shape[1]})",
)
release_models(globals(), ["alt_enc"])

# %% [markdown]
# **Observe and Discuss:** Compare Figure 2E beside Figure 2B: how do
# DINOv2's texture- and composition-driven matches differ from CLIP's
# text-aligned matches, and why would weight-free `image_statistics` (RGB means
# and quartiles) behave differently again?

# %% [markdown]
# ---
# ## 3. `Tabularizer`: Variance-Balanced Fusion and `table="corr"`
#
# Standardizing each source puts every varying column at unit variance, giving
# an $m_k$-column block total variance $m_k$. Unscaled, a 512-column image block
# drowns out compact features like `date` or `minute`. Fitted **only on context
# rows** (zero test leakage), `lazy.Tabularizer` resolves this in three steps:
#
# 1. **Image stats (`statistics=True`, default):** Appends `image_statistics`
#    beside each image (`low`/`high` stretch bounds under `stretch="item"`).
# 2. **Equal-variance PCA (`weights="equal"`, default):** Scales $c$-category
#    one-hot blocks by $1/\sqrt{c-1}$ and scores component $i$ of source $k$
#    using weight $v_k \ge 0$ (`v_k = 1` default):
#
# $$
# s_{ki} = \frac{v_k}{m_k}\,\lambda_{ki},
# $$
#
# 3. **Raw tabular selection (`table="corr"`, default):** Picks the table's
#    share inside `n_columns=120` raw by Spearman/Kruskal-Wallis association,
#    keeping categories and `NaN`s intact (`table="keep"` or `"reduce"` override).
#
# %% [markdown]
# **How to read Figure 3A:** Grouped bars count how many output columns inside
# `n_columns=120` each source receives under `weights="equal"` (blue) versus
# unscaled `weights=None` (vermilion), showing whether wide embeddings starve
# compact image-statistic and tabular sources without $1/m_k$ scaling.

# %% Inspect Tabularizer column allocation under equal vs. raw weighting (Fig 3A)
# Fit both allocation policies on cached embeddings and plot per-source counts.
tab_eq = lazy.Tabularizer(
    MODALITIES, n_columns=120, weights="equal", random_state=SEED
).fit(X_ctx, y_ctx)
tab_raw = lazy.Tabularizer(
    MODALITIES, n_columns=120, weights=None, random_state=SEED
).fit(X_ctx, y_ctx)
plot_tabularizer_allocation(tab_eq.methods_, tab_raw.methods_)

# %% [markdown]
# As Figure 3A shows, `weights="equal"` preserves full tabular columns and a
# substantial `poster (image stats)` block alongside compressed poster and text
# PCs, whereas unscaled `weights=None` lets wide neural coordinates crowd out
# smaller sources. Let's define an evaluation helper that fits any modality
# subset on the exact same 3,000-context / 1,000-query split.

# %% Define single-pass modality evaluator and baseline column maps
# Helper wraps run_multimodal_arm against our pinned Letterboxd working split.
def evaluate_multimodal(
    columns: Mapping[str, str],
    n_estimators: int = 4,
    **tabularizer_kwargs: object,
) -> dict[str, float | str]:
    """Fits a TabPFN arm on selected columns and scores queries once."""
    return run_multimodal_arm(
        columns, X_ctx, y_ctx, X_qry, y_qry, MODALITIES,
        n_estimators=n_estimators, seed=SEED, **tabularizer_kwargs,
    )


text_cols = {c: kind for c, kind in MODALITIES.items() if kind == "text"}
classical_map = {
    c: ("text_hashing" if kind == "text" else "image_statistics")
    for c, kind in MODALITIES.items()
}

# %% [markdown]
# Now let's evaluate all five modality arms (`table` only, `table + text`,
# `table + poster`, weight-free `table + classical`, and full
# `table + text + poster`) on the identical split in Table 1.

# %% Fit tabular, single-modality, classical, and neural arms (Table 1)
# Run all five modality combinations through TabPFN with cached embeddings.
arms = {
    "table": {},
    "table + text": text_cols,
    "table + poster": {"poster": "image"},
    "table + classical": classical_map,
    "table + text + poster": MODALITIES,
}
ablation_df = pd.DataFrame(
    {name: evaluate_multimodal(cols) for name, cols in arms.items()}
).T.drop(columns=["model"])
show_table(ablation_df, decimals=4)

# %% [markdown]
# **How to read Figure 3B:** Paired bars compare held-out CRPS (left, full
# density accuracy in stars) and RMSE (right, median accuracy in stars) across
# all five arms from Table 1 (gray: table only; vermilion: weight-free
# classical features; blue: neural encoders); shorter bars are better.

# %% Plot modality ablation CRPS and RMSE comparison bars (Fig 3B)
# Visualize density and point error drops across each added modality.
plot_modality_ablation(
    ablation_df, "Pretrained vs. classical multimodal fusion"
)

# %% [markdown]
# Notice from Table 1 and Figure 3B how frozen pretrained embeddings
# (`table + text + poster`) beat both single-modality arms and weight-free
# classical features across CRPS and RMSE, while keeping fit-plus-predict
# runtime to a few seconds once embeddings sit on disk.
#
# **Explore 2 (5 min): Sparse Text Fields, Table Modes, and Source Weighting**
#
# - **Predict:** Does 100%-present `name` carry more rating signal than sparser
#   `tagline` (64% missing) or `themes` (82% missing)? And how much do CRPS and
#   RMSE change if we switch from default `table="corr", weights="equal"` to
#   `table="reduce"` (PCA-compressed table) or `weights=None`?
# - **Run:** Edit `EX_ARMS` below to tabulate scores first, then inspect
#   Figure 3C.

# %% Explore 2: tabulate individual text columns, table modes, and weighting
EX_ARMS = {
    "name_only": ({"name": "text"}, {"weights": "equal"}),
    "tagline_only": ({"tagline": "text"}, {"weights": "equal"}),
    "themes_only": ({"themes": "text"}, {"weights": "equal"}),
    "all_default": (MODALITIES, {"weights": "equal"}),
    "all_pca_table": (MODALITIES, {"weights": "equal", "table": "reduce"}),
    "all_width_wt": (MODALITIES, {"weights": None}),
}

# Fit and score each Explore 2 configuration cleanly.
ex_ablation = pd.DataFrame({
    label: evaluate_multimodal(col_map, **kw)
    for label, (col_map, kw) in EX_ARMS.items()
}).T.drop(columns=["model"])
show_table(ex_ablation, decimals=4)

# %% [markdown]
# > **Reading Figure 3C:** Vermilion bars highlight settings where either raw
# > unscaled weighting (`all_width_wt`) or PCA table reduction (`all_pca_table`)
# > replaces `lazy`'s default equal-variance + rank-selected table fusion
# > (`all_default`).

# %% Plot text-column, table-mode, and weighting ablation bars (Fig 3C)
# Compare CRPS and RMSE across individual text fields and fusion policies.
plot_modality_ablation(
    ex_ablation, "Text columns, table mode, and weighting ablation"
)

# %% [markdown]
# **Observe and Discuss:** Check whether `all_default` holds an edge over
# `all_pca_table` (because `table="corr"` keeps categoricals and exact tabular
# values intact) and why sparser `themes` alone struggles compared with `name`.

# %% [markdown]
# ---
# ## 4. Design Choices: Budget, `AdaptiveReducer`, Ensembles, and Bagging
#
# ### 4A. The Column Budget (`n_columns`)
#
# Attention cost across columns grows rapidly with feature count, while very
# narrow column budgets bottleneck visual and text information. Sweeping
# `EX_BUDGET_WIDTHS` across six widths from 8 to 240 lets us watch where
# CRPS, RMSE, and wall-clock runtime trade off cleanly.

# %% Sweep Tabularizer total column budget across 6 widths
# Edit EX_BUDGET_WIDTHS to test narrower bottlenecks or wider feature sets.
EX_BUDGET_WIDTHS = (8, 16, 30, 60, 120, 240)
budget_rows = []
for n_col in EX_BUDGET_WIDTHS:
    row_b = evaluate_multimodal(MODALITIES, n_columns=n_col)
    row_b["n_columns"] = n_col
    budget_rows.append(row_b)

budget_df = pd.DataFrame(budget_rows).set_index("model")
budget_df.index = [f"n_columns={c}" for c in EX_BUDGET_WIDTHS]
show_table(budget_df, decimals=4)

# %% [markdown]
# **How to read Figure 4A:** Three panels track held-out CRPS (blue), RMSE
# (vermilion), and fit-plus-predict runtime (green) across `n_columns`: look
# for the "elbow" where error flattens before attention latency climbs steeply.

# %% Plot Tabularizer column-budget accuracy and latency curves (Fig 4A)
# Show CRPS, RMSE, and wall-clock time side by side across column budgets.
plot_budget_sweep(budget_df)

# %% [markdown]
# Notice from Figure 4A why `lazy` sets `n_columns=120` by default: very tight
# widths (8 or 16) discard too many embedding components, whereas pushing past
# 120 slows attention without gaining much density accuracy.

# %% [markdown]
# ### 4B. Full-Width Episodic `AdaptiveReducer` (`reducer="mlp"`)
#
# Can a learned projection recover target signal inside a tight 16-column budget?
# Unsupervised PCA keeps directions with high variance even when they ignore
# ratings. `encoders.AdaptiveReducer` (`reducer="mlp"`) solves that directly:
#
# 1. **Full-width per-source networks:** With `architecture="separate"` and
#    `hidden=32`, each source network reads all standardized embeddings, image
#    stats, and numeric/one-hot columns independently and projects down to its
#    `n_columns` slot share, keeping `NaN`s intact.
# 2. **Episodic AdamW training:** Splitting context into support, training, and
#    validation rows, each step minimizes NLL through TabPFN's differentiable
#    forward pass (`validate_first=5, validate_every=5`).
# 3. **Automatic 1-SE safety gate (`kept_`, `default_loss_`):** `Tabularizer`
#    also scores the default reduction out-of-sample (`default_loss_`) and keeps
#    the network (`kept_ = "network"`, `best_step_`) only when it clears one SE,
#    because a kept network withholds `context_rows_` from the context table.
#
# %% [markdown]
# First fit matched `n_estimators=2` Default-16 and Default-120 baselines, freeing
# each model from VRAM right after scoring.

# %% Fit Default-16 and Default-120 reference baselines for Section 4B
# Evaluate n_columns=16 and n_columns=120 at matched n_estimators=2, then free.
base_16_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, n_columns=16, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=2, random_state=SEED),
)
t0 = time.perf_counter()
base_16_pipe.fit(X_ctx, y_ctx)
row_def16, _ = score_distribution(
    base_16_pipe.predict_distribution(X_qry), estimator_grid(base_16_pipe),
    y_qry, "Default-16", elapsed_s=time.perf_counter() - t0, point="median",
)
base_120_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, n_columns=120, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=2, random_state=SEED),
)
t0 = time.perf_counter()
base_120_pipe.fit(X_ctx, y_ctx)
row_def120, _ = score_distribution(
    base_120_pipe.predict_distribution(X_qry), estimator_grid(base_120_pipe),
    y_qry, "Default-120", elapsed_s=time.perf_counter() - t0, point="median",
)
release_models(globals(), ["base_16_pipe", "base_120_pipe"])

# %% [markdown]
# Notice we no longer need `transforms=("none",)` or `outlier_threshold=None`
# here because `lazy`'s default TabPFN recipe now exposes a full differentiable
# forward pass on GPU. Let's train `AdaptiveReducer` for 40 steps and compare
# all three models in a table.

# %% Train episodic AdaptiveReducer and compare against defaults
# Fit 16-column adaptive MLP through frozen TabPFN and check kept_ gate.
adp_cfg = encoders.AdaptiveReducer(
    n_steps=40, validate_first=5, validate_every=5, patience=4,
    random_state=SEED,
)
adaptive_pipe = lazy.make_pipeline(
    lazy.Tabularizer(
        MODALITIES, n_columns=16, reducer=adp_cfg, random_state=SEED
    ),
    lazy.LazyModel("tabpfn", n_estimators=2, random_state=SEED),
)
t0 = time.perf_counter()
adaptive_pipe.fit(X_ctx, y_ctx)
tab_adp = adaptive_pipe[0]
row_mlp16, _ = score_distribution(
    adaptive_pipe.predict_distribution(X_qry), estimator_grid(adaptive_pipe),
    y_qry, f"Adaptive MLP-16 ({tab_adp.kept_}, step={tab_adp.best_step_})",
    elapsed_s=time.perf_counter() - t0, point="median",
)
comp_reducer_df = pd.DataFrame([row_def16, row_mlp16, row_def120]).set_index(
    "model"
)
show_table(comp_reducer_df, decimals=4)

# %% [markdown]
# **How to read Figure 4B:** Left tracks episodic training NLL (blue) and
# validation NLL (vermilion) against the dotted green `default_loss_` safety
# floor and dashed black `Best step` marker: healthy adaptation beats that
# floor, while overfitting pushes train loss down as validation climbs (letting
# `kept_="default"` protect you). Right bars compare Default-16 (sky),
# Adaptive MLP-16 (blue), and Default-120 (green).

# %% Plot AdaptiveReducer curve, safety floor, and 3-way CRPS comparison (Fig 4B)
# Inspect episodic validation curve against default floor and CRPS bars.
plot_reducer_history(
    pd.DataFrame(tab_adp.history_),
    int(tab_adp.best_step_),
    float(tab_adp.default_loss_),
    str(tab_adp.kept_),
    comp_reducer_df,
)

# %% [markdown]
# Notice from Figure 4B how the 1-SE safety gate guards against overfitting on
# modest context budgets while showing immediately whether adapting the
# projection recovered signal lost when squeezing 120 columns down to 16.
#
# %% [markdown]
# ### 4C. Density Ensembles (`LazyEnsembleModel`: TabPFN + TabICL)
#
# When two models carry distinct predictive errors, how should we merge their
# uncertainty curves? Multiplying densities (geometric pooling) concentrates mass
# where both models agree, whereas averaging densities (linear pooling) keeps
# uncertainty spread across both hypotheses (helpful for `lazy.augment.Dihedral`
# image flips). Formally, for normalized member weights $\sum_{k=1}^K w_k = 1$
# ($w_1 = w_2 = 0.5$ below, densities in $\text{stars}^{-1}$, small stability
# floor $\epsilon = 10^{-10}\,\bar{p}$):
#
# - **Geometric pooling (`pooling="geometric"`, default):**
#   $p_{\text{geo}}(y) \propto \prod_k (p_k(y) + \epsilon)^{w_k}$.
# - **Linear mixture pooling (`pooling="linear"`):**
#   $p_{\text{lin}}(y) = \sum_k w_k\,p_k(y)$.
#
# Figure 4C tests both rules on two synthetic Gaussian densities (grey dashed
# and dotted curves, equal weight 0.5) before fitting real film ratings.

# %% Illustrate equal-weight geometric vs. linear pooling on toy PDFs (Fig 4C)
# 1. Construct two disagreeing Gaussian densities (w1=w2=0.5).
y_pool = np.linspace(0.5, 5.0, 400)
p1_demo = gaussian_pdf(y_pool, 2.3, 0.45)
p2_demo = gaussian_pdf(y_pool, 3.6, 0.40)

# 2. Compute renormalized geometric pool beside linear mixture pool.
p_geo_demo = np.sqrt((p1_demo + 1e-10) * (p2_demo + 1e-10))
p_geo_demo = p_geo_demo / np.sum(p_geo_demo * (y_pool[1] - y_pool[0]))
p_lin_demo = 0.5 * p1_demo + 0.5 * p2_demo
plot_pooling_rules_demo(y_pool, p1_demo, p2_demo, p_geo_demo, p_lin_demo)

# %% [markdown]
# Rather than fitting separate standalone TabPFN and TabICL copies on top of
# the ensembles, fitting `ens_geo` once exposes its individual fitted members
# via `ens_geo.named_estimators_` (`"tabpfn"` and `"tabicl"`). Let's score
# those three on `ens_geo.grid_` first and release GPU weights right away.

# %% Transform fused features and fit/score geometric pool + its members
# 1. Free Section 3/4B pipelines and transform fused features once.
release_models(globals(), ["tab_eq", "tab_raw", "adaptive_pipe"])
tab_ens = lazy.Tabularizer(MODALITIES, random_state=SEED).fit(X_ctx, y_ctx)
X_ctx_tab, X_qry_tab = tab_ens.transform(X_ctx), tab_ens.transform(X_qry)

# 2. Fit geometric pool, unpack members, score all three, then free GPU RAM.
ens_geo = lazy.LazyEnsembleModel([
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
    lazy.LazyModel("tabicl", n_estimators=8, random_state=SEED),
], pooling="geometric", random_state=SEED).fit(X_ctx_tab, y_ctx)
common_grid = ens_geo.grid_
ens_rows, ens_pit, all_pdfs = [], {}, {}
for label, est in [
    ("TabPFN", ens_geo.named_estimators_["tabpfn"]),
    ("TabICL", ens_geo.named_estimators_["tabicl"]),
    ("Geometric pool", ens_geo),
]:
    t0 = time.perf_counter()
    dist_e = est.predict_distribution(X_qry_tab)
    row_e, pit_e = score_distribution(
        dist_e, common_grid, y_qry, label, elapsed_s=time.perf_counter() - t0,
    )
    ens_rows.append(row_e)
    ens_pit[label], all_pdfs[label] = pit_e, dist_e.on_grid(common_grid)
release_models(globals(), ["ens_geo", "est", "dist_e"])

# %% [markdown]
# Now we fit `ens_lin` (`pooling="linear"`) alone, evaluate it on the same
# `common_grid`, locate the two test films where TabPFN and TabICL disagree most
# strongly by integrated L1 PDF distance, and show Table 2.

# %% Fit linear pool, extract maximum-disagreement films, and print Table 2
# 1. Fit and score 1:1 linear pool on common_grid, then release GPU memory.
ens_lin = lazy.LazyEnsembleModel([
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
    lazy.LazyModel("tabicl", n_estimators=8, random_state=SEED),
], pooling="linear", random_state=SEED).fit(X_ctx_tab, y_ctx)
t0 = time.perf_counter()
dist_l = ens_lin.predict_distribution(X_qry_tab)
row_l, pit_l = score_distribution(
    dist_l, common_grid, y_qry, "Linear pool",
    elapsed_s=time.perf_counter() - t0, point="median",
)
ens_rows.append(row_l)
ens_pit["Linear pool"] = pit_l
all_pdfs["Linear pool"] = dist_l.on_grid(common_grid)
release_models(globals(), ["ens_lin", "dist_l"])

# 2. Pick top-2 test films with largest L1 PDF disagreement and display Table 2.
l1_diff = np.sum(
    np.abs(all_pdfs["TabPFN"] - all_pdfs["TabICL"]) * common_grid.widths, axis=1
)
disagree_idx = np.argsort(l1_diff)[-2:][::-1].tolist()
ens_pdfs = {name: arr[disagree_idx] for name, arr in all_pdfs.items()}
show_table(pd.DataFrame(ens_rows).set_index("model"), decimals=4)

# %% [markdown]
# **How to read Figure 4D:** Remember Day 1's UQ guide: uniform flat PIT bars,
# Q-Q curves on the 1:1 diagonal, and coverage sitting along the dashed
# diagonal indicate well-calibrated densities, while central humps flag wide
# underconfident intervals and U-shapes flag overconfidence.

# %% Plot calibration trio across TabPFN, TabICL, and ensembles (Fig 4D)
# Render PIT histogram, Q-Q plot, and empirical vs. nominal coverage curves.
plot_calibration_trio(ens_pit)

# %% [markdown]
# **How to read Figure 4E:** Rather than plotting arbitrary films where both
# backbones agree, these two panels inspect the maximum-disagreement queries
# from Table 2. Compare TabPFN (dashed blue) and TabICL (dotted green) directly
# against the geometric pool (solid vermilion consensus) and the linear pool
# (dash-dotted purple mixture).

# %% Overlay predicted PDFs on top-2 highest-disagreement films (Fig 4E)
# Plot rating densities for the two films where TabPFN and TabICL differ most.
plot_ensemble_pdfs(
    common_grid, ens_pdfs, y_qry[disagree_idx],
    list(X_qry["name"].iloc[disagree_idx]),
)

# %% [markdown]
# Compare Figure 4E directly back to the synthetic Figure 4C guide: where TabPFN
# and TabICL separate, geometric pooling narrows around their shared overlap
# while linear pooling retains mass across both shoulders, matching whether
# your goal favors sharper peaks or broader hypothesis coverage.
#
# ### 4D. Context Bagging (`bag_size`) *(Optional Skip A)*
#
# Because self-attention scales quadratically with context rows, fitting wide
# tables on large catalogs slows down. Passing `bag_size` samples a random
# subset without replacement for each ensemble member inside `LazyModel`
# (`n_estimators` bags total). Sweeping five `bag_size` values directly on the
# pre-transformed `X_ctx_tab` isolates pure attention speedups cleanly.

# %% Test runtime vs accuracy trade-off of context bagging
# Free Section 4C models, keep X_ctx_tab intact, and sweep five bag sizes.
release_models(globals(), ["m_pfn", "m_icl", "ens_geo", "ens_lin"])
BAG_SIZES: tuple[int | None, ...] = (None, 2_000, 1_000, 500, 250)
bag_rows = []
for bag in BAG_SIZES:
    bag_model = lazy.LazyModel(
        "tabpfn", bag_size=bag, n_estimators=4, random_state=SEED
    )
    t0 = time.perf_counter()
    bag_model.fit(X_ctx_tab, y_ctx)
    dist_b = bag_model.predict_distribution(X_qry_tab)
    row_bag, _ = score_distribution(
        dist_b, estimator_grid(bag_model), y_qry,
        f"bag_size={bag}", elapsed_s=time.perf_counter() - t0, point="median",
    )
    bag_rows.append(row_bag)
    del bag_model
    free_gpu_memory()

bag_df = pd.DataFrame(bag_rows).set_index("model")
show_table(bag_df, decimals=4)

# %% [markdown]
# > **Reading Figure 4F:** Auto-scaled line plots track held-out CRPS (left,
# > lower better) beside pure attention fit-plus-predict runtime (right) as each
# > ensemble estimator draws smaller context bags (`None` = all 3,000 rows).

# %% Plot context bagging accuracy and runtime curves (Fig 4F)
# Plot auto-scaled CRPS alongside attention wall-clock runtime across bag sizes.
plot_bag_tradeoff(bag_df)

# %% [markdown]
# > **Observe and Discuss:** Notice where reducing `bag_size` from 3,000 down
# > to 1,000 or 500 trims attention time while checking how lightly (or
# > noticeably) CRPS shifts across the 4 ensemble bags.

# %% [markdown]
# ---
# ## 5. Multimodal Visualization and Interpretability
#
# ### 5A. Grouping Features by Modality (`groups_by`, Figure 5A)
#
# Everything in Day 1's `lazy.interp` toolbox carries directly onto multimodal
# `LazyPipeline` models. Calling `interp.stages(pipe)` lists inspectable
# boundaries (`"input"`, `"tabularizer['<col>']"`, `"tabularizer[*]"`, and
# `"tabularizer"`), while `interp.groups_by(pipe, X, by="modality")` bundles
# columns by source channel (`"image"`, `"text"`, `"tabular"`). Let's reclaim
# Section 4 memory cleanly and fit our unified 3,000-row baseline pipeline.

# %% Reclaim VRAM, fit unified multimodal baseline, and inspect stages
# 1. Safely free any lingering Section 4 bindings and transformed caches.
release_models(
    globals(),
    [
        "tab_eq", "tab_raw", "base_16_pipe", "base_120_pipe", "adaptive_pipe",
        "m_pfn", "m_icl", "ens_geo", "ens_lin", "est", "tab_ens",
        "X_ctx_tab", "X_qry_tab",
    ],
)

# 2. Fit full multimodal pipeline and print traversable stages and groups.
base_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
).fit(X_ctx, y_ctx)
mod_groups = interp.groups_by(base_pipe, X_qry, by="modality")
print(
    f"Pipeline stages: {interp.stages(base_pipe)}\n"
    f"Modality group widths: { {k: len(v) for k, v in mod_groups.items()} }"
)

# %% [markdown]
# Shuffling an entire `"image"`, `"text"`, or `"tabular"` block together on 300
# held-out test queries measures how much hiding that complete information
# channel hurts density accuracy (`cde_loss`, `crps`, `nll`).

# %% Compute modality-grouped permutation importance table
# Evaluate loss increases across 300 held-out films when each channel shuffles.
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
# **How to read Figure 5A:** Bars measure the **increase in loss when a channel
# is shuffled** (`shuffled_loss - baseline_loss`, equivalent to the drop in
# negative score) across 300 held-out films. Positive bars strictly right of
# zero mean hiding that modality hurts predictions; error bars crossing zero
# indicate sampling noise.

# %% Plot modality-level permutation importance bars (Fig 5A)
# Show bootstrap CRPS and NLL importance across image, text, and tabular blocks.
mod_plot = mod_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

# %% [markdown]
# ### 5B. End-to-End Pixel and Token Attributions (`plot_row`, Figure 5B)
#
# To see which pixels and words drive one film's rating prediction, `lazy`
# differentiates through TabPFN, `Tabularizer`, CLIP patches, and E5 tokens
# together, with two practical choices for 15 GB T4 VRAM:
#
# 1. **Single-pass `"gradient"` ($\partial \hat{\mu} / \partial x$) vs. 128-step
#    Integrated Gradients:** Differentiating through full image and text
#    transformers takes much more VRAM than tabular-only models, so we run
#    fast local input gradients on 300 uniform `(230, 345)` posters
#    (`N_GRAD_CTX = 300`, `n_columns=30`, `n_estimators=2`).
# 2. **`mixed_precision=False` and numeric leaves:** Default TabPFN transforms
#    are differentiable on `lazy` `main`, so only `mixed_precision=False` and
#    `X_ctx_num` are needed (an adapted `AdaptiveReducer` pipeline also needs
#    `Tabularizer.context_rows_`).
#
# Let's select a test film, log `base_pipe`'s mean prediction, release
# `base_pipe`, and fit `grad_pipe`.

# %% Fit differentiable multimodal pipeline and capture base_pipe reference
# 1. Pick 1 query and 300 uniform (230, 345) contexts; log base_pipe mean.
N_GRAD_CTX = 300
ctx_uni_idx = select_uniform_rows(X_ctx_num, N_GRAD_CTX)
qry_uni_idx = (
    select_uniform_rows(X_qry_num, 1, ("poster", "name", "tagline", "themes"))
    or select_uniform_rows(X_qry_num, 1, ("poster", "name", "tagline"))
    or select_uniform_rows(X_qry_num, 1)
)
demo_row = qry_uni_idx[0]
base_pred_demo = float(
    base_pipe.predict(X_qry.iloc[[demo_row]], method="mean")[0]
)

# 2. Release base_pipe to reclaim VRAM, then fit float32 grad_pipe.
release_models(globals(), ["base_pipe"])
X_ctx_grad = X_ctx_num.iloc[ctx_uni_idx].reset_index(drop=True)
y_ctx_grad = y_ctx[ctx_uni_idx]
grad_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, n_columns=30, random_state=SEED),
    lazy.LazyModel(
        "tabpfn", n_estimators=2, mixed_precision=False, random_state=SEED
    ),
).fit(X_ctx_grad, y_ctx_grad)

# %% [markdown]
# Before trusting attributions from the smaller 300-row differentiable model,
# let's compare its predicted mean rating against the full 3,000-row `base_pipe`
# and compute `row_expl`.

# %% Verify prediction parity and compute end-to-end input gradients
# 1. Compare 300-row float32 grad_pipe against 3,000-row base_pipe mean.
grad_pred_demo = float(
    grad_pipe.predict(X_qry_num.iloc[[demo_row]], method="mean")[0]
)
print(
    f"Film {demo_row} ({X_qry_num['name'].iloc[demo_row]!r}) -> "
    f"true={y_qry[demo_row]:.2f} | base_pipe(3k)={base_pred_demo:.2f} | "
    f"grad_pipe(300)={grad_pred_demo:.2f} stars"
)

# 2. Compute input-level pixel, token, and tabular feature gradients.
row_expl = interp.explain(
    grad_pipe,
    X_qry_num.iloc[[demo_row]],
    y_qry[demo_row : demo_row + 1],
    X_ctx_grad,
    y_ctx_grad,
    metric="mean",
    method="gradient",
)

# %% [markdown]
# **How to read Figure 5B (`plotting.plot_row`):**
# - **Top summary bar chart (stars):** Solid bars right of zero sum positive
#   contributions, hatched bars left sum negative ones, and dark ticks mark net
#   totals.
# - **Poster & token panels (`lazy`'s diverging scale):** Blue 16x16 CLIP
#   patches or tokens push the rating up, warm orange/red elements pull it down,
#   and grey sits near zero (`top 10%` gives how much total absolute poster signal
#   sits in the top tenth of patches); bottom bars show numeric predictors.

# %% Render pixel and word-token attribution card (Fig 5B)
# Aggregate raw pixel gradients onto CLIP 16x16 patches beside shaded tokens.
card_fig = plt.figure(figsize=(10.5, 13.0), layout="constrained")
card = plotting.plot_row(
    row_expl, 0, X=X_qry_num.iloc[[demo_row]], model=grad_pipe, patch=16,
    fig=card_fig,
)
plt.show()

# %% [markdown]
# Displaying `card.summary` lets us verify exact positive, negative, and net
# gradient totals per channel behind Figure 5B while clearing autograd buffers
# before context attribution.

# %% Tabulate per-source gradient attribution totals from card.summary
# Show exact channel totals backing Figure 5B and free temporary CUDA cache.
show_table(card.summary, decimals=4)
free_gpu_memory()

# %% [markdown]
# ### 5C. Tracing Predictions to Influential Context Films (`plot_neighbors`, Figure 5C)
#
# Calling `interp.explain_context(..., through_encoders=False)` computes
# gradients at the frozen embedding boundary to rank which context films anchor
# `demo_row` without differentiating through 300 posters.
#
# > **How to read Figure 5C (and rank caveats):** Query film sits on top, above
# > up to three context films raising the predicted rating (`+`) and three
# > lowering it (`-`). Because TabPFN v3.5 smooths ranks over tied columns
# > (`genre_*`) and exact context ranks have zero gradients, `lazy` logs a
# > warning here; cross-check key queries with `method="loo"` when needed.

# %% Attribute query prediction to training context films (Fig 5C)
# Rank training context films at the frozen embedding boundary and plot strips.
ctx_expl = interp.explain_context(
    grad_pipe,
    X_qry_num.iloc[[demo_row]],
    y_qry[demo_row : demo_row + 1],
    X_ctx_grad,
    y_ctx_grad,
    metric="mean",
    method="gradient",
    through_encoders=False,
)
nb_plot = ctx_expl.plot_neighbors(
    0,
    X=X_qry_num.iloc[[demo_row]],
    X_context=X_ctx_grad,
    metric="mean",
    columns=["poster", "name", "tagline", "date", "minute"],
    max_neighbors=3,
)
plt.show()

# %% [markdown]
# ---
# ## 6. Full-Split Evaluation and the Astronomy Multimodal Bridge
#
# ### 6A. Scaling to All 8,376 Training Films (Table 3, Figure 6A, Figure 6B)
#
# Reclaiming the gradient model first, we fit `final_pipe` (`n_estimators=4`,
# CLIP + E5 + equal-variance `table="corr"` + image statistics) on all 8,376
# training films and score all 4,188 held-out test films in one pass (Table 3).

# %% Fit full-split multimodal TabPFN and score all 4,188 test films (Table 3)
# 1. Free earlier interpretability pipelines and fit on full training split.
release_models(
    globals(), ["base_pipe", "grad_pipe", "row_expl", "ctx_expl", "est"]
)
final_pipe = lazy.make_pipeline(
    lazy.Tabularizer(MODALITIES, random_state=SEED),
    lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
)
t0 = time.perf_counter()
final_pipe.fit(train.X, train.y)
fit_s = time.perf_counter() - t0

# 2. Score all 4,188 test films, print Table 3, and release model VRAM.
t0 = time.perf_counter()
dist_full = final_pipe.predict_distribution(test.X)
pred_s = time.perf_counter() - t0
grid_full = estimator_grid(final_pipe)
row_full, pit_full = score_distribution(
    dist_full, grid_full, test.y,
    f"Full multimodal TabPFN (fit {fit_s:.1f}s)",
    elapsed_s=pred_s, point="median",
)
show_table(pd.DataFrame([row_full]).set_index("model"), decimals=4)
release_models(globals(), ["final_pipe"])

# %% [markdown]
# **How to read Figure 6A:** Left checks point accuracy (`median` predictions
# near the 1:1 line), while middle and right check full-split PIT calibration
# and empirical 68% / 95% coverage against nominal targets.

# %% Plot full-split parity and PIT calibration diagnostics (Fig 6A)
# Compute point medians and 68% intervals once from dist_full, then plot.
pdfs_full = dist_full.on_grid(grid_full)
med_full = metrics.grid_point_estimate(grid_full, pdfs_full, "median")
lo_full, hi_full = dist_full.interval(0.68).T
plot_full_split_diagnostics(test.y, med_full, pit_full)

# %% [markdown]
# **How to read Figure 6B:** Isolating the four held-out test films with the
# widest 68% credible intervals pairs each poster above its predicted
# conditional density $p(y \mid x)$. Check whether sparse text or ambiguous
# visuals drove wider uncertainty on those four outliers.

# %% Inspect the four most uncertain test films (Fig 6B)
# Draw widest 68% credible-interval test films beside predicted PDFs.
plot_uncertain_films(test.X, test.y, grid_full, pdfs_full, lo_full, hi_full)

# %% [markdown]
# ### 6B. Astronomy Bridge I: Dynamic Range and Zoobot on Galaxy Cutouts
#
# Natural images live on a fixed 8-bit scale (0 to 255), whereas telescope
# cutouts record calibrated photon flux across $gri$ optical filter bands
# spanning three decades between faint halos and bright cores. Predicting
# **redshift** $z$ (dimensionless expansion metric; normalized error
# $e_i = (\hat{z}_i - z_i)/(1 + z_i)$ between predicted $\hat{z}_i$ and true
# spectroscopic redshift $z_i$, scatter
# $\sigma_{\mathrm{NMAD}} = 1.4826\,\mathrm{median}(|e_i - \mathrm{median}(e_i)|)$)
# depends directly on flux level and color.
#
# %% [markdown]
# In our internal companion SDSS colloquium experiment on the Pasquet et al.
# (2019) / Dey et al. (2022) sample ($r \le 17.8$, $0 < z \le 0.4$, 10,000
# context galaxies), frozen image encoders alone stalled at
# $\sigma_{\mathrm{NMAD}} = 0.0250$ to $0.0253$ (CLIP / SigLIP 2 / DINOv2) and
# $0.0210$ (Zoobot), matching simple mean-and-std stats across five $ugriz$
# bands (10 numbers, $0.0233$), while `stretch="context"` clipped cores on
# 85% to 92% of galaxies. Pairing Zoobot with photometry reached $0.0140$
# (CDE loss -18.83), while 64 learned domain-CNN features fed into TabPFN
# reached $0.0110$ (CDE loss -24.06).
#
# %% [markdown]
# **How to read Figure 6C:** On 20 synthetic 64x64x3 $gri$ galaxies spanning
# nearly three decades in peak flux, the left `log10 flux` column shows true
# physical structure across faint (top) and bright (bottom) galaxies. Compare
# how `stretch="item"` (middle, per-galaxy 1st to 99th percentiles) preserves
# shape while `stretch="context"` (right, shared box) fades faint galaxies into
# background noise and saturates bright cores.

# %% Visualize per-galaxy item stretch vs. global context stretch (Fig 6C)
# Generate 20 synthetic 64x64x3 gri cutouts across 3 dex and plot stretches.
syn_cutouts, syn_peaks = make_synthetic_galaxy_cutouts(20, rng)
ctx_stack = np.stack(syn_cutouts, axis=0)
ctx_low = np.percentile(ctx_stack, 1.0, axis=(0, 1, 2))
ctx_high = np.percentile(ctx_stack, 99.0, axis=(0, 1, 2))
plot_galaxy_stretches(syn_cutouts, ctx_low, ctx_high)

# %% [markdown]
# Looking up exact column names via `get_feature_names_out()` verifies what
# Zoobot appends alongside its 640-D representation: `stretch="item"` keeps
# per-galaxy flux bounds (`low0..high2`), while `stretch="context"` appends
# pre-stretch means, standard deviations, and clipped fractions (`clipped0..2`)
# so bright-core saturation stays visible numerically.

# %% Check Zoobot dynamic-range metadata and clipping fractions
# Compare item vs. context stretch metadata columns by suffix match.
cutout_series = pd.Series(syn_cutouts, dtype=object)
zoobot_item = encoders.get_encoder(
    "image", model="zoobot-encoder-convnext_nano", stretch="item"
)
zoo_item_out = zoobot_item.fit_transform(cutout_series)
zoobot_ctx = encoders.get_encoder(
    "image", model="zoobot-encoder-convnext_nano", stretch="context"
)
zoo_ctx_out = zoobot_ctx.fit_transform(cutout_series)

item_cols = list(zoobot_item.get_feature_names_out())
ctx_cols = list(zoobot_ctx.get_feature_names_out())
low1_idx = next(i for i, c in enumerate(item_cols) if c.endswith("_low1"))
high1_idx = next(i for i, c in enumerate(item_cols) if c.endswith("_high1"))
clip1_idx = next(i for i, c in enumerate(ctx_cols) if c.endswith("_clipped1"))
zoo_df = pd.DataFrame({
    "peak_r_true": syn_peaks[:, 1],
    "item_low1": zoo_item_out[:, low1_idx],
    "item_high1": zoo_item_out[:, high1_idx],
    "ctx_clipped1": zoo_ctx_out[:, clip1_idx],
})
show_table(zoo_df.iloc[[0, 5, 10, 15, 19]], decimals=4)
release_models(globals(), ["zoobot_item", "zoobot_ctx"])

# %% [markdown]
# Per-band `stretch="item"` removes relative colors (`g-r`, `r-i`)
# from pixel arrays, storing them instead in the `low0..high2` block inside
# `Tabularizer` (`lazy.Source` lets you prioritize that block on small tables
# where $N < 3{,}000$). Above $N \gtrsim 3{,}000$ to $10{,}000$, wrap a PyTorch
# CNN inside `encoders.Network(cnn, train=encoders.Supervised())` and stack
# noise or mask maps as extra channels.
#
# ### 6C. Astronomy Bridge II: Time Series and `plasticc_ddf` (`RUN_PLASTICC = False`)
#
# `lazy` also bundles `plasticc_ddf` (~306 MB on first download), containing
# 32,699 extragalactic LSST Deep Drilling Field transients with six evenly
# gridded light curves (`flux_u` through `flux_y`), host photometry, and true
# redshift `true_z` (note: pass `train_test_split`, because `plasticc_ddf` has
# no `split=True` suite split; and pass `load_dataset("plasticc_ddf", raw=True)`
# to inspect all 32,926 objects with irregular `mjd_<band>`, `flux_err_<band>`,
# and `detected_bool_<band>` arrays for custom cadence resampling). Set
# `RUN_PLASTICC = True` after the workshop to compare `time_statistics` against
# a shared `chronos-bolt-small` encoder.

# %% Optional PLAsTiCC DDF light-curve benchmark (off by default)
RUN_PLASTICC = False  # Set True after workshop (~306 MB first download).

if RUN_PLASTICC:
    # 1. Load extragalactic DDF light curves and draw a fixed 3k/1k split.
    pl_ds = datasets.load_dataset("plasticc_ddf")
    x_pl_tr, x_pl_te, y_pl_tr, y_pl_te = model_selection.train_test_split(
        pl_ds.X, pl_ds.y, train_size=3_000, test_size=1_000, random_state=SEED
    )

    # 2. Share one Chronos instance across all 6 bands beside time_statistics.
    pl_time_cols = {c: "time" for c in pl_ds.modalities}
    pl_stat_cols = {c: "time_statistics" for c in pl_ds.modalities}
    chronos_enc = encoders.get_encoder("time", model="chronos-bolt-small")
    chronos_cols = {c: chronos_enc for c in pl_time_cols}

    # 3. Compare tabular-only, statistical summary, and Chronos arms.
    pl_models = [
        (
            "table only",
            x_pl_tr.drop(columns=list(pl_time_cols)),
            x_pl_te.drop(columns=list(pl_time_cols)),
            lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        ),
        (
            "table + time_statistics",
            x_pl_tr,
            x_pl_te,
            lazy.make_pipeline(
                lazy.Tabularizer(pl_stat_cols, random_state=SEED),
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

    # 4. Evaluate densities cleanly and reclaim temporary GPU/dataset state.
    pl_rows = []
    for pl_label, xtr, xte, pl_clf in pl_models:
        t0 = time.perf_counter()
        pl_clf.fit(xtr, y_pl_tr)
        dist_pl = pl_clf.predict_distribution(xte)
        row_pl, _ = score_distribution(
            dist_pl, estimator_grid(pl_clf), y_pl_te,
            pl_label, elapsed_s=time.perf_counter() - t0, point="median",
        )
        pl_rows.append(row_pl)
    show_table(pd.DataFrame(pl_rows).set_index("model"), decimals=4)
    release_models(globals(), ["pl_clf", "pl_models", "chronos_enc", "pl_ds"])

# %% [markdown]
# **Explore 3 (5 min, *Optional Skip B*): Benchmark Another MulTaBench Table**
#
# - **Predict:** On structured product or food tables, when does adding
#   pretrained text or image embeddings beat the tabular columns alone?
# - **Run:** Swap `EX_MTB_DATASET` between text-plus-table datasets
#   (`"multabench_chocolate_bar_ratings"`, `"multabench_rotten_tomatoes"`) and
#   product images (`"multabench_mango_mass"`). Both arms cap at 3,000 train /
#   1,000 test rows and handle datetimes and schemas consistently.

# %% Explore 3: benchmark table-only vs. multimodal on another MulTaBench dataset
# Reclaim any lingering models and run capped table vs. multimodal comparison.
release_models(globals(), ["final_pipe", "m_mm_ex"])
EX_MTB_DATASET = "multabench_chocolate_bar_ratings"

ex_summary, m_mm_ex, x_ex_te, y_ex_te = benchmark_multabench_dataset(
    EX_MTB_DATASET, seed=SEED
)
show_table(ex_summary, decimals=4)

# %% [markdown]
# > **Reading Figure 6D:** Grouping predictors by modality (`image`, `text`,
# > and/or `tabular`, depending on `EX_MTB_DATASET`) over up to 300 held-out rows
# > isolates which channels lower held-out CRPS and NLL beyond bootstrap noise.

# %% Plot modality-level permutation importance for Explore 3 (Fig 6D)
# Group channels by modality, plot bootstrap bars, and reclaim GPU memory.
ex_groups = interp.groups_by(m_mm_ex, x_ex_te, by="modality")
ex_expl = interp.explain(
    m_mm_ex,
    x_ex_te.iloc[:300],
    y_ex_te[:300],
    metric=["crps", "nll"],
    method="permutation",
    groups=ex_groups,
    random_state=SEED,
)
ex_bar = ex_expl.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()
release_models(globals(), ["m_mm_ex"])

# %% [markdown]
# > **Observe and Discuss:** Check whether the dominant modality bar in Figure 6D
# > agrees with any table-vs.-multimodal gap above (pure image tables like
# > `mango_mass` with zero tabular columns show a single multimodal row), and
# > compare how text vs. image modalities carry signal across datasets.

# %% [markdown]
# ---
# ## 7. Wrapping Up
#
# Pretrained embeddings fit into tabular pipelines once you inspect geometry
# first and balance source budgets before fitting. On Letterboxd, equal-variance
# `Tabularizer` fusion with `table="corr"` and companion `image_statistics`
# protects compact tabular predictors while extracting real density gains.
#
# **Checklist before trusting a multimodal `lazy` pipeline:**
# - **Inspect embeddings:** Compare raw vs. centered cosines against $1/\sqrt{d}$, plot variance scree, and run a $k$-NN probe.
# - **Balance sources & adaptive gates:** Check `Tabularizer.methods_` (`weights="equal"`, `table="corr"`, `statistics=True`), tune `n_columns`, and inspect `Tabularizer.kept_` / `default_loss_`.
# - **Audit attribution & dynamic range:** Check reduced-context `grad_pipe` parity before reading `plot_row`, verify `stretch` clipping, or use `encoders.Network` + `Supervised` on scientific flux images once $N \gtrsim 3{,}000$.

# %% [markdown]
# ### Day 2 API Reference
#
# | Call | Purpose |
# |---|---|
# | `encoders.get_encoder("image" / "text" / "time")` | Cached pretrained or classical encoder (`clip-vit-base-patch16`, `e5-small-v2`, `chronos-t5-tiny`) |
# | `lazy.Tabularizer(modalities, n_columns=120, weights="equal")` | Balanced source fusion (`table="corr"`, `statistics=True`; inspect `methods_` / `origins_`) |
# | `lazy.Source(method=..., columns=..., weight=..., statistics=...)` | Fine-grained selection (`"corr"`, `"qr"`), projection (`"pca"`, `"pls"`), or pass-through |
# | `encoders.AdaptiveReducer(n_steps=40)` (`reducer="mlp"`) | Episodic full-width projection; `Tabularizer` sets `kept_`, `default_loss_`, `best_step_`, `context_rows_` |
# | `interp.groups_by(pipe, X, by="modality")` / `plotting.plot_row(...)` | Modality importance, pixel/token gradients (blue helps, warm hurts), and `explain_context` |
# | `encoders.Network(cnn, train=encoders.Supervised())` | Train and freeze a custom PyTorch backbone inside `Tabularizer` |
#
# See the [lazy encoders guide](https://lazy-tfm.readthedocs.io/en/latest/guide/encoders.html)
# for custom encoders, `lazy.Source` tuning, and irregular time series.
