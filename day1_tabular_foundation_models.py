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
# # Day 1: Tabular Foundation Models, Uncertainty, and Interpretability with `lazy`
#
# [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joshspeagle/tap-2026-lazy-workshop/blob/main/day1_tabular_foundation_models.ipynb)
# [![View on GitHub](https://img.shields.io/badge/View%20on-GitHub-181717?logo=github)](https://github.com/joshspeagle/tap-2026-lazy-workshop/blob/main/day1_tabular_foundation_models.ipynb)
#
# **University of Arizona TAP Workshop (Day 1 of 2), 15 December 2026 (90 minutes)**
#
# > **TL;DR:** Tabular foundation models give you full, calibrated conditional
# > densities $p(y \mid x)$ in one forward pass with zero task-specific training
# > loop. Today we build intuition for when in-context Bayesian inference works,
# > watch it fail under extrapolation and selection bias, score and ensemble
# > full distributions with `lazy`, and probe predictions with `lazy.interp`.
#
# Standard ML pipelines compress a training table into model weights during
# optimization and discard raw training rows at test time. Tabular foundation
# models (TFMs) invert that setup: pretrained offline on synthetic tables, a
# frozen network reads labeled **context** rows directly alongside unlabeled
# **query** rows and outputs $p(y \mid x)$ in a single forward pass. Here we
# slow down and poke at real code with [`lazy`](https://lazy-tfm.readthedocs.io),
# which wraps seven TFM backends (`tabpfn`, `tabicl`, `limix`, `tabfm`, `kumo`,
# `causilo`, and `seldon`) behind one scikit-learn interface.
#
# %% [markdown]
# ## Workshop Roadmap (90 Minutes)
#
# | Block | Time | Core Focus | Key Artifact |
# |---|---|---|---|
# | **0. Setup and Helpers** | 0:00 to 0:08 | Colab T4 switch, install, hardware check, and display helpers | GPU diagnostics and estimator registry |
# | **1. How TFMs Work** | 0:08 to 0:28 | Chirp gap puzzle, `predict_distribution()`, PPD & scoring demos, extrapolation limit, **Explore 1** | **Fig 1A to 1E, Table 1** |
# | **2. `lazy` API & Grids** | 0:28 to 0:46 | Pinned `TabArena` / `CTR23` splits, 5-model `tabarena_houses` weighted pool, `Grid` log transform *(Optional Skip A)*, **Explore 2** | **Table 2, Table 3, Fig 2A to 2D** |
# | **3. Shift & Efficiency** | 0:46 to 1:05 | Sample-efficiency curve vs. GBT, covariate-shift diagnosis, 150-row in-context repair, **Explore 3** | **Fig 3A, Table 4, Fig 3B, Fig 3C** |
# | **4. `lazy.interp`** | 1:05 to 1:27 | `houses` permutation/groups/`buildup`, method guide, `concrete` LOCO/Shapley/IG/`explain_context`, **Explore 4** *(Skip B)* | **Fig 4A to 4F, Table 5, Table 6** |
# | **5. Optional DC1 Photo-$z$** | Post-workshop | Real LSST DESC DC1 photometric redshifts (`RUN_DC1 = False`, ~1 GB Zenodo download) | `diagnostic_panel`, biased-split repair |
# | **6. Wrapping Up** | 1:27 to 1:30 | Practical takeaways, API quick reference, and Day 2 preview | Checklist and cheat sheet |
#
# Cells labeled **Explore** are short 5-minute detours: make a quick guess before
# hitting run, edit the uppercase `EX_*` settings, and compare outputs.

# %% [markdown]
# ## 0. Setup, Hardware Check, and Helpers
#
# Before running anything on Google Colab, switch your runtime to a free T4 GPU
# (*Runtime -> Change runtime type -> T4 GPU*). Its 15 GB of VRAM fits all
# workshop sections once the checkpoints download on first use. The install
# cell below installs `lazy-tfm` with both `tabpfn` and `tabicl` (pinning
# `scikit-learn<1.10` for `tabpfn` compatibility).
#
# > **Side note:** If Colab pops up a restart dialog after `%pip` updates
# > `scikit-learn`, or if you re-run the install cell after an error, click
# > *Runtime -> Restart session* and start back at the **Imports** cell below.
# > Putting `SCIPY_ARRAY_API=1` at the top of Imports keeps the flag active
# > after a session restart before `scipy` or `sklearn` loads.

# %% Install lazy-tfm and backends on Colab
import os
import sys

# Required by TabPFN + scikit-learn before scipy or sklearn is imported.
os.environ["SCIPY_ARRAY_API"] = "1"

if "google.colab" in sys.modules:
    # Jupytext uncomments %pip automatically when converting to .ipynb.
    # %pip install -q 'scikit-learn<1.10' 'lazy-tfm[tabpfn,tabicl] @ git+https://github.com/biprateep/lazy-tfm'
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

# Core lazy modules alongside sklearn/PyTorch baselines.
import lazy
from lazy import datasets
from lazy import interp
from lazy import metrics
from lazy import plotting
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import sklearn
from sklearn import ensemble
from sklearn import gaussian_process
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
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

# Check GPU availability, installed versions, and registered backends.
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
    "| Registered backends:",
    ", ".join(lazy.list_estimators()),
)

# %% [markdown]
# All the plotting boilerplate, table formatting, and CUDA memory cleanup
# (`release_models`) live in the next cell so the walkthrough cells stay focused
# on `lazy`'s API. Colab collapses it by default; click *Show code* if you want
# to look inside.

# %% Workshop display and plotting helpers cellView="form"
#@title Workshop display and plotting helpers
def rmse(
    y_pred: npt.ArrayLike,
    y_true: npt.ArrayLike,
) -> float:
    """Computes root-mean-square error in the target's units.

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


def show_table(
    frame: pd.DataFrame | pd.Series,
    decimals: int = 4,
) -> None:
    """Displays a rounded table cleanly in Colab notebooks or terminal logs.

    Args:
        frame: Table or Series to display (arbitrary shape).
        decimals: Number of decimal places to round floats to.
    """
    rounded = frame.round(decimals)
    if ipython_display is not None:
        ipython_display.display(rounded)
    else:
        print(rounded.to_string())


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
    """Drops named model bindings if present, then clears CUDA and lazy caches.

    Args:
        namespace: Calling scope mapping (such as ``globals()``).
        names: Variable names to remove safely without raising ``NameError``.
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
    point: str = "mean",
) -> tuple[dict[str, float | str], npt.NDArray[np.float64]]:
    """Extracts grid scores, intervals, and PIT from one predicted distribution.

    Args:
        dist: Distribution returned by ``predict_distribution``.
        grid: Evaluation grid for binned density scores.
        y_true: Ground-truth targets, shape (n_samples,).
        label: Row label in the comparison table.
        elapsed_s: Wall-clock runtime in seconds to record.
        point: Point summary name passed to ``metrics.summarize``.

    Returns:
        Tuple ``(summary_row, pit_values)`` with scalar metrics and PIT array.
    """
    pdfs = dist.on_grid(grid)
    point_pred = metrics.grid_point_estimate(grid, pdfs, point)
    lo68, hi68 = dist.interval(0.68).T
    lo95, hi95 = dist.interval(0.95).T
    pit_vals = np.asarray(dist.pit(y_true), dtype=np.float64)
    ev = metrics.summarize(y_true, grid, pdfs, point=point, label=label)
    summary_row: dict[str, float | str] = {
        "model": label,
        "pred_s": elapsed_s,
        "rmse": rmse(point_pred, y_true),
        "cde_loss": float(ev["cde_loss"].iloc[0]),
        "crps": float(ev["crps"].iloc[0]),
        "nll": float(ev["nll"].iloc[0]),
        "cov_68": empirical_coverage(y_true, lo68, hi68),
        "cov_95": empirical_coverage(y_true, lo95, hi95),
        "pit_ks": float(ev["pit_ks"].iloc[0]),
    }
    return summary_row, pit_vals


def _plot_chirp_slice(
    ax_slice: plt.Axes,
    centers: npt.NDArray[np.float64],
    pdf_row: npt.NDArray[np.float64],
    estimates: Mapping[str, npt.NDArray[np.float64]],
    row_idx: int,
    title_text: str,
    y_bounds: tuple[float, float],
) -> None:
    """Plots a single 1-D conditional density slice inside active y bounds."""
    keep = (centers >= y_bounds[0]) & (centers <= y_bounds[1])
    c_win, p_win = centers[keep], pdf_row[keep]
    ax_slice.plot(c_win, p_win, color="#0072B2", lw=1.8)
    ax_slice.fill_between(c_win, p_win, color="#0072B2", alpha=0.18)
    styles = [
        ("mean", "--", "#E69F00"),
        ("median", "-.", "#CC79A7"),
        ("mode", ":", "#000000"),
    ]
    for name, linestyle, color in styles:
        val = float(estimates[name][row_idx])
        ax_slice.axvline(
            val, color=color, ls=linestyle, lw=1.5, label=f"{name}: {val:.2f}"
        )
    ax_slice.set_xlim(*y_bounds)
    ax_slice.set_title(title_text, fontsize=10)
    ax_slice.set_xlabel("$y$")
    ax_slice.set_ylabel("$p(y \\mid x)$")
    ax_slice.legend(fontsize=8, frameon=False)


def _plot_chirp_field(
    ax_field: plt.Axes,
    fig: plt.Figure,
    x_values: npt.ArrayLike,
    centers: npt.NDArray[np.float64],
    pdfs: npt.NDArray[np.float64],
    train_x: pd.DataFrame,
    train_y: npt.ArrayLike,
    dense_x: float,
    gap_mid: float,
    y_bounds: tuple[float, float],
) -> None:
    """Plots the 2-D TFM density heatmap and context points on the chirp."""
    keep = (centers >= y_bounds[0]) & (centers <= y_bounds[1])
    mesh = ax_field.pcolormesh(
        x_values, centers[keep], pdfs[:, keep].T,
        shading="auto", cmap="magma", rasterized=True,
    )
    ax_field.plot(
        train_x["x"], train_y, ".", ms=2.4, color="white",
        alpha=0.65, label="Context",
    )
    ax_field.axvline(
        dense_x, color="#56B4E9", ls="--", lw=1.2, label="Dense slice"
    )
    ax_field.axvline(
        gap_mid, color="#009E73", ls="--", lw=1.2, label="Gap slice"
    )
    ax_field.set_ylim(*y_bounds)
    ax_field.set_ylabel("$y$")
    ax_field.set_title("TabPFN predictive density $p(y \\mid x)$ on chirp")
    fig.colorbar(mesh, ax=ax_field, label="$p(y \\mid x)$")
    ax_field.legend(loc="upper left", frameon=False, labelcolor="white")


def _plot_chirp_comparison(
    ax_comp: plt.Axes,
    x_values: npt.ArrayLike,
    med: npt.NDArray[np.float64],
    lo68: npt.NDArray[np.float64],
    hi68: npt.NDArray[np.float64],
    gp_mean: npt.NDArray[np.float64],
    gp_std: npt.NDArray[np.float64],
    gbt_pred: npt.NDArray[np.float64],
    test_x: pd.DataFrame,
    test_y: npt.ArrayLike,
) -> None:
    """Plots TabPFN median/68% band against GP, GBT, and gap test points."""
    ax_comp.fill_between(
        x_values, lo68, hi68, color="#0072B2", alpha=0.22,
        label="TabPFN 68% interval",
    )
    ax_comp.plot(
        x_values, med, color="#0072B2", lw=1.8, label="TabPFN median"
    )
    ax_comp.fill_between(
        x_values, gp_mean - gp_std, gp_mean + gp_std,
        color="#D55E00", alpha=0.18, label="GP $\\pm 1\\sigma$",
    )
    ax_comp.plot(
        x_values, gp_mean, color="#D55E00", ls="--", lw=1.4, label="GP mean"
    )
    ax_comp.plot(
        x_values, gbt_pred, color="#009E73", ls=":", lw=1.4,
        label="GBT point prediction",
    )
    ax_comp.plot(
        test_x["x"], test_y, "*", ms=3.5, color="black", alpha=0.65,
        label="Held-out gap truth",
    )
    ax_comp.set_xlabel("$x$")
    ax_comp.set_ylabel("$y$")
    y_lo, y_hi = ax_comp.get_ylim()
    ax_comp.set_ylim(y_lo, y_hi + 0.16 * (y_hi - y_lo))
    ax_comp.legend(ncol=3, loc="upper left", fontsize=8, frameon=False)


def plot_chirp_overview(
    train_x: pd.DataFrame,
    train_y: npt.ArrayLike,
    test_x: pd.DataFrame,
    test_y: npt.ArrayLike,
    x_sweep: pd.DataFrame,
    dist_sweep: lazy.distributions.Distribution,
    grid: lazy.Grid,
    gp_mean: npt.NDArray[np.float64],
    gp_std: npt.NDArray[np.float64],
    gbt_pred: npt.NDArray[np.float64],
) -> None:
    """Plots TFM density heatmap, GP/GBT comparison, and dense vs gap slices."""
    pdfs = dist_sweep.on_grid(grid)
    med = metrics.grid_point_estimate(grid, pdfs, "median")
    lo68, hi68 = dist_sweep.interval(0.68).T
    pts_all = metrics.grid_point_estimates(grid, pdfs)
    gap_mid = float(np.median(test_x["x"]))
    dense_x = 7.0
    idx_dense = int(np.argmin(np.abs(x_sweep["x"] - dense_x)))
    idx_gap = int(np.argmin(np.abs(x_sweep["x"] - gap_mid)))

    y_arr = np.asarray(train_y, dtype=np.float64)
    y_bounds = (float(y_arr.min()) - 1.2, float(y_arr.max()) + 1.2)
    fig = plt.figure(figsize=(9.5, 7.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.15, 0.9])
    ax0 = fig.add_subplot(gs[0, :])
    _plot_chirp_field(
        ax0, fig, x_sweep["x"], grid.centers, pdfs,
        train_x, train_y, dense_x, gap_mid, y_bounds,
    )
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    _plot_chirp_comparison(
        ax1, x_sweep["x"], med, lo68, hi68,
        gp_mean, gp_std, gbt_pred, test_x, test_y,
    )
    _plot_chirp_slice(
        fig.add_subplot(gs[2, 0]), grid.centers, pdfs[idx_dense], pts_all,
        idx_dense, f"Dense context slice ($x={dense_x:.2f}$)", y_bounds,
    )
    _plot_chirp_slice(
        fig.add_subplot(gs[2, 1]), grid.centers, pdfs[idx_gap], pts_all,
        idx_gap, f"Middle information gap ($x={gap_mid:.2f}$)", y_bounds,
    )
    plt.show()


def plot_chirp_extrapolation(
    x_vals: npt.ArrayLike,
    centers: npt.NDArray[np.float64],
    pdfs_extrap: npt.NDArray[np.float64],
    med_extrap: npt.NDArray[np.float64],
    lo95_e: npt.NDArray[np.float64],
    hi95_e: npt.NDArray[np.float64],
    y_bounds: tuple[float, float] = (-5.2, 5.2),
) -> None:
    """Plots TFM density degradation outside the [0, 10] context support."""
    keep = (centers >= y_bounds[0]) & (centers <= y_bounds[1])
    fig, ax = plt.subplots(figsize=(9.0, 3.4), layout="constrained")
    mesh = ax.pcolormesh(
        x_vals, centers[keep], pdfs_extrap[:, keep].T,
        shading="auto", cmap="magma", rasterized=True,
    )
    ax.plot(x_vals, med_extrap, color="#56B4E9", lw=1.6, label="Median")
    ax.plot(
        x_vals, lo95_e, color="white", ls="--", lw=1.1, label="95% interval"
    )
    ax.plot(x_vals, hi95_e, color="white", ls="--", lw=1.1)
    ax.axvspan(-2.5, 0.0, color="gray", alpha=0.28, label="Extrapolation")
    ax.axvspan(10.0, 12.5, color="gray", alpha=0.28)
    ax.axvline(0.0, color="white", ls=":", lw=1.0)
    ax.axvline(10.0, color="white", ls=":", lw=1.0)
    ax.set_ylim(*y_bounds)
    ax.set_xlabel("$x$ (context spans $[0, 10]$)")
    ax.set_ylabel("$y$")
    ax.set_title("Extrapolation outside context support flattens predictions")
    fig.colorbar(mesh, ax=ax, label="$p(y \\mid x)$")
    ax.legend(
        ncol=3, loc="upper left", fontsize=8, frameon=False, labelcolor="white"
    )
    plt.show()


def plot_calibration_trio(
    pit_by_model: Mapping[str, npt.ArrayLike],
) -> None:
    """Plots PIT histogram, PIT Q-Q, and empirical vs nominal coverage."""
    fig, (ax_pit, ax_qq, ax_cov) = plt.subplots(
        1, 3, figsize=(11.0, 3.4), layout="constrained"
    )
    for name, pit_vals in pit_by_model.items():
        plotting.plot_pit(pit_vals, ax=ax_pit, label=name)
        plotting.plot_pit_qq(pit_vals, ax=ax_qq, label=name)
        plotting.plot_coverage(pit_vals, ax=ax_cov, label=name)
    ax_pit.set_title("PIT histogram")
    ax_qq.set_title("PIT Q-Q")
    ax_cov.set_title("Empirical vs nominal coverage")
    for ax in (ax_pit, ax_qq, ax_cov):
        ax.legend(fontsize=8, frameon=False)
    plt.show()


def plot_learning_curve(curve: pd.DataFrame, target_name: str) -> None:
    """Plots CDE loss and RMSE vs log context size for TabPFN and GBT."""
    fig, (ax_cde, ax_rmse) = plt.subplots(
        1, 2, figsize=(9.4, 3.5), layout="constrained"
    )
    ax_cde.plot(
        curve["n_context"], curve["tfm_cde"], "o-", color="#0072B2", lw=1.8
    )
    ax_cde.set_xscale("log")
    ax_cde.set_xlabel("Context rows $N_{\\mathrm{ctx}}$")
    ax_cde.set_ylabel("CDE loss (lower is better)")
    ax_cde.set_title("Density accuracy sharpens with context")

    ax_rmse.plot(
        curve["n_context"], curve["tfm_rmse"], "o-", color="#0072B2",
        lw=1.8, label="TabPFN (mean)",
    )
    ax_rmse.plot(
        curve["n_context"], curve["gbt_rmse"], "s--", color="#D55E00",
        lw=1.5, label="HistGBT baseline",
    )
    ax_rmse.set_xscale("log")
    ax_rmse.set_xlabel("Context rows $N_{\\mathrm{ctx}}$")
    ax_rmse.set_ylabel(f"RMSE ({target_name})")
    ax_rmse.set_title("Low-label advantage from structural priors")
    ax_rmse.legend(frameon=False)
    plt.show()


def plot_shift_repair(
    pit_before: npt.ArrayLike,
    pit_after: npt.ArrayLike,
    y_target: npt.ArrayLike,
    pred_before: npt.ArrayLike,
    pred_after: npt.ArrayLike,
    cal_count: int,
    shift_col: str,
) -> None:
    """Plots PIT calibration and prediction errors before vs after repair."""
    err_before = np.asarray(pred_before) - np.asarray(y_target)
    err_after = np.asarray(pred_after) - np.asarray(y_target)
    fig, (ax_pit, ax_err) = plt.subplots(
        1, 2, figsize=(9.6, 3.5), layout="constrained"
    )
    plotting.plot_pit(pit_before, ax=ax_pit, label="Shifted context only")
    plotting.plot_pit(
        pit_after, ax=ax_pit, label=f"+ {cal_count} calibration rows"
    )
    ax_pit.set_title(f"PIT calibration under {shift_col} shift")
    ax_pit.legend(fontsize=8, frameon=False)

    ax_err.hist(
        err_before, bins=35, density=True, histtype="step", lw=1.8,
        color="#0072B2", label=f"Shifted (med={np.median(err_before):+.3f})",
    )
    ax_err.hist(
        err_after, bins=35, density=True, histtype="step", lw=1.8,
        color="#D55E00", label=f"Repaired (med={np.median(err_after):+.3f})",
    )
    ax_err.axvline(0.0, color="black", ls="--", lw=1.0)
    ax_err.set_xlabel("Prediction residual $(\\hat{y} - y)$")
    ax_err.set_ylabel("Density")
    ax_err.set_title("In-context calibration removes bias")
    ax_err.legend(fontsize=8, frameon=False)
    plt.show()


def plot_distractor_impact(
    ex_df: pd.DataFrame,
    grid: lazy.Grid,
    pdf_clean: npt.NDArray[np.float64],
    pdf_noisy: npt.NDArray[np.float64],
    y_true: npt.ArrayLike,
    row_idx: int = 0,
) -> None:
    """Plots metric degradation and a sample PDF under distractor noise."""
    fig, (ax_bar, ax_pdf) = plt.subplots(
        1, 2, figsize=(9.4, 3.3), layout="constrained"
    )
    x_pos = np.arange(2)
    width = 0.34
    labels = list(ex_df.index)
    ax_bar.bar(
        x_pos - width / 2, [ex_df.iloc[0]["crps"], ex_df.iloc[0]["rmse"]],
        width, color="#0072B2", label=labels[0],
    )
    ax_bar.bar(
        x_pos + width / 2, [ex_df.iloc[1]["crps"], ex_df.iloc[1]["rmse"]],
        width, color="#D55E00", label=labels[1],
    )
    ax_bar.set_xticks(x_pos, ["CRPS", "RMSE"])
    ax_bar.set_ylabel("Score (lower is better)")
    ax_bar.set_title("Distractor impact on chirp accuracy")
    ax_bar.legend(fontsize=8, frameon=False)

    truth_val = float(np.asarray(y_true)[row_idx])
    y_bounds = (float(np.min(y_true)) - 1.5, float(np.max(y_true)) + 1.5)
    keep = (grid.centers >= y_bounds[0]) & (grid.centers <= y_bounds[1])
    c_win = grid.centers[keep]
    ax_pdf.plot(
        c_win, pdf_clean[row_idx, keep], color="#0072B2", lw=1.8,
        label=labels[0],
    )
    ax_pdf.plot(
        c_win, pdf_noisy[row_idx, keep], color="#D55E00", ls="--", lw=1.6,
        label=labels[1],
    )
    ax_pdf.axvline(
        truth_val, color="black", ls=":", lw=1.3, label=f"Truth={truth_val:.2f}"
    )
    ax_pdf.set_xlim(*y_bounds)
    ax_pdf.set_xlabel("$y$")
    ax_pdf.set_ylabel("$p(y \\mid x)$")
    ax_pdf.set_title(f"Gap row {row_idx} conditional density")
    ax_pdf.legend(fontsize=8, frameon=False)
    plt.show()


def plot_houses_benchmark(rows_df: pd.DataFrame) -> None:
    """Plots 5-model RMSE alongside 3-TFM CRPS on tabarena_houses."""
    fig, (ax_rmse, ax_crps) = plt.subplots(
        1, 2, figsize=(9.6, 3.2), layout="constrained"
    )
    names = list(rows_df.index)
    colors = [
        "gray" if np.isnan(val) else "#0072B2" for val in rows_df["crps"]
    ]
    y_pos = np.arange(len(names))
    ax_rmse.barh(y_pos, rows_df["rmse"], color=colors)
    ax_rmse.set_yticks(y_pos, names)
    ax_rmse.invert_yaxis()
    ax_rmse.set_xlabel("RMSE (log USD, lower is better)")
    ax_rmse.set_title("Point accuracy across all 5 models")

    tfm_df = rows_df.dropna(subset=["crps"])
    y_tfm = np.arange(len(tfm_df))
    ax_crps.barh(
        y_tfm, tfm_df["crps"], color=["#0072B2", "#009E73", "#56B4E9"]
    )
    ax_crps.set_yticks(y_tfm, tfm_df.index)
    ax_crps.invert_yaxis()
    ax_crps.set_xlabel("CRPS (log USD, lower is better)")
    ax_crps.set_title("Full-density score across TFM backends")
    plt.show()


def plot_insurance_pdfs(
    grid: lazy.Grid,
    pdfs_lin: npt.NDArray[np.float64],
    pdfs_log: npt.NDArray[np.float64],
    y_true: npt.ArrayLike,
    seed: int = 42,
) -> None:
    """Overlays linear and log-rebinned densities on six insurance queries."""
    truth = np.asarray(y_true, dtype=np.float64)
    pick_rng = np.random.default_rng(seed)
    idx_draw = pick_rng.choice(len(truth), size=6, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2), layout="constrained")
    pairs = zip(axes.flat, idx_draw, strict=True)
    for panel_i, (ax, row_i) in enumerate(pairs):
        peak = np.maximum(pdfs_lin[row_i], pdfs_log[row_i])
        active = grid.centers[peak >= 0.01 * float(peak.max())]
        x_lo = min(float(active.min()), float(truth[row_i])) * 0.65
        x_hi = max(float(active.max()), float(truth[row_i])) * 1.45
        ax.plot(
            grid.centers, pdfs_lin[row_i], color="#0072B2", lw=1.6,
            label="Linear fit",
        )
        ax.plot(
            grid.centers, pdfs_log[row_i], color="#D55E00", ls="--", lw=1.5,
            label="Log fit (rebinned)",
        )
        ax.axvline(
            truth[row_i], color="black", ls=":", lw=1.2,
            label=f"True=${truth[row_i]:,.0f}",
        )
        ax.set_xscale("log")
        ax.set_xlim(
            max(float(grid.edges[0]), x_lo), min(float(grid.edges[-1]), x_hi)
        )
        ax.set_title(f"Test policy {row_i}", fontsize=9)
        if panel_i >= 3:
            ax.set_xlabel("Medical charges (USD)")
        if panel_i % 3 == 0:
            ax.set_ylabel("Linear density $p(y \\mid x)$")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(
        "Linear vs. mass-conserving log-space PDFs on insurance", fontsize=11
    )
    plt.show()


def plot_fold_comparison(
    split_df: pd.DataFrame,
    task_name: str,
    backend: str,
) -> None:
    """Plots per-fold TFM vs. GBT RMSE across pinned OpenML splits."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
    folds = split_df["fold"].to_numpy()
    width = 0.34
    ax.bar(
        folds - width / 2, split_df["tfm_rmse"], width,
        color="#0072B2", label=f"{backend} RMSE",
    )
    ax.bar(
        folds + width / 2, split_df["gbt_rmse"], width,
        color="#D55E00", label="HistGBT RMSE",
    )
    ax.axhline(
        float(split_df["tfm_rmse"].mean()), color="#0072B2", ls="--", lw=1.1
    )
    ax.axhline(
        float(split_df["gbt_rmse"].mean()), color="#D55E00", ls=":", lw=1.1
    )
    ax.set_xticks(folds, [f"Fold {int(f)}" for f in folds])
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title(f"{task_name}: fold-to-fold RMSE comparison")
    ax.legend(fontsize=8, frameon=False)
    plt.show()


def plot_calibration_sweep(
    sweep_df: pd.DataFrame,
    pit_before: npt.ArrayLike,
    pit_after: npt.ArrayLike,
    cal_n: int,
    shift_col: str,
) -> None:
    """Plots PIT KS and 68% coverage across calibration sample sizes."""
    fig, (ax_sw, ax_pit) = plt.subplots(
        1, 2, figsize=(9.4, 3.3), layout="constrained"
    )
    cal_counts = sweep_df.index.to_numpy()
    ax_sw.plot(
        cal_counts, sweep_df["pit_ks"], "o-", color="#0072B2", lw=1.8,
        label="PIT KS (lower is better)",
    )
    ax_sw.plot(
        cal_counts, sweep_df["cov_68"], "s--", color="#D55E00", lw=1.6,
        label="Empirical 68% coverage",
    )
    ax_sw.axhline(0.68, color="black", ls=":", lw=1.0, label="Nominal 0.68")
    ax_sw.set_xlabel("Calibration rows added")
    ax_sw.set_ylabel("Metric value")
    ax_sw.set_title(f"Calibration recovery under {shift_col} shift")
    ax_sw.legend(fontsize=8, frameon=False)

    plotting.plot_pit(pit_before, ax=ax_pit, label="0 cal rows")
    plotting.plot_pit(pit_after, ax=ax_pit, label=f"+ {cal_n} cal rows")
    ax_pit.set_title("PIT distribution before vs. after")
    ax_pit.legend(fontsize=8, frameon=False)
    plt.show()


def plot_method_comparison(comp_df: pd.DataFrame) -> None:
    """Plots grouped CRPS attributions across four lazy.interp methods."""
    methods = [
        ("perm_crps", "Permutation", "#0072B2"),
        ("loco_crps", "LOCO", "#009E73"),
        ("shap_crps", "Shapley", "#D55E00"),
        ("ig_crps", "Integrated gradients", "#CC79A7"),
    ]
    n_feats = len(comp_df)
    y_pos = np.arange(n_feats)
    height = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    for idx, (col, label, color) in enumerate(methods):
        offset = (idx - 1.5) * height
        ax.barh(
            y_pos + offset, comp_df[col], height, color=color, label=label
        )
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y_pos, comp_df.index)
    ax.invert_yaxis()
    ax.set_xlabel("CRPS attribution (-delta loss, positive helps)")
    ax.set_title("Four attribution methods on concrete compressive strength")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    plt.show()


def plot_regime_importance(regime_df: pd.DataFrame, age_cut: float) -> None:
    """Plots young vs. mature concrete CRPS importance side by side."""
    cols = list(regime_df.columns)
    y_pos = np.arange(len(regime_df))
    height = 0.36
    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout="constrained")
    ax.barh(
        y_pos - height / 2, regime_df[cols[0]], height,
        color="#56B4E9", label=f"Young (<= {age_cut:.0f} d)",
    )
    ax.barh(
        y_pos + height / 2, regime_df[cols[1]], height,
        color="#0072B2", label=f"Mature (> {age_cut:.0f} d)",
    )
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y_pos, regime_df.index)
    ax.invert_yaxis()
    ax.set_xlabel("CRPS importance (positive helps)")
    ax.set_title("Concrete curing-regime shift across ingredients")
    ax.legend(fontsize=8, frameon=False)
    plt.show()


def score_point_baseline(
    label: str,
    estimator: object,
    x_tr: pd.DataFrame,
    y_tr: npt.ArrayLike,
    x_te: pd.DataFrame,
    y_te: npt.ArrayLike,
) -> dict[str, float | str]:
    """Fits a point-only scikit-learn baseline and formats a summary row.

    Args:
        label: Model display name for the comparison table.
        estimator: Unfitted scikit-learn regressor with ``fit`` and ``predict``.
        x_tr: Training feature table, shape (n_train, n_features).
        y_tr: Training targets, shape (n_train,).
        x_te: Test feature table, shape (n_test, n_features).
        y_te: Test targets, shape (n_test,).

    Returns:
        Dictionary matching ``score_distribution`` columns with ``NaN``
        for distributional scores.
    """
    t0 = time.perf_counter()
    pred = estimator.fit(x_tr, y_tr).predict(x_te)
    return {
        "model": label,
        "pred_s": time.perf_counter() - t0,
        "rmse": rmse(pred, y_te),
        "cde_loss": np.nan,
        "crps": np.nan,
        "nll": np.nan,
        "cov_68": np.nan,
        "cov_95": np.nan,
        "pit_ks": np.nan,
    }


def score_chirp_indomain(seed: int = 42) -> dict[str, float | str]:
    """Scores a fast in-domain random holdout on noisy chirp observations.

    Args:
        seed: Random seed controlling train/test split and TabPFN fit.

    Returns:
        Summary dictionary matching ``score_distribution`` columns.
    """
    split_rng = np.random.default_rng(seed)
    x_all, y_all = datasets.load_dataset(
        "chirp", return_X_y=True, n_samples=1_000,
        noise=0.2, n_gaps=0, random_state=seed,
    )
    perm = split_rng.permutation(len(x_all))
    m_id = lazy.LazyModel("tabpfn", random_state=seed).fit(
        x_all.iloc[perm[:800]], y_all[perm[:800]]
    )
    t0 = time.perf_counter()
    dist_id = m_id.predict_distribution(x_all.iloc[perm[800:]])
    elapsed = time.perf_counter() - t0
    row_id, _ = score_distribution(
        dist_id, m_id.grid_, y_all[perm[800:]],
        "TabPFN (in-domain holdout, noisy y)", elapsed, "median",
    )
    del m_id
    free_gpu_memory()
    return row_id


def gaussian_pdf(
    x: npt.NDArray[np.float64],
    mean: float,
    std: float,
) -> npt.NDArray[np.float64]:
    """Evaluates a 1-D Gaussian density on grid ``x``."""
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2.0 * np.pi))


def plot_ppd_gap_intuition(
    x_grid: npt.NDArray[np.float64],
    curves: npt.NDArray[np.float64],
    y_grid: npt.NDArray[np.float64],
    pdf_edge: npt.NDArray[np.float64],
    pdf_gap: npt.NDArray[np.float64],
    x_obs: npt.NDArray[np.float64],
    y_obs: npt.NDArray[np.float64],
    gap_mid: float,
) -> None:
    """Plots candidate curves across a gap beside marginalized edge/gap slices.

    Args:
        x_grid: Dense horizontal grid over the gap region, shape (n_x,).
        curves: Sampled mechanism curves matching edges, shape (n_m, n_x).
        y_grid: Target grid coordinates, shape (n_y,).
        pdf_edge: Density slice near dense context points, shape (n_y,).
        pdf_gap: Marginalized bimodal density at ``gap_mid``, shape (n_y,).
        x_obs: Observed context x locations outside gap, shape (n_obs,).
        y_obs: Observed context targets matching ``x_obs``, shape (n_obs,).
        gap_mid: Center x coordinate of the gap slice.
    """
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(9.6, 3.3), layout="constrained"
    )
    for idx, curve in enumerate(curves):
        col = "#0072B2" if idx % 2 == 0 else "#D55E00"
        ax0.plot(x_grid, curve, color=col, alpha=0.55, lw=1.4)
    ax0.scatter(
        x_obs, y_obs, color="#000000", s=24, zorder=4, label="Context edge"
    )
    ax0.axvline(gap_mid, color="0.45", ls="--", lw=1.0, label="Gap midpoint")
    ax0.set(xlabel="x", ylabel="y", title="Consistent edge curves diverge")
    ax0.legend(fontsize=8, frameon=False)

    ax1.plot(y_grid, pdf_edge, color="#0072B2", lw=2.0, label="Near data")
    ax1.plot(y_grid, pdf_gap, color="#D55E00", lw=2.0, label="Gap midpoint")
    ax1.fill_between(y_grid, pdf_gap, color="#D55E00", alpha=0.16)
    ax1.set(
        xlabel="y", ylabel="Density", title="Marginalizing surviving curves"
    )
    ax1.legend(fontsize=8, frameon=False)
    plt.show()


def plot_scoring_and_pit_demo(
    y_centers: npt.NDArray[np.float64],
    densities: Mapping[
        str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ],
    y_star: float,
    score_df: pd.DataFrame,
) -> None:
    """Plots identical-mean toy densities, proper scores, and PIT shapes.

    Args:
        y_centers: Shared evaluation grid centers, shape (n_bins,).
        densities: Mapping ``{label: (pdf_1d, pit_draws)}`` per regime.
        y_star: Realized scalar observation highlighted on density panel.
        score_df: Summary table indexed by label with ``crps``, ``nll``,
            and ``cde_loss``.
    """
    palette = ["#0072B2", "#D55E00", "#009E73"]
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(9.8, 3.6), layout="constrained"
    )
    bins = np.linspace(0.0, 1.0, 13)
    for (label, (pdf_1d, pit_draws)), col in zip(
        densities.items(), palette, strict=True
    ):
        ax0.plot(y_centers, pdf_1d, color=col, lw=1.9, label=label)
        ax1.hist(
            pit_draws, bins=bins, density=True, histtype="step", lw=1.9,
            color=col, label=label,
        )

    ax0.axvline(
        y_star, color="#000000", ls="--", lw=1.2, label=f"y*={y_star:.2f}"
    )
    rows = [
        f"{k.split()[0]}: CRPS={v['crps']:.2f}, "
        f"NLL={v['nll']:.2f}, CDE={v['cde_loss']:.2f}"
        for k, v in score_df.iterrows()
    ]
    ax0.text(
        0.03, 0.96, "Mean=0 (equal RMSE)\n" + "\n".join(rows),
        transform=ax0.transAxes, va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.9},
    )
    ax0.set(
        xlabel="y", ylabel="Density", ylim=(0.0, 1.18),
        title="Same mean, different scores",
    )
    ax0.legend(loc="upper right", fontsize=7.5, frameon=False)

    ax1.axhline(1.0, color="0.4", ls="--", lw=1.0, label="Uniform(0, 1)")
    ax1.set(
        xlabel="PIT u = F(y)", ylabel="Empirical density", ylim=(0.0, 6.8),
        title="PIT calibration shapes",
    )
    ax1.legend(loc="upper center", fontsize=7.5, frameon=False)
    plt.show()

# %% [markdown]
# ---
# ## 1. How In-Context Tabular Inference Works (The Chirp Puzzle)
#
# Let's start with a puzzle where predicting a single average misses the
# physics: a noisy 1-D wave whose amplitude and oscillation frequency both grow
# across $x \in [0, 10]$,
#
# $$
# y(x) = (1 + 0.2x)\sin\bigl(2\pi(0.2x + 0.015x^2)\bigr) + \varepsilon,
# \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2),\; \sigma = 0.2.
# $$
#
# We punch three gaps out along $x$ and hold those locations aside, keeping
# $\sigma = 0.2$ observation noise on `y_train` and the noise-free curve in
# `y_test`. Inside an empty gap, the oscillation could sit on a crest or a
# trough, so let's compare frozen TabPFN against a stationary GP and GBT.

# %% Load the chirp dataset and fit TabPFN, GP, and GBT
# 1. Load 1,000-row chirp with three masked gaps along x.
X_train, X_test, y_train, y_test = datasets.load_dataset(
    "chirp", split=True, return_X_y=True,
    n_samples=1_000, noise=0.2, n_gaps=3, gap_width=0.14, random_state=SEED,
)
print(f"{len(X_train)} context rows | {len(X_test)} held-out rows inside gaps")

# 2. Store context rows in TabPFN (zero training loops; weights load once).
tfm_chirp = lazy.LazyModel("tabpfn", random_state=SEED)
t0 = time.perf_counter()
tfm_chirp.fit(X_train, y_train)
tfm_fit_s = time.perf_counter() - t0

# 3. Fit stationary RBF GP and tree baselines on the exact same context.
kernel = (
    gaussian_process.kernels.ConstantKernel(1.0, (1e-2, 1e2))
    * gaussian_process.kernels.RBF(0.5, length_scale_bounds=(1e-2, 5.0))
    + gaussian_process.kernels.WhiteKernel(noise_level=0.05)
)
gp_chirp = gaussian_process.GaussianProcessRegressor(
    kernel=kernel, n_restarts_optimizer=1, random_state=SEED
).fit(X_train, y_train)
gbt_chirp = ensemble.HistGradientBoostingRegressor(random_state=SEED).fit(
    X_train, y_train
)

# 4. Inspect cached provenance metadata attached by lazy.
print(
    f"TabPFN fit (caches context; first run loads weights): {tfm_fit_s:.2f} s"
)
print(
    f"provenance_ -> {tfm_chirp.provenance_['backend']} "
    f"{tfm_chirp.provenance_['version']} | transforms="
    f"{tfm_chirp.provenance_['transforms']} | device="
    f"{tfm_chirp.provenance_['device']}"
)

# %% [markdown]
# A single call to `model.predict_distribution(X)` runs the GPU once instead of
# firing separate forward passes for `predict_proba`, `predict`,
# `predict_interval`, and `predict_pit`, returning a `Distribution` object with
# `.mean()`, `.median()`, `.mode()`, `.pdf()`, `.cdf()`, `.ppf()`,
# `.interval()`, `.pit()`, `.rvs()`, and `.on_grid(model.grid_)`. Let's sweep
# across $x \in [0, 10]$ and inspect Figure 1A.

# %% Extract full distributions in one pass and render Fig 1A
# 1. Query full conditional densities across a 400-point grid on [0, 10].
x_sweep = pd.DataFrame({"x": np.linspace(0.0, 10.0, 400)})
t0 = time.perf_counter()
dist_sweep = tfm_chirp.predict_distribution(x_sweep)
sweep_s = time.perf_counter() - t0
print(f"Single predict_distribution sweep (400 rows): {sweep_s:.2f} s")

# 2. Extract baseline curves and render density heatmap + summary slices.
gp_mean, gp_std = gp_chirp.predict(x_sweep, return_std=True)
gbt_pred = gbt_chirp.predict(x_sweep)
plot_chirp_overview(
    X_train, y_train, X_test, y_test, x_sweep,
    dist_sweep, tfm_chirp.grid_, gp_mean, gp_std, gbt_pred,
)

# %% [markdown]
# In Figure 1A, bright ridges along the top heatmap trace the training dots, and
# inside any gap TabPFN splits mass across positive and negative peaks. Across
# the middle band, TabPFN's 68% interval widens with the chirp envelope, while
# the stationary GP fits a unimodal Gaussian across each short gap (`0.159`
# RMSE here without phase splitting) and GBT freezes into flat steps. Near dense
# data ($x = 7.00$), `mean`, `median`, and `mode` agree, while inside the
# middle gap ($x \approx 4.9$), `mode` locks onto one peak and leaves `mean`
# and `median` between modes.
#
# %% [markdown]
# ### Why a Frozen Transformer Produces Bayesian Densities
#
# How can a network whose weights never change output a bimodal density inside a
# gap? Offline pretraining on millions of synthetic causal tables teaches the
# transformer's attention layers to approximate the Bayesian posterior
# predictive distribution (PPD) in one forward pass:
#
# $$
# p(y^* \mid x^*, \mathcal{D}_{\text{ctx}})
# = \int_{\Phi} p(y^* \mid x^*, \phi)\, p(\phi \mid \mathcal{D}_{\text{ctx}})\, \mathrm{d}\phi.
# $$
#
# Here $p(\phi \mid \mathcal{D}_{\text{ctx}})$ down-weights mechanisms that fail
# on context $\mathcal{D}_{\text{ctx}}$, while $p(y^* \mid x^*, \phi)$ scores
# surviving curves at query $x^*$. In `lazy`, `fit` caches encoded context keys
# and values (`kv_cache=True`), and `predict_distribution` evaluates probability
# buckets (`tabpfn`, `limix`), quantile knots (`tabicl`, `kumo`, `causilo`,
# `seldon`), or hierarchical bins (`tabfm`).
#
# Let's build a 1-D toy picture of that integral: when several candidate waves
# match the edges of a gap, averaging them produces a bimodal slice at the
# center (Figure 1B) vs. collapsing near data edge points.

# %% Illustrate Bayesian PPD marginalization across a gap (Fig 1B)
# 1. Sample candidate waves around a gap on [3.6, 6.2] matching edge points.
x_gap_demo = np.linspace(3.6, 6.2, 220)
phases = np.array([0.0, 0.2, 2.9, 3.1, -0.15, 3.25])  # Opposite-phase waves.
curves_demo = np.array([
    1.8 * np.sin(2.0 * np.pi * 0.42 * x_gap_demo + phi) for phi in phases
])
x_edges = np.array([3.65, 3.85, 5.95, 6.15])
y_edges = 1.8 * np.sin(2.0 * np.pi * 0.42 * x_edges)

# 2. Marginalize Gaussian likelihoods into PPD slices at edge vs. midpoint.
y_demo = np.linspace(-3.0, 3.0, 300)
gap_mid_x = 4.90
mid_idx = int(np.argmin(np.abs(x_gap_demo - gap_mid_x)))
edge_idx = 5
pdf_edge_demo = np.mean(
    [gaussian_pdf(y_demo, c[edge_idx], 0.25) for c in curves_demo], axis=0
)
pdf_gap_demo = np.mean(
    [gaussian_pdf(y_demo, c[mid_idx], 0.25) for c in curves_demo], axis=0
)

# 3. Plot candidate trajectories alongside bimodal vs. unimodal PPD slices.
plot_ppd_gap_intuition(
    x_gap_demo, curves_demo, y_demo,
    pdf_edge_demo, pdf_gap_demo, x_edges, y_edges, gap_mid_x,
)

# %% [markdown]
# ### Proper Scoring Rules and Calibration Diagnostics
#
# Cross-entropy pretraining recovers that Bayesian PPD because log-loss is
# strictly proper (Müller et al. 2022; Hollmann et al. 2025). Since RMSE misses
# spread and shape, `lazy` scores full densities $\hat{p}_i(y)$ and CDFs
# $\hat{F}_i(y)$ alongside empirical calibration:
#
# - **`cde_loss`:** Estimates integrated $L^2$ error via
#   $\mathbb{E}[\mathrm{CDE}_i] = \int (\hat{p}_i(y) - p_i(y))^2\,\mathrm{d}y - \int p_i(y)^2\,\mathrm{d}y$,
#   so well-calibrated models turn negative (lower is better, units
#   $[\text{target}]^{-1}$; `model.score()` negates it).
# - **`crps`:** Computes $\frac{1}{n}\sum_i \int (\hat{F}_i(y) - \mathbf{1}\{y \ge y_i\})^2\,\mathrm{d}y$
#   in target units, reducing to MAE for point forecasts.
# - **`nll`:** Evaluates $-\frac{1}{n}\sum_i \ln \max(\hat{p}_i(y_i), 10^{-12})$
#   in nats, heavily penalizing overconfident misses.
# - **Calibration (`pit_ks`, `cov_68`, `cov_95`):** PIT values
#   $u_i = \hat{F}_i(y_i)$ follow $\mathrm{Uniform}(0, 1)$ when calibrated, while
#   U-shapes at 0 and 1 flag overconfidence and central concentration flags
#   underconfidence.
#
# Run this quick simulation to see three identical-mean densities tie on RMSE
# while separating cleanly across `lazy.metrics` and PIT histograms (Figure 1C).

# %% Compare CDE, CRPS, NLL, and PIT on identical-mean toy densities (Fig 1C)
# 1. Build a uniform lazy.Grid and draw 2,000 bimodal truth targets (mean=0).
demo_rng = np.random.default_rng(SEED)
y_demo_grid = np.linspace(-5.0, 5.0, 401)
demo_grid = lazy.Grid.from_edges(
    np.linspace(-5.0125, 5.0125, 402), normalization="histogram"
)
y_draws = np.where(
    demo_rng.random(2_000) < 0.5,
    demo_rng.normal(-1.4, 0.45, size=2_000),
    demo_rng.normal(1.4, 0.45, size=2_000),
)

# 2. Define calibrated, overconfident, and underconfident densities (mean=0).
p_cal = 0.5 * gaussian_pdf(y_demo_grid, -1.4, 0.45) + (
    0.5 * gaussian_pdf(y_demo_grid, 1.4, 0.45)
)
p_cal = p_cal / np.sum(p_cal * demo_grid.widths)
p_over = gaussian_pdf(y_demo_grid, 0.0, 0.45)
p_under = gaussian_pdf(y_demo_grid, 0.0, 2.40)

# 3. Score every density with lazy.metrics and plot PIT histograms.
demo_scores, demo_panel = {}, {}
for name, pdf_1d in [
    ("Calibrated (bimodal)", p_cal),
    ("Overconfident (narrow)", p_over),
    ("Underconfident (wide)", p_under),
]:
    cdf_1d = np.cumsum(pdf_1d * demo_grid.widths)
    cdf_1d = np.clip(cdf_1d / cdf_1d[-1], 0.0, 1.0)
    pdfs_rep = np.broadcast_to(pdf_1d, (len(y_draws), len(y_demo_grid)))
    ev = metrics.summarize(
        y_draws, demo_grid, pdfs_rep, point="mean", label=name
    )
    demo_scores[name] = {
        "crps": float(ev["crps"].iloc[0]),
        "nll": float(ev["nll"].iloc[0]),
        "cde_loss": float(ev["cde_loss"].iloc[0]),
    }
    demo_panel[name] = (pdf_1d, np.interp(y_draws, y_demo_grid, cdf_1d))

demo_df = pd.DataFrame(demo_scores).T
show_table(demo_df, decimals=3)
y_star_demo = float(y_draws[int(np.argmax(y_draws > 1.2))])
plot_scoring_and_pit_demo(y_demo_grid, demo_panel, y_star_demo, demo_df)

# %% [markdown]
# > **Side note on chirp coverage:** The `chirp` loader adds $\sigma = 0.2$
# > observation noise to `y_train` while keeping `y_test` on the noise-free
# > latent curve $f(x)$. Because TabPFN's predictive intervals include that
# > $\sigma = 0.2$ scatter, checking them against noiseless `y_test` inflates
# > `cov_95` toward `1.00`. Next we print latent-curve RMSE directly above
# > Table 1, while Table 1 scores both a noisy **in-domain** holdout and noisy
# > gap observations (`y_test_obs`): the in-domain holdout tracks nominal
# > coverage (`0.67` and `0.97`), while the three gap regions stay slightly
# > conservative (`0.75` and `0.99`) under a broad synthetic prior.

# %% Score in-domain vs noisy gap predictions and check coverage (Table 1)
# 1. Add matched observation noise (sigma=0.2) to gap targets for fair coverage.
chirp_rng = np.random.default_rng(SEED + 1)
y_test_obs = y_test + chirp_rng.normal(0.0, 0.2, size=len(y_test))

# 2. Score gap predictions once using median point summary for bimodal PDFs.
t0 = time.perf_counter()
dist_gap = tfm_chirp.predict_distribution(X_test)
gap_s = time.perf_counter() - t0
gap_row, gap_pit = score_distribution(
    dist_gap, tfm_chirp.grid_, y_test_obs,
    f"TabPFN-{tfm_chirp.provenance_['version']} (3 gaps, noisy y)",
    gap_s, "median",
)

# 3. Compare against a noisy random in-domain split and latent-curve RMSE.
id_row = score_chirp_indomain(SEED)
print(
    f"Latent-curve RMSE inside gaps -> TabPFN median: "
    f"{rmse(dist_gap.median(), y_test):.3f} | "
    f"GP mean: {rmse(gp_chirp.predict(X_test), y_test):.3f} | "
    f"GBT: {rmse(gbt_chirp.predict(X_test), y_test):.3f}"
)
show_table(pd.DataFrame([id_row, gap_row]).set_index("model"), decimals=4)

# %% [markdown]
# Table 1 uses `point="median"` because bimodal gap densities make the median
# steadier than the mean (on log house prices we switch to `"mean"` to compare
# directly against standard RMSE leaderboards).
#
# ### Where In-Context Inference Stops: Extrapolation Beyond Context Support
#
# In-context attention interpolates across patterns seen in $\mathcal{D}_{\text{ctx}}$.
# Push a query beyond the training domain ($x < 0$ or $x > 10$) and a frozen TFM
# settles back toward a flat baseline, while its 95% interval bounds freeze
# horizontally (Figure 1D) instead of expanding with distance from the data.

# %% Probe extrapolation beyond context range [0, 10] (Fig 1D)
# 1. Query outside training range [0, 10] out to [-2.5, 12.5].
x_extrap = pd.DataFrame({"x": np.linspace(-2.5, 12.5, 500)})
dist_extrap = tfm_chirp.predict_distribution(x_extrap)

# 2. Extract density slices, median point prediction, and 95% credible bounds.
pdfs_extrap = dist_extrap.on_grid(tfm_chirp.grid_)
med_extrap = metrics.grid_point_estimate(tfm_chirp.grid_, pdfs_extrap, "median")
lo95_e, hi95_e = dist_extrap.interval(0.95).T

# 3. Plot ceiling plateau and constant interval freeze past context edges.
plot_chirp_extrapolation(
    x_extrap["x"], tfm_chirp.grid_.centers,
    pdfs_extrap, med_extrap, lo95_e, hi95_e,
    (float(y_train.min()) - 1.5, float(y_train.max()) + 1.5),
)

# %% [markdown]
# **Explore 1 (5 min): Chirp Noise, Gaps, and Distractor Columns**
#
# Guess how badly eight pure Gaussian noise columns (`EX_N_DISTRACTORS = 8`)
# hurt `cde_loss` and `cov_68` on a 1-D chirp before running the cell. Toggle
# `EX_*` settings, score against noisy test observations (`y_te_ex_obs`), and
# watch how far the vermilion dashed noisy fit drifts from the blue clean
# `d=1` density in Figure 1E.

# %% Explore 1: chirp noise, gaps, and irrelevant columns (Fig 1E)
EX_NOISE = 0.05
EX_N_GAPS = 2
EX_N_DISTRACTORS = 8  # Appends pure Gaussian noise columns beside x.

# 1. Generate clean chirp split and matching noisy test observations.
ex_rng = np.random.default_rng(SEED)
x_tr_ex, x_te_ex, y_tr_ex, y_te_ex = datasets.load_dataset(
    "chirp", split=True, return_X_y=True, n_samples=1_000,
    noise=EX_NOISE, n_gaps=EX_N_GAPS, gap_width=0.14, random_state=SEED,
)
y_te_ex_obs = y_te_ex + ex_rng.normal(0.0, EX_NOISE, size=len(y_te_ex))

# 2. Compare clean d=1 fit against distractor-padded context on identical grid.
ex_rows = []
ex_pdfs = {}
ex_grid = None
for n_noise in (0, EX_N_DISTRACTORS):
    x_tr_run, x_te_run = x_tr_ex.copy(), x_te_ex.copy()
    if n_noise > 0:
        cols = [f"noise_{j}" for j in range(n_noise)]
        x_tr_run[cols] = ex_rng.normal(size=(len(x_tr_run), n_noise))
        x_te_run[cols] = ex_rng.normal(size=(len(x_te_run), n_noise))
    m_ex = lazy.LazyModel("tabpfn", random_state=SEED).fit(
        x_tr_run, y_tr_ex
    )
    dist_ex = m_ex.predict_distribution(x_te_run)
    ex_grid = m_ex.grid_
    row_ex, _ = score_distribution(
        dist_ex, ex_grid, y_te_ex_obs,
        f"d={x_tr_run.shape[1]} ({n_noise} noise)", point="median",
    )
    ex_rows.append(row_ex)
    ex_pdfs[n_noise] = dist_ex.on_grid(ex_grid)

# 3. Tabulate scores and inspect density slice at middle gap.
ex_df = pd.DataFrame(ex_rows).set_index("model")
show_table(ex_df, decimals=4)
gap_mid_idx = len(y_te_ex) // (2 * max(EX_N_GAPS, 1))
plot_distractor_impact(
    ex_df, ex_grid, ex_pdfs[0], ex_pdfs[EX_N_DISTRACTORS],
    y_te_ex, row_idx=gap_mid_idx,
)

# %% [markdown]
# ---
# ## 2. The `lazy` API, Pinned Benchmarks, and Custom Grids
#
# ### 2A. Reproducible Benchmarks (`TabArena` and `OpenML-CTR23`)
#
# Ad-hoc train/test splits are one of the fastest ways to make benchmark claims
# disagree across papers. To avoid split drift, `lazy` ships pinned OpenML
# splits for [TabArena](https://arxiv.org/abs/2506.16791) (`tabarena_*`, 13
# tasks) and [OpenML-CTR23](https://www.openml.org/s/353) (`ctr23_*`, 35 tasks).
# Passing `split=True, fold=k` pulls fold `k` reproducibly with no extra
# packages. First let's browse the catalog without downloading the tables.

# %% Inspect available suites and TabArena tasks
# 1. Count pinned benchmarks by OpenML suite prefix without downloading data.
catalog = datasets.list_datasets()
print("Datasets per suite prefix:")
print(catalog.groupby(catalog.index.str.split("_").str[0]).size())

# 2. Display metadata for the 13 TabArena tasks.
tabarena_tasks = catalog[catalog.index.str.startswith("tabarena_")][
    ["n_rows", "n_features", "target", "license"]
]
show_table(tabarena_tasks, decimals=0)

# %% [markdown]
# #### One Split, Five Models (`tabarena_houses`)
#
# Every backend in `lazy` shares the same scikit-learn interface, so swapping
# `tabpfn` (5,000 histogram buckets, strong GPU accuracy, non-commercial
# weights) for `tabicl` (999 quantiles, BSD license, fast on CPU) or pooling them
# together takes only a couple lines.
#
# On fold 0 of `tabarena_houses` (13,760 training rows, 6,880 test rows,
# predicting natural-log median house value `LnMedianHouseValue` in log US
# dollars), we combine them with a **weighted geometric pool**:
#
# $$
# p_{\text{pool}}(y \mid x) \propto \prod_{k=1}^K \bigl(p_k(y \mid x) + \epsilon\bigr)^{w_k},
# $$
#
# where `LazyEnsembleModel` normalizes `weights=[4, 1]` to $(0.8, 0.2)$ and
# adds a small floor $\epsilon$ (`1e-10` times uniform grid density) to avoid
# log-zero collapse.

# %% Load tabarena_houses and fit the weighted TabPFN + TabICL geometric pool
# 1. Load pinned fold 0 of tabarena_houses.
train_h, test_h = datasets.load_dataset("tabarena_houses", split=True, fold=0)
print(f"{train_h.description} | {len(train_h):,} train, {len(test_h):,} test")

# 2. Fit weighted 4:1 geometric pool (TabPFN + TabICL), caching both contexts.
pool_h = lazy.LazyEnsembleModel(
    [
        lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        lazy.LazyModel("tabicl", n_estimators=8, random_state=SEED),
    ],
    pooling="geometric",
    weights=[4, 1],
    random_state=SEED,
)
t0 = time.perf_counter()
pool_h.fit(train_h.X, train_h.y)
pool_fit_s = time.perf_counter() - t0
print(f"Ensemble fit (caches both TFM contexts): {pool_fit_s:.2f} s")

# 3. Extract fitted member estimators without extra training passes.
tabpfn_h = pool_h.named_estimators_["tabpfn"]
tabicl_h = pool_h.named_estimators_["tabicl"]

# %% [markdown]
# Unpacking `pool_h.named_estimators_` lets us evaluate both individual TFMs
# and the 4:1 geometric pool on the shared `pool_h.grid_` alongside
# `HistGradientBoostingRegressor` and standardized `Ridge` (`Table 2`,
# `Figure 2A`). Notice on this fold that giving `TabPFN` 4:1 weight cuts
# `cde_loss` (`-5.2330` vs. `-4.8583` for TabPFN alone) while keeping `RMSE` (`0.1820`
# vs. `0.1808`), `CRPS` (`0.0801` vs. `0.0797`), and `NLL` (`-0.7869` vs.
# `-0.7900`) close to TabPFN alone at roughly 2.7x prediction time.

# %% Score all five models on the shared pool grid (Table 2, Fig 2A)
# 1. Score TabPFN, TabICL, and the geometric pool on pool_h.grid_.
models_h = [
    (f"TabPFN ({tabpfn_h.provenance_['version']})", tabpfn_h),
    (f"TabICL ({tabicl_h.provenance_['version']})", tabicl_h),
    ("Geo Pool (4:1 PFN+ICL)", pool_h),
]
rows_h, pit_h = [], {}
for label, clf in models_h:
    t0 = time.perf_counter()
    dist_h = clf.predict_distribution(test_h.X)
    row_h, pit_vals = score_distribution(
        dist_h, pool_h.grid_, test_h.y, label, time.perf_counter() - t0, "mean"
    )
    rows_h.append(row_h)
    pit_h[label] = pit_vals

# 2. Add scikit-learn GBT and Ridge point baselines on identical splits.
for label, base_clf in [
    ("GBT", ensemble.HistGradientBoostingRegressor(random_state=SEED)),
    ("Ridge", pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge(alpha=1.0)
    )),
]:
    rows_h.append(score_point_baseline(
        label, base_clf, train_h.X, train_h.y, test_h.X, test_h.y
    ))

# 3. Display Table 2 and Figure 2A comparison bars.
df_h = pd.DataFrame(rows_h).set_index("model")
show_table(df_h, decimals=4)
plot_houses_benchmark(df_h)

# %% [markdown]
# Figure 2A sets point RMSE across all five models next to CRPS for the three
# TFM runs. Next, Figure 2B plots calibration directly from the cached `pit_h`
# arrays with no extra GPU passes: calibrated predictions give a flat PIT
# histogram near the dashed `1.0` density line, a PIT Q-Q curve hugging the 1:1
# diagonal (an S-shape warns of under- or over-dispersion), and an empirical
# coverage curve tracking nominal containment from 0% to 100%.
#
# > **Side note on ensembling:** Equal geometric weights make sense when members
# > sit close in accuracy (such as TabPFN + LimiX + TabFM on large catalogs, or
# > complementary feature views). When one backend trails clearly on single-model
# > validation scores, down-weight the weaker member or test `pooling="linear"`
# > if you want to preserve broader tail uncertainty.

# %% Render calibration trio for TabPFN, TabICL, and their geometric pool (Fig 2B)
# Plot PIT histogram, Q-Q diagonal, and coverage curve from cached pit_h arrays.
plot_calibration_trio(pit_h)

# %% [markdown]
# ### 2B. Skewed Targets, Grid Pitfalls, and Exact Log Transforms *(Optional Skip A)*
#
# Real measurements and economic costs often span orders of magnitude or split
# into sharp clusters. On `tabarena_healthcare_insurance_expenses` (892 training
# rows, 446 test rows, medical `charges` in USD), smoking status separates
# costs into distant heavy-tailed modes.
#
# Watch two traps on positive skewed targets ($y > 0$). First,
# `predict_proba(X, y_grid)` truncates density falling outside `y_grid` and
# renormalizes what remains, so tight bounds look falsely confident. Second,
# `LazyModel` omits a silent `y_transform` flag so log transforms never alter
# units implicitly: fitting $w = \ln y$ onto log edges $e_j^{\log} = \ln e_j^y$
# with widths $\Delta w_j$ lets you recover exact $\mathrm{USD}^{-1}$ densities
# via bin-mass conservation ($p_Y(y_j) = p_W(w_j)\,\Delta w_j / \Delta y_j$).

# %% [markdown]
# > **Technical note on change of variables:** Continuous calculus gives
# > $p_Y(y \mid x) = p_W(\ln y \mid x) / y$. Evaluating $1/y$ only at bin centers
# > introduces quadrature drift across wide log-spaced bins, whereas matched
# > histogram grids (`normalization="histogram"`) conserve total mass exactly on
# > any bin spacing (`Table 3`, `Figure 2C`).

# %% Compare linear vs exact log-space grid on bimodal insurance charges (Table 3, Fig 2C)
# 1. Load insurance charges and fit models on raw y vs. log(y).
ins_train, ins_test = datasets.load_dataset(
    "tabarena_healthcare_insurance_expenses", split=True, fold=0
)
ins_linear = lazy.LazyModel("tabpfn", random_state=SEED).fit(
    ins_train.X, ins_train.y
)
ins_log = lazy.LazyModel("tabpfn", random_state=SEED).fit(
    ins_train.X, np.log(ins_train.y)
)

# 2. Construct matched log-spaced linear and log histogram grids.
y_lo_ins = float(min(ins_train.y.min(), ins_test.y.min())) * 0.7
y_hi_ins = float(max(ins_train.y.max(), ins_test.y.max())) * 1.25
edges_y = np.geomspace(y_lo_ins, y_hi_ins, 201)
grid_ins_y = lazy.Grid.from_edges(edges_y, normalization="histogram")
grid_ins_log = lazy.Grid.from_edges(np.log(edges_y), normalization="histogram")

# 3. Convert log-space densities to USD^-1 via bin-width ratios.
pdfs_ins_lin = ins_linear.predict_proba(ins_test.X, y_grid=grid_ins_y)
pdfs_ins_from_log = (
    ins_log.predict_proba(ins_test.X, y_grid=grid_ins_log) * grid_ins_log.widths
) / grid_ins_y.widths

# 4. Compare scores (Table 3) and inspect six policy densities (Fig 2C).
ins_comp = pd.concat([
    metrics.summarize(
        ins_test.y, grid_ins_y, pdfs_ins_lin, point="median", label="Linear fit"
    ),
    metrics.summarize(
        ins_test.y, grid_ins_y, pdfs_ins_from_log,
        point="median", label="Log fit (rebinned)",
    ),
]).set_index("model")[[
    "point_estimate", "cde_loss", "crps", "nll", "pit_ks", "pit_ks_pvalue"
]]
show_table(ins_comp, decimals=4)

plot_insurance_pdfs(
    grid_ins_y, pdfs_ins_lin, pdfs_ins_from_log, ins_test.y, SEED
)

# %% [markdown]
# **Explore 2 (5 min): Multi-Split Variance Across OpenML Folds**
#
# Is the accuracy gap between a TFM and `HistGradientBoosting` larger or smaller
# than the spread across train/test folds? Swap `EX_TASK` (try
# `"tabarena_airfoil_self_noise"` or `"ctr23_energy_efficiency"`) or flip
# `EX_BACKEND` between `"tabpfn"` and `"tabicl"` over `EX_N_SPLITS = 3` folds,
# then inspect the mean/std table and fold-by-fold bars (`Figure 2D`).

# %% Explore 2: multi-split benchmark across pinned OpenML folds
EX_TASK = "tabarena_airfoil_self_noise"  # Try "ctr23_energy_efficiency".
EX_BACKEND = "tabpfn"  # Try "tabicl".
EX_N_ESTIMATORS = 4
EX_N_SPLITS = 3

# 1. Loop across pinned OpenML folds and evaluate both TFM and GBT.
split_rows = []
for fold_idx in range(EX_N_SPLITS):
    tr_f, te_f = datasets.load_dataset(EX_TASK, split=True, fold=fold_idx)
    tfm_f = lazy.LazyModel(
        EX_BACKEND, n_estimators=EX_N_ESTIMATORS, random_state=SEED
    ).fit(tr_f.X, tr_f.y)
    dist_f = tfm_f.predict_distribution(te_f.X)
    row_f, _ = score_distribution(
        dist_f, tfm_f.grid_, te_f.y, f"fold_{fold_idx}"
    )
    gbt_f = ensemble.HistGradientBoostingRegressor(
        categorical_features="from_dtype", random_state=SEED
    ).fit(tr_f.X, tr_f.y)
    split_rows.append({
        "fold": fold_idx, "tfm_rmse": row_f["rmse"],
        "gbt_rmse": rmse(gbt_f.predict(te_f.X), te_f.y),
        "tfm_crps": row_f["crps"], "tfm_cov68": row_f["cov_68"],
    })

# 2. Aggregate fold mean/std and plot per-fold comparison (Fig 2D).
split_df = pd.DataFrame(split_rows)
show_table(split_df.set_index("fold").agg(["mean", "std"]), 4)
plot_fold_comparison(split_df, EX_TASK, EX_BACKEND)

# %% [markdown]
# ---
# ## 3. Sample Efficiency and In-Context Selection-Bias Repair
#
# ### 3A. Data Efficiency Without Gradient Loops
#
# On small tables, synthetic SCM pretraining gives TFMs strong structural priors
# without any task-specific optimization loop. Let's measure how that sample
# efficiency scales on `tabarena_houses` (shuffling training rows once so small
# subsets stay i.i.d.) across $N_{\text{ctx}} \in \{50, 150, 500, 1500, 5000\}$ on
# a fixed 2,000-row test set, running `LazyModel("tabpfn", n_estimators=4)`
# alongside `HistGradientBoostingRegressor` (`Figure 3A`).

# %% Measure learning curve across context sizes from 50 to 5,000 rows (Fig 3A)
# 1. Shuffle training rows once for nested i.i.d. subsets and fix 2k queries.
shuf_idx = rng.permutation(len(train_h))
x_h_shuf = train_h.X.iloc[shuf_idx].reset_index(drop=True)
y_h_shuf = train_h.y[shuf_idx]
X_h_lc, y_h_lc = test_h.X.iloc[:2_000], test_h.y[:2_000]

# 2. Sweep context size from 50 to 5,000 rows beside GBT.
lc_rows = []
for n_ctx in (50, 150, 500, 1_500, 5_000):
    x_sub, y_sub = x_h_shuf.iloc[:n_ctx], y_h_shuf[:n_ctx]
    m_lc = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
        x_sub, y_sub
    )
    row_lc, _ = score_distribution(
        m_lc.predict_distribution(X_h_lc), m_lc.grid_, y_h_lc, f"N={n_ctx}"
    )
    gbt_sub = ensemble.HistGradientBoostingRegressor(random_state=SEED).fit(
        x_sub, y_sub
    )
    lc_rows.append({
        "n_context": n_ctx, "tfm_cde": row_lc["cde_loss"],
        "tfm_crps": row_lc["crps"], "tfm_rmse": row_lc["rmse"],
        "gbt_rmse": rmse(gbt_sub.predict(X_h_lc), y_h_lc),
    })

# 3. Tabulate scores and plot learning curves (Fig 3A).
lc_table = pd.DataFrame(lc_rows)
show_table(lc_table.set_index("n_context"), decimals=4)
plot_learning_curve(lc_table, "LnMedianHouseValue")

# %% [markdown]
# ### 3B. Covariate Shift and Live In-Context Calibration Repair
#
# In-context inference assumes your training context comes from the same
# population you're predicting on. Real surveys break that assumption all the
# time, because bright or easy targets dominate spectroscopic follow-up while
# faint objects go unmeasured.
#
# We simulate that selection regime on `tabarena_houses` by locking the context
# to 2,000 higher-income districts (`MedianIncome >= inc_med`, measured on the
# training set) and scoring lower-income districts (`MedianIncome < inc_med`).
# Because a TFM never freezes weights to an outdated distribution, folding 150
# lower-income calibration districts into the context corrects both the
# systematic prediction bias and the collapsed PIT calibration without any
# retraining (`Table 4`, `Figure 3B`).

# %% Diagnose selection bias and repair it with 150 calibration rows (Table 4, Fig 3B)
# 1. Partition context and test queries by median training income.
inc_med = float(np.median(train_h.X["MedianIncome"]))
high_inc_tr = (train_h.X["MedianIncome"] >= inc_med).to_numpy()
low_inc_te = (test_h.X["MedianIncome"] < inc_med).to_numpy()

x_bias = train_h.X[high_inc_tr].iloc[:2_000]
y_bias = train_h.y[high_inc_tr][:2_000]
x_target = test_h.X[low_inc_te].iloc[:2_000]
y_target = test_h.y[low_inc_te][:2_000]

# 2. Append 150 held-out lower-income calibration rows directly to context.
x_cal = train_h.X[~high_inc_tr].iloc[:150]
y_cal = train_h.y[~high_inc_tr][:150]
x_repaired = pd.concat([x_bias, x_cal], ignore_index=True)
y_repaired = np.concatenate([y_bias, y_cal])

# 3. Compare shifted-only vs. in-context repaired densities (Table 4, Fig 3B).
m_bias = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
    x_bias, y_bias
)
m_rep = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
    x_repaired, y_repaired
)
d_bias = m_bias.predict_distribution(x_target)
d_rep = m_rep.predict_distribution(x_target)
row_b, pit_b = score_distribution(
    d_bias, m_bias.grid_, y_target, "Shifted context only"
)
row_r, pit_r = score_distribution(
    d_rep, m_rep.grid_, y_target, "+ 150 calibration rows"
)

show_table(pd.DataFrame([row_b, row_r]).set_index("model"), decimals=4)
plot_shift_repair(
    pit_b, pit_r, y_target, d_bias.mean(), d_rep.mean(), 150, "MedianIncome"
)

# %% [markdown]
# **Explore 3 (5 min): How Many Representative Rows Repair a Shift?**
#
# How few calibration rows (`EX_CAL_N`) does it take to fix an income shift vs. a
# spatial north-south split (`EX_SHIFT_COL = "Latitude"`)? Change `EX_CAL_N`
# (`50`, `150`, `400`) or swap `EX_SHIFT_COL` between `"MedianIncome"` and
# `"Latitude"` and watch `pit_ks` fall toward zero while `cov_68` recovers toward
# `0.68` (`Figure 3C`).

# %% Explore 3: calibration repair sensitivity across shift column and sample count
EX_SHIFT_COL = "MedianIncome"  # Try "Latitude" for north-to-south shift.
EX_CAL_N = 150  # Try 50, 150, or 400 calibration rows.

# 1. Split populations along EX_SHIFT_COL median.
col_med = float(np.median(train_h.X[EX_SHIFT_COL]))
in_mask = (train_h.X[EX_SHIFT_COL] >= col_med).to_numpy()
out_te = (test_h.X[EX_SHIFT_COL] < col_med).to_numpy()

x_b_ex = train_h.X[in_mask].iloc[:2_000]
y_b_ex = train_h.y[in_mask][:2_000]
x_t_ex = test_h.X[out_te].iloc[:2_000]
y_t_ex = test_h.y[out_te][:2_000]

# 2. Sweep calibration row counts and measure PIT KS and coverage recovery.
sweep_rows = []
pit_ex_by_n = {}
for cal_count in sorted({0, 25, EX_CAL_N}):
    x_c_ex = train_h.X[~in_mask].iloc[:cal_count]
    y_c_ex = train_h.y[~in_mask][:cal_count]
    m_ex_rep = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
        pd.concat([x_b_ex, x_c_ex], ignore_index=True),
        np.concatenate([y_b_ex, y_c_ex]),
    )
    row_ex_rep, pit_ex_vals = score_distribution(
        m_ex_rep.predict_distribution(x_t_ex), m_ex_rep.grid_, y_t_ex,
        f"{EX_SHIFT_COL} + {cal_count} cal",
    )
    row_ex_rep["cal_rows"] = cal_count
    sweep_rows.append(row_ex_rep)
    pit_ex_by_n[cal_count] = pit_ex_vals

# 3. Tabulate sweep and plot calibration repair curves (Fig 3C).
sweep_df = pd.DataFrame(sweep_rows).set_index("cal_rows")
show_table(sweep_df, decimals=4)
plot_calibration_sweep(
    sweep_df, pit_ex_by_n[0], pit_ex_by_n[EX_CAL_N], EX_CAL_N, EX_SHIFT_COL
)

# %% [markdown]
# ---
# ## 4. Probing What the Model Learned with `lazy.interp`
#
# ### 4A. Feature Permutation, Correlated Groups, and Density Buildup (`tabarena_houses`)
#
# Since TFMs carry no regression weights or split thresholds, `lazy.interp`
# measures how the **entire conditional distribution** shifts under feature
# perturbations or context swaps. Pass held-out queries (`X_test`, never
# `X_train` context rows the model can look up directly), and note the sign:
# loss metrics (`"cde_loss"`, `"crps"`, `"nll"`) report the **drop in loss**
# (`baseline - modified`, positive means helpful), while `"mean"` gives signed
# shifts (`importance(signed=False)` prevents cancellation). Next we run
# permutation and grouped importance (`Figure 4A`) on a 2,000-row TabPFN fit.

# %% Permutation importance and semantic groups on tabarena_houses (Fig 4A)
# 1. Fit compact 2,000-row context (n_estimators=4) for interactive T4 speed.
tabpfn_h_fast = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
    x_h_shuf.iloc[:2_000], y_h_shuf[:2_000]
)
X_h_eval, y_h_eval = test_h.X.iloc[:300], test_h.y[:300]

# 2. Score single-column permutation importance across all metrics.
perm_h = interp.explain(
    tabpfn_h_fast, X_h_eval, y_h_eval,
    metric=["cde_loss", "crps", "nll", "mean"],
    method="permutation", random_state=SEED,
)
print("Houses permutation importance (positive = improves score):")
show_table(perm_h.importance(), decimals=4)
perm_plot = perm_h.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

# 3. Group correlated columns so redundant features can't mask each other.
houses_groups = {
    "income": ["MedianIncome"],
    "location": ["Latitude", "Longitude"],
    "size_density": ["TotalRooms", "TotalBedrooms", "Population", "Households"],
    "age": ["HousingMedianAge"],
}
group_h = interp.explain(
    tabpfn_h_fast, X_h_eval, y_h_eval, metric=["crps", "nll", "mean"],
    method="permutation", groups=houses_groups, random_state=SEED,
)
print("Grouped permutation importance (signed=False shows |mean| impact):")
show_table(group_h.importance(signed=False), decimals=4)
group_plot = group_h.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

# %% [markdown]
# > **Side note:** Shuffling correlated features independently creates impossible
# > houses: permuting `Latitude` while leaving `Longitude` fixed drops a district
# > straight into the Pacific Ocean or the Mojave Desert!
#
# `interp.buildup` avoids off-manifold combinations by refitting clones as
# semantic feature groups enter one at a time. In Figure 4B (`row=0`), you can
# watch the density sharpen step by step from the uninformative noise baseline
# at the top to the full posterior at the bottom, with groups ordered by how much
# each improves that single query district (`row=0` via `order="row"`).

# %% Sequential density buildup ridgeline for one California district (Fig 4B)
# Refit clones as groups enter sequentially for row 0 (ranked by row gain).
buildup_h = interp.buildup(
    tabpfn_h_fast,
    X_h_eval.iloc[:15],
    y_h_eval[:15],
    x_h_shuf.iloc[:1_500],
    y_h_shuf[:1_500],
    row=0,
    order="row",
    groups=houses_groups,
    metric=["cde_loss", "crps"],
    random_state=SEED,
)
buildup_plot = buildup_h.plot()
print(buildup_plot.caption)
plt.show()

# %% [markdown]
# ### 4B. Matching Question to Method (`tabarena_concrete_compressive_strength`)
#
# Different interpretability methods answer different causal questions, and none
# is free of edge cases. For feature set $F$ of size $p = |F|$, test query row
# $x_i \in \mathbb{R}^p$, and baseline vector $b \in \mathbb{R}^p$, here is how
# the tools in `lazy.interp` compare:
#
# | Method | Question Asked | Needs Context / Smooth Fit | Primary Caveat |
# |---|---|---|---|
# | `"permutation"` | Performance drop when column $j$ shuffles across held-out rows? | No context; any model | Breaks correlations and queries off-manifold points |
# | `"loco"` *(default w/ context)* | Score loss of a clone refitted **without** column $j$? | Context required; any model | Under-credits redundant features |
# | `buildup` | How does $p(y \mid x_i)$ sharpen as groups enter sequentially? | Context required; any model | Gain depends on insertion order |
# | `"shapley"` | Average marginal gain across coalitions $S \subseteq F \setminus \{j\}$? | Context required; any model | Exact needs $2^p$ refits; sampling uses `n_permutations` |
# | `"integrated_gradients"` | Metric change accumulated along straight path from $b$ to $x_i$? | Context + smooth fit (`transforms=("none",)`, `outlier_threshold=None`, `mixed_precision=False`) | Depends on $b$ and fails on discrete ranks |
# | `explain_context` | Which **context rows** shift query $x_i$'s distribution? | Context required; `"gradient"` or `"loo"` | Gradient misses $y_{\text{ctx}}$ swaps and rank jumps |
#
# %% [markdown]
# #### Technical Note: Shapley and Integrated-Gradients Formulas
#
# - **Shapley by refit** evaluates score functional $v_i(S)$ (e.g., $-\mathrm{CRPS}_i$
#   or mean prediction) on subset $S \subseteq F$, checking exact additivity
#   ($v_i(\varnothing)$ uses Gaussian noise) via `explanation.sum_error`:
#
# $$
# \phi_{ij} = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\bigl[v_i(S \cup \{j\}) - v_i(S)\bigr].
# $$
#
# - **Integrated gradients** accumulates path derivatives from context column
#   means $b$ to $x_i$ (`DEFAULT_STEPS = 128`, shrinking Riemann error as
#   `n_steps` grows):
#
# $$
# \mathrm{IG}_{ij}(x_i; b) = (x_{ij} - b_j)\int_0^1 \frac{\partial v_i}{\partial x_j}\!\bigl(b + \alpha(x_i - b)\bigr)\,\mathrm{d}\alpha.
# $$
#
# Next we free prior GPU memory and fit a smooth differentiable `TabICL` model
# (`n_estimators=4`) on `tabarena_concrete_compressive_strength` (686 training
# rows, 344 test rows, MPa, `method="mode"`).

# %% Release prior VRAM and fit differentiable TabICL on concrete
# 1. Free previous TabPFN models and CUDA cache before gradient attribution.
release_models(
    globals(),
    [
        "pool_h", "tabpfn_h", "tabicl_h", "tabpfn_h_fast",
        "ins_linear", "ins_log", "m_lc", "m_bias", "m_rep", "m_ex_rep",
    ],
)

# 2. Load concrete compressive strength benchmark (686 train, 344 test).
c_train, c_test = datasets.load_dataset(
    "tabarena_concrete_compressive_strength", split=True, fold=0
)
METRICS_C = ["crps", "nll", "mean"]
X_c_eval, y_c_eval = c_test.X.iloc[:30], c_test.y[:30]

# 3. Fit smooth full-precision TabICL (no discrete rank transforms) for IG.
smooth_c = lazy.LazyModel(
    "tabicl", n_estimators=4, transforms=("none",),
    outlier_threshold=None, mixed_precision=False,
    random_state=SEED, progress=False,
).fit(c_train.X, c_train.y)
show_table(smooth_c.evaluate(c_test.X, c_test.y, method="mode").T, decimals=4)

# %% [markdown]
# Let's run permutation, `loco`, sampled `shapley` (`n_permutations=16`), and
# integrated gradients (`DEFAULT_STEPS = 128`) side by side on the same 30
# held-out concrete mixes, check Shapley's exact additivity and IG's Riemann error
# via `sum_error`, and compare rankings in Table 5 and Figure 4C.

# %% Compare permutation, LOCO, sampled Shapley, and IG on concrete (Table 5)
# 1. Run all four global/local attribution methods on the same 30 mixes.
perm_c = interp.explain(
    smooth_c, X_c_eval, y_c_eval, metric=METRICS_C,
    method="permutation", random_state=SEED,
)
loco_c = interp.explain(
    smooth_c, X_c_eval, y_c_eval, c_train.X, c_train.y,
    metric=METRICS_C, method="loco", random_state=SEED,
)
shap_c = interp.explain(
    smooth_c, X_c_eval, y_c_eval, c_train.X, c_train.y,
    metric=METRICS_C, method="shapley", n_permutations=16, random_state=SEED,
)
ig_c = interp.explain(
    smooth_c, X_c_eval, y_c_eval, c_train.X, c_train.y,
    metric=METRICS_C, method="integrated_gradients",
    random_state=SEED,
)

# 2. Check additivity completeness error on the mean prediction metric.
mean_idx = METRICS_C.index("mean")
shap_err = float(np.max(np.abs(shap_c.sum_error[mean_idx])))
ig_err = float(np.max(np.abs(ig_c.sum_error[mean_idx])))
print(
    f"Max |sum_error| on 'mean' -> Shapley: {shap_err:.2e} | "
    f"IG: {ig_err:.2e} MPa"
)

# 3. Assemble Table 5 and compare rankings visually (Fig 4C).
comp_c = pd.DataFrame({
    "perm_crps": perm_c.importance()["crps"],
    "loco_crps": loco_c.importance()["crps"],
    "shap_crps": shap_c.importance()["crps"],
    "ig_crps": ig_c.importance()["crps"],
    "shap_mean_abs": shap_c.importance(signed=False)["mean"],
    "ig_mean_abs": ig_c.importance(signed=False)["mean"],
}).sort_values("shap_crps", ascending=False)
show_table(comp_c, decimals=3)
plot_method_comparison(comp_c)

# %% [markdown]
# In Table 5 and Figure 4C, `crps` ranks cement and curing age near the top
# across all four methods, while signed `"mean"` shifts largely cancel out across
# mixes unless you ask for absolute magnitudes (`signed=False`). Next, Figure 4D
# plots Shapley bars (`crps`, `nll`, `mean`), a per-row `beeswarm` plot colored by
# ingredient amount, and per-row Shapley `mean` impact against curing age on a
# log axis.

# %% Plot Shapley bars, beeswarm, and nonlinear curing-age curve (Fig 4D)
# 1. Global Shapley bar summary across CRPS, NLL, and mean shift.
shap_bar = shap_c.plot(METRICS_C)
plt.show()

# 2. Per-mix beeswarm showing positive vs. negative directional impacts.
shap_bee = shap_c.plot("mean", kind="beeswarm", color_by="value", X=X_c_eval)
plt.show()

# 3. Extract curing-age Shapley effect on log-age axis to trace hydration.
age_candidates = [col for col in X_c_eval.columns if "age" in col.lower()]
age_col = age_candidates[0] if age_candidates else X_c_eval.columns[-1]
fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
ax.scatter(
    X_c_eval[age_col], shap_c.table("mean")[age_col],
    s=20, alpha=0.85, color="#0072B2",
)
ax.axhline(0.0, color="black", ls="--", lw=0.9)
ax.set_xscale("log")
ax.set_xlabel(f"{age_col} (days)")
ax.set_ylabel("Shapley contribution to mean strength (MPa)")
ax.set_title("Nonlinear curing-age law recovered in context")
plt.show()

# %% [markdown]
# Figure 4D confirms the physical signs directly: higher cement and longer
# curing push predicted strength up, extra water pulls it down, and strength gain
# climbs sharply in early curing days before flattening past roughly 28 days.
#
# To trace which individual **training context mixes** pull a single query's
# prediction up or down, `interp.explain_context(..., method="gradient")` computes
# context sensitivities on `X_c_eval.iloc[:3]`. In Figure 4E, `ctx_c.top` prints
# the mixes shifting query row 0's predicted mean most strongly, `plot_density`
# overlays the query's predicted density onto those high-influence training
# targets, and `plot_neighbors` places query row 0 above up to three positive- and
# three negative-influence training mixes (up to seven strips total). Day 2
# carries this same `plot_neighbors` view into multimodal posters and text.

# %% Attribute query predictions back to individual context rows (Fig 4E)
# 1. Rank training mixes pulling query row 0's mean strength up or down.
ctx_c = interp.explain_context(
    smooth_c, X_c_eval.iloc[:3], y_c_eval[:3], c_train.X, c_train.y,
    metric=METRICS_C, method="gradient",
)
top_c0 = ctx_c.top(3, "mean", X_context=c_train.X)
show_table(top_c0[top_c0["row"] == 0], decimals=2)

# 2. Overlay predicted density beside influential context targets and strips.
dens_plot = ctx_c.plot_density(
    0, model=smooth_c, X=X_c_eval.iloc[:3], metric="mean"
)
plt.show()
nb_plot = ctx_c.plot_neighbors(
    0, X=X_c_eval.iloc[:3], X_context=c_train.X, metric="mean", max_neighbors=3
)
plt.show()

# %% [markdown]
# **Explore 4 (5 min, *Optional Skip B*): Physical Regime Shift by Curing Age**
#
# Does curing age still dominate once a batch has already been sitting past 14 days?
# Swap `EX_INTERP_METHOD` between `"permutation"` and `"loco"`, or change
# `EX_AGE_CUT` (`7`, `14`, `28` days; capped at 80 rows per group so `"loco"`
# finishes fast on T4), and see which ingredients trade places in Table 6 and
# Figure 4F.

# %% Explore 4: compare feature importance for young vs mature concrete mixes
EX_INTERP_METHOD = "permutation"  # Try "loco" for exact column refits.
EX_AGE_CUT = 14.0

# 1. Partition held-out mixes by concrete curing age threshold.
young_mask = (c_test.X[age_col] <= EX_AGE_CUT).to_numpy()
mature_mask = (c_test.X[age_col] > EX_AGE_CUT).to_numpy()

# 2. Run CRPS attribution within each physical age regime (capped at 80 rows).
expl_young = interp.explain(
    smooth_c, c_test.X[young_mask].iloc[:80], c_test.y[young_mask][:80],
    c_train.X, c_train.y, metric=["crps"], method=EX_INTERP_METHOD,
    random_state=SEED,
)
expl_mature = interp.explain(
    smooth_c, c_test.X[mature_mask].iloc[:80], c_test.y[mature_mask][:80],
    c_train.X, c_train.y, metric=["crps"], method=EX_INTERP_METHOD,
    random_state=SEED,
)

# 3. Tabulate regime shift and plot side-by-side CRPS bars (Table 6, Fig 4F).
regime_table = pd.DataFrame({
    f"crps (age <= {EX_AGE_CUT:.0f}d)": expl_young.importance()["crps"],
    f"crps (age > {EX_AGE_CUT:.0f}d)": expl_mature.importance()["crps"],
}).sort_values(f"crps (age > {EX_AGE_CUT:.0f}d)", ascending=False)
show_table(regime_table, decimals=3)
plot_regime_importance(regime_table, EX_AGE_CUT)

# %% [markdown]
# ---
# ## 5. Optional Extension: Real LSST DESC DC1 Photometric Redshifts (`RUN_DC1 = False`)
#
# We leave LSST DESC Data Challenge 1 (DC1) switched off during live sessions so
# large shared downloads don't stall a room on ~1 GB from Zenodo at once. When
# you're ready afterward (or already have the files cached), set `RUN_DC1 = True`
# to predict real galaxy $p(z)$ curves on `datasets.DC1_GRID` (200 bins over
# $0 \le z \le 2$). The block scores photo-$z$ errors under `scale="1+y"` with
# normalized residual $e_i = (\hat{z}_i - z_i)/(1 + z_i)$, scatter
# $\sigma_{\mathrm{NMAD}} = 1.4826\,\mathrm{median}(|e_i - \mathrm{median}(e_i)|)$,
# and outlier fraction $|e_i| > 0.15$, then tests spectroscopic selection-bias
# repair on a 3,000-galaxy test draw via `datasets.fetch_dc1_biased()`.

# %% Optional LSST DESC DC1 photometric redshift and biased-split extension
RUN_DC1 = False  # Set True after the workshop (~1 GB download on first run).

if RUN_DC1:
    # 1. Free concrete model and fetch full LSST DESC DC1 catalog from Zenodo.
    release_models(globals(), ["smooth_c"])
    dc1_rng = np.random.default_rng(SEED)

    dc1_train, dc1_test = datasets.fetch_dc1(split=True)
    ctx_idx = dc1_rng.choice(len(dc1_train), size=10_000, replace=False)
    qry_idx = dc1_rng.choice(len(dc1_test), size=3_000, replace=False)
    x_z = dc1_train.features("mag-color").iloc[ctx_idx].reset_index(drop=True)
    z_tr = dc1_train.redshift[ctx_idx]
    x_z_te = dc1_test.features("mag-color").iloc[qry_idx].reset_index(drop=True)
    z_te = dc1_test.redshift[qry_idx]

    # 2. Evaluate full p(z) posteriors on DC1_GRID under scale="1+y".
    photoz = lazy.LazyModel("tabpfn", random_state=SEED).fit(x_z, z_tr)
    pdfs_z = photoz.predict_proba(x_z_te, y_grid=datasets.DC1_GRID)
    plotting.diagnostic_panel(
        z_te, datasets.DC1_GRID, pdfs_z,
        point="mode", label="TabPFN (DC1)", scale="1+y",
    )
    plt.show()
    show_table(
        metrics.summarize(
            z_te, datasets.DC1_GRID, pdfs_z,
            point="mode", label="TabPFN (DC1)", scale="1+y",
        ).T,
        decimals=4,
    )
    release_models(globals(), ["photoz"])

    # 3. Repair spectroscopic selection bias with 200 calibration galaxies.
    dc1_split = datasets.fetch_dc1_biased(n_train=10_000, n_calibration=200)
    x_bias_z = dc1_split.biased.features("mag-color")
    z_bias_tr = dc1_split.biased.redshift
    x_cal_z = dc1_split.calibration.features("mag-color")
    z_cal_tr = dc1_split.calibration.redshift
    rep_idx = dc1_rng.choice(len(dc1_split.test), size=3_000, replace=False)
    x_rep_all = dc1_split.test.features("mag-color")
    x_rep_test = x_rep_all.iloc[rep_idx].reset_index(drop=True)
    z_rep_test = dc1_split.test.redshift[rep_idx]

    m_z_b = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
        x_bias_z, z_bias_tr
    )
    m_z_r = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
        pd.concat([x_bias_z, x_cal_z], ignore_index=True),
        np.concatenate([z_bias_tr, z_cal_tr]),
    )
    dc1_comp = pd.concat([
        m_z_b.evaluate(
            x_rep_test, z_rep_test, method="mode",
            y_grid=datasets.DC1_GRID, scale="1+y",
        ),
        m_z_r.evaluate(
            x_rep_test, z_rep_test, method="mode",
            y_grid=datasets.DC1_GRID, scale="1+y",
        ),
    ], ignore_index=True)
    dc1_comp.index = ["Biased context only", "Biased + 200 cal rows"]
    show_table(
        dc1_comp[["bias", "sigma_mad", "outlier_rate_015", "cde_loss", "crps"]],
        decimals=4,
    )
    release_models(globals(), ["m_z_b", "m_z_r"])

# %% [markdown]
# ---
# ## 6. Wrapping Up and Looking Ahead to Day 2
#
# Treat tabular foundation models as full-distribution estimators rather than
# black-box point regressors. Because `fit` stores context rows with zero
# gradient updates, your effort shifts from tuning training loops to curating
# context and checking calibration on realistic draws.
#
# **Checklist before trusting a TFM run:**
# - **Match evaluation to noise and support:** Keep target noise consistent when checking coverage, avoid extrapolating outside context bounds, and check whether custom `y_grid` limits clip density tails or require bin-mass rebinning ($\Delta w_j / \Delta y_j$).
# - **Benchmark fairly and blend with intent:** Run pinned splits (`TabArena` / `CTR23`), inspect single-member scores before equal-weighting (`weights=[4, 1]` kept `RMSE` and `NLL` close to TabPFN alone while cutting `cde_loss`), and fold ~150 representative rows into context when selection shifts.
# - **Cross-check interpretability (`lazy.interp`):** Never attribute on context rows, track `-loss` sign conventions, and verify permutation or LOCO against `buildup`, Shapley (`sum_error`), integrated gradients, and `explain_context`.
#
# %% [markdown]
# ### Core `lazy` Quick Reference
#
# | Call | Purpose |
# |---|---|
# | `lazy.LazyModel("tabpfn", random_state=SEED)` | Unified estimator (`"tabpfn"`, `"tabicl"`, `"limix"`, `"tabfm"`, `"kumo"`, `"causilo"`, `"seldon"`) |
# | `dist = model.predict_distribution(X_test)` | One pass returning `.mean()`, `.median()`, `.mode()`, `.pdf()`, `.cdf()`, `.ppf()`, `.interval()`, `.pit()`, `.rvs()`, `.on_grid(grid)` |
# | `lazy.Grid.from_edges(edges, normalization="histogram")` | Mass-conserving binning for log transforms and domain grids |
# | `lazy.LazyEnsembleModel(["tabpfn", "tabicl"])` | Geometric, linear, or quantile pooling across backends (`named_estimators_`) |
# | `lazy.interp.explain(..., method=..., metric=...)` | Feature and grouped attribution across `"cde_loss"`, `"crps"`, `"nll"`, `"mean"` |
# | `lazy.interp.buildup(...)` / `explain_context(...)` | Sequential single-row density sharpening and influential context rows |
#
# **Next in Day 2:** Real catalogs combine galaxy cutouts, text descriptions,
# and light curves beside numbers, so Day 2 moves to pretrained encoders,
# `lazy.Tabularizer`, `AdaptiveReducer`, pixel/token gradient cards, and
# astronomical flux dynamic range (`stretch="item"` vs. `stretch="context"`).
