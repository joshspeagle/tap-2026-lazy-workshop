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
# In yesterday's colloquium, we saw tabular foundation models (TFMs) such as
# TabPFN (v3.5) and TabICL (v2) match or outperform specialized domain pipelines
# while predicting full conditional probability distributions in a single forward
# pass. Today we work through two guiding questions:
#
# 1. **Inference and failure modes (Minutes 0 to 65):** How does a frozen TFM
#    turn labeled rows into calibrated conditional densities $p(y \mid x)$ of a
#    continuous target $y \in \mathbb{R}$ given feature vector $x \in \mathbb{R}^d$
#    with zero gradient optimization, and where does that inference break?
# 2. **Scientific verification (Minutes 65 to 90):** Once a TFM beats
#    classical baselines on a real table, how do we verify which features,
#    feature groups, and training context rows drove its predictions?
#
# Conventional supervised estimators compress a training table into weights
# during an iterative training loop, then score new queries against those
# frozen parameters. A TFM inverts this workflow because pretraining happens
# once offline over millions of synthetic tables. At test time, you pass your
# labeled training rows as **context** alongside unlabeled **query** rows, and
# the network emits a full conditional density $p(y \mid x)$ in one in-context
# pass. The [`lazy`](https://lazy-tfm.readthedocs.io) package wraps seven TFM
# backends (`tabpfn`, `tabicl`, `limix`, `tabfm`, `kumo`, `causilo`, and
# `seldon`) behind a single scikit-learn interface while adding distribution
# objects, proper scoring rules, grid transformations, and attribution tools.
#
# ## Workshop Roadmap (90 Minutes)
#
# | Block | Time | Core Focus | Key Artifact |
# |---|---|---|---|
# | **0. Setup and Helpers** | 0:00 to 0:08 | Colab T4 switch, install, hardware check, and display helpers | GPU diagnostics and estimator registry |
# | **1. How TFMs Work** | 0:08 to 0:28 | Chirp gap puzzle, `predict_distribution()`, SCM pretraining, proper scores, extrapolation limit, **Explore 1** | **Fig 1A, Table 1, Fig 1B, Fig 1C** |
# | **2. `lazy` API & Grids** | 0:28 to 0:46 | Pinned `TabArena` / `CTR23` splits, 5-model `tabarena_houses` pool, `Grid` log transform *(Optional Skip A)*, **Explore 2** | **Table 2, Fig 2A to 2D, Table 3** |
# | **3. Shift & Efficiency** | 0:46 to 1:05 | Sample-efficiency curve vs. GBT, covariate-shift diagnosis, 150-row in-context repair, **Explore 3** | **Fig 3A, Table 4, Fig 3B, Fig 3C** |
# | **4. `lazy.interp`** | 1:05 to 1:27 | `houses` permutation/groups/`buildup`, five-question method guide, `concrete` LOCO/Shapley/IG/`explain_context`, **Explore 4** *(Skip B)* | **Fig 4A to 4F, Table 5** |
# | **5. Optional DC1 Photo-$z$** | Post-workshop | Real LSST DESC DC1 photometric redshifts (`RUN_DC1 = False`, ~1 GB Zenodo download) | `diagnostic_panel`, biased-split repair |
# | **6. Recap & Day 2 Hook** | 1:27 to 1:30 | Core takeaways, API cheat sheet, and Day 2 multimodal preview | Reference summary |
#
# Cells labeled **Explore** are short 5-minute hands-on checks. Predict what
# will happen before running each one, adjust the uppercase `EX_*` settings,
# and inspect how the distributions respond.

# %% [markdown]
# ## 0. Setup, Hardware Check, and Helpers
#
# On Google Colab, select *Runtime -> Change runtime type -> T4 GPU* before
# running the first cell. A free T4 provides 15 GB of VRAM, which fits every
# live run in roughly 1 to 2 minutes of GPU model compute once model weights are
# cached on first use. On Colab, Jupytext uncomments the `%pip install` line
# automatically during `.ipynb` conversion so `lazy-tfm` installs with the
# `tabpfn` and `tabicl` backends (pinning `scikit-learn<1.10` for `tabpfn`
# compatibility). If Colab prompts to restart after `%pip` installs
# `scikit-learn<1.10`, or if you re-run Cell 1 after hitting a setup error,
# select *Runtime -> Restart session* and run from the next cell (**Imports**)
# downward so `SCIPY_ARRAY_API=1` is active before `scipy` or `sklearn` load.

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
    "| Registered backends:",
    ", ".join(lazy.list_estimators()),
)

# %% [markdown]
# Helper functions package metric summaries, table rendering, safe CUDA memory
# cleanup (`release_models`), and multi-panel figures so the teaching cells stay
# focused on `lazy`'s API. The helper cell below starts collapsed in Colab
# (click *Show code* whenever you want to inspect it).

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

# %% [markdown]
# ---
# ## 1. How In-Context Tabular Inference Works (The Chirp Puzzle)
#
# Imagine measuring a noisy 1-D chirp signal
# $y(x) = (1 + 0.2x)\sin\bigl(2\pi(0.2x + 0.015x^2)\bigr) + \varepsilon$ on
# $x \in [0, 10]$, where $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ with noise
# level $\sigma = 0.2$, and three chunks along $x$ are missing from our
# training sample and held out as test queries. Inside one of those empty gaps,
# a probabilistic model faces ambiguity over phase and amplitude. How does a
# frozen TFM behave compared with a stationary Gaussian Process (RBF kernel plus
# white noise) and a scikit-learn `HistGradientBoostingRegressor`?
#
# We fit all three first (first-time TabPFN execution downloads and caches the
# checkpoint weights once, after which `fit` only encodes context rows) and
# inspect `tfm_chirp.provenance_`, the JSON-serializable record `lazy` attaches
# to every fitted estimator to log exact weights, preprocessing transforms,
# device, and seed.

# %% Load the chirp dataset and fit TabPFN, GP, and GBT
X_train, X_test, y_train, y_test = datasets.load_dataset(
    "chirp", split=True, return_X_y=True,
    n_samples=1_000, noise=0.2, n_gaps=3, gap_width=0.14, random_state=SEED,
)
print(f"{len(X_train)} context rows | {len(X_test)} held-out rows inside gaps")

tfm_chirp = lazy.LazyModel("tabpfn", random_state=SEED)
t0 = time.perf_counter()
tfm_chirp.fit(X_train, y_train)
tfm_fit_s = time.perf_counter() - t0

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
# Rather than calling `predict_proba`, `predict`, `predict_interval`, and
# `predict_pit` as separate GPU passes, `model.predict_distribution(X)` runs
# one forward pass and returns an exact `lazy.distributions.Distribution`
# object supporting `.mean()`, `.median()`, `.mode()`, `.pdf()`, `.cdf()`,
# `.ppf()`, `.interval()`, `.pit()`, `.rvs()`, and `.on_grid(grid)` (where
# `model.grid_` holds the estimator's default output `lazy.Grid`).
#
# Figure 1A below shows three complementary views of those predictions:
#
# - **Top panel (TabPFN density field):** Bright ridges trace high probability
#   $p(y \mid x)$ with white training context points overlaid. Inside the three
#   gaps where white context dots vanish, the predicted density splits into
#   positive and negative lobes rather than collapsing to zero.
# - **Middle panel (Three-model comparison):** TabPFN's median (blue line)
#   and 68% credible band capture the growing oscillation amplitude, whereas the
#   stationary GP mean (vermilion dashed line) reverts toward zero across each
#   gap with a symmetric Gaussian band and GBT (green dotted line) produces
#   piecewise-constant steps against the black star test targets.
# - **Bottom panels (1-D conditional slices):** In a dense region ($x = 7.00$,
#   left), `mean` (amber dashed), `median` (purple dash-dot), and `mode` (black
#   dotted) nearly coincide. Inside the middle gap ($x \approx 4.9$, right),
#   multimodal density separates the mean and median from the sharp peak mode.

# %% Extract full distributions in one pass and render Fig 1A
x_sweep = pd.DataFrame({"x": np.linspace(0.0, 10.0, 400)})
t0 = time.perf_counter()
dist_sweep = tfm_chirp.predict_distribution(x_sweep)
sweep_s = time.perf_counter() - t0
print(f"Single predict_distribution sweep (400 rows): {sweep_s:.2f} s")

gp_mean, gp_std = gp_chirp.predict(x_sweep, return_std=True)
gbt_pred = gbt_chirp.predict(x_sweep)
plot_chirp_overview(
    X_train, y_train, X_test, y_test, x_sweep,
    dist_sweep, tfm_chirp.grid_, gp_mean, gp_std, gbt_pred,
)

# %% [markdown]
# ### Why a Frozen Transformer Produces Bayesian Densities
#
# How does a model with fixed weights produce a bimodal conditional density
# inside a gap it has never seen before? During offline pretraining, Prior-Data
# Fitted Networks (PFNs) see millions of synthetic tables drawn from random
# structural causal models (SCMs) with some target values masked out.
# Alternating attention first links features within each row, then links rows
# across the context while masking queries from each other. Passing context
# $\mathcal{D}_{\text{ctx}} = \{(x_i, y_i)\}_{i=1}^{N_{\text{ctx}}}$ with
# $x_i \in \mathbb{R}^d$ and $y_i \in \mathbb{R}$ lets the network evaluate a
# query $(x^*, y^*) \in \mathbb{R}^d \times \mathbb{R}$ by approximating the
# Bayesian posterior predictive distribution (PPD):
#
# $$p(y^* \mid x^*, \mathcal{D}_{\text{ctx}}) = \int_{\Phi} p(y^* \mid x^*, \phi)\, p(\phi \mid \mathcal{D}_{\text{ctx}})\, \mathrm{d}\phi,$$
#
# where $\phi \in \Phi$ denotes latent data-generating parameters,
# $p(\phi \mid \mathcal{D}_{\text{ctx}})$ weights mechanisms compatible with
# the context, and $p(y^* \mid x^*, \phi)$ evaluates the query under each
# mechanism. As $N_{\text{ctx}}$ grows around a query, posterior mass
# concentrates onto one mechanism; inside a gap where multiple phases match the
# boundary points, the integral preserves multiple modes.
#
# - **`fit(X_train, y_train)` performs zero gradient updates.** It fits feature
#   preprocessing on the context and stores encoded context keys and values
#   (controlled by `LazyModel(..., kv_cache=True)` by default).
# - **`predict_distribution(X_test)` runs one forward pass per batch.** Softmax
#   bar-distribution heads (`"tabpfn"`, `"limix"`) emit probability mass over
#   fixed buckets (`5,000` buckets for TabPFN v3.5); quantile heads
#   (`"tabicl"`, `"kumo"`, `"causilo"`, `"seldon"`) predict `999` conditional
#   quantile knots; and `"tabfm"` uses a two-level hierarchical binned
#   classifier over data-dependent equal-mass quantile bins averaged across
#   shifted dithers.
#
# #### Technical Note: Why Cross-Entropy Pretraining Recovers the PPD
#
# Training a transformer $q_\theta(y^* \mid x^*, \mathcal{D}_{\text{ctx}})$ with
# network weights $\theta$ to minimize expected negative log-likelihood over a
# synthetic SCM prior $p(\mathcal{D})$ solves
#
# $$\mathcal{L}(\theta) = \mathbb{E}_{(\mathcal{D}_{\text{ctx}}, x^*, y^*) \sim p(\mathcal{D})} \Bigl[-\log q_\theta(y^* \mid x^*, \mathcal{D}_{\text{ctx}})\Bigr].$$
#
# Because cross-entropy is a strictly proper scoring rule, this risk attains its
# unique minimum when $q_\theta(y^* \mid x^*, \mathcal{D}_{\text{ctx}}) = p(y^* \mid x^*, \mathcal{D}_{\text{ctx}})$
# everywhere the training prior places support (Müller et al. 2022; Hollmann
# et al. 2025).
#
# ### Proper Scoring Rules and Calibration Diagnostics
#
# Point RMSE treats a narrow wrong Gaussian and an honest bimodal density the
# same if both share the same mean. To evaluate full densities $\hat{p}_i(y)$
# and CDFs $\hat{F}_i(y)$ across $n$ held-out queries ($i = 1, \dots, n$),
# `lazy` computes proper scoring rules alongside joint calibration checks:
#
# 1. **Conditional Density Estimation (`cde_loss`):**
#    $$\mathrm{CDE} = \frac{1}{n}\sum_{i=1}^n \left[\int_{\mathbb{R}} \hat{p}_i(y)^2\,\mathrm{d}y - 2\hat{p}_i(y_i)\right].$$
#    By completing the square, $\mathbb{E}[\mathrm{CDE}] = \int (\hat{p}_i - p_i)^2\,\mathrm{d}y - \int p_i(y)^2\,\mathrm{d}y$
#    estimates integrated $L^2$ density error up to the constant $-\int p_i(y)^2\,\mathrm{d}y$,
#    which is why `cde_loss` is often negative (lower is better; units
#    $[\text{target}]^{-1}$). `model.score(X, y)` returns $-\mathrm{CDE}$ so
#    higher values mean better fit in scikit-learn.
# 2. **Continuous Ranked Probability Score (`crps`):**
#    $$\mathrm{CRPS} = \frac{1}{n}\sum_{i=1}^n \int_{\mathbb{R}} \bigl(\hat{F}_i(y) - \mathbf{1}\{y \ge y_i\}\bigr)^2\,\mathrm{d}y,$$
#    where $\mathbf{1}\{y \ge y_i\}$ is the step indicator at truth $y_i$. CRPS
#    is reported in target units and collapses smoothly to MAE
#    $|\hat{y}_i - y_i|$ for point predictions $\hat{y}_i$.
# 3. **Negative Log-Likelihood (`nll`):**
#    $$\mathrm{NLL} = -\frac{1}{n}\sum_{i=1}^n \ln \max\bigl(\hat{p}_i(y_i),\, 10^{-12}\bigr),$$
#    measured in nats, which penalizes overconfident misses heavily.
# 4. **Calibration (`pit_ks`, `cov_68`, `cov_95`):** Evaluating
#    $u_i = \hat{F}_i(y_i) \in [0, 1]$ yields $\mathrm{Uniform}(0, 1)$ values
#    when predictions are calibrated. A U-shaped PIT histogram diagnoses
#    overconfident intervals. A central dome diagnoses underconfident intervals.
#    A monotonic slope reveals bias. `pit_ks` reports the Kolmogorov-Smirnov
#    distance between empirical PIT values and $\mathrm{Uniform}(0, 1)$ (lower is
#    better), while `cov_68` and `cov_95` verify empirical containment within
#    central $68\%$ and $95\%$ intervals.

# %% Score chirp gap predictions and check empirical coverage (Table 1)
t0 = time.perf_counter()
dist_gap = tfm_chirp.predict_distribution(X_test)
gap_s = time.perf_counter() - t0
gap_row, gap_pit = score_distribution(
    dist_gap, tfm_chirp.grid_, y_test,
    f"TabPFN-{tfm_chirp.provenance_['version']} (gaps)", gap_s, "median",
)
print(
    f"Gap RMSE -> TabPFN median: {gap_row['rmse']:.3f} | "
    f"GP mean: {rmse(gp_chirp.predict(X_test), y_test):.3f} | "
    f"GBT: {rmse(gbt_chirp.predict(X_test), y_test):.3f}"
)
show_table(pd.DataFrame([gap_row]).set_index("model"), decimals=4)

# %% [markdown]
# We score the chirp gaps with `point="median"` because skewed and bimodal gap
# densities make the median a natural robust center (whereas on roughly
# symmetric log-price distributions in Section 2A we evaluate `"mean"` to match
# standard RMSE benchmarks).
#
# ### Ceiling: Extrapolation Outside the Context Support
#
# In-context attention interpolates across patterns present inside
# $\mathcal{D}_{\text{ctx}}$. When a query moves outside the context range
# ($x < 0$ or $x > 10$ here), a TFM cannot extrapolate an analytic oscillation
# and reverts toward a flat baseline whose predictive interval width is **not**
# a reliable warning of failure. In Figure 1B, the cyan median line flattens
# inside the shaded gray zones beyond $x = 0$ and $x = 10$ while the white
# dashed 95% interval settles into a constant band.

# %% Probe extrapolation beyond context range [0, 10] (Fig 1B)
x_extrap = pd.DataFrame({"x": np.linspace(-2.5, 12.5, 500)})
dist_extrap = tfm_chirp.predict_distribution(x_extrap)
pdfs_extrap = dist_extrap.on_grid(tfm_chirp.grid_)
med_extrap = metrics.grid_point_estimate(tfm_chirp.grid_, pdfs_extrap, "median")
lo95_e, hi95_e = dist_extrap.interval(0.95).T
plot_chirp_extrapolation(
    x_extrap["x"], tfm_chirp.grid_.centers,
    pdfs_extrap, med_extrap, lo95_e, hi95_e,
    (float(y_train.min()) - 1.5, float(y_train.max()) + 1.5),
)

# %% [markdown]
# **Explore 1 (5 min): Chirp Noise, Gaps, and Distractor Columns**
#
# - **Predict first:** Before running the cell, predict what happens to `cde_loss`
#   and `cov_68` if you append 8 pure Gaussian noise columns (`EX_N_DISTRACTORS = 8`)
#   to a 1-D chirp at fixed `(EX_NOISE, EX_N_GAPS)`.
# - **Edit & Run:** Try `EX_NOISE = 0.05`, `EX_N_GAPS = 2`, and toggle
#   `EX_N_DISTRACTORS`. The cell prints both the clean `d=1` baseline and the
#   noisy `d=1+EX_N_DISTRACTORS` table side by side.
# - **Check:** How much does `crps` or `cde_loss` degrade when 89% of the
#   columns are uninformative Gaussian noise? Figure 1C plots both metrics and
#   overlaid gap-row conditional densities for the clean (`#0072B2` solid) vs.
#   noisy (`#D55E00` dashed) context fits.

# %% Explore 1: chirp noise, gaps, and irrelevant columns
EX_NOISE = 0.05
EX_N_GAPS = 2
EX_N_DISTRACTORS = 8  # Appends pure Gaussian noise columns beside x.

ex_rng = np.random.default_rng(SEED)
x_tr_ex, x_te_ex, y_tr_ex, y_te_ex = datasets.load_dataset(
    "chirp", split=True, return_X_y=True, n_samples=1_000,
    noise=EX_NOISE, n_gaps=EX_N_GAPS, gap_width=0.14, random_state=SEED,
)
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
        dist_ex, ex_grid, y_te_ex,
        f"d={x_tr_run.shape[1]} ({n_noise} noise)", point="median",
    )
    ex_rows.append(row_ex)
    ex_pdfs[n_noise] = dist_ex.on_grid(ex_grid)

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
# Ad-hoc train/test splits make comparisons across papers unreliable. `lazy`
# packages two standard curated regression suites with checksum-verified OpenML
# splits: [TabArena](https://arxiv.org/abs/2506.16791) (`tabarena_*`, 13 tasks)
# and [OpenML-CTR23](https://www.openml.org/s/353) (`ctr23_*`, 35 tasks).
# Passing `split=True, fold=k` retrieves the exact pinned split `k` without
# extra dependencies. First we inspect the dataset registry without downloading
# any tables.

# %% Inspect available suites and TabArena tasks
catalog = datasets.list_datasets()
print("Datasets per suite prefix:")
print(catalog.groupby(catalog.index.str.split("_").str[0]).size())

tabarena_tasks = catalog[catalog.index.str.startswith("tabarena_")][
    ["n_rows", "n_features", "target", "license"]
]
show_table(tabarena_tasks, decimals=0)

# %% [markdown]
# #### One Split, Five Models (`tabarena_houses`)
#
# Every backend in `lazy` shares identical parameters and defaults, so swapping
# between `tabpfn` (5,000 histogram buckets, strong GPU accuracy, non-commercial
# weights) and `tabicl` (999 quantiles, BSD-licensed and fast on CPU or large
# tables) or pooling them inside `LazyEnsembleModel` takes minimal code change.
#
# On fold 0 of `tabarena_houses` (`13,760` training rows, `6,880` test rows,
# target `LnMedianHouseValue` representing natural-log median house value in US
# dollars), we configure `LazyEnsembleModel` with `pooling="geometric"` and
# `n_estimators=4` on both backends for T4 speed. Geometric pooling forms
# $p_{\text{pool}}(y \mid x) \propto \prod_{k=1}^K \bigl(p_k(y \mid x) + \epsilon\bigr)^{w_k}$,
# where $k$ indexes the $K=2$ backends, $w_k = 1/K$ are uniform weights summing
# to $1$, and $\epsilon$ (`1e-10` times uniform grid density) prevents log-zero
# collapse. `pool_h.named_estimators_` stores the fitted `tabpfn` and `tabicl`
# estimators after one `.fit()` call; note that evaluating `pool_h` predicts
# both members again to pool on a shared grid, and we evaluate against
# `HistGradientBoostingRegressor` and standardized `Ridge` on the exact same
# fold-0 split.

# %% Load tabarena_houses and fit the TabPFN + TabICL geometric pool
train_h, test_h = datasets.load_dataset("tabarena_houses", split=True, fold=0)
print(f"{train_h.description} | {len(train_h):,} train, {len(test_h):,} test")

pool_h = lazy.LazyEnsembleModel(
    [
        lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED),
        lazy.LazyModel("tabicl", n_estimators=4, random_state=SEED),
    ],
    pooling="geometric",
    random_state=SEED,
)
t0 = time.perf_counter()
pool_h.fit(train_h.X, train_h.y)
pool_fit_s = time.perf_counter() - t0
print(f"Ensemble fit (caches both TFM contexts): {pool_fit_s:.2f} s")

tabpfn_h = pool_h.named_estimators_["tabpfn"]
tabicl_h = pool_h.named_estimators_["tabicl"]

# %% Score all five models on the shared pool grid (Table 2, Fig 2A)
models_h = [
    (f"TabPFN ({tabpfn_h.provenance_['version']})", tabpfn_h),
    (f"TabICL ({tabicl_h.provenance_['version']})", tabicl_h),
    ("Geo Pool (PFN+ICL)", pool_h),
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

for label, base_clf in [
    ("GBT", ensemble.HistGradientBoostingRegressor(random_state=SEED)),
    ("Ridge", pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge(alpha=1.0)
    )),
]:
    rows_h.append(score_point_baseline(
        label, base_clf, train_h.X, train_h.y, test_h.X, test_h.y
    ))

df_h = pd.DataFrame(rows_h).set_index("model")
show_table(df_h, decimals=4)
plot_houses_benchmark(df_h)

# %% [markdown]
# Figure 2A compares point RMSE across all five estimators alongside full-density
# CRPS across the three TFM runs, while the calibration trio (Figure 2B) reads
# directly from the cached `pit_h` values without running extra GPU passes:
#
# - **Left (PIT histogram):** Well-calibrated PDFs produce bars near the
#   dashed uniform reference density $1.0$.
# - **Center (PIT Q-Q):** Curves hugging the 1:1 diagonal indicate accurate
#   quantiles across every probability level, while an S-shape reveals under- or
#   over-dispersion.
# - **Right (Coverage curve):** The coverage curve compares nominal credible
#   levels ($10\%$ to $99\%$) against empirical containment fractions.

# %% Render calibration trio for TabPFN, TabICL, and their geometric pool (Fig 2B)
plot_calibration_trio(pit_h)

# %% [markdown]
# ### 2B. Skewed Targets, Grid Pitfalls, and Exact Log Transforms *(Optional Skip A)*
#
# Real scientific and economic targets frequently span orders of magnitude or
# split into distinct regimes. On `tabarena_healthcare_insurance_expenses`
# (`892` training rows, `446` test rows, target `charges` in USD), smoking
# status splits costs into skewed modes.
#
# Remember two grid rules before transforming positive targets ($y > 0$):
#
# 1. **Beware short grid cutoffs:** `predict_proba(X, y_grid)` drops any
#    probability mass outside `y_grid` and renormalizes what remains inside,
#    making clipped densities look artificially narrow (`lazy`'s native grid
#    reaches far into both tails by default).
# 2. **Keep bin mass exact under log transforms:** `LazyModel` omits a silent
#    `y_transform` flag so transformations never alter grid units implicitly.
#    When fitting on $w = \ln y$ over histogram grid edges $e_j^{\log} = \ln e_j^y$
#    with bin widths $\Delta w_j = e_j^{\log} - e_{j-1}^{\log}$ and
#    $\Delta y_j = e_j^y - e_{j-1}^y$, each bin's probability mass
#    $m_j = p_W(w_j)\,\Delta w_j$ at bin center $w_j$ is invariant, so dividing
#    by $\Delta y_j$ maps densities back to linear USD space with exact unit
#    normalization ($\sum_j p_Y(y_j)\,\Delta y_j = 1$).
#
# #### Technical Note: Change of Variables vs. Exact Bin-Mass Conservation
#
# Continuous change of variables gives $p_Y(y \mid x) = p_W(\ln y \mid x) / y$.
# Evaluating the Jacobian factor $1/y$ only at bin centers introduces
# quadrature drift across wide log-spaced bins. Constructing matched histogram
# grids (`normalization="histogram"`) ensures
# $p_Y(y_j) = p_W(w_j)\,\Delta w_j / \Delta y_j$ conserves exact probability
# mass on any grid.
#
# We now compare linear and log-space TabPFN fits on a shared log-spaced
# histogram grid spanning the observed charge range (`Table 3`), and overlay
# `Linear fit` (`#0072B2` solid) against `Log fit (rebinned)` (`#D55E00` dashed)
# on six held-out policies using `point="median"` (`Figure 2C`).

# %% Compare linear vs exact log-space grid on bimodal insurance charges (Table 3, Fig 2C)
ins_train, ins_test = datasets.load_dataset(
    "tabarena_healthcare_insurance_expenses", split=True, fold=0
)
ins_linear = lazy.LazyModel("tabpfn", random_state=SEED).fit(
    ins_train.X, ins_train.y
)
ins_log = lazy.LazyModel("tabpfn", random_state=SEED).fit(
    ins_train.X, np.log(ins_train.y)
)

y_lo_ins = float(min(ins_train.y.min(), ins_test.y.min())) * 0.7
y_hi_ins = float(max(ins_train.y.max(), ins_test.y.max())) * 1.25
edges_y = np.geomspace(y_lo_ins, y_hi_ins, 201)
grid_ins_y = lazy.Grid.from_edges(edges_y, normalization="histogram")
grid_ins_log = lazy.Grid.from_edges(np.log(edges_y), normalization="histogram")

pdfs_ins_lin = ins_linear.predict_proba(ins_test.X, y_grid=grid_ins_y)
pdfs_ins_from_log = (
    ins_log.predict_proba(ins_test.X, y_grid=grid_ins_log) * grid_ins_log.widths
) / grid_ins_y.widths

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
# - **Predict first:** Is the RMSE gap between a TFM and `HistGradientBoosting`
#   larger or smaller than fold-to-fold standard deviation across pinned splits?
# - **Edit & Run:** Adjust `EX_TASK` (try `"tabarena_airfoil_self_noise"` or
#   `"ctr23_energy_efficiency"`), swap `EX_BACKEND` between `"tabpfn"` and
#   `"tabicl"`, and run across `EX_N_SPLITS = 3` folds.
# - **Check:** Compare the mean and standard deviation across folds for both
#   RMSE and CRPS, plus the paired fold-by-fold RMSE chart (`Figure 2D`).

# %% Explore 2: multi-split benchmark across pinned OpenML folds
EX_TASK = "tabarena_airfoil_self_noise"  # Try "ctr23_energy_efficiency".
EX_BACKEND = "tabpfn"  # Try "tabicl".
EX_N_ESTIMATORS = 4
EX_N_SPLITS = 3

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

split_df = pd.DataFrame(split_rows)
show_table(split_df.set_index("fold").agg(["mean", "std"]), 4)
plot_fold_comparison(split_df, EX_TASK, EX_BACKEND)

# %% [markdown]
# ---
# ## 3. Sample Efficiency and In-Context Selection-Bias Repair
#
# ### 3A. Data Efficiency Without Gradient Loops
#
# In yesterday's colloquium, TFMs matched decade-tuned astrophysical pipelines
# from roughly $40\times$ fewer labeled objects because pretraining over causal
# graphs supplies strong structural priors in low-label regimes. We test that
# scaling on `tabarena_houses` (shuffling training rows once so small slices
# are i.i.d. draws rather than contiguous regions) across context sizes
# $N_{\text{ctx}} \in \{50, 150, 500, 1500, 5000\}$ on a fixed 2,000-district
# test slice, pitting `LazyModel("tabpfn", n_estimators=4)` against
# `HistGradientBoostingRegressor`.

# %% Measure learning curve across context sizes from 50 to 5,000 rows (Fig 3A)
shuf_idx = rng.permutation(len(train_h))
x_h_shuf = train_h.X.iloc[shuf_idx].reset_index(drop=True)
y_h_shuf = train_h.y[shuf_idx]
X_h_lc, y_h_lc = test_h.X.iloc[:2_000], test_h.y[:2_000]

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

lc_table = pd.DataFrame(lc_rows)
show_table(lc_table.set_index("n_context"), decimals=4)
plot_learning_curve(lc_table, "LnMedianHouseValue")

# %% [markdown]
# ### 3B. Covariate Shift and Live In-Context Calibration Repair
#
# In-context inference assumes that labeled context rows and target queries
# come from the same population. In scientific catalogs, spectroscopic or
# expensive ground-truth labels often over-sample bright or easily measured
# objects while missing fainter populations.
#
# We simulate that selection regime on `tabarena_houses` by restricting our
# initial context to `2,000` higher-income districts (`MedianIncome >= inc_med`,
# computed on the training set) and evaluating on lower-income test districts
# (`MedianIncome < inc_med`). Because a TFM reads its context dynamically at
# inference time, appending 150 representative lower-income districts to the
# context repairs both systematic prediction bias and PIT calibration with
# zero model retraining (`Table 4`, `Figure 3B`).

# %% Diagnose selection bias and repair it with 150 calibration rows (Table 4, Fig 3B)
inc_med = float(np.median(train_h.X["MedianIncome"]))
high_inc_tr = (train_h.X["MedianIncome"] >= inc_med).to_numpy()
low_inc_te = (test_h.X["MedianIncome"] < inc_med).to_numpy()

x_bias = train_h.X[high_inc_tr].iloc[:2_000]
y_bias = train_h.y[high_inc_tr][:2_000]
x_target = test_h.X[low_inc_te].iloc[:2_000]
y_target = test_h.y[low_inc_te][:2_000]

x_cal = train_h.X[~high_inc_tr].iloc[:150]
y_cal = train_h.y[~high_inc_tr][:150]
x_repaired = pd.concat([x_bias, x_cal], ignore_index=True)
y_repaired = np.concatenate([y_bias, y_cal])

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
# - **Predict first:** How few representative rows (`EX_CAL_N`) are needed to
#   stabilize PIT calibration under an income shift vs. a geographic shift
#   (`EX_SHIFT_COL = "Latitude"`)?
# - **Edit & Run:** Change `EX_CAL_N` (`25`, `150`, `400`) or swap
#   `EX_SHIFT_COL` between `"MedianIncome"` and `"Latitude"`.
# - **Check:** Watch `pit_ks` and `cov_68` move toward nominal calibration as
#   `EX_CAL_N` grows across `0`, `25`, and `EX_CAL_N` (`Figure 3C`).

# %% Explore 3: calibration repair sensitivity across shift column and sample count
EX_SHIFT_COL = "MedianIncome"  # Try "Latitude" for north-to-south shift.
EX_CAL_N = 150  # Try 25, 150, or 400 calibration rows.

col_med = float(np.median(train_h.X[EX_SHIFT_COL]))
in_mask = (train_h.X[EX_SHIFT_COL] >= col_med).to_numpy()
out_te = (test_h.X[EX_SHIFT_COL] < col_med).to_numpy()

x_b_ex = train_h.X[in_mask].iloc[:2_000]
y_b_ex = train_h.y[in_mask][:2_000]
x_t_ex = test_h.X[out_te].iloc[:2_000]
y_t_ex = test_h.y[out_te][:2_000]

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
# Because a TFM has neither regression coefficients nor fixed tree splits, we
# probe what it relies on by perturbing inputs or context rows and measuring
# how the **entire predicted distribution** responds. Remember two rules before
# calling `lazy.interp`:
#
# 1. **Pass held-out test rows (`X_test`), never context rows (`X_train`),**
#    because an in-context model recognizes its context rows directly.
# 2. **Check the sign convention:** for loss metrics (`"cde_loss"`, `"crps"`,
#    `"nll"`), `lazy.interp` attributes **minus the loss** so **positive values
#    indicate a helpful feature**. For `"mean"`, values measure signed shifts
#    in predicted mean (in target units), so `importance(signed=False)` averages
#    absolute magnitudes when positive and negative row shifts would cancel.
#
# Using a compact 2,000-row TabPFN context on `tabarena_houses` (`n_estimators=4`
# so attributions run in seconds on T4), we first run column-wise
# **permutation importance** (`Figure 4A`) and then group correlated columns
# (`location`, `size_density`, `income`, `age`) so redundant features do not
# mask each other.

# %% Permutation importance and semantic groups on tabarena_houses (Fig 4A)
tabpfn_h_fast = lazy.LazyModel("tabpfn", n_estimators=4, random_state=SEED).fit(
    x_h_shuf.iloc[:2_000], y_h_shuf[:2_000]
)
X_h_eval, y_h_eval = test_h.X.iloc[:300], test_h.y[:300]

perm_h = interp.explain(
    tabpfn_h_fast, X_h_eval, y_h_eval,
    metric=["cde_loss", "crps", "nll", "mean"],
    method="permutation", random_state=SEED,
)
print("Houses permutation importance (positive = improves score):")
show_table(perm_h.importance(), decimals=4)
perm_plot = perm_h.plot(["crps", "nll"], uncertainty="bootstrap")
plt.show()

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
# Permutation breaks correlations across features (for example shuffling
# `Latitude` without `Longitude` moves a house into the ocean or desert).
# `interp.buildup` instead refits clones as semantic groups enter one at a
# time, plotting one test row's density (`row=0`) from the uninformative
# noise-only prior at the top down to the full posterior at the bottom
# (`Figure 4B`). Passing `X_h_eval.iloc[:15]` with `order="row"` ranks feature
# groups by how much each group improves that single district's score.

# %% Sequential density buildup ridgeline for one California district (Fig 4B)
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
# Having seen how permutation and sequential refits behave on correlated
# housing features, we organize all six diagnostic tools in `lazy.interp` by
# the exact question each answers (for feature set $F$ of size $p = |F|$,
# query row $x_i \in \mathbb{R}^p$, and feature baseline $b \in \mathbb{R}^p$):
#
# | Method | Question Asked | Needs Context / Smooth Fit | Primary Caveat |
# |---|---|---|---|
# | `"permutation"` | How much does performance drop when column $j$ is shuffled across held-out rows? | No context; any model | Shuffling breaks feature correlations and queries off-manifold inputs |
# | `"loco"` *(default w/ context)* | How much worse is a clone refitted **without** column $j$? | Context required; any model | Under-credits redundant features because correlated columns compensate |
# | `buildup` | How does one row's density $p(y \mid x_i)$ sharpen as groups enter sequentially? | Context required; any model | Sequential gain depends on group insertion order |
# | `"shapley"` | What is feature $j$'s average marginal gain across coalitions $S \subseteq F \setminus \{j\}$? | Context required; any model | Exact requires $2^p$ refits; sampling takes $O(p \cdot \text{n\_permutations})$ |
# | `"integrated_gradients"` | Along a path from baseline $b$ to query $x_i$, how much metric shift accumulates along $j$? | Context + smooth fit (`transforms=("none",), outlier_threshold=None, mixed_precision=False`) | Depends on baseline $b$ and fails across discrete quantile/rank transforms |
# | `explain_context` | Which training **context rows** shift query $x_i$'s distribution? | Context required; `"gradient"` or `"loo"` | Gradient variant misses target values $y_{\text{ctx}}$ (unlike `"loo"`) |
#
# #### Technical Note: Shapley and Integrated-Gradients Formulas
#
# - **Shapley attribution by refit** evaluates metric functional $v_i(S)$ on a
#   clone refitted with subset $S \subseteq F$:
#   $$\phi_{ij} = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\bigl[v_i(S \cup \{j\}) - v_i(S)\bigr],$$
#   where $v_i(\varnothing)$ fits on standard normal noise and exact additivity
#   $\sum_{j=1}^p \phi_{ij} = v_i(F) - v_i(\varnothing)$ is verified via
#   `explanation.sum_error` of shape `(n_metrics, n_rows)`.
# - **Integrated gradients** integrates path derivatives from context column
#   means $b$ to $x_i$ (`n_steps=128` by default; Riemann quadrature error
#   falls as `n_steps` grows):
#   $$\mathrm{IG}_{ij}(x_i; b) = (x_{ij} - b_j)\int_0^1 \frac{\partial v_i}{\partial x_j}\!\bigl(b + \alpha(x_i - b)\bigr)\,\mathrm{d}\alpha,$$
#   where $\alpha \in [0, 1]$ parameterizes the linear interpolation path.
#
# To pit all four feature methods plus `explain_context` against known domain
# physics (cement and curing age raise concrete strength while excess water
# lowers it), we safely release earlier T4 model references and fit a smooth
# `TabICL` model (`n_estimators=4`) on `tabarena_concrete_compressive_strength`
# (`686` training rows, `344` test rows, target strength in MPa, evaluated with
# `method="mode"` to track peak strength).

# %% Release prior VRAM and fit differentiable TabICL on concrete
release_models(
    globals(),
    [
        "pool_h", "tabpfn_h", "tabicl_h", "tabpfn_h_fast",
        "ins_linear", "ins_log", "m_lc", "m_bias", "m_rep", "m_ex_rep",
    ],
)

c_train, c_test = datasets.load_dataset(
    "tabarena_concrete_compressive_strength", split=True, fold=0
)
METRICS_C = ["crps", "nll", "mean"]
X_c_eval, y_c_eval = c_test.X.iloc[:30], c_test.y[:30]

smooth_c = lazy.LazyModel(
    "tabicl", n_estimators=4, transforms=("none",),
    outlier_threshold=None, mixed_precision=False,
    random_state=SEED, progress=False,
).fit(c_train.X, c_train.y)
show_table(smooth_c.evaluate(c_test.X, c_test.y, method="mode").T, decimals=4)

# %% [markdown]
# Next we run **permutation**, **LOCO**, sampled **Shapley** (`n_permutations=16`),
# and **integrated gradients** (`n_steps=64`) on the same `30` held-out mixes,
# check exact additivity via `sum_error`, and compare rankings in Table 5.

# %% Compare permutation, LOCO, sampled Shapley, and IG on concrete (Table 5)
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
    metric=METRICS_C, method="integrated_gradients", n_steps=64,
    random_state=SEED,
)

mean_idx = METRICS_C.index("mean")
shap_err = float(np.max(np.abs(shap_c.sum_error[mean_idx])))
ig_err = float(np.max(np.abs(ig_c.sum_error[mean_idx])))
print(
    f"Max |sum_error| on 'mean' -> Shapley: {shap_err:.2e} | "
    f"IG: {ig_err:.2e} MPa"
)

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
# Figure 4C compares all four attribution methods side by side on CRPS, and
# Figure 4D displays three views of the Shapley attributions across concrete
# mixes:
#
# - **Global importance bars (`METRICS_C`):** Cement and curing age drive
#   uncertainty (`crps`, `nll`), whereas positive and negative signed `"mean"`
#   shifts largely cancel across diverse mixes.
# - **Beeswarm (`kind="beeswarm"`):** High cement and older curing age push
#   predicted strength upward, whereas excess water lowers predicted strength.
# - **Nonlinear hydration curve:** Plotting per-row Shapley `mean` impact
#   against curing age on a log axis exposes rapid early strength gain followed
#   by a plateau past 28 days.

# %% Plot Shapley bars, beeswarm, and nonlinear curing-age curve (Fig 4D)
shap_bar = shap_c.plot(METRICS_C)
plt.show()

shap_bee = shap_c.plot("mean", kind="beeswarm", color_by="value", X=X_c_eval)
plt.show()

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
# Finally, `interp.explain_context(..., method="gradient")` attributes query
# predictions (`X_c_eval.iloc[:3]`) back to individual **training context
# rows**. In Figure 4E, inspect:
#
# - **Top-influential context table (`ctx_c.top`):** Lists the training mixes
#   that shift query row `0`'s predicted mean most strongly.
# - **Context density overlay (`plot_density`):** Plots the query's predicted
#   density against the target values of the highest-impact training rows.
# - **Neighbor strip (`plot_neighbors`):** Compares query row `0`'s feature
#   values side by side with up to three positive- and three negative-influence
#   context mixes (up to six neighbor strips total). (On Day 2, we extend this
#   exact diagnostic pattern to multimodal image-and-text row cards via
#   `plot_row`.)

# %% Attribute query predictions back to individual context rows (Fig 4E)
ctx_c = interp.explain_context(
    smooth_c, X_c_eval.iloc[:3], y_c_eval[:3], c_train.X, c_train.y,
    metric=METRICS_C, method="gradient",
)
top_c0 = ctx_c.top(3, "mean", X_context=c_train.X)
show_table(top_c0[top_c0["row"] == 0], decimals=2)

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
# - **Predict first:** Does curing age dominate predictions more strongly for
#   young concrete mixes (age $\le 14$ days) or mature mixes (age $> 14$ days)?
# - **Edit & Run:** Toggle `EX_INTERP_METHOD` between `"permutation"` and
#   `"loco"`, or change `EX_AGE_CUT` (`7`, `14`, `28` days; capped at 80 rows per
#   regime so `"loco"` stays fast on T4).
# - **Check:** Compare which concrete ingredients swap importance rankings
#   between the two curing regimes in Table 6 and Figure 4F.

# %% Explore 4: compare feature importance for young vs mature concrete mixes
EX_INTERP_METHOD = "permutation"  # Try "loco" for exact column refits.
EX_AGE_CUT = 14.0

young_mask = (c_test.X[age_col] <= EX_AGE_CUT).to_numpy()
mature_mask = (c_test.X[age_col] > EX_AGE_CUT).to_numpy()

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
# We keep LSST DESC Data Challenge 1 (DC1) off by default during the live
# session because downloading both Zenodo catalog files fetches roughly 1 GB on
# first run. After the workshop (or whenever your Zenodo cache is warm), flip
# `RUN_DC1 = True` to predict real galaxy $p(z)$ distributions onto
# `datasets.DC1_GRID` (`200` bins over $0 \le z \le 2$), inspect photo-$z$
# metrics under `scale="1+y"` (normalized residual $e_i = (\hat{z}_i - z_i) / (1 + z_i)$,
# robust scatter $\sigma_{\mathrm{NMAD}} = 1.4826\,\mathrm{median}(|e_i - \mathrm{median}(e_i)|)$,
# and catastrophic outlier rate $|e_i| > 0.15$), and test spectroscopic
# selection-bias repair on `datasets.fetch_dc1_biased()`.

# %% Optional LSST DESC DC1 photometric redshift and biased-split extension
RUN_DC1 = False  # Set True after the workshop (~1 GB download on first run).

if RUN_DC1:
    release_models(globals(), ["smooth_c"])
    dc1_rng = np.random.default_rng(SEED)

    dc1_train, dc1_test = datasets.fetch_dc1(split=True)
    ctx_idx = dc1_rng.choice(len(dc1_train), size=10_000, replace=False)
    qry_idx = dc1_rng.choice(len(dc1_test), size=3_000, replace=False)
    x_z = dc1_train.features("mag-color").iloc[ctx_idx].reset_index(drop=True)
    z_tr = dc1_train.redshift[ctx_idx]
    x_z_te = dc1_test.features("mag-color").iloc[qry_idx].reset_index(drop=True)
    z_te = dc1_test.redshift[qry_idx]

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
# ## 6. Recap, API Reference, and Bridge to Day 2
#
# ### Four Takeaways From Day 1
#
# 1. **In-context prediction replaces per-dataset training loops:** `LazyModel.fit`
#    caches encoded context rows once and records every modeling choice in
#    `provenance_`; a single `predict_distribution()` call yields exact PDFs,
#    CDFs, quantiles, intervals, samples, and PIT diagnostics.
# 2. **Proper scores test the whole density:** CDE loss, CRPS, NLL, and PIT
#    separate models that assign honest multimodal uncertainty from models that
#    are merely confident around a point average, and matched histogram `Grid`
#    edges keep target transforms normalized to unity.
# 3. **Context governs both extrapolation and shift:** TFMs generalize strongly
#    in small-sample tabular regimes ($N_{\text{ctx}} \approx 10^2$ to $10^4$)
#    but flatten outside feature support and inherit sampling bias, which can
#    often be repaired in context with ~150 representative rows and zero
#    retraining.
# 4. **Match interpretability to the question:** `permutation`, `loco`,
#    `shapley`, `integrated_gradients`, `buildup`, and `explain_context` reveal
#    both what moves the predicted mean and what sharpens uncertainty.
#
# ### Core `lazy` Quick Reference
#
# | Call | Purpose |
# |---|---|
# | `lazy.LazyModel("tabpfn", random_state=SEED)` | Unified scikit-learn estimator (`"tabpfn"`, `"tabicl"`, `"limix"`, `"tabfm"`, `"kumo"`, `"causilo"`, `"seldon"`) |
# | `dist = model.predict_distribution(X_test)` | One forward pass returning `.mean()`, `.median()`, `.mode()`, `.pdf()`, `.cdf()`, `.ppf()`, `.interval()`, `.pit()`, `.rvs()`, `.on_grid(grid)` |
# | `lazy.Grid.from_edges(edges, normalization="histogram")` | Mass-conserving binning for log transforms and domain grids |
# | `lazy.LazyEnsembleModel(["tabpfn", "tabicl"])` | Geometric, linear, or quantile pooling across backends (`named_estimators_`) |
# | `lazy.interp.explain(..., method=..., metric=...)` | Feature and grouped attribution across `"cde_loss"`, `"crps"`, `"nll"`, `"mean"` |
# | `lazy.interp.buildup(...)` / `explain_context(...)` | Sequential single-row density sharpening and influential context rows |
#
# **Tomorrow (Day 2: Multimodal Tables):** Real scientific catalogs carry galaxy
# image cutouts, text notes, and light curves alongside numbers. Tomorrow we
# explore frozen pretrained encoders (`lazy.encoders`), high-dimensional
# embedding geometry, `lazy.Tabularizer` variance fusion, episodic
# `AdaptiveReducer`, multimodal `plot_row` pixel/token attribution cards, and
# astronomical dynamic-range scaling pitfalls (`stretch="item"` vs.
# `stretch="context"`).
