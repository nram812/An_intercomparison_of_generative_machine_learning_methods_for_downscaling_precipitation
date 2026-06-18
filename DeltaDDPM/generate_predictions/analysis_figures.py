"""
Publication Figure Generation for Generative Downscaling Intercomparison
=========================================================================
Reads NetCDF outputs from inference_multi_gcm.py and produces:

  Fig 1: Seasonal climatology (DJF, JJA mean precip) — maps
  Fig 2: Rx1day & CDD spatial maps, historical period
  Fig 3: Log-histogram distance (LHD) & RALSD error metrics — bar/heatmap
  Fig 4: Ensemble dispersion — spread-skill, rank histograms, CRPS
  Fig 5: Climate change signal by quantile (historical vs future)

Usage:
    python analysis_figures.py --input_dir <path_to_gcm_inference_results>
"""

import os
import sys
import argparse
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from scipy import stats

# =============================================================================
# CLI
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", type=str, required=True,
                    help="Directory with *_hist_*mem.nc and *_future_*mem.nc files")
parser.add_argument("--output_dir", type=str, default=None,
                    help="Where to save figures (default: input_dir/figures)")
parser.add_argument("--training_gcm", type=str, default="ACCESS-CM2")
parser.add_argument("--dpi", type=int, default=300)
args = parser.parse_args()

INPUT_DIR = args.input_dir
FIG_DIR = args.output_dir or os.path.join(INPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
TRAINING_GCM = args.training_gcm
DPI = args.dpi

# Publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox_inches": "tight",
    "savefig.pad_inches": 0.1,
})

# Color palette — distinguishable for ~9 models
MODEL_COLORS = {
    "StandardDDPM": "#1f77b4",
    "CosineScheduleDDPM": "#6baed6",
    "SingleStageDDPM_Linear": "#2ca02c",
    "t_EDM_Direct": "#d62728",
    "ResidualFlowMatching": "#ff7f0e",
    "ResidualFlowMatching_df5": "#e6550d",
    "ResidualFlowMatching_GAN": "#8c564b",
    "SingleStageFlow_Gaussian": "#9467bd",
    "SingleStageFlow_tFlow": "#7b4173",
    "Truth": "black",
}

MODEL_SHORT = {
    "StandardDDPM": "DDPM",
    "CosineScheduleDDPM": "DDPM-cos",
    "SingleStageDDPM_Linear": "SS-DDPM",
    "t_EDM_Direct": "t-EDM",
    "ResidualFlowMatching": "FM-Gauss",
    "ResidualFlowMatching_df5": "FM-t5",
    "ResidualFlowMatching_GAN": "FM-int",
    "SingleStageFlow_Gaussian": "SS-FM",
    "SingleStageFlow_tFlow": "SS-tFlow",
}


# =============================================================================
# Data loading
# =============================================================================
def discover_files(input_dir):
    """Discover all inference NetCDF files and index them."""
    files = glob.glob(os.path.join(input_dir, "*_*mem.nc"))
    records = []
    for f in files:
        bn = os.path.basename(f).replace(".nc", "")
        parts = bn.rsplit("_", 2)  # model_gcm_period_Nmem
        # More robust parsing from attrs
        ds = xr.open_dataset(f)
        records.append({
            "path": f,
            "model": ds.attrs.get("model", "unknown"),
            "gcm": ds.attrs.get("gcm", "unknown"),
            "period": ds.attrs.get("period", "unknown"),
            "is_oos": ds.attrs.get("is_out_of_sample", "False") == "True",
            "n_members": int(ds.attrs.get("n_members", 1)),
        })
        ds.close()
    return pd.DataFrame(records)


def load_dataset(path):
    """Load a single inference file."""
    ds = xr.open_dataset(path)
    return ds


# =============================================================================
# Metric functions
# =============================================================================
def seasonal_mean(pr, season):
    """Compute seasonal mean (DJF or JJA) from daily data."""
    months = pr.time.dt.month
    if season == "DJF":
        mask = months.isin([12, 1, 2])
    elif season == "JJA":
        mask = months.isin([6, 7, 8])
    else:
        mask = months.isin([1,2,3,4,5,6,7,8,9,10,11,12])
    return pr.sel(time=mask).mean(dim="time")


def rx1day_annual(pr):
    """Annual maximum 1-day precipitation."""
    return pr.groupby("time.year").max(dim="time").mean(dim="year")


def cdd(pr, threshold=1.0):
    """Maximum consecutive dry days (pr < threshold mm/day)."""
    dry = (pr < threshold).values
    if dry.ndim == 2:
        # Single time series per gridpoint
        result = np.zeros(dry.shape[1:] if dry.ndim > 1 else (1,))
        # Simplified: compute per-year max CDD, then average
        pass
    # For spatial fields, compute per pixel
    T = dry.shape[0]
    H, W = dry.shape[1], dry.shape[2]
    max_cdd = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            series = dry[:, i, j]
            current = 0
            best = 0
            for t in range(T):
                if series[t]:
                    current += 1
                    best = max(best, current)
                else:
                    current = 0
            max_cdd[i, j] = best
    return max_cdd


def log_histogram_distance(pred, true, bins=100, eps=1e-10):
    """
    Log-Histogram Distance (LHD) from Rampal et al. (2025).
    LHD = sum_i |log(p_i + eps) - log(q_i + eps)|
    where p, q are normalized histogram counts.
    """
    # Flatten spatial dims, keep positive values
    p_flat = pred.flatten()
    t_flat = true.flatten()
    p_flat = p_flat[p_flat > 0]
    t_flat = t_flat[t_flat > 0]

    # Shared bin edges based on truth
    vmin = min(t_flat.min(), p_flat.min()) if len(p_flat) > 0 else t_flat.min()
    vmax = max(t_flat.max(), p_flat.max()) if len(p_flat) > 0 else t_flat.max()
    edges = np.linspace(np.log(vmin + eps), np.log(vmax + eps), bins + 1)

    h_pred, _ = np.histogram(np.log(p_flat + eps), bins=edges, density=True)
    h_true, _ = np.histogram(np.log(t_flat + eps), bins=edges, density=True)

    h_pred = h_pred / (h_pred.sum() + eps)
    h_true = h_true / (h_true.sum() + eps)

    lhd = np.sum(np.abs(np.log(h_pred + eps) - np.log(h_true + eps)))
    return lhd


def ralsd(pred, true):
    """
    Ratio of spatial standard deviations (RALSD).
    RALSD = std(pred) / std(true) for each timestep, then averaged.
    Values > 1 = too much variability, < 1 = too smooth.
    """
    std_pred = np.std(pred, axis=(-2, -1))
    std_true = np.std(true, axis=(-2, -1))
    ratio = std_pred / (std_true + 1e-10)
    return np.mean(ratio)


def crps_empirical(ensemble, obs):
    """
    Compute CRPS from ensemble members vs observation.
    ensemble: (M, ...) array of M members
    obs: (...) array of observations
    CRPS = E|X-y| - 0.5 * E|X-X'|
    """
    M = ensemble.shape[0]
    # E|X - y|
    term1 = np.mean(np.abs(ensemble - obs[np.newaxis, ...]), axis=0)
    # E|X - X'|
    term2 = 0.0
    for i in range(M):
        for j in range(i + 1, M):
            term2 += np.abs(ensemble[i] - ensemble[j])
    term2 = term2 * 2.0 / (M * (M - 1))
    return np.mean(term1 - 0.5 * term2)


def rank_histogram(ensemble, obs):
    """
    Compute rank histogram from ensemble + observation.
    ensemble: (M, T, H, W), obs: (T, H, W)
    Returns histogram counts for ranks 1..M+1.
    """
    M = ensemble.shape[0]
    # Flatten spatial and temporal dims
    ens_flat = ensemble.reshape(M, -1)  # (M, N)
    obs_flat = obs.flatten()  # (N,)

    N = obs_flat.shape[0]
    ranks = np.zeros(N, dtype=int)
    for n in range(N):
        rank = np.sum(ens_flat[:, n] < obs_flat[n]) + 1
        ranks[n] = rank

    hist, _ = np.histogram(ranks, bins=np.arange(0.5, M + 2.5, 1))
    return hist


def spread_skill(ensemble, obs):
    """
    Spread-skill: ensemble spread vs RMSE.
    Returns (spread_values, rmse_values) per time step.
    """
    ens_mean = ensemble.mean(axis=0)  # (T, H, W)
    spread = ensemble.std(axis=0).mean(axis=(-2, -1))  # (T,)
    rmse = np.sqrt(np.mean((ens_mean - obs) ** 2, axis=(-2, -1)))  # (T,)
    return spread, rmse


# =============================================================================
# Figure 1: Seasonal climatology maps
# =============================================================================
def fig_seasonal_climatology(file_index, gcm=None):
    """DJF and JJA mean precipitation: truth vs models."""
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[
        (file_index.period == "hist") & (file_index.gcm == gcm)
    ]

    if hist_files.empty:
        print(f"[SKIP] Fig1: no historical data for GCM={gcm}")
        return

    models = sorted(hist_files.model.unique())
    n_models = len(models)

    fig, axes = plt.subplots(2, n_models + 1, figsize=(3 * (n_models + 1), 6))

    for s_idx, season in enumerate(["DJF", "JJA"]):
        # Ground truth
        ds0 = load_dataset(hist_files.iloc[0].path)
        true_pr = xr.DataArray(ds0.pr_true.values, dims=["time", "lat", "lon"],
                                coords={"time": ds0.time.values})
        true_seas = seasonal_mean(true_pr, season).values

        vmax = np.percentile(true_seas, 95)
        ax = axes[s_idx, 0]
        im = ax.imshow(true_seas, cmap="Blues", vmin=0, vmax=vmax, origin="lower")
        ax.set_title(f"Truth\n{season}", fontsize=9)
        ax.axis("off")

        for m_idx, model in enumerate(models):
            row = hist_files[hist_files.model == model].iloc[0]
            ds = load_dataset(row.path)
            # Ensemble mean
            pred_mean = ds.pr_pred.mean(dim="member")
            pred_pr = xr.DataArray(pred_mean.values, dims=["time", "lat", "lon"],
                                    coords={"time": ds.time.values})
            pred_seas = seasonal_mean(pred_pr, season).values

            ax = axes[s_idx, m_idx + 1]
            ax.imshow(pred_seas, cmap="Blues", vmin=0, vmax=vmax, origin="lower")
            ax.set_title(f"{MODEL_SHORT.get(model, model)}\n{season}", fontsize=9)
            ax.axis("off")
            ds.close()

        ds0.close()

    plt.suptitle(f"Seasonal Mean Precipitation — {gcm}", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fig1_seasonal_clim_{gcm}.png"))
    plt.close()
    print(f"Saved fig1_seasonal_clim_{gcm}.png")


# =============================================================================
# Figure 2: Rx1day and CDD maps
# =============================================================================
def fig_rx1day_cdd(file_index, gcm=None):
    """Rx1day and CDD spatial maps."""
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[
        (file_index.period == "hist") & (file_index.gcm == gcm)
    ]
    if hist_files.empty:
        return

    models = sorted(hist_files.model.unique())
    n_models = len(models)

    fig, axes = plt.subplots(2, n_models + 1, figsize=(3 * (n_models + 1), 6))

    for r_idx, (metric_name, metric_fn, cmap) in enumerate([
        ("Rx1day (mm)", lambda pr: rx1day_annual(
            xr.DataArray(pr, dims=["time", "lat", "lon"])).values, "YlOrRd"),
        ("Max CDD (days)", lambda pr: cdd(pr, threshold=1.0), "YlOrBr"),
    ]):
        # Truth
        ds0 = load_dataset(hist_files.iloc[0].path)
        true_vals = metric_fn(ds0.pr_true.values)

        vmax = np.percentile(true_vals, 95)
        ax = axes[r_idx, 0]
        ax.imshow(true_vals, cmap=cmap, vmin=0, vmax=vmax, origin="lower")
        ax.set_title(f"Truth\n{metric_name}", fontsize=9)
        ax.axis("off")

        for m_idx, model in enumerate(models):
            row = hist_files[hist_files.model == model].iloc[0]
            ds = load_dataset(row.path)
            pred_mean = ds.pr_pred.mean(dim="member").values
            pred_vals = metric_fn(pred_mean)

            ax = axes[r_idx, m_idx + 1]
            ax.imshow(pred_vals, cmap=cmap, vmin=0, vmax=vmax, origin="lower")
            ax.set_title(f"{MODEL_SHORT.get(model, model)}\n{metric_name}", fontsize=9)
            ax.axis("off")
            ds.close()
        ds0.close()

    plt.suptitle(f"Rx1day & CDD — {gcm} Historical", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fig2_rx1day_cdd_{gcm}.png"))
    plt.close()
    print(f"Saved fig2_rx1day_cdd_{gcm}.png")


# =============================================================================
# Figure 3: LHD and RALSD error metrics (bar chart)
# =============================================================================
def fig_lhd_ralsd(file_index, gcm=None):
    """Bar chart of LHD and RALSD across models, separated by in/out-of-sample."""
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[
        (file_index.period == "hist") & (file_index.gcm == gcm)
    ]
    if hist_files.empty:
        return

    rows = []
    for _, frow in hist_files.iterrows():
        ds = load_dataset(frow.path)
        true = ds.pr_true.values
        pred = ds.pr_pred.mean(dim="member").values

        lhd_val = log_histogram_distance(pred, true)
        ralsd_val = ralsd(pred, true)

        rows.append({
            "model": frow.model,
            "gcm": frow.gcm,
            "is_oos": frow.is_oos,
            "LHD": lhd_val,
            "RALSD": ralsd_val,
        })
        ds.close()

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, metric in zip(axes, ["LHD", "RALSD"]):
        models = df.model.values
        vals = df[metric].values
        colors = [MODEL_COLORS.get(m, "#999999") for m in models]
        short_names = [MODEL_SHORT.get(m, m) for m in models]

        bars = ax.bar(range(len(models)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(metric)
        ax.set_title(metric)

        if metric == "RALSD":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)

    plt.suptitle(f"Distribution Metrics — {gcm} Historical", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fig3_lhd_ralsd_{gcm}.png"))
    plt.close()
    print(f"Saved fig3_lhd_ralsd_{gcm}.png")


# =============================================================================
# Figure 4: Ensemble dispersion — spread-skill, rank histograms, CRPS
# =============================================================================
def fig_ensemble_dispersion(file_index, gcm=None, max_days=365):
    """
    Multi-panel: (A) spread vs skill scatter, (B) rank histograms,
    (C) CRPS comparison bar chart.
    """
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[
        (file_index.period == "hist") & (file_index.gcm == gcm)
    ]
    if hist_files.empty:
        return

    models = sorted(hist_files.model.unique())
    n_models = len(models)

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, n_models, hspace=0.35, wspace=0.3)

    # Row 1: Spread-skill scatter for each model
    ax_top = fig.add_subplot(gs[0, :])

    crps_values = []
    for m_idx, model in enumerate(models):
        row = hist_files[hist_files.model == model].iloc[0]
        ds = load_dataset(row.path)

        ens = ds.pr_pred.values[:, :max_days]  # (M, T, H, W)
        obs = ds.pr_true.values[:max_days]     # (T, H, W)
        ds.close()

        sp, sk = spread_skill(ens, obs)
        color = MODEL_COLORS.get(model, "#999999")
        ax_top.scatter(sk, sp, alpha=0.3, s=8, color=color,
                       label=MODEL_SHORT.get(model, model))

        # CRPS
        crps_val = crps_empirical(ens[:, :min(max_days, 90)],
                                   obs[:min(max_days, 90)])
        crps_values.append({"model": model, "CRPS": crps_val})

    # Perfect reliability line
    max_val = max(ax_top.get_xlim()[1], ax_top.get_ylim()[1])
    ax_top.plot([0, max_val], [0, max_val], "k--", linewidth=1, alpha=0.6,
                label="Perfect reliability")
    ax_top.set_xlabel("RMSE (mm/day)")
    ax_top.set_ylabel("Ensemble spread (mm/day)")
    ax_top.set_title("(a) Spread-Skill Diagram")
    ax_top.legend(loc="upper left", fontsize=7, ncol=3, framealpha=0.8)

    # Row 2: Rank histograms for each model
    for m_idx, model in enumerate(models):
        row = hist_files[hist_files.model == model].iloc[0]
        ds = load_dataset(row.path)
        ens = ds.pr_pred.values[:, :max_days]
        obs = ds.pr_true.values[:max_days]
        ds.close()

        rh = rank_histogram(ens, obs)

        ax = fig.add_subplot(gs[1, m_idx])
        n_ranks = len(rh)
        ax.bar(range(1, n_ranks + 1), rh / rh.sum(),
               color=MODEL_COLORS.get(model, "#999999"),
               edgecolor="black", linewidth=0.5)
        ax.axhline(1.0 / n_ranks, color="black", linestyle="--",
                   linewidth=0.8, alpha=0.6)
        ax.set_title(MODEL_SHORT.get(model, model), fontsize=9)
        ax.set_xlabel("Rank")
        if m_idx == 0:
            ax.set_ylabel("Frequency")
        ax.set_ylim(0, max(rh / rh.sum()) * 1.3)

    plt.suptitle(f"Ensemble Dispersion — {gcm} Historical", fontsize=14, y=1.01)
    fig.savefig(os.path.join(FIG_DIR, f"fig4_ensemble_dispersion_{gcm}.png"))
    plt.close()
    print(f"Saved fig4_ensemble_dispersion_{gcm}.png")

    # Separate CRPS bar chart
    crps_df = pd.DataFrame(crps_values)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    colors = [MODEL_COLORS.get(m, "#999") for m in crps_df.model]
    short = [MODEL_SHORT.get(m, m) for m in crps_df.model]
    ax2.bar(range(len(crps_df)), crps_df.CRPS, color=colors,
            edgecolor="black", linewidth=0.5)
    ax2.set_xticks(range(len(crps_df)))
    ax2.set_xticklabels(short, rotation=45, ha="right")
    ax2.set_ylabel("CRPS (mm/day)")
    ax2.set_title(f"CRPS — {gcm} Historical (first 90 days)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(FIG_DIR, f"fig4b_crps_{gcm}.png"))
    plt.close()
    print(f"Saved fig4b_crps_{gcm}.png")


# =============================================================================
# Figure 5: Climate change signal by quantile
# =============================================================================
def fig_cc_signal_quantile(file_index, gcm=None):
    """
    Climate change signal at different quantiles.
    For each model, compute quantile(future) - quantile(hist) and compare
    to truth. Following Ward-Leikis & Rampal (2025).
    """
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[(file_index.period == "hist") & (file_index.gcm == gcm)]
    future_files = file_index[(file_index.period == "future") & (file_index.gcm == gcm)]

    if hist_files.empty or future_files.empty:
        print(f"[SKIP] Fig5: need both hist and future for {gcm}")
        return

    quantiles = np.array([0.5, 0.75, 0.9, 0.95, 0.99, 0.995])
    models_with_both = set(hist_files.model) & set(future_files.model)

    if not models_with_both:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    # Truth CC signal
    ds_h0 = load_dataset(hist_files.iloc[0].path)
    ds_f0 = load_dataset(future_files[future_files.model == list(models_with_both)[0]].iloc[0].path)

    true_h = ds_h0.pr_true.values.flatten()
    true_f = ds_f0.pr_true.values.flatten()
    true_h = true_h[true_h > 0]
    true_f = true_f[true_f > 0]

    q_true_h = np.quantile(true_h, quantiles)
    q_true_f = np.quantile(true_f, quantiles)
    cc_true = ((q_true_f - q_true_h) / q_true_h) * 100

    ax.plot(quantiles * 100, cc_true, "ko-", linewidth=2.5, markersize=8,
            label="Truth", zorder=10)

    ds_h0.close()
    ds_f0.close()

    for model in sorted(models_with_both):
        h_row = hist_files[hist_files.model == model].iloc[0]
        f_row = future_files[future_files.model == model].iloc[0]

        ds_h = load_dataset(h_row.path)
        ds_f = load_dataset(f_row.path)

        # Ensemble mean prediction
        pred_h = ds_h.pr_pred.mean(dim="member").values.flatten()
        pred_f = ds_f.pr_pred.mean(dim="member").values.flatten()
        pred_h = pred_h[pred_h > 0]
        pred_f = pred_f[pred_f > 0]

        q_h = np.quantile(pred_h, quantiles)
        q_f = np.quantile(pred_f, quantiles)
        cc_pred = ((q_f - q_h) / (q_h + 1e-10)) * 100

        color = MODEL_COLORS.get(model, "#999999")
        ax.plot(quantiles * 100, cc_pred, "o-", color=color, linewidth=1.5,
                markersize=6, label=MODEL_SHORT.get(model, model))

        ds_h.close()
        ds_f.close()

    ax.set_xlabel("Percentile")
    ax.set_ylabel("Climate Change Signal (%)")
    ax.set_title(f"Climate Change Signal by Quantile — {gcm}")
    ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fig5_cc_signal_quantile_{gcm}.png"))
    plt.close()
    print(f"Saved fig5_cc_signal_quantile_{gcm}.png")


# =============================================================================
# Figure 6: Multi-GCM comparison (in-sample vs out-of-sample)
# =============================================================================
def fig_multi_gcm_metrics(file_index):
    """
    Bar chart of key metrics (RMSE, LHD, RALSD) grouped by GCM,
    with in-sample vs out-of-sample clearly separated.
    """
    hist_files = file_index[file_index.period == "hist"]
    if hist_files.empty:
        return

    rows = []
    for _, frow in hist_files.iterrows():
        ds = load_dataset(frow.path)
        true = ds.pr_true.values
        pred = ds.pr_pred.mean(dim="member").values

        rmse = np.sqrt(np.mean((pred - true) ** 2))
        lhd_val = log_histogram_distance(pred, true)
        ralsd_val = ralsd(pred, true)

        rows.append({
            "model": frow.model,
            "gcm": frow.gcm,
            "is_oos": frow.is_oos,
            "RMSE": rmse,
            "LHD": lhd_val,
            "RALSD": ralsd_val,
        })
        ds.close()

    df = pd.DataFrame(rows)
    gcms = sorted(df.gcm.unique())
    models = sorted(df.model.unique())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = ["RMSE", "LHD", "RALSD"]

    for ax, metric in zip(axes, metrics):
        x = np.arange(len(models))
        width = 0.8 / len(gcms)

        for g_idx, gcm in enumerate(gcms):
            subset = df[df.gcm == gcm]
            vals = []
            for m in models:
                row = subset[subset.model == m]
                vals.append(row[metric].values[0] if len(row) > 0 else np.nan)

            is_oos = gcm != TRAINING_GCM
            hatch = "//" if is_oos else ""
            alpha = 0.7 if is_oos else 1.0

            bars = ax.bar(x + g_idx * width, vals, width,
                          label=f"{gcm}{'*' if is_oos else ''}",
                          alpha=alpha, hatch=hatch, edgecolor="black", linewidth=0.5)

        ax.set_xticks(x + width * (len(gcms) - 1) / 2)
        ax.set_xticklabels([MODEL_SHORT.get(m, m) for m in models],
                           rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(metric)
        ax.set_title(metric)

        if metric == "RALSD":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)

    axes[0].legend(fontsize=7, title="GCM (* = out-of-sample)")
    plt.suptitle("Metric Comparison — In-sample vs Out-of-sample GCMs", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_multi_gcm_metrics.png"))
    plt.close()
    print("Saved fig6_multi_gcm_metrics.png")


# =============================================================================
# Figure 7: Precipitation distribution comparison
# =============================================================================
def fig_precip_distribution(file_index, gcm=None):
    """
    Log-scale precipitation frequency distribution for each model vs truth.
    Shows how well each model captures the full precipitation spectrum.
    """
    if gcm is None:
        gcm = TRAINING_GCM

    hist_files = file_index[
        (file_index.period == "hist") & (file_index.gcm == gcm)
    ]
    if hist_files.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    # Truth distribution
    ds0 = load_dataset(hist_files.iloc[0].path)
    true_flat = ds0.pr_true.values.flatten()
    true_pos = true_flat[true_flat > 0.1]

    bins = np.logspace(np.log10(0.1), np.log10(max(500, true_pos.max())), 80)
    ax.hist(true_pos, bins=bins, density=True, histtype="step",
            linewidth=2.5, color="black", label="Truth")
    ds0.close()

    for _, frow in hist_files.iterrows():
        ds = load_dataset(frow.path)
        pred_flat = ds.pr_pred.mean(dim="member").values.flatten()
        pred_pos = pred_flat[pred_flat > 0.1]

        color = MODEL_COLORS.get(frow.model, "#999")
        ax.hist(pred_pos, bins=bins, density=True, histtype="step",
                linewidth=1.2, color=color,
                label=MODEL_SHORT.get(frow.model, frow.model))
        ds.close()

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Precipitation (mm/day)")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"Precipitation Distribution — {gcm} Historical")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"fig7_precip_distribution_{gcm}.png"))
    plt.close()
    print(f"Saved fig7_precip_distribution_{gcm}.png")


# =============================================================================
# Summary table
# =============================================================================
def generate_summary_table(file_index):
    """Generate a CSV summary of all metrics."""
    rows = []
    for _, frow in file_index.iterrows():
        ds = load_dataset(frow.path)
        true = ds.pr_true.values
        pred_ens = ds.pr_pred.values  # (M, T, H, W)
        pred = pred_ens.mean(axis=0)

        rmse = np.sqrt(np.mean((pred - true) ** 2))
        mae = np.mean(np.abs(pred - true))
        lhd_val = log_histogram_distance(pred, true)
        ralsd_val = ralsd(pred, true)
        spread = pred_ens.std(axis=0).mean()

        # CRPS on subset
        n_crps = min(90, true.shape[0])
        crps_val = crps_empirical(pred_ens[:, :n_crps], true[:n_crps])

        rows.append({
            "model": frow.model,
            "gcm": frow.gcm,
            "period": frow.period,
            "is_oos": frow.is_oos,
            "RMSE": rmse,
            "MAE": mae,
            "LHD": lhd_val,
            "RALSD": ralsd_val,
            "spread": spread,
            "CRPS": crps_val,
        })
        ds.close()

    df = pd.DataFrame(rows)
    csv_path = os.path.join(FIG_DIR, "metrics_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics_summary.csv")
    print(df.to_string(index=False))
    return df


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 60)
    print("ANALYSIS & FIGURE GENERATION")
    print(f"  Input:  {INPUT_DIR}")
    print(f"  Output: {FIG_DIR}")
    print("=" * 60)

    file_index = discover_files(INPUT_DIR)
    print(f"\nFound {len(file_index)} inference files")
    print(file_index[["model", "gcm", "period", "is_oos"]].to_string(index=False))

    if file_index.empty:
        print("No files found. Exiting.")
        return

    gcms = sorted(file_index.gcm.unique())

    # Generate figures for each GCM
    for gcm in gcms:
        print(f"\n{'='*40}")
        print(f"Generating figures for GCM: {gcm}")
        print(f"{'='*40}")

        fig_seasonal_climatology(file_index, gcm=gcm)
        fig_rx1day_cdd(file_index, gcm=gcm)
        fig_lhd_ralsd(file_index, gcm=gcm)
        fig_ensemble_dispersion(file_index, gcm=gcm)
        fig_cc_signal_quantile(file_index, gcm=gcm)
        fig_precip_distribution(file_index, gcm=gcm)

    # Multi-GCM comparison
    if len(gcms) > 1:
        fig_multi_gcm_metrics(file_index)

    # Summary table
    generate_summary_table(file_index)

    print(f"\n{'='*60}")
    print(f"All figures saved to: {FIG_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()