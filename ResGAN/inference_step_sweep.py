"""
ResGAN Ensemble Calibration Inference (Step-Sweep Equivalent)
=============================================================
Generates N ensemble members over a validation subset for ensemble
calibration assessment.  Since ResGAN uses a single-pass generator
(no iterative steps), this script is treated as "1 step" so its
output files slot directly into the shared step_sweep_results
directory alongside DeltaDDPM / Flow-Matching results.

Output filename:
    step_sweep_ResGAN_steps001_single_pass.nc

Saved variables mirror the DeltaDDPM convention:
    pr       (member, time, lat, lon)  – de-normalised predictions [mm/day]
    pr_true  (time, lat, lon)          – observed precipitation     [mm/day]

Usage:
    python inference_step_sweep.py [--n_days 365] [--n_members 10] [--batch_size 64]
    python inference_step_sweep.py --dev   # quick 30-day / 2-member smoke test
"""

import os
import sys
import json
import re
import argparse
import time
import glob
import datetime

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tqdm import tqdm

# =============================================================================
# Paths
# =============================================================================
RESGAN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RESGAN_DIR)

BASE = (
    "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    "An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation"
)
DELTADDPM_DIR  = os.path.join(BASE, "DeltaDDPM")
CONFIG_FILE    = os.path.join(DELTADDPM_DIR, "dm_config.json")
MODEL_DIR      = os.path.join(BASE, "models", "ResidualGAN_pr_NZ_orogorog_intensity")
STEP_SWEEP_DIR = os.path.join(DELTADDPM_DIR, "generate_predictions", "step_sweep_results")

# DeltaDDPM src for data-loading utilities
sys.path.append(DELTADDPM_DIR)
from src.process_input_training_data import prepare_static_fields, prepare_training_data

# ResGAN model definitions
from src.models import unet, res_gan

# =============================================================================
# CLI
# =============================================================================
parser = argparse.ArgumentParser(description="ResGAN step-sweep (ensemble calibration)")
parser.add_argument("--n_days",     type=int, default=365,
                    help="Validation days to use (default: 365)")
parser.add_argument("--n_members",  type=int, default=10,
                    help="Ensemble members (default: 10)")
parser.add_argument("--batch_size", type=int, default=64,
                    help="Inference batch size (default: 64)")
parser.add_argument("--output_dir", type=str, default=STEP_SWEEP_DIR,
                    help="Output directory (default: shared step_sweep_results)")
parser.add_argument("--dev", action="store_true",
                    help="Quick dev run: 30 days, 2 members")
args = parser.parse_args()

N_DAYS     = 30 if args.dev else args.n_days
N_MEMBERS  = 2  if args.dev else args.n_members
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAINING_GCM = "ACCESS-CM2"

# =============================================================================
# Checkpoint utilities
# =============================================================================

def _epoch(path):
    m = re.search(r"epoch[_]?(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def best_ckpt(d, prefix):
    cands = (glob.glob(os.path.join(d, f"{prefix}_epoch*.weights.h5")) +
             glob.glob(os.path.join(d, f"{prefix}_epoch_*.h5")))
    if not cands:
        raise FileNotFoundError(f"No checkpoint for '{prefix}' in {d}")
    cands.sort(key=_epoch)
    print(f"  {prefix}: {os.path.basename(cands[-1])}  (epoch {_epoch(cands[-1])})")
    return cands[-1]


# =============================================================================
# Model loading
# =============================================================================

def load_resgan(config):
    """Build UNet + Generator and load latest checkpoints."""
    input_shape  = config["input_shape"]
    output_shape = config["output_shape"]
    n_filters    = config["n_filters"]
    n_channels   = config["n_input_channels"]
    n_out        = config["n_output_channels"]
    orog_bool    = config.get("orog_fields", "none") == "orog"
    is_pr        = config["output_varname"] == "pr"
    temp_cond    = config["output_varname"] == "tasmax"

    final_act = tf.keras.layers.LeakyReLU(0.01) if is_pr else "linear"

    unet_m = unet(
        input_shape, output_shape, n_filters[:], n_channels, n_out,
        final_activation=final_act,
        orog_predictor=orog_bool,
        temp_conditioning=temp_cond,
    )
    gen_m = res_gan(
        input_shape, output_shape, n_filters[:], n_channels, n_out,
        final_activation="linear",
        orog_predictor=orog_bool,
        temp_conditioning=temp_cond,
    )

    unet_m.load_weights(best_ckpt(MODEL_DIR, "unet"))
    gen_m.load_weights(best_ckpt(MODEL_DIR, "generator"))
    return unet_m, gen_m


# =============================================================================
# Data loading
# =============================================================================

def load_eval_data(config):
    """
    Load training GCM data for evaluation.
    Uses direct file loading (avoids preprocess_input_data which deletes nc files).
    """
    import cftime

    X_ds = xr.open_dataset(config["train_x"]).sel(GCM=TRAINING_GCM)
    y_ds = xr.open_dataset(config["train_y"], decode_times=False)[["pr"]].sel(GCM=TRAINING_GCM)

    # Decode 365-day calendar
    tunits = y_ds.time.attrs.get("units", "")
    tcal   = y_ds.time.attrs.get("calendar", "365_day")
    if tunits:
        cf_dates = cftime.num2date(y_ds.time.values, tunits, tcal)
        y_ds["time"] = pd.to_datetime([str(d)[:10] for d in cf_dates])
    X_ds["time"] = pd.to_datetime(X_ds.time.dt.strftime("%Y-%m-%d"))

    orog  = prepare_static_fields(config)
    means = xr.open_dataset(config["mean"])
    stds  = xr.open_dataset(config["std"])

    stacked_X, y_aligned = prepare_training_data(config, X_ds, y_ds, means, stds)

    # Crop to model spatial grid (21×21 coarse, 168×168 fine)
    stacked_X = (stacked_X
                 .isel(lat=slice(0, 21), lon=slice(4, 25))
                 .transpose("time", "lat", "lon", "channel"))
    y_pr = y_aligned["pr"].isel(lat=slice(4, None), lon=slice(3, 171))
    orog = orog.isel(lat=slice(4, None), lon=slice(3, 171))

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    stacked_X = stacked_X.load()
    y_pr = y_pr.load()
    return stacked_X, y_pr, orog


def select_validation_subset(stacked_X, y_pr, n_days):
    """Take the last n_days from the available time axis."""
    total = stacked_X.time.size
    start = max(0, total - n_days)
    return (stacked_X.isel(time=slice(start, None)),
            y_pr.isel(time=slice(start, None)))


# =============================================================================
# Inference
# =============================================================================

def expand_orog(orog_arr, bs):
    x = tf.expand_dims(tf.cast(orog_arr, tf.float32), 0)
    x = tf.repeat(x, bs, axis=0)
    return tf.expand_dims(x, -1)


def gan_pass(unet_m, gen_m, X_b, orog_b, doy_b, bs, orog_bool):
    """Single stochastic forward pass: UNet deterministic + GAN residual."""
    unet_args = [X_b, orog_b, doy_b] if orog_bool else [X_b, doy_b]
    unet_pred = unet_m(unet_args, training=False)

    nd = [tuple(gen_m.inputs[i].shape[1:]) for i in range(len(gen_m.inputs) - 1)]
    n_lo = tf.random.normal((bs,) + nd[0])
    n_hi = tf.random.normal((bs,) + nd[1])

    residual = gen_m([n_lo, n_hi, unet_pred] + unet_args, training=False)
    return unet_pred + residual


def run_ensemble(unet_m, gen_m, X_sub, orog_vals, bs, n_members, orog_bool, delta):
    """
    Run batched inference for all members.
    Returns np.ndarray of shape (n_members, T, H, W) in mm/day.
    """
    X_vals   = X_sub.values
    doy_vals = X_sub.time.dt.dayofyear.values.astype(np.float32)
    T        = X_vals.shape[0]
    n_full   = T // bs
    remainder = T % bs

    members = []
    for m in range(n_members):
        tf.random.set_seed(m * 10000 + 42)
        preds = []

        for b in tqdm(range(n_full), desc=f"  Member {m+1}/{n_members}", leave=False):
            sl = slice(b * bs, (b + 1) * bs)
            p = gan_pass(unet_m, gen_m,
                         tf.cast(X_vals[sl], tf.float32),
                         expand_orog(orog_vals, bs),
                         tf.cast(doy_vals[sl, None], tf.float32),
                         bs, orog_bool)
            preds.append(np.clip(np.exp(p.numpy()[:, :, :, 0]) - delta, 0.0, None))

        if remainder:
            sl = slice(T - remainder, T)
            p = gan_pass(unet_m, gen_m,
                         tf.cast(X_vals[sl], tf.float32),
                         expand_orog(orog_vals, remainder),
                         tf.cast(doy_vals[sl, None], tf.float32),
                         remainder, orog_bool)
            preds.append(np.clip(np.exp(p.numpy()[:, :, :, 0]) - delta, 0.0, None))

        members.append(np.concatenate(preds, axis=0))
        print(f"    Member {m+1}/{n_members} done")

    return np.stack(members, axis=0)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("ResGAN  —  Ensemble Calibration (step-sweep equivalent)")
    print(f"  N_DAYS    = {N_DAYS}")
    print(f"  N_MEMBERS = {N_MEMBERS}")
    print(f"  BATCH     = {BATCH_SIZE}")
    print(f"  OUTPUT    = {OUTPUT_DIR}")
    print("=" * 60)

    with open(CONFIG_FILE) as f:
        config = json.load(f)
    config["model_name"] = "ResidualGAN_pr_NZ_orogorog_intensity"

    # Merge ResGAN model config (provides correct mean/std/etc. paths)
    resgan_config_path = os.path.join(MODEL_DIR, "config_info.json")
    if os.path.exists(resgan_config_path):
        with open(resgan_config_path) as f:
            config.update(json.load(f))

    orog_bool = config.get("orog_fields", "none") == "orog"
    delta     = float(config.get("delta", 1.0))
    conv      = float(config.get("conversion_factor", 86400))

    # ------------------------------------------------------------------
    print("\n[1/3] Loading ResGAN models...")
    unet_m, gen_m = load_resgan(config)

    # ------------------------------------------------------------------
    print("\n[2/3] Loading evaluation data...")
    stacked_X, y_pr, orog = load_eval_data(config)
    X_sub, y_sub = select_validation_subset(stacked_X, y_pr, N_DAYS)

    n_days = X_sub.time.size
    print(f"  Subset: {n_days} days  "
          f"({str(X_sub.time.values[0])[:10]} → {str(X_sub.time.values[-1])[:10]})")

    # Ground truth in mm/day (target stored as kg/m²/s)
    y_true_mm = y_sub.values * conv

    # ------------------------------------------------------------------
    print(f"\n[3/3] Generating {N_MEMBERS} ensemble members...")
    t0 = time.perf_counter()
    members = run_ensemble(unet_m, gen_m, X_sub, orog.values,
                           BATCH_SIZE, N_MEMBERS, orog_bool, delta)
    elapsed = time.perf_counter() - t0

    ens_mean = members.mean(axis=0)
    rmse     = float(np.sqrt(np.mean((ens_mean - y_true_mm) ** 2)))
    mae      = float(np.mean(np.abs(ens_mean - y_true_mm)))
    spread   = float(members.std(axis=0).mean())
    p99bias  = float(np.percentile(ens_mean, 99) - np.percentile(y_true_mm, 99))
    print(f"  RMSE={rmse:.3f}  spread={spread:.3f}  "
          f"p99_bias={p99bias:.3f}  elapsed={elapsed:.1f}s")

    # ------------------------------------------------------------------
    # Save – name follows DeltaDDPM step_sweep convention
    # GAN is single-pass (no iterative steps) → represented as "001"
    fname = os.path.join(OUTPUT_DIR, "step_sweep_ResGAN_steps001_single_pass.nc")
    ds = xr.Dataset(
        {
            "pr":      (["member", "time", "lat", "lon"],
                        members.astype(np.float32)),
            "pr_true": (["time", "lat", "lon"],
                        y_true_mm.astype(np.float32)),
        },
        coords={
            "member": np.arange(N_MEMBERS),
            "time":   y_sub.time.values,
        },
        attrs={
            "model":               "ResGAN",
            "solver":              "single_pass",
            "num_sampling_steps":  1,
            "n_members":           N_MEMBERS,
            "training_gcm":        TRAINING_GCM,
            "description": (
                f"ResGAN single-pass: {N_MEMBERS} members, {n_days} days. "
                f"Equivalent to step-sweep entry for ensemble calibration."
            ),
            "creation_date": datetime.datetime.utcnow().strftime("%Y-%m-%d"),
        },
    )
    ds.to_netcdf(fname)
    print(f"\nSaved: {fname}")

    # Append/update shared summary CSV
    summary_path = os.path.join(OUTPUT_DIR, "step_sweep_summary.csv")
    row_df = pd.DataFrame([{
        "model":      "ResGAN",
        "solver":     "single_pass",
        "n_steps":    1,
        "rmse":       rmse,
        "mae":        mae,
        "ens_spread": spread,
        "p99_bias":   p99bias,
    }])
    if os.path.exists(summary_path):
        prev = pd.read_csv(summary_path)
        prev = prev[~((prev["model"] == "ResGAN") & (prev["solver"] == "single_pass"))]
        row_df = pd.concat([prev, row_df], ignore_index=True)
    row_df.to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}")

    tf.keras.backend.clear_session()
    print("\n[INFO] Done.")


if __name__ == "__main__":
    main()
