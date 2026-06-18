"""
Multi-GCM Climate Projection Inference — ResGAN
==================================================
Runs ResGAN inference across multiple GCMs for historical (1985-2014)
and future (2070-2099) periods with N ensemble members.

Analogous to DeltaDDPM/generate_predictions/inference_multi_gcm.py

Usage:
    python inference_multi_gcm.py [--n_members 5] [--n_steps 1] [--batch_size 64]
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
# Project paths
# =============================================================================
RESGAN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RESGAN_DIR)

SRC_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM"
)
MODEL_BASE = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"models"
)
CONFIG_FILE = os.path.join(SRC_DIR, "dm_config.json")

sys.path.append(SRC_DIR)
from src.process_input_training_data import prepare_static_fields, prepare_training_data

# Local ResGAN imports
from src.models import unet, res_gan

# =============================================================================
# CLI
# =============================================================================
parser = argparse.ArgumentParser(description="ResGAN Multi-GCM inference")
parser.add_argument("--n_members", type=int, default=5)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--output_dir", type=str,
                    default=os.path.join(MODEL_BASE, "gcm_inference_results"))
parser.add_argument("--dev", action="store_true",
                    help="Short dev run: 2 years per period")
args = parser.parse_args()

N_MEMBERS  = args.n_members
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

if args.dev:
    HIST_PERIOD   = slice("2003", "2004")
    FUTURE_PERIOD = slice("2088", "2089")
else:
    HIST_PERIOD   = slice("1985", "2014")
    FUTURE_PERIOD = slice("2070", "2099")

TRAINING_GCM = "ACCESS-CM2"


# =============================================================================
# Utilities
# =============================================================================

def _extract_epoch_number(filepath):
    basename = os.path.basename(filepath)
    match = re.search(r'epoch[_]?(\d+)', basename)
    return int(match.group(1)) if match else -1


def find_best_checkpoint(model_dir, prefix="generator"):
    patterns = [
        os.path.join(model_dir, f"{prefix}_epoch*.weights.h5"),
        os.path.join(model_dir, f"{prefix}_epoch_*.h5"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint for '{prefix}' in {model_dir}")
    candidates.sort(key=_extract_epoch_number)
    best = candidates[-1]
    print(f"  {prefix} -> {os.path.basename(best)} (epoch {_extract_epoch_number(best)})")
    return best


def expand_orog(orog_array, batch_size):
    x = tf.expand_dims(tf.cast(orog_array, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)


# =============================================================================
# Model Loading
# =============================================================================

def load_resgan(model_dir, config):
    """Load UNet + Generator for ResGAN."""
    input_shape       = config["input_shape"]
    output_shape      = config["output_shape"]
    n_filters         = config["n_filters"]
    n_channels        = config["n_input_channels"]
    n_output_channels = config["n_output_channels"]
    output_varname    = config["output_varname"]
    orog_bool         = config.get("orog_fields", "none") == "orog"
    temp_conditioning = (output_varname == "tasmax")

    if output_varname == "pr":
        final_activation_unet = tf.keras.layers.LeakyReLU(0.01)
    else:
        final_activation_unet = "linear"

    unet_model = unet(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation=final_activation_unet,
        orog_predictor=orog_bool,
        temp_conditioning=temp_conditioning,
    )
    generator_model = res_gan(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation="linear",
        orog_predictor=orog_bool,
        temp_conditioning=temp_conditioning,
    )

    unet_model.load_weights(find_best_checkpoint(model_dir, "unet"))
    generator_model.load_weights(find_best_checkpoint(model_dir, "generator"))

    return unet_model, generator_model


# =============================================================================
# GAN Sampler
# =============================================================================

def sample_gan_batch(unet_model, generator_model, X_batch, orog_vec, doy_batch,
                     batch_size, orog_bool=True):
    """Single stochastic forward pass: UNet + Generator residual."""
    if orog_bool:
        unet_args = [X_batch, orog_vec, doy_batch]
    else:
        unet_args = [X_batch, doy_batch]

    unet_pred = unet_model(unet_args, training=False)

    noise_dims = [tuple(generator_model.inputs[i].shape[1:])
                  for i in range(len(generator_model.inputs) - 1)]
    noise_low = tf.random.normal(shape=(batch_size,) + noise_dims[0])
    noise_high = tf.random.normal(shape=(batch_size,) + noise_dims[1])

    gan_inputs = [noise_low, noise_high, unet_pred] + unet_args
    residual = generator_model(gan_inputs, training=False)

    return unet_pred + residual


# =============================================================================
# Data Loading
# =============================================================================

def load_inference_data(config):
    """Load predictor + target data with GCM dimension intact."""
    X = xr.open_dataset(config["train_x"])
    y = xr.open_dataset(config["train_y"])[["pr"]]
    means = xr.open_dataset(config["mean"])
    stds = xr.open_dataset(config["std"])
    orog = prepare_static_fields(config)

    try:
        orog = orog.transpose("y", "x")
    except:
        orog = orog.transpose("lat", "lon")

    return X, y, means, stds, orog


def preprocess_gcm_data(X_gcm, y_gcm, means, stds, orog, config):
    """Normalize and prepare a single GCM's data."""
    var_names = config["var_names"]
    X_norm = (X_gcm[var_names] - means[var_names].mean()) / stds[var_names].mean()
    stacked_X = xr.concat([X_norm[v] for v in var_names], dim="channel")
    stacked_X['channel'] = var_names

    common = stacked_X.time.to_index().intersection(y_gcm.time.to_index())
    stacked_X = stacked_X.sel(time=common)
    y_aligned = y_gcm.sel(time=common)

    stacked_X = stacked_X.isel(lat=slice(0, 21), lon=slice(4, 25)).transpose(
        "time", "lat", "lon", "channel")
    y_aligned = y_aligned.pr.isel(lat=slice(4, None), lon=slice(3, 171))
    orog_crop = orog.isel(lat=slice(4, None), lon=slice(3, 171))

    return stacked_X, y_aligned, orog_crop


# =============================================================================
# Batched Prediction
# =============================================================================

def predict_period(unet_model, generator_model, X_period, orog_vals,
                   batch_size, n_members, orog_bool=True, delta=1.0):
    """Run sampler over a time period, return (n_members, T, H, W) in mm/day."""
    X_vals = X_period.values
    doy_vals = X_period.time.dt.dayofyear.values.astype(np.float32)
    n_time = X_vals.shape[0]

    members = []
    for m in range(n_members):
        tf.random.set_seed(m * 10000 + 42)
        preds = []
        n_full = n_time // batch_size
        remainder = n_time % batch_size

        for b in tqdm(range(n_full), desc=f"  M{m+1} batches", leave=False):
            sl = slice(b * batch_size, (b + 1) * batch_size)
            X_b = tf.cast(X_vals[sl], tf.float32)
            doy_b = tf.cast(doy_vals[sl].reshape(-1, 1), tf.float32)
            orog_b = expand_orog(orog_vals, batch_size)
            pred = sample_gan_batch(unet_model, generator_model,
                                    X_b, orog_b, doy_b, batch_size, orog_bool)
            pr_mm = np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, None)
            preds.append(pr_mm)

        if remainder > 0:
            sl = slice(n_time - remainder, n_time)
            X_b = tf.cast(X_vals[sl], tf.float32)
            doy_b = tf.cast(doy_vals[sl].reshape(-1, 1), tf.float32)
            orog_b = expand_orog(orog_vals, remainder)
            pred = sample_gan_batch(unet_model, generator_model,
                                    X_b, orog_b, doy_b, remainder, orog_bool)
            pr_mm = np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, None)
            preds.append(pr_mm)

        members.append(np.concatenate(preds, axis=0))

    return np.stack(members, axis=0)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("ResGAN MULTI-GCM INFERENCE")
    print(f"  N_MEMBERS = {N_MEMBERS}")
    print(f"  HIST      = {HIST_PERIOD}")
    print(f"  FUTURE    = {FUTURE_PERIOD}")
    print("=" * 60)

    # Find ResGAN model directory
    with open(CONFIG_FILE) as f:
        base_config = json.load(f)

    orog_tag = base_config.get("orog_fields", "none")
    region = base_config.get("region", "unknown")
    varname = base_config["output_varname"]
    model_name = f'ResidualGAN_{varname}_{region}_orog{orog_tag}_intensity'
    model_dir = os.path.join(base_config["output_folder"], model_name)

    # Load model config if available
    config_path = os.path.join(model_dir, "config_info.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            base_config.update(json.load(f))

    orog_bool = base_config.get("orog_fields", "none") == "orog"

    print(f"  Model dir: {model_dir}")

    # Load models
    unet_model, generator_model = load_resgan(model_dir, base_config)

    # Load data
    X_all, y_all, means, stds, orog_raw = load_inference_data(base_config)

    gcm_list = list(X_all.GCM.values)
    print(f"\nAvailable GCMs: {gcm_list}")
    print(f"Training GCM: {TRAINING_GCM}")

    # Loop over GCMs
    for gcm in gcm_list:
        is_oos = (gcm != TRAINING_GCM)
        tag = "oos" if is_oos else "insample"
        print(f"\n  GCM: {gcm} ({tag})")

        X_gcm = X_all.sel(GCM=gcm)
        y_gcm = y_all.sel(GCM=gcm)
        y_gcm['time'] = pd.to_datetime(y_gcm.time.dt.strftime("%Y-%m-%d"))
        X_gcm['time'] = pd.to_datetime(X_gcm.time.dt.strftime("%Y-%m-%d"))

        stacked_X, y_aligned, orog_c = preprocess_gcm_data(
            X_gcm, y_gcm, means, stds, orog_raw, base_config)

        y_true_mm = y_aligned.values * 86400

        for period_name, period_slice in [("hist", HIST_PERIOD), ("future", FUTURE_PERIOD)]:
            out_fname = os.path.join(
                OUTPUT_DIR,
                f"ResGAN_{gcm}_{period_name}_{N_MEMBERS}mem.nc"
            )
            if os.path.exists(out_fname):
                print(f"    {period_name}: exists, skipping")
                continue

            X_period = stacked_X.sel(time=period_slice)
            y_period = y_aligned.sel(time=period_slice)

            if X_period.time.size == 0:
                print(f"    {period_name}: no data for this period")
                continue

            print(f"    {period_name}: {X_period.time.size} days x {N_MEMBERS} members")
            t0 = time.perf_counter()

            members = predict_period(
                unet_model, generator_model,
                X_period, orog_c.values,
                BATCH_SIZE, N_MEMBERS, orog_bool=orog_bool, delta=1.0)

            elapsed = time.perf_counter() - t0
            print(f"    Elapsed: {elapsed:.1f}s")

            y_true_period = y_period.values * 86400

            ds = xr.Dataset(
                {
                    "pr_pred": (["member", "time", "lat", "lon"],
                                members.astype(np.float32)),
                    "pr_true": (["time", "lat", "lon"],
                                y_true_period.astype(np.float32)),
                },
                coords={
                    "member": np.arange(N_MEMBERS),
                    "time": X_period.time.values,
                    "lat": y_period.lat.values if "lat" in y_period.dims else np.arange(members.shape[2]),
                    "lon": y_period.lon.values if "lon" in y_period.dims else np.arange(members.shape[3]),
                },
                attrs={
                    "model": "ResGAN",
                    "gcm": gcm,
                    "period": period_name,
                    "n_members": N_MEMBERS,
                    "solver": "single-pass (GAN)",
                    "is_out_of_sample": str(is_oos),
                    "training_gcm": TRAINING_GCM,
                    "creation_date": datetime.datetime.utcnow().strftime("%Y-%m-%d"),
                },
            )
            ds.to_netcdf(out_fname)
            print(f"    Saved: {out_fname}")

    tf.keras.backend.clear_session()
    print("\n[INFO] All inference complete.")


if __name__ == "__main__":
    main()
