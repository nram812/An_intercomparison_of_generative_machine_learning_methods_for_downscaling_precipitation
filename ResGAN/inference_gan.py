"""
ResGAN Inference Script — Ensemble Predictions
================================================
Generates ensemble predictions for a given period (e.g., 1 year, 10 members).
Analogous to the flow matching inference script in DeltaDDPM/inference/.

Usage:
    python inference_gan.py
"""

import os
import sys
import json
import glob
import re
import numpy as np
import xarray as xr
import pandas as pd
import tensorflow as tf
from tqdm import tqdm
from dask.diagnostics import ProgressBar
import datetime

# Project paths
RESGAN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RESGAN_DIR)

CONFIG_FILE = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM/dm_config.json"
)

from src.process_input_training_data import (
    preprocess_input_data, prepare_static_fields, prepare_training_data,
)
from src.models import unet, res_gan, critic


# =============================================================================
# Utilities
# =============================================================================

def _extract_epoch_number(filepath):
    basename = os.path.basename(filepath)
    match = re.search(r'epoch[_]?(\d+)', basename)
    return int(match.group(1)) if match else -1


def find_best_checkpoint(model_dir, prefix="generator"):
    """Find the latest checkpoint matching prefix."""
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
    """Broadcast (H, W) orography to (batch, H, W, 1)."""
    x = tf.expand_dims(tf.cast(orog_array, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)


def create_output_template(X, y):
    """Build a zeroed output Dataset with correct coords."""
    template = y.isel(time=0).drop_vars("time").copy(deep=True)
    template = template.expand_dims({"time": X.time.size})
    template["time"] = ("time", X.time.to_index())
    template = template * 0.0
    return template


# =============================================================================
# Model Loading
# =============================================================================

def load_gan_models(model_dir, config):
    """Load UNet and Generator from saved checkpoints."""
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

    # Load weights
    unet_ckpt = find_best_checkpoint(model_dir, "unet")
    gen_ckpt = find_best_checkpoint(model_dir, "generator")

    unet_model.load_weights(unet_ckpt)
    generator_model.load_weights(gen_ckpt)

    print(f"[load_gan_models] Loaded UNet from {unet_ckpt}")
    print(f"[load_gan_models] Loaded Generator from {gen_ckpt}")

    return unet_model, generator_model


# =============================================================================
# GAN Sampler
# =============================================================================

def sample_gan(unet_model, generator_model, X_batch, orog_vec, doy_batch,
               batch_size, orog_bool=True):
    """
    Single forward pass through UNet + Generator to produce one stochastic sample.
    Returns: full prediction (UNet + residual) in normalized space.
    """
    if orog_bool:
        unet_args = [X_batch, orog_vec, doy_batch]
    else:
        unet_args = [X_batch, doy_batch]

    unet_pred = unet_model(unet_args, training=False)

    # Generator noise dimensions
    noise_dims = [tuple(generator_model.inputs[i].shape[1:])
                  for i in range(len(generator_model.inputs) - 1)]
    noise_low = tf.random.normal(shape=(batch_size,) + noise_dims[0])
    noise_high = tf.random.normal(shape=(batch_size,) + noise_dims[1])

    # Generator inputs: [noise_low, noise_high, unet_pred] + conditional args
    gan_inputs = [noise_low, noise_high, unet_pred] + unet_args
    residual = generator_model(gan_inputs, training=False)

    return unet_pred + residual


# =============================================================================
# Batched Prediction
# =============================================================================

def predict_parallel_gan(
    unet_model, generator_model, inputs, output_template,
    batch_size, orog_array, config, time_of_year=None,
):
    """
    Run batched GAN inference over a full time series.
    Returns: xr.Dataset with de-normalised predictions.
    """
    output_varname = config["output_varname"]
    orog_bool = config.get("orog_fields", "none") == "orog"

    if time_of_year is None:
        times = output_template.time.to_index()
        time_of_year = times.dayofyear.values.astype("float32")

    T = inputs.shape[0]
    n_full = T // batch_size
    remainder = T - n_full * batch_size
    all_preds = []

    with tqdm(total=n_full + (1 if remainder else 0),
              desc="GAN Inference", unit="batch") as pbar:

        for i in range(n_full):
            sl = slice(i * batch_size, (i + 1) * batch_size)
            batch = tf.cast(inputs[sl], tf.float32)
            doy_batch = tf.cast(time_of_year[sl, None], tf.float32)
            orog_vec = expand_orog(orog_array, batch_size)

            pred = sample_gan(
                unet_model, generator_model, batch, orog_vec, doy_batch,
                batch_size, orog_bool=orog_bool,
            )
            all_preds.append(pred.numpy()[:, :, :, 0])
            pbar.update(1)

        if remainder:
            sl = slice(T - remainder, T)
            batch = tf.cast(inputs[sl], tf.float32)
            doy_batch = tf.cast(time_of_year[sl, None], tf.float32)
            orog_vec = expand_orog(orog_array, remainder)

            pred = sample_gan(
                unet_model, generator_model, batch, orog_vec, doy_batch,
                remainder, orog_bool=orog_bool,
            )
            all_preds.append(pred.numpy()[:, :, :, 0])
            pbar.update(1)

    all_preds = np.concatenate(all_preds, axis=0)

    # De-normalise
    if output_varname == "pr":
        all_preds = np.maximum(np.exp(all_preds) - 1.0, 0.0)
    else:
        output_means = xr.open_dataset(config["means_output"])
        output_stds = xr.open_dataset(config["stds_output"])
        all_preds = (
            all_preds * output_stds[output_varname].values
            + output_means[output_varname].values
        )

    out_ds = output_template.copy(deep=True)
    out_ds[output_varname].values = all_preds
    return out_ds


# =============================================================================
# Data Loading for Inference
# =============================================================================

def preprocess_inference_data_gcm(config, predictor_path, match_index=True):
    """Load predictor data for inference (multi-GCM format)."""
    orog = prepare_static_fields(config)
    X = xr.open_dataset(predictor_path)
    y_template = xr.open_dataset(config["train_y"]).isel(GCM=0).drop("GCM")[['pr']]
    y = create_output_template(X, y_template)
    means = xr.open_dataset(config["mean"])
    stds = xr.open_dataset(config["std"])
    means_output = xr.open_dataset(config["means_output"])
    stds_output = xr.open_dataset(config["stds_output"])

    try:
        y = y.drop_vars(["lat_bnds", "lon_bnds"])
    except:
        pass

    stacked_X, y = prepare_training_data(config, X, y, means, stds, match_index=match_index)

    try:
        stacked_X = stacked_X.transpose("time", "GCM", "lat", "lon", "channel")
    except:
        try:
            stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")
        except:
            stacked_X = stacked_X.transpose("time", "y", "x", "channel")

    return stacked_X, y, orog, config, means_output, stds_output


# =============================================================================
# Main
# =============================================================================

HISTORICAL_PERIOD = slice("1985", "2014")
FUTURE_PERIOD = slice("2070", "2099")


def main():
    # Load config
    with open(CONFIG_FILE) as f:
        config = json.load(f)

    config["model_name"] = "ResidualGAN_IntensityConstraint"
    orog_tag = config.get("orog_fields", "none")
    region = config.get("region", "unknown")
    varname = config["output_varname"]
    config["model_name"] = f'ResidualGAN_{varname}_{region}_orog{orog_tag}_intensity'

    model_dir = f'{config["output_folder"]}/{config["model_name"]}'
    orog_bool = config.get("orog_fields", "none") == "orog"

    n_members = 10
    batch_size = 64
    output_var = config["output_varname"]

    print("=" * 60)
    print("ResGAN Inference — Ensemble Predictions")
    print(f"  Model dir:  {model_dir}")
    print(f"  Members:    {n_members}")
    print(f"  Batch size: {batch_size}")
    print("=" * 60)

    # Load models
    unet_model, generator_model = load_gan_models(model_dir, config)

    # Load data
    stacked_X, y, orog, config, means_output, stds_output = preprocess_inference_data_gcm(
        config, config["train_x"])

    try:
        orog = orog.transpose("y", "x")
    except:
        orog = orog.transpose("lat", "lon")

    try:
        y = y.isel(GCM=0)[[output_var]]
    except:
        y = y[[output_var]]

    output_dir = os.path.join(RESGAN_DIR, "outputs", config["model_name"])
    os.makedirs(output_dir, exist_ok=True)

    # Per-GCM loop
    for gcm in stacked_X.GCM.values:
        print(f"\n{'='*60}")
        print(f"  GCM: {gcm}  |  members: {n_members}")
        print(f"{'='*60}")

        template = create_output_template(stacked_X, y)

        def _run_period(period, n_runs):
            X_period = (
                stacked_X.sel(GCM=gcm)
                .transpose("time", "lat", "lon", "channel")
                .sel(time=period)
                .values
            )
            doy = (
                stacked_X.sel(GCM=gcm)
                .sel(time=period)
                .time.dt.dayofyear.values.astype(np.float32)
            )
            tmpl = template.sel(time=period)
            members = []
            for m in range(n_runs):
                tf.random.set_seed(m * 10000 + 42)
                pred = predict_parallel_gan(
                    unet_model, generator_model,
                    inputs=X_period,
                    output_template=tmpl,
                    batch_size=batch_size,
                    orog_array=orog.values,
                    config=config,
                    time_of_year=doy,
                )
                members.append(pred)
                print(f"    Member {m+1}/{n_runs} complete")
            return xr.concat(members, dim="member")

        # Historical
        output_hist = _run_period(HISTORICAL_PERIOD, n_members)

        # Future
        output_future = _run_period(FUTURE_PERIOD, n_members)

        # Save
        tag = f"ResGAN_{gcm}_hist_ssp370_{output_var}"
        output_hist.sel(time=slice("2013", "2014")).to_netcdf(
            f"{output_dir}/{tag}_ens_test_sample.nc"
        )
        output_hist.to_netcdf(f"{output_dir}/{tag}_ens_hist.nc")
        output_future.to_netcdf(f"{output_dir}/{tag}_ens_future.nc")

        print(f"  Saved outputs to {output_dir}/")

    with open(f"{output_dir}/config_info.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nDone.")


if __name__ == "__main__":
    main()
