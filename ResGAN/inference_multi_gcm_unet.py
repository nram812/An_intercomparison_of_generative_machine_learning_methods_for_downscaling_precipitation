"""
Multi-GCM Climate Projection Inference — U-Net only (deterministic benchmark)
==============================================================================
Runs the U-Net component of the ResGAN model across multiple GCMs for
historical (1985-2014) and future (2070-2099) periods.

Unlike ResGAN inference this is fully deterministic (no GAN generator noise),
so a single member is produced.  The output matches the ResGAN NetCDF layout
(pr_pred with a member dimension of size 1, plus pr_true) so it integrates
seamlessly with the existing multi_gcm_paper_analysis.py workflow.

Usage:
    python inference_multi_gcm_unet.py [--batch_size 64] [--dev]
"""

import os, sys, json, re, argparse, time, glob, datetime
import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tqdm import tqdm

# ---------------------------------------------------------------------------
RESGAN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RESGAN_DIR)

BASE = ("/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
        "An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/")
SRC_DIR    = os.path.join(BASE, "DeltaDDPM")
MODEL_BASE = os.path.join(BASE, "models")
DEFAULT_OUTPUT_DIR = os.path.join(BASE, "gcm_inference_outputs/UNet")
CONFIG_FILE = os.path.join(SRC_DIR, "dm_config.json")

sys.path.append(SRC_DIR)
from src.process_input_training_data import prepare_static_fields
from src.models import unet

# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="U-Net deterministic Multi-GCM inference")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
parser.add_argument("--dev", action="store_true")
args = parser.parse_args()

BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

HIST_PERIOD   = slice("2003", "2004") if args.dev else slice("1985", "2014")
FUTURE_PERIOD = slice("2088", "2089") if args.dev else slice("2070", "2099")
TRAINING_GCM  = "ACCESS-CM2"

# ---------------------------------------------------------------------------

def _epoch_num(p):
    m = re.search(r'epoch[_]?(\d+)', os.path.basename(p))
    return int(m.group(1)) if m else -1

def find_best_checkpoint(model_dir, prefix="unet"):
    cands = glob.glob(os.path.join(model_dir, f"{prefix}_epoch*.weights.h5"))
    cands += glob.glob(os.path.join(model_dir, f"{prefix}_epoch_*.h5"))
    if not cands:
        raise FileNotFoundError(f"No '{prefix}' checkpoint in {model_dir}")
    cands.sort(key=_epoch_num)
    best = cands[-1]
    print(f"  {prefix} -> {os.path.basename(best)} (epoch {_epoch_num(best)})")
    return best

def expand_orog(orog_array, batch_size):
    x = tf.expand_dims(tf.cast(orog_array, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)

def load_unet_model(model_dir, config):
    orog_bool = config.get("orog_fields", "none") == "orog"
    final_act = tf.keras.layers.LeakyReLU(0.01) if config["output_varname"] == "pr" else "linear"
    model = unet(
        config["input_shape"], config["output_shape"],
        config["n_filters"][:], config["n_input_channels"], config["n_output_channels"],
        final_activation=final_act,
        orog_predictor=orog_bool,
        temp_conditioning=(config["output_varname"] == "tasmax"),
    )
    model.load_weights(find_best_checkpoint(model_dir, "unet"))
    return model

def load_inference_data(config):
    X     = xr.open_dataset(config["train_x"])
    y     = xr.open_dataset(config["train_y"])[["pr"]]
    means = xr.open_dataset(config["mean"])
    stds  = xr.open_dataset(config["std"])
    orog  = prepare_static_fields(config)
    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")
    return X, y, means, stds, orog

def preprocess_gcm_data(X_gcm, y_gcm, means, stds, orog, config):
    var_names = config["var_names"]
    X_norm    = (X_gcm[var_names] - means[var_names].mean()) / stds[var_names].mean()
    stacked_X = xr.concat([X_norm[v] for v in var_names], dim="channel")
    stacked_X['channel'] = var_names
    common    = stacked_X.time.to_index().intersection(y_gcm.time.to_index())
    stacked_X = stacked_X.sel(time=common)
    y_aligned = y_gcm.sel(time=common)
    stacked_X = stacked_X.isel(lat=slice(0, 21), lon=slice(4, 25)).transpose(
        "time", "lat", "lon", "channel")
    y_aligned = y_aligned.pr.isel(lat=slice(4, None), lon=slice(3, 171))
    orog_crop = orog.isel(lat=slice(4, None), lon=slice(3, 171))
    return stacked_X, y_aligned, orog_crop

def predict_unet(model, X_period, orog_vals, batch_size, orog_bool=True, delta=1.0):
    """Deterministic forward pass; returns (1, T, H, W) in mm/day."""
    X_vals    = X_period.values
    doy_vals  = X_period.time.dt.dayofyear.values.astype(np.float32)
    n_time    = X_vals.shape[0]
    n_full    = n_time // batch_size
    remainder = n_time % batch_size
    preds     = []

    def _run(sl, bs):
        X_b    = tf.cast(X_vals[sl], tf.float32)
        doy_b  = tf.cast(doy_vals[sl].reshape(-1, 1), tf.float32)
        orog_b = expand_orog(orog_vals, bs)
        args   = [X_b, orog_b, doy_b] if orog_bool else [X_b, doy_b]
        out    = model(args, training=False)
        return np.clip(np.exp(out.numpy()[:, :, :, 0]) - delta, 0.0, None)

    for b in tqdm(range(n_full), desc="  U-Net", leave=False):
        preds.append(_run(slice(b * batch_size, (b + 1) * batch_size), batch_size))
    if remainder > 0:
        preds.append(_run(slice(n_time - remainder, n_time), remainder))

    full = np.concatenate(preds, axis=0)
    return full[np.newaxis, ...]  # (1, T, H, W)

# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("U-NET MULTI-GCM INFERENCE  (deterministic benchmark)")
    print(f"  HIST={HIST_PERIOD}  FUTURE={FUTURE_PERIOD}")
    print("=" * 60)

    with open(CONFIG_FILE) as f:
        cfg = json.load(f)

    model_name = f'ResidualGAN_{cfg["output_varname"]}_{cfg.get("region","unknown")}_orog{cfg.get("orog_fields","none")}_intensity'
    model_dir  = os.path.join(cfg["output_folder"], model_name)

    cfg_path = os.path.join(model_dir, "config_info.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg.update(json.load(f))

    orog_bool  = cfg.get("orog_fields", "none") == "orog"
    print(f"  Model dir: {model_dir}")

    model = load_unet_model(model_dir, cfg)
    X_all, y_all, means, stds, orog_raw = load_inference_data(cfg)

    gcm_list = list(X_all.GCM.values)
    print(f"  GCMs: {gcm_list}")

    for gcm in gcm_list:
        print(f"\n  GCM: {gcm} ({'oos' if gcm != TRAINING_GCM else 'insample'})")
        X_gcm = X_all.sel(GCM=gcm)
        y_gcm = y_all.sel(GCM=gcm)
        y_gcm['time'] = pd.to_datetime(y_gcm.time.dt.strftime("%Y-%m-%d"))
        X_gcm['time'] = pd.to_datetime(X_gcm.time.dt.strftime("%Y-%m-%d"))

        stacked_X, y_aligned, orog_c = preprocess_gcm_data(
            X_gcm, y_gcm, means, stds, orog_raw, cfg)

        for period_name, period_slice in [("hist", HIST_PERIOD), ("future", FUTURE_PERIOD)]:
            out_fname = os.path.join(OUTPUT_DIR, f"UNet_{gcm}_{period_name}_1mem.nc")
            if os.path.exists(out_fname):
                print(f"    {period_name}: exists, skipping")
                continue

            X_period = stacked_X.sel(time=period_slice)
            y_period = y_aligned.sel(time=period_slice)
            if X_period.time.size == 0:
                print(f"    {period_name}: no data")
                continue

            print(f"    {period_name}: {X_period.time.size} days")
            t0 = time.perf_counter()
            members = predict_unet(model, X_period, orog_c.values,
                                   BATCH_SIZE, orog_bool=orog_bool, delta=1.0)
            print(f"    Elapsed: {time.perf_counter()-t0:.1f}s")

            ds = xr.Dataset(
                {
                    "pr_pred": (["member", "time", "lat", "lon"], members.astype(np.float32)),
                    "pr_true": (["time", "lat", "lon"], (y_period.values * 86400).astype(np.float32)),
                },
                coords={
                    "member": np.array([0]),
                    "time":   X_period.time.values,
                    "lat":    y_period.lat.values if "lat" in y_period.dims else np.arange(members.shape[2]),
                    "lon":    y_period.lon.values if "lon" in y_period.dims else np.arange(members.shape[3]),
                },
                attrs={
                    "model":            "UNet",
                    "gcm":              gcm,
                    "period":           period_name,
                    "n_members":        1,
                    "solver":           "deterministic (U-Net only, no GAN generator)",
                    "is_out_of_sample": str(gcm != TRAINING_GCM),
                    "training_gcm":     TRAINING_GCM,
                    "creation_date":    datetime.datetime.utcnow().strftime("%Y-%m-%d"),
                },
            )
            ds.to_netcdf(out_fname)
            print(f"    Saved: {out_fname}")

    tf.keras.backend.clear_session()
    print("\n[INFO] U-Net inference complete.")


if __name__ == "__main__":
    main()
