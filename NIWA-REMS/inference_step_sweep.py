"""
NIWA-REMS Step Sweep Evaluation (Perfect-Framework)
=====================================================
Single-pass GAN — no steps to sweep. Output named steps001 to match convention.
Crops 172x179 -> 168x168 to match other step_sweep files.

Output: step_sweep_NIWA-REMS_steps001_single_pass.nc
"""

import os
import sys
import json
import argparse
import time
import datetime

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tqdm import tqdm

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
INTERCOMP   = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

MODEL_DIR   = os.path.join(SCRIPT_DIR, "model_weights")
NORM_DIR    = os.path.join(INTERCOMP, "normalization")

DATA_DIR       = "/esi/project/niwa03712/group_shared/Emulator_training_data"
PREDICTOR_PATH = os.path.join(DATA_DIR, "predictor_fields_hist_ssp370_merged_updated.nc")
TARGET_PATH    = os.path.join(DATA_DIR, "target_fields_hist_ssp370_concat.nc")
INVARIANT_PATH = os.path.join(DATA_DIR, "ERA5_eval_ccam_12km.198110_NZ_Invariant.nc")

NORM_MEANS_PATH = os.path.join(NORM_DIR, "all_gcm_spatial_means.nc")
NORM_STDS_PATH  = os.path.join(NORM_DIR, "all_gcm_spatial_stds.nc")

DEFAULT_OUTPUT = os.path.join(
    INTERCOMP, "DeltaDDPM", "generate_predictions", "step_sweep_results")

TRAINING_GCM = "ACCESS-CM2"
LAT_CROP = slice(4, 172)
LON_CROP = slice(3, 171)

parser = argparse.ArgumentParser()
parser.add_argument("--n_members",   type=int, default=10)
parser.add_argument("--batch_size",  type=int, default=64)
parser.add_argument("--output_dir",  type=str, default=DEFAULT_OUTPUT)
parser.add_argument("--test_period", type=str, default="2097-2097",
                    help="Year range for initial data window (YYYY-YYYY)")
parser.add_argument("--n_days",      type=int, default=365,
                    help="Last N days to use for evaluation (matches ResGAN/DeltaDDPM convention)")
parser.add_argument("--dev", action="store_true")
args = parser.parse_args()

N_MEMBERS  = args.n_members
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

tp = args.test_period.split("-")
TEST_PERIOD = slice(tp[0], tp[1])
N_DAYS = 30 if args.dev else args.n_days
if args.dev:
    TEST_PERIOD = slice("2097", "2097")


def _ymd(t):
    """Return (year, month, day) from cftime or numpy datetime64."""
    try:
        return (int(t.year), int(t.month), int(t.day))
    except AttributeError:
        ts = pd.Timestamp(t)
        return (ts.year, ts.month, ts.day)


def _year(t):
    """Return year from cftime or numpy datetime64."""
    try:
        return int(t.year)
    except AttributeError:
        return pd.Timestamp(t).year


def year_slice(ds, period):
    """Year-based time selection compatible with cftime and numpy datetime64."""
    y0 = int(period.start)
    y1 = int(period.stop)
    years = np.array([_year(t) for t in ds.time.values])
    mask  = (years >= y0) & (years <= y1)
    return ds.isel(time=np.where(mask)[0])


def common_time_indices(ds1, ds2):
    """Find common (year, month, day) steps. Returns (idx1, idx2) integer arrays.
    Works when ds1 and ds2 have different time types (cftime vs datetime64).
    """
    map1 = {_ymd(t): i for i, t in enumerate(ds1.time.values)}
    map2 = {_ymd(t): i for i, t in enumerate(ds2.time.values)}
    keys = sorted(set(map1.keys()) & set(map2.keys()))
    if not keys:
        return np.array([], dtype=int), np.array([], dtype=int)
    idx1 = np.array([map1[k] for k in keys])
    idx2 = np.array([map2[k] for k in keys])
    return idx1, idx2


def load_niwa_rems_model():
    from src.layers import BicubicUpSampling2D, SymmetricPadding2D, FourierLayer, ComplexLinear
    custom_objects = {
        "BicubicUpSampling2D": BicubicUpSampling2D,
        "SymmetricPadding2D":  SymmetricPadding2D,
        "FourierLayer":        FourierLayer,
        "ComplexLinear":       ComplexLinear,
        "LeakyReLU":           tf.keras.layers.LeakyReLU,
    }
    gen_path  = os.path.join(MODEL_DIR, "generator_final.h5")
    unet_path = os.path.join(MODEL_DIR, "unet_final.h5")
    print(f"  Loading generator: {gen_path}")
    generator  = tf.keras.models.load_model(gen_path,  custom_objects=custom_objects)
    print(f"  Loading UNet:      {unet_path}")
    unet_model = tf.keras.models.load_model(unet_path, custom_objects=custom_objects)
    return generator, unet_model


def expand_orog(orog_array, batch_size):
    x = tf.expand_dims(tf.cast(orog_array, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)


def predict_single_pass(generator, unet, data_batch, orog, batch_size):
    """Single stochastic forward pass: UNet deterministic + GAN residual.

    NOTE: No @tf.function here — noise is generated in eager mode so that
    tf.random.set_seed() in the outer member loop correctly seeds each member
    independently (matches the ResGAN inference convention).
    """
    rain     = unet([data_batch, orog], training=False)
    # Generate fresh noise in eager mode — shape inferred from saved model inputs
    latent1  = tf.random.normal(shape=(batch_size,) + tuple(generator.inputs[0].shape[1:]))
    latent2  = tf.random.normal(shape=(batch_size,) + tuple(generator.inputs[1].shape[1:]))
    residual = generator([latent1, latent2, data_batch, orog, rain], training=False)
    residual = tf.clip_by_value(residual, -10, 5)
    return rain + residual


def load_config():
    with open(os.path.join(MODEL_DIR, "config_info.json")) as f:
        return json.load(f)


def load_normalization_stats(var_names):
    means_ds = xr.open_dataset(NORM_MEANS_PATH)
    stds_ds  = xr.open_dataset(NORM_STDS_PATH)
    norm_means, norm_stds = {}, {}
    for v in var_names:
        norm_means[v] = float(means_ds[v].mean(["lat", "lon"]).values)
        norm_stds[v]  = float(stds_ds[v].mean(["lat", "lon"]).values)
    means_ds.close(); stds_ds.close()
    return norm_means, norm_stds


def load_orography():
    ds_inv = xr.open_dataset(INVARIANT_PATH)
    orog   = ds_inv["orog"].squeeze().values.astype(np.float32)
    ds_inv.close()
    return (orog - orog.min()) / (orog.max() - orog.min())


def select_test_subset(X_test, y_test, n_days):
    """Take the last n_days from the aligned test data.

    Matches the ResGAN / DeltaDDPM convention so that all models evaluate
    on the same tail period of the test window.
    """
    total = X_test.time.size
    start = max(0, total - n_days)
    return (X_test.isel(time=slice(start, None)),
            y_test.isel(time=slice(start, None)))


def normalize_predictors(X_period, var_names, norm_means, norm_stds):
    arrays = []
    for v in var_names:
        da = X_period[v].values.astype(np.float32)
        arrays.append((da - norm_means[v]) / (norm_stds[v] + 1e-8))
    return np.stack(arrays, axis=-1)


def predict_period(generator, unet, X_vals, orog_vals, batch_size, n_members, delta=1.0):
    n_time  = X_vals.shape[0]
    members = []
    for m in range(n_members):
        tf.random.set_seed(m * 10000 + 42)
        preds     = []
        n_full    = n_time // batch_size
        remainder = n_time  % batch_size
        for b in tqdm(range(n_full), desc=f"  M{m+1}", leave=False):
            sl     = slice(b * batch_size, (b + 1) * batch_size)
            X_b    = tf.cast(X_vals[sl], tf.float32)
            orog_b = expand_orog(orog_vals, batch_size)
            pred   = predict_single_pass(generator, unet, X_b, orog_b, batch_size)
            preds.append(np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, 1500.0))
        if remainder > 0:
            X_b    = tf.cast(X_vals[-remainder:], tf.float32)
            orog_b = expand_orog(orog_vals, remainder)
            pred   = predict_single_pass(generator, unet, X_b, orog_b, remainder)
            preds.append(np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, 1500.0))
        members.append(np.concatenate(preds, axis=0))
        print(f"    Member {m+1}/{n_members} done")
    return np.stack(members, axis=0)


def main():
    print("=" * 60)
    print("NIWA-REMS STEP SWEEP (Perfect-Framework)")
    print(f"  GCM={TRAINING_GCM}  TEST={TEST_PERIOD}  N_DAYS={N_DAYS}  N_MEMBERS={N_MEMBERS}")
    print(f"  OUTPUT={OUTPUT_DIR}")
    print("=" * 60)

    out_fname = os.path.join(OUTPUT_DIR, "step_sweep_NIWA-REMS_steps001_single_pass.nc")
    if os.path.exists(out_fname):
        print(f"[INFO] Exists: {out_fname}")
        return

    config      = load_config()
    delta       = config.get("delta", 1)
    var_names   = config["var_names"]
    conv_factor = config.get("conversion_factor", 86400)

    generator, unet_model = load_niwa_rems_model()
    norm_means, norm_stds = load_normalization_stats(var_names)
    orog_vals = load_orography()

    X_all = xr.open_dataset(PREDICTOR_PATH)
    y_all = xr.open_dataset(TARGET_PATH)[["pr"]]

    X_gcm = X_all.sel(GCM=TRAINING_GCM)
    y_gcm = y_all.sel(GCM=TRAINING_GCM)

    X_test = year_slice(X_gcm, TEST_PERIOD)
    y_test = year_slice(y_gcm, TEST_PERIOD)

    idx_X, idx_y = common_time_indices(X_test, y_test)
    X_test = X_test.isel(time=idx_X)
    y_test = y_test.isel(time=idx_y)

    # Select last N_DAYS — matches ResGAN / DeltaDDPM step-sweep convention
    X_test, y_test = select_test_subset(X_test, y_test, N_DAYS)
    out_times = y_test.time.values
    print(f"  Test subset: {X_test.time.size} days  "
          f"({str(out_times[0])[:10]} → {str(out_times[-1])[:10]})")

    X_norm = normalize_predictors(X_test, var_names, norm_means, norm_stds)

    t0 = time.perf_counter()
    members_full = predict_period(
        generator, unet_model, X_norm, orog_vals,
        BATCH_SIZE, N_MEMBERS, delta=delta)
    elapsed = time.perf_counter() - t0
    print(f"  Elapsed: {elapsed:.1f}s")

    members   = members_full[:, :, LAT_CROP, LON_CROP]
    y_true_mm = y_test["pr"].values[:, LAT_CROP, LON_CROP] * conv_factor

    out_lat = y_all.lat.values[LAT_CROP]
    out_lon = y_all.lon.values[LON_CROP]

    # Step sweep uses 'pr' (not 'pr_pred') — matches other step_sweep files
    ds = xr.Dataset(
        {
            "pr":      (["member", "time", "lat", "lon"], members.astype(np.float32)),
            "pr_true": (["time",   "lat",  "lon"],        y_true_mm.astype(np.float32)),
        },
        coords={
            "member": np.arange(N_MEMBERS),
            "time":   out_times,
            "lat":    out_lat,
            "lon":    out_lon,
        },
        attrs={
            "model":         "NIWA-REMS",
            "model_version": "v110425_pr",
            "gcm":           TRAINING_GCM,
            "period":        f"{str(out_times[0])[:10]} to {str(out_times[-1])[:10]}",
            "n_days":        N_DAYS,
            "n_members":     N_MEMBERS,
            "solver":        "single-pass (GAN)",
            "n_steps":       1,
            "creation_date": datetime.datetime.utcnow().strftime("%Y-%m-%d"),
            "grid":          "168x168 (cropped from native 172x179)",
        },
    )
    ds.to_netcdf(out_fname)
    print(f"  Saved: {out_fname}")

    X_all.close()
    y_all.close()
    tf.keras.backend.clear_session()
    print("\n[INFO] Step sweep complete.")


if __name__ == "__main__":
    main()
