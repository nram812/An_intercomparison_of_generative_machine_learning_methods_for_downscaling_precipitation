"""
Single-Stage Flow Matching — Inference Script
==============================================
Loads a trained SingleStageFlowMatching model (t-Flow, Student-t prior)
and runs it over historical and future GCM periods, writing per-GCM
NetCDF outputs analogous to the two-stage diffusion inference script.

Usage
-----
    python inference_single_stage_flow.py \\
        <train_config.json>              \\
        [--config <eval_config.json>]    \\
        [--dev]                          \\
        [--epoch 150]                    \\
        [--n_members 1]                  \\
        [--num_ode_steps 50]             \\
        [--batch_size 64]

Arguments
---------
    positional:
        target              Path to the model/train config JSON (same file used
                            during training — e.g. dm_config.json).

    optional:
        --config            Path to the evaluation/test-data config JSON.
                            Defaults to the HPC path used in the example script.
        --dev               Use the dev evaluation config and a short 2-year period.
        --epoch             Checkpoint epoch to load (default: loads 'final').
        --n_members         Number of stochastic ensemble members to generate
                            per GCM per period (default: 1).
        --num_ode_steps     Number of Euler ODE steps at inference (default: 50).
        --batch_size        Batch size for inference (default: 64).

Output NetCDF files
-------------------
    ./outputs/<model_name>/
        CCAM_NIWA-REMS_<GCM>_hist_ssp370_pr_flow_hist_<tag>.nc
        CCAM_NIWA-REMS_<GCM>_hist_ssp370_pr_flow_future_<tag>.nc

Notes
-----
* The single-stage model has no separate UNet; there is no _unet_*.nc output.
* The EMA network is used at inference (same as PredictionCallbackFlow).
* sigma_z is read from the saved checkpoint weight; if the checkpoint format
  does not preserve it, it falls back to the empirical std of the first batch
  of historical inputs' normalised targets.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import sys
import json
import argparse
import time

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
import tqdm

# =============================================================================
# Argument Parsing
# =============================================================================
argparser = argparse.ArgumentParser(
    description="Inference for SingleStageFlowMatching (t-Flow) precipitation downscaling"
)
argparser.add_argument(
    "target", type=str,
    help="Path to the model/train config JSON file."
)
argparser.add_argument(
    "--config", type=str, required=False,
    help="Path to the evaluation/test-data config JSON."
)
argparser.add_argument(
    "--dev", action="store_true",
    help="Use the dev evaluation config and a short 2-year time period."
)
argparser.add_argument(
    "--epoch", type=int, default=None,
    help="Epoch number of the checkpoint to load (omit to use 'final')."
)
argparser.add_argument(
    "--n_members", type=int, default=1,
    help="Number of stochastic ensemble members per GCM per period (default: 1)."
)
argparser.add_argument(
    "--num_ode_steps", type=int, default=None,
    help="ODE steps at inference; overrides config value if set."
)
argparser.add_argument(
    "--batch_size", type=int, default=64,
    help="Inference batch size (default: 64)."
)
args = argparser.parse_args()

# =============================================================================
# Config Loading
# =============================================================================
with open(args.target, "r") as f:
    config = json.load(f)

if args.config:
    config_file_for_test_data = args.config
elif args.dev:
    config_file_for_test_data = (
        r"./model_inference/metadata_all_gcms_v3_diffusion_dev.json"
    )
else:
    config_file_for_test_data = (
        r"./model_inference/metadata_all_gcms_v3_diffusion.json"
    )

with open(config_file_for_test_data, "r") as f:
    config_test_data = json.load(f)

# =============================================================================
# Time Periods
# =============================================================================
if args.dev:
    historical_period = slice("2003", "2004")
    future_period = slice("2088", "2089")
else:
    historical_period = slice("1985", "2014")
    future_period = slice("2070", "2099")

# =============================================================================
# Project-specific imports  (same sys.path setup as training script)
# =============================================================================
SRC_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM"
)
sys.path.append(SRC_DIR)

from src.layers import *                        # BicubicUpSampling2D, etc.
from src.process_input_training_data import *   # preprocess_input_data, create_dataset
from src.models_dm import get_custom_dm_objects
from src.dm import GeneratorCheckpoint          # reuse helper if needed

# --- Import the training-script classes/functions we need at inference ---
# These live in the training script itself; import them by execing or
# by having them in a shared module. Here we import from the training module.
# If the training script is not importable as a module, copy the relevant
# definitions below.
try:
    from single_stage_flow_matching import (   # adjust filename as needed
        build_flow_unet,
        FlowSchedule,
        SingleStageFlowMatching,
        sample_student_t,
        sample_ode,
    )
except ImportError:
    # ------------------------------------------------------------------
    # Inline fallback: paste-in the minimal definitions required for
    # inference so this script is self-contained even if the training
    # module is not on the path.
    # ------------------------------------------------------------------
    exec(open(os.path.join(SRC_DIR, "single_stage_flow_matching.py")).read())


# =============================================================================
# Helper: expand orography to batch dimension
# =============================================================================
def expand_conditional_inputs(field, batch_size: int) -> tf.Tensor:
    """Expand a (H, W) orography array to (batch_size, H, W, 1)."""
    x = tf.expand_dims(tf.cast(field, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)


# =============================================================================
# Model Loading
# =============================================================================
def load_flow_model(
    config: dict,
    config_test_data: dict,
    epoch: int = None,
) -> tuple:
    """
    Instantiate the flow network architecture and load saved weights.

    Returns
    -------
    ema_flow_net : tf.keras.Model
        EMA network with restored weights (used at inference).
    flow_schedule : FlowSchedule
    sigma_z : float
        Adaptive noise scale read from the checkpoint or estimated.
    model_config : dict
        The config dict saved alongside the checkpoint.
    """
    model_dir  = config_test_data["output_folder"]
    model_name = config["model_name"]
    out_dir    = f"{model_dir}/{model_name}"

    # Load the config that was saved alongside the checkpoint
    config_path = os.path.join(out_dir, "config_info.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            model_config = json.load(f)
    else:
        model_config = config

    # Resolve architecture hyperparameters
    input_shape   = model_config.get("input_shape",    config["input_shape"])
    output_shape  = model_config.get("output_shape",   config["output_shape"])
    n_filters     = model_config.get("n_filters",      config["n_filters"])
    n_channels    = model_config.get("n_input_channels", config["n_input_channels"])
    orog_fields   = model_config.get("orog_fields",    config.get("orog_fields", "none"))
    orog_bool     = (orog_fields == "orog")
    student_t_df  = float(model_config.get("student_t_df", config.get("student_t_df", 5.0)))
    num_ode_steps = int(model_config.get("num_ode_steps", config.get("num_ode_steps", 50)))
    t_embed_scale = float(model_config.get("t_embed_scale", config.get("t_embed_scale", 1000.0)))

    # Override ODE steps if requested via CLI
    if args.num_ode_steps is not None:
        num_ode_steps = args.num_ode_steps

    # Build architecture (weights are random at this point)
    ema_flow_net = build_flow_unet(
        input_shape,
        output_shape,
        n_filters[:],
        n_channels,
        orog_predictor=orog_bool,
    )

    # Locate the checkpoint
    if epoch is not None:
        ckpt_path = os.path.join(out_dir, f"ema_flow_net_epoch{epoch:04d}.weights.h5")
    else:
        # Try 'final' tag first, then fall back to highest numbered epoch
        ckpt_path = os.path.join(out_dir, "ema_flow_net_final.weights.h5")
        if not os.path.exists(ckpt_path):
            import glob
            candidates = sorted(
                glob.glob(os.path.join(out_dir, "ema_flow_net_epoch*.weights.h5"))
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No EMA flow-net checkpoint found in {out_dir}. "
                    "Check that training has completed or specify --epoch."
                )
            ckpt_path = candidates[-1]
            print(f"[INFO] No 'final' checkpoint found; loading latest: {ckpt_path}")

    print(f"[INFO] Loading EMA weights from: {ckpt_path}")
    ema_flow_net.load_weights(ckpt_path)

    # Try to recover sigma_z from a companion file saved during training
    sigma_z = 1.0
    sigma_path = os.path.join(out_dir, "sigma_z.npy")
    if os.path.exists(sigma_path):
        sigma_z = float(np.load(sigma_path))
        print(f"[INFO] Loaded sigma_z = {sigma_z:.6f} from {sigma_path}")
    else:
        print(
            f"[WARN] sigma_z file not found at {sigma_path}. "
            "Using default sigma_z=1.0. "
            "For better results, save sigma_z during training with: "
            "np.save(f'{out_dir}/sigma_z.npy', fm_model.sigma_z.numpy())"
        )

    flow_schedule = FlowSchedule(
        num_ode_steps=num_ode_steps,
        t_embed_scale=t_embed_scale,
    )

    return ema_flow_net, flow_schedule, sigma_z, model_config, orog_bool, student_t_df


# =============================================================================
# Batch-level ODE prediction
# =============================================================================
def predict_batch_flow(
    ema_flow_net: tf.keras.Model,
    data_batch: tf.Tensor,
    orog: tf.Tensor,
    time_of_year: tf.Tensor,
    schedule: FlowSchedule,
    sigma_z: float,
    orog_bool: bool,
    student_t_df: float,
    output_add_factor: float = 1.0,
) -> np.ndarray:
    """
    Run the Euler ODE for a single batch and return precipitation in mm/day.

    Parameters
    ----------
    data_batch    : (B, h, w, C)  normalised large-scale inputs
    orog          : (B, H, W, 1)  orography for this batch
    time_of_year  : (B, 1)        fractional day-of-year
    output_add_factor : delta used in log1p transform (typically 1.0)

    Returns
    -------
    numpy array of shape (B, H, W) in mm/day
    """
    batch_size    = tf.shape(data_batch)[0]
    H = ema_flow_net.output_shape[1]
    W = ema_flow_net.output_shape[2]

    flow_pred = sample_ode(
        flow_net      = ema_flow_net,
        average       = data_batch,
        orog_vector   = orog,
        time_of_year  = time_of_year,
        schedule      = schedule,
        sigma_z       = sigma_z,
        batch_size     = int(batch_size),
        spatial_shape  = (H, W),
        orog_bool      = orog_bool,
        student_t_df   = student_t_df,
    )

    # Invert log1p normalisation: exp(x) - delta
    pr_mm = np.exp(flow_pred.numpy()[:, :, :, 0]) - output_add_factor
    pr_mm = np.clip(pr_mm, 0.0, None)   # ensure non-negative precipitation
    return pr_mm


# =============================================================================
# Full-period prediction loop
# =============================================================================
def predict_parallel_flow(
    ema_flow_net: tf.keras.Model,
    inputs: np.ndarray,
    doy: np.ndarray,
    output_template: xr.Dataset,
    batch_size: int,
    orog_array: np.ndarray,
    schedule: FlowSchedule,
    sigma_z: float,
    orog_bool: bool,
    student_t_df: float,
    output_add_factor: float = 1.0,
    n_members: int = 1,
) -> xr.Dataset:
    """
    Run inference over an entire time period and return an xr.Dataset.

    Each call generates one stochastic realisation. Call n_members times
    and concatenate along a 'member' dimension externally.

    Parameters
    ----------
    inputs          : (T, h, w, C)  all time steps for one GCM & period
    doy             : (T,)          integer day-of-year for each timestep
    output_template : xr.Dataset    template with correct lat/lon/time coords
    """
    n_time    = inputs.shape[0]
    n_full    = n_time // batch_size
    remainder = n_time - n_full * batch_size

    results = []

    with tqdm.tqdm(total=n_full + (1 if remainder else 0),
                   desc="Predicting (flow ODE)", unit="batch") as pbar:

        for i in range(n_full):
            sl           = slice(i * batch_size, (i + 1) * batch_size)
            data_batch   = tf.cast(inputs[sl], tf.float32)
            doy_batch    = tf.cast(doy[sl].reshape(-1, 1), tf.float32)
            orog_vec     = expand_conditional_inputs(orog_array, batch_size)

            pr = predict_batch_flow(
                ema_flow_net, data_batch, orog_vec, doy_batch,
                schedule, sigma_z, orog_bool, student_t_df, output_add_factor,
            )
            results.extend(pr.tolist())
            pbar.update(1)

        if remainder > 0:
            sl           = slice(n_time - remainder, n_time)
            data_batch   = tf.cast(inputs[sl], tf.float32)
            doy_batch    = tf.cast(doy[sl].reshape(-1, 1), tf.float32)
            orog_vec     = expand_conditional_inputs(orog_array, remainder)

            pr = predict_batch_flow(
                ema_flow_net, data_batch, orog_vec, doy_batch,
                schedule, sigma_z, orog_bool, student_t_df, output_add_factor,
            )
            results.extend(pr.tolist())
            pbar.update(1)

    output   = output_template.copy(deep=True)
    output["pr"].values = results
    return output


# =============================================================================
# Utility: build output template matching y shape for a given period
# =============================================================================
def create_output_template(stacked_X: xr.DataArray, y: xr.Dataset) -> xr.Dataset:
    """Create an output xr.Dataset with the correct time/lat/lon coordinates."""
    y_snap = y.isel(time=0).drop_vars("time")
    y_snap = y_snap.expand_dims({"time": stacked_X.time.size})
    y_snap["time"] = ("time", stacked_X.time.to_index())
    return y_snap * 0.0


# =============================================================================
# Main
# =============================================================================
def main():
    BATCH_SIZE        = args.batch_size
    N_MEMBERS         = args.n_members
    OUTPUT_ADD_FACTOR = 1.0   # delta for log1p: exp(pred) - 1

    # ------------------------------------------------------------------
    # 1. Load evaluation data
    # ------------------------------------------------------------------
    print("[INFO] Loading evaluation data …")
    from src.process_input_training_data import preprocess_input_data as preprocess_input_data_eval_fn

    # Re-use the same preprocessing as the example inference script
    try:
        from src.process_input_training_data import preprocess_input_data_eval
        stacked_X, y, vegt, orog, he = preprocess_input_data_eval(
            config_test_data, match_index=False
        )
    except ImportError:
        # Fall back to the generic version used in training
        stacked_X, y, orog, _ = preprocess_input_data_eval_fn(config_test_data)
        vegt = None
        he   = None

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        try:
            orog = orog.transpose("lat", "lon")
        except Exception:
            pass

    # Keep only precipitation
    output_varname = config.get("output_varname", "pr")
    try:
        y = y.isel(GCM=0)[[output_varname]]
    except Exception:
        y = y[[output_varname]]

    # ------------------------------------------------------------------
    # 2. Load the trained model
    # ------------------------------------------------------------------
    print("[INFO] Loading model …")
    ema_flow_net, schedule, sigma_z, model_config, orog_bool, student_t_df = (
        load_flow_model(config, config_test_data, epoch=args.epoch)
    )

    print(f"[INFO] Model:          {config['model_name']}")
    print(f"[INFO] sigma_z:        {sigma_z:.6f}")
    print(f"[INFO] student_t_df:   {student_t_df}")
    print(f"[INFO] ODE steps:      {schedule.num_ode_steps}")
    print(f"[INFO] Ensemble size:  {N_MEMBERS}")
    print(f"[INFO] Batch size:     {BATCH_SIZE}")

    # ------------------------------------------------------------------
    # 3. Output directory
    # ------------------------------------------------------------------
    out_dir = f'./outputs/{config["model_name"]}'
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_info.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ------------------------------------------------------------------
    # 4. Per-GCM inference loop
    # ------------------------------------------------------------------
    for gcm in stacked_X.GCM.values:
        print(f"\n{'='*60}")
        print(f"[INFO] Processing GCM: {gcm}")
        print(f"{'='*60}")

        gcm_data = stacked_X.sel(GCM=gcm).transpose("time", "lat", "lon", "channel")

        # ---- HISTORICAL -----------------------------------------------
        hist_inputs = gcm_data.sel(time=historical_period).values
        hist_doy    = (
            gcm_data.sel(time=historical_period)
            .time.dt.dayofyear.values
            .astype(np.float32)
        )
        output_hist_path = (
            f"{out_dir}/CCAM_NIWA-REMS_{gcm}_hist_ssp370_pr_flow_hist.nc"
        )

        if not os.path.exists(output_hist_path):
            hist_template = create_output_template(
                gcm_data.sel(time=historical_period), y
            )
            t0 = time.perf_counter()
            output_hist = xr.concat(
                [
                    predict_parallel_flow(
                        ema_flow_net  = ema_flow_net,
                        inputs        = hist_inputs,
                        doy           = hist_doy,
                        output_template = hist_template,
                        batch_size    = BATCH_SIZE,
                        orog_array    = orog.values,
                        schedule      = schedule,
                        sigma_z       = sigma_z,
                        orog_bool     = orog_bool,
                        student_t_df  = student_t_df,
                        output_add_factor = OUTPUT_ADD_FACTOR,
                    )
                    for _ in range(N_MEMBERS)
                ],
                dim="member",
            )
            elapsed = time.perf_counter() - t0
            n_steps = len(hist_inputs)
            print(
                f"[INFO] Historical — elapsed: {elapsed:.1f}s "
                f"({elapsed/n_steps:.4f} s/step, {n_steps} steps)"
            )
            output_hist.to_netcdf(output_hist_path)
            print(f"[INFO] Saved → {output_hist_path}")
            del output_hist
        else:
            print(f"[INFO] Historical — skipped (file already exists: {output_hist_path})")

        del hist_inputs, hist_doy

        # ---- FUTURE ---------------------------------------------------
        future_inputs = gcm_data.sel(time=future_period).values
        future_doy    = (
            gcm_data.sel(time=future_period)
            .time.dt.dayofyear.values
            .astype(np.float32)
        )
        output_future_path = (
            f"{out_dir}/CCAM_NIWA-REMS_{gcm}_hist_ssp370_pr_flow_future.nc"
        )

        if not os.path.exists(output_future_path):
            future_template = create_output_template(
                gcm_data.sel(time=future_period), y
            )
            t0 = time.perf_counter()
            output_future = xr.concat(
                [
                    predict_parallel_flow(
                        ema_flow_net  = ema_flow_net,
                        inputs        = future_inputs,
                        doy           = future_doy,
                        output_template = future_template,
                        batch_size    = BATCH_SIZE,
                        orog_array    = orog.values,
                        schedule      = schedule,
                        sigma_z       = sigma_z,
                        orog_bool     = orog_bool,
                        student_t_df  = student_t_df,
                        output_add_factor = OUTPUT_ADD_FACTOR,
                    )
                    for _ in range(N_MEMBERS)
                ],
                dim="member",
            )
            elapsed = time.perf_counter() - t0
            n_steps = len(future_inputs)
            print(
                f"[INFO] Future — elapsed: {elapsed:.1f}s "
                f"({elapsed/n_steps:.4f} s/step, {n_steps} steps)"
            )
            output_future.to_netcdf(output_future_path)
            print(f"[INFO] Saved → {output_future_path}")
            del output_future
        else:
            print(f"[INFO] Future — skipped (file already exists: {output_future_path})")

        del future_inputs, future_doy

    print("\n[INFO] Inference complete.")


# =============================================================================
if __name__ == "__main__":
    main()