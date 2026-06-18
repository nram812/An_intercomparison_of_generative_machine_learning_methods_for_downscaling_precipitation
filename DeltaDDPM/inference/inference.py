"""
Flow Matching Inference Script
================================
Analogous to model_inference.py but for SingleStageFlowMatching models.

Higher-order solvers available
-------------------------------
  heun  : Heun (RK2)  — 2 NFE per step, O(dt²). Recommended default.
  ab3   : Adams-Bashforth 3 — 1 NFE per step, O(dt³), needs warm-up steps.
            More efficient than Heun at the same step count.

Usage
-----
    python flow_matching_inference.py /path/to/config.json
"""

# =============================================================================
# Imports
# =============================================================================
import os
import sys
import json
import numpy as np
import xarray as xr
import pandas as pd
import tensorflow as tf
from tqdm import tqdm
from dask.diagnostics import ProgressBar

# ---------- project paths (edit as needed) ----------
REPO_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM"
)
sys.path.append(REPO_DIR)

from src.layers import *
from src.process_input_training_data import *
from src.models_dm import *           # build_flow_unet must be importable
from flow_matching_non_residual import SingleStageFlowMatching,FlowSchedule,build_flow_unet
# from flow_matching import (           # your training module
#     SingleStageFlowMatching,
#     FlowSchedule,
#     build_flow_unet,
# )


# =============================================================================
# 1.  Model loading
# =============================================================================

def load_flow_model(
    model_name: str,
    epoch: int,
    model_dir: str,
    config_override: dict = None,
):
    """
    Load a saved SingleStageFlowMatching flow_net (EMA weights preferred).

    Parameters
    ----------
    model_name    : sub-folder name under model_dir
    epoch         : checkpoint epoch to load (weights saved every `period` epochs)
    model_dir     : root directory containing model sub-folders
    config_override : optional dict to patch loaded config values

    Returns
    -------
    ema_flow_net  : tf.keras.Model  — EMA network (used at inference)
    flow_net      : tf.keras.Model  — training network (returned for completeness)
    schedule      : FlowSchedule
    config        : dict
    """
    model_path = os.path.join(model_dir, model_name)
    config_path = os.path.join(model_path, "config_info.json")

    with open(config_path) as f:
        config = json.load(f)

    if config_override:
        config.update(config_override)

    # Rebuild architecture from saved config
    input_shape  = config["input_shape"]
    output_shape = config["output_shape"]
    n_filters    = config["n_filters"]
    n_channels   = config["n_input_channels"]
    orog_bool    = config.get("orog_fields", "none") == "orog"
    varname      = config["output_varname"]

    flow_net = build_flow_unet(
        input_shape, output_shape, n_filters[:], n_channels,
        orog_predictor=orog_bool
    )
    ema_flow_net = build_flow_unet(
        input_shape, output_shape, n_filters[:], n_channels,
        orog_predictor=orog_bool
    )

    epoch_str = f"{epoch:04d}"

    # Prefer EMA weights; fall back to training weights
    ema_ckpt   = os.path.join(model_path, f"ema_flow_net_epoch{epoch_str}.weights.h5")
    flow_ckpt  = os.path.join(model_path, f"flow_net_epoch{epoch_str}.weights.h5")

    if os.path.exists(ema_ckpt):
        ema_flow_net.load_weights(ema_ckpt)
        print(f"[load_flow_model] Loaded EMA weights from {ema_ckpt}")
    else:
        raise FileNotFoundError(f"EMA checkpoint not found: {ema_ckpt}")

    if os.path.exists(flow_ckpt):
        flow_net.load_weights(flow_ckpt)
        print(f"[load_flow_model] Loaded training weights from {flow_ckpt}")

    schedule = FlowSchedule(
        num_ode_steps=config.get("num_ode_steps", 50),
        t_embed_scale=config.get("t_embed_scale", 1000.0),
    )

    return ema_flow_net, flow_net, schedule, config


# =============================================================================
# 2.  Higher-order ODE solvers
# =============================================================================

def _build_net_inputs(x_t, t_net, average, orog_vector, time_of_year, orog_bool):
    """Assemble network input list (with or without orography)."""
    if orog_bool:
        return [x_t, t_net, average, orog_vector, time_of_year]
    return [x_t, t_net, average, time_of_year]


def _expand_orog(orog_2d, batch_size):
    """Broadcast (H, W) orography to (batch, H, W, 1)."""
    x = tf.expand_dims(orog_2d, axis=0)            # (1, H, W)
    x = tf.repeat(x, repeats=batch_size, axis=0)   # (B, H, W)
    return tf.expand_dims(x, axis=-1)              # (B, H, W, 1)


# ------------------------------------------------------------------
# Heun (RK2)  —  recommended default
# ------------------------------------------------------------------

def sample_ode_heun(
    flow_net,
    average:      tf.Tensor,
    orog_vector:  tf.Tensor,
    time_of_year: tf.Tensor,
    schedule:     FlowSchedule,
    sigma_z:      float,
    batch_size:   int,
    spatial_shape: tuple,
    orog_bool:    bool = True,
    verbose:      bool = False,
) -> tf.Tensor:
    """
    Heun (RK2) integrator.

    Cost  : 2 NFE per step  →  `num_ode_steps * 2` total network calls.
    Order : O(dt²) — significantly more accurate than Euler at equal steps.

    Scheme
    ------
        v1    = f(x_t,  t)
        x_mid = x_t + v1 * dt                    # predictor (Euler)
        v2    = f(x_mid, t + dt)
        x_t   = x_t + 0.5 * (v1 + v2) * dt      # corrector (trapezoidal)
    """
    H, W = spatial_shape
    x_t  = tf.random.normal(shape=(batch_size, H, W, 1)) * sigma_z

    dt    = 1.0 / schedule.num_ode_steps
    times = schedule.ode_times()
    desc  = "Heun ODE" if verbose else "Heun ODE"

    for i in tqdm(range(schedule.num_ode_steps), desc=desc, disable=not verbose):
        t_val = times[i]
        t_net = tf.fill((batch_size, 1), t_val * schedule.t_embed_scale)

        # Predictor
        v1    = flow_net(_build_net_inputs(x_t,  t_net, average, orog_vector, time_of_year, orog_bool), training=False)
        x_mid = x_t + v1 * dt

        # Corrector — evaluate at t + dt (clamped to [0, 1])
        t_val_next  = tf.minimum(t_val + dt, 1.0)
        t_net_next  = tf.fill((batch_size, 1), t_val_next * schedule.t_embed_scale)
        v2 = flow_net(_build_net_inputs(x_mid, t_net_next, average, orog_vector, time_of_year, orog_bool), training=False)

        x_t = x_t + 0.5 * (v1 + v2) * dt

    return x_t


# ------------------------------------------------------------------
# Adams-Bashforth 3  —  1 NFE per step, O(dt³)
# ------------------------------------------------------------------

def sample_ode_ab3(
    flow_net,
    average:      tf.Tensor,
    orog_vector:  tf.Tensor,
    time_of_year: tf.Tensor,
    schedule:     FlowSchedule,
    sigma_z:      float,
    batch_size:   int,
    spatial_shape: tuple,
    orog_bool:    bool = True,
    damping:      float = 0.1,
    verbose:      bool = False,
) -> tf.Tensor:
    """
    Adams-Bashforth 3-step (AB3) integrator.

    Cost  : 1 NFE per step  →  `num_ode_steps` total network calls.
            Cheaper than Heun at the same step count.
    Order : O(dt³) — higher than Heun, but multistep so requires warm-up.

    Warm-up scheme
    --------------
        Step 0 : Euler     (no history)
        Step 1 : AB2       (one previous velocity)
        Step 2+: AB3       (two previous velocities)

    Damping
    -------
    A small damping term  -β * dt * (v_{i-1} - v_{i-2})  suppresses the
    oscillatory instability that AB3 can exhibit on stiff velocity fields.
    Set damping=0 to disable.

    Coefficients
    ------------
        x_{i+1} = x_i + dt * [(23/12)*v_i - (16/12)*v_{i-1} + (5/12)*v_{i-2}]
    """
    H, W    = spatial_shape
    x_t     = tf.random.normal(shape=(batch_size, H, W, 1)) * sigma_z
    dt      = 1.0 / schedule.num_ode_steps
    times   = schedule.ode_times()
    v_hist  = []   # rolling buffer of last 2 velocities

    for i in tqdm(range(schedule.num_ode_steps), desc="AB3 ODE", disable=not verbose):
        t_val = times[i]
        t_net = tf.cast(
            tf.fill((batch_size, 1), t_val * schedule.t_embed_scale), tf.int32
        )

        v_i = flow_net(
            _build_net_inputs(x_t, t_net, average, orog_vector, time_of_year, orog_bool),
            training=False,
        )

        if i == 0:
            # Euler warm-up
            x_t = x_t + dt * v_i

        elif i == 1:
            # AB2 warm-up
            x_t = x_t + dt * (1.5 * v_i - 0.5 * v_hist[-1])

        else:
            # AB3 step
            x_t = x_t + dt * (
                (23.0 / 12.0) * v_i
                - (16.0 / 12.0) * v_hist[-1]
                + ( 5.0 / 12.0) * v_hist[-2]
            )
            # Optional damping toward current direction
            if damping > 0.0:
                x_t = x_t - damping * dt * (v_hist[-1] - v_hist[-2])

        # Rolling velocity buffer (keep last 2)
        v_hist.append(v_i)
        if len(v_hist) > 2:
            v_hist.pop(0)

    return x_t


# =============================================================================
# 3.  Batched inference  (analogous to predict_parallel_resid)
# =============================================================================

def predict_parallel_flow(
    flow_net,
    schedule:        FlowSchedule,
    inputs:          np.ndarray,
    output_template: xr.Dataset,
    batch_size:      int,
    orog_array:      np.ndarray,
    sigma_z:         float,
    config:          dict,
    solver:          str = "heun",
    time_of_year:    np.ndarray = None,
) -> xr.Dataset:
    """
    Run batched flow-matching inference over a full time series.

    Parameters
    ----------
    flow_net        : EMA flow network (tf.keras.Model)
    schedule        : FlowSchedule instance
    inputs          : (T, lat, lon, channel) numpy array of normalised LR fields
    output_template : xr.Dataset with correct coordinates/shape (values ignored)
    batch_size      : number of samples per forward pass
    orog_array      : (H, W) normalised orography numpy array
    sigma_z         : current EMA noise scale (from trained model)
    config          : model config dict
    solver          : 'heun' (default) or 'ab3'
    time_of_year    : (T,) day-of-year array; derived from output_template if None

    Returns
    -------
    xr.Dataset with de-normalised predictions matching output_template coordinates
    """
    output_varname = config["output_varname"]
    orog_bool      = config.get("orog_fields", "none") == "orog"
    orog_tf        = tf.cast(orog_array, tf.float32)

    spatial_shape  = (inputs.shape[1], inputs.shape[2])

    # Day-of-year for seasonal FiLM conditioning
    if time_of_year is None:
        times        = output_template.time.to_index()
        time_of_year = times.dayofyear.values.astype("float32")

    T          = inputs.shape[0]
    n_full     = T // batch_size
    remainder  = T - n_full * batch_size

    solver_fn  = sample_ode_heun if solver == "heun" else sample_ode_ab3
    all_preds  = []

    with tqdm(total=n_full + (1 if remainder else 0),
              desc=f"Inference [{solver}]", unit="batch") as pbar:

        for i in range(n_full):
            sl        = slice(i * batch_size, (i + 1) * batch_size)
            batch     = tf.cast(inputs[sl], tf.float32)
            doy_batch = tf.cast(time_of_year[sl, None], tf.float32)   # (B, 1)
            orog_vec  = _expand_orog(orog_tf, batch_size)

            pred = solver_fn(
                flow_net      = flow_net,
                average       = batch,
                orog_vector   = orog_vec,
                time_of_year  = doy_batch,
                schedule      = schedule,
                sigma_z       = sigma_z,
                batch_size    = batch_size,
                spatial_shape = spatial_shape,
                orog_bool     = orog_bool,
            )
            all_preds.append(pred.numpy()[:, :, :, 0])
            pbar.update(1)

        # Remainder batch
        if remainder:
            sl        = slice(T - remainder, T)
            batch     = tf.cast(inputs[sl], tf.float32)
            doy_batch = tf.cast(time_of_year[sl, None], tf.float32)
            orog_vec  = _expand_orog(orog_tf, remainder)

            pred = solver_fn(
                flow_net      = flow_net,
                average       = batch,
                orog_vector   = orog_vec,
                time_of_year  = doy_batch,
                schedule      = schedule,
                sigma_z       = sigma_z,
                batch_size    = remainder,
                spatial_shape = spatial_shape,
                orog_bool     = orog_bool,
            )
            all_preds.append(pred.numpy()[:, :, :, 0])
            pbar.update(1)

    # Stack predictions → (T, H, W)
    all_preds = np.concatenate(all_preds, axis=0)

    # ── De-normalise ──────────────────────────────────────────────────────────
    if output_varname == "pr":
        # log(x * 86400 + 1)  →  mm/day
        all_preds = np.maximum(np.exp(all_preds) - 1.0, 0.0)
    else:
        # z-score  →  physical units
        output_means = xr.open_dataset(config["means_output"])
        output_stds  = xr.open_dataset(config["stds_output"])
        all_preds = (
            all_preds * output_stds[output_varname].values
            + output_means[output_varname].values
        )

    # ── Write into output template ────────────────────────────────────────────
    out_ds = output_template.copy(deep=True)
    out_ds[output_varname].values = all_preds

    return out_ds


# =============================================================================
# 4.  Helper: build output template  (mirrors create_output from GAN script)
# =============================================================================

def create_output_template(X: xr.Dataset, y: xr.Dataset) -> xr.Dataset:
    """
    Build a zeroed output Dataset with the correct spatial and temporal coords.
    Equivalent to create_output() used in the GAN inference script.
    """
    template = y.isel(time=0).drop_vars("time").copy(deep=True)
    template = template.expand_dims({"time": X.time.size})
    template["time"] = ("time", X.time.to_index())
    template = template * 0.0
    #for v in template.data_vars:
    #    template[v].values = 0.0
    return template


def preprocess_inference_data(config, predictor_path, match_index = True, gcm = 'ACCESS-CM2'):
    """
    Load and preprocess all training data including predictors, targets, and static fields.

    Computes or loads normalization statistics (means and standard deviations) for both
    input and output variables. Creates necessary directories and saves statistics if
    they don't already exist.

    Parameters
    ----------
    config : dict
        Configuration dictionary with the following required keys:
        - 'train_x': path to predictor training data
        - 'train_y': path to target training data
        - 'static_predictors': path to static fields (topography)
        - 'output_folder': directory for saving outputs
        - 'model_name': name of the model
        Optional keys (created if missing):
        - 'mean': path to predictor means
        - 'std': path to predictor standard deviations
        - 'means_output': path to target means
        - 'stds_output': path to target standard deviations
    match_index : bool, optional
        If True, align predictors and targets by time intersection. Default is True

    Returns
    -------
    stacked_X : xarray.DataArray
        Normalized and stacked predictor data
    y : xarray.Dataset
        Target data with boundary coordinates removed
    orog : xarray.DataArray
        Normalized orography data
    config : dict
        Updated configuration dictionary with paths to saved statistics
    """
    orog = prepare_static_fields(config)
    X = xr.open_dataset(predictor_path)#.#sel(GCM =0)
    y = create_output_template(X, xr.open_dataset(config["train_y"]).isel(GCM =0).drop("GCM")[['pr']])#load_test_file(config, X, region, experiment)
    means = xr.open_dataset(config["mean"])
    stds = xr.open_dataset(config["std"])
    stds_output = xr.open_dataset(config["stds_output"])
    means_output = xr.open_dataset(config["means_output"])


    # Remove boundary coordinate variables if present
    try:
        y = y.drop_vars(["lat_bnds", "lon_bnds"])
    except:
        pass

    # Prepare the training data
    stacked_X, y = prepare_training_data(config, X, y, means, stds, match_index=match_index)

    try:
        stacked_X = stacked_X.transpose("time","GCM", "lat","lon","channel")
    except:
        try:
            stacked_X = stacked_X.transpose("time","y","x","channel")
        except:
            stacked_X = stacked_X.transpose("time","latitude","longitude","channel")

    return stacked_X, y, orog, config, means_output, stds_output
# =============================================================================
# 5.  Quantile / climate-change signal  (unchanged from GAN script)
# =============================================================================

HISTORICAL_PERIOD = slice("1985", "2014")
FUTURE_PERIOD     = slice("2070", "2099")
#FUTURE_PERIOD2    = slice("2040", "2069")


# =============================================================================
# 6.  Main
# =============================================================================

def main():
    config_file          = r'/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/models/SingleStageFlow_pr_NZ_orogorog_non_residual/config_info.json'#sys.argv[-1]

    config_test_data_file = r"./model_inference/metadata_all_gcms_v2.json"

    with open(config_file) as f:
        config = json.load(f)
   #config["model_name"] = "test_outputs"
    # with open(config_test_data_file) as f:
    #     config_test_data = json.load(f)

    # ── Load input data ───────────────────────────────────────────────────────
    stacked_X, y, orog, config, means_output, stds_output = preprocess_inference_data(config, config["train_x"])
    #stacked_X, y, orog, config_test_data = preprocess_input_data(config)

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    # ── Load model ────────────────────────────────────────────────────────────
    ema_flow_net, _, schedule, model_config = load_flow_model(
        model_name = config["model_name"],
        epoch      = config.get("inference_epoch", 250),
        model_dir  = config['output_folder']
    )

    # Merge inference config into model_config so de-normalisation paths exist
    model_config.update({k: v for k, v in config.items() if k not in model_config})

    # sigma_z: load from saved value if available, else default 1.0
    sigma_z = config.get("sigma_z", 1.0)

    solver      = config.get("solver", "heun")       # 'heun' or 'ab3'
    n_members   = config.get("n_members", 5)
    batch_size  = int(model_config.get("batch_size", 64))
    output_var  = model_config["output_varname"]

    try:
        y = y.isel(GCM=0)[[output_var]]
    except Exception:
        y = y[[output_var]]

    output_dir = f'./outputs/{config["model_name"]}'
    os.makedirs(output_dir, exist_ok=True)

    # ── Per-GCM loop ──────────────────────────────────────────────────────────
    for gcm in stacked_X.GCM.values:
        print(f"\n{'='*60}")
        print(f"  GCM: {gcm}  |  solver: {solver}  |  members: {n_members}")
        print(f"{'='*60}")

        template = create_output_template(stacked_X, y)

        def _run_period(period, n_runs):
            """Run n_runs stochastic members over a given time slice."""
            X_period = (
                stacked_X
                .sel(GCM=gcm)
                .transpose("time", "lat", "lon", "channel")
                .sel(time=period)
                .values
            )
            tmpl  = template.sel(time=period)
            members = [
                predict_parallel_flow(
                    flow_net        = ema_flow_net,
                    schedule        = schedule,
                    inputs          = X_period,
                    output_template = tmpl,
                    batch_size      = batch_size,
                    orog_array      = orog.values,
                    sigma_z         = sigma_z,
                    config          = model_config,
                    solver          = solver,
                )
                for _ in range(n_runs)
            ]
            return xr.concat(members, dim="member")

        # Historical
        output_hist = _run_period(HISTORICAL_PERIOD, n_members)

        # Future end-of-century
        output_future = _run_period(FUTURE_PERIOD, n_members)

        # Future mid-century
        output_future2 = _run_period(FUTURE_PERIOD2, n_members)

        # ── Climate change signals ────────────────────────────────────────────
        combined      = xr.concat([output_hist, output_future],  dim="time")
        combined2     = xr.concat([output_hist, output_future2], dim="time")
        signal        = compute_signal(combined[[output_var]],  QUANTILES, HISTORICAL_PERIOD, FUTURE_PERIOD)
        signal2       = compute_signal(combined2[[output_var]], QUANTILES, HISTORICAL_PERIOD, FUTURE_PERIOD2)

        # ── Save outputs ──────────────────────────────────────────────────────
        tag = f"CCAM_NIWA-REMS_{gcm}_hist_ssp370_{output_var}"
        signal .to_netcdf(f"{output_dir}/{tag}_ens_eoc_v2.nc")
        signal2.to_netcdf(f"{output_dir}/{tag}_ens_mid_v2.nc")

        # Small test slice for quick sanity checks
        output_hist.sel(time=slice("2013", "2014")).to_netcdf(
            f"{output_dir}/{tag}_ens_test_sample_v2.nc"
        )

        print(f"  Saved outputs to {output_dir}/")

    with open(f"{output_dir}/config_info.json", "w") as f:
        json.dump(model_config, f, indent=2)

    print("\nDone.")


# =============================================================================
if __name__ == "__main__":
    main()