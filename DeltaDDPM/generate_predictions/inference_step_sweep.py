"""
Inference Script A: Sampling-Step Sweep
========================================
Runs 6 days of data × 10 ensemble members across all generative models,
sweeping over different numbers of sampling steps to assess step-count
sensitivity.

Models covered:
  - Two-stage residual DDPM (standard + cosine schedule)
  - Single-stage DDPM (linear schedule)
  - t-EDM direct (Student-t noise, Heun solver)
  - Residual Flow Matching (Gaussian, Student-t, + intensity constraint)
  - Single-stage Flow Matching (Gaussian + Student-t / t-Flow)

Usage:
    python inference_step_sweep.py [--n_days 6] [--n_members 10]
"""

import os
import sys
import json
import argparse
import time
import glob

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tqdm import tqdm

# =============================================================================
# Project paths
# =============================================================================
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
from src.layers import *
from src.process_input_training_data import *
from src.models_dm import *
from src.dm import DiffusionSchedule

# =============================================================================
# CLI
# =============================================================================
parser = argparse.ArgumentParser(description="Sampling-step sweep inference")
parser.add_argument("--n_days", type=int, default=6,
                    help="Number of days to predict (default: 6)")
parser.add_argument("--n_members", type=int, default=10,
                    help="Ensemble members per configuration (default: 10)")
parser.add_argument("--output_dir", type=str,
                    default=os.path.join(MODEL_BASE, "step_sweep_results"),
                    help="Output directory for results")
parser.add_argument("--batch_size", type=int, default=64,
                    help="Inference batch size")
args = parser.parse_args()

N_DAYS    = args.n_days
N_MEMBERS = args.n_members
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Step counts to sweep
STEP_COUNTS = [5, 10, 25, 50, 100]

# =============================================================================
# Model registry — each entry defines how to load and run inference
# =============================================================================
MODEL_REGISTRY = {
    # ---- Two-stage residual DDPMs (DDIM sampler) ----
    "StandardDDPM": {
        "dir": "StandardDDPM_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "residual_ddpm",
        "two_stage": True,
        "schedule": "linear",
    },
    # ---- Single-stage DDPM (DDIM sampler) ----
    "SingleStageDDPM_Linear": {
        "dir": "SingleStageDDPM_Linear_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "single_stage_ddpm",
        "two_stage": False,
        "schedule": "linear",
    },
    # ---- t-EDM direct (Heun solver) ---- Two-stage Residual Flow Matching (Euler ODE) ----
    "ResidualFlowMatching": {
        "dir": "ResidualFlowMatching_pr_NZ_orogorog",
        "type": "residual_flow",
        "two_stage": True,
        "student_t_df": None,
    },
    "ResidualFlowMatching_df5": {
        "dir": "ResidualFlowMatching_pr_NZ_orogorog_df5.0",
        "type": "residual_flow",
        "two_stage": True,
        "student_t_df": 5.0,
    },
    # ---- Single-stage Flow Matching (Euler ODE) ----
    "SingleStageFlow_Gaussian": {
        "dir": "SingleStageFlow_pr_NZ_orogorog_non_residual",
        "type": "single_stage_flow",
        "two_stage": False,
        "student_t_df": None,
    },
    "SingleStageFlow_tFlow": {
        "dir": "SingleStageFlow_pr_NZ_orogorog_df5.0_heavytails",
        "type": "single_stage_flow",
        "two_stage": False,
        "student_t_df": 5.0,
    },
    "CPMSingleStageFlow": {
        "abs_dir": "/esi/project/niwa03712/group_shared/convection_permitting/models/SingleStageFlow_pr_NZ_daily",
        "type": "cpm_single_stage_flow",
        "two_stage": False,
        "student_t_df": None,
    },
}

MODEL_REGISTRY = {
    # ---- Single-stage DDPM (DDIM sampler) ----
    "SingleStageDDPM_Linear": {
        "dir": "SingleStageDDPM_Linear_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "single_stage_ddpm",
        "two_stage": False,
        "schedule": "linear",
    }
}
# =============================================================================
# Data loading (shared across all models)
# =============================================================================
def load_base_config():
    with open(CONFIG_FILE, "r") as f:
        config = json.load(f)
    return config


def load_eval_data(config):
    """Load and preprocess evaluation data. Returns a subset for step sweep."""
    stacked_X, y, orog, config = preprocess_input_data(config)

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    output_varname = config["output_varname"]
    if output_varname == "pr":
        config["delta"] = 1
        conversion_factor = 86400
        config["conversion_factor"] = conversion_factor
        if config["norm"] == "log":
            y = np.log(y * conversion_factor + config["delta"])

    common_times = stacked_X.time.to_index().intersection(y.time.to_index())
    stacked_X = stacked_X.sel(time=common_times)
    y = y.sel(time=common_times).to_dataset()

    try:
        y = y[[output_varname]].transpose("time", "lat", "lon")
        stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")
    except Exception:
        try:
            y = y[[output_varname]].drop_vars("bnds").transpose("time", "lat", "lon")
            stacked_X = stacked_X.drop_vars("bnds").transpose("time", "lat", "lon", "channel")
        except Exception:
            y = y[[output_varname]].transpose("time", "y", "x")
            stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")

    y = y.load()
    stacked_X = stacked_X.load()

    return stacked_X, y, orog, config


def select_eval_subset(stacked_X, y, config, n_days):
    """Select the last n_days from the validation period."""
    end_time = stacked_X.time.max()
    start_val = end_time - pd.Timedelta(days=((365 * 3) // 16) * 16 - 1)

    X_val = stacked_X.sel(time=slice(start_val, end_time))
    y_val = y[config["output_varname"]].sel(time=slice(start_val, end_time))

    # Take the first n_days
    X_sub = X_val.isel(time=slice(0, n_days))
    y_sub = y_val.isel(time=slice(0, n_days))

    return X_sub, y_sub


# =============================================================================
# Utility functions
# =============================================================================
def expand_orog(orog_array, batch_size):
    x = tf.expand_dims(tf.cast(orog_array, tf.float32), axis=0)
    x = tf.repeat(x, repeats=batch_size, axis=0)
    return tf.expand_dims(x, axis=-1)


def sample_student_t(shape, df, sigma_z):
    df_f = tf.cast(df, tf.float32)
    z = tf.random.normal(shape=shape)
    batch_size = shape[0]
    chi2_shape = tf.stack([batch_size, 1, 1, 1])
    v = tf.random.gamma(shape=chi2_shape, alpha=df_f / 2.0, beta=0.5)
    return sigma_z * z / tf.sqrt(v / df_f)


def _extract_epoch_number(filepath):
    """Extract numeric epoch from checkpoint filename."""
    import re
    basename = os.path.basename(filepath)
    # Match patterns like epoch_250.h5, epoch0200.weights.h5, epoch_95.h5
    match = re.search(r'epoch[_]?(\d+)', basename)
    if match:
        return int(match.group(1))
    return -1


def find_best_checkpoint(model_dir, prefix="ema_generator"):
    """Find the highest-epoch checkpoint matching prefix (numeric sort)."""
    patterns = [
        os.path.join(model_dir, f"{prefix}_epoch_*.h5"),
        os.path.join(model_dir, f"{prefix}_epoch*.weights.h5"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found for '{prefix}' in {model_dir}"
        )
    # Sort by extracted epoch number, not lexicographically
    candidates.sort(key=_extract_epoch_number)
    return candidates[-1]


def find_best_checkpoint_flow(model_dir, prefix="ema_flow_net"):
    patterns = [
        os.path.join(model_dir, f"{prefix}_epoch*.weights.h5"),
        os.path.join(model_dir, f"{prefix}_epoch_*.h5"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found for '{prefix}' in {model_dir}"
        )
    candidates.sort(key=_extract_epoch_number)
    return candidates[-1]


def load_sigma_z(model_dir, default=1.0):
    """Load sigma_z from saved file, or return default."""
    sigma_path = os.path.join(model_dir, "sigma_z.npy")
    if os.path.exists(sigma_path):
        val = float(np.load(sigma_path))
        print(f"  sigma_z = {val:.6f} (loaded from file)")
        return val
    print(f"  sigma_z = {default:.6f} (default — no sigma_z.npy found)")
    return default


def estimate_sigma_z_from_unet(unet_model, X_sub, y_sub, orog, orog_bool, delta=1.0):
    """
    Estimate sigma_z from the UNet residuals on evaluation data.
    This is needed when sigma_z.npy was not saved during training.

    sigma_z ≈ std(y_true - UNet(X_coarse)) in log-space.
    """
    n = min(X_sub.shape[0], 64)  # use up to 64 samples
    X_tensor = tf.cast(X_sub[:n].values, tf.float32)
    doy_tensor = tf.cast(
        X_sub[:n].time.dt.dayofyear.values.reshape(-1, 1), tf.float32)
    orog_vec = expand_orog(orog.values, n)

    unet_args = [X_tensor, orog_vec, doy_tensor] if orog_bool else [X_tensor, doy_tensor]
    unet_pred = unet_model(unet_args, training=False)

    y_tensor = tf.cast(y_sub[:n].values, tf.float32)
    y_tensor = tf.expand_dims(y_tensor, axis=-1)

    residual = y_tensor - unet_pred
    sigma = float(tf.math.reduce_std(residual).numpy())
    print(f"  sigma_z = {sigma:.6f} (estimated from UNet residuals)")
    return sigma


# =============================================================================
# Sampler: DDIM (for DDPM models — both residual and single-stage)
# =============================================================================
def sample_ddim(
    ema_net, scheduler, X_coarse, orog_vec, doy, unet_pred,
    num_steps, batch_size, spatial_shape, orog_bool, two_stage=True,
):
    """
    DDIM deterministic sampler for DDPM models.

    Parameters
    ----------
    ema_net     : EMA diffusion network
    scheduler   : DiffusionSchedule with alpha_bar tables
    X_coarse    : (B, h, w, C) coarse inputs
    orog_vec    : (B, H, W, 1) orography
    doy         : (B,) day-of-year as float
    unet_pred   : (B, H, W, 1) deterministic UNet prediction (None if single-stage)
    num_steps   : number of DDIM steps
    two_stage   : if True, predict residual and add back unet_pred
    """
    H, W = spatial_shape
    x_t = tf.random.normal(shape=(batch_size, H, W, 1))

    timesteps = tf.cast(
        tf.linspace(scheduler.timesteps - 1, 0, num_steps), tf.int32
    )

    for i in range(num_steps - 1):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        t_tensor = tf.fill((batch_size, 1), t)

        if two_stage:
            if orog_bool:
                dm_args = [x_t, t_tensor, X_coarse, orog_vec, unet_pred, doy]
            else:
                dm_args = [x_t, t_tensor, X_coarse, unet_pred, doy]
        else:
            if orog_bool:
                dm_args = [x_t, t_tensor, X_coarse, orog_vec, doy]
            else:
                dm_args = [x_t, t_tensor, X_coarse, doy]

        eps_t = ema_net(dm_args, training=False)

        alpha_bar_t = scheduler.alpha_bar[t]
        alpha_bar_next = scheduler.alpha_bar[t_next]

        sqrt_ab_t = tf.sqrt(alpha_bar_t)
        sqrt_1m_ab_t = tf.sqrt(1.0 - alpha_bar_t)
        sqrt_ab_next = tf.sqrt(alpha_bar_next)
        sqrt_1m_ab_next = tf.sqrt(1.0 - alpha_bar_next)

        x0 = (x_t - sqrt_1m_ab_t * eps_t) / sqrt_ab_t
        x0 = tf.clip_by_value(x0, -5.0, 5.0)
        x_t = sqrt_ab_next * x0 + sqrt_1m_ab_next * eps_t

    if two_stage:
        return unet_pred + x_t  # residual reconstruction
    return x_t


# =============================================================================
# Sampler: Euler ODE (for Flow Matching models)
# =============================================================================
def sample_flow_ode(
    flow_net, X_coarse, orog_vec, doy, unet_pred,
    num_steps, batch_size, spatial_shape, sigma_z,
    orog_bool, two_stage=True, student_t_df=None,
):
    """
    Euler ODE sampler for flow matching models.

    If student_t_df is not None, uses Student-t base noise.
    """
    H, W = spatial_shape
    t_embed_scale = 1000.0

    # Sample base noise
    if student_t_df is not None:
        x_t = sample_student_t((batch_size, H, W, 1), student_t_df, sigma_z)
    else:
        x_t = tf.random.normal(shape=(batch_size, H, W, 1)) * sigma_z

    dt = 1.0 / num_steps

    for i in range(num_steps):
        t_val = i * dt
        t_net = tf.fill((batch_size, 1), t_val * t_embed_scale)

        if two_stage:
            if orog_bool:
                net_inputs = [x_t, t_net, X_coarse, orog_vec, unet_pred, doy]
            else:
                net_inputs = [x_t, t_net, X_coarse, unet_pred, doy]
        else:
            if orog_bool:
                net_inputs = [x_t, t_net, X_coarse, orog_vec, doy]
            else:
                net_inputs = [x_t, t_net, X_coarse, doy]

        v = flow_net(net_inputs, training=False)
        x_t = x_t + v * dt

    if two_stage:
        return unet_pred + x_t
    return x_t


# =============================================================================
# Sampler: AB2 with Adams-Moulton 2 Predictor-Corrector (for Flow Matching)
# =============================================================================
def sample_flow_ode_ab2pc(
    flow_net, X_coarse, orog_vec, doy, unet_pred,
    num_steps, batch_size, spatial_shape, sigma_z,
    orog_bool, two_stage=True, student_t_df=None,
):
    """
    Adams-Bashforth 2 / Adams-Moulton 2 predictor-corrector ODE solver
    for flow matching models.

    Per step:
      PREDICT (AB2 explicit):
          x*_{k+1} = x_k + dt * (3/2 * v_k  −  1/2 * v_{k-1})
      CORRECT (AM2 implicit, one Newton step):
          v*_{k+1} = v_theta(x*_{k+1}, t_{k+1})
          x_{k+1}  = x_k + dt/2 * (v_k + v*_{k+1})

    First step is bootstrapped with Euler (needs only one prior velocity).
    Compared to Euler this uses the same number of network evaluations
    (2 per step after bootstrap), but achieves 2nd-order accuracy on smooth
    trajectories.  The corrector pass re-evaluates at the predicted point,
    which substantially improves accuracy for curved flow paths.

    This is equivalent to the trapezoidal / Heun's method for the corrector,
    combined with AB2 for the predictor, giving a classic PC2 scheme.
    """
    H, W = spatial_shape
    t_embed_scale = 1000.0

    # Use the same seed/noise as Euler for a fair comparison
    if student_t_df is not None:
        x_t = sample_student_t((batch_size, H, W, 1), student_t_df, sigma_z)
    else:
        x_t = tf.random.normal(shape=(batch_size, H, W, 1)) * sigma_z

    dt = 1.0 / num_steps

    def _eval_v(x, t_val):
        t_net = tf.fill((batch_size, 1), t_val * t_embed_scale)
        if two_stage:
            if orog_bool:
                return flow_net([x, t_net, X_coarse, orog_vec, unet_pred, doy], training=False)
            return flow_net([x, t_net, X_coarse, unet_pred, doy], training=False)
        else:
            if orog_bool:
                return flow_net([x, t_net, X_coarse, orog_vec, doy], training=False)
            return flow_net([x, t_net, X_coarse, doy], training=False)

    v_prev = None  # v_{k-1}

    for k in range(num_steps):
        t_k = k * dt
        t_k1 = (k + 1) * dt

        # --- Evaluate velocity at current state ---
        v_k = _eval_v(x_t, t_k)

        if k == 0 or v_prev is None:
            # Bootstrap step 0: plain Euler predict, then correct with trapezoid
            x_pred = x_t + dt * v_k
        else:
            # AB2 predictor: 2nd-order explicit
            x_pred = x_t + dt * (1.5 * v_k - 0.5 * v_prev)

        # --- Corrector: Adams-Moulton 2 (trapezoidal) ---
        # Evaluate velocity at the predicted point
        v_pred = _eval_v(x_pred, t_k1)
        # Corrected update: average of current and predicted velocity
        x_t = x_t + 0.5 * dt * (v_k + v_pred)

        # Store v_k as v_prev for next AB2 step
        v_prev = v_k

    if two_stage:
        return unet_pred + x_t
    return x_t


def get_t_edm_scalings(sigma, nu=5.0, sigma_data=1.0):
    nu_factor = nu / (nu - 2.0)
    c_in = 1.0 / tf.sqrt(nu_factor * tf.square(sigma) + sigma_data ** 2)
    c_skip = (sigma_data ** 2) / (nu_factor * tf.square(sigma) + sigma_data ** 2)
    c_out = (sigma * sigma_data * tf.sqrt(nu_factor)) / tf.sqrt(
        nu_factor * tf.square(sigma) + sigma_data ** 2)
    c_noise = 0.25 * tf.math.log(sigma)
    return c_skip, c_out, c_in, c_noise


def sample_t_edm_heun(
    ema_net, X_coarse, orog_vec, doy,
    num_steps, batch_size, spatial_shape,
    orog_bool, nu=5.0, sigma_data=1.0,
):
    """Heun's 2nd-order solver for t-EDM direct model."""
    H, W = spatial_shape

    # Karras discretization schedule
    sigma_max, sigma_min, rho = 80.0, 0.002, 7.0
    step_indices = tf.range(num_steps, dtype=tf.float32)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
        sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = tf.concat([t_steps, [0.0]], axis=0)

    # Sample Student-t initial noise
    epsilon = tf.random.normal(shape=(batch_size, H, W, 1))
    chi2 = tf.random.gamma(shape=(batch_size, 1, 1, 1), alpha=nu / 2.0, beta=0.5)
    kappa = chi2 / nu
    t_noise = epsilon / tf.sqrt(kappa)

    x_next = t_steps[0] * t_noise

    for i in range(num_steps):
        t_i = t_steps[i]
        t_next_step = t_steps[i + 1]
        t_i_tensor = tf.fill((batch_size, 1, 1, 1), t_i)

        c_skip, c_out, c_in, c_noise = get_t_edm_scalings(t_i_tensor, nu, sigma_data)

        if orog_bool:
            dm_args = [x_next * c_in, tf.squeeze(c_noise), X_coarse, orog_vec, doy]
        else:
            dm_args = [x_next * c_in, tf.squeeze(c_noise), X_coarse, doy]

        F_theta = ema_net(dm_args, training=False)
        D_theta = (c_skip * x_next) + (c_out * F_theta)

        d_i = (x_next - D_theta) / t_i_tensor
        x_next_euler = x_next + (t_next_step - t_i) * d_i

        if t_next_step != 0:
            t_next_tensor = tf.fill((batch_size, 1, 1, 1), t_next_step)
            c_skip_n, c_out_n, c_in_n, c_noise_n = get_t_edm_scalings(
                t_next_tensor, nu, sigma_data)

            if orog_bool:
                dm_args_n = [x_next_euler * c_in_n, tf.squeeze(c_noise_n),
                             X_coarse, orog_vec, doy]
            else:
                dm_args_n = [x_next_euler * c_in_n, tf.squeeze(c_noise_n),
                             X_coarse, doy]

            F_theta_n = ema_net(dm_args_n, training=False)
            D_theta_n = (c_skip_n * x_next_euler) + (c_out_n * F_theta_n)
            d_i_n = (x_next_euler - D_theta_n) / t_next_tensor
            x_next = x_next + (t_next_step - t_i) * 0.5 * (d_i + d_i_n)
        else:
            x_next = x_next_euler

    return x_next


# =============================================================================
# Model loader dispatcher
# =============================================================================
def load_model_and_sampler(model_key, model_info, base_config, eval_data=None):
    """
    Load the model checkpoint(s) and return a callable sampler function.

    Parameters
    ----------
    eval_data : tuple (X_sub, y_sub, orog) or None
        If provided and sigma_z.npy is missing, used to estimate sigma_z
        from UNet residuals for residual flow matching models.

    Returns
    -------
    sampler : callable(X_coarse, orog_vec, doy, num_steps, batch_size) -> (B,H,W,1)
    model_name : str
    """
    model_dir = os.path.join(MODEL_BASE, model_info["dir"])
    model_type = model_info["type"]
    two_stage = model_info.get("two_stage", False)
    orog_bool = True  # all models use orog based on config

    input_shape = base_config["input_shape"]
    output_shape = base_config["output_shape"]
    n_filters = base_config["n_filters"]
    n_channels = base_config["n_input_channels"]
    n_output_channels = base_config["n_output_channels"]

    print(f"\n{'='*60}")
    print(f"Loading model: {model_key} ({model_type})")
    print(f"  Directory: {model_dir}")

    # ------------------------------------------------------------------
    # Residual DDPM (two-stage: UNet + diffusion)
    # ------------------------------------------------------------------
    if model_type == "residual_ddpm":
        # Load UNet
        unet_model = unet(input_shape, output_shape, n_filters[:], n_channels,
                          n_output_channels,
                          final_activation=tf.keras.layers.LeakyReLU(0.01),
                          orog_predictor=orog_bool)
        unet_ckpt = find_best_checkpoint(model_dir, "unet")
        print(f"  UNet checkpoint: {unet_ckpt}")
        unet_model.load_weights(unet_ckpt)

        # Load EMA diffusion
        ema_dm = build_diffusion_unet(input_shape, output_shape, n_filters[:],
                                       n_channels, orog_predictor=orog_bool)
        ema_ckpt = find_best_checkpoint(model_dir, "ema_generator")
        print(f"  EMA checkpoint: {ema_ckpt}")
        ema_dm.load_weights(ema_ckpt)

        scheduler = DiffusionSchedule(timesteps=1000, beta_start=1e-4, beta_end=0.02)

        def sampler(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            unet_args = [X_coarse, orog_vec, doy] if orog_bool else [X_coarse, doy]
            unet_pred = unet_model(unet_args, training=False)
            return sample_ddim(ema_dm, scheduler, X_coarse, orog_vec, doy,
                               unet_pred, num_steps, batch_size, (H, W),
                               orog_bool, two_stage=True)

        return {"ddim": sampler}, model_key

    # ------------------------------------------------------------------
    # Single-stage DDPM
    # ------------------------------------------------------------------
    elif model_type == "single_stage_ddpm":
        # Build using the same architecture as the training script (Doc 14):
        # build_diffusion_unet_single_stage — identical to build_diffusion_unet
        # but with inp_mean_hr removed.
        ema_dm = build_diffusion_unet_single_stage(
            input_shape, output_shape, n_filters[:], n_channels,
            orog_predictor=orog_bool)

        ema_ckpt = find_best_checkpoint(model_dir, "ema_generator")
        print(f"  EMA checkpoint: {ema_ckpt}")
        ema_dm.load_weights(ema_ckpt)

        scheduler = DiffusionSchedule(timesteps=1000, beta_start=1e-4, beta_end=0.02)

        def sampler(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            return sample_ddim(ema_dm, scheduler, X_coarse, orog_vec, doy,
                               None, num_steps, batch_size, (H, W),
                               orog_bool, two_stage=False)

        return {"ddim": sampler}, model_key

    # ------------------------------------------------------------------
    # t-EDM direct
    # ------------------------------------------------------------------
    elif model_type == "t_edm":
        # t-EDM direct uses the same 5-input architecture as single-stage DDPM:
        # [x_t, timestep, x_lr, orog, time_of_year] — no UNet prediction input.
        ema_dm = build_diffusion_unet_single_stage(
            input_shape, output_shape, n_filters[:], n_channels,
            orog_predictor=orog_bool)

        ema_ckpt = find_best_checkpoint(model_dir, "ema_generator")
        print(f"  EMA checkpoint: {ema_ckpt}")
        ema_dm.load_weights(ema_ckpt)

        nu = 5.0

        def sampler(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            return sample_t_edm_heun(ema_dm, X_coarse, orog_vec, doy,
                                      num_steps, batch_size, (H, W),
                                      orog_bool, nu=nu)

        return {"heun": sampler}, model_key

    # ------------------------------------------------------------------
    # Residual Flow Matching (two-stage)
    # ------------------------------------------------------------------
    elif model_type == "residual_flow":
        student_t_df = model_info.get("student_t_df", None)

        # Load UNet
        unet_model = unet(input_shape, output_shape, n_filters[:], n_channels,
                          n_output_channels,
                          final_activation=tf.keras.layers.LeakyReLU(0.01),
                          orog_predictor=orog_bool)
        unet_ckpt = find_best_checkpoint_flow(model_dir, "unet")
        print(f"  UNet checkpoint: {unet_ckpt}")
        unet_model.load_weights(unet_ckpt)

        # Load EMA flow net
        ema_flow = build_diffusion_unet(input_shape, output_shape, n_filters[:],
                                         n_channels, orog_predictor=orog_bool)
        ema_ckpt = find_best_checkpoint_flow(model_dir, "ema_flow_net")
        print(f"  EMA flow checkpoint: {ema_ckpt}")
        ema_flow.load_weights(ema_ckpt)

        sigma_z = load_sigma_z(model_dir)
        if sigma_z == 1.0 and eval_data is not None:
            X_sub, y_sub, orog_da = eval_data
            sigma_z = estimate_sigma_z_from_unet(
                unet_model, X_sub, y_sub, orog_da, orog_bool)

        def sampler_euler(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            unet_args = [X_coarse, orog_vec, doy] if orog_bool else [X_coarse, doy]
            unet_pred = unet_model(unet_args, training=False)
            return sample_flow_ode(ema_flow, X_coarse, orog_vec, doy, unet_pred,
                                    num_steps, batch_size, (H, W), sigma_z,
                                    orog_bool, two_stage=True,
                                    student_t_df=student_t_df)

        def sampler_ab2pc(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            unet_args = [X_coarse, orog_vec, doy] if orog_bool else [X_coarse, doy]
            unet_pred = unet_model(unet_args, training=False)
            return sample_flow_ode_ab2pc(ema_flow, X_coarse, orog_vec, doy, unet_pred,
                                          num_steps, batch_size, (H, W), sigma_z,
                                          orog_bool, two_stage=True,
                                          student_t_df=student_t_df)

        return {"euler": sampler_euler, "ab2pc": sampler_ab2pc}, model_key

    # ------------------------------------------------------------------
    # Single-stage Flow Matching
    # ------------------------------------------------------------------
    elif model_type == "single_stage_flow":
        student_t_df = model_info.get("student_t_df", None)

        # Build the single-stage flow UNet (no inp_mean_hr)
        ema_flow = build_flow_unet_ss(
            input_shape, output_shape, n_filters[:], n_channels,
            orog_predictor=orog_bool)

        ema_ckpt = find_best_checkpoint_flow(model_dir, "ema_flow_net")
        print(f"  EMA flow checkpoint: {ema_ckpt}")
        ema_flow.load_weights(ema_ckpt)

        sigma_z = load_sigma_z(model_dir)
        if sigma_z == 1.0 and eval_data is not None:
            X_sub, y_sub, orog_da = eval_data
            y_std = float(np.std(y_sub.values))
            sigma_z = y_std
            print(f"  sigma_z = {sigma_z:.6f} (estimated from target std)")

        def sampler_euler(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            return sample_flow_ode(ema_flow, X_coarse, orog_vec, doy, None,
                                    num_steps, batch_size, (H, W), sigma_z,
                                    orog_bool, two_stage=False,
                                    student_t_df=student_t_df)

        def sampler_ab2pc(X_coarse, orog_vec, doy, num_steps, batch_size):
            H, W = output_shape
            return sample_flow_ode_ab2pc(ema_flow, X_coarse, orog_vec, doy, None,
                                          num_steps, batch_size, (H, W), sigma_z,
                                          orog_bool, two_stage=False,
                                          student_t_df=student_t_df)

        return {"euler": sampler_euler, "ab2pc": sampler_ab2pc}, model_key

    elif model_type == "cpm_single_stage_flow":
        # CPM single-stage flow — different domain/shapes, load its own config.
        with open("/esi/project/niwa03712/group_shared/convection_permitting/convection_permitting/config/cpm_flow_config_daily.json") as _f:
            _cpm_cfg = json.load(_f)
        _isp = _cpm_cfg["input_shape"]
        _osp = _cpm_cfg["output_shape"]
        _nf  = _cpm_cfg["n_filters"]
        _nc  = _cpm_cfg["n_input_channels"]
        _cpm_model_dir = model_info.get("abs_dir", model_dir)
        ema_f = build_flow_unet_ss(_isp, _osp, _nf[:], _nc, orog_predictor=True)
        ema_f.load_weights(find_best_checkpoint(_cpm_model_dir, "ema_flow_net"))
        sz = load_sigma_z(_cpm_model_dir)
        print(f"  CPM sigma_z = {sz:.6f}")

        def sampler(X_c, orog_v, doy, n_steps, bs):
            return sample_flow_ab2pc(ema_f, X_c, orog_v, doy, None,
                                     n_steps, bs, tuple(_osp), sz,
                                     True, two_stage=False, student_t_df=None)
        return sampler, model_key

    else:
        raise ValueError(f"Unknown model type: {model_type}")


# =============================================================================
# Single-stage DDPM UNet builder (from Doc 14 training script)
# Identical to build_diffusion_unet but with inp_mean_hr removed.
# =============================================================================
def build_diffusion_unet_single_stage(
    input_size, resize_output, num_filters, num_channels,
    time_embed_dim=256, orog_predictor=True,
):
    """
    Identical to build_diffusion_unet (src/models_dm.py) except:
      REMOVED  inp_mean_hr and its FiLM conditioning layer.
      x0 = Concatenate([inp_res_hr_noise, inp_static_hr]) instead of
      x0 = Concatenate([inp_res_hr_noise, inp_static_hr, conditioned_unet_fields])

    Inputs (orog_predictor=True):
        [x_t (H,W,1), t (), x_lr (h,w,C), orog (H,W,1), time_of_year (1,)]
    Output:
        predicted noise ε_θ shape (H, W, 1)
    """
    inp_res_hr_noise = tf.keras.Input(
        shape=[resize_output[0], resize_output[1], 1], name="y_res_hr_noise")
    inp_lr = tf.keras.Input(
        shape=[input_size[0], input_size[1], num_channels], name="x_lr")
    inp_t = tf.keras.Input((), dtype=tf.int32, name="timestep")
    time_of_year = tf.keras.Input(shape=[1], name="time_input")

    if orog_predictor:
        inp_static_hr = tf.keras.Input(
            shape=[resize_output[0], resize_output[1], 1], name="static_hr")

    conditioned_large_scale_fields = TimeFilmLayer(
        num_channels=num_channels, hidden_dim=32,
        use_sinusoidal=True, max_period=365, name='time_film_a',
    )([inp_lr, time_of_year])

    if orog_predictor:
        x0 = tf.keras.layers.Concatenate(axis=-1)([inp_res_hr_noise, inp_static_hr])
    else:
        x0 = inp_res_hr_noise

    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, temp1 = down_block(x, 32, kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, temp2 = down_block(x, 64, kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, temp3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    x1 = res_block_initial(conditioned_large_scale_fields, [32], 5, [1, 1], "test123", attn_type="channel")
    x1 = res_block_initial(x1, [64], 7, [1, 1], "test11234", attn_type="None")
    x1 = res_block_initial(x1, [64], 5, [1, 1], "test1", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "test2", attn_type="None")

    concat_scales = tf.keras.layers.Concatenate(axis=-1)([x1, x])
    x = res_block_initial(concat_scales, [128], 3, [1, 1], "test3", attn_type="self")
    x = FiLMResidual(128)(x, temb)

    x = up_block(x, temp3, kernel_size=3, filters=128, i=0, concat=True, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, temp2, kernel_size=3, filters=64, i=2, concat=True, attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, temp1, kernel_size=3, filters=32, i=3, concat=True, attn_type="channel")
    x = FiLMResidual(32)(x, temb)

    output = res_block_initial(x, [32], 5, [1, 1], "output_convbbb12347", attn_type="None")
    out = tf.keras.layers.Conv2D(
        1, 5, padding="same", name="y_residual", activation="linear")(output)

    if orog_predictor:
        input_layers = [inp_res_hr_noise, inp_t, inp_lr, inp_static_hr, time_of_year]
    else:
        input_layers = [inp_res_hr_noise, inp_t, inp_lr, time_of_year]

    return tf.keras.Model(
        inputs=input_layers, outputs=out,
        name="single_stage_ddpm_linear_unet")


# =============================================================================
# Single-stage flow UNet builder (no inp_mean_hr)
# =============================================================================
def build_flow_unet_ss(
    input_size, resize_output, num_filters, num_channels,
    time_embed_dim=256, orog_predictor=True,
):
    """
    Velocity-predicting UNet for single-stage flow matching.
    Inputs: [x_t, timestep, x_lr, orog, time_of_year]
    No inp_mean_hr (UNet prediction) — that's the key difference.
    """
    inp_x_t = tf.keras.Input(
        shape=[resize_output[0], resize_output[1], 1], name="x_t")
    inp_lr = tf.keras.Input(
        shape=[input_size[0], input_size[1], num_channels], name="x_lr")
    inp_t = tf.keras.Input((), dtype=tf.int32, name="timestep")
    time_of_year = tf.keras.Input(shape=[1], name="time_input")

    if orog_predictor:
        inp_static_hr = tf.keras.Input(
            shape=[resize_output[0], resize_output[1], 1], name="static_hr")

    conditioned_lr = TimeFilmLayer(
        num_channels=num_channels, hidden_dim=32,
        use_sinusoidal=True, max_period=365, name="time_film_lr",
    )([inp_lr, time_of_year])

    if orog_predictor:
        x0 = tf.keras.layers.Concatenate(axis=-1)([inp_x_t, inp_static_hr])
    else:
        x0 = inp_x_t

    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, temp1 = down_block(x, 32, kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, temp2 = down_block(x, 64, kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, temp3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    x1 = res_block_initial(conditioned_lr, [32], 5, [1, 1], "ls_block1", attn_type="channel")
    x1 = res_block_initial(x1, [64], 7, [1, 1], "ls_block2", attn_type="None")
    x1 = res_block_initial(x1, [64], 5, [1, 1], "ls_block3", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "ls_block4", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "ls_block5", attn_type="channel")

    concat_scales = tf.keras.layers.Concatenate(axis=-1)([x1, x])
    x = res_block_initial(concat_scales, [128], 3, [1, 1], "merge_block", attn_type="self")
    x = FiLMResidual(128)(x, temb)

    x = up_block(x, temp3, kernel_size=3, filters=128, i=0, concat=True, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, temp2, kernel_size=3, filters=64, i=2, concat=True, attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, temp1, kernel_size=3, filters=32, i=3, concat=True, attn_type="channel")
    x = FiLMResidual(32)(x, temb)

    output = res_block_initial(x, [32], 5, [1, 1], "out_block", attn_type="None")
    out = tf.keras.layers.Conv2D(1, 5, padding="same", name="velocity",
                                  activation="linear")(output)

    if orog_predictor:
        input_layers = [inp_x_t, inp_t, inp_lr, inp_static_hr, time_of_year]
    else:
        input_layers = [inp_x_t, inp_t, inp_lr, time_of_year]

    return tf.keras.Model(inputs=input_layers, outputs=out,
                          name="single_stage_flow_unet")


# =============================================================================
# Main inference loop
# =============================================================================
def main():
    print("=" * 60)
    print("INFERENCE SCRIPT A: Sampling-Step Sweep")
    print(f"  N_DAYS    = {N_DAYS}")
    print(f"  N_MEMBERS = {N_MEMBERS}")
    print(f"  STEPS     = {STEP_COUNTS}")
    print("=" * 60)

    # Load data
    base_config = load_base_config()
    stacked_X, y, orog, base_config = load_eval_data(base_config)
    X_sub, y_sub = select_eval_subset(stacked_X, y, base_config, N_DAYS)

    n_days = X_sub.time.size
    print(f"\nEvaluation subset: {n_days} days")

    # Prepare tensors
    X_tensor = tf.cast(X_sub.values, tf.float32)
    doy_tensor = tf.cast(
        X_sub.time.dt.dayofyear.values.reshape(-1, 1), tf.float32
    )
    orog_vec = expand_orog(orog.values, n_days)
    y_true = y_sub.values  # (n_days, H, W) in log-space

    # Ground truth in mm/day
    y_true_mm = np.exp(y_true) - base_config.get("delta", 1.0)

    # all_results keys: (model_key, solver_key)
    all_results = {}

    for model_key, model_info in MODEL_REGISTRY.items():
        model_dir = os.path.join(MODEL_BASE, model_info["dir"])
        if not os.path.exists(model_dir):
            print(f"\n[SKIP] {model_key}: directory not found ({model_dir})")
            continue

        try:
            sampler_dict, name = load_model_and_sampler(
                model_key, model_info, base_config,
                eval_data=(X_sub, y_sub, orog),
            )
        except Exception as e:
            print(f"\n[SKIP] {model_key}: failed to load — {e}")
            continue

        # sampler_dict keys:
        #   flow models  → {"euler": fn, "ab2pc": fn}
        #   DDPM models  → {"ddim": fn}
        #   t-EDM        → {"heun": fn}
        is_flow = model_info["type"] in ("residual_flow", "single_stage_flow")
        solver_label = {
            "euler": "Euler",
            "ab2pc": "AB2-PC",
            "ddim":  "DDIM",
            "heun":  "Heun",
        }

        for solver_key, sampler in sampler_dict.items():
            label = solver_label.get(solver_key, solver_key)
            print(f"\n{'='*60}")
            print(f"  Model: {model_key} | Solver: {label}")

            model_results = {}

            for n_steps in STEP_COUNTS:
                print(f"\n    Steps={n_steps}: generating {N_MEMBERS} members...")
                t0 = time.perf_counter()

                members = []
                for m in range(N_MEMBERS):
                    # Same seed across solvers for fair comparison
                    tf.random.set_seed(m * 1000 + n_steps)
                    pred_log = sampler(X_tensor, orog_vec, doy_tensor,
                                       n_steps, n_days)
                    pred_mm = np.exp(pred_log.numpy()[:, :, :, 0]) - base_config.get("delta", 1.0)
                    pred_mm = np.clip(pred_mm, 0.0, None)
                    members.append(pred_mm)

                elapsed = time.perf_counter() - t0
                members = np.stack(members, axis=0)
                model_results[n_steps] = members

                ens_mean = members.mean(axis=0)
                rmse = np.sqrt(np.mean((ens_mean - y_true_mm) ** 2))
                ens_spread = members.std(axis=0).mean()
                print(f"      RMSE={rmse:.3f} | spread={ens_spread:.3f} | "
                      f"elapsed={elapsed:.1f}s")

            # Key is (model_key, solver_key)
            all_results[(model_key, solver_key)] = model_results

        # Clear GPU memory between models (not between solvers of same model)
        tf.keras.backend.clear_session()

    # ------------------------------------------------------------------
    # Save results as NetCDF
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Saving results...")

    rows = []
    for (model_key, solver_key), step_results in all_results.items():
        for n_steps, members in step_results.items():
            ds = xr.Dataset(
                {
                    "pr": (["member", "time", "lat", "lon"],
                           members.astype(np.float32)),
                    "pr_true": (["time", "lat", "lon"],
                                y_true_mm.astype(np.float32)),
                },
                coords={
                    "member": np.arange(N_MEMBERS),
                    "time": y_sub.time.values,
                },
                attrs={
                    "model": model_key,
                    "solver": solver_key,
                    "num_sampling_steps": n_steps,
                    "n_members": N_MEMBERS,
                    "description": (
                        f"Step-sweep: {model_key} [{solver_key}], "
                        f"{n_steps} steps, {N_MEMBERS} members"
                    ),
                },
            )
            fname = os.path.join(
                OUTPUT_DIR,
                f"step_sweep_{model_key}_steps{n_steps:03d}_{solver_key}.nc"
            )
            ds.to_netcdf(fname)
            print(f"  Saved: {fname}")

            ens_mean = members.mean(axis=0)
            rmse = np.sqrt(np.mean((ens_mean - y_true_mm) ** 2))
            mae = np.mean(np.abs(ens_mean - y_true_mm))
            spread = members.std(axis=0).mean()
            p99_bias = (
                np.percentile(ens_mean, 99) - np.percentile(y_true_mm, 99)
            )
            rows.append({
                "model": model_key,
                "solver": solver_key,
                "n_steps": n_steps,
                "rmse": rmse,
                "mae": mae,
                "ens_spread": spread,
                "p99_bias": p99_bias,
            })

    summary_df = pd.DataFrame(rows)
    summary_path = os.path.join(OUTPUT_DIR, "step_sweep_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary saved: {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()