"""
Multi-GCM Inference with Higher-Order ODE Solvers
===================================================
Runs inference for ALL generative models across multiple GCMs,
historical (1985-2014) and future (2070-2099) periods, 5 ensemble
members per model.

ODE Solvers:
  - Flow Matching: AB2 predictor-corrector (Adams-Bashforth 2 / Adams-Moulton 2)
  - DDPM models: DDIM deterministic sampler
  - t-EDM: Heun's 2nd-order method (Karras et al.)

Usage:
    python inference_multi_gcm.py [--n_members 5] [--n_steps 25]
"""

import os
import sys
import json
import re
import argparse
import time
import glob

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tqdm import tqdm
import datetime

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
parser = argparse.ArgumentParser(description="Multi-GCM inference")
parser.add_argument("--n_members", type=int, default=5)
parser.add_argument("--n_steps", type=int, default=25)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--output_dir", type=str,
                    default=os.path.join(MODEL_BASE, "gcm_inference_results"))
parser.add_argument("--dev", action="store_true",
                    help="Short dev run: 2 years per period")
args = parser.parse_args()

N_MEMBERS = args.n_members
N_STEPS = args.n_steps
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Time periods
if args.dev:
    HIST_PERIOD = slice("2003", "2004")
    FUTURE_PERIOD = slice("2088", "2089")
else:
    HIST_PERIOD = slice("1985", "2014")
    FUTURE_PERIOD = slice("2070", "2099")

# Training GCM — others are out-of-sample
TRAINING_GCM = "ACCESS-CM2"

# =============================================================================
# Model registry
# =============================================================================
MODEL_REGISTRY = {
    "StandardDDPM": {
        "dir": "StandardDDPM_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "residual_ddpm", "two_stage": True,
    },
    "SingleStageDDPM_Linear": {
        "dir": "SingleStageDDPM_Linear_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "single_stage_ddpm", "two_stage": False,
    },
    "ResidualFlowMatching": {
        "dir": "ResidualFlowMatching_pr_NZ_orogorog",
        "type": "residual_flow", "two_stage": True, "student_t_df": None,
    },
    "ResidualFlowMatching_df5": {
        "dir": "ResidualFlowMatching_pr_NZ_orogorog_df5.0",
        "type": "residual_flow", "two_stage": True, "student_t_df": 5.0,
    },

    "SingleStageFlow_Gaussian": {
        "dir": "SingleStageFlow_pr_NZ_orogorog_non_residual",
        "type": "single_stage_flow", "two_stage": False, "student_t_df": None,
    },
    "SingleStageFlow_tFlow": {
        "dir": "SingleStageFlow_pr_NZ_orogorog_df5.0_heavytails",
        "type": "single_stage_flow", "two_stage": False, "student_t_df": 5.0,
    },
    "CPMSingleStageFlow": {
        "abs_dir": "/esi/project/niwa03712/group_shared/convection_permitting/models/SingleStageFlow_pr_NZ_daily",
        "type": "cpm_single_stage_flow", "two_stage": False, "student_t_df": None,
    },
}


MODEL_REGISTRY = {
    "SingleStageDDPM_Linear": {
        "dir": "SingleStageDDPM_Linear_1000-0.0001-0.02_pr_NZ_orogorog",
        "type": "single_stage_ddpm", "two_stage": False,
    }
}


# =============================================================================
# Utilities
# =============================================================================
def _extract_epoch_number(filepath):
    basename = os.path.basename(filepath)
    match = re.search(r'epoch[_]?(\d+)', basename)
    return int(match.group(1)) if match else -1


def find_best_checkpoint(model_dir, prefix="ema_generator"):
    patterns = [
        os.path.join(model_dir, f"{prefix}_epoch_*.h5"),
        os.path.join(model_dir, f"{prefix}_epoch*.weights.h5"),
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


def sample_student_t(shape, df, sigma_z):
    df_f = tf.cast(df, tf.float32)
    z = tf.random.normal(shape=shape)
    batch_size = shape[0]
    chi2_shape = tf.stack([batch_size, 1, 1, 1])
    v = tf.random.gamma(shape=chi2_shape, alpha=df_f / 2.0, beta=0.5)
    return sigma_z * z / tf.sqrt(v / df_f)


def load_sigma_z(model_dir, default=1.0):
    sigma_path = os.path.join(model_dir, "sigma_z.npy")
    if os.path.exists(sigma_path):
        val = float(np.load(sigma_path))
        print(f"  sigma_z = {val:.6f} (from file)")
        return val
    print(f"  sigma_z = {default:.6f} (default)")
    return default


def estimate_sigma_z_from_unet(unet_model, X_vals, y_vals, orog_vals, orog_bool):
    """Estimate sigma_z = std(y_true - UNet(X)) on a small sample."""
    n = min(64, X_vals.shape[0])
    X_t = tf.cast(X_vals[:n], tf.float32)
    doy_t = tf.cast(np.arange(1, n + 1).reshape(-1, 1), tf.float32)
    orog_v = expand_orog(orog_vals, n)
    unet_args = [X_t, orog_v, doy_t] if orog_bool else [X_t, doy_t]
    unet_pred = unet_model(unet_args, training=False)
    y_t = tf.cast(y_vals[:n], tf.float32)
    if len(y_t.shape) == 3:
        y_t = tf.expand_dims(y_t, -1)
    sigma = float(tf.math.reduce_std(y_t - unet_pred).numpy())
    print(f"  sigma_z = {sigma:.6f} (estimated from UNet residuals)")
    return sigma


# =============================================================================
# ODE Solvers
# =============================================================================

def sample_flow_ab2pc(
        flow_net, X_coarse, orog_vec, doy, unet_pred,
        num_steps, batch_size, spatial_shape, sigma_z,
        orog_bool, two_stage=True, student_t_df=None,
):
    """
    Adams-Bashforth 2 / Adams-Moulton 2 predictor-corrector ODE solver.

    Per step:
      PREDICT (AB2):  x* = x_k + dt*(3/2*v_k - 1/2*v_{k-1})
      CORRECT (AM2):  v* = v_theta(x*, t_{k+1})
                      x_{k+1} = x_k + dt/2*(v_k + v*)

    First step bootstrapped with Euler predict + trapezoidal correct.
    2 network evaluations per step (same as Heun), 2nd-order accuracy.
    """
    H, W = spatial_shape
    t_embed_scale = 1000.0
    dt = 1.0 / num_steps

    if student_t_df is not None:
        x_t = sample_student_t((batch_size, H, W, 1), student_t_df, sigma_z)
    else:
        x_t = tf.random.normal(shape=(batch_size, H, W, 1)) * sigma_z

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

    v_prev = None

    for k in range(num_steps):
        t_k = k * dt
        t_k1 = (k + 1) * dt

        v_k = _eval_v(x_t, t_k)

        if k == 0 or v_prev is None:
            x_pred = x_t + dt * v_k
        else:
            x_pred = x_t + dt * (1.5 * v_k - 0.5 * v_prev)

        v_pred = _eval_v(x_pred, t_k1)
        x_t = x_t + 0.5 * dt * (v_k + v_pred)

        v_prev = v_k

    if two_stage:
        return unet_pred + x_t
    return x_t


def sample_ddim(
        ema_net, scheduler, X_coarse, orog_vec, doy, unet_pred,
        num_steps, batch_size, spatial_shape, orog_bool, two_stage=True,
):
    """DDIM deterministic sampler for DDPM models."""
    H, W = spatial_shape
    x_t = tf.random.normal(shape=(batch_size, H, W, 1))
    timesteps = tf.cast(
        tf.linspace(scheduler.timesteps - 1, 0, num_steps), tf.int32)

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
        ab_t = scheduler.alpha_bar[t]
        ab_next = scheduler.alpha_bar[t_next]
        x0 = (x_t - tf.sqrt(1.0 - ab_t) * eps_t) / tf.sqrt(ab_t)
        if two_stage:
            x0 = tf.clip_by_value(x0, -5.0, 5.0)
        else:
            x0 = tf.clip_by_value(x0, -5.0, 7.5)
        x_t = tf.sqrt(ab_next) * x0 + tf.sqrt(1.0 - ab_next) * eps_t

    if two_stage:
        return unet_pred + x_t
    return x_t


def sample_t_edm_heun(
        ema_net, X_coarse, orog_vec, doy,
        num_steps, batch_size, spatial_shape,
        orog_bool, nu=5.0, sigma_data=1.0,
):
    """Heun's 2nd-order solver for t-EDM direct model."""
    H, W = spatial_shape
    sigma_max, sigma_min, rho = 80.0, 0.002, 7.0
    step_indices = tf.range(num_steps, dtype=tf.float32)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (
            sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = tf.concat([t_steps, [0.0]], axis=0)

    nu_factor = nu / (nu - 2.0)

    def _scalings(sigma):
        c_in = 1.0 / tf.sqrt(nu_factor * tf.square(sigma) + sigma_data ** 2)
        c_skip = (sigma_data ** 2) / (nu_factor * tf.square(sigma) + sigma_data ** 2)
        c_out = (sigma * sigma_data * tf.sqrt(nu_factor)) / tf.sqrt(
            nu_factor * tf.square(sigma) + sigma_data ** 2)
        c_noise = 0.25 * tf.math.log(sigma)
        return c_skip, c_out, c_in, c_noise

    # Sample Student-t initial noise
    epsilon = tf.random.normal(shape=(batch_size, H, W, 1))
    chi2 = tf.random.gamma(shape=(batch_size, 1, 1, 1), alpha=nu / 2.0, beta=0.5)
    x_next = t_steps[0] * epsilon / tf.sqrt(chi2 / nu)

    for i in range(num_steps):
        t_i = t_steps[i]
        t_next_step = t_steps[i + 1]
        t_i_4d = tf.fill((batch_size, 1, 1, 1), t_i)
        c_skip, c_out, c_in, c_noise = _scalings(t_i_4d)

        if orog_bool:
            dm_args = [x_next * c_in, tf.squeeze(c_noise), X_coarse, orog_vec, doy]
        else:
            dm_args = [x_next * c_in, tf.squeeze(c_noise), X_coarse, doy]

        D_theta = c_skip * x_next + c_out * ema_net(dm_args, training=False)
        d_i = (x_next - D_theta) / t_i_4d
        x_euler = x_next + (t_next_step - t_i) * d_i

        if t_next_step != 0:
            t_n_4d = tf.fill((batch_size, 1, 1, 1), t_next_step)
            cs2, co2, ci2, cn2 = _scalings(t_n_4d)
            if orog_bool:
                args2 = [x_euler * ci2, tf.squeeze(cn2), X_coarse, orog_vec, doy]
            else:
                args2 = [x_euler * ci2, tf.squeeze(cn2), X_coarse, doy]
            D2 = cs2 * x_euler + co2 * ema_net(args2, training=False)
            d_i2 = (x_euler - D2) / t_n_4d
            x_next = x_next + (t_next_step - t_i) * 0.5 * (d_i + d_i2)
        else:
            x_next = x_euler

    return x_next


# =============================================================================
# Architecture builders
# =============================================================================

def build_diffusion_unet_single_stage(
        input_size, resize_output, num_filters, num_channels,
        time_embed_dim=256, orog_predictor=True,
):
    """Single-stage DDPM/t-EDM UNet (no inp_mean_hr). From training script."""
    inp = tf.keras.Input(shape=[resize_output[0], resize_output[1], 1], name="y_res_hr_noise")
    inp_lr = tf.keras.Input(shape=[input_size[0], input_size[1], num_channels], name="x_lr")
    inp_t = tf.keras.Input((), dtype=tf.int32, name="timestep")
    toy = tf.keras.Input(shape=[1], name="time_input")
    if orog_predictor:
        inp_s = tf.keras.Input(shape=[resize_output[0], resize_output[1], 1], name="static_hr")

    clsf = TimeFilmLayer(num_channels=num_channels, hidden_dim=32,
                         use_sinusoidal=True, max_period=365, name='time_film_a')([inp_lr, toy])
    x0 = tf.keras.layers.Concatenate(axis=-1)([inp, inp_s]) if orog_predictor else inp

    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, t1 = down_block(x, 32, kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, t2 = down_block(x, 64, kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, t3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    x1 = res_block_initial(clsf, [32], 5, [1, 1], "test123", attn_type="channel")
    x1 = res_block_initial(x1, [64], 7, [1, 1], "test11234", attn_type="None")
    x1 = res_block_initial(x1, [64], 5, [1, 1], "test1", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "test2", attn_type="None")

    x = res_block_initial(tf.keras.layers.Concatenate(axis=-1)([x1, x]),
                          [128], 3, [1, 1], "test3", attn_type="self")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, t3, kernel_size=3, filters=128, i=0, concat=True, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, t2, kernel_size=3, filters=64, i=2, concat=True, attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, t1, kernel_size=3, filters=32, i=3, concat=True, attn_type="channel")
    x = FiLMResidual(32)(x, temb)
    output = res_block_initial(x, [32], 5, [1, 1], "output_convbbb12347", attn_type="None")
    out = tf.keras.layers.Conv2D(1, 5, padding="same", name="y_residual", activation="linear")(output)

    ins = [inp, inp_t, inp_lr, inp_s, toy] if orog_predictor else [inp, inp_t, inp_lr, toy]
    return tf.keras.Model(inputs=ins, outputs=out, name="ss_ddpm_unet")


def build_flow_unet_ss(
        input_size, resize_output, num_filters, num_channels,
        time_embed_dim=256, orog_predictor=True,
):
    """Single-stage flow matching UNet (5 extra res blocks in LS branch)."""
    inp = tf.keras.Input(shape=[resize_output[0], resize_output[1], 1], name="x_t")
    inp_lr = tf.keras.Input(shape=[input_size[0], input_size[1], num_channels], name="x_lr")
    inp_t = tf.keras.Input((), dtype=tf.int32, name="timestep")
    toy = tf.keras.Input(shape=[1], name="time_input")
    if orog_predictor:
        inp_s = tf.keras.Input(shape=[resize_output[0], resize_output[1], 1], name="static_hr")

    clr = TimeFilmLayer(num_channels=num_channels, hidden_dim=32,
                        use_sinusoidal=True, max_period=365, name="time_film_lr")([inp_lr, toy])
    x0 = tf.keras.layers.Concatenate(axis=-1)([inp, inp_s]) if orog_predictor else inp

    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, t1 = down_block(x, 32, kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, t2 = down_block(x, 64, kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, t3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    x1 = res_block_initial(clr, [32], 5, [1, 1], "ls_block1", attn_type="channel")
    x1 = res_block_initial(x1, [64], 7, [1, 1], "ls_block2", attn_type="None")
    x1 = res_block_initial(x1, [64], 5, [1, 1], "ls_block3", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "ls_block4", attn_type="None")
    x1 = res_block_initial(x1, [128], 3, [1, 1], "ls_block5", attn_type="channel")

    x = res_block_initial(tf.keras.layers.Concatenate(axis=-1)([x1, x]),
                          [128], 3, [1, 1], "merge_block", attn_type="self")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, t3, kernel_size=3, filters=128, i=0, concat=True, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, t2, kernel_size=3, filters=64, i=2, concat=True, attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, t1, kernel_size=3, filters=32, i=3, concat=True, attn_type="channel")
    x = FiLMResidual(32)(x, temb)
    output = res_block_initial(x, [32], 5, [1, 1], "out_block", attn_type="None")
    out = tf.keras.layers.Conv2D(1, 5, padding="same", name="velocity", activation="linear")(output)

    ins = [inp, inp_t, inp_lr, inp_s, toy] if orog_predictor else [inp, inp_t, inp_lr, toy]
    return tf.keras.Model(inputs=ins, outputs=out, name="ss_flow_unet")


# =============================================================================
# Model loader
# =============================================================================
def load_model_and_sampler(model_key, model_info, base_config, calib_data=None):
    model_dir = os.path.join(MODEL_BASE, model_info["dir"])
    model_type = model_info["type"]
    two_stage = model_info.get("two_stage", False)
    orog_bool = True

    isp = base_config["input_shape"]
    osp = base_config["output_shape"]
    nf = base_config["n_filters"]
    nc = base_config["n_input_channels"]
    noc = base_config["n_output_channels"]

    print(f"\n{'=' * 60}")
    print(f"Loading: {model_key} ({model_type})")
    print(f"  Dir: {model_dir}")

    if model_type == "residual_ddpm":
        unet_m = unet(isp, osp, nf[:], nc, noc,
                      final_activation=tf.keras.layers.LeakyReLU(0.01),
                      orog_predictor=orog_bool)
        unet_m.load_weights(find_best_checkpoint(model_dir, "unet"))
        ema_dm = build_diffusion_unet(isp, osp, nf[:], nc, orog_predictor=orog_bool)
        ema_dm.load_weights(find_best_checkpoint(model_dir, "ema_generator"))
        sched = DiffusionSchedule(timesteps=1000, beta_start=1e-4, beta_end=0.02)

        def sampler(X_c, orog_v, doy, n_steps, bs):
            up = unet_m([X_c, orog_v, doy], training=False)
            return sample_ddim(ema_dm, sched, X_c, orog_v, doy, up,
                               n_steps, bs, tuple(osp), orog_bool, two_stage=True)

        return sampler, model_key

    elif model_type == "single_stage_ddpm":
        ema_dm = build_diffusion_unet_single_stage(isp, osp, nf[:], nc, orog_predictor=orog_bool)
        ema_dm.load_weights(find_best_checkpoint(model_dir, "ema_generator"))
        sched = DiffusionSchedule(timesteps=1000, beta_start=1e-4, beta_end=0.02)

        def sampler(X_c, orog_v, doy, n_steps, bs):
            return sample_ddim(ema_dm, sched, X_c, orog_v, doy, None,
                               n_steps, bs, tuple(osp), orog_bool, two_stage=False)

        return sampler, model_key

    elif model_type == "t_edm":
        ema_dm = build_diffusion_unet_single_stage(isp, osp, nf[:], nc, orog_predictor=orog_bool)
        ema_dm.load_weights(find_best_checkpoint(model_dir, "ema_generator"))

        def sampler(X_c, orog_v, doy, n_steps, bs):
            return sample_t_edm_heun(ema_dm, X_c, orog_v, doy,
                                     n_steps, bs, tuple(osp), orog_bool, nu=5.0)

        return sampler, model_key

    elif model_type == "residual_flow":
        st_df = model_info.get("student_t_df", None)
        unet_m = unet(isp, osp, nf[:], nc, noc,
                      final_activation=tf.keras.layers.LeakyReLU(0.01),
                      orog_predictor=orog_bool)
        unet_m.load_weights(find_best_checkpoint(model_dir, "unet"))
        ema_f = build_diffusion_unet(isp, osp, nf[:], nc, orog_predictor=orog_bool)
        ema_f.load_weights(find_best_checkpoint(model_dir, "ema_flow_net"))
        sz = load_sigma_z(model_dir)
        if sz == 1.0 and calib_data is not None:
            X_c, y_c, orog_c = calib_data
            sz = estimate_sigma_z_from_unet(unet_m, X_c, y_c, orog_c, orog_bool)

        def sampler(X_c, orog_v, doy, n_steps, bs):
            up = unet_m([X_c, orog_v, doy], training=False)
            return sample_flow_ab2pc(ema_f, X_c, orog_v, doy, up,
                                     n_steps, bs, tuple(osp), sz,
                                     orog_bool, two_stage=True, student_t_df=st_df)

        return sampler, model_key

    elif model_type == "single_stage_flow":
        st_df = model_info.get("student_t_df", None)
        ema_f = build_flow_unet_ss(isp, osp, nf[:], nc, orog_predictor=orog_bool)
        ema_f.load_weights(find_best_checkpoint(model_dir, "ema_flow_net"))
        sz = load_sigma_z(model_dir)
        if sz == 1.0 and calib_data is not None:
            _, y_c, _ = calib_data
            sz = float(np.std(y_c))
            print(f"  sigma_z = {sz:.6f} (from target std)")

        def sampler(X_c, orog_v, doy, n_steps, bs):
            return sample_flow_ab2pc(ema_f, X_c, orog_v, doy, None,
                                     n_steps, bs, tuple(osp), sz,
                                     orog_bool, two_stage=False, student_t_df=st_df)

        return sampler, model_key

    elif model_type == "cpm_single_stage_flow":
        # CPM single-stage flow — different domain/shapes, load its own config.
        with open(
                "/esi/project/niwa03712/group_shared/convection_permitting/convection_permitting/config/cpm_flow_config_daily.json") as _f:
            _cpm_cfg = json.load(_f)
        _isp = _cpm_cfg["input_shape"]
        _osp = _cpm_cfg["output_shape"]
        _nf = _cpm_cfg["n_filters"]
        _nc = _cpm_cfg["n_input_channels"]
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
# Data loading for multi-GCM inference
# =============================================================================
def load_inference_data(config):
    """Load predictor + target data with GCM dimension intact."""
    X = xr.open_dataset(config["train_x"])
    y = xr.open_dataset(config["train_y"])[["pr"]]

    # Normalization stats
    means = xr.open_dataset(config["mean"])
    stds = xr.open_dataset(config["std"])

    orog = prepare_static_fields(config)

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    return X, y, means, stds, orog


def preprocess_gcm_data(X_gcm, y_gcm, means, stds, orog, config):
    """Normalize and prepare a single GCM's data."""
    var_names = config["var_names"]
    X_norm = (X_gcm[var_names] - means[var_names].mean()) / stds[var_names].mean()
    stacked_X = xr.concat([X_norm[v] for v in var_names], dim="channel")
    stacked_X['channel'] = var_names

    # Align times
    common = stacked_X.time.to_index().intersection(y_gcm.time.to_index())
    stacked_X = stacked_X.sel(time=common)
    y_aligned = y_gcm.sel(time=common)

    # Crop to match training domain
    stacked_X = stacked_X.isel(lat=slice(0, 21), lon=slice(4, 25)).transpose(
        "time", "lat", "lon", "channel")
    y_aligned = y_aligned.pr.isel(lat=slice(4, None), lon=slice(3, 171))
    orog_crop = orog.isel(lat=slice(4, None), lon=slice(3, 171))

    return stacked_X, y_aligned, orog_crop


# =============================================================================
# Batched prediction loop
# =============================================================================
def predict_period(sampler, X_period, orog_vals, n_steps, batch_size,
                   n_members, delta=1.0):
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

        for b in tqdm(range(n_full), desc=f"  M{m + 1} batches", leave=False):
            sl = slice(b * batch_size, (b + 1) * batch_size)
            X_b = tf.cast(X_vals[sl], tf.float32)
            doy_b = tf.cast(doy_vals[sl].reshape(-1, 1), tf.float32)
            orog_b = expand_orog(orog_vals, batch_size)
            pred = sampler(X_b, orog_b, doy_b, n_steps, batch_size)
            pr_mm = np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, None)
            preds.append(pr_mm)

        if remainder > 0:
            sl = slice(n_time - remainder, n_time)
            X_b = tf.cast(X_vals[sl], tf.float32)
            doy_b = tf.cast(doy_vals[sl].reshape(-1, 1), tf.float32)
            orog_b = expand_orog(orog_vals, remainder)
            pred = sampler(X_b, orog_b, doy_b, n_steps, remainder)
            pr_mm = np.clip(np.exp(pred.numpy()[:, :, :, 0]) - delta, 0.0, None)
            preds.append(pr_mm)

        members.append(np.concatenate(preds, axis=0))

    return np.stack(members, axis=0)  # (n_members, T, H, W)


# =============================================================================
# Main
# =============================================================================
def main():
    print("=" * 60)
    print("MULTI-GCM INFERENCE")
    print(f"  N_MEMBERS = {N_MEMBERS}")
    print(f"  N_STEPS   = {N_STEPS} (AB3 for flow, DDIM for DDPM, Heun for t-EDM)")
    print(f"  HIST      = {HIST_PERIOD}")
    print(f"  FUTURE    = {FUTURE_PERIOD}")
    print("=" * 60)

    # Load base config and data

    # Loop over models
    for model_key, model_info in MODEL_REGISTRY.items():
        model_dir = os.path.join(MODEL_BASE, model_info["dir"])
        with open(f'{model_dir}/config_info.json') as f:
            base_config = json.load(f)

        X_all, y_all, means, stds, orog_raw = load_inference_data(base_config)

        gcm_list = list(X_all.GCM.values)
        print(f"\nAvailable GCMs: {gcm_list}")
        print(f"Training GCM: {TRAINING_GCM}")
        oos_gcms = [g for g in gcm_list if g != TRAINING_GCM]
        print(f"Out-of-sample GCMs: {oos_gcms}")

        # ── Skip model entirely if every expected output file already exists ──
        # Checked here (before expensive model loading) to avoid GPU memory
        # allocation for models whose inference is already complete.
        expected_files = [
            os.path.join(OUTPUT_DIR, f"{model_key}_{gcm}_{period}_{N_MEMBERS}mem.nc")
            for gcm in gcm_list
            for period in ("hist", "future")
        ]
        missing_files = [f for f in expected_files if not os.path.exists(f)]
        if not missing_files:
            print(f"[SKIP] {model_key}: all {len(expected_files)} output files already exist")
            continue
        print(f"[INFO] {model_key}: {len(missing_files)}/{len(expected_files)} files to generate")

        # Calibration data: use training GCM historical for sigma_z estimation
        X_cal_gcm = X_all.sel(GCM=TRAINING_GCM)
        y_cal_gcm = y_all.sel(GCM=TRAINING_GCM)
        y_cal_gcm['time'] = pd.to_datetime(y_cal_gcm.time.dt.strftime("%Y-%m-%d"))
        X_cal_gcm['time'] = pd.to_datetime(X_cal_gcm.time.dt.strftime("%Y-%m-%d"))
        stacked_cal, y_cal, orog_crop = preprocess_gcm_data(
            X_cal_gcm, y_cal_gcm, means, stds, orog_raw, base_config)

        # Log-transform calibration targets
        y_cal_log = np.log(y_cal.values * 86400 + 1)
        calib_data = (stacked_cal.values[:64], y_cal_log[:64], orog_crop.values)

        if not os.path.exists(model_dir):
            print(f"\n[SKIP] {model_key}: directory not found")
            continue

        try:
            sampler, _ = load_model_and_sampler(
                model_key, model_info, base_config, calib_data=calib_data)
        except Exception as e:
            print(f"\n[SKIP] {model_key}: {e}")
            continue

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

            # Also prepare ground truth in mm/day
            y_true_mm = y_aligned.values * 86400  # kg/m2/s -> mm/day

            for period_name, period_slice in [("hist", HIST_PERIOD), ("future", FUTURE_PERIOD)]:
                out_fname = os.path.join(
                    OUTPUT_DIR,
                    f"{model_key}_{gcm}_{period_name}_{N_MEMBERS}mem.nc"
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
                    sampler, X_period, orog_c.values,
                    N_STEPS, BATCH_SIZE, N_MEMBERS, delta=1.0)

                elapsed = time.perf_counter() - t0
                print(f"    Elapsed: {elapsed:.1f}s")

                # Ground truth for this period
                y_true_period = y_period.values * 86400

                # Save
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
                        "model": model_key,
                        "gcm": gcm,
                        "period": period_name,
                        "n_members": N_MEMBERS,
                        "n_steps": N_STEPS,
                        "solver": "AB2-PC" if "flow" in model_info["type"].lower() else (
                            "Heun" if model_info["type"] == "t_edm" else "DDIM"),
                        "is_out_of_sample": str(is_oos),
                        "training_gcm": TRAINING_GCM,
                        "creation_date": datetime.datetime.utcnow().strftime("%Y-%m-%d"),
                    },
                )
                ds.to_netcdf(out_fname)
                print(f"    Saved: {out_fname}")

        # Clear GPU memory
        tf.keras.backend.clear_session()

    print("\n[INFO] All inference complete.")


if __name__ == "__main__":
    main()