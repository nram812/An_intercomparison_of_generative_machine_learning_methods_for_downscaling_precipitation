"""
Residual Flow Matching for Precipitation Downscaling
with Heavy-Tailed Student-t Prior (t-Flow)
=====================================================
References:
  - Lipman et al. 2022 "Flow Matching for Generative Modeling"
    https://arxiv.org/abs/2210.02747
  - Liu et al. 2022 "Flow Straight and Fast: Learning to Generate and
    Transfer Data with Rectified Flow" https://arxiv.org/abs/2209.03003
  - Albergo & Vanden-Eijnden 2022 "Building Normalizing Flows with
    Stochastic Interpolants" https://arxiv.org/abs/2209.15571
  - Pandey et al. 2024 "Heavy-Tailed Diffusion Models" (t-Flow)
    https://arxiv.org/abs/2410.14171

Architecture overview
---------------------
  UNet (encoder) : deterministic initial prediction  E_y = UNet(X_coarse)
  FlowNet        : velocity-predicting UNet that corrects E_y's residual
  EMA FlowNet    : exponential moving average copy used at inference

Training objective (Flow Matching with Student-t prior)
--------------------------------------------------------
  x1 = target residual  = y_true - E_y
  x0 = Student-t noise  ~ t_df(0, sigma_z * I)

  Student-t sampling (Pandey et al. 2024):
      z ~ N(0, I),  v ~ Chi2(df)
      x0 = sigma_z * z / sqrt(v / df)

  Straight-line interpolant (unchanged from Gaussian flow):
      x_t = (1 - t) * x0  +  t * x1          t ~ Uniform(0, 1)

  Ground-truth velocity (constant along the path, unchanged):
      v* = x1 - x0

  Loss (unchanged):
      L = E[ || v_theta(x_t, t, cond) - v* ||^2 ]

  Key insight: the interpolation, velocity target, and ODE integration
  are mathematically identical to Gaussian flow matching. Only x0 is
  drawn from a heavier-tailed distribution, which improves coverage of
  extreme precipitation residuals.

Inference (ODE integration, unchanged)
----------------------------------------
  Start from x0 ~ t_df(0, sigma_z * I)
  Euler steps from t = 0 → 1:
      x_{t+dt} = x_t + v_theta(x_t, t, cond) * dt
  Final sample: y_pred = E_y + x_1
"""

# =============================================================================
# Imports
# =============================================================================
import os
import sys
import json
import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import xarray as xr
from tqdm import tqdm
from dask.diagnostics import ProgressBar

import tensorflow as tf
import tensorflow.keras as keras
import tensorflow.keras.layers as layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback

AUTOTUNE = tf.data.experimental.AUTOTUNE

# =============================================================================
# Project-specific imports  (same as your original scripts)
# =============================================================================
CONFIG_FILE = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM/dm_config.json"
)
SRC_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/"
    r"DeltaDDPM"
)
sys.path.append(SRC_DIR)

from src.layers import *
from src.process_input_training_data import *
from src.models_dm import *
from src.dm import GeneratorCheckpoint, DiscriminatorCheckpoint
from src.models_dm import build_diffusion_unet


# =============================================================================
# 1.  Configuration
# =============================================================================

def load_config(config_file: str) -> dict:
    with open(config_file, "r") as f:
        config = json.load(f)

    # ---- Flow Matching hyperparameters ----
    config["model_name"]      = "ResidualFlowMatching_heavytails"
    config["batch_size"]      = 16
    config["epochs"]          = 250
    config["ema_decay"]       = 0.985

    # Adaptive noise: EMA learning rate for sigma_z (tracks UNet RMSE)
    config["beta_ema_sigma"]  = 0.01

    # Regularisation weight on the residual magnitude
    config["lambda_reg"]      = 0.25

    # Number of Euler ODE steps at inference (vs 1000 for DDPM)
    config["num_ode_steps"]   = 50

    # Time-embedding range: scale t ∈ [0,1] → [0, T_embed] to reuse
    # existing sinusoidal embeddings trained with integer timesteps.
    config["t_embed_scale"]   = 1000.0
    config["use_gan_loss_constraints"] = False
    # ---- Student-t prior (t-Flow, Pandey et al. 2024) ----
    # Degrees of freedom for the Student-t base distribution.
    # Lower values = heavier tails = better coverage of extreme residuals.
    # Gaussian limit as df → ∞. Recommended range for precipitation: 3–10.
    # Set to a large number (e.g. 1000) to approximate Gaussian behaviour.
    config["student_t_df"]    = 5.0

    # Build a unique run name
    orog_tag  = config.get("orog_fields", "none")
    region    = config.get("region", "unknown")
    varname   = config["output_varname"]
    config["model_name"] = (
        f'ResidualFlowMatching_{varname}_{region}_orog{orog_tag}_df{config["student_t_df"]}_heavytails'
    )

    out_dir = f'{config["output_folder"]}/{config["model_name"]}'
    os.makedirs(out_dir, exist_ok=True)

    return config


# =============================================================================
# 2.  Data Loading & Preprocessing
# =============================================================================

def load_and_preprocess(config: dict):
    """
    Mirrors your original data-loading block, extracted into a function
    for clarity.  Returns stacked_X, y (xarray), orog (xarray),
    output_means, output_stds.
    """
    stacked_X, y, orog, config = preprocess_input_data(config)

    # Normalise orography axis labels
    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    output_means = xr.open_dataset(config["means_output"])
    output_stds  = xr.open_dataset(config["stds_output"])

    output_varname = config["output_varname"]

    # Log-transform precipitation (same as your original)
    if output_varname == "pr":
        config["delta"]            = 1
        conversion_factor          = 86400
        config["conversion_factor"] = conversion_factor
        if config["norm"] == "log":
            y = np.log(y * conversion_factor + config["delta"])

    # Align time axes
    common_times = stacked_X.time.to_index().intersection(y.time.to_index())
    stacked_X    = stacked_X.sel(time=common_times)
    y            = y.sel(time=common_times).to_dataset()

    # Transpose to canonical shape
    try:
        try:
            y         = y[[output_varname]].transpose("time", "lat", "lon")
            stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")
        except Exception:
            try:
                y         = y[[output_varname]].drop_vars("bnds").transpose("time", "lat", "lon")
                stacked_X = stacked_X.drop_vars("bnds").transpose("time", "lat", "lon", "channel")
            except Exception:
                y         = y[[output_varname]].drop_vars("bnds").transpose("time", "lat", "lon")
                stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")
    except Exception:
        y         = y[[output_varname]].transpose("time", "y", "x")
        stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")

    # Eagerly load into memory
    with ProgressBar():
        y         = y.load()
        stacked_X = stacked_X.load()

    return stacked_X, y, orog, output_means, output_stds, config


# =============================================================================
# 3.  TF Dataset helpers
# =============================================================================

def build_tf_datasets(stacked_X, y, config: dict):
    """
    Split data into train / validation tf.data.Dataset objects.
    Validation = last 3 years (same convention as your originals).
    """
    BATCH_SIZE     = int(config["batch_size"])
    output_varname = config["output_varname"]

    start_time    = stacked_X.time.min()
    end_time_full = stacked_X.time.max()

    # Training window: everything except last 3 years
    end_time_train = end_time_full - pd.Timedelta(
        days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1
    )

    train_size  = stacked_X.sel(time=slice(start_time, end_time_train)).time.size
    eval_times  = BATCH_SIZE * (train_size // BATCH_SIZE)

    dist_options = tf.data.Options()
    dist_options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.DATA
    )

    train_data = create_dataset(
        y[output_varname].sel(time=slice(start_time, end_time_train)),
        stacked_X.sel(time=slice(start_time, end_time_train)),
        eval_times,
    )
    train_data = (
        train_data.with_options(dist_options)
        .batch(BATCH_SIZE)
        .shuffle(16)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Validation window: last 3 years
    start_time_val = end_time_full - pd.Timedelta(
        days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1
    )
    val_size       = stacked_X.sel(time=slice(start_time_val, end_time_full)).time.size
    val_eval_times = BATCH_SIZE * (val_size // BATCH_SIZE)

    val_data = create_dataset(
        y[output_varname].sel(time=slice(start_time_val, end_time_full)),
        stacked_X.sel(time=slice(start_time_val, end_time_full)),
        val_eval_times,
    )
    val_data = (
        val_data.with_options(dist_options)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_data, val_data, start_time_val, end_time_full


# =============================================================================
# 4.  Student-t Sampling Utility
# =============================================================================

def sample_student_t(shape, df: float, sigma_z: float) -> tf.Tensor:
    """
    Sample from a scaled multivariate Student-t distribution.

    Parameterisation (Pandey et al. 2024, t-Flow / t-EDM):
        z ~ N(0, I)
        v ~ Chi2(df)  [equivalently Gamma(df/2, 2)]
        x0 = sigma_z * z / sqrt(v / df)

    This produces samples with heavier tails than Gaussian, controlled
    by `df` (degrees of freedom):
        - df → ∞  :  approaches N(0, sigma_z^2 * I)  (Gaussian limit)
        - df = 5  :  moderately heavy tails (recommended for log-precip residuals)
        - df = 3  :  heavy tails; variance still finite but kurtosis is infinite
        - df = 1  :  Cauchy distribution (very heavy; use with caution)

    The flow matching math (interpolation, velocity, ODE) is IDENTICAL to
    the Gaussian case — only x0 changes.

    Args:
        shape   : tensor shape, e.g. (batch, H, W, 1)
        df      : degrees of freedom (scalar float)
        sigma_z : noise scale (EMA-tracked UNet RMSE, scalar float/Variable)

    Returns:
        Tensor of shape `shape` drawn from t_df(0, sigma_z^2 * I)
    """
    df_f = tf.cast(df, tf.float32)

    # Standard normal
    z = tf.random.normal(shape=shape)

    # Chi-squared(df) = Gamma(df/2, rate=1/2) = Gamma(df/2, scale=2)
    # tf.random.gamma uses shape/rate parameterisation: rate = 0.5 → scale = 2
    # We need a scalar chi2 per sample (broadcast over H, W, C)
    batch_size = shape[0] if isinstance(shape, (list, tuple)) else shape[0]
    chi2_shape = tf.stack([batch_size, 1, 1, 1])
    v = tf.random.gamma(shape=chi2_shape, alpha=df_f / 2.0, beta=0.5)  # Chi2(df)

    # Student-t: z / sqrt(v / df), then scale by sigma_z
    t_sample = z / tf.sqrt(v / df_f)
    return sigma_z * t_sample


# =============================================================================
# 5.  Flow Schedule
# =============================================================================

class FlowSchedule:
    """
    Linear-interpolant (Rectified Flow) schedule.

    The DDPM analogue pre-computes alpha_bar tables and integer timestep
    indices.  Here there are no tables — just scalar t ~ Uniform(0, 1).

    Forward process (replaces DDPM's noisy forward):
        x_t = (1 - t) * x0  +  t * x1

    Target velocity (replaces DDPM's noise target ε):
        v* = x1 - x0   (constant along the straight path)

    This is unchanged whether x0 ~ Gaussian or Student-t.
    """

    def __init__(self, num_ode_steps: int = 50, t_embed_scale: float = 1000.0):
        self.num_ode_steps  = num_ode_steps
        self.t_embed_scale  = t_embed_scale

    def sample_t(self, batch_size: int) -> tf.Tensor:
        """
        Sample continuous t ~ Uniform(0, 1) for training.
        Returns shape (batch_size, 1, 1, 1) for broadcasting with images.
        """
        t = tf.random.uniform(shape=(batch_size,), minval=0.0, maxval=1.0)
        return tf.reshape(t, (batch_size, 1, 1, 1))

    def interpolate(
        self, x0: tf.Tensor, x1: tf.Tensor, t: tf.Tensor
    ) -> tf.Tensor:
        """
        Straight-line interpolation from noise x0 to data x1.
            x_t = (1 - t) * x0 + t * x1
        Mathematically identical for Gaussian or Student-t x0.
        """
        return (1.0 - t) * x0 + t * x1

    def velocity_target(
        self, x0: tf.Tensor, x1: tf.Tensor
    ) -> tf.Tensor:
        """
        Ground-truth velocity along the straight path.
            v* = x1 - x0  (constant — no schedule dependence)
        Mathematically identical for Gaussian or Student-t x0.
        """
        return x1 - x0

    def t_for_network(self, t: tf.Tensor, batch_size: int) -> tf.Tensor:
        """
        Reshape and scale t for the network's time-embedding layer.
        Returns shape (batch_size, 1) with values in [0, t_embed_scale].
        """
        t_net = tf.reshape(t, (batch_size, 1)) * self.t_embed_scale
        return t_net

    def ode_times(self) -> tf.Tensor:
        """t values for Euler integration: 0, dt, 2dt, ..., 1-dt."""
        dt = 1.0 / self.num_ode_steps
        return tf.cast(tf.linspace(0.0, 1.0 - dt, self.num_ode_steps), tf.float32)


# =============================================================================
# 6.  Residual Flow Matching Model (with Student-t prior)
# =============================================================================

class ResidualFlowMatching(tf.keras.Model):
    """
    Two-stage generative model for high-resolution precipitation.

    Stage 1 — UNet encoder (E_y):
        Deterministic coarse-to-fine mapping.  Trained with MSE.

    Stage 2 — Flow network (v_theta):
        Learns the velocity field that maps Student-t noise → residual
        (y_true - E_y) along straight-line paths.

    Key change vs. Gaussian version (t-Flow, Pandey et al. 2024)
    ---------------------------------------------------------------
    | Aspect              | Gaussian Flow           | t-Flow (this)              |
    |---------------------|-------------------------|----------------------------|
    | Base distribution   | N(0, sigma_z^2 * I)     | t_df(0, sigma_z^2 * I)     |
    | Noise sampling      | tf.random.normal * sz   | sample_student_t(df, sz)   |
    | Interpolation x_t   | (1-t)*x0 + t*x1         | (1-t)*x0 + t*x1  [same]   |
    | Velocity target v*  | x1 - x0                 | x1 - x0          [same]   |
    | ODE integration     | Euler, t=0→1            | Euler, t=0→1     [same]   |
    | Network arch.       | UNet velocity net       | UNet velocity net [same]  |
    | Loss                | MSE on velocity         | MSE on velocity   [same]  |

    The Student-t prior better matches the heavy-tailed nature of log-
    transformed precipitation residuals, improving coverage of extremes.
    """

    def __init__(
        self,
        flow_net,
        ema_flow_net,
        schedule: FlowSchedule,
        orog,
        unet,
        train_unet: bool = True,
        varname: str = "pr",
        ema_decay: float = 0.985,
        lambda_reg: float = 0.25,
        beta_ema_sigma: float = 0.01,
        use_gan_loss_constraints: bool = False,
        orog_bool: bool = True,
        intensity_weight: float = 4.25,
        student_t_df: float = 5.0,
    ):
        super().__init__()

        self.flow_net               = flow_net
        self.ema_flow_net           = ema_flow_net
        self.schedule               = schedule
        self.orog                   = orog
        self.unet                   = unet
        self.train_unet             = train_unet
        self.varname                = varname
        self.ema_decay              = ema_decay
        self.lambda_reg             = lambda_reg
        self.beta_ema_sigma         = beta_ema_sigma
        self.use_gan_loss_constraints = use_gan_loss_constraints
        self.orog_bool              = orog_bool
        self.intensity_weight       = intensity_weight

        # Degrees of freedom for Student-t prior (Pandey et al. 2024)
        # Store as a tf.constant so it flows through the graph cleanly.
        self.student_t_df = tf.constant(student_t_df, dtype=tf.float32)

        # Adaptive noise scale — tracks UNet RMSE via EMA
        self.sigma_z = tf.Variable(
            initial_value=1.0, trainable=False, dtype=tf.float32,
            name="sigma_z"
        )

        # Metrics
        self.flow_loss_tracker     = tf.keras.metrics.Mean(name="flow_loss")
        self.unet_loss_tracker     = tf.keras.metrics.Mean(name="unet_loss")
        self.val_flow_loss_tracker = tf.keras.metrics.Mean(name="val_flow_loss")
        self.val_unet_loss_tracker = tf.keras.metrics.Mean(name="val_unet_loss")
        if self.use_gan_loss_constraints:
            self.intensity_tracker     = tf.keras.metrics.Mean(name="intensity_loss")
            self.val_intensity_tracker = tf.keras.metrics.Mean(name="val_intensity_loss")

    # ------------------------------------------------------------------
    # compile
    # ------------------------------------------------------------------

    def compile(self, fm_optimizer, u_optimizer, loss_fn):
        super().compile()
        self.fm_optimizer = fm_optimizer
        self.u_optimizer  = u_optimizer
        self.loss_fn      = loss_fn

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expand_orog(orog, batch_size):
        """Broadcast orography to (batch, H, W, 1)."""
        x = tf.expand_dims(orog, axis=0)
        x = tf.repeat(x, repeats=batch_size, axis=0)
        return tf.expand_dims(x, axis=-1)

    @staticmethod
    def _unpack_batch(batch):
        output_vars, averages = batch
        real_images  = output_vars["pr"]
        average      = averages["X"]
        time_of_year = averages["time_of_year"]
        return real_images, average, time_of_year

    def _unet_args(self, average, orog_vector, time_of_year):
        if self.orog_bool:
            return [average, orog_vector, time_of_year]
        return [average, time_of_year]

    def _flow_args(self, x_t, t_net, average, orog_vector, unet_pred, time_of_year):
        if self.orog_bool:
            return [x_t, t_net, average, orog_vector, unet_pred, time_of_year]
        return [x_t, t_net, average, unet_pred, time_of_year]

    def _update_sigma_z(self, unet_pred, real_images):
        """
        Update the adaptive noise scale via EMA of the batch RMSE.
        sigma_z tracks how large the UNet's residuals are, so the
        flow always operates on residuals of order ~1.
        """
        rmse = tf.sqrt(tf.reduce_mean(tf.square(real_images - unet_pred)))
        new_sigma = tf.cond(
            tf.math.is_finite(rmse),
            lambda: (1.0 - self.beta_ema_sigma) * self.sigma_z + self.beta_ema_sigma * rmse,
            lambda: self.sigma_z,
        )
        self.sigma_z.assign(new_sigma)

    def _sample_x0(self, shape) -> tf.Tensor:
        """
        Sample the base noise x0 from the Student-t prior.

        Replaces:  tf.random.normal(shape) * self.sigma_z
        With:      sample_student_t(shape, self.student_t_df, self.sigma_z)

        All downstream math (interpolation, velocity, ODE) is unchanged.
        """
        return sample_student_t(shape, self.student_t_df, self.sigma_z)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(self, batch):
        real_images, average, time_of_year = self._unpack_batch(batch)
        real_images  = tf.expand_dims(real_images, axis=-1)   # → (B, H, W, 1)
        batch_size   = tf.shape(real_images)[0]
        orog_vector  = self._expand_orog(self.orog, batch_size)
        unet_args    = self._unet_args(average, orog_vector, time_of_year)

        # ==============================================================
        # Phase 1: Train UNet
        # ==============================================================
        if self.train_unet:
            with tf.GradientTape() as tape_u:
                unet_pred = self.unet(unet_args, training=True)
                unet_loss = self.loss_fn(real_images, unet_pred)
            grads_u = tape_u.gradient(unet_loss, self.unet.trainable_variables)
            self.u_optimizer.apply_gradients(
                zip(grads_u, self.unet.trainable_variables)
            )
        else:
            unet_pred = self.unet(unet_args, training=False)
            unet_loss = self.loss_fn(real_images, unet_pred)

        # Update adaptive noise scale
        self._update_sigma_z(unet_pred, real_images)

        # ==============================================================
        # Phase 2: Train Flow Network
        #
        # t-Flow change (Pandey et al. 2024):
        #   x0 is now drawn from Student-t instead of Gaussian.
        #   Everything else — interpolation, velocity target, loss — is
        #   mathematically identical to the Gaussian flow.
        #
        #   Gaussian:  x0 = tf.random.normal(shape) * sigma_z
        #   t-Flow:    x0 = sample_student_t(shape, df, sigma_z)
        # ==============================================================
        with tf.GradientTape() as tape_f:
            unet_pred = self.unet(unet_args, training=True)

            # Residual target
            x1 = real_images - unet_pred

            # Sample base noise from Student-t prior (t-Flow)
            x0 = self._sample_x0(tf.shape(x1))

            # Sample time
            t     = self.schedule.sample_t(batch_size)
            t_net = self.schedule.t_for_network(t, batch_size)

            # Straight-line interpolant (unchanged)
            x_t = self.schedule.interpolate(x0, x1, t)

            # Velocity target (unchanged)
            v_target = self.schedule.velocity_target(x0, x1)

            # Predict velocity
            v_pred = self.flow_net(
                self._flow_args(x_t, t_net, average, orog_vector, unet_pred, time_of_year),
                training=True,
            )

            # Flow matching loss — MSE on velocity (unchanged)
            fm_loss = self.loss_fn(v_target, v_pred)

            # Regularise residual magnitude
            normalised_residual = x1 / (self.sigma_z + 1e-6)
            reg_loss = self.lambda_reg * tf.reduce_mean(tf.square(normalised_residual))

            total_loss = fm_loss + reg_loss

            # Optional: intensity constraint (physical)
            if self.use_gan_loss_constraints:
                x1_pred        = x_t + v_pred * (1.0 - tf.reshape(t, (batch_size, 1, 1, 1)))
                full_pred      = unet_pred + x1_pred
                max_pred       = tf.reduce_max(full_pred, axis=[1, 2])
                max_true       = tf.reduce_max(real_images, axis=[1, 2])
                intensity_loss = tf.reduce_mean(tf.abs(max_pred - max_true))
                t_mean         = tf.reduce_mean(t)
                total_loss    += self.intensity_weight * intensity_loss * t_mean

        grads_f = tape_f.gradient(total_loss, self.flow_net.trainable_variables)
        self.fm_optimizer.apply_gradients(
            zip(grads_f, self.flow_net.trainable_variables)
        )

        # EMA update
        for w, ema_w in zip(self.flow_net.weights, self.ema_flow_net.weights):
            ema_w.assign(self.ema_decay * ema_w + (1.0 - self.ema_decay) * w)

        # Update metrics
        self.flow_loss_tracker.update_state(fm_loss)
        self.unet_loss_tracker.update_state(unet_loss)

        results = {
            "flow_loss": self.flow_loss_tracker.result(),
            "unet_loss": self.unet_loss_tracker.result(),
            "sigma_z":   self.sigma_z,
        }
        if self.use_gan_loss_constraints:
            self.intensity_tracker.update_state(intensity_loss)
            results["intensity_loss"] = self.intensity_tracker.result()
        return results

    # ------------------------------------------------------------------
    # Validation step
    # ------------------------------------------------------------------

    def test_step(self, batch):
        real_images, average, time_of_year = self._unpack_batch(batch)
        real_images  = tf.expand_dims(real_images, axis=-1)
        batch_size   = tf.shape(real_images)[0]
        orog_vector  = self._expand_orog(self.orog, batch_size)
        unet_args    = self._unet_args(average, orog_vector, time_of_year)

        # UNet
        unet_pred = self.unet(unet_args, training=False)
        unet_loss = self.loss_fn(real_images, unet_pred)

        # Flow — sample x0 from Student-t prior (t-Flow)
        x1       = real_images - unet_pred
        x0       = self._sample_x0(tf.shape(x1))          # Student-t, not Gaussian
        t        = self.schedule.sample_t(batch_size)
        t_net    = self.schedule.t_for_network(t, batch_size)
        x_t      = self.schedule.interpolate(x0, x1, t)   # unchanged
        v_target = self.schedule.velocity_target(x0, x1)  # unchanged

        v_pred = self.ema_flow_net(
            self._flow_args(x_t, t_net, average, orog_vector, unet_pred, time_of_year),
            training=False,
        )
        fm_loss = self.loss_fn(v_target, v_pred)

        self.val_flow_loss_tracker.update_state(fm_loss)
        self.val_unet_loss_tracker.update_state(unet_loss)

        results = {
            "val_flow_loss": self.val_flow_loss_tracker.result(),
            "val_unet_loss": self.val_unet_loss_tracker.result(),
        }
        if self.use_gan_loss_constraints:
            x1_pred        = x_t + v_pred * (1.0 - tf.reshape(t, (batch_size, 1, 1, 1)))
            full_pred      = unet_pred + x1_pred
            max_pred       = tf.reduce_max(full_pred, axis=[1, 2])
            max_true       = tf.reduce_max(real_images, axis=[1, 2])
            intensity_loss = tf.reduce_mean(tf.abs(max_pred - max_true))
            self.val_intensity_tracker.update_state(intensity_loss)
            results["val_intensity_loss"] = self.val_intensity_tracker.result()
        return results

    @property
    def metrics(self):
        m = [
            self.flow_loss_tracker, self.unet_loss_tracker,
            self.val_flow_loss_tracker, self.val_unet_loss_tracker,
        ]
        if self.use_gan_loss_constraints:
            m += [self.intensity_tracker, self.val_intensity_tracker]
        return m


# =============================================================================
# 7.  ODE Sampler  (Student-t prior)
# =============================================================================

def sample_residual_ode(
    flow_net,
    unet_pred: tf.Tensor,
    average: tf.Tensor,
    orog_vector: tf.Tensor,
    time_of_year: tf.Tensor,
    schedule: FlowSchedule,
    sigma_z: float,
    batch_size: int,
    spatial_shape: tuple,
    orog_bool: bool = True,
    student_t_df: float = 5.0,
) -> tf.Tensor:
    """
    Euler ODE integration: Student-t noise x0 → residual x1.

    t-Flow change vs. Gaussian version:
        Start point x_t is drawn from Student-t instead of Gaussian.
        The Euler update  x_{t+dt} = x_t + v_theta * dt  is unchanged.

    Args:
        student_t_df : degrees of freedom for the Student-t prior.
                       Pass the same value used during training.

    Returns predicted residual of shape (batch_size, H, W, 1).
    """
    H, W = spatial_shape

    # Start from Student-t noise at t=0 (t-Flow change)
    x_t = sample_student_t((batch_size, H, W, 1), student_t_df, sigma_z)

    dt    = 1.0 / schedule.num_ode_steps
    times = schedule.ode_times()

    for i in tqdm(range(schedule.num_ode_steps), desc="Flow ODE (t-prior)"):
        t_val = times[i]
        t_net = tf.fill((batch_size, 1), t_val * schedule.t_embed_scale)

        if orog_bool:
            net_inputs = [x_t, t_net, average, orog_vector, unet_pred, time_of_year]
        else:
            net_inputs = [x_t, t_net, average, unet_pred, time_of_year]

        # Predicted velocity (unchanged)
        v = flow_net(net_inputs, training=False)

        # Euler step (unchanged)
        x_t = x_t + v * dt

    return x_t   # predicted residual (= x1)


# =============================================================================
# 8.  Prediction Callback  (Student-t prior)
# =============================================================================

class PredictionCallbackFlow(tf.keras.callbacks.Callback):
    """
    Saves qualitative prediction panels every N epochs.
    Mirrors PredictionCallbackDiffusion / PredictionCallbackSFM.

    Column layout:  [UNet prediction | Flow Matching output | Ground Truth]

    The only change vs. the Gaussian version is that sample_residual_ode
    is called with student_t_df, so inference starts from Student-t noise.
    """

    def __init__(
        self,
        flow_model_obj: ResidualFlowMatching,
        x_input,
        y_input,
        save_dir: str,
        batch_size: int = 16,
        orog=None,
        output_mean=None,
        output_std=None,
        varname: str = "pr",
        orog_bool: bool = True,
        plot_every: int = 5,
        n_panels: int = 8,
        student_t_df: float = 5.0,
    ):
        super().__init__()
        self.fm_obj       = flow_model_obj
        self.unet         = flow_model_obj.unet
        self.flow_net     = flow_model_obj.ema_flow_net
        self.schedule     = flow_model_obj.schedule
        self.orog_bool    = orog_bool
        self.save_dir     = save_dir
        self.batch_size   = batch_size
        self.output_mean  = output_mean
        self.output_std   = output_std
        self.varname      = varname
        self.plot_every   = plot_every
        self.n_panels     = n_panels
        self.y_input_xr   = y_input
        self.student_t_df = student_t_df   # passed through to ODE sampler

        # Pre-convert to tensors
        self.x1_tensor   = tf.cast(x_input[0].values[:batch_size], tf.float32)
        self.doy_tensor  = tf.cast(x_input[1].values[:batch_size], tf.float32)
        self.y_tensor    = tf.cast(y_input.values[:batch_size], tf.float32)
        self.orog_tensor = tf.cast(orog, tf.float32)

        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.plot_every != 0:
            return

        tf.random.set_seed(42)
        orog_vector = ResidualFlowMatching._expand_orog(self.orog_tensor, self.batch_size)

        unet_args = (
            [self.x1_tensor, orog_vector, self.doy_tensor]
            if self.orog_bool
            else [self.x1_tensor, self.doy_tensor]
        )
        unet_pred = self.unet(unet_args, training=False)

        H = unet_pred.shape[1]
        W = unet_pred.shape[2]

        # ODE sampling — Student-t start noise (t-Flow)
        residual_pred = sample_residual_ode(
            flow_net      = self.flow_net,
            unet_pred     = unet_pred,
            average       = self.x1_tensor,
            orog_vector   = orog_vector,
            time_of_year  = self.doy_tensor,
            schedule      = self.schedule,
            sigma_z       = float(self.fm_obj.sigma_z.numpy()),
            batch_size    = self.batch_size,
            spatial_shape = (H, W),
            orog_bool     = self.orog_bool,
            student_t_df  = self.student_t_df,  # t-Flow
        )

        # Reconstruct physical units
        if self.varname == "pr":
            unet_out  = tf.math.exp(unet_pred) - 1.0
            fm_out    = tf.math.exp(unet_pred + residual_pred) - 1.0
            true_out  = tf.math.exp(tf.expand_dims(self.y_tensor, -1)) - 1.0
        else:
            unet_out  = tf.squeeze(unet_pred) * self.output_std + self.output_mean
            fm_out    = tf.squeeze(unet_pred + residual_pred) * self.output_std + self.output_mean
            true_out  = self.y_tensor * self.output_std + self.output_mean

        cmap = "viridis"

        for i in range(min(self.n_panels, self.batch_size)):
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            if self.varname == "pr":
                for ax, data, title in zip(
                    axes,
                    [unet_out[i, ..., 0], fm_out[i, ..., 0], true_out[i, ..., 0]],
                    ["UNet", "t-Flow (df={:.0f})".format(self.student_t_df), "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap=cmap, vmin=0, vmax=100, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")
            else:
                vmin = float(tf.reduce_min(true_out[i]).numpy())
                vmax = float(tf.reduce_max(true_out[i]).numpy())
                for ax, data, title in zip(
                    axes,
                    [unet_out[i], fm_out[i, ..., 0], true_out[i]],
                    ["UNet", "t-Flow (df={:.0f})".format(self.student_t_df), "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")

            fname = os.path.join(self.save_dir, f"epoch_{epoch+1:04d}_sample_{i:02d}.png")
            plt.tight_layout()
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            plt.close(fig)

        print(
            f"\n[FlowCallback] Epoch {epoch+1} (t-prior df={self.student_t_df}): "
            f"saved {min(self.n_panels, self.batch_size)} panels → {self.save_dir}"
        )


# =============================================================================
# 9.  Checkpoint helpers
# =============================================================================

class ModelCheckpointCallback(tf.keras.callbacks.Callback):
    """Save a keras model every `period` epochs."""

    def __init__(self, model_ref, filepath: str, period: int = 5):
        super().__init__()
        self.model_ref = model_ref
        self.filepath  = filepath
        self.period    = period

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.period == 0:
            self.model_ref.save_weights(
                f"{self.filepath}_epoch{epoch+1:04d}.weights.h5"
            )


# =============================================================================
# 10.  Main
# =============================================================================

def main():
    # ------------------------------------------------------------------ #
    # Config
    # ------------------------------------------------------------------ #
    config = load_config(CONFIG_FILE)

    output_varname  = config["output_varname"]
    orog_predictor  = config.get("orog_fields", "none")
    orog_bool       = (orog_predictor == "orog")
    BATCH_SIZE      = int(config["batch_size"])
    input_shape     = config["input_shape"]
    output_shape    = config["output_shape"]
    n_filters       = config["n_filters"]
    n_channels      = config["n_input_channels"]
    n_output_channels = config["n_output_channels"]
    student_t_df    = float(config.get("student_t_df", 5.0))

    print("orog_bool:     ", orog_bool)
    print("Model name:    ", config["model_name"])
    print("Student-t df:  ", student_t_df)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    stacked_X, y, orog, output_means, output_stds, config = load_and_preprocess(config)
    train_data, val_data, start_time_val, end_time = build_tf_datasets(stacked_X, y, config)

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    if output_varname == "pr":
        final_activation = tf.keras.layers.LeakyReLU(0.01)
    else:
        final_activation = "linear"

    flow_net     = build_diffusion_unet(input_shape, output_shape, n_filters[:], n_channels, orog_predictor=orog_bool)
    ema_flow_net = build_diffusion_unet(input_shape, output_shape, n_filters[:], n_channels, orog_predictor=orog_bool)
    ema_flow_net.set_weights(flow_net.get_weights())

    unet_model = unet(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation=final_activation,
        orog_predictor=orog_bool,
    )

    unet_model.summary()
    flow_net.summary()

    # ------------------------------------------------------------------ #
    # Schedule & Composite Model
    # ------------------------------------------------------------------ #
    schedule = FlowSchedule(
        num_ode_steps  = config["num_ode_steps"],
        t_embed_scale  = config["t_embed_scale"],
    )

    fm_model = ResidualFlowMatching(
        flow_net                = flow_net,
        ema_flow_net            = ema_flow_net,
        schedule                = schedule,
        orog                    = tf.cast(orog.values, tf.float32),
        unet                    = unet_model,
        train_unet              = True,
        varname                 = output_varname,
        ema_decay               = config["ema_decay"],
        lambda_reg              = config["lambda_reg"],
        beta_ema_sigma          = config["beta_ema_sigma"],
        use_gan_loss_constraints= config.get("use_gan_loss_constraints", False),
        orog_bool               = orog_bool,
        intensity_weight        = config.get("itensity_weight", 4.25),
        student_t_df            = student_t_df,   # t-Flow
    )

    # ------------------------------------------------------------------ #
    # Optimisers
    # ------------------------------------------------------------------ #
    lr_schedule_flow = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate = config["learning_rate"],
        decay_steps           = config["decay_steps"],
        decay_rate            = config["decay_rate_gan"],
    )
    lr_schedule_unet = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate = config.get("learning_rate_unet", 0.00008),
        decay_steps           = config["decay_steps"],
        decay_rate            = config["decay_rate_gan"],
    )

    fm_optimizer = tf.keras.optimizers.Adam(
        learning_rate = lr_schedule_flow,
        beta_1        = config["beta_1"],
        beta_2        = config["beta_2"],
    )
    u_optimizer = tf.keras.optimizers.Adam(
        learning_rate = lr_schedule_unet,
        beta_1        = config["beta_1"],
        beta_2        = config["beta_2"],
    )

    fm_model.compile(
        fm_optimizer = fm_optimizer,
        u_optimizer  = u_optimizer,
        loss_fn      = tf.keras.losses.mean_squared_error,
    )

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    out_dir = f'{config["output_folder"]}/{config["model_name"]}'

    flow_ckpt     = ModelCheckpointCallback(flow_net,     f"{out_dir}/flow_net",     period=5)
    ema_flow_ckpt = ModelCheckpointCallback(ema_flow_net, f"{out_dir}/ema_flow_net", period=5)
    unet_ckpt     = ModelCheckpointCallback(unet_model,   f"{out_dir}/unet",         period=5)

    x_input_val = [
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE)),
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE)).time.dt.dayofyear,
    ]
    y_input_val = y[output_varname].sel(time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE))

    pred_callback = PredictionCallbackFlow(
        flow_model_obj = fm_model,
        x_input        = x_input_val,
        y_input        = y_input_val,
        save_dir       = out_dir,
        batch_size     = BATCH_SIZE,
        orog           = orog.values,
        output_mean    = output_means[output_varname].values if output_varname != "pr" else None,
        output_std     = output_stds[output_varname].values  if output_varname != "pr" else None,
        varname        = output_varname,
        orog_bool      = orog_bool,
        plot_every     = 5,
        n_panels       = 8,
        student_t_df   = student_t_df,   # t-Flow
    )

    # ------------------------------------------------------------------ #
    # Save config snapshot
    # ------------------------------------------------------------------ #
    with open(f"{out_dir}/config_info.json", "w") as f:
        json.dump(config, f, indent=2)

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    history = fm_model.fit(
        train_data,
        epochs          = config["epochs"],
        verbose         = 1,
        callbacks       = [flow_ckpt, ema_flow_ckpt, unet_ckpt, pred_callback],
        validation_data = val_data,
    )

    import pandas as pd
    pd.DataFrame(history.history).to_csv(f"{out_dir}/training_loss.csv", index=False)
    print("Training complete. Losses saved to", f"{out_dir}/training_loss.csv")


# =============================================================================
if __name__ == "__main__":
    main()