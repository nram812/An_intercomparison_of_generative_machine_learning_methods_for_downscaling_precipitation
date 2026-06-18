"""
Single-Stage Flow Matching for Precipitation Downscaling
with Heavy-Tailed Student-t Prior (t-Flow)
=====================================================
References:
  - Lipman et al. 2022 "Flow Matching for Generative Modeling"
    https://arxiv.org/abs/2210.02747
  - Liu et al. 2022 "Flow Straight and Fast: Learning to Generate and
    Transfer Data with Rectified Flow" https://arxiv.org/abs/2209.03003
  - Pandey et al. 2024 "Heavy-Tailed Diffusion Models" (t-Flow)
    https://arxiv.org/abs/2410.14171

Architecture overview
---------------------
  FlowNet : velocity-predicting UNet that maps directly from noise → y_true
            conditioned on coarse-resolution large-scale fields + orography.
            No separate regression/UNet stage.
  EMA FlowNet : exponential moving average copy used at inference.

Training objective (single-stage Flow Matching with Student-t prior)
----------------------------------------------------------------------
  x1 = y_true                    (high-resolution target directly)
  x0 = Student-t noise  ~ t_df(0, sigma_z * I)

  Student-t sampling (Pandey et al. 2024):
      z ~ N(0, I),  v ~ Chi2(df)
      x0 = sigma_z * z / sqrt(v / df)

  Straight-line interpolant:
      x_t = (1 - t) * x0  +  t * x1          t ~ Uniform(0, 1)

  Ground-truth velocity:
      v* = x1 - x0

  Loss:
      L = E[ || v_theta(x_t, t, X_coarse, orog) - v* ||^2 ]

Inference (ODE integration)
----------------------------
  Start from x0 ~ t_df(0, sigma_z * I)
  Euler steps from t = 0 → 1:
      x_{t+dt} = x_t + v_theta(x_t, t, X_coarse, orog) * dt
  Final sample: y_pred = x_1

Key difference from two-stage version
--------------------------------------
  Two-stage: x1 = y_true - UNet(X_coarse),  final = UNet_pred + x1_pred
  One-stage:  x1 = y_true directly,          final = x1_pred
  The flow network now must learn the full mapping, not just the residual.
  The Student-t prior still helps coverage of extremes.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
# Project-specific imports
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


# =============================================================================
# 1.  Configuration
# =============================================================================

def load_config(config_file: str) -> dict:
    with open(config_file, "r") as f:
        config = json.load(f)

    config["model_name"]     = "SingleStageFlowMatching"
    config["batch_size"]     = 16
    config["epochs"]         = 250
    config["ema_decay"]      = 0.985
    config["beta_ema_sigma"] = 0.01
    config["lambda_reg"]     = 0.25
    config["num_ode_steps"]  = 50
    config["t_embed_scale"]  = 1000.0

    # Student-t prior — lower df = heavier tails.
    # Gaussian limit as df → ∞. Recommended range for precipitation: 3–10.
    config["student_t_df"]   = 5.0

    orog_tag = config.get("orog_fields", "none")
    region   = config.get("region", "unknown")
    varname  = config["output_varname"]
    config["model_name"] = (
        f'SingleStageFlow_{varname}_{region}_orog{orog_tag}_df{config["student_t_df"]}_heavytails'
    )

    out_dir = f'{config["output_folder"]}/{config["model_name"]}'
    os.makedirs(out_dir, exist_ok=True)

    return config


# =============================================================================
# 2.  Rebuilt flow UNet — no regression input
# =============================================================================

def build_flow_unet(
    input_size,
    resize_output,
    num_filters,
    num_channels,
    time_embed_dim: int = 256,
    orog_predictor: bool = True,
) -> tf.keras.Model:
    """
    Velocity-predicting UNet for single-stage flow matching.

    Key difference from the two-stage build_diffusion_unet:
      REMOVED:  inp_mean_hr  — the deterministic UNet regression prediction.
                               The flow network now conditions only on the
                               noisy state x_t and the large-scale predictors.
      KEPT:     inp_res_hr_noise  — noisy/interpolated high-resolution state x_t
                inp_lr            — coarse-resolution large-scale fields
                inp_static_hr     — orography (optional)
                inp_t             — integer timestep for sinusoidal embedding
                time_of_year      — seasonal FiLM conditioning

    Because the regression target is gone, the network must learn the full
    coarse-to-fine mapping from scratch through the flow objective. The
    architecture compensates by giving the large-scale branch slightly more
    capacity (an extra residual block) and by concatenating x_t with the
    orography directly so the spatial context is richer at every scale.

    Inputs (orog_predictor=True):
        [x_t (H,W,1), timestep (), x_lr (h,w,C), orog (H,W,1), time_of_year (1,)]
    Inputs (orog_predictor=False):
        [x_t (H,W,1), timestep (), x_lr (h,w,C), time_of_year (1,)]

    Output:
        Predicted velocity field (H, W, 1) — same shape as x_t.
    """

    # ------------------------------------------------------------------ #
    # Inputs
    # ------------------------------------------------------------------ #
    inp_x_t   = tf.keras.Input(shape=[resize_output[0], resize_output[1], 1],
                                name="x_t")           # noisy/interpolated HR state
    inp_lr    = tf.keras.Input(shape=[input_size[0], input_size[1], num_channels],
                                name="x_lr")          # coarse large-scale fields
    inp_t     = tf.keras.Input((), dtype=tf.int32, name="timestep")
    time_of_year = tf.keras.Input(shape=[1], name="time_input")

    if orog_predictor:
        inp_static_hr = tf.keras.Input(
            shape=[resize_output[0], resize_output[1], 1], name="static_hr"
        )

    # ------------------------------------------------------------------ #
    # Seasonal FiLM conditioning on large-scale fields
    # ------------------------------------------------------------------ #
    conditioned_lr = TimeFilmLayer(
        num_channels=num_channels,
        hidden_dim=32,
        use_sinusoidal=True,
        max_period=365,
        name="time_film_lr",
    )([inp_lr, time_of_year])

    # ------------------------------------------------------------------ #
    # Build the HR input tensor
    # No regression prediction to concatenate — just x_t and optionally orog.
    # ------------------------------------------------------------------ #
    if orog_predictor:
        x0 = tf.keras.layers.Concatenate(axis=-1)([inp_x_t, inp_static_hr])
    else:
        x0 = inp_x_t   # (H, W, 1)

    # ------------------------------------------------------------------ #
    # Timestep embedding (sinusoidal, same as original)
    # ------------------------------------------------------------------ #
    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    # ------------------------------------------------------------------ #
    # Encoder — HR branch
    # ------------------------------------------------------------------ #
    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, temp1 = down_block(x, 32,  kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, temp2 = down_block(x, 64,  kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, temp3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    # ------------------------------------------------------------------ #
    # Large-scale branch
    # Extra res-block vs. original to compensate for removed regression input.
    # ------------------------------------------------------------------ #
    x1 = res_block_initial(conditioned_lr, [32],  5, [1, 1], "ls_block1", attn_type="channel")
    x1 = res_block_initial(x1,             [64],  7, [1, 1], "ls_block2", attn_type="None")
    x1 = res_block_initial(x1,             [64],  5, [1, 1], "ls_block3", attn_type="None")
    x1 = res_block_initial(x1,             [128], 3, [1, 1], "ls_block4", attn_type="None")
    x1 = res_block_initial(x1,             [128], 3, [1, 1], "ls_block5", attn_type="channel")

    # ------------------------------------------------------------------ #
    # Merge HR and large-scale branches
    # ------------------------------------------------------------------ #
    concat_scales = tf.keras.layers.Concatenate(axis=-1)([x1, x])
    x = res_block_initial(concat_scales, [128], 3, [1, 1], "merge_block", attn_type="self")

    # ------------------------------------------------------------------ #
    # Bottleneck
    # ------------------------------------------------------------------ #
    x = FiLMResidual(128)(x, temb)

    # ------------------------------------------------------------------ #
    # Decoder
    # ------------------------------------------------------------------ #
    x = up_block(x, temp3, kernel_size=3, filters=128, i=0, concat=True,  attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, temp2, kernel_size=3, filters=64,  i=2, concat=True,  attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, temp1, kernel_size=3, filters=32,  i=3, concat=True,  attn_type="channel")
    x = FiLMResidual(32)(x, temb)

    # ------------------------------------------------------------------ #
    # Output head — predicted velocity field
    # ------------------------------------------------------------------ #
    output = res_block_initial(x, [32], 5, [1, 1], "out_block", attn_type="None")
    out = tf.keras.layers.Conv2D(1, 5, padding="same", name="velocity",
                                  activation="linear")(output)

    # ------------------------------------------------------------------ #
    # Assemble model
    # ------------------------------------------------------------------ #
    if orog_predictor:
        input_layers = [inp_x_t, inp_t, inp_lr, inp_static_hr, time_of_year]
    else:
        input_layers = [inp_x_t, inp_t, inp_lr, time_of_year]

    return tf.keras.Model(
        inputs=input_layers,
        outputs=out,
        name="single_stage_flow_unet",
    )


# =============================================================================
# 3.  Data Loading & Preprocessing
# =============================================================================

def load_and_preprocess(config: dict):
    stacked_X, y, orog, config = preprocess_input_data(config)

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    output_means = xr.open_dataset(config["means_output"])
    output_stds  = xr.open_dataset(config["stds_output"])
    output_varname = config["output_varname"]

    if output_varname == "pr":
        config["delta"]             = 1
        conversion_factor           = 86400
        config["conversion_factor"] = conversion_factor
        if config["norm"] == "log":
            y = np.log(y * conversion_factor + config["delta"])

    common_times = stacked_X.time.to_index().intersection(y.time.to_index())
    stacked_X    = stacked_X.sel(time=common_times)
    y            = y.sel(time=common_times).to_dataset()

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

    with ProgressBar():
        y         = y.load()
        stacked_X = stacked_X.load()

    return stacked_X, y, orog, output_means, output_stds, config


# =============================================================================
# 4.  TF Dataset helpers
# =============================================================================

def build_tf_datasets(stacked_X, y, config: dict):
    BATCH_SIZE     = int(config["batch_size"])
    output_varname = config["output_varname"]

    start_time    = stacked_X.time.min()
    end_time_full = stacked_X.time.max()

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
# 5.  Student-t Sampling Utility
# =============================================================================

def sample_student_t(shape, df, sigma_z) -> tf.Tensor:
    """
    Sample from a scaled multivariate Student-t distribution.

    Parameterisation (Pandey et al. 2024, t-Flow):
        z ~ N(0, I),  v ~ Chi2(df)
        x0 = sigma_z * z / sqrt(v / df)

    df → ∞ recovers Gaussian. Recommended range for precipitation: 3–10.
    """
    df_f       = tf.cast(df, tf.float32)
    z          = tf.random.normal(shape=shape)
    batch_size = shape[0] if isinstance(shape, (list, tuple)) else shape[0]
    chi2_shape = tf.stack([batch_size, 1, 1, 1])
    v          = tf.random.gamma(shape=chi2_shape, alpha=df_f / 2.0, beta=0.5)
    return sigma_z * z / tf.sqrt(v / df_f)


# =============================================================================
# 6.  Flow Schedule
# =============================================================================

class FlowSchedule:
    """
    Linear-interpolant (Rectified Flow) schedule.

    Forward:   x_t = (1 - t) * x0  +  t * x1
    Velocity:  v*  = x1 - x0
    Unchanged whether x0 is Gaussian or Student-t.
    """

    def __init__(self, num_ode_steps: int = 50, t_embed_scale: float = 1000.0):
        self.num_ode_steps = num_ode_steps
        self.t_embed_scale = t_embed_scale

    def sample_t(self, batch_size: int) -> tf.Tensor:
        t = tf.random.uniform(shape=(batch_size,), minval=0.0, maxval=1.0)
        return tf.reshape(t, (batch_size, 1, 1, 1))

    def interpolate(self, x0: tf.Tensor, x1: tf.Tensor, t: tf.Tensor) -> tf.Tensor:
        return (1.0 - t) * x0 + t * x1

    def velocity_target(self, x0: tf.Tensor, x1: tf.Tensor) -> tf.Tensor:
        return x1 - x0

    def t_for_network(self, t: tf.Tensor, batch_size: int) -> tf.Tensor:
        return tf.reshape(t, (batch_size, 1)) * self.t_embed_scale

    def ode_times(self) -> tf.Tensor:
        dt = 1.0 / self.num_ode_steps
        return tf.cast(tf.linspace(0.0, 1.0 - dt, self.num_ode_steps), tf.float32)


# =============================================================================
# 7.  Single-Stage Flow Matching Model
# =============================================================================

class SingleStageFlowMatching(tf.keras.Model):
    """
    Single-stage generative model for high-resolution precipitation.

    Difference from two-stage ResidualFlowMatching
    ------------------------------------------------
    Two-stage:
      - Stage 1: UNet predicts E_y = UNet(X_coarse)   [deterministic regression]
      - Stage 2: Flow maps noise → (y_true - E_y)      [residual correction]
      - Inference: y_pred = E_y + flow_sample

    Single-stage (this class):
      - Flow maps noise → y_true directly               [full prediction]
      - Inference: y_pred = flow_sample
      - No UNet regression, no residual, no two-step training

    The sigma_z adaptive noise scale now tracks the std of y_true rather
    than UNet residuals, so the Student-t prior is correctly scaled to
    the full target distribution.

    Comparison table
    ----------------
    | Aspect           | Two-stage              | Single-stage (this)       |
    |------------------|------------------------|---------------------------|
    | Target x1        | y_true - UNet(X)       | y_true                    |
    | sigma_z tracks   | UNet RMSE              | std(y_true) per batch     |
    | Final prediction | UNet_pred + flow_x1    | flow_x1                   |
    | Network inputs   | x_t, t, X, orog, E_y   | x_t, t, X, orog           |
    | Architecture     | two separate models    | one flow network          |
    """

    def __init__(
        self,
        flow_net,
        ema_flow_net,
        schedule: FlowSchedule,
        orog,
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

        self.flow_net                 = flow_net
        self.ema_flow_net             = ema_flow_net
        self.schedule                 = schedule
        self.orog                     = orog
        self.varname                  = varname
        self.ema_decay                = ema_decay
        self.lambda_reg               = lambda_reg
        self.beta_ema_sigma           = beta_ema_sigma
        self.use_gan_loss_constraints = use_gan_loss_constraints
        self.orog_bool                = orog_bool
        self.intensity_weight         = intensity_weight
        self.student_t_df             = tf.constant(student_t_df, dtype=tf.float32)

        # sigma_z now tracks std(y_true) rather than UNet RMSE
        self.sigma_z = tf.Variable(
            initial_value=1.0, trainable=False, dtype=tf.float32, name="sigma_z"
        )

        # Metrics
        self.flow_loss_tracker     = tf.keras.metrics.Mean(name="flow_loss")
        self.val_flow_loss_tracker = tf.keras.metrics.Mean(name="val_flow_loss")
        if self.use_gan_loss_constraints:
            self.intensity_tracker     = tf.keras.metrics.Mean(name="intensity_loss")
            self.val_intensity_tracker = tf.keras.metrics.Mean(name="val_intensity_loss")

    # ------------------------------------------------------------------
    # compile
    # ------------------------------------------------------------------

    def compile(self, fm_optimizer, loss_fn):
        super().compile()
        self.fm_optimizer = fm_optimizer
        self.loss_fn      = loss_fn

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expand_orog(orog, batch_size):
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

    def _flow_args(self, x_t, t_net, average, orog_vector, time_of_year):
        """
        Build network input list.
        Note: no unet_pred argument — the flow network takes only the
        noisy state, timestep, large-scale fields, and orography.
        """
        if self.orog_bool:
            return [x_t, t_net, average, orog_vector, time_of_year]
        return [x_t, t_net, average, time_of_year]

    def _update_sigma_z(self, real_images):
        """
        Update adaptive noise scale via EMA of batch std(y_true).
        In the single-stage model there is no UNet residual to track,
        so we scale the Student-t prior to the target distribution instead.
        """
        std = tf.math.reduce_std(real_images)
        new_sigma = tf.cond(
            tf.math.is_finite(std),
            lambda: (1.0 - self.beta_ema_sigma) * self.sigma_z + self.beta_ema_sigma * std,
            lambda: self.sigma_z,
        )
        self.sigma_z.assign(new_sigma)

    def _sample_x0(self, shape) -> tf.Tensor:
        """Sample base noise from the Student-t prior (t-Flow)."""
        return sample_student_t(shape, self.student_t_df, self.sigma_z)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(self, batch):
        real_images, average, time_of_year = self._unpack_batch(batch)
        real_images = tf.expand_dims(real_images, axis=-1)   # (B, H, W, 1)
        batch_size  = tf.shape(real_images)[0]
        orog_vector = self._expand_orog(self.orog, batch_size)

        # Update adaptive noise scale from target std (no UNet here)
        self._update_sigma_z(real_images)

        with tf.GradientTape() as tape_f:
            # x1 = y_true directly (single-stage: no residual subtraction)
            x1 = real_images

            # Sample Student-t base noise
            x0 = self._sample_x0(tf.shape(x1))

            # Sample time
            t     = self.schedule.sample_t(batch_size)
            t_net = self.schedule.t_for_network(t, batch_size)

            # Straight-line interpolant (unchanged)
            x_t = self.schedule.interpolate(x0, x1, t)

            # Velocity target (unchanged)
            v_target = self.schedule.velocity_target(x0, x1)

            # Predict velocity — no unet_pred in the input list
            v_pred = self.flow_net(
                self._flow_args(x_t, t_net, average, orog_vector, time_of_year),
                training=True,
            )

            # Flow matching loss
            fm_loss  = self.loss_fn(v_target, v_pred)

            # Regularise noise scale
            normalised_target = x1 / (self.sigma_z + 1e-6)
            reg_loss = self.lambda_reg * tf.reduce_mean(tf.square(normalised_target))

            total_loss = fm_loss + reg_loss

            # Optional: intensity constraint
            if self.use_gan_loss_constraints:
                x1_pred        = x_t + v_pred * (1.0 - tf.reshape(t, (batch_size, 1, 1, 1)))
                max_pred       = tf.reduce_max(x1_pred, axis=[1, 2])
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

        self.flow_loss_tracker.update_state(fm_loss)
        results = {
            "flow_loss": self.flow_loss_tracker.result(),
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
        real_images = tf.expand_dims(real_images, axis=-1)
        batch_size  = tf.shape(real_images)[0]
        orog_vector = self._expand_orog(self.orog, batch_size)

        x1       = real_images
        x0       = self._sample_x0(tf.shape(x1))
        t        = self.schedule.sample_t(batch_size)
        t_net    = self.schedule.t_for_network(t, batch_size)
        x_t      = self.schedule.interpolate(x0, x1, t)
        v_target = self.schedule.velocity_target(x0, x1)

        v_pred = self.ema_flow_net(
            self._flow_args(x_t, t_net, average, orog_vector, time_of_year),
            training=False,
        )
        fm_loss = self.loss_fn(v_target, v_pred)
        self.val_flow_loss_tracker.update_state(fm_loss)

        results = {"val_flow_loss": self.val_flow_loss_tracker.result()}
        if self.use_gan_loss_constraints:
            x1_pred        = x_t + v_pred * (1.0 - tf.reshape(t, (batch_size, 1, 1, 1)))
            max_pred       = tf.reduce_max(x1_pred, axis=[1, 2])
            max_true       = tf.reduce_max(real_images, axis=[1, 2])
            intensity_loss = tf.reduce_mean(tf.abs(max_pred - max_true))
            self.val_intensity_tracker.update_state(intensity_loss)
            results["val_intensity_loss"] = self.val_intensity_tracker.result()
        return results

    @property
    def metrics(self):
        m = [self.flow_loss_tracker, self.val_flow_loss_tracker]
        if self.use_gan_loss_constraints:
            m += [self.intensity_tracker, self.val_intensity_tracker]
        return m


# =============================================================================
# 8.  ODE Sampler
# =============================================================================

def sample_ode(
    flow_net,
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
    Euler ODE integration: Student-t noise x0 → y_pred directly.

    Single-stage difference:
      - No unet_pred argument or residual reconstruction.
      - The returned tensor IS y_pred (in log-space if pr).

    Returns predicted field of shape (batch_size, H, W, 1).
    """
    H, W = spatial_shape
    x_t  = sample_student_t((batch_size, H, W, 1), student_t_df, sigma_z)

    dt    = 1.0 / schedule.num_ode_steps
    times = schedule.ode_times()

    for i in tqdm(range(schedule.num_ode_steps), desc="Flow ODE (single-stage, t-prior)"):
        t_val = times[i]
        t_net = tf.fill((batch_size, 1), t_val * schedule.t_embed_scale)

        if orog_bool:
            net_inputs = [x_t, t_net, average, orog_vector, time_of_year]
        else:
            net_inputs = [x_t, t_net, average, time_of_year]

        v   = flow_net(net_inputs, training=False)
        x_t = x_t + v * dt

    return x_t   # = y_pred directly


# =============================================================================
# 9.  Prediction Callback
# =============================================================================

class PredictionCallbackFlow(tf.keras.callbacks.Callback):
    """
    Saves qualitative prediction panels every N epochs.

    Column layout:  [Flow Matching output | Ground Truth]
    (No UNet column — single-stage model has no regression stage.)
    """

    def __init__(
        self,
        flow_model_obj: SingleStageFlowMatching,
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
        self.student_t_df = student_t_df

        self.x1_tensor   = tf.cast(x_input[0].values[:batch_size], tf.float32)
        self.doy_tensor  = tf.cast(x_input[1].values[:batch_size], tf.float32)
        self.y_tensor    = tf.cast(y_input.values[:batch_size], tf.float32)
        self.orog_tensor = tf.cast(orog, tf.float32)

        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.plot_every != 0:
            return

        tf.random.set_seed(42)
        orog_vector = SingleStageFlowMatching._expand_orog(
            self.orog_tensor, self.batch_size
        )

        H = self.y_tensor.shape[1]
        W = self.y_tensor.shape[2]

        # Full ODE — returns y_pred directly (no UNet to add back)
        flow_pred = sample_ode(
            flow_net      = self.flow_net,
            average       = self.x1_tensor,
            orog_vector   = orog_vector,
            time_of_year  = self.doy_tensor,
            schedule      = self.schedule,
            sigma_z       = float(self.fm_obj.sigma_z.numpy()),
            batch_size    = self.batch_size,
            spatial_shape = (H, W),
            orog_bool     = self.orog_bool,
            student_t_df  = self.student_t_df,
        )

        # Reconstruct physical units
        if self.varname == "pr":
            fm_out   = tf.math.exp(flow_pred) - 1.0
            true_out = tf.math.exp(tf.expand_dims(self.y_tensor, -1)) - 1.0
        else:
            fm_out   = tf.squeeze(flow_pred) * self.output_std + self.output_mean
            true_out = self.y_tensor * self.output_std + self.output_mean

        for i in range(min(self.n_panels, self.batch_size)):
            fig, axes = plt.subplots(1, 2, figsize=(11, 5))
            if self.varname == "pr":
                for ax, data, title in zip(
                    axes,
                    [fm_out[i, ..., 0], true_out[i, ..., 0]],
                    [f"t-Flow df={self.student_t_df:.0f}", "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap="viridis", vmin=0, vmax=100, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")
            else:
                vmin = float(tf.reduce_min(true_out[i]).numpy())
                vmax = float(tf.reduce_max(true_out[i]).numpy())
                for ax, data, title in zip(
                    axes,
                    [fm_out[i, ..., 0], true_out[i]],
                    [f"t-Flow df={self.student_t_df:.0f}", "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")

            fname = os.path.join(self.save_dir, f"epoch_{epoch+1:04d}_sample_{i:02d}.png")
            plt.tight_layout()
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            plt.close(fig)

        print(
            f"\n[FlowCallback] Epoch {epoch+1} (single-stage, t-prior df={self.student_t_df}): "
            f"saved {min(self.n_panels, self.batch_size)} panels → {self.save_dir}"
        )


# =============================================================================
# 10.  Checkpoint helper
# =============================================================================

class ModelCheckpointCallback(tf.keras.callbacks.Callback):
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
# 11.  Main
# =============================================================================

def main():
    config = load_config(CONFIG_FILE)

    output_varname    = config["output_varname"]
    orog_predictor    = config.get("orog_fields", "none")
    orog_bool         = (orog_predictor == "orog")
    BATCH_SIZE        = int(config["batch_size"])
    input_shape       = config["input_shape"]
    output_shape      = config["output_shape"]
    n_filters         = config["n_filters"]
    n_channels        = config["n_input_channels"]
    student_t_df      = float(config.get("student_t_df", 5.0))

    print("orog_bool:     ", orog_bool)
    print("Model name:    ", config["model_name"])
    print("Student-t df:  ", student_t_df)

    # Data
    stacked_X, y, orog, output_means, output_stds, config = load_and_preprocess(config)
    train_data, val_data, start_time_val, end_time = build_tf_datasets(stacked_X, y, config)

    # Models — single flow network only, no separate UNet
    flow_net     = build_flow_unet(input_shape, output_shape, n_filters[:], n_channels,
                                   orog_predictor=orog_bool)
    ema_flow_net = build_flow_unet(input_shape, output_shape, n_filters[:], n_channels,
                                   orog_predictor=orog_bool)
    ema_flow_net.set_weights(flow_net.get_weights())

    flow_net.summary()

    # Schedule & model
    schedule = FlowSchedule(
        num_ode_steps  = config["num_ode_steps"],
        t_embed_scale  = config["t_embed_scale"],
    )

    fm_model = SingleStageFlowMatching(
        flow_net                = flow_net,
        ema_flow_net            = ema_flow_net,
        schedule                = schedule,
        orog                    = tf.cast(orog.values, tf.float32),
        varname                 = output_varname,
        ema_decay               = config["ema_decay"],
        lambda_reg              = config["lambda_reg"],
        beta_ema_sigma          = config["beta_ema_sigma"],
        use_gan_loss_constraints= config.get("use_gan_loss_constraints", False),
        orog_bool               = orog_bool,
        intensity_weight        = config.get("intensity_weight", 4.25),
        student_t_df            = student_t_df,
    )

    # Single optimiser — no UNet optimiser needed
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate = config["learning_rate"],
        decay_steps           = config["decay_steps"],
        decay_rate            = config["decay_rate_gan"],
    )
    fm_optimizer = tf.keras.optimizers.Adam(
        learning_rate = lr_schedule,
        beta_1        = config["beta_1"],
        beta_2        = config["beta_2"],
    )

    fm_model.compile(
        fm_optimizer = fm_optimizer,
        loss_fn      = tf.keras.losses.mean_squared_error,
    )

    # Callbacks
    out_dir = f'{config["output_folder"]}/{config["model_name"]}'

    flow_ckpt     = ModelCheckpointCallback(flow_net,     f"{out_dir}/flow_net",     period=5)
    ema_flow_ckpt = ModelCheckpointCallback(ema_flow_net, f"{out_dir}/ema_flow_net", period=5)

    x_input_val = [
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE)),
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(
            time=slice(0, BATCH_SIZE)).time.dt.dayofyear,
    ]
    y_input_val = y[output_varname].sel(
        time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE))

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
        student_t_df   = student_t_df,
    )

    with open(f"{out_dir}/config_info.json", "w") as f:
        json.dump(config, f, indent=2)

    history = fm_model.fit(
        train_data,
        epochs          = config["epochs"],
        verbose         = 1,
        callbacks       = [flow_ckpt, ema_flow_ckpt, pred_callback],
        validation_data = val_data,
    )

    pd.DataFrame(history.history).to_csv(f"{out_dir}/training_loss.csv", index=False)
    print("Training complete. Losses saved to", f"{out_dir}/training_loss.csv")


# =============================================================================
if __name__ == "__main__":
    main()