"""
Single-Stage Standard DDPM with Linear Beta Schedule
=====================================================
Standard DDPM (Ho et al. 2020) with:
  - Linear beta schedule (original Ho et al. formulation)
  - Single-stage: network denoises directly to y_true (no UNet regression)
  - DDIM inference (25 steps)

Architecture change from two-stage (src/models_dm.py build_diffusion_unet)
---------------------------------------------------------------------------
MINIMAL change only:
  REMOVED  inp_mean_hr                 — deterministic UNet first-guess input
           conditioned_unet_fields     — TimeFilmLayer that conditioned inp_mean_hr
           Concatenate([inp_res_hr_noise, inp_static_hr, conditioned_unet_fields])
                                       → Concatenate([inp_res_hr_noise, inp_static_hr])
  EVERYTHING ELSE unchanged: same encoder depth, same large-scale branch,
  same decoder, same FiLMResidual blocks, same attention types.

On Gaussian DDPM for precipitation
------------------------------------
The model operates on log-transformed values: y = log(pr * 86400 + delta).
In log-space, daily precipitation is approximately Gaussian, so the DDPM
forward/reverse process is a valid generative model. The single-stage
version must learn the full coarse-to-fine mapping via denoising alone.

Single-stage forward process:
    x_t = sqrt(ᾱ_t) * y_true  +  sqrt(1 − ᾱ_t) * ε,   ε ~ N(0, I)
Inference:
    y_pred = DDIM_sample(x_T ~ N(0,I), conditioned on X_coarse, orog, doy)
"""

import xarray as xr
import sys
import matplotlib.pyplot as plt
import os
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from dask.diagnostics import ProgressBar
import pandas as pd
import json
from tensorflow.keras import layers
import tensorflow.keras as keras

AUTOTUNE = tf.data.experimental.AUTOTUNE

# =============================================================================
# Config
# =============================================================================

config_file = (
    r'/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/'
    r'An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/'
    r'DeltaDDPM/dm_config.json'
)
with open(config_file, 'r') as f:
    config = json.load(f)

config["model_name"]    = 'SingleStageDDPM_Linear'
config["dm_timesteps"]  = 1000
config["dm_beta_start"] = 1e-4
config["dm_beta_end"]   = 0.02
config["dm_ema_decay"]  = 0.985
config["batch_size"]    = 16
config["epochs"]        = 250
config["itensity_weight"] = 4.25
config["av_int_weight"]   = 1

input_shape       = config["input_shape"]
output_shape      = config["output_shape"]
n_filters         = config["n_filters"]
kernel_size       = config["kernel_size"]
n_channels        = config["n_input_channels"]
n_output_channels = config["n_output_channels"]
orog_predictor    = config["orog_fields"]
output_varname    = config['output_varname']

orog_bool  = (orog_predictor == "orog")
BATCH_SIZE = config["batch_size"]
print("orog_bool is", orog_bool)

dm_info = f'{config["dm_timesteps"]}-{config["dm_beta_start"]}-{config["dm_beta_end"]}'
config["model_name"] = (
    config["model_name"] + "_" + dm_info
    + "_" + str(output_varname)
    + "_" + str(config["region"])
    + "_orog" + orog_predictor
)
os.makedirs(f'{config["output_folder"]}/{config["model_name"]}', exist_ok=True)

sys.path.append(
    r'/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/'
    r'An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/'
    r'DeltaDDPM'
)
from src.layers import *
from src.process_input_training_data import *
from src.dm import DiffusionSchedule, GeneratorCheckpoint
from src.models_dm import *


# =============================================================================
# 1.  Single-Stage Diffusion UNet
#     Minimal diff from build_diffusion_unet in src/models_dm.py:
#     only inp_mean_hr and its FiLM layer are removed.
# =============================================================================

def build_diffusion_unet_single_stage(
    input_size,
    resize_output,
    num_filters,
    num_channels,
    time_embed_dim: int = 256,
    orog_predictor: bool = True,
) -> tf.keras.Model:
    """
    Identical to build_diffusion_unet (src/models_dm.py) except:

      REMOVED  inp_mean_hr
               conditioned_unet_fields = TimeFilmLayer(...)([inp_mean_hr, time_of_year])
               Concatenate([inp_res_hr_noise, inp_static_hr, conditioned_unet_fields])
                 replaced with Concatenate([inp_res_hr_noise, inp_static_hr])

    All other blocks are byte-for-byte identical to the original.

    Inputs (orog_predictor=True):
        [x_t (H,W,1), t (), x_lr (h,w,C), orog (H,W,1), time_of_year (1,)]
    Inputs (orog_predictor=False):
        [x_t (H,W,1), t (), x_lr (h,w,C), time_of_year (1,)]
    Output:
        predicted noise  ε_θ(x_t, t, cond)  shape (H, W, 1)
    """

    # ------------------------------------------------------------------ #
    # Inputs  (inp_mean_hr removed)
    # ------------------------------------------------------------------ #
    inp_res_hr_noise = tf.keras.Input(
        shape=[resize_output[0], resize_output[1], 1], name="y_res_hr_noise"
    )
    inp_lr       = tf.keras.Input(
        shape=[input_size[0], input_size[1], num_channels], name="x_lr"
    )
    inp_t        = tf.keras.Input((), dtype=tf.int32, name="timestep")
    time_of_year = tf.keras.Input(shape=[1], name="time_input")

    if orog_predictor:
        inp_static_hr = tf.keras.Input(
            shape=[resize_output[0], resize_output[1], 1], name="static_hr"
        )

    # ------------------------------------------------------------------ #
    # Large-scale FiLM conditioning  (unchanged)
    # conditioned_unet_fields removed — it conditioned inp_mean_hr only.
    # ------------------------------------------------------------------ #
    conditioned_large_scale_fields = TimeFilmLayer(
        num_channels=num_channels,
        hidden_dim=32,
        use_sinusoidal=True,
        max_period=365,
        name='time_film_a',
    )([inp_lr, time_of_year])

    # ------------------------------------------------------------------ #
    # HR input concatenation
    # Original two-stage:
    #   conditioned_unet_fields = TimeFilmLayer(...)([inp_mean_hr, time_of_year])
    #   x0 = Concatenate([inp_res_hr_noise, inp_static_hr, conditioned_unet_fields])
    # Single-stage (inp_mean_hr removed):
    #   x0 = Concatenate([inp_res_hr_noise, inp_static_hr])
    # ------------------------------------------------------------------ #
    if orog_predictor:
        x0 = tf.keras.layers.Concatenate(axis=-1)([inp_res_hr_noise, inp_static_hr])
    else:
        x0 = inp_res_hr_noise

    # ------------------------------------------------------------------ #
    # Timestep embedding  (unchanged)
    # ------------------------------------------------------------------ #
    temb = SinusoidalTimeEmbedding(embed_dim=32)(inp_t)
    temb = tf.keras.layers.Dense(time_embed_dim, activation="gelu")(temb)

    # ------------------------------------------------------------------ #
    # Encoder — HR branch  (unchanged)
    # ------------------------------------------------------------------ #
    x = tf.keras.layers.Conv2D(num_filters[0], 7, padding="same")(x0)
    x = FiLMResidual(32)(x, temb)
    x, temp1 = down_block(x, 32,  kernel_size=5, i=4, use_pool=False, attn_type="channel")
    x = FiLMResidual(64)(x, temb)
    x, temp2 = down_block(x, 64,  kernel_size=5, i=1, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x, temp3 = down_block(x, 128, kernel_size=3, i=2, attn_type="None")

    # ------------------------------------------------------------------ #
    # Large-scale branch  (unchanged — same 4 blocks as original)
    # ------------------------------------------------------------------ #
    x1 = res_block_initial(conditioned_large_scale_fields, [32],  5, [1, 1], "test123",   attn_type="channel")
    x1 = res_block_initial(x1,                             [64],  7, [1, 1], "test11234", attn_type="None")
    x1 = res_block_initial(x1,                             [64],  5, [1, 1], "test1",     attn_type="None")
    x1 = res_block_initial(x1,                             [128], 3, [1, 1], "test2",     attn_type="None")

    # ------------------------------------------------------------------ #
    # Merge + bottleneck  (unchanged)
    # ------------------------------------------------------------------ #
    concat_scales = tf.keras.layers.Concatenate(axis=-1)([x1, x])
    x = res_block_initial(concat_scales, [128], 3, [1, 1], "test3", attn_type="self")
    x = FiLMResidual(128)(x, temb)

    # ------------------------------------------------------------------ #
    # Decoder  (unchanged)
    # ------------------------------------------------------------------ #
    x = up_block(x, temp3, kernel_size=3, filters=128, i=0, concat=True, attn_type="None")
    x = FiLMResidual(128)(x, temb)
    x = up_block(x, temp2, kernel_size=3, filters=64,  i=2, concat=True, attn_type="None")
    x = FiLMResidual(64)(x, temb)
    x = up_block(x, temp1, kernel_size=3, filters=32,  i=3, concat=True, attn_type="channel")
    x = FiLMResidual(32)(x, temb)

    # ------------------------------------------------------------------ #
    # Output head  (unchanged)
    # ------------------------------------------------------------------ #
    output = res_block_initial(x, [32], 5, [1, 1], "output_convbbb12347", attn_type="None")
    out    = tf.keras.layers.Conv2D(
        1, 5, padding="same", name="y_residual", activation="linear"
    )(output)

    if orog_predictor:
        input_layers = [inp_res_hr_noise, inp_t, inp_lr, inp_static_hr, time_of_year]
    else:
        input_layers = [inp_res_hr_noise, inp_t, inp_lr, time_of_year]

    return tf.keras.Model(
        inputs=input_layers,
        outputs=out,
        name="single_stage_ddpm_linear_unet",
    )


# =============================================================================
# 2.  Data Loading  (unchanged from Document 3)
# =============================================================================

stacked_X, y, orog, config = preprocess_input_data(config)

try:
    orog = orog.transpose("y", "x")
except Exception:
    orog = orog.transpose("lat", "lon")

output_means = xr.open_dataset(config["means_output"])
output_stds  = xr.open_dataset(config["stds_output"])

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
            y         = y[[output_varname]].drop("bnds").transpose("time", "lat", "lon")
            stacked_X = stacked_X.drop("bnds").transpose("time", "lat", "lon", "channel")
        except Exception:
            y         = y[[output_varname]].drop("bnds").transpose("time", "lat", "lon")
            stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")
except Exception:
    y         = y[[output_varname]].transpose("time", "y", "x")
    stacked_X = stacked_X.transpose("time", "lat", "lon", "channel")

with ProgressBar():
    y         = y.load()
    stacked_X = stacked_X.load()


# =============================================================================
# 3.  Build models
# =============================================================================

print(f"{input_shape=}  |  {output_shape=}")

generator     = build_diffusion_unet_single_stage(
    input_shape, output_shape, n_filters[:], n_channels, orog_predictor=orog_bool
)
ema_generator = build_diffusion_unet_single_stage(
    input_shape, output_shape, n_filters[:], n_channels, orog_predictor=orog_bool
)
ema_generator.set_weights(generator.get_weights())

generator.summary()


# =============================================================================
# 4.  Checkpoints
# =============================================================================

generator_checkpoint = GeneratorCheckpoint(
    generator=generator,
    filepath=f'{config["output_folder"]}/{config["model_name"]}/generator',
    period=5,
)
ema_generator_checkpoint = GeneratorCheckpoint(
    generator=ema_generator,
    filepath=f'{config["output_folder"]}/{config["model_name"]}/ema_generator',
    period=5,
)


# =============================================================================
# 5.  Datasets  (unchanged from Document 3)
# =============================================================================

BATCH_SIZE     = int(BATCH_SIZE)
start_time     = stacked_X.time.min()
end_time_init  = stacked_X.time.max()
end_time       = end_time_init - pd.Timedelta(days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1)
total_size     = stacked_X.sel(time=slice(start_time, end_time)).time.size
eval_times     = BATCH_SIZE * (total_size // BATCH_SIZE)

options = tf.data.Options()
options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA

data = create_dataset(
    y[output_varname].sel(time=slice(start_time, end_time)),
    stacked_X.sel(time=slice(start_time, end_time)),
    eval_times,
)
data = data.with_options(options).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE).shuffle(16)

end_time       = stacked_X.time.max()
start_time_val = end_time - pd.Timedelta(days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1)
val_total_size = int(stacked_X.sel(time=slice(start_time_val, end_time)).time.size)
val_eval_times = BATCH_SIZE * (val_total_size // BATCH_SIZE)

val_data = create_dataset(
    y[output_varname].sel(time=slice(start_time_val, end_time)),
    stacked_X.sel(time=slice(start_time_val, end_time)),
    val_eval_times,
)
val_data = val_data.with_options(options).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
print("Val batch size:", BATCH_SIZE)


# =============================================================================
# 6.  Optimiser  (single optimiser only — no unet_optimizer)
# =============================================================================

config["learning_rate_unet"] = 0.00008
config["decay_rate"]         = 0.995

lr_schedule_gan = tf.keras.optimizers.schedules.ExponentialDecay(
    config["learning_rate"],
    decay_steps=config["decay_steps"],
    decay_rate=config["decay_rate_gan"],
)
generator_optimizer = keras.optimizers.Adam(
    learning_rate=lr_schedule_gan,
    beta_1=config["beta_1"],
    beta_2=config["beta_2"],
)


# =============================================================================
# 7.  Linear Diffusion Schedule  (unchanged from Document 3)
# =============================================================================

scheduler = DiffusionSchedule(
    timesteps=config["dm_timesteps"],
    beta_start=config["dm_beta_start"],
    beta_end=config["dm_beta_end"],
)


# =============================================================================
# 8.  Single-Stage Diffusion Model
# =============================================================================

class SingleStageDiffusion(tf.keras.Model):
    """
    Single-stage conditional DDPM with linear beta schedule.

    Changes from two-stage ResidualDiffusion (Document 3)
    ------------------------------------------------------
    REMOVED  unet / unet_model, train_unet flag
             u_optimizer / u_loss_fn from compile()
             Phase 1 GradientTape (UNet MSE)
             residual_gt = real_images - init_prediction_unet
             unet_pred in the network input list

    KEPT     All diffusion math — forward process, noise prediction loss,
             EMA update — identical. Only the blending target changes:
               Two-stage target: (y_true − UNet(X))
               Single-stage target: y_true directly

    compile() takes dm_optimizer + loss_fn only (no u_optimizer).
    """

    def __init__(
        self,
        diffusion,
        ema_diffusion,
        scheduler,
        orog,
        varname: str = "pr",
        ema_decay: float = 0.985,
        use_gan_loss_constraints: bool = False,
        orog_bool: bool = True,
    ):
        super().__init__()
        self.diffusion               = diffusion
        self.ema_diffusion           = ema_diffusion
        self.scheduler               = scheduler
        self.orog                    = orog
        self.varname                 = varname
        self.ema_decay               = ema_decay
        self.use_gan_loss_constraints = use_gan_loss_constraints
        self.orog_bool               = orog_bool

        self.g_loss_tracker  = tf.keras.metrics.Mean(name="g_loss")
        self.vg_loss_tracker = tf.keras.metrics.Mean(name="val_g_loss")

    def compile(self, dm_optimizer, loss_fn):
        super().compile()
        self.dm_optimizer = dm_optimizer
        self.loss_fn      = loss_fn

    @staticmethod
    def expand_orog(orog, batch_size):
        x = tf.expand_dims(orog, axis=0)
        x = tf.repeat(x, repeats=batch_size, axis=0)
        return tf.expand_dims(x, axis=-1)

    @staticmethod
    def unpack_batch(batch):
        output_vars, averages = batch
        return output_vars["pr"], averages["X"], averages["time_of_year"]

    def _net_args(self, x_t, t, average, orog_vector, time_of_year):
        """Network input list — no unet_pred, matching build_diffusion_unet_single_stage."""
        if self.orog_bool:
            return [x_t, t, average, orog_vector, time_of_year]
        return [x_t, t, average, time_of_year]

    def train_step(self, batch):
        real_images, average, time_of_year = self.unpack_batch(batch)
        real_images = tf.expand_dims(real_images, axis=-1)
        batch_size  = tf.shape(real_images)[0]
        orog_vector = self.expand_orog(self.orog, batch_size)

        noise = tf.random.normal(shape=tf.shape(real_images))
        t = tf.random.uniform(
            shape=(batch_size, 1), minval=0,
            maxval=self.scheduler.timesteps, dtype=tf.int32
        )
        sqrt_ab_t = tf.reshape(
            tf.gather(self.scheduler.sqrt_alpha_bar, t), (batch_size, 1, 1, 1)
        )
        sqrt_1m_ab_t = tf.reshape(
            tf.gather(self.scheduler.sqrt_one_minus_alpha_bar, t), (batch_size, 1, 1, 1)
        )

        with tf.GradientTape() as tape:
            # Forward process on y_true directly (no residual subtraction)
            x_t        = sqrt_ab_t * real_images + sqrt_1m_ab_t * noise
            noise_pred = self.diffusion(
                self._net_args(x_t, t, average, orog_vector, time_of_year),
                training=True,
            )
            dm_loss = self.loss_fn(noise, noise_pred)

        grads = tape.gradient(dm_loss, self.diffusion.trainable_variables)
        self.dm_optimizer.apply_gradients(zip(grads, self.diffusion.trainable_variables))

        for w, ema_w in zip(self.diffusion.weights, self.ema_diffusion.weights):
            ema_w.assign(self.ema_decay * ema_w + (1.0 - self.ema_decay) * w)

        self.g_loss_tracker.update_state(dm_loss)
        return {"g_loss": self.g_loss_tracker.result()}

    def test_step(self, batch):
        real_images, average, time_of_year = self.unpack_batch(batch)
        real_images = tf.expand_dims(real_images, axis=-1)
        batch_size  = tf.shape(real_images)[0]
        orog_vector = self.expand_orog(self.orog, batch_size)

        noise = tf.random.normal(shape=tf.shape(real_images))
        t = tf.random.uniform(
            shape=(batch_size, 1), minval=0,
            maxval=self.scheduler.timesteps, dtype=tf.int32
        )
        sqrt_ab_t = tf.reshape(
            tf.gather(self.scheduler.sqrt_alpha_bar, t), (batch_size, 1, 1, 1)
        )
        sqrt_1m_ab_t = tf.reshape(
            tf.gather(self.scheduler.sqrt_one_minus_alpha_bar, t), (batch_size, 1, 1, 1)
        )

        x_t        = sqrt_ab_t * real_images + sqrt_1m_ab_t * noise
        noise_pred = self.ema_diffusion(
            self._net_args(x_t, t, average, orog_vector, time_of_year),
            training=False,
        )
        dm_loss = self.loss_fn(noise, noise_pred)
        self.vg_loss_tracker.update_state(dm_loss)
        return {"val_g_loss": self.vg_loss_tracker.result()}

    @property
    def metrics(self):
        return [self.g_loss_tracker, self.vg_loss_tracker]


# =============================================================================
# 9.  Prediction Callback
# =============================================================================

class PredictionCallbackDiffusion(tf.keras.callbacks.Callback):
    """
    DDIM sampling callback for single-stage linear-schedule DDPM.

    Changes from Document 3 PredictionCallbackDiffusion
    -----------------------------------------------------
    REMOVED  unet / unet_prediction — no regression stage
             unet_pred in dm_args (matches network input signature)
             UNet panel from diagnostic plots (was 3-panel, now 2-panel)
             Hard-coded (168, 168, 1) — replaced by output_shape from config

    KEPT     DDIM update formula — identical
             All other callback structure

    At t=0, x_t IS y_pred directly (no UNet residual to add back).
    """

    def __init__(self, diffusion, ema_diffusion, scheduler, model_object,
                 x_input, y_input, save_dir=None, batch_size=30, orog=None,
                 output_mean=None, output_std=None, varname="pr",
                 orog_bool=True, output_shape=None):
        super().__init__()
        self.diffusion       = diffusion
        self.ema_diffusion   = ema_diffusion
        self.scheduler       = scheduler
        self.model_object    = model_object
        self.orog_bool       = orog_bool
        self.y_input         = y_input
        self.save_dir        = save_dir
        self.batch_size      = batch_size
        self.output_mean     = output_mean
        self.output_std      = output_std
        self.varname         = varname
        self.output_shape    = output_shape   # (H, W) from config

        self.x_input_tensor1 = tf.convert_to_tensor(x_input[0].values[:batch_size])
        self.x_input_tensor2 = tf.convert_to_tensor(x_input[1].values[:batch_size])
        self.orog_tensor     = tf.convert_to_tensor(orog)

        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if epoch % 3 != 0:
            return

        tf.random.set_seed(16)
        orog_vector = SingleStageDiffusion.expand_orog(self.orog_tensor, self.batch_size)

        H, W = self.output_shape[0], self.output_shape[1]

        # Start from pure Gaussian noise — no UNet first-guess
        x_t = tf.random.normal(shape=(self.batch_size, H, W, 1))

        num_inference_steps = 25
        timesteps = tf.cast(
            tf.linspace(self.scheduler.timesteps - 1, 0, num_inference_steps),
            tf.int32,
        )

        for i in tqdm(range(num_inference_steps - 1), desc="Sampling timesteps"):
            t      = timesteps[i]
            t_next = timesteps[i + 1]

            t_tensor = tf.fill((self.batch_size, 1), t)

            # dm_args: no unet_pred argument (matches _net_args / network signature)
            if self.orog_bool:
                dm_args = [
                    x_t[:self.batch_size], t_tensor[:self.batch_size],
                    self.x_input_tensor1[:self.batch_size],
                    orog_vector[:self.batch_size],
                    self.x_input_tensor2[:self.batch_size],
                ]
            else:
                dm_args = [
                    x_t[:self.batch_size], t_tensor[:self.batch_size],
                    self.x_input_tensor1[:self.batch_size],
                    self.x_input_tensor2[:self.batch_size],
                ]

            eps_t = self.ema_diffusion.predict(dm_args, verbose=0)

            # Linear schedule values — identical DDIM formula to Document 3
            alpha_bar_t    = self.scheduler.alpha_bar[t]
            alpha_bar_next = self.scheduler.alpha_bar[t_next]

            sqrt_ab_t       = tf.sqrt(alpha_bar_t)
            sqrt_1m_ab_t    = tf.sqrt(1.0 - alpha_bar_t)
            sqrt_ab_next    = tf.sqrt(alpha_bar_next)
            sqrt_1m_ab_next = tf.sqrt(1.0 - alpha_bar_next)

            x0  = (x_t - sqrt_1m_ab_t * eps_t) / sqrt_ab_t
            x0  = tf.clip_by_value(x0, -5.0, 5.0)
            x_t = sqrt_ab_next * x0 + sqrt_1m_ab_next * eps_t

        # x_t IS y_pred — no UNet term to add back
        if self.varname == "pr":
            dm_final = tf.math.exp(x_t) - 1.0
        else:
            dm_final = tf.squeeze(x_t) * self.output_std + self.output_mean

        y_2           = self.y_input.copy()
        y_2.values    = tf.squeeze(dm_final)
        y_2           = y_2.where(y_2 > 0.5, 0.0)

        cmap = 'viridis'
        for i in range(8):
            print(i)
            fig, ax = plt.subplots(1, 2, figsize=(11, 5))
            if self.varname == "pr":
                y_2.isel(time=i).plot(ax=ax[0], cmap=cmap, vmax=100)
                (np.exp(self.y_input.isel(time=i)) - 1).plot(ax=ax[1], cmap=cmap, vmax=100)
            else:
                true   = self.y_input.isel(time=i) * self.output_std + self.output_mean
                levels = np.arange(true.values.min(), true.values.max(), 0.5)
                y_2.isel(time=i).plot(ax=ax[0], cmap='RdBu_r', levels=levels)
                true.plot(ax=ax[1], cmap='RdBu_r', levels=levels)
            ax[0].set_title('DM (single-stage)')
            ax[1].set_title('GT')
            filename = os.path.join(self.save_dir, f"epoch_{epoch+1}_{i}.png")
            plt.savefig(filename, bbox_inches="tight", dpi=200)
            plt.close()

        print(f"Saved prediction image to {filename}")


# =============================================================================
# 10.  Assemble and train
# =============================================================================

diffusion_model = SingleStageDiffusion(
    diffusion               = generator,
    ema_diffusion           = ema_generator,
    scheduler               = scheduler,
    orog                    = tf.convert_to_tensor(orog.values, "float32"),
    varname                 = output_varname,
    ema_decay               = config["dm_ema_decay"],
    use_gan_loss_constraints= config.get("use_gan_loss_constraints", False),
    orog_bool               = orog_bool,
)

prediction_callback = PredictionCallbackDiffusion(
    diffusion    = generator,
    ema_diffusion= ema_generator,
    scheduler    = scheduler,
    model_object = diffusion_model,
    x_input      = [
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, 30)),
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, 30)).time.dt.dayofyear,
    ],
    y_input      = y[output_varname].sel(time=slice(start_time_val, end_time)).isel(time=slice(0, 30)),
    orog         = orog.values,
    save_dir     = f'{config["output_folder"]}/{config["model_name"]}',
    output_mean  = output_means[output_varname].values if output_varname != "pr" else None,
    output_std   = output_stds[output_varname].values  if output_varname != "pr" else None,
    varname      = output_varname,
    orog_bool    = orog_bool,
    output_shape = output_shape,
    batch_size   = 30,
)

diffusion_model.compile(
    dm_optimizer = generator_optimizer,
    loss_fn      = tf.keras.losses.mean_squared_error,
)

with open(f'{config["output_folder"]}/{config["model_name"]}/config_info.json', "w") as f:
    json.dump(config, f)

history = diffusion_model.fit(
    data,
    epochs          = config["epochs"],
    verbose         = 1,
    callbacks       = [generator_checkpoint, ema_generator_checkpoint, prediction_callback],
    validation_data = val_data,
)

pd.DataFrame(history.history).to_csv(
    f'{config["output_folder"]}/{config["model_name"]}/training_loss.csv'
)