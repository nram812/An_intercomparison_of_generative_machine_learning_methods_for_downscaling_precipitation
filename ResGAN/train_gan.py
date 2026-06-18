"""
Residual cGAN with Intensity Constraint for Precipitation Downscaling
======================================================================
Adapted to use the same data pipeline, preprocessing, and callback
conventions as the flow matching training scripts.

Architecture:
  UNet       : deterministic initial prediction  E_y = UNet(X_coarse)
  Generator  : residual GAN conditioned on E_y, large-scale fields, noise
  Discriminator : critic for Wasserstein loss with gradient penalty

Training:
  Phase 1: Train UNet with MSE on y_true
  Phase 2: Train discriminator (WGAN-GP)
  Phase 3: Train generator with:
    - Adversarial loss (Wasserstein)
    - Residual MAE
    - Max-intensity constraint (reviewer concern 3.1)
    - Average-intensity constraint


TODO I want the film layering but not the other things as the shapes wont align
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
# Project paths — same as flow matching scripts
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
# GAN-specific source
GAN_SRC_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"CORDEX_ML_TF/models/DeltaGAN"
)

sys.path.append(SRC_DIR)
sys.path.append(GAN_SRC_DIR)

# Shared preprocessing from the diffusion/flow scripts
from src.process_input_training_data import (
    preprocess_input_data,
    create_dataset,
    prepare_static_fields,
)

# GAN-specific model builders and layers
from src.layers import (
    res_block_initial, BicubicUpSampling2D, upsample, conv_block,
    down_block, up_block, TimeFilmLayer, SEBlock, SelfAttention2D, CBAMBlock,
)
from src.models import unet, res_gan, critic
from src.gan import (
    WGAN_Cascaded_IP, GeneratorCheckpoint, DiscriminatorCheckpoint,
    PredictionCallback, generator_loss, discriminator_loss,
)


# =============================================================================
# 1.  Configuration
# =============================================================================

def load_config(config_file: str) -> dict:
    with open(config_file, "r") as f:
        config = json.load(f)

    config["model_name"]       = "ResidualGAN_IntensityConstraint"
    config["batch_size"]       = 32
    config["epochs"]           = 200
    config["itensity_weight"]  = 4.25
    config["av_int_weight"]    = 1
    config["ad_loss_factor"]   = 0.01
    config["discrim_steps"]    = 3
    config["gp_weight"]        = 10

    orog_tag = config.get("orog_fields", "none")
    region   = config.get("region", "unknown")
    varname  = config["output_varname"]
    config["model_name"] = (
        f'ResidualGAN_{varname}_{region}_orog{orog_tag}_intensity'
    )

    out_dir = f'{config["output_folder"]}/{config["model_name"]}'
    os.makedirs(out_dir, exist_ok=True)

    return config


# =============================================================================
# 2.  Data Loading — reuse preprocess_input_data from diffusion scripts
# =============================================================================

def load_and_preprocess(config: dict):
    """Same data loading as flow matching scripts."""
    stacked_X, y, orog, config = preprocess_input_data(config)
    y['time'] = pd.to_datetime(y.time.dt.strftime("%Y-%m-%d"))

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
            y[output_varname]= np.log(y[output_varname] * conversion_factor + config["delta"])

    common_times = stacked_X.time.to_index().intersection(y.time.to_index())
    stacked_X = stacked_X.sel(time=common_times)
    y = y.sel(time=common_times)  # y is already a Dataset returned by preprocess_input_data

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
# 3.  TF Dataset helpers — same as flow matching
# =============================================================================

def build_tf_datasets(stacked_X, y, config: dict):
    BATCH_SIZE     = int(config["batch_size"])
    output_varname = config["output_varname"]

    start_time    = stacked_X.time.min()
    end_time_full = stacked_X.time.max()

    # Split point: reserve last ~3 years for validation.
    val_offset = pd.Timedelta(days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1)
    end_time_train = end_time_full - val_offset
    start_time_val = end_time_train  # same boundary used for both sides

    train_size = stacked_X.sel(time=slice(start_time, end_time_train)).time.size
    eval_times = BATCH_SIZE * (train_size // BATCH_SIZE)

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
# 4.  Checkpoint callbacks — matching flow matching convention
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


class GAN_PredictionCallback(tf.keras.callbacks.Callback):
    """
    Saves qualitative prediction panels every N epochs.
    Column layout: [UNet | GAN | Ground Truth]
    Matches the flow matching PredictionCallbackFlow format.
    """

    def __init__(
        self,
        wgan_obj,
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
    ):
        super().__init__()
        self.wgan         = wgan_obj
        self.unet         = wgan_obj.unet
        self.generator    = wgan_obj.generator
        self.orog_bool    = orog_bool
        self.save_dir     = save_dir
        self.batch_size   = batch_size
        self.output_mean  = output_mean
        self.output_std   = output_std
        self.varname      = varname
        self.plot_every   = plot_every
        self.n_panels     = n_panels

        self.x1_tensor   = tf.cast(x_input[0].values[:batch_size], tf.float32)
        self.doy_tensor  = tf.cast(x_input[1].values[:batch_size], tf.float32)
        self.y_tensor    = tf.cast(y_input.values[:batch_size], tf.float32)
        self.orog_tensor = tf.cast(orog, tf.float32)

        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.plot_every != 0:
            return

        tf.random.set_seed(42)
        orog_vector = WGAN_Cascaded_IP.expand_conditional_inputs(
            self.orog_tensor, self.batch_size)

        unet_args = (
            [self.x1_tensor, orog_vector, self.doy_tensor]
            if self.orog_bool
            else [self.x1_tensor, self.doy_tensor]
        )
        unet_pred = self.unet(unet_args, training=False)

        # Sample noise
        latent_dim = [tuple(self.generator.inputs[i].shape[1:])
                      for i in range(len(self.generator.inputs) - 1)]
        noise_low  = tf.random.normal(shape=(self.batch_size,) + latent_dim[0])
        noise_high = tf.random.normal(shape=(self.batch_size,) + latent_dim[1])

        gan_end_args = unet_args
        gan_pred = self.generator(
            [noise_low, noise_high, unet_pred] + gan_end_args,
            training=False,
        )

        # Reconstruct physical units
        if self.varname == "pr":
            unet_out = tf.math.exp(unet_pred) - 1.0
            gan_out  = tf.math.exp(unet_pred + gan_pred) - 1.0
            true_out = tf.math.exp(tf.expand_dims(self.y_tensor, -1)) - 1.0
        else:
            unet_out = tf.squeeze(unet_pred) * self.output_std + self.output_mean
            gan_out  = tf.squeeze(unet_pred + gan_pred) * self.output_std + self.output_mean
            true_out = self.y_tensor * self.output_std + self.output_mean

        for i in range(min(self.n_panels, self.batch_size)):
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            if self.varname == "pr":
                for ax, data, title in zip(
                    axes,
                    [unet_out[i, ..., 0], gan_out[i, ..., 0], true_out[i, ..., 0]],
                    ["UNet", "GAN", "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap="viridis", vmin=0, vmax=100, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")
            else:
                vmin = float(tf.reduce_min(true_out[i]).numpy())
                vmax = float(tf.reduce_max(true_out[i]).numpy())
                for ax, data, title in zip(
                    axes,
                    [unet_out[i], gan_out[i, ..., 0], true_out[i]],
                    ["UNet", "GAN", "Ground Truth"],
                ):
                    ax.imshow(data.numpy(), cmap="RdBu_r", vmin=vmin, vmax=vmax, origin="upper")
                    ax.set_title(title)
                    ax.axis("off")

            fname = os.path.join(self.save_dir, f"epoch_{epoch+1:04d}_sample_{i:02d}.png")
            plt.tight_layout()
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            plt.close(fig)

        print(
            f"\n[GANCallback] Epoch {epoch+1}: "
            f"saved {min(self.n_panels, self.batch_size)} panels → {self.save_dir}"
        )


# =============================================================================
# 5.  Main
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
    n_output_channels = config["n_output_channels"]

    print("orog_bool:  ", orog_bool)
    print("Model name: ", config["model_name"])

    # ------------------------------------------------------------------ #
    # Data — same pipeline as flow matching
    # ------------------------------------------------------------------ #
    stacked_X, y, orog, output_means, output_stds, config = load_and_preprocess(config)
    train_data, val_data, start_time_val, end_time = build_tf_datasets(stacked_X, y, config)

    # ------------------------------------------------------------------ #
    # Models
    # ------------------------------------------------------------------ #
    # Precipitation uses a leaky activation; other variables use linear.
    unet_final_activation = (
        tf.keras.layers.LeakyReLU(0.01) if output_varname == "pr" else "linear"
    )

    unet_model = unet(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation=unet_final_activation,
        orog_predictor=orog_bool
    )
    generator_model = res_gan(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation="linear",
        orog_predictor=orog_bool
    )
    d_model = critic(
        tuple(output_shape) + (n_output_channels,),
        tuple(input_shape) + (n_channels,),
        conditioning=False,
    )

    unet_model.summary()
    generator_model.summary()
    d_model.summary()

    noise_dim = [
        tuple(generator_model.inputs[i].shape[1:])
        for i in range(len(generator_model.inputs) - 1)
    ]
    print(f"Noise dimensions: {noise_dim}")

    # ------------------------------------------------------------------ #
    # Optimisers
    # ------------------------------------------------------------------ #
    lr_schedule_unet = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=config.get("learning_rate_unet", 0.00005),
        decay_steps=config["decay_steps"],
        decay_rate=config["decay_rate_gan"] ** 2,
    )
    lr_schedule_gan = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=config["learning_rate"],
        decay_steps=config["decay_steps"],
        decay_rate=config["decay_rate_gan"],
    )

    unet_optimizer = keras.optimizers.Adam(
        learning_rate=lr_schedule_unet,
        beta_1=config["beta_1"], beta_2=config["beta_2"],
    )
    generator_optimizer = keras.optimizers.Adam(
        learning_rate=lr_schedule_gan,
        beta_1=config["beta_1"], beta_2=config["beta_2"],
    )
    discriminator_optimizer = keras.optimizers.Adam(
        learning_rate=config["learning_rate"],
        beta_1=config["beta_1"], beta_2=config["beta_2"],
    )

    # ------------------------------------------------------------------ #
    # WGAN model
    # ------------------------------------------------------------------ #
    wgan = WGAN_Cascaded_IP(
        discriminator=d_model,
        generator=generator_model,
        latent_dim=noise_dim,
        discriminator_extra_steps=config["discrim_steps"],
        ad_loss_factor=config["ad_loss_factor"],
        orog=tf.convert_to_tensor(orog.values, "float32"),
        gp_weight=config["gp_weight"],
        unet=unet_model,
        train_unet=True,
        intensity_weight=config["itensity_weight"],
        average_intensity_weight=config.get("av_int_weight", 1.0),
        varname=output_varname,
        orog_bool=orog_bool,
    )

    wgan.compile(
        d_optimizer=discriminator_optimizer,
        g_optimizer=generator_optimizer,
        g_loss_fn=generator_loss,
        d_loss_fn=discriminator_loss,
        u_optimizer=unet_optimizer,
        u_loss_fn=tf.keras.losses.mean_squared_error,
    )

    # ------------------------------------------------------------------ #
    # Callbacks — same pattern as flow matching
    # ------------------------------------------------------------------ #
    out_dir = f'{config["output_folder"]}/{config["model_name"]}'

    gen_ckpt  = ModelCheckpointCallback(generator_model, f"{out_dir}/generator",     period=5)
    disc_ckpt = ModelCheckpointCallback(d_model,         f"{out_dir}/discriminator",  period=5)
    unet_ckpt = ModelCheckpointCallback(unet_model,      f"{out_dir}/unet",           period=5)

    x_input_val = [
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE)),
        stacked_X.sel(time=slice(start_time_val, end_time)).isel(
            time=slice(0, BATCH_SIZE)).time.dt.dayofyear,
    ]
    y_input_val = y[output_varname].sel(
        time=slice(start_time_val, end_time)).isel(time=slice(0, BATCH_SIZE))

    pred_callback = GAN_PredictionCallback(
        wgan_obj    = wgan,
        x_input     = x_input_val,
        y_input     = y_input_val,
        save_dir    = out_dir,
        batch_size  = BATCH_SIZE,
        orog        = orog.values,
        output_mean = output_means[output_varname].values if output_varname != "pr" else None,
        output_std  = output_stds[output_varname].values  if output_varname != "pr" else None,
        varname     = output_varname,
        orog_bool   = orog_bool,
        plot_every  = 5,
        n_panels    = 8,
    )

    # ------------------------------------------------------------------ #
    # Save config
    # ------------------------------------------------------------------ #
    with open(f"{out_dir}/config_info.json", "w") as f:
        json.dump(config, f, indent=2)

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    history = wgan.fit(
        train_data,
        epochs          = config["epochs"],
        verbose         = 1,
        callbacks       = [gen_ckpt, disc_ckpt, unet_ckpt, pred_callback],
        validation_data = val_data,
    )

    pd.DataFrame(history.history).to_csv(f"{out_dir}/training_loss.csv", index=False)
    print("Training complete. Losses saved to", f"{out_dir}/training_loss.csv")


if __name__ == "__main__":
    main()