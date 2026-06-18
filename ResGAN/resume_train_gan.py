"""
Resume training for Residual cGAN with Intensity Constraint
============================================================
Identical architecture to train_gan.py, but:
  - Finds the most recent saved weights automatically
  - Loads them into freshly-built models via model.load_weights()
  - Resumes fit() from the correct epoch using initial_epoch=

NOTE on load_model vs load_weights
-----------------------------------
The checkpoint callbacks in train_gan.py save weights-only files
(*_epochNNNN.weights.h5).  tf.keras.models.load_model() requires a
full SavedModel or full-Keras model file, which was not produced, so
we build the architecture first and then call model.load_weights().
The custom_objects dict is provided below for reference if you ever
switch to saving full models.
"""

# =============================================================================
# Imports
# =============================================================================
import os
import re
import sys
import glob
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

# =============================================================================
# Project paths — same as train_gan.py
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
GAN_SRC_DIR = (
    r"/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/"
    r"CORDEX_ML_TF/models/DeltaGAN"
)

sys.path.append(SRC_DIR)
sys.path.append(GAN_SRC_DIR)

from src.process_input_training_data import (
    preprocess_input_data,
    create_dataset,
    prepare_static_fields,
)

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
# Custom objects dict — needed if switching to full model save/load
# =============================================================================
CUSTOM_OBJECTS = {
    "WGAN_Cascaded_IP":        WGAN_Cascaded_IP,
    "SEBlock":                  SEBlock,
    "SelfAttention2D":          SelfAttention2D,
    "CBAMBlock":                CBAMBlock,
    "TimeFilmLayer":            TimeFilmLayer,
    "BicubicUpSampling2D":      BicubicUpSampling2D,
    "generator_loss":           generator_loss,
    "discriminator_loss":       discriminator_loss,
}


# =============================================================================
# 1.  Configuration  (identical to train_gan.py)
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
# 2.  Weight discovery — find the most recently written epoch files
# =============================================================================

def find_latest_weights(out_dir: str):
    """
    Returns (unet_path, generator_path, discriminator_path, start_epoch).
    Matches files like  unet_epoch0035.weights.h5
    Picks the highest epoch number with all three components present.
    """
    unet_files  = glob.glob(os.path.join(out_dir, "unet_epoch*.weights.h5"))
    gen_files   = glob.glob(os.path.join(out_dir, "generator_epoch*.weights.h5"))
    disc_files  = glob.glob(os.path.join(out_dir, "discriminator_epoch*.weights.h5"))

    def epoch_num(path):
        m = re.search(r'epoch(\d+)', os.path.basename(path))
        return int(m.group(1)) if m else -1

    unet_epochs  = {epoch_num(p): p for p in unet_files}
    gen_epochs   = {epoch_num(p): p for p in gen_files}
    disc_epochs  = {epoch_num(p): p for p in disc_files}

    common_epochs = sorted(
        set(unet_epochs) & set(gen_epochs) & set(disc_epochs),
        reverse=True,
    )

    if not common_epochs:
        raise FileNotFoundError(
            f"No complete weight checkpoints found in {out_dir}. "
            "Run train_gan.py first."
        )

    best = common_epochs[0]
    print(f"[Resume] Found complete checkpoint at epoch {best}")
    return unet_epochs[best], gen_epochs[best], disc_epochs[best], best


# =============================================================================
# 3.  Data loading  (identical to train_gan.py)
# =============================================================================

def load_and_preprocess(config: dict):
    stacked_X, y, orog, config = preprocess_input_data(config)
    y['time'] = pd.to_datetime(y.time.dt.strftime("%Y-%m-%d"))

    try:
        orog = orog.transpose("y", "x")
    except Exception:
        orog = orog.transpose("lat", "lon")

    output_means   = xr.open_dataset(config["means_output"])
    output_stds    = xr.open_dataset(config["stds_output"])
    output_varname = config["output_varname"]

    if output_varname == "pr":
        config["delta"]             = 1
        conversion_factor           = 86400
        config["conversion_factor"] = conversion_factor
        if config["norm"] == "log":
            y[output_varname] = np.log(y[output_varname] * conversion_factor + config["delta"])

    common_times = stacked_X.time.to_index().intersection(y.time.to_index())
    stacked_X = stacked_X.sel(time=common_times)
    y         = y.sel(time=common_times)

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
# 4.  TF Dataset helpers  (identical to train_gan.py)
# =============================================================================

def build_tf_datasets(stacked_X, y, config: dict):
    BATCH_SIZE     = int(config["batch_size"])
    output_varname = config["output_varname"]

    start_time    = stacked_X.time.min()
    end_time_full = stacked_X.time.max()

    val_offset     = pd.Timedelta(days=((365 * 3) // BATCH_SIZE) * BATCH_SIZE - 1)
    end_time_train = end_time_full - val_offset
    start_time_val = end_time_train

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
# 5.  Checkpoint callbacks  (identical to train_gan.py)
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
    def __init__(
        self, wgan_obj, x_input, y_input, save_dir: str,
        batch_size: int = 16, orog=None, output_mean=None, output_std=None,
        varname: str = "pr", orog_bool: bool = True,
        plot_every: int = 5, n_panels: int = 8,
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

        latent_dim = [tuple(self.generator.inputs[i].shape[1:])
                      for i in range(len(self.generator.inputs) - 1)]
        noise_low  = tf.random.normal(shape=(self.batch_size,) + latent_dim[0])
        noise_high = tf.random.normal(shape=(self.batch_size,) + latent_dim[1])

        gan_end_args = unet_args
        gan_pred = self.generator(
            [noise_low, noise_high, unet_pred] + gan_end_args,
            training=False,
        )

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
# 6.  Main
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
    print("Batch size: ", BATCH_SIZE)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    stacked_X, y, orog, output_means, output_stds, config = load_and_preprocess(config)
    train_data, val_data, start_time_val, end_time = build_tf_datasets(stacked_X, y, config)

    # ------------------------------------------------------------------ #
    # Build models  (must match the saved architecture exactly)
    # ------------------------------------------------------------------ #
    unet_final_activation = (
        tf.keras.layers.LeakyReLU(0.01) if output_varname == "pr" else "linear"
    )

    unet_model = unet(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation=unet_final_activation,
        orog_predictor=orog_bool,
    )
    generator_model = res_gan(
        input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
        final_activation="linear",
        orog_predictor=orog_bool,
    )
    d_model = critic(
        tuple(output_shape) + (n_output_channels,),
        tuple(input_shape) + (n_channels,),
        conditioning=False,
    )

    # ------------------------------------------------------------------ #
    # Discover and load the most recent weight checkpoint
    # ------------------------------------------------------------------ #
    out_dir = f'{config["output_folder"]}/{config["model_name"]}'
    unet_wt, gen_wt, disc_wt, start_epoch = find_latest_weights(out_dir)

    print(f"[Resume] Loading unet  weights: {unet_wt}")
    unet_model.load_weights(unet_wt)

    print(f"[Resume] Loading generator weights: {gen_wt}")
    generator_model.load_weights(gen_wt)

    print(f"[Resume] Loading discriminator weights: {disc_wt}")
    d_model.load_weights(disc_wt)

    print(f"[Resume] Weights loaded successfully. Resuming from epoch {start_epoch + 1}.")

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
    noise_dim = [
        tuple(generator_model.inputs[i].shape[1:])
        for i in range(len(generator_model.inputs) - 1)
    ]
    print(f"Noise dimensions: {noise_dim}")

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
    # Callbacks
    # ------------------------------------------------------------------ #
    gen_ckpt  = ModelCheckpointCallback(generator_model, f"{out_dir}/generator",    period=5)
    disc_ckpt = ModelCheckpointCallback(d_model,         f"{out_dir}/discriminator", period=5)
    unet_ckpt = ModelCheckpointCallback(unet_model,      f"{out_dir}/unet",          period=5)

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
    # Train — resume from start_epoch
    # ------------------------------------------------------------------ #
    history = wgan.fit(
        train_data,
        epochs          = config["epochs"],
        initial_epoch   = start_epoch,   # tells Keras to start numbering here
        verbose         = 1,
        callbacks       = [gen_ckpt, disc_ckpt, unet_ckpt, pred_callback],
        validation_data = val_data,
    )

    pd.DataFrame(history.history).to_csv(f"{out_dir}/training_loss_resumed.csv", index=False)
    print("Training complete. Losses saved to", f"{out_dir}/training_loss_resumed.csv")


if __name__ == "__main__":
    main()
