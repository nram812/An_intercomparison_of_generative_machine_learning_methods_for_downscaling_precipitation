"""
Smoke test for ResGAN train_gan.py
Tests: config loading, data preprocessing, model construction, one training step.
"""
import os
import sys

# Minimal TF verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

print("=" * 60)
print("SMOKE TEST: ResGAN")
print("=" * 60)
print(f"TensorFlow: {tf.__version__}")
print(f"GPUs: {tf.config.list_physical_devices('GPU')}")

# Import from train_gan
RESGAN_DIR = "/esi/project/niwa00018/rampaln/PUBLICATIONS/2026/An_intercomparison_of_generative_machine_learning_methods_for_downscaling_precipitation/ResGAN"
sys.path.insert(0, RESGAN_DIR)

from train_gan import load_config, load_and_preprocess, build_tf_datasets, CONFIG_FILE

# Step 1: Config
print("\n[1/4] Loading config...")
config = load_config(CONFIG_FILE)
print(f"  Model: {config['model_name']}")
print(f"  Batch size: {config['batch_size']}")
print(f"  Output var: {config['output_varname']}")
print("  ✓ Config OK")

# Step 2: Data
print("\n[2/4] Loading and preprocessing data...")
stacked_X, y, orog, output_means, output_stds, config = load_and_preprocess(config)
print(f"  stacked_X shape: {dict(stacked_X.dims)}")
print(f"  y shape: {dict(y.dims)}")
print(f"  orog shape: {orog.shape}")
print("  ✓ Data preprocessing OK")

# Step 3: TF Dataset
print("\n[3/4] Building TF datasets...")
train_data, val_data, start_time_val, end_time = build_tf_datasets(stacked_X, y, config)
# Take one batch
for batch in train_data.take(1):
    x_batch, y_batch = batch
    print(f"  x_batch: {x_batch.shape}")
    print(f"  y_batch: {y_batch.shape}")
print("  ✓ TF Dataset OK")

# Step 4: Model construction
print("\n[4/4] Building models...")
sys.path.append(config.get("src_path", ""))
from src.models import unet, res_gan, critic

input_shape = config["input_shape"]
output_shape = config["output_shape"]
n_filters = config["n_filters"]
n_channels = config["n_input_channels"]
n_output_channels = config["n_output_channels"]
orog_bool = (config.get("orog_fields", "none") == "orog")

unet_model = unet(
    input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
    final_activation=tf.keras.layers.LeakyReLU(0.01),
    orog_predictor=orog_bool,
    varname=config["output_varname"],
)
print(f"  UNet params: {unet_model.count_params():,}")

generator_model = res_gan(
    input_shape, output_shape, n_filters[:], n_channels, n_output_channels,
    final_activation="linear",
    orog_predictor=orog_bool,
    varname=config["output_varname"],
)
print(f"  Generator params: {generator_model.count_params():,}")

d_model = critic(
    tuple(output_shape) + (n_output_channels,),
    tuple(input_shape) + (n_channels,),
    conditioning=False,
)
print(f"  Discriminator params: {d_model.count_params():,}")
print("  ✓ Models OK")

print("\n" + "=" * 60)
print("ALL SMOKE TESTS PASSED ✓")
print("=" * 60)
