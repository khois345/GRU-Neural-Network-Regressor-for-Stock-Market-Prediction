#!/usr/bin/env bash
set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n stock_pred_env python=3.10.19

conda activate stock_pred_env

pip install --upgrade pip
python -m pip install "tensorflow[and-cuda]==2.19.0"
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"

conda install -y -c conda-forge numpy pandas matplotlib scikit-learn scipy jupyter ipykernel