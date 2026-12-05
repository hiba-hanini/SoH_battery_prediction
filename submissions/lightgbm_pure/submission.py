"""Daher submission using LightGBM without a physics-model component."""

from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submissions.lightgbm_pure.features import predict as predict_features


def load_model() -> lgb.Booster:
    model_path = Path(__file__).with_name("model.txt")
    return lgb.Booster(model_file=str(model_path))


def predict(model: lgb.Booster, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    return predict_features(model, history_df, target_efc)
