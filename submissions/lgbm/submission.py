from pathlib import Path

import lightgbm as lgb

try:
    from .soh_features import predict_soh
except ImportError:
    from submissions.lgbm.soh_features import predict_soh


def load_model():
    path = Path(__file__).resolve().with_name("model.txt")
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def predict(model, history_df, target_efc):
    return predict_soh(model, history_df, target_efc)
