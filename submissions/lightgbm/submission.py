from pathlib import Path

import lightgbm as lgb
import numpy as np

# Colonnes lues sur la dernière ligne (l'origine de la prévision)
BASE = [
    "EFC", "age_days", "delta_EFC", "duration_hours", "v_mean", "v_std",
    "i_mean", "i_std", "i_rms", "t_mean", "t_min", "t_max", "t_delta",
    "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "high_soc_hours_cumulative",
    "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu",
]
# Habitudes d'usage récentes, moyennées sur les WINDOW dernières lignes
RECENT = ["v_mean", "i_rms", "t_mean", "soc_mean", "soc_std", "rest_fraction"]
WINDOW = 50


def anchor(history):
    """Dernier SoH mesuré (100 % avant le premier CU) et son EFC."""
    last = history.iloc[-1]
    if np.isfinite(last["soh_last_cu"]):
        return float(last["soh_last_cu"]), float(last["EFC_last_cu"])
    return 100.0, 0.0


def build_features(history, target_efc):
    """Une ligne de caractéristiques par EFC cible."""
    last = history.iloc[-1]
    efc = float(last["EFC"])
    soh, soh_efc = anchor(history)
    recent = history[RECENT].tail(WINDOW).mean()
    # Vitesse de dégradation observée depuis le début de la vie
    rate = (100.0 - soh) / soh_efc if soh_efc > 0 else np.nan

    common = np.concatenate([
        last[BASE].to_numpy(dtype=float),
        recent.to_numpy(dtype=float),
        [efc - soh_efc, rate],
    ])
    horizon = np.asarray(target_efc, dtype=float) - efc
    return np.column_stack([
        np.tile(common, (len(horizon), 1)),
        horizon,
        horizon + (efc - soh_efc),
        rate * horizon,
    ])


def load_model():
    path = Path(__file__).with_name("model.txt")
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


def predict(model, history_df, target_efc):
    # Le modèle prédit la variation de SoH par rapport au dernier SoH mesuré
    change = model.predict(build_features(history_df, target_efc), num_threads=1)
    return np.clip(anchor(history_df)[0] + change, 0.0, 110.0)
