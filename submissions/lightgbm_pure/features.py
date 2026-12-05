"""Causal feature engineering for a standalone LightGBM SoH model."""

import numpy as np
import pandas as pd

INPUT_FEATURES = [
    "EFC",
    "age_days",
    "v_mean",
    "v_std",
    "i_mean",
    "i_std",
    "i_rms",
    "t_mean",
    "t_min",
    "t_max",
    "t_delta",
    "soc_mean",
    "soc_std",
    "soc_delta",
    "rest_fraction",
    "charge_Ah",
    "discharge_Ah",
    "max_rest_hours",
    "duration_hours",
    "delta_EFC",
    "high_soc_hours_cumulative",
    "hot_hours_cumulative",
    "cold_hours_cumulative",
    "high_c_rate_hours_cumulative",
    "has_cu",
    "soh_last_cu",
    "EFC_last_cu",
]

SUMMARY_FEATURES = (
    "v_mean",
    "v_std",
    "i_mean",
    "i_std",
    "i_rms",
    "t_mean",
    "t_min",
    "t_max",
    "soc_mean",
    "soc_std",
    "rest_fraction",
    "charge_Ah",
    "discharge_Ah",
    "duration_hours",
    "max_rest_hours",
)

ORIGIN_FEATURES = (
    [f"last_{name}" for name in INPUT_FEATURES]
    + [f"median_{name}" for name in SUMMARY_FEATURES]
    + [f"recent_{name}" for name in SUMMARY_FEATURES]
    + [
        "origin_rows",
        "age_per_efc",
        "efc_since_cu",
        "n_cu",
        "fade_since_first_cu",
        "slope_all_cu",
        "slope_last_cu",
        "slope_previous_cu",
    ]
)
PAIR_FEATURES = ["horizon_origin", "horizon_cu", "target_efc", "sqrt_gain"]
FEATURE_NAMES = ORIGIN_FEATURES + PAIR_FEATURES


def _numeric_history(history_df: pd.DataFrame) -> dict[str, np.ndarray]:
    arrays = {}
    for name in INPUT_FEATURES:
        if name not in history_df:
            arrays[name] = np.full(len(history_df), np.nan, dtype=np.float64)
        else:
            arrays[name] = pd.to_numeric(history_df[name], errors="coerce").to_numpy(
                dtype=np.float64
            )
    return arrays


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    centered_x = x - x.mean()
    denominator = float(np.dot(centered_x, centered_x))
    if denominator <= 1e-12:
        return float("nan")
    return float(np.dot(centered_x, y - y.mean()) / denominator)


def origin_features(
    history_df: pd.DataFrame,
) -> tuple[np.ndarray, float, float, float]:
    """Build causal origin features and return SoH/EFC anchor information."""
    if history_df.empty:
        raise ValueError("L'historique ne peut pas être vide.")

    arrays = _numeric_history(history_df)
    last = np.array([arrays[name][-1] for name in INPUT_FEATURES], dtype=np.float64)

    medians = []
    recent_medians = []
    for name in SUMMARY_FEATURES:
        values = arrays[name]
        finite = values[np.isfinite(values)]
        medians.append(float(np.median(finite)) if finite.size else float("nan"))

        recent = values[-64:]
        finite_recent = recent[np.isfinite(recent)]
        recent_medians.append(
            float(np.median(finite_recent)) if finite_recent.size else float("nan")
        )

    valid_cu = np.isfinite(arrays["EFC_last_cu"]) & np.isfinite(
        arrays["soh_last_cu"]
    )
    cu_efc = arrays["EFC_last_cu"][valid_cu]
    cu_soh = arrays["soh_last_cu"][valid_cu]
    if cu_efc.size:
        unique_efc, first_indices = np.unique(cu_efc, return_index=True)
        cu_efc, cu_soh = unique_efc, cu_soh[first_indices]
        anchor_efc = float(cu_efc[-1])
        anchor_soh = float(cu_soh[-1])
        fade = float(cu_soh[0] - cu_soh[-1])
    else:
        anchor_efc, anchor_soh, fade = 0.0, 100.0, 0.0

    origin_efc = (
        float(arrays["EFC"][-1]) if np.isfinite(arrays["EFC"][-1]) else 0.0
    )
    age = (
        float(arrays["age_days"][-1])
        if np.isfinite(arrays["age_days"][-1])
        else 0.0
    )
    stats = np.array(
        [
            float(len(history_df)),
            age / max(origin_efc, 1.0),
            origin_efc - anchor_efc,
            float(len(cu_efc)),
            fade,
            _slope(cu_efc, cu_soh),
            _slope(cu_efc[-2:], cu_soh[-2:]),
            _slope(cu_efc[-3:-1], cu_soh[-3:-1]),
        ],
        dtype=np.float64,
    )
    features = np.concatenate([last, medians, recent_medians, stats]).astype(
        np.float32
    )
    return features, anchor_soh, anchor_efc, origin_efc


def pair_matrix(
    history_df: pd.DataFrame, target_efc: np.ndarray
) -> tuple[np.ndarray, float]:
    targets = np.asarray(target_efc, dtype=np.float64).reshape(-1)
    origin, anchor_soh, anchor_efc, origin_efc = origin_features(history_df)
    pair = np.column_stack(
        [
            targets - origin_efc,
            targets - anchor_efc,
            targets,
            np.sqrt(np.maximum(targets, 0.0)) - np.sqrt(max(anchor_efc, 0.0)),
        ]
    ).astype(np.float32)
    repeated_origin = np.repeat(origin[None, :], len(targets), axis=0)
    return np.column_stack([repeated_origin, pair]), anchor_soh


def build_training_pairs(
    data: pd.DataFrame, origin_stride: int = 8, target_stride: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create future training pairs, weighting each cell equally."""
    x_chunks, y_chunks, weight_chunks = [], [], []
    ordered = data.sort_values(["cell_id", "point_index"], kind="mergesort")
    for _, cell in ordered.groupby("cell_id", sort=False):
        cell = cell.reset_index(drop=True)
        efc = cell["EFC"].to_numpy(dtype=np.float64)
        soh = cell["soh_pct"].to_numpy(dtype=np.float64)
        cell_x, cell_y = [], []
        for origin in range(0, len(cell), origin_stride):
            targets = np.arange(origin + target_stride, len(cell), target_stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            matrix, anchor_soh = pair_matrix(cell.iloc[: origin + 1], efc[targets])
            valid = np.isfinite(soh[targets])
            if valid.any():
                cell_x.append(matrix[valid])
                cell_y.append(soh[targets[valid]] - anchor_soh)
        if cell_x:
            cell_target = np.concatenate(cell_y).astype(np.float32)
            x_chunks.append(np.vstack(cell_x))
            y_chunks.append(cell_target)
            weight_chunks.append(
                np.full(len(cell_target), 1e4 / len(cell_target), dtype=np.float32)
            )

    if not x_chunks:
        raise ValueError("Aucune paire d'entraînement exploitable.")
    return np.vstack(x_chunks), np.concatenate(y_chunks), np.concatenate(weight_chunks)


def predict(model, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    targets = np.asarray(target_efc, dtype=np.float64)
    if targets.ndim == 0:
        targets = np.atleast_1d(targets)
    flat_targets = targets.reshape(-1)
    if not flat_targets.size:
        return np.empty(targets.shape, dtype=np.float64)

    matrix, anchor_soh = pair_matrix(history_df, flat_targets)
    predictions = anchor_soh + model.predict(matrix, num_threads=1)
    if len(flat_targets) > 1:
        order = np.argsort(flat_targets, kind="mergesort")
        predictions[order] = np.minimum.accumulate(predictions[order])
    predictions = np.clip(predictions, 0.0, anchor_soh + 1.0)
    return predictions.reshape(targets.shape)
