from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import argparse
from submissions.lightgbm.submission import anchor, build_features

ROOT = Path(__file__).resolve().parent
SEED = 20261116
ORIGINS_PER_CELL = 100
TARGETS_PER_ORIGIN = 10
ROUNDS = 800

PARAMS = {
    "objective": "mae", "learning_rate": 0.02, "num_leaves": 15,
    "min_data_in_leaf": 500, "feature_fraction": 0.7,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
    "seed": SEED, "verbosity": -1, "deterministic": True,
}


def make_pairs(data):
    """
    retourne (X, y) pour l'entraînement LightGBM, en échantillonnant des paires (origine, cible)
    origine : un point de la cellule, cible : un point ultérieur avec EFC plus élevé

    """
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for _, cell in data.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        if len(cell) < 2:
            continue
        efc = cell["EFC"].to_numpy(float)
        soh = cell["soh_pct"].to_numpy(float)
        for origin in rng.integers(0, len(cell) - 1, ORIGINS_PER_CELL):
            targets = rng.integers(origin + 1, len(cell), TARGETS_PER_ORIGIN)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            history = cell.iloc[: origin + 1]
            xs.append(build_features(history, efc[targets]))
            ys.append(soh[targets] - anchor(history)[0])
    return np.vstack(xs), np.concatenate(ys)


def train(data):
    x, y = make_pairs(data)
    return lgb.train(PARAMS, lgb.Dataset(x, y), num_boost_round=ROUNDS)


def score(model, data):
    """Même protocole que evaluate_future_soh.py (une origine toutes les 8 lignes)."""
    errors = []
    for _, cell in data.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        efc = cell["EFC"].to_numpy(float)
        soh = cell["soh_pct"].to_numpy(float)
        xs, anchors, truth = [], [], []
        for origin in range(0, len(cell), 8):
            targets = np.arange(origin + 8, len(cell), 8)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            history = cell.iloc[: origin + 1]
            xs.append(build_features(history, efc[targets]))
            anchors.append(np.full(len(targets), anchor(history)[0]))
            truth.append(soh[targets])
        if xs:
            anchors = np.concatenate(anchors)
            predicted = np.clip(anchors + model.predict(np.vstack(xs)), 0, 110)
            truth = np.concatenate(truth)
            # (erreur du modèle, erreur si on répète le dernier SoH mesuré)
            errors.append((np.abs(predicted - truth).mean(), np.abs(anchors - truth).mean()))
    return np.mean(errors, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=ROOT / "train.parquet", type=Path)
    parser.add_argument("--cv", action="store_true")
    args = parser.parse_args()
    data = pd.read_parquet(args.data)

    if args.cv:
        for domain in sorted(data["domain_id"].unique()):
            held = data["domain_id"] == domain
            model_mae, naive_mae = score(train(data[~held]), data[held])
            print(f"{domain} ({data[held]['cell_id'].nunique()} cellules) : "
                  f"LightGBM {model_mae:.3f} | dernier SoH répété {naive_mae:.3f}")
        return

    path = ROOT / "submissions/lightgbm/model.txt"
    path.write_text(train(data).model_to_string(), encoding="utf-8")
    print(f"Modèle sauvegardé dans {path}")


if __name__ == "__main__":
    main()
