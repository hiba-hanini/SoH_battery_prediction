"""Entraîne le modèle LightGBM sur les variables électrochimiques partagées (soh_features)."""

import argparse
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from submissions.lightgbm_soh_features.soh_features import RAW, build_pairs

ROOT = Path(__file__).resolve().parent
DEFAULT_ROUNDS = 600
DEFAULT_SEED = 20261116


def train(data, rounds=DEFAULT_ROUNDS, seed=DEFAULT_SEED):
    X, y, w, meta = build_pairs(data)
    params = {
        "objective": "l1",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": seed,
        "verbosity": -1,
    }
    dataset = lgb.Dataset(X, label=y, weight=w)
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    return booster, len(y), int(meta["cell_id"].nunique())


def main():
    parser = argparse.ArgumentParser(description="Entraînement LightGBM + soh_features.")
    parser.add_argument("--data", type=Path, default=ROOT / "train.parquet")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "submissions/lightgbm_soh_features/model.txt",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    columns = ["cell_id", "domain_id", "point_index", "soh_pct", *RAW]
    data = pd.read_parquet(args.data, columns=columns)
    booster, n_pairs, n_cells = train(data, rounds=args.rounds, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_str = booster.model_to_string()
    args.output.write_text(model_str, encoding="utf-8")
    size_mb = len(model_str.encode("utf-8")) / (1024 * 1024)
    print(
        f"Modèle sauvegardé dans {args.output} | "
        f"{n_cells} cellules, {n_pairs} paires, {booster.num_feature()} features, "
        f"{size_mb:.2f} Mo"
    )


if __name__ == "__main__":
    main()
