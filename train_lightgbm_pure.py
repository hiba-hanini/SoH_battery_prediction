"""Train the standalone LightGBM SoH model without physics features."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from submissions.lightgbm_pure.features import (
    FEATURE_NAMES,
    INPUT_FEATURES,
    build_training_pairs,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_ROUNDS = 600
DEFAULT_SEED = 2026


def train(data: pd.DataFrame, rounds: int, seed: int) -> tuple[lgb.Booster, int]:
    features, target, weights = build_training_pairs(data)
    params = {
        "objective": "l1",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "verbosity": -1,
        "num_threads": 8,
    }
    dataset = lgb.Dataset(
        features,
        label=target,
        weight=weights,
        feature_name=FEATURE_NAMES,
        free_raw_data=False,
    )
    return lgb.train(params, dataset, num_boost_round=rounds), len(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "train.parquet")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "submissions/lightgbm_pure/model.txt",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds doit être positif.")

    columns = ["cell_id", "point_index", "soh_pct", *INPUT_FEATURES]
    data = pd.read_parquet(args.data, columns=columns)
    model, training_pairs = train(data, args.rounds, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.output))

    metadata = {
        "model": args.output.name,
        "model_features": len(model.feature_name()),
        "rounds": args.rounds,
        "seed": args.seed,
        "training_pairs": training_pairs,
        "training_cells": int(data["cell_id"].nunique()),
        "weight_sum_per_cell": 1e4,
        "physics_model": False,
    }
    metadata_path = args.output.with_name("metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Modèle LightGBM pur : {metadata['training_cells']} cellules, "
        f"{metadata['model_features']} features, {args.rounds} itérations. "
        f"Sauvegardé dans {args.output}"
    )


if __name__ == "__main__":
    main()
