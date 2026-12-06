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



NOISY_FEATURES = [
    "v_mean",
    "v_std",
    "t_mean",
    "soc_mean",
    "soc_std",
]


def estimate_noise_scales(data):
    """
    Estime une échelle robuste par feature à partir du train uniquement.
    IQR / 1.349 approxime l'écart-type pour une distribution normale.
    """
    scales = {}

    for col in NOISY_FEATURES:
        values = data[col].dropna().to_numpy(dtype=float)

        q25, q75 = np.quantile(values, [0.25, 0.75])
        scale = (q75 - q25) / 1.349

        if not np.isfinite(scale) or scale <= 0:
            scale = np.std(values)

        scales[col] = float(scale)

    return scales


def perturb_history(history, scales, noise_frac, rng):
    """Crée une copie légèrement bruitée de l'historique."""
    augmented = history.copy()

    for col in NOISY_FEATURES:
        sigma = noise_frac * scales[col]

        noise = rng.normal(
            loc=0.0,
            scale=sigma,
            size=len(augmented),
        )

        augmented[col] = augmented[col].to_numpy(dtype=float) + noise

    # Respecter les contraintes évidentes des variables
    augmented["v_std"] = augmented["v_std"].clip(lower=0)
    augmented["soc_std"] = augmented["soc_std"].clip(lower=0)
    augmented["soc_mean"] = augmented["soc_mean"].clip(0, 1)

    return augmented





def make_pairs(data, noise_frac=0.01):
    """
    Construit les paires origine-cible.

    Pour chaque exemple :
    - une version originale ;
    - une version augmentée par bruit sur les features capteurs.

    Les cibles SoH restent strictement inchangées.
    """
    rng = np.random.default_rng(SEED)
    rng_noise = np.random.default_rng(SEED + 1)

    scales = estimate_noise_scales(data)

    xs, ys = [], []

    for _, cell in data.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)

        if len(cell) < 2:
            continue

        efc = cell["EFC"].to_numpy(float)
        soh = cell["soh_pct"].to_numpy(float)

        for origin in rng.integers(
            0, len(cell) - 1, ORIGINS_PER_CELL
        ):
            targets = rng.integers(
                origin + 1,
                len(cell),
                TARGETS_PER_ORIGIN,
            )

            targets = targets[efc[targets] > efc[origin]]

            if not targets.size:
                continue

            history = cell.iloc[:origin + 1]

            # 1. Exemple original
            X_clean = build_features(history, efc[targets])
            y = soh[targets] - anchor(history)[0]

            xs.append(X_clean)
            ys.append(y)

            # 2. Exemple augmenté
            if noise_frac > 0:
                noisy_history = perturb_history(
                    history,
                    scales,
                    noise_frac,
                    rng_noise,
                )

                X_noisy = build_features(
                    noisy_history,
                    efc[targets],
                )

                xs.append(X_noisy)
                ys.append(y.copy())

    return np.vstack(xs), np.concatenate(ys)


def train(data, noise_frac=0.01):
    x, y = make_pairs(data, noise_frac=noise_frac)
    print(f"Exemples d'entraînement : {len(y)}")
    return lgb.train(
        PARAMS,
        lgb.Dataset(x, y),
        num_boost_round=ROUNDS,
    )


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
    parser.add_argument(
    "--noise-frac",
    type=float,
    default=0.01,
    )
    args = parser.parse_args()
    data = pd.read_parquet(args.data)

    if args.cv:
        for domain in sorted(data["domain_id"].unique()):
            held = data["domain_id"] == domain
            model_mae, naive_mae = score(train(data[~held], noise_frac=args.noise_frac), data[held])
            print(f"{domain} ({data[held]['cell_id'].nunique()} cellules) : "
                  f"LightGBM {model_mae:.3f} | dernier SoH répété {naive_mae:.3f}")
        return

    path = ROOT / "submissions/lightgbm/model.txt"
    model = train(data, noise_frac=args.noise_frac)
    path.write_text(model.model_to_string(), encoding="utf-8")
    print(f"Modèle sauvegardé dans {path}")


if __name__ == "__main__":
    main()
