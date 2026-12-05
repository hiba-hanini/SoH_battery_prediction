
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from submissions.lightgbm.submission import (
    BASE, RECENT, WINDOW, build_features
)

ROOT = Path(__file__).resolve().parent

FEATURE_NAMES = (
    [f"last_{c}" for c in BASE]
    + [f"recent_{c}_{WINDOW}" for c in RECENT]
    + [
        "efc_since_anchor",
        "degradation_rate",
        "horizon",
        "efc_at_target_since_anchor",
        "degradation_rate_x_horizon",
    ]
)


def build_test_samples(data, max_samples=5000):
    """Reproduit la grille d'évaluation : origines et cibles tous les 8 points."""
    rng = np.random.default_rng(42)
    samples = []

    for _, cell in data.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        efc = cell["EFC"].to_numpy(float)

        for origin in range(0, len(cell), 8):
            targets = np.arange(origin + 8, len(cell), 8)
            targets = targets[efc[targets] > efc[origin]]

            if not len(targets):
                continue

            history = cell.iloc[:origin + 1]
            X = build_features(history, efc[targets])

            samples.append(X)

    if not samples:
        raise ValueError("Aucune prédiction disponible pour l'explication.")

    X = np.vstack(samples)

    # Échantillonnage pour limiter le coût du calcul SHAP
    if len(X) > max_samples:
        indices = rng.choice(len(X), max_samples, replace=False)
        X = X[indices]

    return pd.DataFrame(X, columns=FEATURE_NAMES)


def main():
    model = lgb.Booster(
        model_file=str(ROOT / "submissions/lightgbm/model.txt")
    )

    test = pd.read_parquet(ROOT / "val_split/test.parquet")
    X = build_test_samples(test)

    # SHAP explique la sortie brute du LightGBM : delta SoH.
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X)

    output = ROOT / "shap_results"
    output.mkdir(exist_ok=True)

    # 1. Importance globale
    shap.plots.bar(explanation, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(output / "shap_global_importance.png", dpi=200)
    plt.close()

    # 2. Distribution des contributions
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(output / "shap_beeswarm.png", dpi=200)
    plt.close()

    # 3. Explication d'une prédiction individuelle
    shap.plots.waterfall(explanation[0], max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(output / "shap_waterfall.png", dpi=200)
    plt.close()

    # 4. Relations entre variables et contributions
    for feature in ["last_t_mean", "last_i_rms", "horizon"]:
        shap.plots.scatter(
            explanation[:, feature],
            show=False
        )
        plt.tight_layout()
        plt.savefig(output / f"dependence_{feature}.png", dpi=200)
        plt.close()

    print(f"Graphiques sauvegardés dans : {output}")


if __name__ == "__main__":
    main()


