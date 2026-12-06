
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from PyALE import ale

from submissions.lightgbm.submission import build_features


ROOT = Path(__file__).resolve().parent

FEATURE_NAMES = (
    [
        "last_" + c for c in [
            "EFC", "age_days", "delta_EFC", "duration_hours",
            "v_mean", "v_std", "i_mean", "i_std", "i_rms",
            "t_mean", "t_min", "t_max", "t_delta",
            "soc_mean", "soc_std", "soc_delta", "rest_fraction",
            "charge_Ah", "discharge_Ah", "max_rest_hours",
            "high_soc_hours_cumulative", "hot_hours_cumulative",
            "cold_hours_cumulative", "high_c_rate_hours_cumulative",
            "has_cu", "soh_last_cu",
        ]
    ]
    + [
        "recent_" + c + "_50"
        for c in [
            "v_mean", "i_rms", "t_mean",
            "soc_mean", "soc_std", "rest_fraction",
        ]
    ]
    + [
        "efc_since_anchor",
        "degradation_rate",
        "horizon",
        "efc_at_target_since_anchor",
        "degradation_rate_x_horizon",
    ]
)


def build_test_samples(data, max_samples=5000):
    """Reproduit la grille d'évaluation."""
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
            samples.append(build_features(history, efc[targets]))

    if not samples:
        raise ValueError("Aucune prédiction disponible.")

    X = np.vstack(samples)

    if len(X) > max_samples:
        indices = rng.choice(len(X), max_samples, replace=False)
        X = X[indices]

    return pd.DataFrame(X, columns=FEATURE_NAMES)


def run_shap(model, X, output):
    print("Calcul SHAP...")

    explainer = shap.TreeExplainer(model)
    explanation = explainer(X)

    # Importance globale
    shap.plots.bar(
        explanation,
        max_display=20,
        show=False
    )
    plt.tight_layout()
    plt.savefig(output / "shap_global_importance.png", dpi=220)
    plt.close()

    # Beeswarm
    shap.plots.beeswarm(
        explanation,
        max_display=20,
        show=False
    )
    plt.tight_layout()
    plt.savefig(output / "shap_beeswarm.png", dpi=220)
    plt.close()

    # Waterfall
    shap.plots.waterfall(
        explanation[0],
        max_display=15,
        show=False
    )
    plt.tight_layout()
    plt.savefig(output / "shap_waterfall.png", dpi=220)
    plt.close()

    # Dependence plots
    for feature in [
        "last_t_mean",
        "last_i_rms",
        "horizon",
    ]:
        shap.plots.scatter(
            explanation[:, feature],
            show=False
        )
        plt.tight_layout()
        plt.savefig(
            output / f"dependence_{feature}.png",
            dpi=220
        )
        plt.close()

    return explanation


def run_ale(model, X, output):
    print("Calcul ALE...")

    features = [
        "degradation_rate_x_horizon",
        "efc_at_target_since_anchor",
        "last_v_std",
    ]

    # ALE nécessite une matrice sans valeurs infinies.
    X_ale = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(subset=features).copy()

    print(f"Observations utilisées pour ALE : {len(X_ale)}")

    if len(X_ale) < 100:
        raise ValueError("Pas assez d'observations pour ALE.")

    # Échantillon reproductible
    if len(X_ale) > 5000:
        X_ale = X_ale.sample(
            n=5000,
            random_state=42
        )

    for feature in features:
        print(f"Calcul ALE : {feature}")

        fig, ax = plt.subplots(figsize=(9, 5.5))

        ale(
            X=X_ale,
            model=model,
            feature=[feature],
            feature_type="continuous",
            grid_size=15,
            include_CI=True,
            C=0.95,
            plot=True,
            fig=fig,
            ax=ax
            )

        ax.set_title(f"ALE — {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel(
            "Effet ALE sur la variation prédite de SoH"
        )

        ax.grid(alpha=0.2)
        fig.tight_layout()

        fig.savefig(
            output / f"ale_{feature}.png",
            dpi=220,
            bbox_inches="tight"
        )
        plt.close(fig)

    print("ALE terminé.")


def main():
    model = lgb.Booster(
        model_file=str(
            ROOT / "submissions/lightgbm/model.txt"
        )
    )

    test = pd.read_parquet(
        ROOT / "val_split/test.parquet"
    )

    X = build_test_samples(test)

    output = ROOT / "explainability_results"
    output.mkdir(exist_ok=True)

    # SHAP
    explanation = run_shap(model, X, output)

    # ALE
    run_ale(model, X, output)

    print(f"\nTous les résultats sont dans : {output}")


if __name__ == "__main__":
    main()
