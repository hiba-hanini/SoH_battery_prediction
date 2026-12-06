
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


from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PyALE import ale

OUTPUT = Path("ale_results")
OUTPUT.mkdir(exist_ok=True)

FEATURES = [
    "degradation_rate_x_horizon",
    "efc_at_target_since_anchor",
    "last_v_std",
]

# Vérifier que les colonnes existent
for feature in FEATURES:
    if feature not in X.columns:
        raise ValueError(f"Feature absente de X : {feature}")

# Conserver toutes les features : le modèle en a besoin
# pour calculer les prédictions conditionnelles locales.
X_ale = X.replace([np.inf, -np.inf], np.nan).dropna(
    subset=FEATURES
).copy()

# Échantillonnage pour limiter le coût du calcul.
# On garde ici un échantillon aléatoire reproductible.
if len(X_ale) > 5000:
    X_ale = X_ale.sample(
        n=5000,
        random_state=42
    )

for feature in FEATURES:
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
        ax=ax,
    )

    ax.set_title(f"ALE — {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Effet ALE sur la variation prédite de SoH")

    ax.grid(alpha=0.2)
    fig.tight_layout()

    filename = OUTPUT / f"ale_{feature}.png"
    fig.savefig(filename, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Graphique sauvegardé : {filename}")

print("Analyse ALE terminée.")




