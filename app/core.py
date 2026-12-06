"""Couche « données et modèle » de l'application : tout est lu dans ce dépôt.

- Modèle de production : submissions/lightgbm_soh_features/model.txt (131 cellules).
- Modèle d'évaluation  : app/artifacts/model_holdout.txt (105 cellules de val_split/train),
  utilisé pour montrer des prévisions honnêtes sur les 26 cellules de val_split/test.
- Résultats d'impact   : reports/impact/*.csv|json (mesures CodeCarbon de l'équipe).
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
ART = APP / "artifacts"
IMPACT = ROOT / "reports" / "impact"
PROD_MODEL = ROOT / "submissions" / "lightgbm_soh_features" / "model.txt"
sys.path.insert(0, str(ROOT))

from submissions.lightgbm_soh_features.soh_features import (  # noqa: E402
    RAW, UPPER_MARGIN, history_arrays, origin_features, pair_features)

# ------------------------------------------------------------------------------------------
# Identité visuelle Daher (couleurs du logo officiel)
# ------------------------------------------------------------------------------------------
NAVY, RED = "#1E365D", "#ED153E"
INK, MUTED, LIGHT, LINE = "#1B2638", "#5B6782", "#F3F5F9", "#E3E8F0"
COL = {
    "truth": "#111827", "cu": NAVY, "history": "#AAB3C5", "pred": "#2C6BC9", "band": "rgba(44,107,201,0.16)",
    "down": RED, "up": "#14937F", "eol": RED, "warn": "#E8A317", "ok": "#14937F",
}
CORPUS = {"domain_b346a28175ee4f3c": "D0", "domain_d18bae7879e18ee9": "D1", "domain_e3047dfb4ba7ddb3": "D2"}
CORPUS_NAME = {"D0": "D0 · 3,0 Ah", "D1": "D1 · 5,0 Ah", "D2": "D2 · 2,5 Ah, chaud"}
CORPUS_COL = {"D0": "#2C6BC9", "D1": "#E8A317", "D2": RED}
EOL = 80.0

FAMILIES = {
    "Horizon de prévision": ["h", "h_cu", "log_h_cu", "h_rel", "days_ahead"],
    "Vitesse d'usure mesurée": ["rate_last", "rate_prev", "rate_all", "rate_fit", "rate_accel",
                                "proj_rate_last", "proj_rate_all", "proj_rate_fit"],
    "État et âge de la cellule": ["efc0", "age0", "n_rows", "soh_cu", "efc_cu", "efc_since_cu", "n_cu",
                                  "soh_lost_total"],
    "Type de cellule": ["capacity_ah"],
    "Température": ["t_mean_all", "t_mean_rec", "t_min_all", "t_min_rec", "t_max_all", "t_max_rec",
                    "hot_frac", "cold_frac"],
    "État de charge (SoC)": ["soc_mean_all", "soc_mean_rec", "soc_std_all", "soc_std_rec", "soc_delta_all",
                             "soc_delta_rec", "high_soc_frac"],
    "Courant et tension": ["v_mean_all", "v_mean_rec", "v_std_all", "v_std_rec", "crate_rms_all",
                           "crate_rms_rec", "crate_mean_all", "crate_mean_rec", "high_c_frac"],
    "Rythme d'utilisation": ["rest_all", "rest_rec", "max_rest_h_all", "max_rest_h_rec", "hours_per_efc_all",
                             "hours_per_efc_rec", "days_per_efc_all", "days_per_efc_rec"],
}
FAMILY_OF = {v: fam for fam, vs in FAMILIES.items() for v in vs}
LABELS = {
    "h": "Horizon depuis aujourd'hui (EFC)", "h_cu": "Horizon depuis le dernier check-up (EFC)",
    "log_h_cu": "Horizon depuis le check-up (log)", "h_rel": "Horizon relatif à l'âge de la cellule",
    "days_ahead": "Horizon en jours (estimé)",
    "rate_last": "Vitesse d'usure entre les 2 derniers check-ups", "rate_prev": "Vitesse d'usure précédente",
    "rate_all": "Vitesse d'usure moyenne depuis le début", "rate_fit": "Vitesse d'usure (tendance des 4 derniers CU)",
    "rate_accel": "Accélération de l'usure (coude)",
    "proj_rate_last": "Chute projetée (vitesse récente × horizon)",
    "proj_rate_all": "Chute projetée (vitesse moyenne × horizon)",
    "proj_rate_fit": "Chute projetée (tendance × horizon)",
    "efc0": "Cycles déjà effectués (EFC)", "age0": "Âge (jours)", "n_rows": "Longueur de l'historique",
    "soh_cu": "SoH au dernier check-up", "efc_cu": "EFC du dernier check-up",
    "efc_since_cu": "EFC depuis le dernier check-up", "n_cu": "Nombre de check-ups réalisés",
    "soh_lost_total": "SoH déjà perdu", "capacity_ah": "Capacité de la cellule (Ah)",
    "t_mean_all": "Température moyenne (vie)", "t_mean_rec": "Température moyenne (récente)",
    "t_min_all": "Température minimale (vie)", "t_min_rec": "Température minimale (récente)",
    "t_max_all": "Température maximale (vie)", "t_max_rec": "Température maximale (récente)",
    "hot_frac": "Part du temps au chaud", "cold_frac": "Part du temps au froid",
    "soc_mean_all": "État de charge moyen (vie)", "soc_mean_rec": "État de charge moyen (récent)",
    "soc_std_all": "Variabilité de l'état de charge (vie)", "soc_std_rec": "Variabilité de l'état de charge (récente)",
    "soc_delta_all": "Amplitude de charge (vie)", "soc_delta_rec": "Amplitude de charge (récente)",
    "high_soc_frac": "Part du temps à état de charge élevé",
    "v_mean_all": "Tension moyenne (vie)", "v_mean_rec": "Tension moyenne (récente)",
    "v_std_all": "Variabilité de tension (vie)", "v_std_rec": "Variabilité de tension (récente)",
    "crate_rms_all": "Courant relatif efficace (vie)", "crate_rms_rec": "Courant relatif efficace (récent)",
    "crate_mean_all": "Courant relatif moyen (vie)", "crate_mean_rec": "Courant relatif moyen (récent)",
    "high_c_frac": "Part du temps à fort courant",
    "rest_all": "Part du temps au repos (vie)", "rest_rec": "Part du temps au repos (récente)",
    "max_rest_h_all": "Plus long repos (vie, h)", "max_rest_h_rec": "Plus long repos (récent, h)",
    "hours_per_efc_all": "Heures par cycle (vie)", "hours_per_efc_rec": "Heures par cycle (récent)",
    "days_per_efc_all": "Jours par cycle (vie)", "days_per_efc_rec": "Jours par cycle (récent)",
}


def fmt(x, nd=1, unit=""):
    """Nombre au format français (virgule décimale, espace des milliers)."""
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")
    return f"{s} {unit}".strip()


# ------------------------------------------------------------------------------------------
# Chargements (mis en cache)
# ------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def model(kind="holdout"):
    path = ART / "model_holdout.txt" if kind == "holdout" else PROD_MODEL
    # Lecture en texte : neutralise les fins de ligne Windows (CRLF) ajoutées par git autocrlf,
    # que LightGBM ne sait pas relire avec model_file=.
    return lgb.Booster(model_str=path.read_bytes().decode("utf-8").replace("\r\n", "\n"))


@st.cache_data(show_spinner="Chargement des cellules de validation…")
def test_cells():
    df = pd.read_parquet(ROOT / "val_split" / "test.parquet")
    df = df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)
    df["corpus"] = df["domain_id"].map(CORPUS)
    return df


@st.cache_data
def catalog():
    df = test_cells()
    cat = (df.groupby("cell_id").agg(corpus=("corpus", "first"), n=("EFC", "size"), efc_max=("EFC", "max"),
                                     soh_min=("soh_pct", "min"), t=("t_mean", "mean"))
             .reset_index().sort_values(["corpus", "cell_id"]))
    cat["num"] = cat.groupby("corpus").cumcount() + 1
    cat["label"] = (cat["corpus"] + " · cellule " + cat["num"].astype(str).str.zfill(2)
                    + "  (" + cat["cell_id"].str[5:11] + ")")
    return cat.reset_index(drop=True)


@st.cache_data(show_spinner="Chargement des résultats de validation…")
def holdout_predictions():
    p = pd.read_parquet(ART / "holdout_predictions.parquet")
    p["corpus"] = p["domain_id"].map(CORPUS)
    p["h"] = p["target_efc"] - p["origin_efc"]
    p["err"] = p["pred"] - p["truth"]
    return p


@st.cache_data(show_spinner=False)
def holdout_shap():
    s = pd.read_parquet(ART / "holdout_shap.parquet")
    X = s.filter(like="x__").rename(columns=lambda c: c[3:])
    C = s.filter(like="c__").rename(columns=lambda c: c[3:])
    return X, C, s[["cell_id", "domain_id"]].assign(corpus=s["domain_id"].map(CORPUS))


@st.cache_data
def impact():
    summary = pd.read_csv(IMPACT / "impact_summary.csv")
    comp = json.loads((IMPACT / "impact_comparison.json").read_text(encoding="utf-8"))
    levers = json.loads((IMPACT / "green_levers.json").read_text(encoding="utf-8"))
    return summary, comp, levers


# ------------------------------------------------------------------------------------------
# Prévision, incertitude, explication
# ------------------------------------------------------------------------------------------
H_BINS = [0, 50, 100, 200, 400, 800, np.inf]
H_NAMES = ["0–50", "50–100", "100–200", "200–400", "400–800", "> 800"]


@st.cache_data
def error_quantiles():
    """Erreurs observées sur les 26 cellules jamais vues, par tranche d'horizon (pour la bande d'incertitude)."""
    p = holdout_predictions()
    b = pd.cut(p["h"], H_BINS, labels=False, right=False)
    q = p.groupby(b)["err"].quantile([0.1, 0.9]).unstack()
    return q.reindex(range(len(H_NAMES))).ffill().to_numpy()


def interval(pred, h):
    q = error_quantiles()
    idx = np.clip(np.digitize(h, H_BINS[1:-1], right=False), 0, len(q) - 1)
    return pred - q[idx, 1], pred - q[idx, 0]  # bande à 80 %


def forecast(history_df, target_efc, kind="holdout"):
    """SoH prévu pour chaque EFC cible, à partir du seul historique fourni."""
    b = model(kind)
    f = origin_features(history_arrays(history_df))
    X = pair_features(f, np.asarray(target_efc, float))[b.feature_name()]
    drop = b.predict(X, num_threads=1)
    return np.clip(f["soh_cu"] + drop, 0.0, f["soh_cu"] + UPPER_MARGIN), f


def explain(history_df, target_efc, kind="holdout"):
    b = model(kind)
    f = origin_features(history_arrays(history_df))
    X = pair_features(f, [float(target_efc)])[b.feature_name()]
    c = b.predict(X, pred_contrib=True, num_threads=1)[0]
    t = pd.DataFrame({"variable": X.columns, "valeur": X.iloc[0].to_numpy(), "contribution": c[:-1]})
    t["famille"], t["libellé"] = t["variable"].map(FAMILY_OF), t["variable"].map(LABELS)
    return f, float(c[-1]), t


def checkups(df):
    cu = df[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates()
    return cu.rename(columns={"EFC_last_cu": "EFC", "soh_last_cu": "SoH"}).sort_values("EFC")


def missing_columns(df):
    return [c for c in RAW if c not in df.columns]
