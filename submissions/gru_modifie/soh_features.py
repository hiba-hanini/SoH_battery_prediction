"""Construction des variables (features) pour prédire le SoH futur.

Principe : à une origine donnée, on ne regarde QUE l'historique (lignes 0..origine).
On résume cet historique en un vecteur de variables, puis pour chaque EFC cible on
ajoute des variables d'horizon. Le modèle prédit la CHUTE de SoH par rapport au
dernier check-up :  y = SoH(cible) - soh_last_cu.

Ce fichier est utilisé à l'identique pour l'entraînement ET dans submission.py,
pour garantir que le modèle voit exactement les mêmes variables dans les deux cas.
"""
import numpy as np
import pandas as pd

RAW = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min",
    "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu",
]
RECENT = 32  # nombre de lignes pour les moyennes "récentes"
UPPER_MARGIN = 1.0  # la prévision ne dépasse pas le dernier CU de plus de 1 point


def _nanmean(x):
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else np.nan


def _rate(e0, s0, e1, s1):
    """Vitesse de perte de SoH (points par EFC, positive = dégradation)."""
    return (s0 - s1) / (e1 - e0) if e1 - e0 > 1.0 else np.nan


def cu_table(efc_cu, soh_cu):
    """Liste des check-ups distincts vus dans l'historique (dans l'ordre)."""
    ok = np.isfinite(efc_cu) & np.isfinite(soh_cu)
    e, s = efc_cu[ok], soh_cu[ok]
    if e.size == 0:
        return e, s
    keep = np.r_[True, np.diff(e) != 0]
    return e[keep], s[keep]


def origin_features(a):
    """a : dict colonne -> np.array (historique jusqu'à l'origine incluse)."""
    n = len(a["EFC"])
    last = {k: float(v[-1]) for k, v in a.items()}
    f = {}

    # --- Où en est la cellule -------------------------------------------------
    f["efc0"] = last["EFC"]
    f["age0"] = last["age_days"]
    f["n_rows"] = n

    # --- Dernier check-up (l'ancre) --------------------------------------------
    e_cu, s_cu = cu_table(a["EFC_last_cu"], a["soh_last_cu"])
    if e_cu.size:
        f["soh_cu"], f["efc_cu"] = float(s_cu[-1]), float(e_cu[-1])
    else:  # pas encore de CU : on suppose une cellule neuve
        f["soh_cu"], f["efc_cu"] = 100.0, 0.0
    f["efc_since_cu"] = f["efc0"] - f["efc_cu"]
    f["n_cu"] = int(e_cu.size)

    # --- Vitesse de dégradation passée, mesurée entre check-ups ------------------
    f["rate_last"] = _rate(e_cu[-2], s_cu[-2], e_cu[-1], s_cu[-1]) if e_cu.size >= 2 else np.nan
    f["rate_prev"] = _rate(e_cu[-3], s_cu[-3], e_cu[-2], s_cu[-2]) if e_cu.size >= 3 else np.nan
    f["rate_all"] = _rate(e_cu[0], s_cu[0], e_cu[-1], s_cu[-1]) if e_cu.size >= 2 else np.nan
    if e_cu.size >= 3:
        k = min(4, e_cu.size)
        f["rate_fit"] = float(-np.polyfit(e_cu[-k:], s_cu[-k:], 1)[0])
    else:
        f["rate_fit"] = np.nan
    f["rate_accel"] = f["rate_last"] - f["rate_prev"]  # > 0 : ça s'accélère (coude)
    f["soh_lost_total"] = (float(s_cu[0]) - f["soh_cu"]) if e_cu.size else 0.0

    # --- Capacité de la cellule (type de cellule) ---------------------------------
    d = a["delta_EFC"]
    ok = d > 0.5
    cap = np.median((a["charge_Ah"][ok] + a["discharge_Ah"][ok]) / (2 * d[ok])) if ok.any() else np.nan
    f["capacity_ah"] = float(cap)
    cap = cap if np.isfinite(cap) and cap > 0 else 3.0

    # --- Conditions d'usage : moyenne sur toute la vie et sur la période récente ----
    crate = a["i_rms"] / cap
    hours_per_efc = np.where(d > 0.05, a["duration_hours"] / np.maximum(d, 1e-6), np.nan)
    signals = {
        "t_mean": a["t_mean"], "t_min": a["t_min"], "t_max": a["t_max"],
        "soc_mean": a["soc_mean"], "soc_std": a["soc_std"], "soc_delta": a["soc_delta"],
        "v_mean": a["v_mean"], "v_std": a["v_std"], "rest": a["rest_fraction"],
        "crate_rms": crate, "crate_mean": a["i_mean"] / cap, "max_rest_h": a["max_rest_hours"],
        "hours_per_efc": hours_per_efc,
    }
    for name, x in signals.items():
        f[f"{name}_all"] = _nanmean(x)
        f[f"{name}_rec"] = _nanmean(x[-RECENT:])

    # --- Stress cumulé, ramené au temps total -------------------------------------
    total_h = max(last["age_days"] * 24.0, 1e-6)
    for col, name in [("hot_hours_cumulative", "hot_frac"), ("cold_hours_cumulative", "cold_frac"),
                      ("high_soc_hours_cumulative", "high_soc_frac"),
                      ("high_c_rate_hours_cumulative", "high_c_frac")]:
        f[name] = last[col] / total_h

    # --- Rythme calendaire : combien de jours pour 1 EFC ------------------------------
    f["days_per_efc_all"] = last["age_days"] / max(last["EFC"], 1.0)
    k = min(RECENT, n - 1)
    if k >= 1 and a["EFC"][-1] - a["EFC"][-1 - k] > 0.5:
        f["days_per_efc_rec"] = float((a["age_days"][-1] - a["age_days"][-1 - k])
                                      / (a["EFC"][-1] - a["EFC"][-1 - k]))
    else:
        f["days_per_efc_rec"] = f["days_per_efc_all"]
    return f


def pair_features(f, target_efc):
    """Variables d'horizon pour chaque EFC cible, à partir des variables d'origine f."""
    t = np.asarray(target_efc, dtype=float)
    out = pd.DataFrame({k: np.full(t.size, v, dtype=float) for k, v in f.items()})
    h_cu = t - f["efc_cu"]
    out["h"] = t - f["efc0"]                 # horizon depuis l'origine
    out["h_cu"] = h_cu                       # horizon depuis le dernier CU
    out["log_h_cu"] = np.log1p(np.maximum(h_cu, 0))
    out["h_rel"] = h_cu / (f["efc_cu"] + 50.0)  # horizon relatif à l'âge de la cellule
    out["days_ahead"] = out["h"] * f["days_per_efc_rec"]
    # projections naïves (le modèle apprend quand leur faire confiance)
    for r in ["rate_last", "rate_all", "rate_fit"]:
        out[f"proj_{r}"] = -f[r] * h_cu if np.isfinite(f[r]) else np.nan
    return out


def history_arrays(df):
    return {c: df[c].to_numpy(dtype=float) for c in RAW}


def predict_soh(booster, history_df, target_efc):
    """Prévision complète utilisée par submission.py."""
    a = history_arrays(history_df)
    f = origin_features(a)
    X = pair_features(f, target_efc)
    drop = booster.predict(X[booster.feature_name()], num_threads=1)
    soh = f["soh_cu"] + drop
    return np.clip(soh, 0.0, f["soh_cu"] + UPPER_MARGIN)


def build_pairs(df, origin_stride=8, target_stride=8, max_targets=32, seed=0):
    """Jeu d'entraînement : mêmes paires (origine, cible) que le serveur.

    Retourne X (variables), y (chute de SoH vs dernier CU), w (poids : chaque
    cellule pèse autant, comme dans la MAE macro), meta (cellule, domaine, ...).
    """
    rng = np.random.default_rng(seed)
    Xs, ys, metas = [], [], []
    for cell_id, g in df.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        a_full = history_arrays(g)
        efc, soh = g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float)
        n = len(g)
        cell_X, cell_y = [], []
        for o in range(0, n, origin_stride):
            tg = np.arange(o + target_stride, n, target_stride)
            tg = tg[efc[tg] > efc[o]]
            if not tg.size:
                continue
            if tg.size > max_targets:
                tg = np.sort(rng.choice(tg, size=max_targets, replace=False))
            f = origin_features({k: v[: o + 1] for k, v in a_full.items()})
            X = pair_features(f, efc[tg])
            cell_X.append(X)
            cell_y.append(soh[tg] - f["soh_cu"])
        if not cell_X:
            continue
        X = pd.concat(cell_X, ignore_index=True)
        Xs.append(X)
        ys.append(np.concatenate(cell_y))
        metas.append(pd.DataFrame({"cell_id": cell_id, "domain_id": g["domain_id"].iloc[0],
                                   "n_pairs": len(X)}, index=range(len(X))))
    X = pd.concat(Xs, ignore_index=True)
    y = np.concatenate(ys)
    meta = pd.concat(metas, ignore_index=True)
    w = 1.0 / meta["n_pairs"].to_numpy(float)
    w *= len(w) / w.sum()  # moyenne des poids = 1
    return X, y, w, meta