"""Prépare les résultats utilisés par l'application (à lancer une fois, ~2 min, CPU).

Tout vient du dépôt :
1. modèle LightGBM `lightgbm_soh_features` ré-entraîné avec `train_lightgbm_soh.train`
   sur `val_split/train.parquet` (105 cellules) -> app/artifacts/model_holdout.txt ;
2. prévisions de ce modèle sur `val_split/test.parquet` (26 cellules jamais vues),
   avec le protocole officiel (origine et cibles tous les 8 relevés)
   -> app/artifacts/holdout_predictions.parquet ;
3. contributions SHAP exactes (pred_contrib de LightGBM) sur un échantillon de ces paires
   -> app/artifacts/holdout_shap.parquet.

Le modèle de production reste submissions/lightgbm_soh_features/model.txt (131 cellules).

    python app/build_artifacts.py
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submissions.lightgbm_soh_features.soh_features import (  # noqa: E402
    RAW, history_arrays, origin_features, pair_features, UPPER_MARGIN)
from train_lightgbm_soh import train  # noqa: E402

OUT = ROOT / "app" / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["cell_id", "domain_id", "point_index", "soh_pct", *RAW]


def main():
    t0 = time.perf_counter()
    tr = pd.read_parquet(ROOT / "val_split/train.parquet", columns=COLS)
    booster, n_pairs, n_cells = train(tr)
    booster.save_model(str(OUT / "model_holdout.txt"))
    print(f"Modèle holdout : {n_cells} cellules, {n_pairs} paires, {time.perf_counter() - t0:.0f} s")

    te = pd.read_parquet(ROOT / "val_split/test.parquet", columns=COLS)
    names = booster.feature_name()
    rows, feats = [], []
    for cell_id, g in te.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        a_full = history_arrays(g)
        efc, soh = g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float)
        for o in range(0, len(g), 8):
            tg = np.arange(o + 8, len(g), 8)
            tg = tg[efc[tg] > efc[o]]
            if not tg.size:
                continue
            f = origin_features({k: v[: o + 1] for k, v in a_full.items()})
            X = pair_features(f, efc[tg])[names]
            pred = np.clip(f["soh_cu"] + booster.predict(X, num_threads=1), 0.0, f["soh_cu"] + UPPER_MARGIN)
            rows.append(pd.DataFrame({
                "cell_id": cell_id, "domain_id": g["domain_id"].iloc[0], "origin_row": o,
                "target_row": tg, "origin_efc": efc[o], "target_efc": efc[tg], "soh_cu": f["soh_cu"],
                "truth": soh[tg], "pred": pred}))
            feats.append(X.assign(cell_id=cell_id, domain_id=g["domain_id"].iloc[0]))
    P = pd.concat(rows, ignore_index=True)
    P.to_parquet(OUT / "holdout_predictions.parquet", index=False)
    mae = (P["pred"] - P["truth"]).abs().groupby(P["cell_id"]).mean().mean()
    print(f"Prévisions holdout : {len(P)} paires, MAE macro cellule = {mae:.3f} pts")

    F = pd.concat(feats, ignore_index=True)
    F = F.sample(n=min(8000, len(F)), random_state=0).reset_index(drop=True)
    contrib = booster.predict(F[names], pred_contrib=True, num_threads=1)
    S = pd.concat([F[names].add_prefix("x__"),
                   pd.DataFrame(contrib[:, :-1], columns=["c__" + n for n in names]),
                   F[["cell_id", "domain_id"]]], axis=1)
    S["base_value"] = contrib[:, -1]
    S.to_parquet(OUT / "holdout_shap.parquet", index=False)
    print(f"SHAP : {len(S)} paires. Terminé en {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
