"""Benchmark complet d'impact environnemental, temporel et de précision pour les modèles SoH."""

import argparse
import csv
import io
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker
from codecarbon.output import OutputMethod

from submissions.gru_modifie.soh_features import build_pairs, predict_soh
from submissions.gru_modifie.submission import predict as predict_gru_modifie
from submissions.gru_simple.submission import predict as predict_gru_simple
from submissions.lightgbm.submission import anchor, build_features
from submissions.lightgbm.submission import predict as predict_lightgbm
from submissions.mean_rate.submission import predict as predict_mean_rate
from train_gru_modifie import build_seq_dataset, train_gru
from train_gru_simple import train_model as train_gru_simple
from train_lightgbm import make_pairs as make_lgbm_pairs
from train_lightgbm import train as train_lightgbm

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "impact"


def measure_with_codecarbon(task_name, fn, raw_dir, repeats=1):
    """Exécute `fn()` (éventuellement `repeats` fois) sous OfflineEmissionsTracker."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(
        project_name=task_name,
        country_iso_code="FRA",
        measure_power_secs=0.2,
        tracking_mode="process",
        output_dir=str(raw_dir),
        output_file=f"cc_{task_name}.csv",
        output_methods=[OutputMethod.CSV],
        allow_multiple_runs=True,
        log_level="error",
    )
    start = time.perf_counter()
    tracker.start()
    result = None
    try:
        for _ in range(repeats):
            result = fn()
    finally:
        tracker.stop()
    wall_seconds = (time.perf_counter() - start) / repeats
    data = tracker.final_emissions_data
    energy_kwh = float(data.energy_consumed) / repeats
    cpu_energy_kwh = float(data.cpu_energy) / repeats
    ram_energy_kwh = float(data.ram_energy) / repeats
    emissions_kg = float(data.emissions) / repeats
    return result, {
        "wall_seconds": float(wall_seconds),
        "codecarbon_duration_seconds": float(data.duration) / repeats,
        "energy_kwh": energy_kwh,
        "energy_wh": energy_kwh * 1000.0,
        "cpu_energy_kwh": cpu_energy_kwh,
        "ram_energy_kwh": ram_energy_kwh,
        "cpu_power_w": float(data.cpu_power),
        "ram_power_w": float(data.ram_power),
        "emissions_kg_co2e": emissions_kg,
        "emissions_mg_co2e": emissions_kg * 1e6,
        "tracking_mode": str(data.tracking_mode),
        "measurement_repeats": int(repeats),
    }


def train_gru_modifie_model(train, fast=False):
    ds = build_seq_dataset(train)
    epochs = 3 if fast else 40
    net, history = train_gru(ds, epochs=epochs, verbose=True)
    buf = io.BytesIO()
    torch.save(
        {
            "state": net.state_dict(),
            "tab_cols": net.tab_cols,
            "log_cols": net.log_cols,
            "hidden": net.gru.hidden_size,
        },
        buf,
    )
    meta = {
        "family": "Deep Learning (GRU)",
        "label": "GRU modifié (AnchoredGRU)",
        "training_cells": int(train["cell_id"].nunique()),
        "training_pairs": int(len(ds["y"])),
        "training_origins": int(len(ds["seqs"])),
        "epochs_run": int(len(history)),
        "artifact_bytes": int(buf.tell()),
    }
    return net, meta


def train_lightgbm_repo(train, fast=False):
    if fast:
        x, y = make_lgbm_pairs(train)
        from train_lightgbm import PARAMS
        booster = lgb.train(PARAMS, lgb.Dataset(x, y), num_boost_round=100)
        rounds = 100
    else:
        booster = train_lightgbm(train)
        rounds = 800
    size_bytes = len(booster.model_to_string().encode("utf-8"))
    meta = {
        "family": "Gradient Boosting",
        "label": "LightGBM (dépôt)",
        "training_cells": int(train["cell_id"].nunique()),
        "boosting_rounds": int(rounds),
        "n_features": int(booster.num_feature()),
        "artifact_bytes": int(size_bytes),
    }
    return booster, meta


def train_lightgbm_soh_features(train, fast=False):
    X, y, w, _ = build_pairs(train)
    rounds = 100 if fast else 600
    params = {
        "objective": "l1",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "seed": 20261116,
        "verbosity": -1,
    }
    booster = lgb.train(params, lgb.Dataset(X, label=y, weight=w), num_boost_round=rounds)
    size_bytes = len(booster.model_to_string().encode("utf-8"))
    meta = {
        "family": "Gradient Boosting",
        "label": "LightGBM (soh_features)",
        "training_cells": int(train["cell_id"].nunique()),
        "training_pairs": int(len(y)),
        "boosting_rounds": int(rounds),
        "n_features": int(booster.num_feature()),
        "artifact_bytes": int(size_bytes),
    }
    return booster, meta


def train_gru_simple_model(train):
    prev_threads = torch.get_num_threads()
    try:
        model = train_gru_simple(train)
    finally:
        torch.set_num_threads(prev_threads)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    meta = {
        "family": "Baseline fournie",
        "label": "GRU simple (baseline)",
        "training_cells": int(train["cell_id"].nunique()),
        "epochs_run": 3,
        "artifact_bytes": int(buf.tell()),
    }
    return model, meta


def train_ridge_linear(train):
    X, y = make_lgbm_pairs(train)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)
    mu = Xf.mean(axis=0)
    sd = np.where(Xf.std(axis=0) > 1e-6, Xf.std(axis=0), 1.0)
    Xz = np.column_stack([np.ones(len(Xf)), (Xf - mu) / sd])
    reg = 100.0 * np.eye(Xz.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xz.T @ Xz + reg, Xz.T @ y)
    model = {"w": w, "med": med, "mu": mu, "sd": sd}
    size_bytes = int(w.nbytes + med.nbytes + mu.nbytes + sd.nbytes)
    meta = {
        "family": "Statistique simple",
        "label": "Régression Ridge (37 params)",
        "training_cells": int(train["cell_id"].nunique()),
        "training_pairs": int(len(y)),
        "n_parameters": int(w.size),
        "artifact_bytes": size_bytes,
    }
    return model, meta


def train_ols_physique(train):
    xs, ys = [], []
    ordered = train.sort_values(["cell_id", "point_index"])
    for _, cell in ordered.groupby("cell_id", sort=False):
        efc = cell["EFC"].to_numpy(dtype=float)
        soh = cell["soh_pct"].to_numpy(dtype=float)
        s_cu = cell["soh_last_cu"].to_numpy(dtype=float)
        e_cu = cell["EFC_last_cu"].to_numpy(dtype=float)
        for o in range(0, len(cell), 16):
            tg = np.arange(o + 16, len(cell), 16)
            tg = tg[efc[tg] > efc[o]]
            if not tg.size:
                continue
            has_valid_cu = np.isfinite(s_cu[o]) and np.isfinite(e_cu[o])
            anc_s = float(s_cu[o]) if has_valid_cu else 100.0
            anc_e = float(e_cu[o]) if has_valid_cu else 0.0
            rate = (100.0 - anc_s) / anc_e if anc_e > 1.0 else 0.01
            h_cu = efc[tg] - anc_e
            sqrt_gain = np.sqrt(np.maximum(efc[tg], 0.0)) - np.sqrt(np.maximum(anc_e, 0.0))
            xs.append(np.column_stack([np.ones(len(tg)), h_cu, sqrt_gain, rate * h_cu]))
            ys.append(soh[tg] - anc_s)
    Xs = np.vstack(xs)
    Ys = np.concatenate(ys)
    beta = np.linalg.lstsq(Xs, Ys, rcond=None)[0].astype(np.float64)
    meta = {
        "family": "Statistique simple",
        "label": "OLS physique (4 params)",
        "training_cells": int(train["cell_id"].nunique()),
        "training_pairs": int(len(Ys)),
        "n_parameters": int(beta.size),
        "coefficients": [float(v) for v in beta],
        "artifact_bytes": int(beta.nbytes),
    }
    return beta, meta


def train_mean_rate_model(train):
    rates = []
    ordered = train.sort_values(["cell_id", "point_index"])
    for _, cell in ordered.groupby("cell_id", sort=False):
        efc = cell["EFC"].to_numpy(dtype=float)
        soh = cell["soh_pct"].to_numpy(dtype=float)
        dx, dy = np.diff(efc), np.diff(soh)
        valid = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
        if valid.any():
            rates.append(float(np.mean(-dy[valid] / dx[valid])))
    if not rates:
        raise ValueError("Aucun taux de dégradation exploitable.")
    rate = float(np.mean(rates))
    size_bytes = len((json.dumps({"rate_points_per_efc": rate}) + "\n").encode("utf-8"))
    meta = {
        "family": "Baseline fournie",
        "label": "Taux moyen (mean_rate)",
        "training_cells": int(len(rates)),
        "n_parameters": 1,
        "rate_points_per_efc": rate,
        "artifact_bytes": int(size_bytes),
    }
    return rate, meta


def predict_ridge(model, history_df, target_efc):
    Xi = build_features(history_df, target_efc)
    Xi = np.where(np.isfinite(Xi), Xi, model["med"])
    Xiz = np.column_stack([np.ones(len(Xi)), (Xi - model["mu"]) / model["sd"]])
    return np.clip(anchor(history_df)[0] + Xiz @ model["w"], 0.0, 110.0)


def predict_ols_physique(beta, history_df, target_efc):
    last = history_df.iloc[-1]
    has_valid_cu = np.isfinite(last["soh_last_cu"]) and np.isfinite(last["EFC_last_cu"])
    anc_s = float(last["soh_last_cu"]) if has_valid_cu else 100.0
    anc_e = float(last["EFC_last_cu"]) if has_valid_cu else 0.0
    rate = (100.0 - anc_s) / anc_e if anc_e > 1.0 else 0.01
    t = np.asarray(target_efc, dtype=float)
    h_cu = t - anc_e
    sqrt_gain = np.sqrt(np.maximum(t, 0.0)) - np.sqrt(np.maximum(anc_e, 0.0))
    Xi = np.column_stack([np.ones(len(t)), h_cu, sqrt_gain, rate * h_cu])
    return np.clip(anc_s + Xi @ beta, 0.0, 110.0)


def predict_persistence(_model, history_df, target_efc):
    origin = history_df.iloc[-1]
    if bool(origin["has_cu"]) and np.isfinite(origin["soh_last_cu"]):
        anchor_soh = float(origin["soh_last_cu"])
    else:
        anchor_soh = 100.0
    return np.full(len(target_efc), anchor_soh, dtype=float)


def score_model_with_impact(name, model, predict_fn, test, schema_features, raw_dir):
    """Évalue la MAE macro par cellule, le biais, les risques >±5 pts et le coût d'inférence."""

    def _run_inference():
        cell_maes = []
        cell_biases = []
        cell_over5 = []
        cell_under5 = []
        domain_scores = []
        n_origins = 0
        n_pairs = 0

        for _, cell in test.groupby("cell_id", sort=False):
            cell = cell.sort_values("point_index").reset_index(drop=True)
            efc = cell["EFC"].to_numpy(dtype=float)
            truth = cell["soh_pct"].to_numpy(dtype=float)
            features = cell[schema_features]
            abs_sum = 0.0
            signed_sum = 0.0
            over5_cnt = 0
            under5_cnt = 0
            cnt = 0

            for origin in range(0, len(cell), 8):
                targets = np.arange(origin + 8, len(cell), 8)
                targets = targets[efc[targets] > efc[origin]]
                if not targets.size:
                    continue
                history = features.iloc[: origin + 1]
                pred = np.asarray(predict_fn(model, history, efc[targets]), dtype=float)
                diff = pred - truth[targets]
                abs_sum += float(np.abs(diff).sum())
                signed_sum += float(diff.sum())
                over5_cnt += int((diff > 5.0).sum())
                under5_cnt += int((diff < -5.0).sum())
                cnt += int(len(targets))
                n_origins += 1

            if cnt:
                cell_mae = abs_sum / cnt
                cell_maes.append(cell_mae)
                cell_biases.append(signed_sum / cnt)
                cell_over5.append(over5_cnt / cnt * 100.0)
                cell_under5.append(under5_cnt / cnt * 100.0)
                domain_scores.append((str(cell["domain_id"].iloc[0]), cell_mae))
                n_pairs += cnt

        return {
            "mae_macro_cell_pts": float(np.mean(cell_maes)),
            "mean_signed_bias_pts": float(np.mean(cell_biases)),
            "overestimation_gt5_pct": float(np.mean(cell_over5)),
            "underestimation_lt5_pct": float(np.mean(cell_under5)),
            "n_cells": int(len(cell_maes)),
            "n_origins": int(n_origins),
            "n_pairs": int(n_pairs),
            "mae_by_domain_pts": {
                domain: float(np.mean([s for d, s in domain_scores if d == domain]))
                for domain in sorted({d for d, _ in domain_scores})
            },
        }

    prev_threads = torch.get_num_threads()
    if name == "gru_simple":
        torch.set_num_threads(1)
    try:
        metrics, inf_cc = measure_with_codecarbon(f"infer_{name}", _run_inference, raw_dir, repeats=1)
    finally:
        if name == "gru_simple":
            torch.set_num_threads(prev_threads)

    metrics.update(
        {
            "inference_wall_seconds": inf_cc["wall_seconds"],
            "inference_latency_ms_per_origin": inf_cc["wall_seconds"] * 1000.0 / metrics["n_origins"],
            "inference_energy_kwh": inf_cc["energy_kwh"],
            "inference_energy_wh": inf_cc["energy_wh"],
            "inference_emissions_kg_co2e": inf_cc["emissions_kg_co2e"],
            "inference_emissions_mg_co2e": inf_cc["emissions_mg_co2e"],
        }
    )
    return metrics


def compare_pair(better_item, ref_item, ref_name, better_name):
    mae_red = (ref_item["mae_macro_cell_pts"] - better_item["mae_macro_cell_pts"]) / ref_item["mae_macro_cell_pts"] * 100.0
    e_b = better_item.get("training_energy_wh", 0.0)
    e_r = ref_item.get("training_energy_wh", 0.0)
    t_b = better_item.get("training_wall_seconds", 0.0)
    t_r = ref_item.get("training_wall_seconds", 0.0)
    return {
        "reference": ref_name,
        "challenger": better_name,
        "error_reduction_pct": float(mae_red),
        "ref_over_challenger_energy_ratio": float(e_r / e_b) if e_b > 0 else None,
        "ref_over_challenger_time_ratio": float(t_r / t_b) if t_b > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyse d'impact Green AI & alternatives SoH.")
    parser.add_argument("--train", type=Path, default=ROOT / "val_split/train.parquet")
    parser.add_argument("--test", type=Path, default=ROOT / "val_split/test.parquet")
    parser.add_argument("--schema", type=Path, default=ROOT / "val_split/schema.json")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--fast", action="store_true", help="Mode rapide pour test unitaire.")
    args = parser.parse_args()

    out_dir = args.output_dir
    raw_dir = out_dir / "codecarbon_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    schema_features = json.loads(args.schema.read_text(encoding="utf-8-sig"))["features"]
    train_cols = ["cell_id", "domain_id", "point_index", "soh_pct", *schema_features]
    test_cols = ["cell_id", "domain_id", "point_index", "soh_pct", *schema_features]

    train = pd.read_parquet(args.train, columns=train_cols)
    test = pd.read_parquet(args.test, columns=test_cols)

    train_cells = set(train["cell_id"].unique())
    test_cells = set(test["cell_id"].unique())
    overlap = len(train_cells & test_cells)
    if overlap != 0:
        raise ValueError(f"Fuite de cellules détectée : {overlap} cellules en commun.")

    specs = [
        ("gru_modifie", lambda: train_gru_modifie_model(train, fast=args.fast), predict_gru_modifie, 1),
        ("lightgbm", lambda: train_lightgbm_repo(train, fast=args.fast), predict_lightgbm, 1),
        ("lightgbm_soh_features", lambda: train_lightgbm_soh_features(train, fast=args.fast), predict_soh, 1),
        ("gru_simple", lambda: train_gru_simple_model(train), predict_gru_simple, 1),
        ("ridge_linear", lambda: train_ridge_linear(train), predict_ridge, 1),
        ("ols_physique", lambda: train_ols_physique(train), predict_ols_physique, 6),
        ("mean_rate", lambda: train_mean_rate_model(train), predict_mean_rate, 30),
    ]

    results = {}
    for name, train_fn, pred_fn, repeats in specs:
        print(f"\n=== [{name}] Entraînement + mesure CodeCarbon (repeats={repeats}) ===", flush=True)
        (model, meta), tr_cc = measure_with_codecarbon(f"train_{name}", train_fn, raw_dir, repeats=repeats)
        entry = {
            **meta,
            "training_wall_seconds": tr_cc["wall_seconds"],
            "training_codecarbon_seconds": tr_cc["codecarbon_duration_seconds"],
            "training_energy_kwh": tr_cc["energy_kwh"],
            "training_energy_wh": tr_cc["energy_wh"],
            "training_cpu_energy_kwh": tr_cc["cpu_energy_kwh"],
            "training_ram_energy_kwh": tr_cc["ram_energy_kwh"],
            "training_cpu_power_w": tr_cc["cpu_power_w"],
            "training_ram_power_w": tr_cc["ram_power_w"],
            "training_emissions_kg_co2e": tr_cc["emissions_kg_co2e"],
            "training_emissions_mg_co2e": tr_cc["emissions_mg_co2e"],
            "tracking_mode": tr_cc["tracking_mode"],
            "measurement_repeats": tr_cc["measurement_repeats"],
        }
        print(f"=== [{name}] Évaluation holdout + coût d'inférence ===", flush=True)
        eval_metrics = score_model_with_impact(name, model, pred_fn, test, schema_features, raw_dir)
        entry.update(eval_metrics)
        results[name] = entry
        print(
            f"-> {name}: MAE={entry['mae_macro_cell_pts']:.4f} pts | "
            f"train={entry['training_wall_seconds']:.2f}s ({entry['training_energy_wh']:.5f} Wh) | "
            f"inf={entry['inference_wall_seconds']:.2f}s ({entry['inference_latency_ms_per_origin']:.2f} ms/orig)",
            flush=True,
        )

    # Persistence baseline (0 paramètre, 0 entraînement)
    print("\n=== [persistence] Évaluation holdout ===", flush=True)
    p_eval = score_model_with_impact("persistence", None, predict_persistence, test, schema_features, raw_dir)
    results["persistence"] = {
        "family": "Baseline zéro-paramètre",
        "label": "Persistance (dernier CU)",
        "training_cells": 0,
        "n_parameters": 0,
        "artifact_bytes": 0,
        "training_wall_seconds": 0.0,
        "training_codecarbon_seconds": 0.0,
        "training_energy_kwh": 0.0,
        "training_energy_wh": 0.0,
        "training_cpu_energy_kwh": 0.0,
        "training_ram_energy_kwh": 0.0,
        "training_cpu_power_w": 0.0,
        "training_ram_power_w": 0.0,
        "training_emissions_kg_co2e": 0.0,
        "training_emissions_mg_co2e": 0.0,
        "tracking_mode": "none",
        "measurement_repeats": 1,
        **p_eval,
    }
    print(
        f"-> persistence: MAE={results['persistence']['mae_macro_cell_pts']:.4f} pts | "
        f"inf={results['persistence']['inference_wall_seconds']:.2f}s",
        flush=True,
    )

    comparisons = {
        "lightgbm_vs_gru_simple": compare_pair(
            results["lightgbm"], results["gru_simple"], "gru_simple", "lightgbm"
        ),
        "gru_modifie_vs_lightgbm": compare_pair(
            results["gru_modifie"], results["lightgbm"], "lightgbm", "gru_modifie"
        ),
        "lightgbm_soh_vs_gru_modifie": compare_pair(
            results["lightgbm_soh_features"], results["gru_modifie"], "gru_modifie", "lightgbm_soh_features"
        ),
        "lightgbm_vs_ols_physique": compare_pair(
            results["lightgbm"], results["ols_physique"], "ols_physique", "lightgbm"
        ),
        "ols_physique_vs_mean_rate": compare_pair(
            results["ols_physique"], results["mean_rate"], "mean_rate", "ols_physique"
        ),
        "lightgbm_vs_persistence": compare_pair(
            results["lightgbm"], results["persistence"], "persistence", "lightgbm"
        ),
    }

    report = {
        "protocol": {
            "train_file": str(args.train),
            "test_file": str(args.test),
            "train_cells": int(len(train_cells)),
            "test_cells": int(len(test_cells)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_test_cell_overlap": int(overlap),
            "metric": "MAE macro-moyenne par cellule (points de % SoH)",
            "origin_stride": 8,
            "target_stride": 8,
            "fast_mode": bool(args.fast),
        },
        "measurement": {
            "tool": "CodeCarbon OfflineEmissionsTracker",
            "sampling_seconds": 0.2,
            "tracking_mode": "process",
            "country_iso_code": "FRA",
            "hardware_note": (
                "CPU Intel Core i5-1235U (10 coeurs / 12 threads), sans GPU. "
                "RAPL (/sys/class/powercap) restreint aux privilèges root : CodeCarbon "
                "estime la consommation CPU+RAM en mode process selon le TDP et la charge CPU."
            ),
        },
        "models": results,
        "comparisons": comparisons,
    }

    json_path = out_dir / "impact_comparison.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    csv_path = out_dir / "impact_summary.csv"
    fieldnames = [
        "model",
        "label",
        "family",
        "mae_macro_cell_pts",
        "mean_signed_bias_pts",
        "overestimation_gt5_pct",
        "underestimation_lt5_pct",
        "training_wall_seconds",
        "training_energy_wh",
        "training_emissions_mg_co2e",
        "inference_wall_seconds",
        "inference_latency_ms_per_origin",
        "inference_energy_wh",
        "artifact_bytes",
        "n_cells",
        "n_origins",
        "n_pairs",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for name in [
            "lightgbm_soh_features",
            "gru_modifie",
            "lightgbm",
            "gru_simple",
            "ridge_linear",
            "ols_physique",
            "persistence",
            "mean_rate",
        ]:
            item = results[name]
            writer.writerow({"model": name, **{k: item[k] for k in fieldnames if k != "model"}})

    print(f"\nRapports écrits dans :\n- {json_path}\n- {csv_path}")


if __name__ == "__main__":
    main()
