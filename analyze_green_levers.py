"""Micro-expériences Green Coding, réduction des usages et sobriété en données."""

import argparse
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from codecarbon import OfflineEmissionsTracker
from codecarbon.output import OutputMethod

from analyze_impact import predict_ols_physique, train_ols_physique
from submissions.lightgbm.submission import BASE, RECENT, WINDOW
from submissions.lightgbm.submission import predict as predict_lightgbm
from train_lightgbm import ORIGINS_PER_CELL, PARAMS, ROUNDS, SEED, TARGETS_PER_ORIGIN
from train_lightgbm import make_pairs as make_pairs_pandas
from train_lightgbm import train as train_lightgbm_pandas

ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "impact"


def measure_cc(task_name, fn, raw_dir, repeats=1):
    raw_dir.mkdir(parents=True, exist_ok=True)
    tracker = OfflineEmissionsTracker(
        project_name=task_name,
        country_iso_code="FRA",
        measure_power_secs=0.1,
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
    wall = (time.perf_counter() - start) / repeats
    data = tracker.final_emissions_data
    e_kwh = float(data.energy_consumed) / repeats
    em_kg = float(data.emissions) / repeats
    return result, {
        "wall_seconds": float(wall),
        "energy_kwh": e_kwh,
        "energy_wh": e_kwh * 1000.0,
        "emissions_mg_co2e": em_kg * 1e6,
        "cpu_power_w": float(data.cpu_power),
        "ram_power_w": float(data.ram_power),
        "measurement_repeats": int(repeats),
    }


def make_pairs_numpy(data):
    """Version Green Coding (NumPy pur, O(1) par origine) équivalente à train_lightgbm.make_pairs."""
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    n_base = len(BASE)
    n_rec = len(RECENT)

    for _, cell in data.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        n = len(cell)
        if n < 2:
            continue

        efc = cell["EFC"].to_numpy(dtype=np.float64)
        soh = cell["soh_pct"].to_numpy(dtype=np.float64)
        soh_last_cu = cell["soh_last_cu"].to_numpy(dtype=np.float64)
        efc_last_cu = cell["EFC_last_cu"].to_numpy(dtype=np.float64)
        base_arr = cell[BASE].to_numpy(dtype=np.float64)
        rec_arr = cell[RECENT].to_numpy(dtype=np.float64)

        valid_rec = np.isfinite(rec_arr)
        clean_rec = np.where(valid_rec, rec_arr, 0.0)
        csum = np.vstack([np.zeros((1, n_rec), dtype=np.float64), np.cumsum(clean_rec, axis=0)])
        ccnt = np.vstack([np.zeros((1, n_rec), dtype=np.int64), np.cumsum(valid_rec, axis=0)])

        common_buf = np.empty(n_base + n_rec + 2, dtype=np.float64)

        for origin in rng.integers(0, n - 1, ORIGINS_PER_CELL):
            targets = rng.integers(origin + 1, n, TARGETS_PER_ORIGIN)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue

            o = int(origin)
            efc0 = efc[o]
            if np.isfinite(soh_last_cu[o]):
                anc_soh = soh_last_cu[o]
                anc_efc = efc_last_cu[o]
            else:
                anc_soh = 100.0
                anc_efc = 0.0

            rate = (100.0 - anc_soh) / anc_efc if anc_efc > 0.0 else np.nan

            start_w = 0 if o + 1 - WINDOW < 0 else o + 1 - WINDOW
            end_w = o + 1
            s_win = csum[end_w] - csum[start_w]
            c_win = ccnt[end_w] - ccnt[start_w]
            recent_mean = np.divide(
                s_win,
                c_win,
                out=np.full(n_rec, np.nan, dtype=np.float64),
                where=c_win > 0,
            )

            common_buf[:n_base] = base_arr[o]
            common_buf[n_base : n_base + n_rec] = recent_mean
            common_buf[n_base + n_rec] = efc0 - anc_efc
            common_buf[n_base + n_rec + 1] = rate

            horizon = efc[targets] - efc0
            n_t = len(horizon)
            mat = np.empty((n_t, n_base + n_rec + 5), dtype=np.float64)
            mat[:, : n_base + n_rec + 2] = common_buf
            mat[:, n_base + n_rec + 2] = horizon
            mat[:, n_base + n_rec + 3] = horizon + (efc0 - anc_efc)
            mat[:, n_base + n_rec + 4] = rate * horizon

            xs.append(mat)
            ys.append(soh[targets] - anc_soh)

    return np.vstack(xs), np.concatenate(ys)


def train_lightgbm_numpy(data):
    x, y = make_pairs_numpy(data)
    return lgb.train(PARAMS, lgb.Dataset(x, y), num_boost_round=ROUNDS)


def eval_policy(test, schema_features, booster, beta_ols=None, origin_stride=8, cascade=False):
    cell_maes, cell_over5, cell_under5 = [], [], []
    n_origins = 0
    lgbm_calls = 0
    n_pairs = 0

    for _, cell in test.groupby("cell_id", sort=False):
        cell = cell.sort_values("point_index").reset_index(drop=True)
        efc = cell["EFC"].to_numpy(dtype=np.float64)
        truth = cell["soh_pct"].to_numpy(dtype=np.float64)
        features = cell[schema_features]

        abs_sum = 0.0
        over5 = 0
        under5 = 0
        cnt = 0

        for origin in range(0, len(cell), origin_stride):
            targets = np.arange(origin + 8, len(cell), 8)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue

            history = features.iloc[: origin + 1]
            target_efc = efc[targets]
            n_origins += 1

            if cascade:
                pred_ols = predict_ols_physique(beta_ols, history, target_efc)
                last = history.iloc[-1]
                has_cu = np.isfinite(last["soh_last_cu"]) and np.isfinite(last["EFC_last_cu"])
                anc_s = float(last["soh_last_cu"]) if has_cu else 100.0
                if float(np.min(pred_ols)) < 88.0 or anc_s < 92.0:
                    pred = predict_lightgbm(booster, history, target_efc)
                    lgbm_calls += 1
                else:
                    pred = pred_ols
            else:
                pred = predict_lightgbm(booster, history, target_efc)
                lgbm_calls += 1

            diff = np.asarray(pred, dtype=np.float64) - truth[targets]
            abs_sum += float(np.abs(diff).sum())
            over5 += int((diff > 5.0).sum())
            under5 += int((diff < -5.0).sum())
            cnt += int(len(targets))

        if cnt:
            cell_maes.append(abs_sum / cnt)
            cell_over5.append(over5 / cnt * 100.0)
            cell_under5.append(under5 / cnt * 100.0)
            n_pairs += cnt

    return {
        "mae_macro_cell_pts": float(np.mean(cell_maes)),
        "overestimation_gt5_pct": float(np.mean(cell_over5)),
        "underestimation_lt5_pct": float(np.mean(cell_under5)),
        "n_cells": int(len(cell_maes)),
        "n_origins": int(n_origins),
        "n_pairs": int(n_pairs),
        "lgbm_calls": int(lgbm_calls),
        "lgbm_call_fraction_pct": float(lgbm_calls / n_origins * 100.0) if n_origins else 0.0,
    }


def stratified_cell_sample(train, fraction, seed=2026):
    if fraction >= 1.0:
        return train
    rng = np.random.default_rng(seed)
    chosen = []
    for _, grp in train.groupby("domain_id", sort=True):
        cells = np.sort(grp["cell_id"].unique())
        k = max(1, int(round(fraction * len(cells))))
        chosen.extend(rng.choice(cells, size=k, replace=False).tolist())
    return train[train["cell_id"].isin(chosen)].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "val_split/train.parquet")
    parser.add_argument("--test", type=Path, default=ROOT / "val_split/test.parquet")
    parser.add_argument("--schema", type=Path, default=ROOT / "val_split/schema.json")
    parser.add_argument("--output", type=Path, default=REPORT_DIR / "green_levers.json")
    args = parser.parse_args()

    raw_dir = REPORT_DIR / "codecarbon_raw"
    schema_features = json.loads(args.schema.read_text(encoding="utf-8-sig"))["features"]
    cols = ["cell_id", "domain_id", "point_index", "soh_pct", *schema_features]
    train = pd.read_parquet(args.train, columns=cols)
    test = pd.read_parquet(args.test, columns=cols)

    # --- Expérience A : Green Coding (Pandas .iloc vs NumPy pur) ---------------
    print("=== [Exp A] Vérification équivalence mathématique Pandas vs NumPy ===", flush=True)
    t0 = time.perf_counter()
    x_pd, y_pd = make_pairs_pandas(train)
    t_pairs_pd = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_np, y_np = make_pairs_numpy(train)
    t_pairs_np = time.perf_counter() - t0

    assert x_pd.shape == x_np.shape, f"Shape mismatch {x_pd.shape} vs {x_np.shape}"
    assert np.allclose(x_pd, x_np, rtol=1e-6, atol=1e-6, equal_nan=True), "X mismatch!"
    assert np.allclose(y_pd, y_np, rtol=1e-6, atol=1e-6), "Y mismatch!"
    print(f"Équivalence exacte vérifiée ! make_pairs Pandas={t_pairs_pd:.2f}s vs NumPy={t_pairs_np:.2f}s ({t_pairs_pd/t_pairs_np:.1f}×)", flush=True)

    booster_pd, cc_pd = measure_cc("green_lgbm_pandas", lambda: train_lightgbm_pandas(train), raw_dir)
    booster_np, cc_np = measure_cc("green_lgbm_numpy", lambda: train_lightgbm_numpy(train), raw_dir)
    eval_pd = eval_policy(test, schema_features, booster_pd, origin_stride=8, cascade=False)
    eval_np = eval_policy(test, schema_features, booster_np, origin_stride=8, cascade=False)

    exp_green_coding = {
        "equivalence_verified": True,
        "pairs_shape": list(x_np.shape),
        "make_pairs_pandas_seconds": float(t_pairs_pd),
        "make_pairs_numpy_seconds": float(t_pairs_np),
        "make_pairs_speedup": float(t_pairs_pd / t_pairs_np),
        "pandas_pipeline": {**cc_pd, "mae_macro_cell_pts": eval_pd["mae_macro_cell_pts"]},
        "numpy_pipeline": {**cc_np, "mae_macro_cell_pts": eval_np["mae_macro_cell_pts"]},
        "full_train_speedup": float(cc_pd["wall_seconds"] / cc_np["wall_seconds"]),
        "full_train_energy_reduction_factor": float(cc_pd["energy_wh"] / cc_np["energy_wh"]),
        "full_train_energy_savings_pct": float((1.0 - cc_np["energy_wh"] / cc_pd["energy_wh"]) * 100.0),
        "mae_diff_pts": float(abs(eval_pd["mae_macro_cell_pts"] - eval_np["mae_macro_cell_pts"])),
    }
    print(
        f"Green Coding full train: Pandas={cc_pd['wall_seconds']:.2f}s ({cc_pd['energy_wh']*1000:.1f} mWh) "
        f"-> NumPy={cc_np['wall_seconds']:.2f}s ({cc_np['energy_wh']*1000:.1f} mWh) | "
        f"speedup={exp_green_coding['full_train_speedup']:.2f}× | energy_factor={exp_green_coding['full_train_energy_reduction_factor']:.2f}×",
        flush=True,
    )

    # --- Expérience B : Réduction des usages à l'inférence ----------------------
    print("\n=== [Exp B] Réduction des usages à l'inférence ===", flush=True)
    beta_ols, _ = train_ols_physique(train)
    usage_policies = {}
    for pname, stride, use_cascade in [
        ("stride_8_ref", 8, False),
        ("stride_16", 16, False),
        ("stride_32", 32, False),
        ("cascade_ols_to_lgbm", 8, True),
    ]:
        res, cc_inf = measure_cc(
            f"usage_{pname}",
            lambda s=stride, c=use_cascade: eval_policy(
                test, schema_features, booster_np, beta_ols=beta_ols, origin_stride=s, cascade=c
            ),
            raw_dir,
        )
        usage_policies[pname] = {
            **res,
            "inference_wall_seconds": cc_inf["wall_seconds"],
            "inference_energy_wh": cc_inf["energy_wh"],
            "inference_emissions_mg_co2e": cc_inf["emissions_mg_co2e"],
        }

    ref_e = usage_policies["stride_8_ref"]["inference_energy_wh"]
    ref_t = usage_policies["stride_8_ref"]["inference_wall_seconds"]
    for pname, item in usage_policies.items():
        item["energy_savings_vs_stride8_pct"] = float((1.0 - item["inference_energy_wh"] / ref_e) * 100.0)
        item["time_savings_vs_stride8_pct"] = float((1.0 - item["inference_wall_seconds"] / ref_t) * 100.0)
        print(
            f"-> {pname}: origins={item['n_origins']} (lgbm={item['lgbm_call_fraction_pct']:.1f}%) | "
            f"MAE={item['mae_macro_cell_pts']:.4f} pts | "
            f"time={item['inference_wall_seconds']:.2f}s | energy={item['inference_energy_wh']*1000:.2f} mWh "
            f"(-{item['energy_savings_vs_stride8_pct']:.1f}%)",
            flush=True,
        )

    # --- Expérience C : Sobriété en données d'entraînement ----------------------
    print("\n=== [Exp C] Sobriété en données d'entraînement ===", flush=True)
    data_efficiency = []
    for frac in [0.25, 0.50, 0.75, 1.00]:
        sub_train = stratified_cell_sample(train, frac, seed=2026)
        b_sub, cc_sub = measure_cc(f"data_frac_{int(frac*100)}", lambda d=sub_train: train_lightgbm_numpy(d), raw_dir)
        ev_sub = eval_policy(test, schema_features, b_sub, origin_stride=8, cascade=False)
        entry = {
            "fraction": float(frac),
            "n_train_cells": int(sub_train["cell_id"].nunique()),
            "training_wall_seconds": cc_sub["wall_seconds"],
            "training_energy_wh": cc_sub["energy_wh"],
            "training_emissions_mg_co2e": cc_sub["emissions_mg_co2e"],
            "mae_macro_cell_pts": ev_sub["mae_macro_cell_pts"],
        }
        data_efficiency.append(entry)
        print(
            f"-> frac={int(frac*100)}% ({entry['n_train_cells']} cells): "
            f"MAE={entry['mae_macro_cell_pts']:.4f} pts | train={entry['training_wall_seconds']:.2f}s "
            f"({entry['training_energy_wh']*1000:.2f} mWh)",
            flush=True,
        )

    out = {
        "green_coding_numpy_vs_pandas": exp_green_coding,
        "usage_reduction_policies": usage_policies,
        "data_efficiency_curve": data_efficiency,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nÉcrit dans {args.output}")


if __name__ == "__main__":
    main()
