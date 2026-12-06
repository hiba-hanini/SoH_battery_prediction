from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import argparse

from submissions.gru_simple.submission import FEATURES, GRU, scale_horizon, window

ROOT = Path(__file__).resolve().parent
SEED = 20261116
EPOCHS = 3
PAIRS_PER_CELL = 128
BATCH_SIZE = 64


def train_model(train):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train = train.sort_values(["cell_id", "point_index"])

    values = train[FEATURES].astype("float32").replace([np.inf, -np.inf], np.nan)
    median = values.median().fillna(0)
    scale = values.fillna(median).std().fillna(1)
    scale = scale.where(scale > 1e-6, 1)
    model = GRU()
    model.median.copy_(torch.from_numpy(median.to_numpy(np.float32, copy=True)))
    model.scale.copy_(torch.from_numpy(scale.to_numpy(np.float32, copy=True)))

    histories, horizons, targets = [], [], []
    for _, cell in train.groupby("cell_id", sort=False):
        if len(cell) < 2:
            continue
        x = cell[FEATURES].to_numpy(dtype=np.float32)
        efc = cell["EFC"].to_numpy(dtype=float)
        soh = cell["soh_pct"].to_numpy(dtype=float)
        for origin in rng.integers(0, len(cell) - 1, size=PAIRS_PER_CELL):
            target = rng.integers(origin + 1, len(cell))
            distance = efc[target] - efc[origin]
            if np.isfinite(distance) and distance > 0 and np.isfinite(soh[target]):
                histories.append(window(x, origin))
                horizons.append(scale_horizon(distance))
                targets.append(soh[target])

    if not targets:
        raise ValueError("Aucune paire d'entraînement exploitable.")
    x = torch.from_numpy(np.stack(histories))
    h = torch.tensor(horizons, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        loss_sum = 0.0
        for batch in torch.randperm(len(y)).split(BATCH_SIZE):
            prediction = model.forecast(model.encode(x[batch]), h[batch])
            loss = F.l1_loss(prediction, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        print(f"Époque {epoch + 1}/{EPOCHS} | MAE train {loss_sum / len(y):.3f}")

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "train.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "submissions/gru_simple/weights.pt")
    args = parser.parse_args()

    train = pd.read_parquet(
        args.data, columns=["cell_id", "point_index", "soh_pct", *FEATURES]
    )
    model = train_model(train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    path = args.output
    print(f"Poids et normalisation sauvegardés dans {path}")


if __name__ == "__main__":
    main()
