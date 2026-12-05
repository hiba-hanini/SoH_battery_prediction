import numpy as np
import pandas as pd
import torch
from torch import nn
import argparse

from pathlib import Path


from submissions.gru_modifie.soh_features import history_arrays, origin_features, pair_features, RAW
from submissions.gru_modifie.submission import AnchoredGRU, seq_window


def build_seq_dataset(
    df,
    origin_stride=8,
    target_stride=8,
    max_targets=32,
    seed=0,
):
    """
    Construit le dataset pour entraîner le GRU.

    Pour chaque cellule :
        1. Sélectionne plusieurs origines dans son historique.
        2. Construit l'historique disponible à chaque origine.
        3. Construit une séquence temporelle pour le GRU.
        4. Sélectionne des cibles futures.
        5. Construit les features tabulaires et les labels.

    Retourne les séquences, les features, les labels,
    les poids et les métadonnées.
    """

    rng = np.random.default_rng(seed)

    # Stockage des données
    sequences = []
    features = []
    labels = []

    pair_origins = []
    origin_cells = []
    target_cells = []
    target_domains = []

    # Trier les observations et traiter chaque cellule séparément
    df = df.sort_values(["cell_id", "point_index"])

    for cell_id, cell_data in df.groupby("cell_id", sort=False):

        # Historique complet de la cellule
        full_history = history_arrays(cell_data)

        efc = cell_data["EFC"].to_numpy(dtype=float)
        soh = cell_data["soh_pct"].to_numpy(dtype=float)

        n_points = len(cell_data)
        domain_id = cell_data["domain_id"].iloc[0]

        # Parcourir les différentes origines
        for origin in range(0, n_points, origin_stride):

            # Sélectionner les observations futures servant de cibles
            targets = np.arange(
                origin + target_stride,
                n_points,
                target_stride,
            )

            # Conserver uniquement les cibles ayant un EFC supérieur à l'origine
            targets = targets[efc[targets] > efc[origin]]

            if len(targets) == 0:
                continue

            # Limiter le nombre de cibles pour chaque origine
            if len(targets) > max_targets:
                targets = np.sort(
                    rng.choice(targets, size=max_targets, replace=False)
                )

            # Construire l'historique disponible jusqu'à l'origine incluse
            history = {
                name: values[:origin + 1]
                for name, values in full_history.items()
            }

            # Extraire les caractéristiques de la cellule à cette origine
            origin_info = origin_features(history)

            # Construire la séquence temporelle destinée au GRU
            sequence = seq_window(history, origin_info)
            sequences.append(sequence)

            # Construire les features tabulaires pour chaque cible
            target_efc = efc[targets]
            X = pair_features(origin_info, target_efc)
            features.append(X)

            # Calculer les labels : variation du SOH par rapport au dernier CU
            y = soh[targets] - origin_info["soh_cu"]
            labels.append(y)

            # Associer chaque paire (origine, cible) à sa séquence
            sequence_id = len(sequences) - 1
            pair_origins.append(
                np.full(len(targets), sequence_id)
            )

            # Enregistrer les métadonnées des cibles
            origin_cells.append(cell_id)

            target_cells.append(
                np.full(len(targets), cell_id, dtype=object)
            )

            target_domains.append(
                np.full(len(targets), domain_id, dtype=object)
            )

    # Construire les métadonnées
    meta = pd.DataFrame({
        "cell_id": np.concatenate(target_cells),
        "domain_id": np.concatenate(target_domains),
    })

    # Donner un poids identique à chaque cellule,
    # indépendamment du nombre de paires qu'elle contient
    n_pairs_per_cell = (
        meta.groupby("cell_id")["cell_id"]
        .transform("size")
        .to_numpy(dtype=float)
    )

    weights = 1.0 / n_pairs_per_cell
    weights *= len(weights) / weights.sum()

    # Assembler le dataset final
    return {
        "seqs": np.stack(sequences),
        "X": pd.concat(features, ignore_index=True),
        "y": np.concatenate(labels).astype(np.float32),
        "w": weights.astype(np.float32),
        "pair_origin": np.concatenate(pair_origins),
        "origin_cell": np.array(origin_cells, dtype=object),
        "meta": meta,
    }



def subset(ds, cell_ids):
    """Restreint un jeu construit par build_seq_dataset à certaines cellules."""
    keep_o = np.isin(ds["origin_cell"], list(cell_ids))
    new_index = np.full(len(keep_o), -1)
    new_index[keep_o] = np.arange(keep_o.sum())
    keep_p = keep_o[ds["pair_origin"]]
    w = ds["w"][keep_p].astype(np.float64)
    meta = ds["meta"][keep_p].reset_index(drop=True)
    n_pairs = meta.groupby("cell_id")["cell_id"].transform("size").to_numpy(float)
    w = 1.0 / n_pairs
    w *= len(w) / w.sum()
    return {"seqs": ds["seqs"][keep_o], "X": ds["X"][keep_p].reset_index(drop=True), "y": ds["y"][keep_p],
            "w": w.astype(np.float32), "pair_origin": new_index[ds["pair_origin"][keep_p]],
            "origin_cell": ds["origin_cell"][keep_o], "meta": meta}


def _tensors(net, ds):
    return (torch.from_numpy(ds["seqs"]), torch.from_numpy(net.tab_array(ds["X"])),
            torch.from_numpy(ds["y"]), torch.from_numpy(ds["w"]))


def _pairs_by_origin(ds):
    order = np.argsort(ds["pair_origin"], kind="stable")
    counts = np.bincount(ds["pair_origin"], minlength=len(ds["seqs"]))
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return order, starts, counts


def _weighted_l1(net, S, T, Y, W, po):
    with torch.inference_mode():
        pred = torch.cat([net(S, T[i:i + 20000], po[i:i + 20000]) for i in range(0, len(Y), 20000)])
    return float((W * (pred - Y).abs()).sum() / W.sum())


def train_gru(ds, inner_val_frac=0.12, epochs=40, patience=6, batch_origins=256, lr=2e-3,
              hidden=64, seed=0, verbose=True):
    """Entraîne un AnchoredGRU. Arrêt anticipé sur des cellules du train mises de côté."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cells = np.unique(ds["origin_cell"])
    if len(cells) < 2:
        raise ValueError(
            "Il faut au moins 2 cellules pour séparer train et validation."
        )

    n_inner = min(
        len(cells) - 1,
        max(1, int(round(inner_val_frac * len(cells))))
    )
    inner = rng.choice(cells, size=n_inner, replace=False)
    tr, va = subset(ds, set(cells) - set(inner)), subset(ds, inner)

    tab_cols = list(tr["X"].columns)
    log_cols = [c for c in tab_cols if np.nanmax(np.abs(tr["X"][c].to_numpy(float))) > 50]
    net = AnchoredGRU(tab_cols, log_cols, hidden=hidden)
    net.fit_normalization(tr["seqs"], net.tab_array(tr["X"]))

    S, T, Y, W = _tensors(net, tr)
    Sv, Tv, Yv, Wv = _tensors(net, va)
    pov = torch.from_numpy(va["pair_origin"])
    order, starts, counts = _pairs_by_origin(tr)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, best_state, bad, history = np.inf, None, 0, []
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(S))
        for b in range(0, len(perm), batch_origins):
            oids = perm[b:b + batch_origins]
            pidx = np.concatenate([order[starts[o]:starts[o] + counts[o]] for o in oids])
            local = np.repeat(np.arange(len(oids)), counts[oids])
            pred = net(S[oids], T[pidx], torch.from_numpy(local))
            loss = (W[pidx] * (pred - Y[pidx]).abs()).sum() / W[pidx].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        net.eval()
        v = _weighted_l1(net, Sv, Tv, Yv, Wv, pov)
        history.append(v)
        if verbose:
            print(f"époque {ep + 1:2d} | erreur sur cellules mises de côté : {v:.3f}")
        if v < best - 1e-3:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, history


def save(net, path):
    torch.save({"state": net.state_dict(), "tab_cols": net.tab_cols, "log_cols": net.log_cols,
                "hidden": net.gru.hidden_size}, path)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="train.parquet", type=Path)
    parser.add_argument("--output", type=str, default="weights.pt")
    args = parser.parse_args()

    train = pd.read_parquet(args.data, columns=["cell_id", "domain_id","point_index", "soh_pct", *RAW])

    ds = build_seq_dataset(train)
    print(
    f"Entraînement sur {len(ds['y'])} paires, "
    f"{len(ds['seqs'])} origines, "
    f"{ds['meta']['cell_id'].nunique()} cellules, "
    f"{ds['meta']['domain_id'].nunique()} domaines."
    )
    net, history = train_gru(ds, inner_val_frac=0.12, epochs=40, patience=6, batch_origins=256,
                             lr=2e-3, hidden=64, seed=0, verbose=True)
    print(f"Erreur finale sur cellules mises de côté : {history[-1]:.3f}")
    print(f"Enregistrement du modèle dans {args.output}")
    save(net, args.output)


if __name__ == "__main__":
    main()