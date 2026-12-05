from pathlib import Path

import torch
from torch import nn
import numpy as np

try:  # importé comme paquet (train_gru_modifie.py)
    from .soh_features import history_arrays, origin_features, pair_features, UPPER_MARGIN
except ImportError:  # chargé seul par l'évaluateur : le dossier de submission.py est dans sys.path
    from soh_features import history_arrays, origin_features, pair_features, UPPER_MARGIN

SEQ_NAMES = ["efc_rel", "soh_cu_rel", "t_mean", "soc_mean", "soc_std", "v_mean", "v_std",
             "crate_rms", "rest", "log_duration", "is_real"]
SEQ_LEN, SEQ_STRIDE = 64, 4


class AnchoredGRU(nn.Module):
    def __init__(self, tab_cols, log_cols, hidden=64):
        super().__init__()
        self.tab_cols, self.log_cols = list(tab_cols), list(log_cols)
        n_seq, n_tab = len(SEQ_NAMES), 2 * len(self.tab_cols)  # valeurs + indicateurs de manque
        for name, size in [("seq_mean", n_seq), ("seq_std", n_seq), ("tab_mean", len(tab_cols)),
                           ("tab_std", len(tab_cols))]:
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))
        self.gru = nn.GRU(n_seq, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_tab, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
        )

    def tab_array(self, X):
        T = X[self.tab_cols].to_numpy(dtype=np.float64).copy()
        for j, c in enumerate(self.tab_cols):
            if c in self.log_cols:
                T[:, j] = np.sign(T[:, j]) * np.log1p(np.abs(T[:, j]))
        return T.astype(np.float32)

    def fit_normalization(self, seqs, T):
        self.seq_mean.copy_(torch.from_numpy(seqs.reshape(-1, seqs.shape[-1]).mean(0)))
        self.seq_std.copy_(torch.from_numpy(seqs.reshape(-1, seqs.shape[-1]).std(0) + 1e-3))
        self.tab_mean.copy_(torch.from_numpy(np.nanmean(T, 0)))
        self.tab_std.copy_(torch.from_numpy(np.nanstd(T, 0) + 1e-3))

    def forward(self, seq, tab, origin_of_pair):
        seq = (seq - self.seq_mean) / self.seq_std
        _, h = self.gru(seq)
        h = h[-1][origin_of_pair]
        missing = torch.isnan(tab)
        tab = torch.where(missing, torch.zeros_like(tab), (tab - self.tab_mean) / self.tab_std).clamp(-8, 8)
        out = self.head(torch.cat([h, tab, missing.float()], dim=1)).squeeze(1)
        return -nn.functional.softplus(out)  # chute toujours <= 0


def seq_window(a, f):
    """Les SEQ_LEN derniers pas de l'historique (1 ligne sur SEQ_STRIDE), relatifs à l'origine."""
    n = len(a["EFC"])
    raw_idx = n - 1 - SEQ_STRIDE * np.arange(SEQ_LEN)[::-1]
    idx = np.clip(raw_idx, 0, None)
    cap = f["capacity_ah"] if np.isfinite(f["capacity_ah"]) and f["capacity_ah"] > 0 else 3.0
    soh_rel = np.nan_to_num(a["soh_last_cu"][idx] - f["soh_cu"])
    cols = [
        (a["EFC"][idx] - f["efc0"]) / 100.0, soh_rel, a["t_mean"][idx], a["soc_mean"][idx],
        a["soc_std"][idx], a["v_mean"][idx], a["v_std"][idx], a["i_rms"][idx] / cap,
        a["rest_fraction"][idx], np.log1p(a["duration_hours"][idx]), (raw_idx >= 0).astype(float),
    ]
    return np.nan_to_num(np.stack(cols, 1)).astype(np.float32)



def load_model():

    path = Path(__file__).resolve().with_name("weights.pt")

    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    net = AnchoredGRU(
        ckpt["tab_cols"],
        ckpt["log_cols"],
        hidden=ckpt["hidden"]
    )

    net.load_state_dict(ckpt["state"])
    return net.eval()


@torch.inference_mode()
def predict(net, history_df, target_efc):
    a = history_arrays(history_df)
    f = origin_features(a)
    X = pair_features(f, target_efc)
    seq = torch.from_numpy(seq_window(a, f)[None])
    tab = torch.from_numpy(net.tab_array(X))
    drop = net(seq, tab, torch.zeros(len(X), dtype=torch.long)).numpy()
    return np.clip(f["soh_cu"] + drop, 0.0, f["soh_cu"] + UPPER_MARGIN)