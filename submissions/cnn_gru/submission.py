import torch
import torch.nn as nn

class CNNGRU(nn.Module):
    def __init__(self, num_features=11, hidden_dim=32):
        super().__init__()
        # 1. Extraction de motifs locaux sur 3 cycles consécutifs
        self.conv1d = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        # 2. Modélisation de la séquence globale
        self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        
        # 3. Tête de prédiction de la perte (Delta SoH)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 1, 32), # hidden_dim + 1 horizon
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, history, horizon):
        # history: (batch, seq_len, 11) -> transposition pour Conv1d: (batch, 11, seq_len)
        x = history.transpose(1, 2)
        x = self.conv1d(x)
        
        # Remise au format séquence: (batch, seq_len, hidden_dim)
        x = x.transpose(1, 2)
        _, hidden = self.gru(x)
        encoded = hidden[-1] # Dernier état caché (batch, hidden_dim)
        
        # Fusion avec l'horizon futur
        features = torch.cat([encoded, horizon[:, None]], dim=1)
        
        # Prédiction du Delta (perte de SoH positive)
        delta_soh = torch.relu(self.head(features).squeeze(1))
        return delta_soh