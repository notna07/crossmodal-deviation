# Description: Script for holding stuff for the Disjoint Generative Multimodal Model
# Author: Anton D. Lautrup
# Date: 05-06-2026

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class TSEncoder(nn.Module):
    def __init__(self, seq_len, hidden_dims, latent):
        super().__init__()
        self.gru   = nn.GRU(1, hidden_dims, batch_first=True)
        self.mu    = nn.Linear(hidden_dims, latent)
        self.logvar= nn.Linear(hidden_dims, latent)
        self.ln_enc = nn.LayerNorm(hidden_dims)

    def forward(self, x):          # x: (B, T)
        _, h_n = self.gru(x.unsqueeze(-1))
        h = h_n[-1]                       # (B, HIDDEN)
        h = self.ln_enc(h)
        return self.mu(h), self.logvar(h)

class TSDecoder(nn.Module):
    def __init__(self, seq_len, hidden_dims, latent):
        super().__init__()
        self.seq_len = seq_len
        self.fc  = nn.Sequential(nn.Linear(latent, hidden_dims), nn.ReLU())
        self.gru = nn.GRU(1, hidden_dims, batch_first=True)
        self.out = nn.Linear(hidden_dims, 1)
        self.ln_dec = nn.LayerNorm(hidden_dims)

    def forward(self, z):          # z: (B, latent)
        h0 = torch.tanh(self.fc(z)).unsqueeze(0)       # (1, B, HIDDEN)
        inp = torch.zeros(z.size(0), self.seq_len, 1, device=z.device)
        out, _ = self.gru(inp, h0)         # (B, T, HIDDEN)
        out = self.ln_dec(out)
        return self.out(out).squeeze(-1)   # (B, T)

class TSVAE(nn.Module):
    def __init__(self, seq_len, hidden_dims, latent):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dims = hidden_dims
        self.latent = latent
        self.enc = TSEncoder(seq_len=seq_len, hidden_dims=hidden_dims, latent=latent)
        self.dec = TSDecoder(seq_len=seq_len, hidden_dims=hidden_dims, latent=latent)

    def reparameterise(self, mu, logvar):
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def forward(self, x):
        mu, lv = self.enc(x)
        z = self.reparameterise(mu, lv)
        return self.dec(z), mu, lv

    def sample(self, n):
        z = torch.randn(n, self.latent, device=next(self.parameters()).device)
        return self.dec(z).detach().cpu().numpy()

    def save_state_dict(self, path):
        torch.save(self.state_dict(), path)

    def load_state_dict(self, state_dict_or_path, map_location=None):
        if isinstance(state_dict_or_path, str):
            sd = torch.load(state_dict_or_path, map_location=map_location)
        else:
            sd = state_dict_or_path
        return super().load_state_dict(sd)

def train_tsvae(model, dataset, epochs=10, batch_size=32, lr=1e-3, warmup_epochs=5, print_freq=50, early_stop_thresh=1e-3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds    = TensorDataset(torch.tensor(dataset, dtype=torch.float32))
    dl    = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    losses = []
    model.train()
    for epoch in range(epochs):
        kl_weight = min(1.0, epoch / warmup_epochs)

        loss_epoch = 0
        for batch_idx, (xb,) in enumerate(dl):
            xb = xb.to(device)
            optim.zero_grad()

            xr, mu, lv = model(xb)
            recon = nn.functional.mse_loss(xr, xb, reduction='sum')
            kl    = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
            loss  = recon + kl_weight * kl
            
            loss.backward()
            optim.step()

            loss_epoch += loss.item()
        
        losses.append(loss_epoch / len(ds))
        
        if (epoch + 1) % print_freq == 0:
            print(f'Epoch {epoch+1}/{epochs}  loss={losses[-1]:.2f}  kl_weight={kl_weight:.3f}')
        
        if losses[-1] < best_loss:
            best_loss = losses[-1]
            best_state_dict = model.state_dict()

        # Early stopping based on validation loss
        if epoch > warmup_epochs:
            if len(losses) > 10 and np.mean(np.abs(np.diff(losses[-10:]))) < early_stop_thresh:
                print(f'Early stopping at epoch {epoch+1} due to no improvement.')
                break
    
    model.load_state_dict(best_state_dict)
    print(f"Restorred checkpoint at loss={best_loss:.2f}")
    
    model.eval()
    return model, losses

from sklearn.model_selection import train_test_split
def build_multimodal_validator_dataset(tab_scaled, ts_scaled, batch_size=64, test_size=0.2):
    """Builds labelled dataset: real pairs = 1, shuffled pairs = 0"""
    N = len(tab_scaled)
    tab_t   = torch.tensor(tab_scaled, dtype=torch.float32)
    ts_t    = torch.tensor(ts_scaled,  dtype=torch.float32)
    ts_shuf = ts_t[torch.randperm(N)]

    all_tab = torch.cat([tab_t, tab_t]).numpy()
    all_ts  = torch.cat([ts_t, ts_shuf]).numpy()
    all_y   = np.concatenate([np.ones(N), np.zeros(N)])

    #train / test split
    idx_train, idx_test = train_test_split(
        np.arange(len(all_y)), test_size=0.2,
        stratify=all_y
    )

    train_tab = torch.tensor(all_tab[idx_train], dtype=torch.float32)
    train_ts  = torch.tensor(all_ts[idx_train],  dtype=torch.float32)
    train_y   = torch.tensor(all_y[idx_train],   dtype=torch.float32)

    test_tab  = torch.tensor(all_tab[idx_test],  dtype=torch.float32)
    test_ts   = torch.tensor(all_ts[idx_test],   dtype=torch.float32)
    test_y    = torch.tensor(all_y[idx_test],    dtype=torch.float32)

    val_dl_train = DataLoader(
        TensorDataset(train_tab, train_ts, train_y),
        batch_size=batch_size, shuffle=True
    )

    val_dl_test = DataLoader(
        TensorDataset(test_tab, test_ts, test_y),
        batch_size=batch_size, shuffle=False
    )
    return val_dl_train, val_dl_test

class TabXTS_Validator(nn.Module):
    def __init__(self, tab_dim, ts_hidden=32, tab_hidden=32):
        super().__init__()
        # time-series branch
        self.ts_gru = nn.GRU(1, ts_hidden, batch_first=True)
        # tabular branch
        self.tab_fc = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden), nn.ReLU()
        )
        # joint head
        self.head = nn.Sequential(
            nn.Linear(ts_hidden + tab_hidden, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, tab, ts):           # tab: (B, 5), ts: (B, T)
        h, _ = self.ts_gru(ts.unsqueeze(-1))
        h_ts = h[:, -1]
        h_tab= self.tab_fc(tab)
        return self.head(torch.cat([h_ts, h_tab], dim=-1)).squeeze(-1)
    
    def save_state_dict(self, path):
        torch.save(self.state_dict(), path)

    def load_state_dict(self, state_dict_or_path, map_location=None):
        if isinstance(state_dict_or_path, str):
            sd = torch.load(state_dict_or_path, map_location=map_location)
        else:
            sd = state_dict_or_path
        return super().load_state_dict(sd)

def train_tabxts(model, tab_data, ts_data, epochs=100, batch_size=64, lr=1e-3, print_freq=50, early_stop_earliest=10, early_stop_thresh=1e-3):
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    losses = []
    model.train()
    for ep in range(epochs):
        loss_epoch = 0
        val_dl, _ = build_multimodal_validator_dataset(tab_data, ts_data, batch_size=batch_size)
        for tb, ts_b, yb in val_dl:
            tb, ts_b, yb = tb.to(device), ts_b.to(device), yb.to(device)
            pred = model(tb, ts_b)
            loss = criterion(pred, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

            loss_epoch += loss.item()
        
        losses.append(loss_epoch / len(val_dl.dataset))

        if (ep + 1) % print_freq == 0:
            with torch.no_grad():
                _, test_dl = build_multimodal_validator_dataset(tab_data, ts_data, batch_size=batch_size)
                test_probs, test_labels = [], []
                for tb, ts_b, yb in test_dl:
                    tb, ts_b, yb = tb.to(device), ts_b.to(device), yb.to(device)
                    pred = model(tb, ts_b)
                    test_probs.append(torch.sigmoid(pred).cpu())
                    test_labels.append(yb.cpu())
                test_probs = torch.cat(test_probs).numpy()
                test_labels = torch.cat(test_labels).numpy()
                val_acc = accuracy_score(test_labels, (test_probs >= 0.5).astype(int))
                val_auc = roc_auc_score(test_labels, test_probs)
                val_brier = brier_score_loss(test_labels, test_probs)
            print(f'Epoch {ep+1}  loss={loss.item():.4f}\n  Val Acc={val_acc:.4f}  Val AUC={val_auc:.4f}  Val Brier={val_brier:.4f}')
        
        # Early stopping based on validation loss
        if ep > early_stop_earliest:
            if len(losses) > 10 and np.mean(np.abs(np.diff(losses[-10:]))) < early_stop_thresh:
                print(f'Early stopping at epoch {ep+1} due to no improvement.')
                break
    model.eval()
    return model, losses