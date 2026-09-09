# Description: Script for holding stuff for the Disjoint Generative Multimodal Model
# Author: Anton D. Lautrup, Daniel S. Rasmussen & Mads B. Nielsen
# Date: 05-06-2026

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

### Parts for time-series model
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

### Parts for image model
class IMG_VAE(nn.Module):
    def __init__(self, latent_dim, img_size=64):
        super().__init__()
        self.img_size = img_size
        self.latent_dim = latent_dim
        
        # Encoder: flexible input size -> conv layers -> adaptive pool to 8x8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
        )
        
        # Adaptive pooling to ensure consistent output size (8x8) regardless of input
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))
        
        self.fc_mu     = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(256 * 8 * 8, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, 256 * 8 * 8)
        
        # Decoder: 8x8 -> upsample back to original size
        self.decoder_layers = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
        )
        
        # Adaptive output to match input image size
        self.adaptive_output = nn.AdaptiveAvgPool2d((img_size, img_size))
        self.final_sigmoid = nn.Sigmoid()

    def encode(self, x):
        h = self.encoder(x)
        h = self.adaptive_pool(h)
        h = h.view(h.size(0), -1)  # Flatten
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(-1, 256, 8, 8)  # Reshape to 8x8 feature maps
        h = self.decoder_layers(h)
        h = self.adaptive_output(h)  # Resize to match input image size
        h = self.final_sigmoid(h)
        return h

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

    def sample(self, n):
        z = torch.randn(n, self.latent_dim, device=next(self.parameters()).device)
        return self.decode(z).detach().cpu().numpy()

    def save_state_dict(self, path):
        torch.save(self.state_dict(), path)

    def load_state_dict(self, state_dict_or_path, map_location=None):
        if isinstance(state_dict_or_path, str):
            sd = torch.load(state_dict_or_path, map_location=map_location)
        else:
            sd = state_dict_or_path
        return super().load_state_dict(sd)


### Parts for training the generative VAEs
def vae_loss_bce(x_recon, x, mu, logvar, kl_weight=1.0):
    """Use binary cross-entropy for reconstruction loss and KL divergence for regularization."""
    recon = F.binary_cross_entropy(x_recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl_weight * kl

def vae_loss_mse(x_recon, x, mu, logvar, kl_weight=1.0):
    """Use mean squared error for reconstruction loss and KL divergence for regularization."""
    recon = F.mse_loss(x_recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl_weight * kl

def train_vae(model, dataset, epochs=10, batch_size=32, lr=1e-3, warmup_epochs=5, loss_fn=vae_loss_mse, print_freq=50, early_stop_thresh=1e-3):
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
            loss = loss_fn(xr, xb, mu, lv, kl_weight=kl_weight)
            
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


### Validator model setup
from sklearn.model_selection import train_test_split
def build_multimodal_validator_dataset(left_scaled, right_scaled, batch_size=64, test_size=0.2):
    """Builds labelled dataset: real pairs = 1, shuffled pairs = 0"""
    N = len(left_scaled)
    left_t   = torch.tensor(left_scaled, dtype=torch.float32)
    right_t    = torch.tensor(right_scaled,  dtype=torch.float32)
    right_shuf = right_t[torch.randperm(N)]

    all_left = torch.cat([left_t, left_t]).numpy()
    all_right  = torch.cat([right_t, right_shuf]).numpy()
    all_y   = np.concatenate([np.ones(N), np.zeros(N)])

    #train / test split
    idx_train, idx_test = train_test_split(
        np.arange(len(all_y)), test_size=0.2,
        stratify=all_y
    )

    train_left = torch.tensor(all_left[idx_train], dtype=torch.float32)
    train_right  = torch.tensor(all_right[idx_train],  dtype=torch.float32)
    train_y   = torch.tensor(all_y[idx_train],   dtype=torch.float32)

    test_left  = torch.tensor(all_left[idx_test],  dtype=torch.float32)
    test_right   = torch.tensor(all_right[idx_test],   dtype=torch.float32)
    test_y    = torch.tensor(all_y[idx_test],    dtype=torch.float32)

    val_dl_train = DataLoader(
        TensorDataset(train_left, train_right, train_y),
        batch_size=batch_size, shuffle=True
    )

    val_dl_test = DataLoader(
        TensorDataset(test_left, test_right, test_y),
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

class TabXImgValidator(nn.Module):
    def __init__(self, tab_dim, img_size=48, img_hidden=32, tab_hidden=32):
        super().__init__()
        self.img_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * (img_size // 8) * (img_size // 8), img_hidden), nn.ReLU(),
        )
        self.tab_fc = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(img_hidden + tab_hidden, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, tab, img):          # tab: (B, 3), img: (B, 3, 48, 48)
        h_img = self.img_cnn(img)
        h_tab = self.tab_fc(tab)
        return self.head(torch.cat([h_img, h_tab], dim=1)).squeeze(-1)
    
    def save_state_dict(self, path):
            torch.save(self.state_dict(), path)
    
    def load_state_dict(self, state_dict_or_path, map_location=None):
        if isinstance(state_dict_or_path, str):
            sd = torch.load(state_dict_or_path, map_location=map_location)
        else:
            sd = state_dict_or_path
        return super().load_state_dict(sd)

def train_validator(model, left_data, right_data, epochs=100, batch_size=64, lr=1e-3, print_freq=50, early_stop_earliest=10, early_stop_thresh=1e-3):
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    losses = []
    model.train()
    for ep in range(epochs):
        loss_epoch = 0
        val_dl, _ = build_multimodal_validator_dataset(left_data, right_data, batch_size=batch_size)
        for tl, tr, yb in val_dl:
            tl, tr, yb = tl.to(device), tr.to(device), yb.to(device)
            pred = model(tl, tr)
            loss = criterion(pred, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

            loss_epoch += loss.item()
        
        losses.append(loss_epoch / len(val_dl.dataset))

        if (ep + 1) % print_freq == 0:
            with torch.no_grad():
                _, test_dl = build_multimodal_validator_dataset(left_data, right_data, batch_size=batch_size)
                test_probs, test_labels = [], []
                for tl, tr, yb in test_dl:
                    tl, tr, yb = tl.to(device), tr.to(device), yb.to(device)
                    pred = model(tl, tr)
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