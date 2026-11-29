# Description: Script for holding stuff for the Disjoint Generative Multimodal Model
# Author: Anton D. Lautrup, Daniel S. Rasmussen & Mads B. Nielsen
# Date: 05-06-2026

import numpy as np
import pandas as pd

from copy import deepcopy
from typing import Literal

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
def norm(c):
    return nn.GroupNorm(8, c)
class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.n1 = norm(c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = norm(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)
class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)
class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))

class IMG_VAE(nn.Module):
    """64x64 RGB (values in [0,1]) -> latent_dim -> 64x64 RGB."""

    def __init__(self, latent_dim, ch=(64, 128, 256, 256)):
        super().__init__()
        self.ch = ch
        self.bottleneck_hw = 64 // (2 ** len(ch))   # 4 for 4 stages
        flat = ch[-1] * self.bottleneck_hw ** 2     # 256*4*4 = 4096

        # Encoder: 64 -> 32 -> 16 -> 8 -> 4
        layers = [nn.Conv2d(3, ch[0], 3, padding=1)]
        c_prev = ch[0]
        for c in ch:
            layers += [ResBlock(c_prev, c), Down(c)]
            c_prev = c
        layers += [ResBlock(c_prev, c_prev), norm(c_prev), nn.SiLU(), nn.Flatten()]
        self.encoder = nn.Sequential(*layers)

        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

        # Decoder: 4 -> 8 -> 16 -> 32 -> 64
        self.fc_decode = nn.Linear(latent_dim, flat)
        rch = list(reversed(ch))
        layers = [ResBlock(rch[0], rch[0])]
        c_prev = rch[0]
        for c in rch:
            layers += [ResBlock(c_prev, c), Up(c)]
            c_prev = c
        layers += [ResBlock(c_prev, c_prev), norm(c_prev), nn.SiLU(),
                   nn.Conv2d(c_prev, 3, 3, padding=1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*layers)

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10, 10)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc_decode(z).view(-1, self.ch[-1], self.bottleneck_hw, self.bottleneck_hw)
        return self.decoder(h)

    def sample(self, n, t=0.7):
        z = torch.randn(n, self.fc_mu.out_features, device=next(self.parameters()).device) * 0.7
        return self.decode(z).detach().cpu().numpy()

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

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

def vae_loss_l1(x_recon, x, mu, logvar, kl_weight=1.0, free_bits=0.05):
    rec = F.l1_loss(x_recon, x)
    kl_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(0)
    kl = kl_dim.clamp(min=free_bits).sum() / x[0].numel()
    return rec + kl_weight * kl

import lpips
_lpips = None

def vae_loss_perceptual(x_recon, x, mu, logvar, kl_weight=1.0,
                        beta=2e-4, free_bits=0.0, lpips_w=0.5):
    global _lpips
    if _lpips is None:
        _lpips = lpips.LPIPS(net='vgg').to(x.device).eval()
        for p in _lpips.parameters():
            p.requires_grad_(False)

    rec  = F.l1_loss(x_recon, x)
    perc = _lpips(x_recon * 2 - 1, x * 2 - 1).mean()

    kl_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(0)   # per-dim, batch mean
    kl = kl_dim.clamp(min=free_bits).sum()                            # total nats per image

    return rec + lpips_w * perc + beta * kl_weight * kl

def train_vae(model, dataset, epochs=10, batch_size=32, optimiser: Literal['adam', 'adamw'] = 'adam', lr=1e-3, 
            warmup_epochs=5, loss_fn=vae_loss_mse, print_freq=50, patience=20, rel_tol=1e-3):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds    = TensorDataset(torch.tensor(dataset, dtype=torch.float32))
    dl    = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.to(device)
    if optimiser == 'adam':
        optim = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimiser == 'adamw':
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_loss = float('inf')    # best loss seen (used for checkpointing)
    ref_loss = float('inf')     # last loss that counted as a real improvement
    best_state_dict = None
    bad_epochs = 0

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            loss_epoch += loss.item()
        
        losses.append(loss_epoch / len(dl))
        
        if (epoch + 1) % print_freq == 0:
            print(f'Epoch {epoch+1}/{epochs}  loss={losses[-1]:.4f}  kl_weight={kl_weight:.3f}')
        
        # Early stopping based on validation loss
        if epoch >= warmup_epochs:   # loss isn't comparable while kl_weight is ramping
            if losses[-1] < best_loss:
                best_loss = losses[-1]
                best_state_dict = deepcopy(model.state_dict())

            if losses[-1] < ref_loss * (1 - rel_tol):   # >0.1% relative improvement
                ref_loss = losses[-1]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f'Early stopping at epoch {epoch+1}: no >{rel_tol:.1%} improvement in {patience} epochs.')
                    break
    
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored checkpoint at loss={best_loss:.4f}")
    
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

def train_validator(model, left_data, right_data, epochs=100, batch_size=64, lr=1e-3, print_freq=50, 
                        warmup_epochs=10, patience=20, rel_tol=1e-3, optimiser: Literal['adam', 'adamw'] = 'adam'):
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    if optimiser == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimiser == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_loss = float('inf')    # best loss seen (used for checkpointing)
    ref_loss = float('inf')     # last loss that counted as a real improvement
    best_state_dict = None
    bad_epochs = 0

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
        if ep >= warmup_epochs: 
            if losses[-1] < best_loss:
                best_loss = losses[-1]
                best_state_dict = deepcopy(model.state_dict())

            if losses[-1] < ref_loss * (1 - rel_tol):   # >0.1% relative improvement
                ref_loss = losses[-1]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f'Early stopping at epoch {ep+1}: no >{rel_tol:.1%} improvement in {patience} epochs.')
                    break
    
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored checkpoint at loss={best_loss:.4f}")
    
    model.eval()
    return model, losses

### Part for generating with the trained models

@torch.no_grad()
def gmm_encode_dataset(model, dataset, batch_size=256, device='cuda'):
    model.eval().to(device)
    mus = []
    for i in range(0, len(dataset), batch_size):
        xb = torch.tensor(dataset[i:i+batch_size], dtype=torch.float32, device=device)
        mu, _ = model.encode(xb)
        mus.append(mu.cpu())
    return torch.cat(mus).numpy()

def gmm_fit_prior(mus, n_components=10, covariance_type='full'):
    from sklearn.mixture import GaussianMixture
    gmm = GaussianMixture(n_components=n_components,
                          covariance_type=covariance_type,
                          reg_covar=1e-4, max_iter=200)
    gmm.fit(mus)
    return gmm

@torch.no_grad()
def gmm_sample(model, gmm, n=16, temperature=1.0, device='cuda'):
    z, _ = gmm.sample(n)
    z = torch.tensor(z, dtype=torch.float32, device=device)
    if temperature != 1.0:
        z = z.mean(0, keepdim=True) + (z - z.mean(0, keepdim=True)) * temperature
    return model.decode(z).cpu().numpy()

def dgmm_generate(
    tab_model, right_model, validator, 
    tab_scaler, right_scaler, right_inverse_scaler,
    num_samples=1000,
    max_iter=200,
    patience=10,
    init_threshold=0.50,
    sample_batch_size=512,
    use_gmm_prior = None,
    verbose=True,
    verbose_every=10,
):
    """Disjoint generation with validator joining - the image analogue of dgmm_generate above. 
    Sample the tabular rows and the images from their independent models, score each candidate 
    pair with the validator, and keep pairs above the threshold by rejection sampling. The acceptance rate is itself a result worth reporting.

    Only the modality-specific lines differ from the original: img_vae.decode(z) replaces
    ts_model.sample(), and there is no image scaler (the decoder already outputs [0, 1]), so
    the original's scaler_ts drops out entirely."""

    right_model.eval(); validator.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    right_model.to(device); validator.to(device)

    accepted_left, accepted_right = [], []
    acceptance_per_iter = []
    no_improve = 0

    for it in range(1, max_iter + 1):
        # Sample from independent models
        syn_left_raw = tab_model.generate(count=sample_batch_size).dataframe()

        if use_gmm_prior:
            syn_right_raw = gmm_sample(right_model, use_gmm_prior, sample_batch_size)
        else:
            syn_right_raw = right_model.sample(sample_batch_size)
        syn_right_raw = right_inverse_scaler(syn_right_raw)  # convert back to original image space

        # Score pairs with validator
        t_left = torch.tensor(
            tab_scaler(syn_left_raw), dtype=torch.float32
        ).to(device)
        t_right = torch.tensor(
            right_scaler(syn_right_raw), dtype=torch.float32
        ).to(device)

        with torch.no_grad():
            scores = torch.sigmoid(validator(t_left, t_right)).cpu().numpy()

        mask = scores >= init_threshold
        n_acc = int(mask.sum())
        acceptance_per_iter.append(n_acc / sample_batch_size)

        if n_acc > 0:
            accepted_left.append(syn_left_raw[mask].reset_index(drop=True))
            accepted_right.append(syn_right_raw[mask])
            no_improve = 0
        else:
            no_improve += 1

        total = sum(len(t) for t in accepted_left)
        if verbose and (n_acc > 0 or it % verbose_every == 0):
            print(f"Iter {it:3d}: +{n_acc:3d} accepted  (total {total}/{num_samples})")

        if total >= num_samples:
            if verbose:
                print("Target reached - stopping.")
            break
        if no_improve >= patience:
            if verbose:
                print("Patience exhausted - stopping.")
            break

    out_left = pd.concat(accepted_left, ignore_index=True).iloc[:num_samples]
    out_right = np.concatenate(accepted_right, axis=0)[:num_samples]
    acceptance_per_iter = np.array(acceptance_per_iter)
    return out_left, out_right, acceptance_per_iter

def dgmm_generate_no_validator(
    tab_model, right_model, right_inverse_scaler,
    num_samples=100, use_gmm_prior=None
):
    syn_tab_raw = tab_model.generate(count=num_samples).dataframe()
    if use_gmm_prior:
        syn_ts_raw  = gmm_sample(right_model, use_gmm_prior, num_samples)          # (B, T), scaled space
    else:
        syn_ts_raw  = right_model.sample(num_samples)          # (B, T), scaled space
    syn_ts_raw  = right_inverse_scaler(syn_ts_raw)

    return syn_tab_raw, syn_ts_raw