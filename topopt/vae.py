"""Convolutional VAE over optimized density fields.

Learns a smooth, low-dimensional manifold of good structural topologies
from SIMP solutions. The latent space becomes the search space for the
policy-gradient optimizer: instead of optimizing nelx*nely densities
directly, we optimize ~32 latent coordinates where every decoded point
already looks like a manufacturable structure.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityVAE(nn.Module):
    """Input/output: (B, 1, nely, nelx) densities in [0, 1].

    nely and nelx must be divisible by 8 (three stride-2 convs).
    """

    def __init__(self, nelx: int = 64, nely: int = 32, latent_dim: int = 32):
        super().__init__()
        assert nelx % 8 == 0 and nely % 8 == 0, "dims must be divisible by 8"
        self.nelx, self.nely, self.latent_dim = nelx, nely, latent_dim
        ch = (32, 64, 128)
        self.enc = nn.Sequential(
            nn.Conv2d(1, ch[0], 4, 2, 1), nn.ReLU(),
            nn.Conv2d(ch[0], ch[1], 4, 2, 1), nn.ReLU(),
            nn.Conv2d(ch[1], ch[2], 4, 2, 1), nn.ReLU(),
        )
        self.h, self.w = nely // 8, nelx // 8
        flat = ch[2] * self.h * self.w
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch[2], ch[1], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(ch[1], ch[0], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(ch[0], 1, 4, 2, 1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 128, self.h, self.w)
        return torch.sigmoid(self.dec(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    bce = F.binary_cross_entropy(recon, x, reduction="sum") / x.shape[0]
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
    return bce + beta * kld, bce, kld


def train_vae(designs: np.ndarray, latent_dim: int = 32, epochs: int = 200,
              batch: int = 32, lr: float = 1e-3, beta: float = 0.5,
              seed: int = 0, verbose: bool = False) -> tuple[DensityVAE, list[float]]:
    """designs: (N, nely, nelx) in [0, 1]."""
    torch.manual_seed(seed)
    n, nely, nelx = designs.shape
    model = DensityVAE(nelx=nelx, nely=nely, latent_dim=latent_dim)
    data = torch.tensor(designs[:, None].astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            xb = data[perm[i:i + batch]]
            opt.zero_grad()
            recon, mu, logvar = model(xb)
            loss, _, _ = vae_loss(recon, xb, mu, logvar, beta)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(xb)
        losses.append(tot / n)
        if verbose and ep % 20 == 0:
            print(f"  VAE epoch {ep}: loss = {losses[-1]:.2f}")
    model.eval()
    return model, losses
