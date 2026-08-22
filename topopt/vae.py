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


class ConditionalDensityVAE(nn.Module):
    """VAE conditioned on a design-case descriptor.

    The unconditional model learns one blob of "structures that look like the
    training set", so a new boundary-condition family lands off-manifold and
    decodes to nonsense. Conditioning on the descriptor (load position and
    direction, volume budget, problem family, passive fractions) makes the
    latent code mean "which structure, given this job" instead of "which
    structure" — the difference between a model that memorizes cantilevers and
    one that transfers to a bracket it has never seen.

    The condition enters twice: broadcast as extra input channels so the
    encoder can factor it out of the posterior, and concatenated to z so the
    decoder cannot ignore it.
    """

    def __init__(self, nelx: int = 64, nely: int = 32, latent_dim: int = 32,
                 cond_dim: int = 15):
        super().__init__()
        assert nelx % 8 == 0 and nely % 8 == 0, "dims must be divisible by 8"
        self.nelx, self.nely = nelx, nely
        self.latent_dim, self.cond_dim = latent_dim, cond_dim
        ch = (32, 64, 128)
        self.enc = nn.Sequential(
            nn.Conv2d(1 + cond_dim, ch[0], 4, 2, 1), nn.ReLU(),
            nn.Conv2d(ch[0], ch[1], 4, 2, 1), nn.ReLU(),
            nn.Conv2d(ch[1], ch[2], 4, 2, 1), nn.ReLU(),
        )
        self.h, self.w = nely // 8, nelx // 8
        flat = ch[2] * self.h * self.w
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim + cond_dim, flat)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch[2], ch[1], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(ch[1], ch[0], 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(ch[0], 1, 4, 2, 1),
        )

    def encode(self, x, c):
        cmap = c[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.enc(torch.cat([x, cmap], dim=1)).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, c):
        h = self.fc_dec(torch.cat([z, c], dim=1)).view(-1, 128, self.h, self.w)
        return torch.sigmoid(self.dec(h))

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, c), mu, logvar

    def decoder_for(self, cond: np.ndarray):
        """Freeze a condition and return a plain z -> design decoder.

        This is what the policy-gradient search optimizes over: the condition
        pins the job, the latent code is the only thing left to choose.
        """
        c = torch.as_tensor(np.asarray(cond, dtype=np.float32)).reshape(1, -1)

        def decode(z: torch.Tensor) -> torch.Tensor:
            return self.decode(z, c.expand(z.shape[0], -1))
        return decode


def train_cvae(designs: np.ndarray, conds: np.ndarray, latent_dim: int = 32,
               epochs: int = 200, batch: int = 32, lr: float = 1e-3,
               beta: float = 0.5, seed: int = 0, verbose: bool = False):
    """designs: (N, nely, nelx) in [0, 1];  conds: (N, cond_dim)."""
    torch.manual_seed(seed)
    n, nely, nelx = designs.shape
    conds = np.asarray(conds, dtype=np.float32)
    if conds.shape[0] != n:
        raise ValueError("designs and conds must have the same length")
    model = ConditionalDensityVAE(nelx=nelx, nely=nely, latent_dim=latent_dim,
                                  cond_dim=conds.shape[1])
    data = torch.tensor(designs[:, None].astype(np.float32))
    cond_t = torch.tensor(conds)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, cb = data[idx], cond_t[idx]
            opt.zero_grad()
            recon, mu, logvar = model(xb, cb)
            loss, _, _ = vae_loss(recon, xb, mu, logvar, beta)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        losses.append(tot / n)
        if verbose and ep % 20 == 0:
            print(f"  cVAE epoch {ep}: loss = {losses[-1]:.2f}")
    model.eval()
    return model, losses
