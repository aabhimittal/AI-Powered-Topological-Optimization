import numpy as np
import torch

from topopt.vae import DensityVAE, train_vae


def test_shapes_roundtrip():
    m = DensityVAE(nelx=32, nely=16, latent_dim=8)
    x = torch.rand(4, 1, 16, 32)
    recon, mu, logvar = m(x)
    assert recon.shape == x.shape
    assert mu.shape == (4, 8)
    assert recon.min() >= 0 and recon.max() <= 1


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    # Structured toy data: half-planes at varying heights.
    ys = rng.integers(4, 12, size=32)
    data = np.stack([(np.arange(16)[:, None] < y).astype(float)
                     * np.ones((16, 32)) for y in ys])
    model, losses = train_vae(data, latent_dim=4, epochs=30, batch=8, seed=0)
    assert losses[-1] < 0.5 * losses[0]


def test_decode_from_prior():
    m = DensityVAE(nelx=32, nely=16, latent_dim=8)
    out = m.decode(torch.randn(3, 8))
    assert out.shape == (3, 1, 16, 32)
