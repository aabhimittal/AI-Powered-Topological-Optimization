import numpy as np
import pytest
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


def test_conditional_vae_shapes():
    from topopt.vae import ConditionalDensityVAE
    m = ConditionalDensityVAE(nelx=32, nely=16, latent_dim=8, cond_dim=5)
    x = torch.rand(4, 1, 16, 32)
    c = torch.rand(4, 5)
    recon, mu, logvar = m(x, c)
    assert recon.shape == x.shape and mu.shape == (4, 8)
    assert m.decode(torch.randn(3, 8), torch.rand(3, 5)).shape == (3, 1, 16, 32)


def test_condition_steers_the_decoder_at_fixed_latent_code():
    """The point of conditioning: the same latent code must mean different
    structures for different jobs, or the model has learned to ignore the job."""
    from topopt.vae import train_cvae
    designs, conds = [], []
    for i in range(48):
        top = i % 2 == 0
        a = np.zeros((16, 32))
        a[2:6, :] = 1.0 if top else 0.0
        a[10:14, :] = 0.0 if top else 1.0
        designs.append(a)
        conds.append([1.0, 0.0] if top else [0.0, 1.0])
    m, losses = train_cvae(np.array(designs), np.array(conds, dtype=np.float32),
                           latent_dim=4, epochs=80, batch=8, seed=0)
    assert losses[-1] < 0.1 * losses[0]
    z = torch.zeros(1, 4)
    a = m.decode(z, torch.tensor([[1., 0.]])).detach().numpy()[0, 0]
    b = m.decode(z, torch.tensor([[0., 1.]])).detach().numpy()[0, 0]
    assert a[2:6].mean() > 0.8 and a[10:14].mean() < 0.2
    assert b[10:14].mean() > 0.8 and b[2:6].mean() < 0.2


def test_decoder_for_freezes_the_condition():
    from topopt.vae import ConditionalDensityVAE
    m = ConditionalDensityVAE(nelx=32, nely=16, latent_dim=6, cond_dim=4)
    dec = m.decoder_for(np.zeros(4, dtype=np.float32))
    out = dec(torch.randn(5, 6)).detach()
    assert out.shape == (5, 1, 16, 32)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_mismatched_conditions_are_rejected():
    from topopt.vae import train_cvae
    with pytest.raises(ValueError, match="same length"):
        train_cvae(np.zeros((4, 16, 32)), np.zeros((3, 5), dtype=np.float32),
                   epochs=1)
