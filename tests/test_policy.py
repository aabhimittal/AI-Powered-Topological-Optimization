import numpy as np
import torch

from topopt.policy import optimize_latent


def test_reinforce_finds_quadratic_optimum():
    """With an identity decoder and reward -||x - target||^2, the Gaussian
    policy mean should move to the target."""
    target = np.array([1.5, -0.5, 2.0, 0.0], dtype=np.float32)

    def decoder(z):
        return z.unsqueeze(1).unsqueeze(1)  # (B,1,1,latent)

    def reward(x):
        return -float(np.sum((x.ravel() - target) ** 2))

    res = optimize_latent(decoder, reward, latent_dim=4, steps=150,
                          batch=32, lr=0.1, seed=1)
    assert res.reward_history[-1] > res.reward_history[0]
    assert np.abs(res.mu - target).max() < 0.5
    assert res.best_reward > -0.5
