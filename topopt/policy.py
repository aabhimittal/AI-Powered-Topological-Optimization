"""Policy-gradient (REINFORCE) optimization in the VAE latent space.

The 'policy' is a diagonal Gaussian over latent codes z ~ N(mu, sigma^2)
whose parameters are the thing being optimized. Each step samples a batch
of codes, decodes them to density fields, scores each with the (non-
differentiable) FEM compliance solver, and moves mu/sigma up the score
gradient via the log-derivative trick with a moving-average baseline.

This treats the FEM solver as a black-box reward, which is exactly why
policy gradients fit: no differentiable physics is required in the loop,
and sigma anneals naturally from exploration to exploitation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class PolicyResult:
    best_design: np.ndarray      # (nely, nelx)
    best_reward: float
    reward_history: list[float]  # mean batch reward per step
    mu: np.ndarray


def optimize_latent(decoder, reward_fn, latent_dim: int, steps: int = 60,
                    batch: int = 16, lr: float = 0.05, init_sigma: float = 1.0,
                    entropy_weight: float = 1e-3, seed: int = 0,
                    verbose: bool = False) -> PolicyResult:
    """REINFORCE over z.

    decoder:   z (B, latent_dim) tensor -> (B, 1, nely, nelx) tensor in [0,1]
    reward_fn: (nely, nelx) numpy density -> float (higher is better)
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu = torch.zeros(latent_dim, requires_grad=True)
    log_sigma = torch.full((latent_dim,), float(np.log(init_sigma)),
                           requires_grad=True)
    opt = torch.optim.Adam([mu, log_sigma], lr=lr)
    baseline, history = None, []
    best_r, best_x = -np.inf, None
    for step in range(steps):
        eps = torch.tensor(rng.standard_normal((batch, latent_dim)),
                           dtype=torch.float32)
        sigma = log_sigma.exp()
        z = mu + sigma * eps
        with torch.no_grad():
            designs = decoder(z).squeeze(1).numpy()
        rewards = np.array([reward_fn(d) for d in designs])
        i_best = int(rewards.argmax())
        if rewards[i_best] > best_r:
            best_r, best_x = float(rewards[i_best]), designs[i_best].copy()
        baseline = rewards.mean() if baseline is None \
            else 0.9 * baseline + 0.1 * rewards.mean()
        adv = torch.tensor(rewards - baseline, dtype=torch.float32)
        if adv.std() > 1e-8:
            adv = adv / adv.std()
        # log N(z; mu, sigma) summed over dims, for the sampled z (detached).
        logp = (-0.5 * ((z.detach() - mu) / sigma) ** 2 - log_sigma).sum(dim=1)
        entropy = log_sigma.sum()
        loss = -(adv * logp).mean() - entropy_weight * entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(rewards.mean()))
        if verbose and step % 10 == 0:
            print(f"  policy step {step}: mean r = {history[-1]:.4f}, "
                  f"best r = {best_r:.4f}, sigma = {float(sigma.mean()):.3f}")
    return PolicyResult(best_x, best_r, history, mu.detach().numpy())


def compliance_reward(problem, volfrac: float, c_ref: float,
                      vol_weight: float = 10.0):
    """Reward = -normalized compliance - quadratic volume overshoot penalty.

    c_ref (compliance of the uniform-density design) makes the scale
    problem-independent so learning rates transfer across load cases.
    """
    def reward(density: np.ndarray) -> float:
        d = np.clip(density, 1e-3, 1.0)
        c, _, _ = problem.solve(d)
        over = max(0.0, float(d.mean()) - volfrac)
        return -c / c_ref - vol_weight * over ** 2
    return reward


def case_reward(case, c_ref: float | None = None, vol_weight: float = 10.0,
                stress_weight: float = 0.0, sigma_ref: float | None = None):
    """Reward for a full DesignCase, decoded designs projected onto feasibility.

    A decoder knows nothing about bolt holes. Rather than punishing violations
    after the fact — which wastes most of the search budget learning to avoid
    them — the decoded field is CLIPPED onto the passive bounds first and then
    scored. The policy therefore only ever explores manufacturable designs.

    `stress_weight` > 0 adds a peak-stress term, so the latent search can
    optimize the criterion the part is actually qualified against.
    """
    import numpy as _np

    problem = case.problem
    nely, nelx = problem.nely, problem.nelx
    lo = _np.zeros((nely, nelx))
    hi = _np.ones((nely, nelx))
    if case.passive_solid is not None:
        lo = _np.where(case.passive_solid, 1.0, lo)
    if case.passive_void is not None:
        hi = _np.where(case.passive_void, 0.0, hi)
    if c_ref is None:
        c_ref, _, _ = problem.solve(_np.full((nely, nelx), case.volfrac))
    c_ref = float(c_ref) or 1.0

    def reward(density: _np.ndarray) -> float:
        d = _np.clip(_np.clip(density, 1e-3, 1.0), lo, _np.maximum(hi, 1e-3))
        c, _, _ = problem.solve(d)
        over = max(0.0, float(d.mean()) - case.volfrac)
        r = -c / c_ref - vol_weight * over ** 2
        if stress_weight:
            from .stress import pnorm_stress
            g, _, _ = pnorm_stress(problem, d)
            r -= stress_weight * float(g) / (sigma_ref or 1.0)
        return r
    return reward
