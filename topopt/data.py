"""Dataset generation: SIMP solutions of randomized load cases.

Runs the classic optimizer on cantilevers with randomized load heights and
volume fractions, harvesting both intermediate iterates (past the initial
transient) and converged designs. Iterates add cheap diversity — they are
valid, near-feasible structures the VAE should also cover.
"""
from __future__ import annotations

import numpy as np

from .fem import cantilever, simp


def generate_dataset(nelx: int = 64, nely: int = 32, n_problems: int = 12,
                     volfrac_range: tuple[float, float] = (0.3, 0.5),
                     maxiter: int = 50, seed: int = 0,
                     verbose: bool = False) -> np.ndarray:
    """Returns (N, nely, nelx) density fields in [0, 1]."""
    rng = np.random.default_rng(seed)
    designs: list[np.ndarray] = []
    for k in range(n_problems):
        load_frac = float(rng.uniform(0.4, 1.0))
        vf = float(rng.uniform(*volfrac_range))
        prob = cantilever(nelx, nely, load_frac=load_frac)
        snaps: list[np.ndarray] = []

        def snap(it, xphys, c):
            if it >= 15 and it % 5 == 0:
                snaps.append(xphys.copy())

        x, c, _ = simp(prob, volfrac=vf, maxiter=maxiter, callback=snap)
        designs += snaps + [x]
        if verbose:
            print(f"  problem {k + 1}/{n_problems} ({prob.name}, vf={vf:.2f}): "
                  f"c = {c:.2f}, {len(snaps) + 1} samples")
    return np.clip(np.stack(designs), 0.0, 1.0)
