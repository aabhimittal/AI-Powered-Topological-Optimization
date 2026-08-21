"""Dataset generation: SIMP solutions across randomized industrial cases.

The generative model is only as general as its training distribution. A
dataset of cantilevers teaches a model about cantilevers; sampling several
problem FAMILIES, load directions, volume budgets and support layouts — each
paired with the descriptor that identifies it — is what lets the conditional
model transfer to a case it has not seen.

Intermediate SIMP iterates are harvested alongside the converged designs:
they are valid, near-feasible structures that cost nothing extra to collect
and they densify the manifold between optima.
"""
from __future__ import annotations

import numpy as np

from .fem import cantilever, simp
from .loads import (DESCRIPTOR_DIM, bridge, cantilever_case, l_bracket,
                    mbb_case, michell, multiload_cantilever)


def _sample_case(rng, nelx, nely):
    """Draw a random job from the industrial case mix."""
    family = rng.choice(["cantilever", "cantilever", "michell", "mbb",
                         "bridge", "multiload", "l_bracket"])
    vf = float(rng.uniform(0.25, 0.5))
    if family == "cantilever":
        return cantilever_case(nelx, nely, load_frac=float(rng.uniform(0.0, 1.0)),
                               volfrac=vf, angle_deg=float(rng.uniform(45, 135)))
    if family == "michell":
        return michell(nelx, nely, volfrac=vf)
    if family == "mbb":
        return mbb_case(nelx, nely, volfrac=vf)
    if family == "bridge":
        return bridge(nelx, nely, volfrac=vf)
    if family == "multiload":
        return multiload_cantilever(nelx, nely, volfrac=vf)
    return l_bracket(nelx, nely, volfrac=vf)


def generate_conditioned_dataset(nelx: int = 64, nely: int = 32,
                                 n_problems: int = 16, maxiter: int = 50,
                                 rmin: float = 1.5, seed: int = 0,
                                 snapshot_from: int = 15, snapshot_every: int = 5,
                                 verbose: bool = False):
    """Returns (designs (N, nely, nelx), conditions (N, DESCRIPTOR_DIM))."""
    rng = np.random.default_rng(seed)
    designs: list[np.ndarray] = []
    conds: list[np.ndarray] = []
    for k in range(n_problems):
        case = _sample_case(rng, nelx, nely)
        desc = case.descriptor()
        snaps: list[np.ndarray] = []

        def snap(it, xphys, c):
            if it >= snapshot_from and it % snapshot_every == 0:
                snaps.append(xphys.copy())

        x, c, _ = simp(case.problem, case.volfrac, rmin=rmin, maxiter=maxiter,
                       callback=snap, passive_solid=case.passive_solid,
                       passive_void=case.passive_void, symmetry=case.symmetry)
        batch = snaps + [x]
        designs += batch
        conds += [desc] * len(batch)
        if verbose:
            print(f"  problem {k + 1}/{n_problems} ({case.name}, "
                  f"vf={case.volfrac:.2f}): c = {c:.2f}, {len(batch)} samples")
    D = np.clip(np.stack(designs), 0.0, 1.0)
    C = np.stack(conds).astype(np.float32)
    assert C.shape[1] == DESCRIPTOR_DIM
    return D, C


def generate_dataset(nelx: int = 64, nely: int = 32, n_problems: int = 12,
                     volfrac_range: tuple[float, float] = (0.3, 0.5),
                     maxiter: int = 50, seed: int = 0,
                     verbose: bool = False) -> np.ndarray:
    """Cantilever-only dataset (unconditional VAE path)."""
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
