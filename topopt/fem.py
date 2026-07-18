"""Vectorized 2D SIMP finite-element core.

Ground-truth physics for the whole system: linear elasticity on a regular
grid of bilinear quad elements (unit size), plane stress. Provides
compliance analysis, adjoint sensitivities, a density filter, and a
classic Optimality-Criteria SIMP optimizer used both as a baseline and as
the dataset generator / final polisher for the learned pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

E0, EMIN, NU, PENAL = 1.0, 1e-9, 0.3, 3.0


def lk(E: float = 1.0, nu: float = NU) -> np.ndarray:
    """8x8 element stiffness matrix for a unit bilinear quad (plane stress)."""
    k = np.array([
        1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
        -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8,
    ])
    idx = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 0, 7, 6, 5, 4, 3, 2],
        [2, 7, 0, 5, 6, 3, 4, 1],
        [3, 6, 5, 0, 7, 2, 1, 4],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 4, 3, 2, 1, 0, 7, 6],
        [6, 3, 4, 1, 2, 7, 0, 5],
        [7, 2, 1, 4, 3, 6, 5, 0],
    ])
    return E / (1 - nu ** 2) * k[idx]


@dataclass
class Problem:
    """A load case: mesh size, fixed dofs, nodal force vector."""
    nelx: int
    nely: int
    fixed: np.ndarray          # fixed dof indices
    f: np.ndarray              # (ndof,) force vector
    name: str = "custom"
    edofMat: np.ndarray = field(init=False)

    def __post_init__(self):
        nelx, nely = self.nelx, self.nely
        elx, ely = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        n1 = ((nely + 1) * elx + ely).ravel()
        n2 = ((nely + 1) * (elx + 1) + ely).ravel()
        self.edofMat = np.column_stack([
            2 * n1 + 2, 2 * n1 + 3, 2 * n2 + 2, 2 * n2 + 3,
            2 * n2, 2 * n2 + 1, 2 * n1, 2 * n1 + 1,
        ])
        self.ndof = 2 * (nelx + 1) * (nely + 1)
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        self.KE = lk()
        # COO indices for fast assembly, precomputed once.
        self._iK = np.kron(self.edofMat, np.ones((8, 1), dtype=int)).ravel()
        self._jK = np.kron(self.edofMat, np.ones((1, 8), dtype=int)).ravel()

    def solve(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Compliance c, element sensitivities dc/dx, displacements u.

        x is the (physical) density field, shape (nely, nelx) or flat in
        element order el = elx*nely + ely.
        """
        xf = np.asarray(x).reshape(self.nely, self.nelx).ravel(order="F")
        E = EMIN + xf ** PENAL * (E0 - EMIN)
        sK = (self.KE.ravel()[None, :] * E[:, None]).ravel()
        K = sp.coo_matrix((sK, (self._iK, self._jK)),
                          shape=(self.ndof, self.ndof)).tocsc()
        u = np.zeros(self.ndof)
        Kff = K[self.free][:, self.free]
        u[self.free] = spla.spsolve(Kff, self.f[self.free])
        ue = u[self.edofMat]
        ce = np.einsum("ij,jk,ik->i", ue, self.KE, ue)
        c = float(E @ ce)
        dc = (-PENAL * xf ** (PENAL - 1) * (E0 - EMIN) * ce)
        return c, dc.reshape(self.nelx, self.nely).T, u


def cantilever(nelx: int, nely: int, load_frac: float = 1.0) -> Problem:
    """Left edge clamped, unit downward point load on the right edge at
    height fraction `load_frac` (1.0 = bottom-right corner)."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.arange(2 * (nely + 1))  # all dofs on x=0
    f = np.zeros(ndof)
    ely = int(round(load_frac * nely))
    node = (nely + 1) * nelx + min(ely, nely)
    f[2 * node + 1] = -1.0
    return Problem(nelx, nely, fixed, f, name=f"cantilever@{load_frac:.2f}")


def mbb(nelx: int, nely: int) -> Problem:
    """Half MBB beam: symmetry on left edge, roller at bottom-right,
    unit downward load at the top-left corner."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2),
                       [2 * ((nely + 1) * (nelx + 1) - 1) + 1])
    f = np.zeros(ndof)
    f[1] = -1.0
    return Problem(nelx, nely, fixed, f, name="mbb")


def density_filter(nelx: int, nely: int, rmin: float):
    """Sparse filter matrix H and row sums Hs (classic 88-line filter)."""
    r = int(np.ceil(rmin)) - 1
    rows, cols, vals = [], [], []
    for i in range(nelx):
        for j in range(nely):
            e1 = i * nely + j
            for i2 in range(max(i - r, 0), min(i + r + 1, nelx)):
                for j2 in range(max(j - r, 0), min(j + r + 1, nely)):
                    w = rmin - np.hypot(i - i2, j - j2)
                    if w > 0:
                        rows.append(e1)
                        cols.append(i2 * nely + j2)
                        vals.append(w)
    H = sp.coo_matrix((vals, (rows, cols)),
                      shape=(nelx * nely, nelx * nely)).tocsr()
    return H, np.asarray(H.sum(axis=1)).ravel()


def simp(problem: Problem, volfrac: float = 0.4, rmin: float = 1.5,
         maxiter: int = 60, x0: np.ndarray | None = None,
         callback=None) -> tuple[np.ndarray, float, list[float]]:
    """SIMP topology optimization with Optimality-Criteria updates.

    Returns (density (nely, nelx), final compliance, compliance history).
    `x0` warm-starts the design (used to polish decoded VAE outputs).
    """
    nelx, nely = problem.nelx, problem.nely
    H, Hs = density_filter(nelx, nely, rmin)
    x = (np.full(nely * nelx, volfrac) if x0 is None
         else np.clip(np.asarray(x0).reshape(nely, nelx).ravel(order="F"), 0.01, 1.0))
    history = []
    for it in range(maxiter):
        xphys = (H @ x) / Hs  # density filter
        c, dc, _ = problem.solve(xphys.reshape(nelx, nely).T)
        dc = dc.T.ravel()  # back to flat element order el = elx*nely + ely
        dc = (H @ (dc / Hs))  # chain rule through the filter
        dv = (H @ (np.ones_like(x) / Hs))
        history.append(c)
        # Optimality criteria with bisection on the Lagrange multiplier.
        l1, l2, move = 0.0, 1e9, 0.2
        while (l2 - l1) / (l1 + l2 + 1e-12) > 1e-3:
            lmid = 0.5 * (l1 + l2)
            xnew = np.clip(x * np.sqrt(np.maximum(-dc, 0) / (dv * lmid + 1e-12)),
                           np.maximum(x - move, 0.0), np.minimum(x + move, 1.0))
            if xnew.mean() > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        change = np.abs(xnew - x).max()
        x = xnew
        if callback is not None:
            callback(it, xphys.reshape(nelx, nely).T, c)
        if change < 0.01 and it > 10:
            break
    xphys = (H @ x) / Hs
    c, _, _ = problem.solve(xphys.reshape(nelx, nely).T)
    return xphys.reshape(nelx, nely).T, c, history
