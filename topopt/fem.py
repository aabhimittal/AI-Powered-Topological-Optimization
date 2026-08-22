"""Vectorized 2D SIMP finite-element core.

Ground-truth physics for the whole system: linear elasticity on a regular
grid of bilinear quad elements (unit size), plane stress.  Supports

  * multiple simultaneous load cases (weighted or worst-case aggregation),
  * design-dependent self-weight loading,
  * passive solid / void regions and symmetry constraints,
  * Heaviside projection for minimum-length-scale control,

plus adjoint sensitivities and a classic Optimality-Criteria SIMP loop used
both as a baseline and as the dataset generator / final polisher for the
learned pipeline.

Index conventions (fixed throughout the package)
  image arrays  : shape (nely, nelx), row 0 is the TOP of the domain
  flat elements : el = elx * nely + ely   (column-major / x-major)
  nodes         : n  = (nely + 1) * elx + ely, dofs 2n (x) and 2n+1 (y)
Use `to_flat` / `to_img` rather than reshaping by hand.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

E0, EMIN, NU, PENAL = 1.0, 1e-9, 0.3, 3.0


class SingularStructureError(RuntimeError):
    """The stiffness system could not be solved to the required accuracy.

    Raised for under-constrained boundary conditions (rigid-body modes left
    free), fully void load paths, or non-finite densities — all of which
    silently produce garbage displacements if left unchecked.
    """


def to_flat(img: np.ndarray) -> np.ndarray:
    """(nely, nelx) image -> flat element vector."""
    return np.asarray(img).T.ravel()


def to_img(flat: np.ndarray, nelx: int, nely: int) -> np.ndarray:
    """Flat element vector -> (nely, nelx) image."""
    return np.asarray(flat).reshape(nelx, nely).T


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
    """A structural problem: mesh, supports, and one or more load cases.

    f          : (ndof,) or (ndof, nload) nodal force vector(s)
    weights    : per-case weights for `aggregate="weighted"` (default equal)
    aggregate  : "weighted" (mean compliance) or "ks" (smooth worst case).
                 Worst-case aggregation is what makes a design robust rather
                 than merely good on average — a structure tuned for the mean
                 of two loads can be catastrophically soft under one of them.
    gravity    : self-weight per unit density per element, applied downward to
                 every load case. Mass is interpolated LINEARLY (not through
                 the SIMP penalty) so void regions carry no parasitic weight.
    """
    nelx: int
    nely: int
    fixed: np.ndarray
    f: np.ndarray
    name: str = "custom"
    weights: np.ndarray | None = None
    aggregate: str = "weighted"
    gravity: float = 0.0
    ks_rho: float = 20.0
    edofMat: np.ndarray = field(init=False)

    def __post_init__(self):
        nelx, nely = self.nelx, self.nely
        if nelx < 1 or nely < 1:
            raise ValueError(f"mesh must be at least 1x1, got {nelx}x{nely}")
        elx, ely = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        n1 = ((nely + 1) * elx + ely).ravel()
        n2 = ((nely + 1) * (elx + 1) + ely).ravel()
        # Local node order is CCW: bottom-left, bottom-right, top-right, top-left.
        self.edofMat = np.column_stack([
            2 * n1 + 2, 2 * n1 + 3, 2 * n2 + 2, 2 * n2 + 3,
            2 * n2, 2 * n2 + 1, 2 * n1, 2 * n1 + 1,
        ])
        self.nel = nelx * nely
        self.ndof = 2 * (nelx + 1) * (nely + 1)
        self.fixed = np.unique(np.asarray(self.fixed, dtype=int))
        if self.fixed.size and (self.fixed.min() < 0 or self.fixed.max() >= self.ndof):
            raise ValueError("fixed dof index out of range")
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        self.KE = lk()
        self.F = np.asarray(self.f, dtype=float).reshape(self.ndof, -1)
        self.nload = self.F.shape[1]
        if self.weights is None:
            self.weights = np.full(self.nload, 1.0 / self.nload)
        self.weights = np.asarray(self.weights, dtype=float).reshape(-1)
        if self.weights.size != self.nload:
            raise ValueError("weights length must match the number of load cases")
        if self.aggregate not in ("weighted", "ks"):
            raise ValueError(f"unknown aggregate {self.aggregate!r}")
        self._iK = np.kron(self.edofMat, np.ones((8, 1), dtype=int)).ravel()
        self._jK = np.kron(self.edofMat, np.ones((1, 8), dtype=int)).ravel()

    # ---------------------------------------------------------------- solve

    def stiffness(self, xf: np.ndarray) -> tuple[sp.csc_matrix, np.ndarray]:
        """Assemble K for a flat density vector; also return element moduli."""
        E = EMIN + xf ** PENAL * (E0 - EMIN)
        sK = (self.KE.ravel()[None, :] * E[:, None]).ravel()
        K = sp.coo_matrix((sK, (self._iK, self._jK)),
                          shape=(self.ndof, self.ndof)).tocsc()
        return K, E

    def gravity_load(self, xf: np.ndarray) -> np.ndarray:
        """Self-weight force vector for a flat density field."""
        if not self.gravity:
            return np.zeros(self.ndof)
        fg = np.zeros(self.ndof)
        share = -self.gravity * xf / 4.0
        np.add.at(fg, self.edofMat[:, 1::2].ravel(), np.repeat(share, 4))
        return fg

    def factorize(self, x: np.ndarray):
        """LU-factorize K(x) once; reused by compliance, adjoints and stress."""
        xf = self._as_flat(x)
        K, E = self.stiffness(xf)
        Kff = K[self.free][:, self.free].tocsc()
        if Kff.shape[0] == 0:
            raise SingularStructureError(
                f"'{self.name}' has no free degrees of freedom")
        try:
            lu = spla.splu(Kff)
        except (RuntimeError, ValueError) as exc:
            raise SingularStructureError(
                f"stiffness factorization failed for '{self.name}': {exc}. "
                "Check that the supports remove all rigid-body modes."
            ) from exc
        # Rank check on the LU factor. A rigid-body mode left free makes Kff
        # singular, but SuperLU still returns a factorization and then a
        # finite, enormous, entirely fictional displacement field — the
        # residual test alone does not catch it, because that garbage does
        # satisfy the singular system.
        # Threshold calibration (see tests/test_edge_cases.py): legitimate
        # extremes -- all-void, near-binary, a full void column -- bottom out
        # around 1e-10, while a free rigid-body mode gives ~1e-16. 1e-14 sits
        # four orders from either side.
        d = np.abs(lu.U.diagonal())
        dmax = d.max() if d.size else 0.0
        if dmax == 0 or d.min() / dmax < 1e-14:
            raise SingularStructureError(
                f"'{self.name}' is rank deficient (min/max |diag U| = "
                f"{(d.min() / dmax) if dmax else 0:.2e}): the supports leave a "
                "rigid-body mode free, or a load path is entirely void.")
        return lu, K, E, xf

    def solve_with(self, lu, K, F: np.ndarray) -> np.ndarray:
        """Solve K u = F on the free dofs, verifying the residual."""
        F2 = np.asarray(F, dtype=float).reshape(self.ndof, -1)
        u = np.zeros_like(F2)
        Ff = F2[self.free]
        u[self.free] = lu.solve(Ff)
        if not np.all(np.isfinite(u)):
            raise SingularStructureError(
                f"non-finite displacements for '{self.name}': the structure is "
                "under-constrained or the load path is fully void.")
        scale = np.abs(Ff).max()
        if scale > 0:
            resid = np.abs(K[self.free][:, self.free] @ u[self.free] - Ff).max()
            if resid / scale > 1e-6:
                raise SingularStructureError(
                    f"stiffness system for '{self.name}' is singular to working "
                    f"precision (relative residual {resid / scale:.2e}); supports "
                    "likely leave a rigid-body mode free.")
        return u

    def _as_flat(self, x) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        xf = arr.ravel() if arr.ndim == 1 else to_flat(arr)
        if xf.size != self.nel:
            raise ValueError(f"density has {xf.size} entries, expected {self.nel}")
        if not np.all(np.isfinite(xf)):
            raise ValueError("density field contains NaN or inf")
        if xf.min() < -1e-12 or xf.max() > 1 + 1e-12:
            raise ValueError(f"density outside [0, 1]: "
                             f"[{xf.min():.3g}, {xf.max():.3g}]")
        return np.clip(xf, 0.0, 1.0)

    def solve_cases(self, x: np.ndarray):
        """Per-load-case compliances and sensitivities.

        Returns (c (nload,), dc (nload, nel), u (ndof, nload)).
        """
        lu, K, E, xf = self.factorize(x)
        F = self.F + self.gravity_load(xf)[:, None]
        u = self.solve_with(lu, K, F)
        dEdx = PENAL * np.maximum(xf, 1e-9) ** (PENAL - 1) * (E0 - EMIN)
        c = np.empty(self.nload)
        dc = np.empty((self.nload, self.nel))
        for i in range(self.nload):
            ue = u[self.edofMat, i]
            ce = np.einsum("ij,jk,ik->i", ue, self.KE, ue)
            c[i] = float(E @ ce)
            dc[i] = -dEdx * ce
            if self.gravity:
                # Design-dependent load: dc/dx = 2 (df/dx)^T u - u^T (dK/dx) u.
                uy = u[self.edofMat[:, 1::2], i].sum(axis=1)
                dc[i] += 2.0 * (-self.gravity / 4.0) * uy
        return c, dc, u

    def solve(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Aggregated compliance, element sensitivities (nely, nelx), and u."""
        c, dc, u = self.solve_cases(x)
        if self.nload == 1:
            cw, dcw = float(c[0]), dc[0]
        elif self.aggregate == "weighted":
            cw, dcw = float(self.weights @ c), self.weights @ dc
        else:  # Kreisselmeier-Steinhauser smooth maximum
            m = c.max()
            w = np.exp(self.ks_rho * (c - m))
            w /= w.sum()
            cw = float(m + np.log(np.exp(self.ks_rho * (c - m)).sum())
                       / self.ks_rho)
            dcw = w @ dc
        return cw, to_img(dcw, self.nelx, self.nely), (u[:, 0] if self.nload == 1 else u)

    def case_compliances(self, x: np.ndarray) -> np.ndarray:
        return self.solve_cases(x)[0]


# ------------------------------------------------------------------ filters

def density_filter(nelx: int, nely: int, rmin: float):
    """Sparse filter matrix H and row sums Hs (classic 88-line filter).

    rmin < 1 disables filtering (identity), which is the honest behaviour:
    a radius below one element cannot couple neighbours.
    """
    if rmin is None or rmin < 1:
        H = sp.identity(nelx * nely, format="csr")
        return H, np.ones(nelx * nely)
    r = int(np.ceil(rmin)) - 1
    i, j = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
    rows, cols, vals = [], [], []
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            w = rmin - np.hypot(di, dj)
            if w <= 0:
                continue
            i2, j2 = i + di, j + dj
            ok = (i2 >= 0) & (i2 < nelx) & (j2 >= 0) & (j2 < nely)
            rows.append((i * nely + j)[ok])
            cols.append((i2 * nely + j2)[ok])
            vals.append(np.full(ok.sum(), w))
    H = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nelx * nely, nelx * nely)).tocsr()
    return H, np.asarray(H.sum(axis=1)).ravel()


# ---------------------------------------------------------------- optimizer

def _oc_update(x, dc, dv, volfrac, move, lower, upper, vol_fn=None):
    """Optimality-criteria step with bisection on the Lagrange multiplier.

    `np.maximum(-dc, 0)` handles non-monotone objectives (self-weight can make
    adding material *increase* compliance): those elements simply shrink by the
    move limit instead of producing a complex-valued update.

    `vol_fn` measures the volume that the constraint actually governs. Without
    a projection that is just the mean design variable, but under Heaviside
    projection the design variables and the manufactured volume differ by a
    lot, and constraining the wrong one silently ships an over-weight part.
    """
    measure = vol_fn if vol_fn is not None else (lambda v: float(v.mean()))
    l1, l2 = 0.0, 1e9
    xnew = x
    while (l2 - l1) / (l1 + l2 + 1e-12) > 1e-4:
        lmid = 0.5 * (l1 + l2)
        xnew = np.clip(x * np.sqrt(np.maximum(-dc, 0) / (dv * lmid + 1e-12)),
                       np.maximum(x - move, lower), np.minimum(x + move, upper))
        if measure(xnew) > volfrac:
            l1 = lmid
        else:
            l2 = lmid
    return xnew


def simp(problem: Problem, volfrac: float = 0.4, rmin: float = 1.5,
         maxiter: int = 60, x0: np.ndarray | None = None, callback=None,
         projection=None, passive_solid: np.ndarray | None = None,
         passive_void: np.ndarray | None = None, symmetry: str | None = None,
         move: float = 0.2, tol: float = 0.01,
         ) -> tuple[np.ndarray, float, list[float]]:
    """SIMP topology optimization with Optimality-Criteria updates.

    projection    : Heaviside/robust projection (see topopt.manufacturing) that
                    maps the filtered field to the physical field and supplies
                    its derivative — this is what enforces a minimum length
                    scale instead of merely blurring the design.
    passive_solid : (nely, nelx) bool mask forced to rho = 1 (bosses, bearing
                    pads, weld flanges).
    passive_void  : (nely, nelx) bool mask forced to rho = 0 (bolt holes,
                    cable runs, clearance envelopes).
    symmetry      : "x", "y" or "xy" — mirror the design each iteration.

    Returns (density (nely, nelx), final compliance, compliance history).
    """
    nelx, nely = problem.nelx, problem.nely
    if not 0 < volfrac <= 1:
        raise ValueError(f"volfrac must be in (0, 1], got {volfrac}")
    H, Hs = density_filter(nelx, nely, rmin)
    solid = to_flat(passive_solid).astype(bool) if passive_solid is not None \
        else np.zeros(problem.nel, dtype=bool)
    void = to_flat(passive_void).astype(bool) if passive_void is not None \
        else np.zeros(problem.nel, dtype=bool)
    if np.any(solid & void):
        raise ValueError("passive_solid and passive_void overlap")
    lower = np.where(solid, 1.0, 0.0)
    upper = np.where(void, 0.0, 1.0)
    if volfrac < solid.mean():
        raise ValueError(f"volfrac {volfrac} is below the passive solid "
                         f"fraction {solid.mean():.3f}")

    def constrain(v):
        v = _symmetrize(v, nelx, nely, symmetry)
        return np.clip(v, lower, upper)

    x = (np.full(problem.nel, volfrac) if x0 is None
         else np.clip(problem._as_flat(x0), 0.0, 1.0))
    x = constrain(x)
    history: list[float] = []
    for it in range(maxiter):
        xtilde = (H @ x) / Hs
        if projection is None:
            fields = [(xtilde, np.ones_like(xtilde), 1.0)]
        else:
            fields = projection.fields(xtilde, it)
        # Worst field drives the objective (robust formulation); the volume
        # constraint is applied to the field the projection nominates.
        cs, dcs = [], []
        for xphys, dproj, _w in fields:
            # Keep-out zones bind on the PHYSICAL field, not just the design
            # variables: a filtered bolt hole that is 20% full is still a
            # violated clearance envelope.
            c, dc_img, _ = problem.solve(np.clip(xphys, lower, upper))
            cs.append(c)
            dcs.append(to_flat(dc_img) * dproj)
        k = int(np.argmax(cs))
        c, dc = cs[k], dcs[k]
        # The volume gradient must differentiate the field the constraint is
        # written on, which is not always the field that drives the objective.
        ci = getattr(projection, "constraint_index", 0) if projection else 0
        dv = np.ones(problem.nel) * (fields[ci][1] if projection else 1.0)
        dc = H @ (dc / Hs)
        dv = H @ (dv / Hs)
        history.append(c)
        target = volfrac
        if projection is not None:
            target = projection.volume_target(volfrac, fields, x)
        # The OC bisection already honours `lower`/`upper`, so passive solid
        # material is counted against the same global budget.
        if projection is None:
            vol_fn = None
        else:
            def vol_fn(v, _it=it):
                field = projection.constraint_field((H @ constrain(v)) / Hs, _it)
                return float(np.clip(field, lower, upper).mean())
        xnew = constrain(_oc_update(x, dc, dv, target, move, lower, upper, vol_fn))
        change = np.abs(xnew - x).max()
        x = xnew
        if callback is not None:
            callback(it, to_img(np.clip(_physical(x, H, Hs, projection, it),
                                        0, 1), nelx, nely), c)
        if change < tol and it > 10:
            break
    xphys = np.clip(_physical(x, H, Hs, projection, maxiter), 0.0, 1.0)
    xphys = np.clip(constrain(xphys), 0.0, 1.0)
    if projection is not None and xphys.mean() > volfrac + 1e-3:
        # The robust volume target is adapted heuristically and can fail to
        # converge on hard cases. Rather than shipping an over-weight part,
        # take the level set of the filtered field that meets the budget
        # exactly -- a threshold shift, so the topology is unchanged.
        xphys = _threshold_to_volume(x, H, Hs, projection, maxiter, volfrac,
                                     lower, upper, constrain)
    c, _, _ = problem.solve(xphys)
    return to_img(xphys, nelx, nely), c, history


def _threshold_to_volume(x, H, Hs, projection, it, volfrac, lower, upper,
                         constrain):
    """Bisect a shift of the filtered field so the projected volume is exact."""
    xt = (H @ x) / Hs

    def field(shift):
        v = projection.nominal(np.clip(xt + shift, 0.0, 1.0), it)
        return np.clip(constrain(v), lower, upper)

    lo, hi = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if field(mid).mean() > volfrac:
            hi = mid
        else:
            lo = mid
    return field(0.5 * (lo + hi))


def _physical(x, H, Hs, projection, it):
    xtilde = (H @ x) / Hs
    if projection is None:
        return xtilde
    return projection.nominal(xtilde, it)


def _symmetrize(xf: np.ndarray, nelx: int, nely: int, mode: str | None):
    if not mode:
        return xf
    img = to_img(xf, nelx, nely)
    if "x" in mode:               # mirror left-right
        img = 0.5 * (img + img[:, ::-1])
    if "y" in mode:               # mirror top-bottom
        img = 0.5 * (img + img[::-1, :])
    return to_flat(img)


# -------------------------------------------------------------- benchmarks

def cantilever(nelx: int, nely: int, load_frac: float = 1.0) -> Problem:
    """Left edge clamped, unit downward point load on the right edge at
    height fraction `load_frac` (1.0 = bottom-right corner)."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.arange(2 * (nely + 1))
    f = np.zeros(ndof)
    ely = int(round(load_frac * nely))
    node = (nely + 1) * nelx + min(ely, nely)
    f[2 * node + 1] = -1.0
    return Problem(nelx, nely, fixed, f, name=f"cantilever@{load_frac:.2f}")


def mbb(nelx: int, nely: int) -> Problem:
    """Half MBB beam: symmetry on the left edge, roller at bottom-right,
    unit downward load at the top-left corner."""
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2),
                       [2 * ((nely + 1) * (nelx + 1) - 1) + 1])
    f = np.zeros(ndof)
    f[1] = -1.0
    return Problem(nelx, nely, fixed, f, name="mbb")
