"""Stress analysis and stress-constrained topology optimization.

Minimum compliance is a global stiffness measure and says nothing about where
a part will actually crack. A compliance-optimal L-bracket keeps a sharp
re-entrant corner with a stress singularity sitting in it; the part passes
every deflection check and fails in service. This module adds the missing
failure criterion:

  * element von Mises stress recovery from the FE displacement field,
  * qp-relaxed stress interpolation (sigma ~ rho^q with q < p) so that
    vanishing material does not produce the classic stress singularity that
    makes the feasible set degenerate and blocks the optimizer,
  * a P-norm aggregate of the thousands of local constraints into one
    differentiable measure, with exact adjoint sensitivities, and
  * optimizers that minimize peak stress, or bound it while minimizing
    compliance.
"""
from __future__ import annotations

import numpy as np

from .fem import E0, EMIN, NU, PENAL, Problem, to_flat, to_img

# von Mises quadratic form: sigma_vm^2 = s^T V s for s = (sxx, syy, txy).
V_VM = np.array([[1.0, -0.5, 0.0], [-0.5, 1.0, 0.0], [0.0, 0.0, 3.0]])

QP_EXPONENT = 0.5   # stress interpolation exponent q (< PENAL)
XMIN_STRESS = 1e-3  # density floor for stress recovery


def element_B() -> np.ndarray:
    """Strain-displacement matrix at the centre of a unit bilinear quad.

    Local node order matches `Problem.edofMat`: bottom-left, bottom-right,
    top-right, top-left (counter-clockwise, y up).
    """
    dNdx = np.array([-0.5, 0.5, 0.5, -0.5])
    dNdy = np.array([-0.5, -0.5, 0.5, 0.5])
    B = np.zeros((3, 8))
    B[0, 0::2] = dNdx
    B[1, 1::2] = dNdy
    B[2, 0::2] = dNdy
    B[2, 1::2] = dNdx
    return B


def constitutive(nu: float = NU) -> np.ndarray:
    """Plane-stress elasticity matrix for unit Young's modulus."""
    return (1.0 / (1.0 - nu ** 2)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])


B_MAT = element_B()
D_MAT = constitutive()
DB = D_MAT @ B_MAT


def element_stress(problem: Problem, x: np.ndarray, u: np.ndarray | None = None,
                   q: float = QP_EXPONENT):
    """von Mises stress per element, shape (nel,) or (nel, nload).

    Returns (sigma_vm, s_raw, xf) where s_raw is the unpenalized stress
    tensor of the solid material.
    """
    xf = problem._as_flat(x)
    if u is None:
        _, _, u = problem.solve(xf)
    U = np.asarray(u).reshape(problem.ndof, -1)
    ue = U[problem.edofMat]                       # (nel, 8, nload)
    s = np.einsum("ij,njk->nik", DB, ue)          # (nel, 3, nload)
    tau = np.sqrt(np.maximum(np.einsum("nik,ij,njk->nk", s, V_VM, s), 0.0))
    scale = np.maximum(xf, XMIN_STRESS) ** q
    return scale[:, None] * tau, s, xf


def von_mises(problem: Problem, x: np.ndarray, u=None,
              q: float = QP_EXPONENT) -> np.ndarray:
    """Peak-over-load-cases von Mises stress as a (nely, nelx) image."""
    sig, _, _ = element_stress(problem, x, u, q)
    return to_img(sig.max(axis=1), problem.nelx, problem.nely)


def pnorm_stress(problem: Problem, x: np.ndarray, P: float = 8.0,
                 q: float = QP_EXPONENT):
    """P-norm aggregate of element stress and its exact sensitivity.

    Returns (g, dg (nely, nelx), sigma (nely, nelx)). The aggregate runs over
    every element AND every load case, so one differentiable number bounds the
    whole duty cycle. g underestimates the true max by at most nel^(1/P).
    """
    lu, K, E, xf = problem.factorize(x)
    F = problem.F + problem.gravity_load(xf)[:, None]
    U = problem.solve_with(lu, K, F)
    sig, s, _ = element_stress(problem, xf, U, q)          # (nel, nload)
    xs = np.maximum(xf, XMIN_STRESS)
    smax = float(sig.max())
    if smax <= 0:
        return 0.0, np.zeros((problem.nely, problem.nelx)), \
            to_img(sig.max(axis=1), problem.nelx, problem.nely)
    r = sig / smax
    S = float((r ** P).sum())
    g = smax * S ** (1.0 / P)
    # dg/dsigma_e, written in normalized form to avoid overflow at large P.
    w = r ** (P - 1) / S ** ((P - 1) / P)                   # (nel, nload)

    # Explicit dependence through the qp interpolation: sigma = x^q * tau.
    dg = q * (w * sig).sum(axis=1) / xs

    # Implicit dependence through u, one adjoint solve per load case.
    tau = sig / xs[:, None] ** q                            # (nel, nload)
    tau_safe = np.maximum(tau, 1e-30)
    Vs = np.einsum("ij,njk->nik", V_VM, s)                  # (nel, 3, nload)
    coeff = w * xs[:, None] ** q / tau_safe                 # (nel, nload)
    rhs = np.zeros((problem.ndof, problem.nload))
    for i in range(problem.nload):
        contrib = coeff[:, i, None] * (Vs[:, :, i] @ DB)    # (nel, 8)
        np.add.at(rhs[:, i], problem.edofMat.ravel(), contrib.ravel())
    lam = problem.solve_with(lu, K, rhs)
    dEdx = PENAL * xs ** (PENAL - 1) * (E0 - EMIN)
    for i in range(problem.nload):
        le = lam[problem.edofMat, i]
        ue = U[problem.edofMat, i]
        dg -= dEdx * np.einsum("ij,jk,ik->i", le, problem.KE, ue)
        if problem.gravity:
            # Design-dependent load contributes lambda^T df/dx.
            dg += (-problem.gravity / 4.0) * le[:, 1::2].sum(axis=1)
    return (g, to_img(dg, problem.nelx, problem.nely),
            to_img(sig.max(axis=1), problem.nelx, problem.nely))


def stress_summary(problem: Problem, x: np.ndarray, thresh: float = 0.5,
                   q: float = QP_EXPONENT) -> dict:
    """Peak and P-norm stress restricted to material that actually exists.

    Reporting the raw maximum over all elements is misleading: near-void
    elements carry meaningless relaxed stress. Engineers care about the peak
    in the solid part, so that is what this reports.
    """
    sig, _, xf = element_stress(problem, x, q=q)
    peak_all = float(sig.max())
    solid = xf >= thresh
    peak_solid = float(sig[solid].max()) if solid.any() else 0.0
    g, _, _ = pnorm_stress(problem, x, q=q)
    return {"peak_stress": peak_solid, "peak_stress_all": peak_all,
            "pnorm_stress": float(g), "solid_fraction": float(solid.mean())}


# ----------------------------------------------------------- optimization

def stress_objective(problem: Problem, P: float = 8.0, q: float = QP_EXPONENT,
                     p_start: float | None = None, ramp_iters: int = 30):
    """Objective returning (P-norm stress, gradient) on the physical field.

    P-continuation: a low P is a smooth, near-global average that gives every
    element a useful gradient; a high P tracks the true maximum but is nearly
    flat away from the hot spot. Ramping from `p_start` to `P` gets both.
    """
    p0 = P if p_start is None else p_start

    def obj(xphys, it=0):
        frac = 1.0 if ramp_iters <= 0 else min(1.0, it / ramp_iters)
        Pi = p0 + (P - p0) * frac
        g, dg_img, _ = pnorm_stress(problem, xphys, P=Pi, q=q)
        return float(g), to_flat(dg_img)
    return obj


def minimize_stress(problem: Problem, param, volfrac: float, P: float = 8.0,
                    maxiter: int = 80, x0=None, **kw):
    """Minimize peak (P-norm) stress at a fixed volume budget.

    Uses mirror descent: the stress aggregate is emphatically not monotone in
    density, so an OC update is not applicable.
    """
    from .optim import mirror_descent
    kw.setdefault("step", 0.25)
    return mirror_descent(stress_objective(problem, P=P, p_start=4.0),
                          param, volfrac, maxiter=maxiter, x0=x0, **kw)


def compliance_with_stress_limit(problem: Problem, param, volfrac: float,
                                 sigma_limit: float, P: float = 8.0,
                                 maxiter: int = 100, x0=None,
                                 mu: float = 5.0, c_ref: float | None = None,
                                 **kw):
    """Minimize compliance subject to a P-norm stress limit.

    This is the formulation an engineer actually signs off: stiffness is the
    objective, the allowable stress is a hard requirement, and the volume is
    the budget. Returns (design, history, stress_history).
    """
    from .optim import AugmentedLagrangian, mirror_descent
    kw.setdefault("step", 0.25)
    al = AugmentedLagrangian(mu=mu)
    if c_ref is None:
        c_ref, _, _ = problem.solve(np.full((problem.nely, problem.nelx),
                                            volfrac))
    c_ref = float(c_ref) or 1.0
    stress_hist: list[float] = []
    state = {"h": 0.0}

    def obj(xphys, it=0):
        c, dc_img, _ = problem.solve(xphys)
        g, dg_img, _ = pnorm_stress(problem, xphys, P=P)
        h = g / sigma_limit - 1.0
        state["h"] = h
        pen, dpen_dh = al.penalty(h)
        J = c / c_ref + pen
        dJ = to_flat(dc_img) / c_ref + dpen_dh * to_flat(dg_img) / sigma_limit
        return float(J), dJ

    def on_iter(it, _x):
        stress_hist.append(state["h"] * sigma_limit + sigma_limit)
        return al.update(it, state["h"])

    x, hist, _ = mirror_descent(obj, param, volfrac, maxiter=maxiter, x0=x0,
                                on_iter=on_iter, **kw)
    return x, hist, stress_hist
