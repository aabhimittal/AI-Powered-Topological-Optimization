import numpy as np
import pytest

from topopt.fem import cantilever, simp, to_flat
from topopt.loads import l_bracket
from topopt.optim import Parameterization
from topopt.stress import (D_MAT, QP_EXPONENT, compliance_with_stress_limit,
                           constitutive, element_B, element_stress,
                           minimize_stress, pnorm_stress, stress_summary,
                           von_mises)


@pytest.mark.parametrize("u,strain", [
    ([0, 0, 1, 0, 1, 0, 0, 0], [1, 0, 0]),      # uniform exx
    ([0, 0, 0, 0, 0, 1, 0, 1], [0, 1, 0]),      # uniform eyy
    ([0, 0, 0, 0, 1, 0, 1, 0], [0, 0, 1]),      # pure shear
])
def test_B_matrix_recovers_uniform_strain_fields(u, strain):
    assert np.allclose(element_B() @ np.array(u, dtype=float), strain)


def test_B_matrix_annihilates_rigid_body_motion():
    B = element_B()
    trans_x = np.array([1., 0, 1, 0, 1, 0, 1, 0])
    trans_y = np.array([0, 1., 0, 1, 0, 1, 0, 1])
    rot = np.array([0, 0, 0, 1., -1, 1, -1, 0])   # small rotation about (0,0)
    for r in (trans_x, trans_y, rot):
        assert np.allclose(B @ r, 0, atol=1e-12)


def test_constitutive_matrix_is_symmetric_positive_definite():
    D = constitutive()
    assert np.allclose(D, D.T)
    assert np.linalg.eigvalsh(D).min() > 0
    assert np.allclose(D, D_MAT)


def test_pnorm_brackets_the_true_maximum():
    """P-norm must be an upper bound on the max and within n^(1/P) of it,
    or it is not a valid aggregate of the local constraints."""
    p = cantilever(16, 8)
    x = np.full((8, 16), 0.5)
    sig, _, _ = element_stress(p, x)
    g, _, _ = pnorm_stress(p, x, P=8.0)
    smax = float(sig.max())
    assert smax <= g <= smax * sig.size ** (1 / 8.0) + 1e-9


def test_higher_P_converges_towards_the_true_maximum():
    p = cantilever(16, 8)
    x = np.full((8, 16), 0.5)
    smax = float(element_stress(p, x)[0].max())
    gs = [pnorm_stress(p, x, P=P)[0] for P in (2, 4, 8, 16, 32)]
    assert all(gs[i] >= gs[i + 1] - 1e-9 for i in range(len(gs) - 1))
    assert abs(gs[-1] - smax) < abs(gs[0] - smax)


@pytest.mark.parametrize("gravity", [0.0, 0.02])
def test_stress_adjoint_matches_finite_differences(gravity):
    p = cantilever(10, 6)
    p.gravity = gravity
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, (6, 10))
    _, dg, _ = pnorm_stress(p, x)
    h = 1e-6
    for i, j in [(1, 2), (3, 7), (5, 9), (0, 0)]:
        xp, xm = x.copy(), x.copy()
        xp[i, j] += h
        xm[i, j] -= h
        fd = (pnorm_stress(p, xp)[0] - pnorm_stress(p, xm)[0]) / (2 * h)
        assert fd == pytest.approx(dg[i, j], rel=2e-3, abs=1e-8)


def test_von_mises_map_shape_and_positivity():
    p = cantilever(20, 10)
    s = von_mises(p, np.full((10, 20), 0.6))
    assert s.shape == (10, 20)
    assert s.min() >= 0 and np.isfinite(s).all()


def test_stress_concentrates_at_the_reentrant_corner():
    """The whole reason the L-bracket is the stress benchmark."""
    case = l_bracket(nelx=32, nely=32, volfrac=0.5)
    x = np.where(case.passive_void, 0.0, 1.0)
    sig = von_mises(case.problem, np.clip(x, 1e-3, 1.0))
    cy, cx = case.meta["corner"]
    near = sig[max(cy - 3, 0):cy + 3, max(cx - 3, 0):cx + 3].max()
    far = sig[-6:, :6].max()               # bottom-left, away from the notch
    assert near > 3 * far


def test_stress_summary_reports_solid_material_only():
    p = cantilever(24, 12)
    x, _, _ = simp(p, 0.4, maxiter=30)
    s = stress_summary(p, x)
    assert s["peak_stress"] <= s["peak_stress_all"]
    assert 0 < s["solid_fraction"] < 1
    assert s["pnorm_stress"] > 0


def test_minimizing_stress_beats_minimizing_compliance_on_stress():
    """The trade-off that justifies the module: accept some compliance to buy
    a materially lower peak stress."""
    case = l_bracket(nelx=32, nely=32, volfrac=0.4)
    p = case.problem
    par = Parameterization(32, 32, rmin=2.0, passive_void=case.passive_void)
    x_c, c_c, _ = simp(p, 0.4, rmin=2.0, maxiter=50,
                       passive_void=case.passive_void)
    s_c = stress_summary(p, x_c)
    x_s, _, _ = minimize_stress(p, par, 0.4, maxiter=50, x0=to_flat(x_c))
    s_s = stress_summary(p, x_s)
    assert s_s["pnorm_stress"] < 0.95 * s_c["pnorm_stress"]


def test_stress_limit_is_actually_met():
    """An augmented Lagrangian must reach the constraint, not merely penalize
    it — the difference between a limit and a suggestion."""
    case = l_bracket(nelx=32, nely=32, volfrac=0.4)
    p = case.problem
    par = Parameterization(32, 32, rmin=2.0, passive_void=case.passive_void)
    x0, c0, _ = simp(p, 0.4, rmin=2.0, maxiter=50, passive_void=case.passive_void)
    s0 = stress_summary(p, x0)
    limit = 0.85 * s0["pnorm_stress"]
    x, _, _ = compliance_with_stress_limit(p, par, 0.4, limit, maxiter=70,
                                           x0=to_flat(x0), c_ref=c0)
    assert stress_summary(p, x)["pnorm_stress"] <= limit * 1.05


def test_qp_exponent_is_below_the_simp_penalty():
    from topopt.fem import PENAL
    assert QP_EXPONENT < PENAL
