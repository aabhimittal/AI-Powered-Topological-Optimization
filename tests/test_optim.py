import numpy as np
import pytest

from topopt.fem import cantilever, simp, to_flat, to_img
from topopt.manufacturing import HeavisideProjection, RobustProjection
from topopt.optim import (AugmentedLagrangian, Parameterization,
                          compliance_objective, mirror_descent)


def test_parameterization_chain_rule_matches_finite_differences():
    """The filter -> projection -> passive chain is differentiated by hand;
    a sign or transpose slip here corrupts every optimizer silently."""
    par = Parameterization(10, 6, rmin=2.0,
                           projection=HeavisideProjection(beta0=4.0,
                                                          double_every=1000))
    rng = np.random.default_rng(0)
    x = rng.uniform(0.2, 0.8, par.nel)
    w = rng.standard_normal(par.nel)          # arbitrary linear objective

    def J(v):
        return float(w @ par.fields(v, 0)[0][0])

    xphys, dproj = par.fields(x, 0)[0]
    grad = par.chain(w, dproj)
    h = 1e-6
    for k in (0, 7, 23, 41):
        e = np.zeros(par.nel)
        e[k] = h
        fd = (J(x + e) - J(x - e)) / (2 * h)
        assert fd == pytest.approx(grad[k], rel=1e-4, abs=1e-9)


def test_parameterization_respects_passive_regions_and_symmetry():
    solid = np.zeros((8, 16), dtype=bool)
    solid[0:2, 0:2] = True
    solid[-2:, 0:2] = True                # mirrored, so it agrees with "y"
    void = np.zeros((8, 16), dtype=bool)
    void[3:5, 8:10] = True                # straddles the symmetry plane
    par = Parameterization(16, 8, rmin=1.5, passive_solid=solid,
                           passive_void=void, symmetry="y")
    img = to_img(par.nominal(par.constrain(np.full(par.nel, 0.5)), 0), 16, 8)
    assert img[void].max() == 0.0
    assert img[solid].min() == 1.0
    sym = to_img(par.constrain(np.random.default_rng(0).uniform(0, 1, par.nel)),
                 16, 8)
    assert np.abs(sym - sym[::-1, :]).max() < 1e-12


def test_asymmetric_keep_out_zone_overrides_symmetry():
    """Documented precedence: a clearance envelope is a hard requirement,
    symmetry is a preference. Conflicting specs resolve in favour of the
    manufacturable one rather than silently producing an unbuildable part."""
    void = np.zeros((8, 16), dtype=bool)
    void[0:2, 4:6] = True                 # top only — cannot be y-symmetric
    par = Parameterization(16, 8, rmin=1.5, passive_void=void, symmetry="y")
    img = to_img(par.constrain(np.full(par.nel, 0.5)), 16, 8)
    assert img[void].max() == 0.0                       # keep-out honoured
    assert np.abs(img - img[::-1, :]).max() > 0.1       # symmetry yielded


def test_overlapping_passive_regions_are_rejected():
    m = np.ones((8, 16), dtype=bool)
    with pytest.raises(ValueError, match="overlap"):
        Parameterization(16, 8, passive_solid=m, passive_void=m)


def test_mirror_descent_reduces_compliance_and_meets_the_budget():
    p = cantilever(40, 20)
    par = Parameterization(40, 20, rmin=1.5)
    x, hist, _ = mirror_descent(compliance_objective(p), par, 0.4, maxiter=70)
    c, _, _ = p.solve(x)
    assert c < 0.25 * hist[0]
    assert x.mean() == pytest.approx(0.4, abs=0.02)
    assert x.min() >= 0.0 and x.max() <= 1.0


def test_mirror_descent_lands_close_to_optimality_criteria():
    """Independent optimizer, same problem: a large disagreement would mean
    one of the two gradients is wrong."""
    p = cantilever(40, 20)
    par = Parameterization(40, 20, rmin=1.5)
    x_m, _, _ = mirror_descent(compliance_objective(p), par, 0.4, maxiter=90)
    c_m, _, _ = p.solve(x_m)
    _, c_oc, _ = simp(p, 0.4, rmin=1.5, maxiter=90)
    assert c_m < 1.15 * c_oc


def test_backtracking_rescues_a_wildly_oversized_step():
    """A fixed step tuned for one objective oscillates on another; the
    accepted iterate must still improve."""
    p = cantilever(32, 16)
    par = Parameterization(32, 16, rmin=1.5)
    x, hist, _ = mirror_descent(compliance_objective(p), par, 0.4,
                                maxiter=60, step=20.0)
    c, _, _ = p.solve(x)
    assert c < 0.3 * hist[0]
    assert c <= min(hist) * 1.02        # returns the best iterate, not the last


def test_mirror_descent_handles_the_robust_three_field_formulation():
    """Regression: beta continuation moves the objective, and without
    re-baselining the backtracking line search reads every doubling as a bad
    step, shrinks to the step floor, and converges to whatever erosion left."""
    p = cantilever(32, 16)
    par = Parameterization(32, 16, rmin=2.5,
                           projection=RobustProjection(delta_eta=0.15,
                                                       double_every=10))
    x, hist, _ = mirror_descent(compliance_objective(p), par, 0.4, maxiter=50)
    c, _, _ = p.solve(x)
    assert hist[-1] < 0.5 * hist[0]        # the worst-field objective improves
    assert np.isfinite(c) and c < 0.25 * hist[0]
    assert x.mean() == pytest.approx(0.4, abs=0.06)


def test_beta_continuation_does_not_freeze_the_step_size():
    """The same regression, isolated: a projected run must reach a compliance
    comparable to the unprojected one rather than stalling an order of
    magnitude away."""
    p = cantilever(32, 16)
    plain = Parameterization(32, 16, rmin=2.5)
    proj = Parameterization(32, 16, rmin=2.5,
                            projection=HeavisideProjection(double_every=10))
    x_p, _, _ = mirror_descent(compliance_objective(p), plain, 0.4, maxiter=50)
    x_h, _, _ = mirror_descent(compliance_objective(p), proj, 0.4, maxiter=50)
    c_p, _, _ = p.solve(x_p)
    c_h, _, _ = p.solve(x_h)
    assert c_h < 1.5 * c_p


def test_augmented_lagrangian_penalty_is_inactive_when_satisfied():
    al = AugmentedLagrangian(mu=5.0)
    val, grad = al.penalty(-1.0)          # constraint comfortably satisfied
    assert grad == 0.0
    val2, grad2 = al.penalty(+0.5)        # violated
    assert grad2 > 0 and val2 > val


def test_augmented_lagrangian_multiplier_rises_under_violation():
    al = AugmentedLagrangian(mu=5.0, update_every=2)
    lam0 = al.lam
    changed = [al.update(it, 0.3) for it in range(7)]
    assert any(changed)
    assert al.lam > lam0
    assert al.mu > 5.0                    # penalty tightens too


def test_augmented_lagrangian_multiplier_decays_when_slack():
    al = AugmentedLagrangian(mu=5.0, update_every=1)
    for it in range(1, 5):
        al.update(it, 0.5)
    high = al.lam
    for it in range(5, 20):
        al.update(it, -1.0)
    assert al.lam < high
    assert al.lam >= 0.0                  # multipliers stay non-negative
