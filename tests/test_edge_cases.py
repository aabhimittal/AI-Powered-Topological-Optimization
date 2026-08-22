"""Industrial edge cases: the inputs that break a naive implementation.

Every test here corresponds to something that actually happens in production
use — a mis-specified support, a keep-out zone that swallows the load, a mesh
so coarse or so skewed that the discretization stops meaning anything, a
volume budget at the extremes, or a design-dependent load that inverts the
sign of the sensitivities.
"""
import numpy as np
import pytest

from topopt.fem import (Problem, SingularStructureError, cantilever,
                        density_filter, simp, to_flat)
from topopt.loads import cantilever_case, multiload_cantilever
from topopt.manufacturing import HeavisideProjection
from topopt.stress import XMIN_STRESS, element_stress, pnorm_stress
from topopt.validate import checkerboard_metric, components, mesh_convergence


# ------------------------------------------------- malformed specifications

def test_rigid_body_mode_is_detected_not_silently_solved():
    """SuperLU factorizes a singular K happily and returns huge finite
    garbage; only a rank check catches it."""
    f = np.zeros(2 * 9 * 5)
    f[-1] = -1.0
    for fixed in ([0], [0, 1], [0, 1, 3]):   # last one still free to rotate
        with pytest.raises(SingularStructureError, match="rank deficient|no free"):
            Problem(8, 4, np.array(fixed), f, name="under").solve(np.ones((4, 8)))


def test_minimally_but_properly_constrained_problem_solves():
    f = np.zeros(2 * 9 * 5)
    f[-1] = -1.0
    c, _, _ = Problem(8, 4, np.array([0, 1, 2]), f).solve(np.ones((4, 8)))
    assert np.isfinite(c) and c > 0


def test_rank_threshold_has_margin_on_both_sides():
    """The 1e-14 cut must not fire on legitimate high-contrast designs."""
    import scipy.sparse.linalg as spla
    p = cantilever(48, 24)

    def ratio(x):
        K, _ = p.stiffness(p._as_flat(x))
        d = np.abs(spla.splu(K[p.free][:, p.free].tocsc()).U.diagonal())
        return d.min() / d.max()

    binary, _, _ = simp(p, 0.4, maxiter=30)
    void_column = np.ones((24, 48))
    void_column[:, 20:24] = 0.0
    for x in (np.zeros((24, 48)), (binary > 0.5).astype(float), void_column):
        assert ratio(x) > 1e-12          # comfortably above the 1e-14 cut


@pytest.mark.parametrize("bad,msg", [
    (np.full((4, 8), np.nan), "NaN or inf"),
    (np.full((4, 8), np.inf), "NaN or inf"),
    (np.full((4, 8), 1.5), "outside"),
    (np.full((4, 8), -0.5), "outside"),
    (np.ones((3, 3)), "expected"),
])
def test_invalid_density_fields_are_rejected(bad, msg):
    with pytest.raises(ValueError, match=msg):
        cantilever(8, 4).solve(bad)


def test_degenerate_mesh_and_weights_are_rejected():
    with pytest.raises(ValueError, match="at least 1x1"):
        Problem(0, 4, np.array([0]), np.zeros(10))
    with pytest.raises(ValueError, match="out of range"):
        cantilever_case(8, 4).problem  # sanity: valid case builds
        Problem(8, 4, np.array([10_000]), np.zeros(2 * 9 * 5))
    with pytest.raises(ValueError, match="weights length"):
        Problem(8, 4, np.arange(10), np.zeros((2 * 9 * 5, 2)),
                weights=np.array([1.0]))
    with pytest.raises(ValueError, match="unknown aggregate"):
        Problem(8, 4, np.arange(10), np.zeros(2 * 9 * 5), aggregate="median")


def test_volfrac_and_passive_conflicts_are_rejected():
    p = cantilever(16, 8)
    with pytest.raises(ValueError, match="volfrac"):
        simp(p, volfrac=0.0)
    solid = np.zeros((8, 16), dtype=bool)
    solid[:, :12] = True                    # 75% of the domain forced solid
    with pytest.raises(ValueError, match="below the passive solid"):
        simp(p, volfrac=0.3, passive_solid=solid)
    overlap = np.ones((8, 16), dtype=bool)
    with pytest.raises(ValueError, match="overlap"):
        simp(p, volfrac=0.5, passive_solid=overlap, passive_void=overlap)


# ------------------------------------------------------- degenerate geometry

@pytest.mark.parametrize("nelx,nely", [(20, 1), (1, 20), (120, 2), (2, 60)])
def test_sliver_and_extreme_aspect_ratio_meshes(nelx, nely):
    """One-element-thick and 60:1 domains still produce a valid design."""
    p = cantilever(nelx, nely)
    x, c, hist = simp(p, 0.5, rmin=1.5, maxiter=20)
    assert np.isfinite(c) and c > 0
    assert x.shape == (nely, nelx)
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert x.mean() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("vf", [0.02, 0.05, 0.95, 0.99])
def test_extreme_volume_fractions(vf):
    """Nearly-empty and nearly-full budgets must stay feasible and finite."""
    x, c, _ = simp(cantilever(24, 12), volfrac=vf, maxiter=25)
    assert np.isfinite(c) and c > 0
    assert x.mean() == pytest.approx(vf, abs=0.02)


def test_filter_radius_below_one_element_is_the_identity():
    """A radius under one element cannot couple neighbours; say so rather
    than silently building a degenerate stencil."""
    H, Hs = density_filter(6, 4, rmin=0.5)
    x = np.random.default_rng(0).uniform(0, 1, 24)
    assert np.allclose((H @ x) / Hs, x)


def test_unfiltered_optimization_checkerboards_and_filtering_stops_it():
    """Checkerboards are the classic artificial-stiffness artefact of the
    bilinear element — the regression that proves the filter is doing work."""
    p = cantilever(40, 20)
    raw, _, _ = simp(p, 0.4, rmin=0.5, maxiter=60)
    filt, _, _ = simp(p, 0.4, rmin=2.0, maxiter=60)
    assert checkerboard_metric(raw) > 0.01
    assert checkerboard_metric(filt) < 1e-6


# --------------------------------------------------------- design-dependent

def test_self_weight_makes_sensitivities_change_sign():
    """With gravity, adding material can INCREASE compliance. An OC update
    that assumes monotonicity produces complex numbers here."""
    p = Problem(30, 15, np.arange(2 * 16), np.zeros(2 * 31 * 16), gravity=0.05)
    _, dc, _ = p.solve_cases(np.full((15, 30), 0.4))
    assert (dc > 0).any() and (dc < 0).any()


def test_self_weight_only_structure_still_optimizes():
    """No external load at all — the structure must carry itself."""
    p = Problem(30, 15, np.arange(2 * 16), np.zeros(2 * 31 * 16), gravity=0.05,
                name="gravity-only")
    x, c, hist = simp(p, 0.4, maxiter=40)
    assert c < 0.1 * hist[0]
    assert np.isfinite(c) and c > 0


def test_gravity_load_scales_with_material_and_sums_correctly():
    p = cantilever(10, 5)
    p.gravity = 0.1
    full = p.gravity_load(np.ones(50))
    half = p.gravity_load(np.full(50, 0.5))
    assert full.sum() == pytest.approx(-0.1 * 50)
    assert half.sum() == pytest.approx(0.5 * full.sum())


# ------------------------------------------------------------- multi-load

def test_single_load_design_collapses_under_load_reversal():
    """The headline reason worst-case aggregation exists: a design tuned for
    one load can be a mechanism under another."""
    mc = multiload_cantilever(40, 20, volfrac=0.4, aggregate="ks")
    single = Problem(40, 20, np.arange(2 * 21), mc.problem.F[:, 0])
    x_single, _, _ = simp(single, 0.4, maxiter=60)
    x_robust, _, _ = simp(mc.problem, 0.4, maxiter=60)
    worst_single = mc.problem.case_compliances(x_single).max()
    worst_robust = mc.problem.case_compliances(x_robust).max()
    assert worst_single > 100 * worst_robust


def test_ks_aggregate_brackets_the_true_maximum():
    """KS must be >= max and within ln(n)/rho of it, else it is not a
    conservative surrogate for the worst case."""
    mc = multiload_cantilever(24, 12, volfrac=0.4)
    x = np.full((12, 24), 0.4)
    per_case = mc.problem.case_compliances(x)
    ks, _, _ = mc.problem.solve(x)
    gap = np.log(len(per_case)) / mc.problem.ks_rho
    assert per_case.max() <= ks + 1e-9 <= per_case.max() + gap + 1e-9


def test_weighted_aggregate_is_the_weighted_mean():
    p = multiload_cantilever(24, 12, aggregate="weighted").problem
    x = np.full((12, 24), 0.4)
    c, _, _ = p.solve(x)
    assert c == pytest.approx(float(p.weights @ p.case_compliances(x)))


# ------------------------------------------------------------ stress limits

def test_qp_relaxation_sends_vanishing_element_stress_to_zero():
    """The stress singularity phenomenon: as one element of an otherwise solid
    structure vanishes, its stress must relax to ZERO, so a design that
    removes it stays feasible. Without relaxation the limit is a non-zero
    (or diverging) stress that no optimizer can satisfy, and the feasible set
    degenerates into thin spikes the optimizer cannot enter.

    Note the surrounding structure must stay solid: uniformly scaling the
    WHOLE field down genuinely raises stress (sigma ~ rho^(q-p)), which is
    correct physics rather than a singularity.
    """
    p = cantilever(16, 8)
    mask = np.zeros((8, 16), dtype=bool)
    mask[4, 8] = True
    el = int(np.argmax(to_flat(mask)))     # image (row, col) -> flat element
    vals = []
    for rho in (1.0, 1e-1, 1e-2, 1e-3, 1e-6):
        x = np.ones((8, 16))
        x[4, 8] = rho                      # one element vanishing, rest solid
        sig, _, _ = element_stress(p, x)
        vals.append(float(sig[el, 0]))
    assert all(np.isfinite(v) for v in vals)
    assert np.all(np.diff(vals) <= 1e-9)        # monotone, not erratic
    assert vals[3] < 0.1 * vals[0]              # an order of magnitude down
    # Below XMIN_STRESS the interpolation is deliberately frozen: the explicit
    # sensitivity carries a q * sigma / rho term that diverges at rho = 0, so
    # the floor is what keeps the gradient finite. Pin that, rather than
    # pretending the stress goes all the way to zero.
    # (Not bit-identical: the SIMP stiffness EMIN + rho^3 still varies below
    # the stress floor, so the displacements move in the 10th digit.)
    assert vals[4] == pytest.approx(vals[3], rel=1e-6)
    assert XMIN_STRESS == 1e-3


def test_stress_adjoint_matches_finite_differences_with_multiple_loads():
    p = multiload_cantilever(10, 6, volfrac=0.5).problem
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, (6, 10))
    _, dg, _ = pnorm_stress(p, x)
    h = 1e-6
    for i, j in [(1, 2), (4, 7), (0, 9)]:
        xp, xm = x.copy(), x.copy()
        xp[i, j] += h
        xm[i, j] -= h
        fd = (pnorm_stress(p, xp)[0] - pnorm_stress(p, xm)[0]) / (2 * h)
        assert fd == pytest.approx(dg[i, j], rel=2e-3, abs=1e-8)


# ------------------------------------------------------- mesh independence

def test_compliance_converges_when_the_filter_tracks_the_domain():
    """With unit elements and a fixed aspect ratio the compliance of a given
    topology is scale invariant, so tying rmin to the DOMAIN makes successive
    refinements converge to the same answer — the design is a structure, not a
    discretization artefact."""
    rows = mesh_convergence(lambda n: cantilever_case(n, n // 2),
                            sizes=(24, 48, 96), volfrac=0.4, rmin_ratio=0.06,
                            maxiter=50)
    c = [r["compliance"] for r in rows]
    assert max(c) / min(c) - 1 < 0.05          # converged within 5%
    feat = [r["min_feature_ratio"] * r["nelx"] for r in rows]
    assert feat[0] < feat[1] < feat[2]         # members thicken with the mesh


def test_fixed_element_radius_reproduces_classic_mesh_dependence():
    """The counter-test that gives the previous one meaning: pinning rmin at
    1.5 ELEMENTS lets members thin without limit, so compliance keeps falling
    with every refinement and never converges."""
    c = [mesh_convergence(lambda k: cantilever_case(k, k // 2), sizes=(n,),
                          volfrac=0.4, rmin_ratio=1.5 / n, maxiter=50)[0]
         ["compliance"] for n in (24, 48, 96)]
    assert c[0] > c[1] > c[2]
    assert c[2] < 0.85 * c[0]                  # >15% drift, i.e. not converged


# -------------------------------------------------------------- projection

def test_projection_removes_grey_without_breaking_the_volume_budget():
    """The volume constraint must bind on the PROJECTED field: bisecting on
    the design variables instead ships an over-weight part."""
    p = cantilever(48, 24)
    plain, _, _ = simp(p, 0.4, rmin=3.0, maxiter=60)
    proj, _, _ = simp(p, 0.4, rmin=3.0, maxiter=60,
                      projection=HeavisideProjection(double_every=10))
    grey = lambda a: float(np.mean((a > 0.1) & (a < 0.9)))
    assert grey(proj) < 0.3 * grey(plain)
    assert proj.mean() == pytest.approx(0.4, abs=0.02)


def test_passive_regions_bind_on_the_physical_field_not_just_the_variables():
    """A filtered bolt hole that is 20% full is still a violated clearance."""
    p = cantilever(32, 16)
    void = np.zeros((16, 32), dtype=bool)
    void[6:10, 12:18] = True
    solid = np.zeros((16, 32), dtype=bool)
    solid[0:2, 0:3] = True
    x, _, _ = simp(p, 0.4, rmin=2.0, maxiter=40, passive_void=void,
                   passive_solid=solid)
    assert x[void].max() == 0.0
    assert x[solid].min() == 1.0


def test_symmetry_is_exact_not_approximate():
    p = cantilever(32, 16, load_frac=0.5)
    x, _, _ = simp(p, 0.4, maxiter=30, symmetry="y")
    assert np.abs(x - x[::-1, :]).max() < 1e-12


# ------------------------------ constraint/objective field consistency

def test_robust_projection_constrains_the_dilated_field_gradient():
    """Regression: the volume SENSITIVITY must differentiate the field the
    constraint is written on (dilated), not the field that happens to drive
    the objective (eroded). Mismatching them made worst-case-load + robust
    diverge to a mechanism two orders of magnitude off."""
    from topopt.manufacturing import RobustProjection
    proj = RobustProjection(delta_eta=0.15)
    assert proj.constraint_index == 2                    # dilated
    assert HeavisideProjection().constraint_index == 0

    mc = multiload_cantilever(48, 32, volfrac=0.4)
    x, c, _ = simp(mc.problem, 0.4, rmin=2.0, maxiter=80,
                   projection=RobustProjection(delta_eta=0.15, double_every=10))
    plain, c_plain, _ = simp(mc.problem, 0.4, rmin=2.0, maxiter=80)
    assert c < 5 * c_plain          # same order of magnitude, not a mechanism
    assert x.mean() == pytest.approx(0.4, abs=0.02)


@pytest.mark.parametrize("delta_eta", [0.05, 0.10, 0.15, 0.20])
def test_robust_formulation_always_meets_the_volume_budget(delta_eta):
    """The robust dilated-volume target is adapted heuristically and can fail
    to converge. Shipping an over-weight part is never acceptable, so the
    final design is thresholded onto the budget."""
    from topopt.manufacturing import RobustProjection
    mc = multiload_cantilever(40, 24, volfrac=0.4)
    x, _, _ = simp(mc.problem, 0.4, rmin=2.5, maxiter=60,
                   projection=RobustProjection(delta_eta=delta_eta,
                                               double_every=10))
    assert x.mean() <= 0.4 + 1e-3


def test_checkerboard_metric_ignores_isolated_features():
    """Regression: a crisply projected design legitimately contains isolated
    single-element features. Flagging those as checkerboards failed a design
    that was in fact clean."""
    n = 12
    board = (np.indices((n, n)).sum(axis=0) % 2).astype(float)
    speck = np.zeros((n, n))
    speck[5, 5] = 1.0
    speck[2, 8] = 1.0
    assert checkerboard_metric(board) > 0.9
    assert checkerboard_metric(speck) == 0.0

    from topopt.loads import bearing_bracket
    bb = bearing_bracket(48, 32)
    x, _, _ = simp(bb.problem, bb.volfrac, rmin=2.0, maxiter=60,
                   projection=HeavisideProjection(double_every=10),
                   passive_solid=bb.passive_solid, passive_void=bb.passive_void)
    assert checkerboard_metric(x) == 0.0
