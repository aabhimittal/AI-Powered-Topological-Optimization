import numpy as np
import pytest

from topopt.fem import cantilever, simp
from topopt.manufacturing import (HeavisideProjection, RobustProjection,
                                  apply_symmetry, dheaviside, heaviside,
                                  min_feature_size, opening_survival,
                                  overhang_fraction)
from topopt.validate import discreteness


def test_heaviside_is_a_projection_with_the_right_fixed_points():
    xt = np.linspace(0, 1, 11)
    for beta in (1, 4, 16):
        h = heaviside(xt, beta, 0.5)
        assert h[0] == pytest.approx(0.0)
        assert h[-1] == pytest.approx(1.0)
        assert float(heaviside(np.array([0.5]), beta, 0.5)[0]) == pytest.approx(0.5)
        assert np.all(np.diff(h) > 0)          # monotone


def test_heaviside_sharpens_with_beta():
    xt = np.array([0.4, 0.6])
    soft = heaviside(xt, 1.0, 0.5)
    hard = heaviside(xt, 32.0, 0.5)
    assert (hard[1] - hard[0]) > (soft[1] - soft[0])


@pytest.mark.parametrize("beta,eta", [(2, 0.5), (8, 0.3), (16, 0.7)])
def test_heaviside_derivative_matches_finite_differences(beta, eta):
    xt = np.linspace(0.05, 0.95, 19)
    h = 1e-6
    fd = (heaviside(xt + h, beta, eta) - heaviside(xt - h, beta, eta)) / (2 * h)
    assert np.abs(fd - dheaviside(xt, beta, eta)).max() < 1e-5


def test_threshold_shifts_the_projected_volume():
    """Eroded (high eta) must be leaner than dilated (low eta) — the whole
    basis of the robust formulation."""
    xt = np.random.default_rng(0).uniform(0, 1, 500)
    ero = heaviside(xt, 8, 0.6).mean()
    inter = heaviside(xt, 8, 0.5).mean()
    dil = heaviside(xt, 8, 0.4).mean()
    assert ero < inter < dil


def test_beta_continuation_schedule():
    proj = HeavisideProjection(beta0=1.0, beta_max=8.0, double_every=10)
    assert proj.beta(0) == 1.0
    assert proj.beta(10) == 2.0
    assert proj.beta(30) == 8.0
    assert proj.beta(100) == 8.0            # capped


def test_robust_projection_emits_three_ordered_fields():
    proj = RobustProjection(delta_eta=0.1)
    xt = np.random.default_rng(1).uniform(0, 1, 400)
    fields = proj.fields(xt, 50)
    assert len(fields) == 3
    means = [f[0].mean() for f in fields]
    assert means[0] < means[1] < means[2]    # eroded, intermediate, dilated
    assert np.allclose(proj.nominal(xt, 50), fields[1][0])
    assert np.allclose(proj.constraint_field(xt, 50), fields[2][0])


def test_projection_removes_grey_material():
    p = cantilever(48, 24)
    plain, _, _ = simp(p, 0.4, rmin=2.5, maxiter=60)
    proj, _, _ = simp(p, 0.4, rmin=2.5, maxiter=60,
                      projection=HeavisideProjection(double_every=10))
    assert discreteness(proj) < 0.25 * discreteness(plain)


def test_robust_design_survives_erosion_where_a_plain_one_does_not():
    """This IS the minimum-length-scale guarantee: material that would be
    eaten by process variation is scored as absent during optimization, so the
    converged design has none of it.

    Measured over the whole erosion curve rather than at one radius — a single
    radius lands on the 0.5-element quantization of the structuring element
    and the comparison there is noise. The effect must also grow with the
    erosion band, since that is the knob that sets the length scale.
    """
    p = cantilever(60, 30)
    radii = (1.0, 1.5, 2.0, 2.5, 3.0)

    def curve(projection):
        x, _, _ = simp(p, 0.4, rmin=3.0, maxiter=70, projection=projection)
        return float(np.mean([opening_survival(x, r) for r in radii])), x

    plain_s, plain_x = curve(HeavisideProjection(double_every=10))
    weak_s, _ = curve(RobustProjection(delta_eta=0.2, double_every=10))
    strong_s, strong_x = curve(RobustProjection(delta_eta=0.3, double_every=10))

    assert plain_s < weak_s < strong_s          # monotone in the erosion band
    assert strong_s > plain_s + 0.02
    assert min_feature_size(strong_x) >= min_feature_size(plain_x)


@pytest.mark.parametrize("width,expected", [(1, 0.5), (4, 1.5), (10, 4.5)])
def test_min_feature_size_tracks_member_width(width, expected):
    a = np.zeros((24, 24))
    c = 12 - width // 2
    a[c:c + width, :] = 1.0
    assert min_feature_size(a) == pytest.approx(expected)


def test_opening_survival_is_non_increasing_in_radius():
    p = cantilever(40, 20)
    x, _, _ = simp(p, 0.4, rmin=2.0, maxiter=40)
    vals = [opening_survival(x, r) for r in (0.5, 1.0, 2.0, 3.0, 4.0)]
    assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1))
    assert opening_survival(np.zeros((10, 10)), 1.0) == 0.0


def test_overhang_rule():
    assert overhang_fraction(np.ones((10, 10))) == 0.0        # solid block
    plate = np.zeros((10, 10))
    plate[-1, :] = 1.0                                        # on the plate
    assert overhang_fraction(plate) == 0.0
    floating = np.zeros((10, 10))
    floating[0, 4:6] = 1.0                                    # unsupported roof
    assert overhang_fraction(floating) == 1.0
    with pytest.raises(ValueError):
        overhang_fraction(np.ones((4, 4)), build_dir="sideways")


def test_overhang_accepts_45_degree_steps():
    """A staircase at exactly 45 degrees is self-supporting; steeper is not."""
    a = np.zeros((6, 6))
    for i in range(6):
        a[5 - i, i] = 1.0            # one step across per step up
    assert overhang_fraction(a) == 0.0
    b = np.zeros((6, 6))
    for i in range(3):
        b[5 - 2 * i, i] = 1.0        # two steps up per step across
    assert overhang_fraction(b) > 0.0


def test_apply_symmetry():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 1, (8, 12))
    assert np.allclose(apply_symmetry(a, "x"), apply_symmetry(a, "x")[:, ::-1])
    assert np.allclose(apply_symmetry(a, "y"), apply_symmetry(a, "y")[::-1, :])
    xy = apply_symmetry(a, "xy")
    assert np.allclose(xy, xy[::-1, ::-1])
