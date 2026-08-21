import numpy as np
import pytest

from topopt.fem import Problem, cantilever, simp
from topopt.loads import DesignCase, bridge, cantilever_case
from topopt.validate import (audit, checkerboard_metric, components,
                             connectivity_report, discreteness,
                             mesh_convergence, preflight)


def test_component_labelling():
    a = np.zeros((10, 10))
    a[1:3, 1:3] = 1.0
    a[6:8, 6:8] = 1.0
    _, n = components(a)
    assert n == 2
    assert components(np.zeros((5, 5)))[1] == 0
    assert components(np.ones((5, 5)))[1] == 1


def test_connectivity_accepts_a_grounded_load_path():
    case = cantilever_case(40, 20, load_frac=0.5)
    bar = np.zeros((20, 40))
    bar[8:12, :] = 1.0
    r = connectivity_report(case.problem, bar)
    assert r["load_path_ok"] and r["floating_fraction"] == 0.0
    assert r["n_components"] == 1


def test_connectivity_rejects_a_load_with_no_path_to_ground():
    case = cantilever_case(40, 20, load_frac=0.5)
    stub = np.zeros((20, 40))
    stub[8:12, :12] = 1.0                 # reaches the support, not the load
    r = connectivity_report(case.problem, stub)
    assert not r["load_path_ok"]
    assert r["unsupported_load_elements"] > 0


def test_floating_material_is_measured():
    case = cantilever_case(40, 20, load_frac=0.5)
    x = np.zeros((20, 40))
    x[8:12, :] = 1.0                      # grounded bar: 160 elements
    x[0:2, 20:30] = 1.0                   # detached island: 20 elements
    r = connectivity_report(case.problem, x)
    assert r["floating_fraction"] == pytest.approx(20 / 180, rel=1e-6)
    assert r["n_components"] == 2


def test_connectivity_uses_a_threshold_not_grey_material():
    """A load path made of 0.3-density elements is not a load path."""
    case = cantilever_case(40, 20, load_frac=0.5)
    grey = np.full((20, 40), 0.3)
    assert not connectivity_report(case.problem, grey, thresh=0.5)["load_path_ok"]
    assert connectivity_report(case.problem, grey, thresh=0.2)["load_path_ok"]


def test_discreteness_endpoints():
    assert discreteness(np.zeros((8, 8))) == pytest.approx(0.0)
    assert discreteness(np.ones((8, 8))) == pytest.approx(0.0)
    assert discreteness(np.full((8, 8), 0.5)) == pytest.approx(100.0)
    assert 0 < discreteness(np.full((8, 8), 0.2)) < 100


def test_checkerboard_metric():
    n = 12
    board = np.indices((n, n)).sum(axis=0) % 2
    assert checkerboard_metric(board.astype(float)) > 0.5
    assert checkerboard_metric(np.ones((n, n))) == 0.0
    assert checkerboard_metric(np.ones((2, 2))) == 0.0     # too small to judge


def test_audit_passes_a_good_design_and_reports_metrics():
    case = cantilever_case(48, 24, volfrac=0.4)
    from topopt.manufacturing import HeavisideProjection
    x, _, _ = simp(case.problem, 0.4, rmin=2.0, maxiter=60,
                   projection=HeavisideProjection(double_every=10))
    rep = audit(case.problem, x, volfrac=0.4)
    assert rep.ok, rep.issues
    assert set(rep.metrics) >= {"volume_fraction", "grey_Mnd_percent",
                                "min_feature_elements", "overhang_fraction",
                                "load_path_ok", "floating_fraction"}
    assert "PASS" in str(rep)


@pytest.mark.parametrize("mutate,pattern", [
    (lambda x: np.full_like(x, 0.5), "grey content"),
    (lambda x: np.ones_like(x), "exceeds the budget"),
])
def test_audit_flags_bad_designs(mutate, pattern):
    case = cantilever_case(32, 16, volfrac=0.4)
    x, _, _ = simp(case.problem, 0.4, maxiter=30)
    rep = audit(case.problem, mutate(x), volfrac=0.4)
    assert not rep.ok
    assert any(pattern in m for m in rep.issues)


def test_audit_flags_floating_material_and_process_limits():
    case = cantilever_case(40, 20, load_frac=0.5, volfrac=0.6)
    x = np.zeros((20, 40))
    x[8:12, :] = 1.0
    x[0:2, 20:30] = 1.0
    rep = audit(case.problem, x, volfrac=0.6, min_feature=5.0,
                max_overhang=0.0)
    assert not rep.ok
    joined = " ".join(rep.issues)
    assert "floats free" in joined
    assert "process limit" in joined
    assert "self-support" in joined


def test_preflight_catches_bad_specifications():
    good = cantilever_case(32, 16)
    assert preflight(good).ok

    no_load = Problem(16, 8, np.arange(18), np.zeros(2 * 17 * 9))
    assert "no load applied" in " ".join(preflight(DesignCase(no_load)).issues)

    f = np.zeros(2 * 17 * 9)
    f[-1] = -1.0
    weak = Problem(16, 8, np.array([0, 1]), f)
    assert not preflight(DesignCase(weak)).ok

    solid = np.ones((8, 16), dtype=bool)
    over = DesignCase(cantilever_case(16, 8).problem, volfrac=0.3,
                      passive_solid=solid)
    assert any("passive solid" in m for m in preflight(over).issues)


def test_preflight_accepts_a_gravity_only_problem():
    """No external load is legitimate when the part carries its own weight."""
    p = Problem(16, 8, np.arange(18), np.zeros(2 * 17 * 9), gravity=0.05)
    assert preflight(DesignCase(p)).ok


def test_preflight_reports_passive_fractions():
    rep = preflight(bridge(32, 16))
    assert rep.metrics["passive_solid_fraction"] > 0
    assert rep.metrics["n_load_cases"] == 1


def test_mesh_convergence_returns_one_row_per_size():
    rows = mesh_convergence(lambda n: cantilever_case(n, n // 2),
                            sizes=(24, 48), maxiter=20)
    assert [r["nelx"] for r in rows] == [24, 48]
    assert all(r["compliance"] > 0 and r["components"] >= 1 for r in rows)
    assert rows[1]["rmin"] > rows[0]["rmin"]     # radius tracks the domain
