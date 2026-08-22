import numpy as np
import pytest

from topopt.fem import simp
from topopt.loads import (CASES, DESCRIPTOR_DIM, DesignCase, build_case,
                          cantilever_case, disk_mask, edge_load, l_bracket,
                          node_id)
from topopt.validate import preflight


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_case_builds_and_passes_preflight(name):
    kw = dict(nelx=32, nely=32) if name == "l_bracket" else dict(nelx=32, nely=16)
    case = build_case(name, **kw)
    rep = preflight(case)
    assert rep.ok, f"{name}: {rep.issues}"
    assert rep.metrics["reference_compliance"] > 0


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_case_optimizes_and_respects_its_regions(name):
    kw = dict(nelx=32, nely=32) if name == "l_bracket" else dict(nelx=32, nely=16)
    case = build_case(name, **kw)
    x, c, hist = simp(case.problem, case.volfrac, maxiter=25,
                      passive_solid=case.passive_solid,
                      passive_void=case.passive_void, symmetry=case.symmetry)
    assert c < hist[0]
    assert x.mean() == pytest.approx(case.volfrac, abs=0.03)
    if case.passive_solid is not None:
        assert x[case.passive_solid].min() == pytest.approx(1.0)
    if case.passive_void is not None:
        assert x[case.passive_void].max() == pytest.approx(0.0)


def test_descriptor_dimension_matches_constant():
    """DESCRIPTOR_DIM is hand-written; drift silently breaks the cVAE."""
    for name in CASES:
        kw = dict(nelx=32, nely=32) if name == "l_bracket" else dict(nelx=32, nely=16)
        assert build_case(name, **kw).descriptor().size == DESCRIPTOR_DIM


def test_descriptor_separates_load_position_and_direction():
    a = cantilever_case(32, 16, load_frac=0.0).descriptor()
    b = cantilever_case(32, 16, load_frac=1.0).descriptor()
    c = cantilever_case(32, 16, load_frac=1.0, angle_deg=0.0).descriptor()
    assert not np.allclose(a, b)      # different load height
    assert not np.allclose(b, c)      # different load direction


def test_load_inside_a_keep_out_zone_is_rejected():
    """A clearance envelope swallowing the load is a spec error, not a design
    the optimizer should be asked to attempt."""
    case = cantilever_case(32, 16)
    void = np.zeros((16, 32), dtype=bool)
    void[:, -2:] = True               # covers the loaded right edge
    with pytest.raises(ValueError, match="passive_void fully surrounds"):
        DesignCase(case.problem, passive_void=void)


def test_mask_shape_mismatch_is_rejected():
    case = cantilever_case(32, 16)
    with pytest.raises(ValueError, match="shape"):
        DesignCase(case.problem, passive_solid=np.zeros((8, 8), dtype=bool))


def test_edge_load_keeps_resultant_constant_under_refinement():
    coarse = edge_load(8, 4, [(8, i) for i in range(5)], fy=-1.0)
    fine = edge_load(16, 8, [(16, i) for i in range(9)], fy=-1.0)
    assert coarse.sum() == pytest.approx(-1.0)
    assert fine.sum() == pytest.approx(-1.0)


def test_node_id_bounds():
    assert node_id(4, 2, 0, 0) == 0
    assert node_id(4, 2, 4, 2) == (2 + 1) * 4 + 2
    with pytest.raises(ValueError):
        node_id(4, 2, 5, 0)


def test_l_bracket_keeps_the_reentrant_corner():
    case = l_bracket(nelx=32, nely=32)
    assert case.passive_void[0, -1]        # top-right removed
    assert not case.passive_void[-1, -1]   # bottom-right arm kept
    assert not case.passive_void[0, 0]     # clamped column kept


def test_disk_mask_area():
    m = disk_mask(40, 40, 20, 20, 5.0)
    assert m.sum() == pytest.approx(np.pi * 25, rel=0.15)


def test_unknown_case_name():
    with pytest.raises(KeyError, match="unknown case"):
        build_case("no_such_case")
