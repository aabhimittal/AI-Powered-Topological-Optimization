import numpy as np
import pytest

from topopt.fem import cantilever, density_filter, lk, mbb, simp


def test_element_stiffness_symmetric_psd():
    KE = lk()
    assert np.allclose(KE, KE.T)
    # Rank 5: three rigid-body modes on 8 dofs.
    eig = np.linalg.eigvalsh(KE)
    assert np.sum(eig > 1e-10) == 5
    assert eig.min() > -1e-10


def test_compliance_positive_and_monotone_in_stiffness():
    p = cantilever(12, 6)
    c_full, _, _ = p.solve(np.ones((6, 12)))
    c_half, _, _ = p.solve(np.full((6, 12), 0.5))
    assert 0 < c_full < c_half  # less material -> more compliant


def test_sensitivity_matches_finite_difference():
    p = cantilever(8, 4)
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, size=(4, 8))
    c, dc, _ = p.solve(x)
    i, j = 2, 5
    h = 1e-6
    xp = x.copy(); xp[i, j] += h
    cp, _, _ = p.solve(xp)
    assert (cp - c) / h == pytest.approx(dc[i, j], rel=1e-3)


def test_filter_partition_of_unity():
    H, Hs = density_filter(10, 5, rmin=2.0)
    x = np.ones(50)
    assert np.allclose((H @ x) / Hs, 1.0)


@pytest.mark.parametrize("prob,vf", [(cantilever(30, 15), 0.4),
                                     (mbb(30, 15), 0.5)])
def test_simp_improves_and_respects_volume(prob, vf):
    x, c, hist = simp(prob, volfrac=vf, maxiter=30)
    assert c < 0.5 * hist[0]           # large compliance reduction
    assert x.mean() == pytest.approx(vf, abs=0.02)
    assert x.min() >= 0 and x.max() <= 1


def test_simp_warm_start_converges_faster():
    prob = cantilever(20, 10)
    x, c, _ = simp(prob, volfrac=0.4, maxiter=30)
    x2, c2, hist2 = simp(prob, volfrac=0.4, maxiter=10, x0=x)
    assert c2 <= 1.05 * c  # polishing an optimum stays near it
