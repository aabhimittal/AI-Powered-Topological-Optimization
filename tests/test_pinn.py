"""Deep-energy-method PINN surrogate.

The central risk in this method is not accuracy but well-posedness: against a
FIXED quadrature rule the discretized energy is unbounded below, because the
network can learn displacement oscillations that are invisible at the sample
points. Training then diverges while the loss reports success. These tests
pin the fix (resampled quadrature) rather than a lucky stopping point.
"""
import numpy as np
import pytest
import torch

from topopt.pinn import CantileverPINN, matched_fem_problem


def _dense_energy(pinn, rho, n_side):
    """Strain energy on an independent deterministic grid."""
    rho_t = torch.tensor(np.asarray(rho, dtype=np.float32))
    pi, s = pinn._energy(rho_t, pinn.quadrature(jitter=False, n_side=n_side))
    return float(pi.detach()), s


def test_energy_decreases_and_compliance_approximates_fem():
    nelx, nely = 16, 8
    rho = np.ones((nely, nelx))
    pinn = CantileverPINN(nelx, nely, load_frac=1.0, hidden=48, seed=0)
    losses = pinn.fit(rho, epochs=1000, lr=2e-3)
    assert np.mean(losses[-50:]) < np.mean(losses[:50])   # energy minimized
    assert np.mean(losses[-50:]) < 0            # equilibrium Pi = -C/2 < 0
    c_pinn = pinn.compliance(rho)
    c_fem, _, _ = matched_fem_problem(pinn).solve(rho)
    assert c_pinn > 0
    assert c_pinn == pytest.approx(c_fem, rel=0.20)


@pytest.mark.parametrize("seed", [0, 1])
def test_extended_training_converges_instead_of_diverging(seed):
    """Regression: on a fixed quadrature rule this ran away to ~5x the FEM
    compliance and climbing, and the original 800-epoch test passed only
    because it sampled the trajectory while it happened to be passing
    through the right value."""
    rho = np.ones((8, 16))
    pinn = CantileverPINN(16, 8, load_frac=1.0, hidden=48, seed=seed)
    c_fem, _, _ = matched_fem_problem(pinn).solve(rho)
    trace = []
    for _ in range(4):
        pinn.fit(rho, epochs=500, lr=2e-3)
        trace.append(pinn.compliance(rho))
    assert all(abs(c - c_fem) / c_fem < 0.25 for c in trace), trace
    # The failure signature was monotone growth; the last value must not be
    # far above the first.
    assert trace[-1] < 1.3 * trace[0]


def test_network_does_not_hide_energy_between_quadrature_points():
    """The direct measurement of the defect: evaluate the trained net on a
    grid 16x denser than it trained on. A net that overfits its quadrature
    reports a fraction of its true strain energy (19x understated, measured)."""
    rho = np.ones((8, 16))
    pinn = CantileverPINN(16, 8, load_frac=1.0, hidden=48, seed=0)
    pinn.fit(rho, epochs=2000, lr=2e-3)
    coarse, _ = _dense_energy(pinn, rho, 2)
    fine, _ = _dense_energy(pinn, rho, 8)
    assert fine == pytest.approx(coarse, rel=0.10)


def test_compliance_is_evaluated_deterministically():
    """The reported number must not wobble with the training RNG."""
    rho = np.full((8, 16), 0.5)
    pinn = CantileverPINN(16, 8, hidden=32, seed=0)
    pinn.fit(rho, epochs=200, lr=2e-3)
    assert pinn.compliance(rho) == pytest.approx(pinn.compliance(rho), rel=1e-9)


def test_quadrature_points_lie_inside_the_domain():
    pinn = CantileverPINN(12, 6, seed=0)
    for jitter in (False, True):
        xy = pinn.quadrature(jitter=jitter).detach().numpy()
        assert xy.shape == (12 * 6 * 4, 2)
        assert 0.0 <= xy[:, 0].min() and xy[:, 0].max() <= pinn.Lx
        assert 0.0 <= xy[:, 1].min() and xy[:, 1].max() <= pinn.Ly
    a = pinn.quadrature(jitter=True).detach().numpy()
    b = pinn.quadrature(jitter=True).detach().numpy()
    assert not np.allclose(a, b)                  # genuinely resampled
    c = pinn.quadrature(jitter=False).detach().numpy()
    assert np.allclose(c, pinn.quadrature(jitter=False).detach().numpy())


def test_hard_boundary_condition():
    pinn = CantileverPINN(8, 4)
    edge = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
    u = pinn.net(edge, pinn.Lx)
    assert torch.allclose(u, torch.zeros_like(u))


def test_load_weights_sum_to_the_applied_resultant():
    pinn = CantileverPINN(16, 8, load_frac=1.0)
    w = pinn.load_weights()
    assert w.sum() == pytest.approx(1.0)
    assert w.argmax() == len(w) - 1               # load at the bottom edge
    assert matched_fem_problem(pinn).F.sum() == pytest.approx(-1.0)
