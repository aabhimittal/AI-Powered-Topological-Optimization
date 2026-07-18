import numpy as np
import pytest

from topopt.pinn import CantileverPINN, matched_fem_problem


def test_energy_decreases_and_compliance_approximates_fem():
    nelx, nely = 16, 8
    rho = np.ones((nely, nelx))
    pinn = CantileverPINN(nelx, nely, load_frac=1.0, hidden=48, seed=0)
    losses = pinn.fit(rho, epochs=800, lr=2e-3)
    assert losses[-1] < losses[0]      # potential energy minimized
    assert losses[-1] < 0              # equilibrium Pi = -C/2 < 0
    c_pinn = pinn.compliance(rho)
    c_fem, _, _ = matched_fem_problem(pinn).solve(rho)
    assert c_pinn > 0
    # Coarse surrogate on a tiny mesh: agree within 30%.
    assert c_pinn == pytest.approx(c_fem, rel=0.3)


def test_hard_boundary_condition():
    import torch
    pinn = CantileverPINN(8, 4)
    edge = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
    u = pinn.net(edge, pinn.Lx)
    assert torch.allclose(u, torch.zeros_like(u))
