"""FEM-free topology optimization: joint learning of displacement and density
through the Deep Energy Method.

Everywhere else in this package, the design-update gradient comes from an
adjoint FEM solve: assemble K(rho), factorize, solve twice (primal + dual).
This module replaces both of those linear solves with a neural network.

The displacement network u_theta(x, y) and the density field rho are trained
JOINTLY. `theta` is pushed toward mechanical equilibrium for the CURRENT
design by minimizing potential energy Pi(theta, rho) -- that minimization
literally IS the physics. `rho` is then pushed toward lower compliance by an
ENVELOPE-THEOREM gradient of Pi at that (near-)equilibrium net, reusing the
same Parameterization / mirror-descent machinery as topopt.optim and
topopt.stress. No stiffness matrix is ever assembled during the design loop;
FEM is used only to check the answer afterward.

Why this gradient is legitimate, not a hack
  Standard result (Bendsoe & Sigmund, "Topology Optimization", ch. 1): for
  compliance C(rho) = -2 * Pi_eq(rho) where Pi_eq(rho) = min_u Pi(u, rho),
  the envelope theorem gives  d Pi_eq / d rho = partial Pi / partial rho
  evaluated AT the equilibrium u* -- the du*/drho term vanishes because
  partial Pi / partial u = 0 there. So differentiating the energy through a
  network that IS at equilibrium, holding its weights fixed, IS the
  compliance sensitivity, and the entire cost of an adjoint solve becomes one
  autograd call. The price is that this is only as good as how close the
  network actually is to equilibrium.

A subtlety that cost a working day to find, now guarded against
  `CantileverPINN._energy` internally rescales the energy by s = mean(E(rho))
  for numerical conditioning (see topopt.pinn), and DETACHES s from the
  autograd graph by default -- correct for training theta, where s doesn't
  depend on theta at all. But s DOES depend on rho, and differentiating
  w.r.t. rho while s stays detached silently drops the `pi_n * ds/drho`
  product-rule term. Measured on a 12x6 mesh, that dropped term was not a
  small correction: it flipped the sign of the design gradient almost
  everywhere and sent the optimizer's compliance estimate UP every single
  step instead of down. This module always calls `_energy(...,
  differentiable_scale=True)` for the design sensitivity, and the gradient
  is checked against finite differences in the test suite (see
  tests/test_pinn_opt.py) rather than trusted from the derivation alone.

Honest limitations, matching the rest of the PINN module
  * Cantilever geometry only (reuses CantileverPINN).
  * Valid on smooth density fields; the surrogate under-resolves strain in
    thin, near-binary members (same caveat as topopt.pinn).
  * Only a single physical field per step is supported (no projection, or
    HeavisideProjection). RobustProjection's three fields would need three
    co-trained networks -- not implemented, and rejected explicitly rather
    than silently approximated.
  * This is meaningfully worse than SIMP: on a 16x8 cantilever at 40%
    volume, four seeds gave FEM-rechecked compliance of 2.0-2.3x SIMP's
    optimum (162.8) -- SIMP is both exact (a real linear solve) and reaches
    that optimum in a fraction of the wall-clock time (~0.1s vs ~11s here).
    It DOES reliably and consistently beat a uniform baseline at the same
    volume (42-49% lower compliance across those four seeds, FEM-rechecked,
    not just the PINN's own estimate) and produces a recognizable, sensible
    cantilever topology -- material along the top and bottom edges with a
    diagonal bracing path, the same qualitative shape SIMP finds. Read this
    as a demonstration that a purely learned, FEM-free design loop finds
    real structure, not as a competitive optimizer.
    `topopt.pipeline.run_pipeline` stays FEM-based for exactly that reason.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .fem import to_flat, to_img
from .manufacturing import RobustProjection
from .optim import Parameterization, mirror_descent
from .pinn import CantileverPINN


@dataclass
class PINNOptResult:
    density: np.ndarray                # (nely, nelx), final physical field
    compliance_history: list           # PINN-estimated compliance per outer step
    energy_drop_history: list          # |Pi before - Pi after| the inner loop,
                                        # per outer step (large = net still
                                        # adapting a lot; near zero = the
                                        # per-step budget has plateaued)
    pinn: CantileverPINN               # trained surrogate, for FEM cross-check
    x: np.ndarray                      # raw design variables (flat)


def optimize(nelx: int, nely: int, volfrac: float = 0.4,
            load_frac: float = 1.0, load_width: float = 1.5,
            rmin: float = 1.5, hidden: int = 32, seed: int = 0,
            outer_iters: int = 25, inner_epochs: int = 40,
            warmup_epochs: int = 2000, net_lr: float = 2e-3,
            design_step: float = 0.3, projection=None,
            verbose: bool = False) -> PINNOptResult:
    """FEM-free topology optimization via the Deep Energy Method.

    Returns a PINNOptResult. Call `topopt.pinn.matched_fem_problem` on the
    returned `.pinn` and re-solve with FEM for a ground-truth compliance on
    the final design -- deliberately not done inside this function, since FEM
    is meant to be the independent check, not a component of the optimizer.

    The defaults were tuned empirically on a 16x8 cantilever (see the module
    docstring): warmup_epochs is large because the net needs real convergence
    before its FIRST design gradient can be trusted at all -- 150 epochs
    measured Pi still hundreds of units from its converged value; inner_epochs
    is the per-step budget for the net to track the moving equilibrium as rho
    changes underneath it.
    """
    if isinstance(projection, RobustProjection):
        raise ValueError(
            "PINN-in-the-loop optimization supports at most one physical "
            "field per step (None or HeavisideProjection); RobustProjection "
            "needs three co-trained networks, which isn't implemented.")

    pinn = CantileverPINN(nelx, nely, load_frac=load_frac,
                          load_width=load_width, hidden=hidden, seed=seed)
    net_opt = torch.optim.Adam(pinn.net.parameters(), lr=net_lr)
    param = Parameterization(nelx, nely, rmin=rmin, projection=projection)

    # Warm-start: converge the net for the UNIFORM starting density before
    # any design step is taken, so the first sensitivity reflects the design
    # rather than "how much the net learned this call".
    rho0 = np.full((nely, nelx), volfrac, dtype=np.float32)
    rho0_t = torch.tensor(rho0)
    for _ in range(warmup_epochs):
        net_opt.zero_grad()
        pi, _ = pinn._energy(rho0_t, pinn.quadrature(jitter=True))
        pi.backward()
        net_opt.step()
    if verbose:
        print(f"  warm-up done: Pi = {float(pi.detach()):.4f}")

    energy_drops: list[float] = []

    def objective(xphys: np.ndarray, it: int):
        rho_img = to_img(xphys, nelx, nely).astype(np.float32)
        rho_t = torch.tensor(rho_img)
        pi_before, _ = pinn._energy(rho_t, pinn.quadrature(jitter=False, n_side=2))
        # Inner loop: push the net toward equilibrium for THIS design.
        for _ in range(inner_epochs):
            net_opt.zero_grad()
            pi, _ = pinn._energy(rho_t, pinn.quadrature(jitter=True))
            pi.backward()
            net_opt.step()
        pi_after, _ = pinn._energy(rho_t, pinn.quadrature(jitter=False, n_side=2))
        energy_drops.append(abs(float(pi_before.detach()) - float(pi_after.detach())))

        # Envelope-theorem sensitivity: differentiate pi_n/s -- the SAME
        # combination CantileverPINN.compliance() uses (-2*pi_n/s, validated
        # there against FEM) -- w.r.t. rho, with the near-equilibrium net
        # held fixed. differentiable_scale=True is not optional here -- see
        # module docstring for what silently dropping it does to the
        # gradient. It must be pi_n/s, not pi_n*s: `_energy`'s internal `W`
        # divides only the STRAIN term by s, leaving `work` unscaled, so
        # pi_n = strain/s - work is not a quantity that multiplying back by
        # s undoes cleanly (that was the module's first, wrong attempt --
        # measured 250x off FEM). Dividing by s again is what actually
        # matches -2*pi_n/s to FEM in topopt.pinn.compliance(), so that is
        # the quantity differentiated here too.
        rho_grad = torch.tensor(rho_img, requires_grad=True)
        pi_n, s = pinn._energy(rho_grad, pinn.quadrature(jitter=False, n_side=4),
                               differentiable_scale=True)
        loss = -pi_n / s                      # = C/2 at (near-)equilibrium
        g_img = torch.autograd.grad(loss, rho_grad)[0].numpy()
        if verbose and it % 5 == 0:
            print(f"  outer {it}: C~{2 * float(loss.detach()):.2f}  "
                  f"energy_drop={energy_drops[-1]:.3f}  vol={xphys.mean():.3f}")
        return float(loss.detach()), to_flat(g_img)

    xphys_final, j_history, x_final = mirror_descent(
        objective, param, volfrac, maxiter=outer_iters, step=design_step,
        x0=to_flat(rho0))

    return PINNOptResult(
        density=to_img(xphys_final, nelx, nely),
        compliance_history=[2.0 * j for j in j_history],
        energy_drop_history=energy_drops,
        pinn=pinn,
        x=x_final,
    )
