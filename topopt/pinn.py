"""Physics-Informed Neural Network surrogate via the Deep Energy Method.

Instead of penalizing PDE residuals, the network parameterizes the
displacement field u(x, y) and is trained to minimize the total potential
energy  Pi = internal strain energy - external work.  At the minimum of Pi
the elasticity equations hold weakly, so no labeled FEM data is needed —
the loss IS the physics.  Dirichlet BCs (clamped left edge) are enforced
hard by multiplying the network output by x/Lx, so the constraint can
never be violated during training.

Three discretization choices matter for correctness:
  * The quadrature points are RESAMPLED every training step. This is not a
    refinement detail — it is what makes the method work at all. Against a
    fixed quadrature set the network learns displacement oscillations that
    are invisible at those exact points, so the discretized energy becomes
    unbounded below and training diverges: measured on an independent dense
    grid, a net trained for 3000 steps on a fixed 2x2 rule carried 19x more
    strain energy than its own loss reported. Fresh points every step leave
    nothing to overfit to.
  * Several quadrature points per element (2x2 by default) rather than a
    single centre point, which cannot see any intra-element gradient.
  * The load is a narrow Gaussian traction band on the right edge rather
    than a true point load (whose compliance is unbounded in continuum
    2D elasticity anyway).

For linear elasticity at equilibrium, compliance C = F·u = -2·Pi, which
gives a differentiable compliance estimate w.r.t. the density field.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .fem import E0, EMIN, NU, PENAL, Problem


class DisplacementNet(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 3):
        super().__init__()
        mods, d = [], 2
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        mods.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*mods)

    def forward(self, xy: torch.Tensor, Lx: float) -> torch.Tensor:
        # Hard BC: u = 0 on the clamped edge x = 0.
        return self.net(xy) * (xy[:, :1] / Lx)


class CantileverPINN:
    """Energy-minimizing displacement surrogate for a cantilever plate.

    rho: (nely, nelx) density field (image convention, row 0 = top).
    Load: unit downward traction band on the right edge centered at height
    fraction `load_frac` (1.0 = bottom-right corner), width `load_width`
    elements.  `load_weights()` returns the equivalent nodal forces so an
    identical FEM load case can be built for validation.
    """

    def __init__(self, nelx: int, nely: int, load_frac: float = 1.0,
                 load_width: float = 1.5, hidden: int = 64, seed: int = 0,
                 n_side: int = 2):
        torch.manual_seed(seed)
        self.nelx, self.nely = nelx, nely
        self.Lx, self.Ly = float(nelx), float(nely)
        self.n_side = int(n_side)
        ex, ey = np.meshgrid(np.arange(nelx), np.arange(nely))
        self._ex = torch.tensor(ex.ravel(), dtype=torch.float32)
        self._ey = torch.tensor(ey.ravel(), dtype=torch.float32)
        # Right-edge load band: nodes at (Lx, Ly - j), Gaussian weights.
        yl = self.Ly * (1.0 - load_frac)
        ynod = self.Ly - np.arange(nely + 1)
        w = np.exp(-((ynod - yl) / load_width) ** 2)
        self._w = torch.tensor(w / w.sum(), dtype=torch.float32)
        self.load_xy = torch.tensor(
            np.column_stack([np.full(nely + 1, self.Lx), ynod]),
            dtype=torch.float32)
        self.net = DisplacementNet(hidden=hidden)

    def quadrature(self, jitter: bool, n_side: int | None = None
                   ) -> torch.Tensor:
        """Integration points, `n_side`^2 per unit element.

        jitter=True draws a fresh uniform point inside each sub-cell (a
        stratified Monte Carlo rule); jitter=False places them at the
        sub-cell centres for a deterministic, reproducible evaluation.
        """
        n = int(n_side or self.n_side)
        offs = (torch.arange(n, dtype=torch.float32) + 0.5) / n
        pts = []
        for dx in offs:
            for dy in offs:
                if jitter:
                    jx = (torch.rand(self._ex.shape) - 0.5) / n
                    jy = (torch.rand(self._ey.shape) - 0.5) / n
                else:
                    jx = jy = torch.zeros_like(self._ex)
                px = self._ex + dx + jx
                # Image row 0 is the top of the domain.
                py = self.Ly - (self._ey + dy + jy)
                pts.append(torch.stack([px, py], dim=1))
        return torch.cat(pts).requires_grad_(True)

    def load_weights(self) -> np.ndarray:
        """Per-node downward force on the right edge (top node first),
        summing to 1 — mirror this in a FEM Problem to compare."""
        return self._w.numpy().copy()

    def _energy(self, rho: torch.Tensor, xy: torch.Tensor,
                differentiable_scale: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """Normalized potential energy and the stiffness scale s.

        The stiffness is divided by its mean s so equilibrium displacements
        stay O(1) whatever the density level (at rho=0.4, SIMP stiffness is
        0.4^3 ~ 0.06 and the unnormalized net would need ~16x larger
        outputs, converging painfully slowly). Linearity gives the exact
        correction: true compliance = normalized compliance / s.

        differentiable_scale controls whether `s` stays in the autograd
        graph. Net training (fit/compliance) differentiates only w.r.t. the
        network weights theta, and s = mean(E(rho)) doesn't depend on theta,
        so detaching it there is free and keeps the scalar a plain float.
        Differentiating w.r.t. rho itself (topopt.pinn_opt's design
        sensitivity) is a different story: s depends on rho too, and
        detaching it silently drops the pi_n * ds/drho product-rule term --
        which is not a small correction (it was the entire sign and most of
        the magnitude of the design gradient in one measured case). Pass
        True there so `s` differentiates correctly along with `pi_n`.
        """
        u = self.net(xy, self.Lx)
        grads = [torch.autograd.grad(u[:, i].sum(), xy, create_graph=True)[0]
                 for i in range(2)]
        exx, eyy = grads[0][:, 0], grads[1][:, 1]
        gxy = grads[0][:, 1] + grads[1][:, 0]
        npts = xy.shape[0] // rho.reshape(-1).shape[0]
        E = (EMIN + rho.reshape(-1) ** PENAL * (E0 - EMIN)).repeat(npts)
        s = E.mean() if differentiable_scale else float(E.mean())
        # Plane-stress strain energy density, averaged over the points that
        # sample each unit-area element.
        W = (E / s) / (2 * (1 - NU ** 2)) * (
            exx ** 2 + eyy ** 2 + 2 * NU * exx * eyy + (1 - NU) / 2 * gxy ** 2)
        u_edge = self.net(self.load_xy, self.Lx)
        work = -(self._w * u_edge[:, 1]).sum()  # unit total load in -y
        return W.sum() / npts - work, s

    def fit(self, rho: np.ndarray, epochs: int = 400, lr: float = 1e-3,
            verbose: bool = False) -> list[float]:
        rho_t = torch.tensor(np.asarray(rho, dtype=np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        losses = []
        for ep in range(epochs):
            opt.zero_grad()
            pi, _ = self._energy(rho_t, self.quadrature(jitter=True))
            pi.backward()
            opt.step()
            losses.append(float(pi.detach()))
            if verbose and ep % 100 == 0:
                print(f"  PINN epoch {ep}: Pi = {losses[-1]:.4f}")
        return losses

    def compliance(self, rho: np.ndarray | None = None,
                   n_side: int = 4) -> float:
        """C = -2*Pi at (approximate) equilibrium.

        Evaluated on a deterministic grid FINER than the training rule, so the
        reported number measures the network's actual energy rather than the
        estimate it was optimized against.
        """
        rho_t = torch.tensor(np.asarray(rho, dtype=np.float32)) if rho is not None \
            else torch.ones(self.nely * self.nelx)
        pi, s = self._energy(rho_t, self.quadrature(jitter=False, n_side=n_side))
        return float(-2.0 * pi.detach()) / s


def matched_fem_problem(pinn: CantileverPINN) -> Problem:
    """FEM cantilever with the same distributed right-edge load as `pinn`,
    for apples-to-apples compliance validation.

    Note: the pointwise MLP is a smooth-field surrogate. It agrees with FEM
    to ~10% on smooth density fields but underestimates compliance on
    near-binary designs, where strain concentrates in thin members below
    the network's resolution. Validate on smooth fields.
    """
    nelx, nely = pinn.nelx, pinn.nely
    ndof = 2 * (nelx + 1) * (nely + 1)
    f = np.zeros(ndof)
    for j, w in enumerate(pinn.load_weights()):  # node j sits at y = Ly - j
        node = (nely + 1) * nelx + j
        f[2 * node + 1] = -w
    return Problem(nelx, nely, np.arange(2 * (nely + 1)), f,
                   name="pinn-matched")
