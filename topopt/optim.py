"""Design parameterization and optimizers for general objectives.

Optimality Criteria is fast but assumes the objective decreases monotonically
as material is added. Stress aggregates and self-weight compliance both break
that assumption — adding material in the wrong place raises peak stress and
adds dead load — so OC either stalls or thrashes.

`mirror_descent` is an exponentiated-gradient (entropic mirror descent) step
with the same volume bisection. It handles sensitivities of either sign
natively, keeps densities strictly inside [0, 1] by construction, and needs no
move-limit tuning beyond a single step size.

`Parameterization` holds the filter -> projection -> passive/symmetry chain in
one place so every optimizer and objective differentiates through the same
mapping from design variables to the physical part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fem import density_filter, to_flat, to_img


@dataclass
class Parameterization:
    """Maps design variables x to the physical density field, with gradients."""
    nelx: int
    nely: int
    rmin: float = 1.5
    # NOTE: must carry an annotation — a bare `projection = None` is a class
    # attribute, not a dataclass field, and silently vanishes from __init__.
    projection: object = None
    passive_solid: np.ndarray | None = None
    passive_void: np.ndarray | None = None
    symmetry: str | None = None

    def __post_init__(self):
        self.nel = self.nelx * self.nely
        self.H, self.Hs = density_filter(self.nelx, self.nely, self.rmin)
        solid = (to_flat(self.passive_solid).astype(bool)
                 if self.passive_solid is not None
                 else np.zeros(self.nel, dtype=bool))
        void = (to_flat(self.passive_void).astype(bool)
                if self.passive_void is not None
                else np.zeros(self.nel, dtype=bool))
        if np.any(solid & void):
            raise ValueError("passive_solid and passive_void overlap")
        self.solid, self.void = solid, void
        self.lower = np.where(solid, 1.0, 0.0)
        self.upper = np.where(void, 0.0, 1.0)

    def constrain(self, x: np.ndarray) -> np.ndarray:
        """Apply symmetry, then passive bounds.

        Order matters and the choice is deliberate: a keep-out zone is a hard
        manufacturing requirement while symmetry is a preference, so when an
        ASYMMETRIC passive region conflicts with a symmetry request, the
        passive region wins and the result is not symmetric. Specify symmetric
        masks if you need both.
        """
        if self.symmetry:
            img = to_img(x, self.nelx, self.nely)
            if "x" in self.symmetry:
                img = 0.5 * (img + img[:, ::-1])
            if "y" in self.symmetry:
                img = 0.5 * (img + img[::-1, :])
            x = to_flat(img)
        return np.clip(x, self.lower, self.upper)

    def fields(self, x: np.ndarray, it: int):
        """[(physical field, d(physical)/d(filtered))] — several under the
        robust formulation, one otherwise."""
        xt = (self.H @ x) / self.Hs
        if self.projection is None:
            return [(np.clip(xt, self.lower, self.upper), np.ones_like(xt))]
        return [(np.clip(f, self.lower, self.upper), d)
                for f, d, _w in self.projection.fields(xt, it)]

    def nominal(self, x: np.ndarray, it: int) -> np.ndarray:
        xt = (self.H @ x) / self.Hs
        f = xt if self.projection is None else self.projection.nominal(xt, it)
        return np.clip(f, self.lower, self.upper)

    def chain(self, dJ_phys: np.ndarray, dproj: np.ndarray) -> np.ndarray:
        """Pull a physical-field gradient back to the design variables."""
        return self.H @ ((dJ_phys * dproj) / self.Hs)

    def volume(self, x: np.ndarray, it: int) -> float:
        xt = (self.H @ x) / self.Hs
        f = xt if self.projection is None \
            else self.projection.constraint_field(xt, it)
        return float(np.clip(f, self.lower, self.upper).mean())


def _bisect_volume(step_fn, volume_fn, volfrac, lo=-1e3, hi=1e3, tol=1e-4):
    """Find the multiplier that puts the step exactly on the volume budget."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if volume_fn(step_fn(mid)) > volfrac:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return step_fn(0.5 * (lo + hi))


def mirror_descent(objective, param: Parameterization, volfrac: float,
                   maxiter: int = 80, x0: np.ndarray | None = None,
                   step: float = 0.6, tol: float = 5e-4, callback=None,
                   on_iter=None, step_min: float = 1e-3):
    """Exponentiated-gradient descent under a volume constraint.

    objective(xphys_flat, it) -> (J, dJ/dxphys_flat). With several physical
    fields (robust formulation) the worst one drives the step, matching the
    worst-case philosophy of the robust formulation itself.

    The step size backtracks: a step that raises the objective is rejected,
    the design reverts, and the step halves. Stress aggregates need a step an
    order of magnitude smaller than compliance does, and a fixed step tuned
    for one silently oscillates on the other -- which looks exactly like a
    broken gradient. `on_iter` returning True resets the acceptance baseline,
    which an augmented-Lagrangian objective must do when it changes its
    multipliers (the objective itself moved, so a rise is not a bad step).
    """
    x = param.constrain(np.full(param.nel, volfrac) if x0 is None
                        else np.clip(np.asarray(x0, dtype=float).ravel(), 0, 1))
    history: list[float] = []
    best_J, best_x = np.inf, x.copy()
    step0, prev_beta = step, None
    for it in range(maxiter):
        # Beta continuation moves the objective just as an AL multiplier
        # update does. Without re-baselining, backtracking reads the jump as a
        # bad step and halves the step size at every doubling until the
        # optimizer is frozen while the projection keeps sharpening — the
        # design then converges to whatever the erosion left behind.
        beta_now = (param.projection.beta(it)
                    if param.projection is not None
                    and hasattr(param.projection, "beta") else None)
        if beta_now != prev_beta:
            best_J, step, prev_beta = np.inf, step0, beta_now
        fields = param.fields(x, it)
        vals, grads = [], []
        for xphys, dproj in fields:
            J, dJ = objective(xphys, it)
            vals.append(J)
            grads.append(param.chain(dJ, dproj))
        k = int(np.argmax(vals))
        J, g = vals[k], grads[k]
        history.append(J)
        if J > best_J and step > step_min:
            step *= 0.5
            x = best_x.copy()
            continue
        if J < best_J:
            best_J, best_x = J, x.copy()
        scale = float(np.sqrt(np.mean(g ** 2))) or 1.0
        gn = g / scale

        def stepper(lam, x=x, gn=gn):
            return param.constrain(
                np.clip(x * np.exp(-step * (gn + lam)), 1e-4, 1.0))

        target = volfrac
        if param.projection is not None:
            target = param.projection.volume_target(
                volfrac, [(f, d, 1.0) for f, d in fields], x)
        xnew = _bisect_volume(stepper, lambda v, _it=it: param.volume(v, _it),
                              target)
        change = float(np.abs(xnew - x).max())
        x = xnew
        if callback is not None:
            callback(it, to_img(param.nominal(x, it), param.nelx, param.nely), J)
        if on_iter is not None and on_iter(it, x):
            best_J = np.inf      # objective changed under us; re-baseline
        if change < tol and it > 15:
            break
    if best_J < np.inf and best_J <= (history[-1] if history else np.inf):
        x = best_x
    return param.nominal(x, maxiter), history, x


def compliance_objective(problem):
    """J = aggregated compliance; gradient on the physical field."""
    def obj(xphys, it=0):
        c, dc_img, _ = problem.solve(xphys)
        return float(c), to_flat(dc_img)
    return obj


class AugmentedLagrangian:
    """Bound a constraint h(x) <= 0 while minimizing an objective.

    A plain penalty either leaves the constraint violated (mu too small) or
    wrecks conditioning (mu too large). The multiplier update converges to the
    true constrained optimum with mu kept moderate, which is what makes a
    stress LIMIT (rather than a stress penalty) achievable.
    """

    def __init__(self, mu: float = 5.0, mu_max: float = 200.0,
                 growth: float = 1.4, update_every: int = 10):
        self.mu, self.mu_max, self.growth = mu, mu_max, growth
        self.update_every, self.lam = update_every, 0.0
        self.history: list[tuple[float, float]] = []

    def penalty(self, h: float) -> tuple[float, float]:
        """Value and dP/dh of the augmented term."""
        t = h + self.lam / self.mu
        if t <= 0:
            return -0.5 * self.lam ** 2 / self.mu, 0.0
        return 0.5 * self.mu * t ** 2 - 0.5 * self.lam ** 2 / self.mu, self.mu * t

    def update(self, it: int, h: float) -> bool:
        """Advance the multipliers; True when they moved."""
        if it > 0 and it % self.update_every == 0:
            self.lam = max(0.0, self.lam + self.mu * h)
            self.mu = min(self.mu * self.growth, self.mu_max)
            self.history.append((self.lam, self.mu))
            return True
        return False
