"""Manufacturability: length scale, projection, and build-direction checks.

Density filtering alone buys mesh-independence at the price of a grey
transition band, and nothing in a compliance objective prevents members one
element wide. Neither survives contact with a machine shop. This module adds

  * Heaviside projection with beta continuation — crisp 0/1 boundaries,
  * the robust eroded/intermediate/dilated formulation, which imposes a real
    minimum length scale by making the design pay for features that vanish
    under erosion,
  * morphological measurement of the achieved length scale, and
  * an additive-manufacturing overhang audit against the 45-degree rule.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def heaviside(xt: np.ndarray, beta: float, eta: float) -> np.ndarray:
    """Smoothed Heaviside projection about threshold eta."""
    den = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    return (np.tanh(beta * eta) + np.tanh(beta * (xt - eta))) / den


def dheaviside(xt: np.ndarray, beta: float, eta: float) -> np.ndarray:
    den = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    return beta * (1.0 - np.tanh(beta * (xt - eta)) ** 2) / den


class HeavisideProjection:
    """Single-threshold projection with beta continuation.

    Continuation matters: starting at a high beta freezes the topology before
    the optimizer has found one, so beta doubles on a schedule instead.
    """

    def __init__(self, beta0: float = 1.0, beta_max: float = 16.0,
                 eta: float = 0.5, double_every: int = 15):
        self.beta0, self.beta_max = beta0, beta_max
        self.eta, self.double_every = eta, double_every

    def beta(self, it: int) -> float:
        return float(min(self.beta_max, self.beta0 * 2 ** (it // self.double_every)))

    def fields(self, xt, it):
        b = self.beta(it)
        return [(heaviside(xt, b, self.eta), dheaviside(xt, b, self.eta), 1.0)]

    def nominal(self, xt, it):
        return heaviside(xt, self.beta(it), self.eta)

    def constraint_field(self, xt, it):
        return self.nominal(xt, it)

    @property
    def constraint_index(self) -> int:
        """Which entry of `fields` the volume constraint binds on."""
        return 0

    def volume_target(self, volfrac, fields, x):
        return volfrac


class RobustProjection:
    """Eroded / intermediate / dilated three-field formulation.

    The objective is the WORST of the three projections, so a member thin
    enough to disappear under erosion is scored as if it were absent — which
    is exactly what happens when the machine misses tolerance. The volume
    constraint acts on the dilated field, with its target rescaled each
    iteration so the shipped (intermediate) design lands on the budget.

    Reference behaviour: Wang, Lazarov & Sigmund (2011).
    """

    def __init__(self, delta_eta: float = 0.1, beta0: float = 1.0,
                 beta_max: float = 16.0, double_every: int = 15,
                 damping: float = 0.5):
        self.d, self.beta0, self.beta_max = delta_eta, beta0, beta_max
        self.double_every, self.damping = double_every, damping
        self.eta_dil, self.eta_int, self.eta_ero = 0.5 - self.d, 0.5, 0.5 + self.d
        self._target = None

    def beta(self, it: int) -> float:
        return float(min(self.beta_max, self.beta0 * 2 ** (it // self.double_every)))

    def fields(self, xt, it):
        b = self.beta(it)
        out = []
        for eta in (self.eta_ero, self.eta_int, self.eta_dil):
            out.append((heaviside(xt, b, eta), dheaviside(xt, b, eta), 1.0))
        self._last = [f[0] for f in out]
        self._last_it = it
        return out

    def nominal(self, xt, it):
        return heaviside(xt, self.beta(it), self.eta_int)

    def constraint_field(self, xt, it):
        return heaviside(xt, self.beta(it), self.eta_dil)

    @property
    def constraint_index(self) -> int:
        # fields() emits (eroded, intermediate, dilated); the volume constraint
        # binds on the DILATED field, so the volume SENSITIVITY must use the
        # dilated derivative too. Using the objective field's derivative here
        # (the eroded one, whenever erosion is worst) mismatches the constraint
        # against its own gradient and destabilizes the OC bisection.
        return 2

    def volume_target(self, volfrac, fields, x):
        """Adapt the dilated-volume target so the intermediate design lands
        on `volfrac` (the dilated field is always the fatter one)."""
        if self._target is None:
            self._target = volfrac
        v_int = float(np.mean(fields[1][0]))
        v_dil = float(np.mean(fields[2][0]))
        if v_int > 1e-9:
            ratio = np.clip(volfrac / v_int, 0.5, 2.0)
            new = np.clip(v_dil * ratio, 0.01, 1.0)
            self._target = float((1 - self.damping) * self._target
                                 + self.damping * new)
        return self._target


# ------------------------------------------------------- QA measurements

def _disk(r: float) -> np.ndarray:
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return np.hypot(xx, yy) <= r + 1e-9


def opening_survival(x: np.ndarray, radius: float, thresh: float = 0.5) -> float:
    """Fraction of solid area that survives a morphological opening.

    An opening removes anything narrower than the structuring element, so this
    is a direct read on whether members meet a width requirement.
    """
    mask = np.asarray(x) >= thresh
    if not mask.any():
        return 0.0
    se = _disk(radius)
    # border_value=1: material that runs off the analysis domain (a clamped
    # edge, a symmetry plane) continues in the real part, so the domain
    # boundary must not be eroded like a free surface.
    opened = ndimage.binary_dilation(
        ndimage.binary_erosion(mask, se, border_value=1), se)
    return float(opened.sum()) / float(mask.sum())


def min_feature_size(x: np.ndarray, thresh: float = 0.5,
                     survival: float = 0.95, rmax: float = 12.0) -> float:
    """Largest opening radius that keeps `survival` of the material.

    Reported in elements; the member width it implies is roughly twice this.
    Returns 0.0 for a design with single-element members.
    """
    best = 0.0
    r = 0.5
    while r <= rmax:
        if opening_survival(x, r, thresh) < survival:
            break
        best = r
        r += 0.5
    return best


def overhang_fraction(x: np.ndarray, thresh: float = 0.5,
                      build_dir: str = "up") -> float:
    """Fraction of solid elements violating the 45-degree self-support rule.

    build_dir "up" means the part is printed from the bottom of the image
    upward, so an element is supported when any of the three elements in the
    row beneath it is solid. Elements resting on the build plate are always
    supported.
    """
    mask = np.asarray(x) >= thresh
    if build_dir not in ("up", "down"):
        raise ValueError("build_dir must be 'up' or 'down'")
    m = mask if build_dir == "up" else mask[::-1]
    if not m.any():
        return 0.0
    below = np.zeros_like(m)
    prev = m[1:]                       # row below (image row index + 1)
    support = prev.copy()
    support[:, 1:] |= prev[:, :-1]
    support[:, :-1] |= prev[:, 1:]
    below[:-1] = support
    below[-1] = True                   # sitting on the build plate
    unsupported = m & ~below
    return float(unsupported.sum()) / float(m.sum())


def apply_symmetry(x: np.ndarray, mode: str) -> np.ndarray:
    """Mirror a density image; "x" is left-right, "y" is top-bottom."""
    out = np.asarray(x, dtype=float).copy()
    if "x" in mode:
        out = 0.5 * (out + out[:, ::-1])
    if "y" in mode:
        out = 0.5 * (out + out[::-1, :])
    return out
