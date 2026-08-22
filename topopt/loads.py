"""Industrial design-case library.

A `DesignCase` bundles everything a real job needs: the load cases, the
volume budget, the regions the shop floor will not let the optimizer touch
(bolt holes, bearing pads, deck surfaces), any symmetry the part must keep,
and a fixed-length descriptor used to condition the generative model.

Geometry conventions follow `topopt.fem`: images are (nely, nelx) with row 0
at the TOP of the domain, node n = (nely + 1) * ix + iy with iy measured
downward from the top edge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fem import Problem

FAMILIES = ("cantilever", "mbb", "bridge", "l_bracket", "bracket", "michell")


def node_id(nelx: int, nely: int, ix: int, iy: int) -> int:
    """Node index from grid coordinates (ix from left, iy from top)."""
    if not (0 <= ix <= nelx and 0 <= iy <= nely):
        raise ValueError(f"node ({ix}, {iy}) is outside a {nelx}x{nely} mesh")
    return (nely + 1) * ix + iy


def dofs(nelx: int, nely: int, ix: int, iy: int) -> tuple[int, int]:
    n = node_id(nelx, nely, ix, iy)
    return 2 * n, 2 * n + 1


def disk_mask(nelx: int, nely: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Boolean (nely, nelx) mask of elements whose centre lies in a disk."""
    ex, ey = np.meshgrid(np.arange(nelx) + 0.5, np.arange(nely) + 0.5)
    return np.hypot(ex - cx, ey - cy) <= r


def annulus_mask(nelx: int, nely: int, cx: float, cy: float,
                 r_in: float, r_out: float) -> np.ndarray:
    return disk_mask(nelx, nely, cx, cy, r_out) & ~disk_mask(nelx, nely, cx, cy, r_in)


def edge_load(nelx: int, nely: int, nodes, fx: float = 0.0, fy: float = -1.0,
              total: bool = True) -> np.ndarray:
    """Force vector spreading a load over several nodes.

    total=True keeps the RESULTANT fixed as the mesh refines, which is what
    makes compliance comparable across mesh sizes; total=False treats
    (fx, fy) as a per-node value.
    """
    ndof = 2 * (nelx + 1) * (nely + 1)
    f = np.zeros(ndof)
    nodes = list(nodes)
    scale = 1.0 / len(nodes) if total else 1.0
    for ix, iy in nodes:
        dx, dy = dofs(nelx, nely, ix, iy)
        f[dx] += fx * scale
        f[dy] += fy * scale
    return f


@dataclass
class DesignCase:
    """A complete, self-describing optimization job."""
    problem: Problem
    volfrac: float = 0.4
    passive_solid: np.ndarray | None = None
    passive_void: np.ndarray | None = None
    symmetry: str | None = None
    family: str = "cantilever"
    rmin: float = 1.5
    meta: dict | None = None

    def __post_init__(self):
        p = self.problem
        for mask, label in ((self.passive_solid, "passive_solid"),
                            (self.passive_void, "passive_void")):
            if mask is not None and mask.shape != (p.nely, p.nelx):
                raise ValueError(f"{label} must have shape "
                                 f"({p.nely}, {p.nelx}), got {mask.shape}")
        if self.passive_void is not None:
            self._check_loads_supported()

    def _check_loads_supported(self):
        """A load applied inside a void region has no load path at all — the
        classic way an over-eager keep-out zone produces a nonsense design."""
        p, void = self.problem, self.passive_void
        loaded = np.unique(np.nonzero(np.abs(p.F).sum(axis=1))[0]) // 2
        if loaded.size == 0:
            return
        void_el = np.nonzero(void.T.ravel())[0]
        if void_el.size == 0:
            return
        live = np.setdiff1d(np.arange(p.nel), void_el)
        reachable = np.unique(p.edofMat[live] // 2)
        orphan = np.setdiff1d(loaded, reachable)
        if orphan.size:
            raise ValueError(
                f"case '{self.family}': load applied at node(s) "
                f"{orphan[:5].tolist()} that passive_void fully surrounds — "
                "no material may exist there, so the load cannot be carried.")

    @property
    def name(self) -> str:
        return self.problem.name

    def descriptor(self) -> np.ndarray:
        """Fixed-length conditioning vector for the generative model.

        [family one-hot | volfrac | load x,y (normalized) | load direction |
         gravity flag | number of load cases | passive fractions]
        """
        p = self.problem
        onehot = np.zeros(len(FAMILIES))
        onehot[FAMILIES.index(self.family)] = 1.0
        F = p.F.sum(axis=1)
        mag = np.abs(F)
        if mag.sum() > 0:
            node = np.argmax(mag[0::2] ** 2 + mag[1::2] ** 2)
            ix, iy = divmod(int(node), p.nely + 1)
            lx, ly = ix / p.nelx, iy / p.nely
            fx, fy = F[2 * node], F[2 * node + 1]
            norm = np.hypot(fx, fy) or 1.0
            dx, dy = fx / norm, fy / norm
        else:
            lx = ly = 0.5
            dx, dy = 0.0, -1.0
        return np.array([
            *onehot, self.volfrac, lx, ly, dx, dy,
            1.0 if p.gravity else 0.0, min(p.nload, 4) / 4.0,
            0.0 if self.passive_solid is None else float(self.passive_solid.mean()),
            0.0 if self.passive_void is None else float(self.passive_void.mean()),
        ], dtype=np.float32)


# family one-hot + volfrac, load x/y, direction x/y, gravity flag,
# load-case count, passive solid fraction, passive void fraction.
DESCRIPTOR_DIM = len(FAMILIES) + 9


# ------------------------------------------------------------------- cases

def cantilever_case(nelx=64, nely=32, load_frac=1.0, volfrac=0.4,
                    angle_deg=90.0, gravity=0.0) -> DesignCase:
    """Left edge clamped, resultant unit load on the right edge.

    angle_deg measures from +x, so 90 deg is straight down.
    """
    iy = int(round(np.clip(load_frac, 0, 1) * nely))
    th = np.deg2rad(angle_deg)
    f = edge_load(nelx, nely, [(nelx, iy)], fx=np.cos(th), fy=-np.sin(th))
    p = Problem(nelx, nely, np.arange(2 * (nely + 1)), f, gravity=gravity,
                name=f"cantilever@{load_frac:.2f}/{angle_deg:.0f}deg")
    return DesignCase(p, volfrac=volfrac, family="cantilever")


def mbb_case(nelx=64, nely=32, volfrac=0.5) -> DesignCase:
    ndof = 2 * (nelx + 1) * (nely + 1)
    fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2),
                       [2 * ((nely + 1) * (nelx + 1) - 1) + 1])
    f = np.zeros(ndof)
    f[1] = -1.0
    return DesignCase(Problem(nelx, nely, fixed, f, name="mbb"),
                      volfrac=volfrac, family="mbb")


def multiload_cantilever(nelx=64, nely=32, volfrac=0.4,
                         aggregate="ks") -> DesignCase:
    """Three load cases at the free end: down, up, and pure shear inward.

    A design tuned for the downward load alone is a two-bar truss that folds
    under load reversal; worst-case aggregation forces a topology that
    carries all three, which is what a real duty cycle demands.
    """
    cols = [
        edge_load(nelx, nely, [(nelx, nely)], fy=-1.0),
        edge_load(nelx, nely, [(nelx, 0)], fy=+1.0),
        edge_load(nelx, nely, [(nelx, nely // 2)], fx=-1.0, fy=0.0),
    ]
    p = Problem(nelx, nely, np.arange(2 * (nely + 1)), np.column_stack(cols),
                aggregate=aggregate, name=f"multiload-cantilever[{aggregate}]")
    return DesignCase(p, volfrac=volfrac, family="cantilever",
                      meta={"n_cases": 3})


def bridge(nelx=64, nely=32, volfrac=0.35, gravity=0.0) -> DesignCase:
    """Deck bridge: pinned at the bottom corners, traffic load on the deck.

    The top row is passive SOLID because the deck is a functional surface —
    the optimizer may design everything beneath it but may not delete it.
    """
    fixed = [*dofs(nelx, nely, 0, nely), *dofs(nelx, nely, nelx, nely)]
    deck = [(ix, 0) for ix in range(nelx + 1)]
    f = edge_load(nelx, nely, deck, fy=-1.0, total=True)
    p = Problem(nelx, nely, np.array(fixed), f, gravity=gravity, name="bridge")
    solid = np.zeros((nely, nelx), dtype=bool)
    solid[0, :] = True
    return DesignCase(p, volfrac=volfrac, passive_solid=solid, symmetry="x",
                      family="bridge")


def l_bracket(nelx=64, nely=64, volfrac=0.4, arm=0.5) -> DesignCase:
    """Canonical L-bracket: the standard stress-concentration benchmark.

    The re-entrant corner is a singular point for a compliance-only design —
    minimum-compliance SIMP happily leaves a sharp notch there that would
    crack in service. This case exists to be solved with `topopt.stress`.
    """
    cx, cy = int(nelx * arm), int(nely * arm)
    void = np.zeros((nely, nelx), dtype=bool)
    void[:cy, cx:] = True                      # top-right quadrant removed
    fixed = [d for ix in range(cx + 1) for d in dofs(nelx, nely, ix, 0)]
    f = edge_load(nelx, nely, [(nelx, cy + (nely - cy) // 2)], fy=-1.0)
    p = Problem(nelx, nely, np.array(fixed), f, name="l-bracket")
    return DesignCase(p, volfrac=volfrac, passive_void=void,
                      family="l_bracket", meta={"corner": (cy, cx)})


def bearing_bracket(nelx=64, nely=48, volfrac=0.4, gravity=0.0) -> DesignCase:
    """Machine bracket: bolted flange, bearing bore, and a cable clearance hole.

    Exercises passive solid AND passive void at once — the bore ring must
    survive (it is a machined seat) and the clearance hole must stay empty.
    """
    bore_c = (0.68 * nelx, 0.5 * nely)
    bore_r = max(3.0, 0.10 * min(nelx, nely))
    solid = annulus_mask(nelx, nely, *bore_c, bore_r, bore_r + 2.0)
    void = disk_mask(nelx, nely, *bore_c, bore_r)
    void |= disk_mask(nelx, nely, 0.30 * nelx, 0.22 * nely,
                      max(2.0, 0.06 * min(nelx, nely)))
    fixed = [d for iy in range(nely + 1) for d in dofs(nelx, nely, 0, iy)]
    # Seat the load on the machined ring itself, not on the bore centreline:
    # nodes strictly inside the clearance disk have no material to load.
    ring = [(int(round(bore_c[0])), int(round(bore_c[1] - bore_r - 1))),
            (int(round(bore_c[0])), int(round(bore_c[1] + bore_r + 1)))]
    f = edge_load(nelx, nely, ring, fy=-1.0, total=True)
    p = Problem(nelx, nely, np.array(fixed), f, gravity=gravity,
                name="bearing-bracket")
    return DesignCase(p, volfrac=volfrac, passive_solid=solid,
                      passive_void=void, family="bracket")


def michell(nelx=64, nely=32, volfrac=0.3) -> DesignCase:
    """Michell cantilever: both left corners pinned, central load at the right.

    Its optimal topology is known analytically, so it is the sanity benchmark
    for anything claiming to find good structures.
    """
    fixed = [*dofs(nelx, nely, 0, 0), *dofs(nelx, nely, 0, nely)]
    f = edge_load(nelx, nely, [(nelx, nely // 2)], fy=-1.0)
    p = Problem(nelx, nely, np.array(fixed), f, name="michell")
    return DesignCase(p, volfrac=volfrac, symmetry="y", family="michell")


CASES = {
    "cantilever": cantilever_case,
    "mbb": mbb_case,
    "multiload": multiload_cantilever,
    "bridge": bridge,
    "l_bracket": l_bracket,
    "bracket": bearing_bracket,
    "michell": michell,
}


def build_case(name: str, **kw) -> DesignCase:
    if name not in CASES:
        raise KeyError(f"unknown case {name!r}; available: {sorted(CASES)}")
    return CASES[name](**kw)
