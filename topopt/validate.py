"""Design QA: the checks that decide whether a result may leave the office.

An optimizer reports a compliance number no matter what it produced. These
audits catch the failure modes that number hides — material floating free of
any support, a load with no path to ground, checkerboard patterns that are
numerical artefacts rather than structure, a design so grey that its stiffness
is fictional, and results that change when the mesh changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .fem import Problem, SingularStructureError, to_flat
from .manufacturing import min_feature_size, overhang_fraction

NEIGHBOURS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def components(x: np.ndarray, thresh: float = 0.5):
    """Label 4-connected solid regions. Returns (labels, count)."""
    mask = np.asarray(x) >= thresh
    labels, n = ndimage.label(mask, structure=NEIGHBOURS4)
    return labels, int(n)


def _element_nodes(problem: Problem) -> np.ndarray:
    """(nel, 4) node indices per element."""
    return problem.edofMat[:, 0::2] // 2


def _elements_touching(problem: Problem, node_ids: np.ndarray) -> np.ndarray:
    en = _element_nodes(problem)
    want = np.isin(en, node_ids).any(axis=1)
    return np.nonzero(want)[0]


def support_and_load_elements(problem: Problem):
    """Element indices adjacent to a support and to a load."""
    sup_nodes = np.unique(problem.fixed // 2)
    load_nodes = np.unique(np.nonzero(np.abs(problem.F).sum(axis=1))[0]) // 2
    return (_elements_touching(problem, sup_nodes),
            _elements_touching(problem, load_nodes))


def connectivity_report(problem: Problem, x: np.ndarray,
                        thresh: float = 0.5) -> dict:
    """Is every load actually connected to ground through solid material?

    A SIMP design can score well while the load path runs through elements at
    density 0.3 that a manufacturer will round to zero. Thresholding first and
    testing connectivity afterwards is the only honest check.
    """
    labels, n = components(x, thresh)
    flat = to_flat(labels)
    sup_el, load_el = support_and_load_elements(problem)
    grounded = set(int(v) for v in flat[sup_el] if v > 0)
    load_labels = set(int(v) for v in flat[load_el] if v > 0)
    solid = flat > 0
    total = int(solid.sum())
    floating = 0
    if total:
        keep = np.isin(flat, list(grounded)) if grounded else np.zeros_like(solid)
        floating = int((solid & ~keep).sum())
    unloaded = [e for e in load_el if flat[e] == 0]
    return {
        "n_components": n,
        "load_path_ok": bool(load_labels and load_labels <= grounded
                             and not unloaded),
        "floating_fraction": (floating / total) if total else 0.0,
        "unsupported_load_elements": len(unloaded),
    }


def discreteness(x: np.ndarray) -> float:
    """Non-discreteness measure Mnd (%), 0 = pure black/white.

    Mnd = sum(4 rho (1 - rho)) / n * 100 — the standard grey-content metric.
    A design above ~20% is not a topology, it is a stiffness distribution.
    """
    r = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return float(4.0 * np.mean(r * (1.0 - r)) * 100.0)


def checkerboard_metric(x: np.ndarray) -> float:
    """Fraction of interior elements sitting in a true alternating pattern.

    Checkerboards are a well-known artificial-stiffness artefact of the
    bilinear displacement element, not a structure; a working filter drives
    this to 0.

    A checkerboard is a REPEATING pattern, so it is not enough for an element
    to differ from its four orthogonal neighbours: in a genuine checkerboard
    the diagonal neighbours share the centre's phase. Requiring that too is
    what separates the artefact from an isolated single-element feature, which
    a crisply projected design legitimately contains.
    """
    a = np.asarray(x, dtype=float)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    c = a[1:-1, 1:-1]
    orth = [a[:-2, 1:-1], a[2:, 1:-1], a[1:-1, :-2], a[1:-1, 2:]]
    diag = [a[:-2, :-2], a[:-2, 2:], a[2:, :-2], a[2:, 2:]]
    high = np.all([c - n > 0.5 for n in orth], axis=0) & \
        (np.sum([np.abs(c - d) < 0.5 for d in diag], axis=0) >= 2)
    low = np.all([n - c > 0.5 for n in orth], axis=0) & \
        (np.sum([np.abs(c - d) < 0.5 for d in diag], axis=0) >= 2)
    return float(np.mean(high | low))


@dataclass
class AuditReport:
    metrics: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def __str__(self) -> str:
        lines = [f"  {k:24s} {v:.4g}" if isinstance(v, float) else
                 f"  {k:24s} {v}" for k, v in self.metrics.items()]
        verdict = "PASS" if self.ok else "FAIL"
        lines.append(f"  {'verdict':24s} {verdict}")
        lines += [f"  ! {m}" for m in self.issues]
        return "\n".join(lines)


def audit(problem: Problem, x: np.ndarray, thresh: float = 0.5,
          volfrac: float | None = None, max_grey: float = 25.0,
          min_feature: float | None = None,
          max_overhang: float | None = None) -> AuditReport:
    """Full manufacturability + validity audit of a finished design."""
    x = np.asarray(x, dtype=float)
    conn = connectivity_report(problem, x, thresh)
    rep = AuditReport(metrics={
        "volume_fraction": float(x.mean()),
        "solid_fraction": float((x >= thresh).mean()),
        "grey_Mnd_percent": discreteness(x),
        "checkerboard": checkerboard_metric(x),
        "min_feature_elements": min_feature_size(x, thresh),
        "overhang_fraction": overhang_fraction(x, thresh),
        **conn,
    })
    if not conn["load_path_ok"]:
        rep.issues.append(
            "load path is not connected to any support at threshold "
            f"{thresh} — the reported compliance relies on grey material")
    if conn["floating_fraction"] > 0.01:
        rep.issues.append(
            f"{conn['floating_fraction']:.1%} of the material floats free of "
            "any support and cannot be manufactured as a single part")
    if rep.metrics["grey_Mnd_percent"] > max_grey:
        rep.issues.append(
            f"grey content {rep.metrics['grey_Mnd_percent']:.1f}% exceeds "
            f"{max_grey}% — apply Heaviside projection before manufacture")
    if rep.metrics["checkerboard"] > 0.001:
        rep.issues.append("checkerboard pattern detected — filter radius is "
                          "too small for this mesh")
    if volfrac is not None and rep.metrics["volume_fraction"] > volfrac + 0.02:
        rep.issues.append(
            f"volume {rep.metrics['volume_fraction']:.3f} exceeds the budget "
            f"{volfrac:.3f}")
    if min_feature is not None and rep.metrics["min_feature_elements"] < min_feature:
        rep.issues.append(
            f"minimum feature {rep.metrics['min_feature_elements']:.1f} el is "
            f"below the {min_feature:.1f} el process limit")
    if max_overhang is not None and rep.metrics["overhang_fraction"] > max_overhang:
        rep.issues.append(
            f"{rep.metrics['overhang_fraction']:.1%} of elements violate the "
            "45-degree self-support rule; supports or a re-orientation are "
            "needed")
    return rep


def preflight(case) -> AuditReport:
    """Validate a DesignCase BEFORE spending an optimization on it.

    Under-constrained supports and impossible volume budgets are cheap to
    detect here and expensive to discover after a long run.
    """
    rep = AuditReport()
    p = case.problem
    if np.abs(p.F).sum() == 0 and not p.gravity:
        rep.issues.append("no load applied")
    if p.fixed.size < 3:
        rep.issues.append(f"only {p.fixed.size} fixed dofs — a 2D body needs "
                          "at least 3 to remove all rigid-body modes")
    solid_frac = 0.0 if case.passive_solid is None else float(case.passive_solid.mean())
    if case.volfrac < solid_frac:
        rep.issues.append(f"volfrac {case.volfrac} is below the passive solid "
                          f"fraction {solid_frac:.3f}")
    try:
        c, _, _ = p.solve(np.full((p.nely, p.nelx), max(case.volfrac, 0.1)))
        rep.metrics["reference_compliance"] = float(c)
    except (SingularStructureError, ValueError) as exc:
        rep.issues.append(f"reference solve failed: {exc}")
    rep.metrics["n_load_cases"] = p.nload
    rep.metrics["passive_solid_fraction"] = solid_frac
    rep.metrics["passive_void_fraction"] = (
        0.0 if case.passive_void is None else float(case.passive_void.mean()))
    return rep


def mesh_convergence(case_builder, sizes=(24, 48, 96), volfrac: float = 0.4,
                     rmin_ratio: float = 0.04, maxiter: int = 60) -> list[dict]:
    """Refine the mesh with the filter radius tied to the DOMAIN, not the cell.

    With unit elements and a fixed aspect ratio the compliance of a given
    topology is mesh-invariant, so a converging compliance and a stable member
    count together demonstrate that the result is a structure rather than a
    discretization artefact. Holding `rmin` fixed in ELEMENTS instead is the
    classic mistake: members then get thinner forever as the mesh refines.
    """
    from .fem import simp
    out = []
    for n in sizes:
        case = case_builder(n)
        rmin = max(1.5, rmin_ratio * n)
        x, c, _ = simp(case.problem, volfrac, rmin=rmin, maxiter=maxiter,
                       passive_solid=case.passive_solid,
                       passive_void=case.passive_void, symmetry=case.symmetry)
        _, ncomp = components(x)
        out.append({"nelx": case.problem.nelx, "nely": case.problem.nely,
                    "rmin": rmin, "compliance": float(c),
                    "components": ncomp,
                    "min_feature_ratio": min_feature_size(x) / n,
                    "grey": discreteness(x)})
    return out
