"""End-to-end pipeline and command line interface.

Stages
  1. generate  run SIMP across randomized industrial cases (ground truth)
  2. learn     train a conditional VAE so ~32 latents span the design manifold
  3. search    REINFORCE over the latent space for a NEW case, conditioned on
               that case's descriptor, with FEM compliance as black-box reward
  4. polish    warm-start SIMP with Heaviside projection to recover crisp,
               locally optimal, manufacturable boundaries
  5. qualify   audit connectivity, length scale, overhang and stress, and
               compare against classical SIMP run from scratch
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import generate_conditioned_dataset
from .fem import simp, to_flat
from .loads import CASES, build_case
from .manufacturing import HeavisideProjection, RobustProjection, min_feature_size
from .optim import Parameterization
from .policy import case_reward, optimize_latent
from .stress import compliance_with_stress_limit, stress_summary
from .validate import audit, mesh_convergence, preflight
from .vae import train_cvae


def run_deep_study(nelx: int = 16, nely: int = 8, volfrac: float = 0.4,
                   load_frac: float = 1.0, rmin: float = 1.5,
                   outer_iters: int = 25, inner_epochs: int = 40,
                   warmup_epochs: int = 2000, seed: int = 0,
                   verbose: bool = True) -> dict:
    """Compare the FEM-free PINN-in-the-loop optimizer against uniform
    density and against SIMP's optimum on the same load case.

    This is the one CLI command that doesn't touch a stiffness matrix during
    the design loop itself -- topopt.pinn_opt trains a displacement network
    and the density field together, using an envelope-theorem gradient of
    the network's own energy. FEM is used here only to independently check
    the design it produces (see topopt.pinn_opt for why that separation
    matters and what it cost to get the gradient right).
    """
    from .pinn import matched_fem_problem
    from .pinn_opt import optimize as pinn_optimize

    log = print if verbose else (lambda *a, **k: None)
    log(f"Deep-energy-method topology optimization ({nelx}x{nely}, "
        f"volfrac={volfrac})...")
    res = pinn_optimize(nelx, nely, volfrac=volfrac, load_frac=load_frac,
                        rmin=rmin, outer_iters=outer_iters,
                        inner_epochs=inner_epochs, warmup_epochs=warmup_epochs,
                        seed=seed, verbose=verbose)
    problem = matched_fem_problem(res.pinn)
    density = np.clip(res.density, 1e-3, 1.0)
    c_opt, _, _ = problem.solve(density)
    c_uniform, _, _ = problem.solve(np.full((nely, nelx), volfrac))
    x_simp, c_simp, hist_simp = simp(problem, volfrac, rmin=rmin, maxiter=60)

    summary = {
        "compliance_uniform": float(c_uniform),
        "compliance_pinn_opt": float(c_opt),
        "compliance_simp": float(c_simp),
        "simp_iters": len(hist_simp),
        "pinn_opt_vs_uniform": float(c_opt / c_uniform),
        "pinn_opt_vs_simp": float(c_opt / c_simp),
        "volume": float(res.density.mean()),
    }
    log("\n=== FEM-rechecked comparison (never seen by the PINN optimizer) ===")
    log(f"  uniform density   c = {c_uniform:8.2f}")
    log(f"  PINN-opt (no FEM) c = {c_opt:8.2f}   "
        f"({100 * (1 - summary['pinn_opt_vs_uniform']):.0f}% below uniform, "
        f"{summary['pinn_opt_vs_simp']:.2f}x SIMP's optimum)")
    log(f"  SIMP optimum      c = {c_simp:8.2f}   ({len(hist_simp)} FEM solves)")
    return summary


def _case(name: str, nelx: int, nely: int, volfrac: float | None):
    kw = {"nelx": nelx, "nely": nely}
    if volfrac is not None:
        kw["volfrac"] = volfrac
    return build_case(name, **kw)


def run_pipeline(case_name: str = "cantilever", nelx: int = 64, nely: int = 32,
                 volfrac: float | None = 0.4, n_problems: int = 16,
                 vae_epochs: int = 150, policy_steps: int = 50,
                 polish_iters: int = 30, latent_dim: int = 32, rmin: float = 2.0,
                 seed: int = 0, outdir: str | None = None,
                 verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    case = _case(case_name, nelx, nely, volfrac)
    vf = case.volfrac

    log(f"[0/5] Pre-flight for '{case.name}'")
    pre = preflight(case)
    log(str(pre))
    if not pre.ok:
        raise ValueError(f"case '{case.name}' failed pre-flight: {pre.issues}")

    log("[1/5] Generating SIMP dataset across problem families...")
    designs, conds = generate_conditioned_dataset(
        nelx, nely, n_problems=n_problems, rmin=rmin, seed=seed, verbose=verbose)
    log(f"      {len(designs)} designs of shape ({nely}, {nelx})")

    log("[2/5] Training conditional VAE...")
    vae, vae_losses = train_cvae(designs, conds, latent_dim=latent_dim,
                                 epochs=vae_epochs, seed=seed, verbose=verbose)
    log(f"      final loss {vae_losses[-1]:.2f}")

    log(f"[3/5] Policy-gradient search conditioned on '{case.name}'...")
    c_ref, _, _ = case.problem.solve(np.full((nely, nelx), vf))
    result = optimize_latent(vae.decoder_for(case.descriptor()),
                             case_reward(case, c_ref), latent_dim,
                             steps=policy_steps, seed=seed, verbose=verbose)
    decoded = np.clip(result.best_design, 1e-3, 1.0)
    if case.passive_void is not None:
        decoded = np.where(case.passive_void, 0.0, decoded)
    if case.passive_solid is not None:
        decoded = np.where(case.passive_solid, 1.0, decoded)
    c_policy, _, _ = case.problem.solve(decoded)
    log(f"      decoded: c = {c_policy:.2f}, vol = {decoded.mean():.3f}")

    log("[4/5] SIMP polish with Heaviside projection...")
    x_final, c_final, _ = simp(
        case.problem, vf, rmin=rmin, maxiter=polish_iters, x0=decoded,
        projection=HeavisideProjection(beta0=2.0, double_every=8),
        passive_solid=case.passive_solid, passive_void=case.passive_void,
        symmetry=case.symmetry)

    log("[5/5] Baseline + qualification...")
    x_simp, c_simp, h_simp = simp(
        case.problem, vf, rmin=rmin, maxiter=80,
        passive_solid=case.passive_solid, passive_void=case.passive_void,
        symmetry=case.symmetry)
    rep = audit(case.problem, x_final, volfrac=vf)
    stress = stress_summary(case.problem, x_final)
    log("\n=== Audit ===\n" + str(rep))

    summary = {
        "case": case.name,
        "compliance_uniform": float(c_ref),
        "compliance_policy_decoded": float(c_policy),
        "compliance_pipeline_final": float(c_final),
        "compliance_simp_scratch": float(c_simp),
        "simp_scratch_iters": len(h_simp),
        "polish_iters": polish_iters,
        "volume_final": float(x_final.mean()),
        "audit_pass": rep.ok,
        **{f"audit_{k}": v for k, v in rep.metrics.items()},
        **{f"stress_{k}": v for k, v in stress.items()},
    }
    log("\n=== Summary ===")
    for k, v in summary.items():
        log(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(os.path.join(outdir, "results.npz"), final=x_final,
                            decoded=decoded, simp_baseline=x_simp,
                            dataset=designs, conds=conds)
        with open(os.path.join(outdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2, default=float)
        try:
            from .viz import save_report
            save_report(outdir, designs, result, x_final, x_simp, summary,
                        problem=case.problem)
        except ImportError:
            log("  (matplotlib not installed; skipping figures)")
        log(f"  artifacts written to {outdir}/")
    return summary


def run_benchmark(cases=("cantilever", "mbb", "michell", "bridge", "l_bracket",
                         "bracket", "multiload"),
                  nelx: int = 48, nely: int = 32, rmin: float = 2.0,
                  maxiter: int = 60, verbose: bool = True) -> list[dict]:
    """Classical / projected / robust / stress-limited across the case library.

    This is the table that says whether a formulation is worth using: what it
    costs in compliance, what it buys in length scale, stress and QA verdict.
    """
    log = print if verbose else (lambda *a, **k: None)
    rows = []
    for name in cases:
        kw = dict(nelx=nelx, nely=nely)
        if name in ("l_bracket",):
            kw = dict(nelx=nely, nely=nely)
        case = build_case(name, **kw)
        p, vf = case.problem, case.volfrac
        common = dict(passive_solid=case.passive_solid,
                      passive_void=case.passive_void, symmetry=case.symmetry)
        variants = {
            "plain": dict(projection=None),
            "heaviside": dict(projection=HeavisideProjection(double_every=10)),
            "robust": dict(projection=RobustProjection(delta_eta=0.15,
                                                       double_every=10)),
        }
        base = None
        for label, extra in variants.items():
            x, c, _ = simp(p, vf, rmin=rmin, maxiter=maxiter, **common, **extra)
            rep = audit(p, x, volfrac=vf)
            st = stress_summary(p, x)
            base = base if base is not None else c
            rows.append({"case": case.name, "variant": label,
                         "compliance": float(c), "vs_plain": float(c / base),
                         "volume": float(x.mean()),
                         "grey": rep.metrics["grey_Mnd_percent"],
                         "min_feature": rep.metrics["min_feature_elements"],
                         "overhang": rep.metrics["overhang_fraction"],
                         "peak_stress": st["peak_stress"],
                         "audit": "pass" if rep.ok else "FAIL"})
            log(f"  {case.name:24s} {label:10s} c={c:9.2f} "
                f"({c / base:4.2f}x) grey={rep.metrics['grey_Mnd_percent']:5.1f}% "
                f"minfeat={rep.metrics['min_feature_elements']:.1f} "
                f"sigma={st['peak_stress']:.2f} {'pass' if rep.ok else 'FAIL'}")
    return rows


def run_stress_study(case_name: str = "l_bracket", nelx: int = 48,
                     nely: int = 48, rmin: float = 2.0, maxiter: int = 80,
                     limits=(0.95, 0.85, 0.75), verbose: bool = True) -> list[dict]:
    """Trade stiffness against a hard stress allowable — the sign-off curve."""
    log = print if verbose else (lambda *a, **k: None)
    case = build_case(case_name, nelx=nelx, nely=nely)
    p, vf = case.problem, case.volfrac
    par = Parameterization(nelx, nely, rmin=rmin,
                           passive_solid=case.passive_solid,
                           passive_void=case.passive_void,
                           symmetry=case.symmetry)
    x0, c0, _ = simp(p, vf, rmin=rmin, maxiter=maxiter,
                     passive_solid=case.passive_solid,
                     passive_void=case.passive_void, symmetry=case.symmetry)
    s0 = stress_summary(p, x0)
    rows = [{"limit": None, "compliance": float(c0),
             "pnorm": s0["pnorm_stress"], "peak": s0["peak_stress"]}]
    log(f"  min-compliance      c={c0:8.2f}  pnorm={s0['pnorm_stress']:.3f}  "
        f"peak={s0['peak_stress']:.3f}")
    for frac in limits:
        lim = frac * s0["pnorm_stress"]
        x, _, _ = compliance_with_stress_limit(p, par, vf, lim, maxiter=maxiter,
                                               x0=to_flat(x0), c_ref=c0)
        c, _, _ = p.solve(x)
        s = stress_summary(p, x)
        met = s["pnorm_stress"] <= lim * 1.05
        rows.append({"limit": float(lim), "compliance": float(c),
                     "pnorm": s["pnorm_stress"], "peak": s["peak_stress"],
                     "limit_met": bool(met)})
        # Report misses rather than presenting the curve as if every allowable
        # were reachable: past some point the volume budget simply cannot
        # deliver the stress, and that is the answer the engineer needs.
        log(f"  limit {frac:4.2f}x sigma0  c={c:8.2f}  pnorm={s['pnorm_stress']:.3f}"
            f"  peak={s['peak_stress']:.3f}  (+{100 * (c / c0 - 1):.1f}% compliance)"
            f"  {'MET' if met else 'NOT MET (infeasible at this volume)'}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="topopt", description="AI-powered topological optimization")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="learned end-to-end pipeline (default)")
    r.add_argument("--case", default="cantilever", choices=sorted(CASES))
    r.add_argument("--nelx", type=int, default=64)
    r.add_argument("--nely", type=int, default=32)
    r.add_argument("--volfrac", type=float, default=0.4)
    r.add_argument("--rmin", type=float, default=2.0)
    r.add_argument("--out", default="results")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--quick", action="store_true",
                   help="small/fast settings for a smoke run (~3 min)")

    b = sub.add_parser("benchmark", help="formulation comparison table")
    b.add_argument("--nelx", type=int, default=48)
    b.add_argument("--nely", type=int, default=32)
    b.add_argument("--out", default=None)

    s = sub.add_parser("stress", help="stiffness vs stress-allowable study")
    s.add_argument("--case", default="l_bracket", choices=sorted(CASES))
    s.add_argument("--nelx", type=int, default=48)
    s.add_argument("--nely", type=int, default=48)

    m = sub.add_parser("mesh", help="mesh-convergence study")
    m.add_argument("--case", default="cantilever", choices=sorted(CASES))
    m.add_argument("--sizes", type=int, nargs="+", default=[24, 48, 96])
    m.add_argument("--rmin-ratio", type=float, default=0.06,
                   help="filter radius as a fraction of the domain; tying it "
                        "to the domain rather than the cell is what makes the "
                        "result mesh independent")

    d = sub.add_parser("deep", help="FEM-free PINN-in-the-loop optimization")
    d.add_argument("--nelx", type=int, default=16)
    d.add_argument("--nely", type=int, default=8)
    d.add_argument("--volfrac", type=float, default=0.4)
    d.add_argument("--seed", type=int, default=0)

    # Back-compatible: bare flags with no subcommand mean `run`.
    argv = list(argv) if argv is not None else None
    known = {"run", "benchmark", "stress", "mesh", "deep", "-h", "--help"}
    import sys
    raw = sys.argv[1:] if argv is None else argv
    if not raw or raw[0] not in known:
        raw = ["run", *raw]
    args = ap.parse_args(raw)

    if args.cmd == "benchmark":
        rows = run_benchmark(nelx=args.nelx, nely=args.nely)
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w") as fh:
                json.dump(rows, fh, indent=2)
        return rows
    if args.cmd == "stress":
        return run_stress_study(args.case, nelx=args.nelx, nely=args.nely)
    if args.cmd == "deep":
        return run_deep_study(nelx=args.nelx, nely=args.nely,
                              volfrac=args.volfrac, seed=args.seed)
    if args.cmd == "mesh":
        from .loads import CASES as _C
        builder = lambda n: _C[args.case](nelx=n, nely=max(8, n // 2))
        rows = mesh_convergence(builder, sizes=tuple(args.sizes),
                                rmin_ratio=args.rmin_ratio)
        for row in rows:
            print(f"  {row['nelx']}x{row['nely']} rmin={row['rmin']:.1f}  "
                  f"c={row['compliance']:.2f}  members={row['components']}  "
                  f"minfeat/n={row['min_feature_ratio']:.4f}  "
                  f"grey={row['grey']:.1f}%")
        return rows

    kw = dict(case_name=args.case, nelx=args.nelx, nely=args.nely,
              volfrac=args.volfrac, rmin=args.rmin, seed=args.seed,
              outdir=args.out)
    if args.quick:
        kw.update(nelx=32, nely=16, n_problems=6, vae_epochs=60,
                  policy_steps=20, polish_iters=20, rmin=1.5)
    return run_pipeline(**kw)


if __name__ == "__main__":
    main()
