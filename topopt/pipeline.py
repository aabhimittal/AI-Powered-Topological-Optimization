"""End-to-end pipeline: SIMP data -> VAE manifold -> policy search -> polish.

Stages
  1. generate: run classic SIMP on randomized load cases (ground truth data)
  2. learn:    train a VAE so ~32 latents span the manifold of good designs
  3. search:   REINFORCE over the latent space against FEM compliance for a
               NEW load case not seen during data generation
  4. polish:   warm-start SIMP from the best decoded design to recover
               crisp, locally optimal boundaries
  5. (report)  compare against from-scratch SIMP and a PINN energy check
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import generate_dataset
from .fem import cantilever, simp
from .pinn import CantileverPINN, matched_fem_problem
from .policy import compliance_reward, optimize_latent
from .vae import train_vae


def run_pipeline(nelx: int = 64, nely: int = 32, target_load_frac: float = 0.75,
                 volfrac: float = 0.4, n_problems: int = 12,
                 vae_epochs: int = 150, policy_steps: int = 50,
                 polish_iters: int = 25, latent_dim: int = 32,
                 pinn_epochs: int = 300, seed: int = 0, outdir: str | None = None,
                 verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)

    log("[1/5] Generating SIMP dataset...")
    designs = generate_dataset(nelx, nely, n_problems=n_problems, seed=seed,
                               verbose=verbose)
    log(f"      {len(designs)} designs of shape ({nely}, {nelx})")

    log("[2/5] Training VAE on the design manifold...")
    vae, vae_losses = train_vae(designs, latent_dim=latent_dim,
                                epochs=vae_epochs, seed=seed, verbose=verbose)
    log(f"      final loss {vae_losses[-1]:.2f}")

    log(f"[3/5] Policy-gradient search (target: cantilever load "
        f"@ {target_load_frac})...")
    problem = cantilever(nelx, nely, load_frac=target_load_frac)
    c_ref, _, _ = problem.solve(np.full((nely, nelx), volfrac))
    reward = compliance_reward(problem, volfrac, c_ref)
    result = optimize_latent(vae.decode, reward, latent_dim,
                             steps=policy_steps, seed=seed, verbose=verbose)
    c_policy, _, _ = problem.solve(np.clip(result.best_design, 1e-3, 1.0))
    log(f"      best decoded design: c = {c_policy:.2f}, "
        f"vol = {result.best_design.mean():.3f}")

    log("[4/5] SIMP polish from the decoded design...")
    x_final, c_final, _ = simp(problem, volfrac=volfrac, maxiter=polish_iters,
                               x0=result.best_design)

    log("[5/5] Baselines: from-scratch SIMP + PINN energy check...")
    x_simp, c_simp, h_simp = simp(problem, volfrac=volfrac, maxiter=60)
    # PINN cross-check on the smooth uniform field, against a FEM problem
    # with an identical distributed load (see matched_fem_problem's note on
    # why near-binary designs are out of the surrogate's validity range).
    pinn = CantileverPINN(nelx, nely, load_frac=target_load_frac, seed=seed)
    rho_uniform = np.full((nely, nelx), volfrac)
    pinn.fit(rho_uniform, epochs=pinn_epochs, lr=2e-3)
    c_pinn = pinn.compliance(rho_uniform)
    c_fem, _, _ = matched_fem_problem(pinn).solve(rho_uniform)

    summary = {
        "compliance_uniform": float(c_ref),
        "compliance_policy_decoded": float(c_policy),
        "compliance_pipeline_final": float(c_final),
        "compliance_simp_scratch": float(c_simp),
        "simp_scratch_iters": len(h_simp),
        "polish_iters": polish_iters,
        "pinn_compliance_estimate": float(c_pinn),
        "fem_compliance_check": float(c_fem),
        "volume_final": float(x_final.mean()),
    }
    log("\n=== Summary ===")
    for k, v in summary.items():
        log(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(os.path.join(outdir, "results.npz"),
                            final=x_final, decoded=result.best_design,
                            simp_baseline=x_simp, dataset=designs)
        with open(os.path.join(outdir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        try:
            from .viz import save_report
            save_report(outdir, designs, result, x_final, x_simp, summary)
        except ImportError:
            log("  (matplotlib not installed; skipping figures)")
        log(f"  artifacts written to {outdir}/")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI-powered topology optimization")
    ap.add_argument("--nelx", type=int, default=64)
    ap.add_argument("--nely", type=int, default=32)
    ap.add_argument("--volfrac", type=float, default=0.4)
    ap.add_argument("--load-frac", type=float, default=0.75,
                    help="height fraction of the target load (1 = bottom)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true",
                    help="small/fast settings for a smoke run (~2 min)")
    args = ap.parse_args(argv)
    kw = dict(nelx=args.nelx, nely=args.nely, volfrac=args.volfrac,
              target_load_frac=args.load_frac, seed=args.seed, outdir=args.out)
    if args.quick:
        kw.update(nelx=32, nely=16, n_problems=4, vae_epochs=60,
                  policy_steps=20, polish_iters=15, pinn_epochs=400)
    return run_pipeline(**kw)


if __name__ == "__main__":
    main()
