"""Report figures (requires matplotlib)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _imshow(ax, x, title, cmap="gray_r", vmin=0, vmax=1):
    im = ax.imshow(x, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def save_report(outdir, designs, policy_result, x_final, x_simp, summary,
                problem=None):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    _imshow(axes[0, 0], designs[-1], "dataset sample (SIMP)")
    _imshow(axes[0, 1], policy_result.best_design,
            f"cVAE + policy decoded (c={summary['compliance_policy_decoded']:.1f})")
    _imshow(axes[1, 0], x_final,
            f"pipeline final (c={summary['compliance_pipeline_final']:.1f})")
    _imshow(axes[1, 1], x_simp,
            f"SIMP from scratch (c={summary['compliance_simp_scratch']:.1f})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "designs.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(policy_result.reward_history)
    ax.set_xlabel("policy step")
    ax.set_ylabel("mean batch reward")
    ax.set_title("REINFORCE learning curve (conditioned latent space)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "policy_curve.png"), dpi=150)
    plt.close(fig)

    n = min(8, len(designs))
    idx = np.linspace(0, len(designs) - 1, n).astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(10, 3.2))
    for ax, i in zip(axes.ravel(), idx):
        _imshow(ax, designs[i], f"#{i}")
    fig.suptitle("training dataset (multi-family SIMP solutions)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "dataset.png"), dpi=150)
    plt.close(fig)

    if problem is not None:
        from .stress import von_mises
        sig = von_mises(problem, np.clip(x_final, 1e-3, 1.0))
        solid = x_final >= 0.5
        vmax = float(sig[solid].max()) if solid.any() else float(sig.max())
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        _imshow(axes[0], x_final, "final design")
        im = _imshow(axes[1], np.where(solid, sig, np.nan),
                     "von Mises stress (solid material)", cmap="inferno",
                     vmin=0, vmax=vmax)
        fig.colorbar(im, ax=axes[1], fraction=0.046)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "stress.png"), dpi=150)
        plt.close(fig)


def save_benchmark_table(outdir, rows):
    """Grouped bar chart of compliance by formulation."""
    cases = sorted({r["case"] for r in rows})
    variants = sorted({r["variant"] for r in rows})
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(cases)), 3.4))
    w = 0.8 / len(variants)
    for k, v in enumerate(variants):
        vals = [next((r["vs_plain"] for r in rows
                      if r["case"] == c and r["variant"] == v), np.nan)
                for c in cases]
        ax.bar(np.arange(len(cases)) + k * w, vals, w, label=v)
    ax.set_xticks(np.arange(len(cases)) + 0.4 - w / 2)
    ax.set_xticklabels(cases, rotation=20, ha="right", fontsize=8)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_ylabel("compliance / plain SIMP")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "benchmark.png"), dpi=150)
    plt.close(fig)
