"""Report figures (requires matplotlib)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _imshow(ax, x, title):
    ax.imshow(1 - x, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def save_report(outdir, designs, policy_result, x_final, x_simp, summary):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    _imshow(axes[0, 0], designs[-1], "dataset sample (SIMP)")
    _imshow(axes[0, 1], policy_result.best_design,
            f"policy+VAE decoded (c={summary['compliance_policy_decoded']:.1f})")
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
    ax.set_title("REINFORCE learning curve (latent space)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "policy_curve.png"), dpi=150)
    plt.close(fig)

    n = min(8, len(designs))
    idx = np.linspace(0, len(designs) - 1, n).astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(10, 3.2))
    for ax, i in zip(axes.ravel(), idx):
        _imshow(ax, designs[i], f"#{i}")
    fig.suptitle("training dataset (SIMP iterates + solutions)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "dataset.png"), dpi=150)
    plt.close(fig)
