"""AI-powered topological optimization.

Modules
  fem      — SIMP finite-element ground truth + Optimality-Criteria baseline
  data     — dataset generation from randomized SIMP runs
  vae      — convolutional VAE over density fields (design manifold)
  policy   — REINFORCE latent-space optimizer against FEM reward
  pinn     — deep-energy-method PINN displacement surrogate
  pipeline — end-to-end orchestration and CLI
"""
from .fem import Problem, cantilever, mbb, simp
from .pipeline import run_pipeline

__version__ = "0.1.0"
__all__ = ["Problem", "cantilever", "mbb", "simp", "run_pipeline"]
