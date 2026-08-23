"""AI-powered topological optimization.

Physics and optimization
  fem            SIMP finite-element core: multi-load, self-weight, passive
                 regions, symmetry, adjoint sensitivities, OC optimizer
  optim          design parameterization + mirror descent for non-monotone
                 objectives, and an augmented Lagrangian for hard constraints
  stress         von Mises recovery, qp relaxation, P-norm aggregation with
                 exact adjoints, stress-constrained optimization
  manufacturing  Heaviside projection, robust minimum length scale, AM
                 overhang audit, morphological feature measurement
  loads          industrial design-case library (bracket, bridge, L-bracket,
                 MBB, Michell, multi-load cantilever)
  validate       connectivity, floating material, grey content, checkerboard,
                 mesh convergence, pre-flight and manufacturability audits

Learning
  data           dataset generation across randomized case families
  vae            convolutional VAE and conditional VAE over density fields
  policy         REINFORCE latent-space optimizer against FEM reward
  pinn           deep-energy-method PINN displacement surrogate
  pinn_opt       FEM-free topology optimization: density + displacement
                 network trained jointly, no stiffness matrix in the loop
  pipeline       end-to-end orchestration and CLI
"""
from .fem import (Problem, SingularStructureError, cantilever, mbb, simp,
                  to_flat, to_img)
from .loads import DesignCase, build_case, CASES
from .manufacturing import HeavisideProjection, RobustProjection
from .optim import Parameterization, mirror_descent
from .pinn_opt import PINNOptResult
from .pinn_opt import optimize as pinn_optimize
from .pipeline import run_benchmark, run_deep_study, run_pipeline, run_stress_study
from .stress import pnorm_stress, stress_summary, von_mises
from .validate import audit, preflight

__version__ = "0.3.0"
__all__ = [
    "Problem", "SingularStructureError", "cantilever", "mbb", "simp",
    "to_flat", "to_img", "DesignCase", "build_case", "CASES",
    "HeavisideProjection", "RobustProjection", "Parameterization",
    "mirror_descent", "pnorm_stress", "stress_summary", "von_mises",
    "audit", "preflight", "run_pipeline", "run_benchmark", "run_stress_study",
    "run_deep_study", "pinn_optimize", "PINNOptResult",
]
