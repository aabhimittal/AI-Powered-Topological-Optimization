# AI-Powered Topological Optimization

End-to-end structural design system combining three AI paradigms with a
classical finite-element core:

- **SIMP FEM** (`topopt/fem.py`) — vectorized 2D linear-elasticity solver
  with adjoint sensitivities and an Optimality-Criteria optimizer:
  ground-truth physics, baseline, dataset generator, and final polisher.
- **VAE** (`topopt/vae.py`) — convolutional variational autoencoder trained
  on SIMP solutions; ~32 latent dimensions span a manifold of good designs.
- **Policy gradients** (`topopt/policy.py`) — REINFORCE over the latent
  space with the (non-differentiable) FEM compliance as black-box reward.
- **PINN** (`topopt/pinn.py`) — deep-energy-method displacement surrogate:
  the loss is the total potential energy, so it trains with zero labeled
  data and cross-validates the physics stack (~2% vs FEM on smooth fields).

```mermaid
flowchart LR
    A[randomized load cases] -->|SIMP FEM| B[design dataset]
    B --> C[VAE: latent design manifold]
    C --> D[REINFORCE in latent space]
    E[new load case] --> D
    D -->|decode best z| F[near-optimal design]
    F -->|SIMP warm-start polish| G[final structure]
    G <-->|energy check| H[PINN surrogate]
```

## Why this decomposition

Direct topology optimization solves for thousands of coupled densities per
problem, from scratch, every time. Here the VAE amortizes that cost: it
compresses the space of *already-optimized* structures so a new load case
becomes a search over ~32 coordinates where every candidate decodes to a
structure-like design. Policy gradients handle that search because FEM
compliance is treated as a black-box reward — no differentiable physics
needed in the loop. A short SIMP warm-start then recovers crisp local
optimality that a decoder cannot guarantee.

## Results (quick mode, 32x16 cantilever, 40% volume)

| design | compliance |
|---|---|
| uniform density | 620.3 |
| VAE + policy decoded (no gradients through physics) | 131.9 |
| + 15 SIMP polish iterations | **111.6** |
| SIMP from scratch, 60 iterations | 112.3 |

The learned pipeline matches from-scratch SIMP with 4x fewer polish
iterations on an unseen load position.

## Quickstart

```bash
pip install -r requirements.txt
python -m topopt --quick          # ~2 min smoke run, writes results/
python -m topopt                  # full 64x32 run
python -m topopt --load-frac 0.6  # different target load case
pytest -q                         # 13 tests: FEM vs finite differences, etc.
```

Outputs land in `results/`: `designs.png` (side-by-side comparison),
`policy_curve.png`, `dataset.png`, `summary.json`, `results.npz`.

## Verification

- Adjoint sensitivities match finite differences to 1e-3 relative error.
- Element stiffness matrix has exactly 3 rigid-body modes.
- SIMP reproduces published 88-line benchmark behavior.
- PINN compliance agrees with a load-matched FEM problem to ~2% on smooth
  density fields (its documented validity range — a pointwise MLP cannot
  resolve strain concentrations of near-binary designs).

## Limitations

2D plane stress on regular grids; PINN geometry is cantilever-only; the
VAE generalizes across load positions/volume fractions of the family it
was trained on, not across boundary-condition families.
