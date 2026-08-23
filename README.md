# AI-Powered Topological Optimization

An end-to-end structural design system: classical SIMP physics, three AI
components layered on top, and the manufacturing constraints, failure
criteria and QA gates that decide whether a result can actually be built.

```mermaid
flowchart LR
    subgraph Physics
        A[design case library] -->|SIMP FEM| B[multi-load / self-weight solve]
        B --> C[adjoint sensitivities]
        C --> D[OC / mirror descent]
        D --> E[stress + manufacturing constraints]
    end
    subgraph Learning
        E --> F[design dataset]
        F --> G[conditional VAE manifold]
        G --> H[REINFORCE in latent space]
        H --> I[decoded design]
        I -->|warm-start polish| E
    end
    E --> J[QA audit: connectivity,<br/>length scale, overhang, stress]
```

## What is here

| module | what it does |
|---|---|
| `fem` | SIMP core: multi-load cases, worst-case (KS) aggregation, design-dependent self-weight, passive regions, symmetry, adjoint sensitivities, rank-deficiency detection |
| `stress` | von Mises recovery, qp-relaxed interpolation, P-norm aggregation with exact adjoints, stress-constrained optimization |
| `manufacturing` | Heaviside projection with β-continuation, robust eroded/intermediate/dilated length scale, morphological feature measurement, AM overhang audit |
| `optim` | filter→projection→passive parameterization, mirror descent for non-monotone objectives, augmented Lagrangian for hard constraints |
| `loads` | design-case library: cantilever, MBB, Michell, bridge, L-bracket, bearing bracket, multi-load cantilever |
| `validate` | connectivity and floating material, grey content, checkerboard, mesh convergence, pre-flight and manufacturability audits |
| `vae` / `policy` / `data` / `pinn` | conditional VAE over designs, REINFORCE latent search, dataset generation, deep-energy-method PINN surrogate |
| `pinn_opt` | FEM-free topology optimization: density and displacement network trained jointly, no stiffness matrix ever assembled during the design loop |

## Why this shape

**Compliance is not a failure criterion.** A minimum-compliance L-bracket
keeps a sharp re-entrant corner with a stress singularity in it: stiff on
paper, cracked in service. `stress` adds von Mises recovery with qp
relaxation (σ ~ ρ^q, q < p) so vanishing material relaxes its stress to zero
instead of producing the singularity that makes the feasible set degenerate,
then aggregates thousands of local constraints into one differentiable
P-norm with exact adjoints.

**A design tuned for one load can be a mechanism under another.** Worst-case
(Kreisselmeier–Steinhauser) aggregation over simultaneous load cases is what
makes a structure robust rather than merely good on average.

**Grey material is not a structure.** Density filtering buys mesh
independence at the cost of a grey transition band that has no manufacturing
meaning. Heaviside projection with β-continuation removes it; the robust
three-field formulation additionally scores every design as if erosion had
already eaten its thinnest members, which is what imposes a real minimum
length scale.

**Stress and self-weight break Optimality Criteria.** Both make the objective
non-monotone in density — adding material can raise peak stress and always
adds dead load. `optim.mirror_descent` is an exponentiated-gradient step with
backtracking that handles either sign natively.

**The gradient doesn't have to come from an adjoint FEM solve.** Everywhere
else, the design-update gradient comes from assembling K(rho), factorizing,
and solving twice. `pinn_opt` replaces both linear solves with a neural
network: a displacement net is trained toward equilibrium for the current
density by minimizing potential energy (the same Deep Energy Method `pinn`
uses), then an envelope-theorem gradient of that energy — differentiating
through the frozen, near-equilibrium net — drives the density update. FEM
never appears inside the loop; it is used only to check the answer.

**The VAE has to know what job it is doing.** An unconditional model learns
"structures that look like the training set", so an unseen boundary-condition
family lands off-manifold. Conditioning on a case descriptor (load position
and direction, volume budget, family, passive fractions) makes the latent
code mean *which structure, given this job*.

## Verified results

All numbers below are produced by the CLI in this repository.

### Formulation comparison — `python -m topopt benchmark`

48×32 mesh, rmin 2.0, 60 iterations. `vs` is compliance relative to plain SIMP.

| case | plain | heaviside | robust |
|---|---|---|---|
| cantilever | 54.31 · 19.2% grey · pass | 47.09 · **0.87×** · 1.0% grey | 47.52 · 0.87× · 1.3% grey |
| MBB | 49.90 · 21.4% grey · pass | 44.99 · **0.90×** · 1.1% grey | 45.55 · 0.91× · 1.3% grey |
| Michell | 88.67 · 31.7% grey · **FAIL** | 62.49 · **0.70×** · 1.9% grey | 63.83 · 0.72× · 2.1% grey |
| bridge | 5.45 · 20.0% grey · pass | 4.85 · **0.89×** · 1.8% grey | 4.94 · 0.91× · 0.9% grey |
| L-bracket | 91.65 · 25.4% grey · **FAIL** | 69.24 · **0.76×** · 1.1% grey | 69.85 · 0.76× · 1.2% grey |
| bearing bracket | 15.56 · 16.1% grey · pass | 13.77 · **0.88×** · 1.3% grey | 13.98 · 0.90× · 1.4% grey |
| multi-load | 89.62 · 37.5% grey · **FAIL** | 59.50 · **0.66×** · 5.0% grey | 74.19 · 0.83× · 2.2% grey |

Plain SIMP fails the QA audit on three of seven cases purely on grey content.
Projection is not a trade-off here — it is simultaneously **10–34% stiffer**
and manufacturable, because grey material is inefficient material.

### Worst-case loading

A cantilever optimized for a single downward load, evaluated on the same
part's three-case duty cycle:

| design | case 1 | case 2 (reversal) | case 3 (shear) |
|---|---|---|---|
| tuned on case 1 | 107.7 | **7.1 × 10⁹** | 1.6 × 10⁹ |
| worst-case (KS) | 132.2 | 147.8 | 21.8 |

The single-load design is a mechanism under reversal. KS aggregation is
verified to bracket the true maximum within ln(n)/ρ.

### Stress-constrained design — `python -m topopt stress`

L-bracket, 32×32, 40% volume:

| formulation | compliance | peak σ | limit met |
|---|---|---|---|
| minimum compliance | 91.58 | 1.465 | — |
| σ ≤ 0.95 σ₀ | 90.48 | 1.386 | yes |
| σ ≤ 0.85 σ₀ | 93.05 | 1.139 | yes |
| σ ≤ 0.75 σ₀ | 94.32 | 1.105 | **no** — infeasible at this volume |

A 22% reduction in peak stress for 1.6% compliance. The tightest allowable is
reported as unmet rather than quietly presented as achieved.

### Mesh independence — `python -m topopt mesh`

| mesh | rmin ∝ domain | rmin fixed at 1.5 elements |
|---|---|---|
| 24×12 | 127.59 | 127.59 |
| 48×24 | 125.40 | 102.90 |
| 96×48 | 126.67 | 92.71 |

Tying the filter radius to the domain converges within 2%. Pinning it in
elements lets members thin without limit, so compliance keeps falling and
never converges — the classic mesh-dependence failure, reproduced here as a
regression test.

### Learned pipeline — `python -m topopt run --case bracket`

| design | compliance | physics iterations |
|---|---|---|
| uniform density | 228.8 | — |
| cVAE + policy decoded | 56.9 | 0 |
| + projected SIMP polish | **32.9** | 20 |
| classical SIMP from scratch | 38.1 | 68 |

The learned pipeline reaches a 14% better design in under a third of the
solver iterations, and passes the full QA audit (connected, no floating
material, 4.8% grey, load path intact).

### FEM-free optimization — `python -m topopt deep`

16×8 cantilever, 40% volume, no stiffness matrix assembled during the design
loop. FEM is used only to independently recheck the finished design:

| design | FEM-rechecked compliance |
|---|---|
| uniform density | 625.5 |
| PINN-in-the-loop (this module) | 320–365 (42–49% below uniform, across 4 seeds) |
| SIMP optimum (162.8) | 2.0–2.3× |

It reliably finds real structure — a recognizable cantilever topology with
material along the top and bottom edges and diagonal bracing, the same
qualitative shape SIMP finds — using only a neural network as the physics
engine. It is not competitive with SIMP (which is both exact and ~100×
faster at this mesh size); see the module docstring and Limitations for why
this is a demonstration, not the production path.

## Quickstart

```bash
pip install -r requirements.txt && pip install -e .

python -m topopt --quick                    # ~3 min end-to-end smoke run
python -m topopt run --case bracket         # learned pipeline on any case
python -m topopt benchmark                  # formulation comparison table
python -m topopt stress --case l_bracket    # stiffness vs stress allowable
python -m topopt mesh --sizes 24 48 96      # mesh-convergence study
python -m topopt deep --nelx 16 --nely 8    # FEM-free PINN-in-the-loop design
pytest -q                                   # 159 tests
```

Library use:

```python
from topopt import build_case, simp, audit
from topopt.manufacturing import RobustProjection

case = build_case("bracket", nelx=64, nely=48)
x, c, _ = simp(case.problem, case.volfrac, rmin=2.0,
               projection=RobustProjection(delta_eta=0.15),
               passive_solid=case.passive_solid,
               passive_void=case.passive_void)
print(audit(case.problem, x, volfrac=case.volfrac))
```

## Verification

Every physics claim is pinned by a test.

- **Adjoints vs finite differences** — compliance (single load, multi-load,
  self-weight) and the stress P-norm adjoint, all to ≤2×10⁻³ relative error.
  The self-weight case exercises the design-dependent `2(∂f/∂x)ᵀu` term that
  is easy to omit and hard to notice.
- **Element formulation** — the strain-displacement matrix recovers uniform
  strain fields exactly and annihilates all three rigid-body modes; the
  element stiffness matrix has exactly 5 non-zero eigenvalues.
- **Rank deficiency** — SuperLU factorizes a singular stiffness matrix
  happily and returns finite, enormous, entirely fictional displacements. A
  rank check on the LU factor catches it; the threshold is calibrated with
  four orders of margin on both sides and that calibration is itself a test.
- **Industrial edge cases** (39 tests) — under-constrained supports, NaN and
  out-of-range densities, one-element-thick and 60:1 aspect-ratio meshes,
  volume fractions from 2% to 99%, sub-element filter radii, loads inside
  keep-out zones, passive/volume conflicts, checkerboard formation and
  suppression, self-weight sign reversal, gravity-only structures, KS bounds,
  the stress singularity, and mesh (in)dependence.
- **QA gates** — connectivity through *thresholded* material (a load path of
  0.3-density elements is not a load path), floating-material fraction,
  grey content, checkerboard, minimum feature size, overhang.

Four bugs found by these tests during development, each now a named
regression test:

1. The volume **sensitivity** differentiated the objective field (eroded)
   while the volume **constraint** was written on the dilated field. On
   worst-case loading plus the robust formulation this diverged to a
   mechanism — compliance 7164 against 59 for the correct gradient.
2. `Parameterization.projection` had no type annotation, so `@dataclass`
   treated it as a class attribute and silently dropped it from `__init__`.
3. β-continuation moves the objective mid-run; the backtracking line search
   read every doubling as a bad step and shrank to the step floor, freezing
   the optimizer while the projection kept sharpening.
4. The PINN trained against a **fixed** quadrature rule, which makes the
   discretized energy unbounded below: the network learns displacement
   oscillations invisible at the sample points. Measured on an independent
   grid 16× denser, a net trained for 3000 steps carried **19× more strain
   energy than its own loss reported**, and compliance ran away from 41 to
   201 against a true value of 40. Resampling the quadrature every step fixes
   it — compliance now holds at 39–41 across seeds and 4000 steps. The
   original test passed only because 800 epochs happened to sample the
   trajectory as it passed through the right value.
5. `pinn_opt`'s design gradient differentiates the PINN's energy w.r.t. rho
   holding the network weights fixed. `_energy` internally rescales by
   `s = mean(E(rho))` for numerical conditioning and detaches `s` from
   autograd by default — correct when differentiating w.r.t. the network
   weights (where `s` genuinely doesn't depend on theta), silently wrong
   when differentiating w.r.t. rho (where it does): the dropped
   `pi_n * ds/drho` term flipped the gradient's sign almost everywhere and
   made the optimizer's own compliance estimate climb every single step.
   Caught by finite-differencing the gradient directly, not by the
   optimization outcome looking wrong (see #6 for why that outcome even
   looked plausible enough not to notice on its own).
6. The first fix for #5 (`differentiable_scale=True`) was necessary but not
   sufficient. `_energy` returns `pi_n = strain/s - work` — only the strain
   term is divided by `s`, so `pi_n * s` (the obvious way to "undo" the
   rescale) is **not** the true potential energy; it's off by a
   `work·(s - 1/s)`-shaped error that happened to still point in a
   compliance-reducing direction on the meshes tested, which is exactly what
   made it dangerous. The correct, FEM-validated quantity is `pi_n / s` — the
   same combination `CantileverPINN.compliance()` already used. A test that
   independently recomputed the optimizer's own reported compliance caught
   a 250× discrepancy immediately; the finite-difference check alone had
   passed, because it was self-consistently checking the wrong formula
   against itself.

## Limitations

- 2D plane stress on regular grids of unit square elements.
- The PINN surrogate is cantilever-only and validated on smooth density
  fields; it under-predicts compliance on near-binary designs, where strain
  concentrates in members thinner than a pointwise MLP resolves. Its
  quadrature must stay stochastic — a fixed rule makes the energy functional
  unbounded below (see bug 4 above), which is a property of the method, not a
  tuning choice.
- The stress P-norm is a smooth surrogate for the true maximum, conservative
  by at most n^(1/P); tight allowables can be infeasible at a given volume,
  and the CLI reports that rather than hiding it.
- The robust formulation's dilated-volume target is adapted heuristically. It
  is guaranteed to meet the budget (the final design is thresholded onto it)
  but is not guaranteed to be the optimum of the exact robust problem.
- Optimality Criteria and mirror descent are local methods; neither claims a
  global optimum.
- `pinn_opt`'s FEM-free optimizer is meaningfully worse than SIMP (2.0–2.3×
  its optimum in the case measured) and reliably beats only a uniform
  baseline, not a claim of competitive performance; it is a demonstration
  that the FEM-free approach finds real structure at all, not a replacement
  for `run_pipeline`.
