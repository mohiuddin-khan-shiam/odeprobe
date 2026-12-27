# ODEProbe.jl

Pure-Julia numerical ODE solver benchmark, empirical convergence-order verifier, and stiffness diagnostic toolkit. Uses **only Julia standard libraries** (`LinearAlgebra`, `Printf`, and `Test` for unit tests) — zero external dependencies.

## Verification Status

> **Status:** `NOT EXECUTED LOCALLY (SDK unavailable — CI-pending)`
>
> Julia is not installed on the authoring machine, so `Pkg.test()` was **not** executed locally. Source code, mathematical formulas, Newton-Jacobian sign conventions, and exact test assertions were carefully hand-audited; all Dormand-Prince 5(4) Butcher tableau row sums and order conditions (orders 1–5 for `b`, orders 1–4 for `bhat`) were independently verified numerically to ~2.2e-16. Full CI execution is configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Features

- **Solvers (`src/solvers.jl`):**
  - `ForwardEuler()` — explicit 1st-order Euler method.
  - `RK4()` — classical explicit 4th-order Runge-Kutta method.
  - `DormandPrince45(; rtol, atol, ...)` — adaptive embedded 5(4) Runge-Kutta solver (DOPRI5) with FSAL stage reuse and Hairer-Nørsett-Wanner RMS error scaling.
  - `BackwardEuler(; newton_tol, max_iter, fd_eps)` — implicit L-stable Backward Euler with forward finite-difference Jacobian and Newton solve.
- **Diagnostics (`src/diagnostics.jl`):**
  - `finite_diff_jacobian(f, t, u)` — forward finite-difference Jacobian approximation.
  - `stiffness_report(prob; t, u, threshold)` — eigenvalue spectrum, spectral radius, stiffness ratio, and explicit Forward Euler stability limit $-2\,\mathrm{Re}(\lambda)/|\lambda|^2$.
  - `convergence_order(prob, solver; dts)` — pairwise Richardson orders and log-log OLS slope with $R^2$.
  - `energy_drift(prob, sol)` — absolute and relative drift along trajectories for conserved invariants / Hamiltonians.
- **Canonical Test Problems (`src/problems.jl`):**
  - `exponential_decay`, `harmonic_oscillator` (with exact Hamiltonian), `van_der_pol` (non-stiff & stiff), `stiff_linear_pair` (coupled with exact analytical solution), `lotka_volterra` (with exact first integral), and `robertson_like` (with mass-conservation invariant).
- **Benchmarking (`src/benchmark.jl`):**
  - `run_benchmark(prob, configs)` and `format_benchmark_table(entries)` producing aligned Markdown comparison tables with wall-clock timing, RHS/Jacobian counts, accepted/rejected steps, and errors.

## Usage

```julia
using Pkg
Pkg.activate(".")
Pkg.test() # Runs test/runtests.jl using stdlib Test
```

Run the demo script:

```bash
julia --project=. examples/benchmark_demo.jl
```

## Quick Example

```julia
using ODEProbe

prob = stiff_linear_pair(lambda_fast = -1000.0, lambda_slow = -1.0)
report = stiffness_report(prob)
sol_be = solve(prob, BackwardEuler(); dt = 0.05)

prob_exp = exponential_decay()
order_rk4 = convergence_order(prob_exp, RK4(); dts = [0.2, 0.1, 0.05, 0.025])
```

## Layout

```text
odeprobe/
├── Project.toml
├── LICENSE
├── src/
│   ├── ODEProbe.jl
│   ├── types.jl
│   ├── problems.jl
│   ├── solvers.jl
│   ├── diagnostics.jl
│   └── benchmark.jl
├── test/
│   └── runtests.jl
├── examples/
│   └── benchmark_demo.jl
└── .github/
    └── workflows/{ci.yml,maintenance.yml}
```

## License

MIT License — Copyright (c) 2026 S. M. Mohiuddin Khan Shiam.
