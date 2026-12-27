# Changelog

All notable changes to `ODEProbe.jl` will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-27

### Added
- Initial pure-Julia release using stdlib `LinearAlgebra` and `Printf` only (plus `Test` for tests).
- Solvers: `ForwardEuler`, `RK4`, `DormandPrince45` (exact DOPRI5 tableau with FSAL), and `BackwardEuler` (finite-difference Jacobian + Newton iteration).
- Diagnostics: `finite_diff_jacobian`, `stiffness_report`, `convergence_order`, and `energy_drift`.
- Canonical test problems: `exponential_decay`, `harmonic_oscillator`, `van_der_pol`, `stiff_linear_pair`, `lotka_volterra`, `robertson_like`.
- Benchmark runner and Markdown table formatter (`run_benchmark`, `format_benchmark_table`).
- Stdlib `Test` suite, demo example, and GitHub Actions CI workflows.
- Local verification note: `NOT EXECUTED LOCALLY (SDK unavailable — CI-pending)`.
