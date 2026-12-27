# Roadmap

## v0.1.0 (Current — CI-pending)
- Pure-stdlib solvers, diagnostics, canonical problems, benchmark table, `Test` suite, and GitHub Actions CI.

## v0.2.0 (Planned)
- Confirm CI green matrix across Julia 1.10 (LTS) and latest stable on Linux, macOS, and Windows.
- Add symplectic integrators (Velocity Verlet, Stormer-Verlet) for long-time Hamiltonian drift comparisons.
- Add implicit Trapezoidal / Crank-Nicolson and BDF2 solvers for higher-order stiff benchmarks.

## v0.3.0 (Planned)
- Optional dense output / cubic Hermite interpolation for `DormandPrince45`.
- CSV/JSON benchmark export helpers for reproducible paper tables.
