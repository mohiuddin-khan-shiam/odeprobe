# PROJECT_IDENTITY.md

- **Project Name:** `ODEProbe` (`odeprobe`)
- **Language / Runtime:** Julia (>= 1.9)
- **Category:** Numerical ODE solver benchmarking, convergence-order verification & stiffness diagnostics
- **Author & Maintainer:** S. M. Mohiuddin Khan Shiam
- **License:** MIT (`2026 S. M. Mohiuddin Khan Shiam`)
- **Runtime Dependencies:** Julia stdlib only (`LinearAlgebra`, `Printf`)
- **Test Dependencies:** Julia stdlib only (`Test`)
- **Version:** `0.1.0`
- **UUID:** `cb24431d-ba70-4c89-a5da-dc5e7efd7a1c`
- **Local Verification Status:** `NOT EXECUTED LOCALLY (SDK unavailable — CI-pending)`
  - Julia is not installed on the authoring Windows machine.
  - All Dormand-Prince 5(4) Butcher tableau row sums and order conditions (orders 1–5) were independently verified numerically to ~2.22e-16 (1 ULP) using PowerShell.
  - Execution of `Pkg.test()` is configured in `.github/workflows/ci.yml`.
- **Git Status Policy:** Independent local repository (no remotes configured, not pushed).
