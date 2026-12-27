# Contributing to ODEProbe.jl

Thank you for contributing to `ODEProbe.jl`!

## Guidelines

1. **Zero external dependencies:** Use only Julia standard libraries (`LinearAlgebra`, `Printf`, `Test`).
2. **Numerical accuracy:** Document Butcher tableaus, stability properties, and reference formulas (e.g., Hairer, Nørsett & Wanner).
3. **Tests:** Add focused assertions in `test/runtests.jl` verifying order of accuracy, stability, invariants, and error handling.
4. **Local verification:** Run `julia --project=. -e 'using Pkg; Pkg.test()'` where Julia is installed. Never fabricate test output.
