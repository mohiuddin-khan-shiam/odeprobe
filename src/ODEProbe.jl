module ODEProbe

using LinearAlgebra
using Printf

include("types.jl")
include("problems.jl")
include("solvers.jl")
include("diagnostics.jl")
include("benchmark.jl")

export ODEProblem,
       ODESolution,
       AbstractSolver,
       ForwardEuler,
       RK4,
       DormandPrince45,
       BackwardEuler,
       ConvergenceResult,
       StiffnessReport,
       EnergyDriftReport,
       BenchmarkEntry,
       exponential_decay,
       harmonic_oscillator,
       van_der_pol,
       stiff_linear_pair,
       lotka_volterra,
       robertson_like,
       solve,
       dopri45_tableau,
       finite_diff_jacobian,
       stiffness_report,
       convergence_order,
       energy_drift,
       run_benchmark,
       format_benchmark_table

end # module ODEProbe
