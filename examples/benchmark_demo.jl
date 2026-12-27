using Printf
using ODEProbe

println("=== 1. Empirical Convergence Order on Exponential Decay ===")
prob_exp = exponential_decay(lambda = -1.0, u0 = [1.0], tspan = (0.0, 2.0))
dts = [0.2, 0.1, 0.05, 0.025]
for s in (ForwardEuler(), RK4(), BackwardEuler())
    r = convergence_order(prob_exp, s; dts = dts)
    @printf("%-15s | slope = %.4f | R^2 = %.6f\n", r.solver_name, r.estimated_order, r.r_squared)
end

println("\n=== 2. Solver Benchmark on Harmonic Oscillator ===")
prob_ho = harmonic_oscillator(omega = 1.0, u0 = [1.0, 0.0], tspan = (0.0, 10.0))
entries = run_benchmark(
    prob_ho,
    [
        (ForwardEuler(), 0.02),
        (RK4(), 0.1),
        (DormandPrince45(rtol = 1e-7, atol = 1e-10), nothing),
        (BackwardEuler(), 0.02),
    ],
)
print(format_benchmark_table(entries))

println("\n=== 3. Energy Conservation Drift ===")
sol_rk4 = solve(prob_ho, RK4(); dt = 0.05)
drift = energy_drift(prob_ho, sol_rk4)
@printf("RK4 (dt=0.05) max rel drift = %.3e | final rel drift = %.3e\n",
        drift.max_rel_drift, drift.final_rel_drift)

println("\n=== 4. Stiffness Report on Coupled Stiff Linear Pair ===")
prob_stiff = stiff_linear_pair(lambda_fast = -1000.0, lambda_slow = -1.0)
sr = stiffness_report(prob_stiff)
@printf("spectral_radius = %.2f | stiffness_ratio = %.2f | euler_dt_limit = %.5f | is_stiff = %s\n",
        sr.spectral_radius, sr.stiffness_ratio, sr.explicit_euler_dt_limit, string(sr.is_stiff))

sol_be = solve(prob_stiff, BackwardEuler(); dt = 0.05)
@printf("BackwardEuler(dt=0.05) final error = %.3e (njac = %d)\n",
        maximum(abs.(sol_be.u[end] .- prob_stiff.exact(1.0))), sol_be.njac)
