using Test
using LinearAlgebra
using ODEProbe

@testset "ODEProbe.jl" begin
    @testset "Dormand-Prince 5(4) Butcher tableau exactness" begin
        tab = dopri45_tableau()
        c, A, b, bhat, e = tab.c, tab.A, tab.b, tab.bhat, tab.e

        # Row-sum conditions: sum_j A[i,j] == c[i]
        for i in 2:7
            @test isapprox(sum(A[i]), c[i]; atol = 1e-14)
        end

        # Order 1 & 2 conditions for both b (order 5) and bhat (order 4)
        @test isapprox(sum(b), 1.0; atol = 1e-14)
        @test isapprox(sum(b[i] * c[i] for i in 1:7), 0.5; atol = 1e-14)
        @test isapprox(sum(bhat), 1.0; atol = 1e-14)
        @test isapprox(sum(bhat[i] * c[i] for i in 1:7), 0.5; atol = 1e-14)

        # Error weights e = b - bhat sum to zero
        @test isapprox(sum(e), 0.0; atol = 1e-14)

        # Order 3 & 4 conditions for b
        Ac = [i == 1 ? 0.0 : sum(A[i][j] * c[j] for j in 1:(i - 1)) for i in 1:7]
        @test isapprox(sum(b[i] * c[i]^2 for i in 1:7), 1 / 3; atol = 1e-14)
        @test isapprox(sum(b[i] * Ac[i] for i in 1:7), 1 / 6; atol = 1e-14)
        @test isapprox(sum(b[i] * c[i]^3 for i in 1:7), 1 / 4; atol = 1e-14)
        @test isapprox(sum(b[i] * c[i] * Ac[i] for i in 1:7), 1 / 8; atol = 1e-14)

        # Order 5 condition sum b_i c_i^4 = 1/5
        @test isapprox(sum(b[i] * c[i]^4 for i in 1:7), 1 / 5; atol = 1e-14)
    end

    @testset "Convergence order verification (Euler ≈ 1, RK4 ≈ 4, BackwardEuler ≈ 1)" begin
        prob = exponential_decay(lambda = -1.0, u0 = [1.0], tspan = (0.0, 2.0))
        dts = [0.2, 0.1, 0.05, 0.025]

        res_fe = convergence_order(prob, ForwardEuler(); dts = dts)
        @test 0.85 <= res_fe.estimated_order <= 1.15
        @test res_fe.r_squared > 0.999

        res_rk4 = convergence_order(prob, RK4(); dts = dts)
        @test 3.85 <= res_rk4.estimated_order <= 4.15
        @test res_rk4.r_squared > 0.999

        res_be = convergence_order(prob, BackwardEuler(); dts = dts)
        @test 0.85 <= res_be.estimated_order <= 1.15
        @test res_be.r_squared > 0.999
    end

    @testset "Dormand-Prince RK45 adaptive tolerance accuracy" begin
        prob = harmonic_oscillator(omega = 2.0, u0 = [1.0, 0.0], tspan = (0.0, 10.0))
        sol_loose = solve(prob, DormandPrince45(rtol = 1e-4, atol = 1e-7))
        sol_tight = solve(prob, DormandPrince45(rtol = 1e-8, atol = 1e-11))

        err_loose = norm(sol_loose.u[end] .- prob.exact(10.0), Inf)
        err_tight = norm(sol_tight.u[end] .- prob.exact(10.0), Inf)

        @test sol_loose.t[end] ≈ 10.0 atol = 1e-12
        @test sol_tight.t[end] ≈ 10.0 atol = 1e-12
        @test err_tight < err_loose
        @test err_tight < 1e-6
        @test sol_tight.naccepted > 0
    end

    @testset "Implicit Backward Euler stability on stiff linear system" begin
        prob = stiff_linear_pair(lambda_fast = -1000.0, lambda_slow = -1.0, u0 = [1.0, 2.0], tspan = (0.0, 1.0))

        # dt = 0.05 exceeds Forward Euler limit (2 / 1000 = 0.002) by 25x
        sol_fe = solve(prob, ForwardEuler(); dt = 0.05)
        @test !all(isfinite, sol_fe.u[end]) || norm(sol_fe.u[end], Inf) > 1e10

        sol_be = solve(prob, BackwardEuler(); dt = 0.05)
        exact_end = prob.exact(1.0)
        @test all(isfinite, sol_be.u[end])
        @test norm(sol_be.u[end] .- exact_end, Inf) < 0.02
        @test sol_be.njac > 0
    end

    @testset "Stiffness ratio diagnostics" begin
        prob_nonstiff = exponential_decay(lambda = -1.0, u0 = [1.0], tspan = (0.0, 1.0))
        sr_ns = stiffness_report(prob_nonstiff)
        @test sr_ns.spectral_radius ≈ 1.0 atol = 1e-6
        @test sr_ns.stiffness_ratio ≈ 1.0 atol = 1e-6
        @test sr_ns.explicit_euler_dt_limit ≈ 2.0 atol = 1e-6
        @test !sr_ns.is_stiff

        prob_stiff = stiff_linear_pair(lambda_fast = -1000.0, lambda_slow = -1.0)
        sr_st = stiffness_report(prob_stiff)
        @test sr_st.spectral_radius ≈ 1000.0 rtol = 1e-5
        @test sr_st.stiffness_ratio ≈ 1000.0 rtol = 1e-5
        @test sr_st.explicit_euler_dt_limit ≈ 0.002 rtol = 1e-5
        @test sr_st.is_stiff

        prob_rob = robertson_like()
        sr_rob = stiffness_report(prob_rob; u = [0.9, 1e-5, 0.1])
        @test sr_rob.is_stiff
        @test sr_rob.stiffness_ratio > 100.0
    end

    @testset "Energy conservation & invariant drift checks" begin
        prob_ho = harmonic_oscillator(omega = 1.0, u0 = [1.0, 0.0], tspan = (0.0, 20.0))
        sol_fe = solve(prob_ho, ForwardEuler(); dt = 0.05)
        sol_rk4 = solve(prob_ho, RK4(); dt = 0.05)
        drift_fe = energy_drift(prob_ho, sol_fe)
        drift_rk4 = energy_drift(prob_ho, sol_rk4)

        @test drift_fe.h0 ≈ 0.5 atol = 1e-14
        @test drift_rk4.max_rel_drift < 1e-5
        @test drift_rk4.max_rel_drift < drift_fe.max_rel_drift

        prob_lv = lotka_volterra(tspan = (0.0, 10.0))
        sol_lv = solve(prob_lv, DormandPrince45(rtol = 1e-8, atol = 1e-11))
        drift_lv = energy_drift(prob_lv, sol_lv)
        @test drift_lv.max_rel_drift < 1e-6

        prob_vdp = van_der_pol(mu = 1.0, tspan = (0.0, 5.0))
        sol_vdp = solve(prob_vdp, RK4(); dt = 0.05)
        @test length(sol_vdp.t) == length(sol_vdp.u)
        @test all(isfinite, sol_vdp.u[end])
    end

    @testset "Benchmark runner and table formatter" begin
        prob = harmonic_oscillator(omega = 1.0, u0 = [1.0, 0.0], tspan = (0.0, 5.0))
        entries = run_benchmark(
            prob,
            [
                (ForwardEuler(), 0.02),
                (RK4(), 0.1),
                (DormandPrince45(rtol = 1e-7, atol = 1e-10), nothing),
                (BackwardEuler(), 0.02),
            ],
        )
        @test length(entries) == 4
        tbl = format_benchmark_table(entries)
        @test occursin("| Solver | Accepted |", tbl)
        @test occursin("DormandPrince45", tbl)
    end

    @testset "Input validation" begin
        @test_throws ArgumentError ODEProblem("bad", (t, u) -> u, Float64[], (0.0, 1.0))
        @test_throws ArgumentError ODEProblem("bad", (t, u) -> u, [1.0], (2.0, 1.0))
        @test_throws ArgumentError solve(exponential_decay(), ForwardEuler(); dt = -0.1)
        @test_throws ArgumentError solve(exponential_decay(), RK4(); dt = 0.0)
        @test_throws ArgumentError DormandPrince45(rtol = -1.0)
        @test_throws ArgumentError BackwardEuler(max_iter = 0)
        @test_throws ArgumentError energy_drift(van_der_pol(), solve(van_der_pol(), RK4(); dt = 0.1))
    end
end
