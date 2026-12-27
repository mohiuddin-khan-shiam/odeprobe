"""
    dopri45_tableau()

Returns the exact Dormand-Prince 5(4) (DOPRI5) Butcher tableau `(c, A, b, bhat, e)`
where `b` gives the 5th-order propagating solution, `bhat` gives the embedded
4th-order solution, and `e = b .- bhat` gives the error weights.
"""
function dopri45_tableau()
    c = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
    A = (
        (),
        (1 / 5,),
        (3 / 40, 9 / 40),
        (44 / 45, -56 / 15, 32 / 9),
        (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
        (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
        (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
    )
    b = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
    bhat = (
        5179 / 57600,
        0.0,
        7571 / 16695,
        393 / 640,
        -92097 / 339200,
        187 / 2100,
        1 / 40,
    )
    e = ntuple(i -> b[i] - bhat[i], 7)
    return (c = c, A = A, b = b, bhat = bhat, e = e)
end

@inline function _validate_dt(dt::Real)
    h = Float64(dt)
    (isfinite(h) && h > 0) || throw(ArgumentError("Step size dt must be positive and finite."))
    return h
end

"""
    solve(prob::ODEProblem, ::ForwardEuler; dt)

Integrate `prob` using the explicit first-order Forward Euler scheme with fixed
step size `dt` (clamping the final step to land exactly on `prob.tspan[2]`).
"""
function solve(prob::ODEProblem, ::ForwardEuler; dt::Real)
    h0 = _validate_dt(dt)
    t, tf = prob.tspan
    u = copy(prob.u0)
    ts = Float64[t]
    us = Vector{Float64}[copy(u)]
    nfev = 0
    naccepted = 0

    while t < tf - 1e-14 * max(1.0, abs(tf))
        h = min(h0, tf - t)
        k1 = Float64.(prob.f(t, u))
        nfev += 1
        u = u .+ h .* k1
        t += h
        push!(ts, t)
        push!(us, copy(u))
        naccepted += 1
    end

    return ODESolution(ts, us, "ForwardEuler", nfev, 0, naccepted, 0)
end

"""
    solve(prob::ODEProblem, ::RK4; dt)

Integrate `prob` using the classical explicit fourth-order Runge-Kutta scheme
with fixed step size `dt` (clamping the final step to land on `prob.tspan[2]`).
"""
function solve(prob::ODEProblem, ::RK4; dt::Real)
    h0 = _validate_dt(dt)
    t, tf = prob.tspan
    u = copy(prob.u0)
    ts = Float64[t]
    us = Vector{Float64}[copy(u)]
    nfev = 0
    naccepted = 0

    while t < tf - 1e-14 * max(1.0, abs(tf))
        h = min(h0, tf - t)
        k1 = Float64.(prob.f(t, u))
        k2 = Float64.(prob.f(t + 0.5 * h, u .+ 0.5 * h .* k1))
        k3 = Float64.(prob.f(t + 0.5 * h, u .+ 0.5 * h .* k2))
        k4 = Float64.(prob.f(t + h, u .+ h .* k3))
        nfev += 4
        u = u .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        t += h
        push!(ts, t)
        push!(us, copy(u))
        naccepted += 1
    end

    return ODESolution(ts, us, "RK4", nfev, 0, naccepted, 0)
end

"""
    solve(prob::ODEProblem, solver::DormandPrince45)

Integrate `prob` using adaptive Dormand-Prince 5(4) with Hairer-Nørsett-Wanner
RMS error scaling and FSAL stage reuse.
"""
function solve(prob::ODEProblem, solver::DormandPrince45)
    t, tf = prob.tspan
    span = tf - t
    dt_max = solver.dt_max === nothing ? span : min(solver.dt_max, span)
    h = solver.dt_init === nothing ? min(dt_max, max(solver.dt_min, span / 100.0)) : min(dt_max, solver.dt_init)

    tab = dopri45_tableau()
    c, A, b, e = tab.c, tab.A, tab.b, tab.e

    u = copy(prob.u0)
    n = length(u)
    ts = Float64[t]
    us = Vector{Float64}[copy(u)]

    k1 = Float64.(prob.f(t, u))
    nfev = 1
    naccepted = 0
    nrejected = 0
    total_attempts = 0

    while t < tf - 1e-14 * max(1.0, abs(tf))
        total_attempts += 1
        total_attempts > solver.max_steps &&
            error("DormandPrince45 exceeded max_steps=$(solver.max_steps) at t=$t.")

        h = min(h, tf - t, dt_max)
        u2 = u .+ h .* (A[2][1] .* k1)
        k2 = Float64.(prob.f(t + c[2] * h, u2))

        u3 = u .+ h .* (A[3][1] .* k1 .+ A[3][2] .* k2)
        k3 = Float64.(prob.f(t + c[3] * h, u3))

        u4 = u .+ h .* (A[4][1] .* k1 .+ A[4][2] .* k2 .+ A[4][3] .* k3)
        k4 = Float64.(prob.f(t + c[4] * h, u4))

        u5 = u .+ h .* (
            A[5][1] .* k1 .+ A[5][2] .* k2 .+ A[5][3] .* k3 .+ A[5][4] .* k4
        )
        k5 = Float64.(prob.f(t + c[5] * h, u5))

        u6 = u .+ h .* (
            A[6][1] .* k1 .+ A[6][2] .* k2 .+ A[6][3] .* k3 .+
            A[6][4] .* k4 .+ A[6][5] .* k5
        )
        k6 = Float64.(prob.f(t + c[6] * h, u6))

        u_next = u .+ h .* (
            b[1] .* k1 .+ b[3] .* k3 .+ b[4] .* k4 .+ b[5] .* k5 .+ b[6] .* k6
        )
        k7 = Float64.(prob.f(t + h, u_next))
        nfev += 6

        err_vec = h .* (
            e[1] .* k1 .+ e[3] .* k3 .+ e[4] .* k4 .+
            e[5] .* k5 .+ e[6] .* k6 .+ e[7] .* k7
        )

        # RMS scaled error norm (Hairer, Nørsett & Wanner, Vol. I)
        err_sq = 0.0
        for i in 1:n
            scale = solver.atol + solver.rtol * max(abs(u[i]), abs(u_next[i]))
            r = err_vec[i] / scale
            err_sq += r * r
        end
        err_norm = sqrt(err_sq / n)

        if !isfinite(err_norm)
            nrejected += 1
            h *= solver.fac_min
            h < solver.dt_min &&
                error("DormandPrince45 encountered non-finite state and hit dt_min at t=$t.")
            continue
        end

        if err_norm <= 1.0 || h <= solver.dt_min * (1.0 + 1e-12)
            t += h
            u = u_next
            k1 = k7 # FSAL reuse
            push!(ts, t)
            push!(us, copy(u))
            naccepted += 1
            fac = err_norm == 0.0 ? solver.fac_max : solver.safety * err_norm^(-0.2)
            h = clamp(h * clamp(fac, solver.fac_min, solver.fac_max), solver.dt_min, dt_max)
        else
            nrejected += 1
            fac = solver.safety * err_norm^(-0.2)
            h = max(solver.dt_min, h * clamp(fac, solver.fac_min, 1.0))
        end
    end

    return ODESolution(ts, us, "DormandPrince45", nfev, 0, naccepted, nrejected)
end

"""
    solve(prob::ODEProblem, solver::BackwardEuler; dt)

Integrate `prob` using the implicit L-stable Backward Euler method with fixed
step size `dt`. Each step solves ``G(u) = u - u_n - h f(t_{n+1}, u) = 0`` using
Newton's method and a forward finite-difference Jacobian.
"""
function solve(prob::ODEProblem, solver::BackwardEuler; dt::Real)
    h0 = _validate_dt(dt)
    t, tf = prob.tspan
    u = copy(prob.u0)
    n = length(u)
    id = Matrix{Float64}(I, n, n)

    ts = Float64[t]
    us = Vector{Float64}[copy(u)]
    nfev = 0
    njac = 0
    naccepted = 0
    eps_scale = solver.fd_eps === nothing ? sqrt(eps(Float64)) : solver.fd_eps

    while t < tf - 1e-14 * max(1.0, abs(tf))
        h = min(h0, tf - t)
        t_next = t + h
        u_curr = copy(u)
        converged = false

        for _ in 1:solver.max_iter
            f_val = Float64.(prob.f(t_next, u_curr))
            nfev += 1
            residual = u_curr .- u .- h .* f_val

            if norm(residual, Inf) <= solver.newton_tol * (1.0 + norm(u_curr, Inf))
                converged = true
                break
            end

            J_f = Matrix{Float64}(undef, n, n)
            for j in 1:n
                step = eps_scale * max(1.0, abs(u_curr[j]))
                u_pert = copy(u_curr)
                u_pert[j] += step
                f_pert = Float64.(prob.f(t_next, u_pert))
                nfev += 1
                J_f[:, j] .= (f_pert .- f_val) ./ step
            end
            njac += 1

            J_g = id .- h .* J_f
            delta = J_g \ (-residual)
            u_curr .+= delta

            if norm(delta, Inf) <= solver.newton_tol * (1.0 + norm(u_curr, Inf))
                converged = true
                break
            end
        end

        converged || error(
            "BackwardEuler Newton iteration failed to converge at t=$t_next (max_iter=$(solver.max_iter))."
        )

        u = u_curr
        t = t_next
        push!(ts, t)
        push!(us, copy(u))
        naccepted += 1
    end

    return ODESolution(ts, us, "BackwardEuler", nfev, njac, naccepted, 0)
end
