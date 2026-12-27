"""
    finite_diff_jacobian(f, t, u; eps_scale=sqrt(eps(Float64)))

Approximate the Jacobian matrix ``\\partial f / \\partial u`` at `(t, u)` using
forward finite differences.
"""
function finite_diff_jacobian(
    f,
    t::Real,
    u::AbstractVector{<:Real};
    eps_scale::Real = sqrt(eps(Float64)),
)
    eps_scale > 0 || throw(ArgumentError("eps_scale must be positive."))
    t_f = Float64(t)
    u_f = Float64.(collect(u))
    n = length(u_f)
    f0 = Float64.(f(t_f, u_f))
    J = Matrix{Float64}(undef, length(f0), n)
    for j in 1:n
        step = Float64(eps_scale) * max(1.0, abs(u_f[j]))
        u_pert = copy(u_f)
        u_pert[j] += step
        f_pert = Float64.(f(t_f, u_pert))
        J[:, j] .= (f_pert .- f0) ./ step
    end
    return J
end

"""
    stiffness_report(prob::ODEProblem; t=prob.tspan[1], u=prob.u0, threshold=100.0, zero_tol=1e-12)

Compute Jacobian eigenvalues, spectral radius, stiffness ratio
``\\max |\\lambda_i| / \\min_{|\\lambda_i| > \\text{zero\\_tol}} |\\lambda_i|``,
maximum real part, and the explicit Forward Euler stability step-size limit
``\\min_i (-2\\,\\mathrm{Re}(\\lambda_i) / |\\lambda_i|^2)`` (when all eigenvalues
lie in the open left half-plane).
"""
function stiffness_report(
    prob::ODEProblem;
    t::Real = prob.tspan[1],
    u::AbstractVector{<:Real} = prob.u0,
    threshold::Real = 100.0,
    zero_tol::Real = 1e-12,
)
    threshold > 0 || throw(ArgumentError("threshold must be positive."))
    J = finite_diff_jacobian(prob.f, t, u)
    size(J, 1) == size(J, 2) || throw(ArgumentError("Jacobian must be square."))

    eigs = ComplexF64.(eigvals(J))
    mags = abs.(eigs)
    rho = maximum(mags)
    nonzero_mags = filter(>(Float64(zero_tol)), mags)

    if isempty(nonzero_mags)
        min_mag = 0.0
        ratio = 0.0
    else
        min_mag = minimum(nonzero_mags)
        ratio = rho / min_mag
    end

    max_re = maximum(real.(eigs))
    euler_limit = if all(λ -> real(λ) < 0.0, eigs)
        minimum(λ -> (-2.0 * real(λ)) / (abs2(λ)), eigs)
    else
        Inf
    end

    return StiffnessReport(
        Float64(t),
        eigs,
        rho,
        min_mag,
        ratio,
        max_re,
        euler_limit,
        ratio >= Float64(threshold),
        Float64(threshold),
    )
end

"""
    convergence_order(prob::ODEProblem, solver::AbstractSolver; dts, exact=prob.exact, norm_fn=x->norm(x, Inf), reference_solver=nothing)

Empirically estimate a fixed-step solver's global convergence order by solving
`prob` across step sizes `dts` via `solve(prob, solver; dt=h)`.
Reports pairwise Richardson orders and the log-log OLS slope with ``R^2``.
"""
function convergence_order(
    prob::ODEProblem,
    solver::AbstractSolver;
    dts::AbstractVector{<:Real},
    exact = prob.exact,
    norm_fn = x -> norm(x, Inf),
    reference_solver::Union{Nothing,AbstractSolver} = nothing,
)
    length(dts) >= 2 || throw(ArgumentError("Provide at least 2 step sizes in dts."))
    dts_f = Float64.(collect(dts))
    all(h -> isfinite(h) && h > 0, dts_f) ||
        throw(ArgumentError("All step sizes in dts must be positive and finite."))

    u_ref = if exact !== nothing
        Float64.(exact(prob.tspan[2]))
    elseif reference_solver !== nothing
        solve(prob, reference_solver).u[end]
    else
        solve(prob, DormandPrince45(rtol = 1e-12, atol = 1e-14)).u[end]
    end

    errors = Float64[]
    for h in dts_f
        sol = solve(prob, solver; dt = h)
        err = Float64(norm_fn(sol.u[end] .- u_ref))
        push!(errors, err)
    end

    pairwise = Float64[]
    for k in 1:(length(dts_f) - 1)
        if errors[k] > 0.0 && errors[k + 1] > 0.0 && dts_f[k] != dts_f[k + 1]
            push!(pairwise, log(errors[k] / errors[k + 1]) / log(dts_f[k] / dts_f[k + 1]))
        else
            push!(pairwise, NaN)
        end
    end

    valid = findall(i -> errors[i] > 0.0 && isfinite(errors[i]), eachindex(errors))
    length(valid) >= 2 || error("Need at least 2 positive finite errors to fit log-log slope.")

    x = log.(dts_f[valid])
    y = log.(errors[valid])
    mx = sum(x) / length(x)
    my = sum(y) / length(y)
    dx = x .- mx
    dy = y .- my
    sxx = sum(dx .* dx)
    sxy = sum(dx .* dy)
    syy = sum(dy .* dy)

    slope = sxx > 0.0 ? sxy / sxx : NaN
    r2 = (sxx > 0.0 && syy > 0.0) ? (sxy * sxy) / (sxx * syy) : (syy == 0.0 ? 1.0 : NaN)

    return ConvergenceResult(
        string(typeof(solver).name.name),
        dts_f,
        errors,
        pairwise,
        slope,
        r2,
    )
end

"""
    energy_drift(prob::ODEProblem, sol::ODESolution; invariant=prob.invariant)

Evaluate absolute and relative drift of a scalar conserved invariant /
Hamiltonian along the trajectory stored in `sol`.
"""
function energy_drift(
    prob::ODEProblem,
    sol::ODESolution;
    invariant = prob.invariant,
)
    invariant !== nothing ||
        throw(ArgumentError("Problem has no invariant; pass `invariant=` keyword explicitly."))
    vals = Float64[Float64(invariant(u)) for u in sol.u]
    h0 = vals[1]
    abs_d = abs.(vals .- h0)
    denom = max(abs(h0), eps(Float64))
    rel_d = abs_d ./ denom
    return EnergyDriftReport(
        copy(sol.t),
        h0,
        vals,
        abs_d,
        rel_d,
        maximum(abs_d),
        maximum(rel_d),
        abs_d[end],
        rel_d[end],
    )
end
