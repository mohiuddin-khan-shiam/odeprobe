"""
    ODEProblem

Defines an initial value problem ``u'(t) = f(t, u)`` over `tspan = (t0, tf)`
with initial state `u0`, optional analytical solution `exact(t)`, and optional
conserved invariant / Hamiltonian `invariant(u)`.
"""
struct ODEProblem{F,E,H}
    name::String
    f::F
    u0::Vector{Float64}
    tspan::Tuple{Float64,Float64}
    exact::E
    invariant::H

    function ODEProblem(
        name::AbstractString,
        f::F,
        u0::AbstractVector{<:Real},
        tspan::Tuple{Real,Real};
        exact::E = nothing,
        invariant::H = nothing,
    ) where {F,E,H}
        isempty(u0) && throw(ArgumentError("Initial state u0 must be non-empty."))
        t0, tf = Float64(tspan[1]), Float64(tspan[2])
        (isfinite(t0) && isfinite(tf) && tf > t0) ||
            throw(ArgumentError("tspan must satisfy finite t0 < tf, got ($t0, $tf)."))
        u0_f = Float64.(collect(u0))
        all(isfinite, u0_f) || throw(ArgumentError("u0 must contain finite values."))
        return new{F,E,H}(String(name), f, u0_f, (t0, tf), exact, invariant)
    end
end

"""
    ODESolution

Container holding discrete trajectory points `t`, states `u`, solver label,
and evaluation counters (`nfev`, `njac`, `naccepted`, `nrejected`).
"""
struct ODESolution
    t::Vector{Float64}
    u::Vector{Vector{Float64}}
    solver_name::String
    nfev::Int
    njac::Int
    naccepted::Int
    nrejected::Int
end

abstract type AbstractSolver end

"""
    ForwardEuler()

Explicit first-order Euler method ``u_{n+1} = u_n + h f(t_n, u_n)``.
"""
struct ForwardEuler <: AbstractSolver end

"""
    RK4()

Classical explicit fourth-order Runge-Kutta method.
"""
struct RK4 <: AbstractSolver end

"""
    DormandPrince45(; rtol=1e-6, atol=1e-9, dt_init=nothing, dt_min=1e-12, dt_max=nothing, max_steps=100_000, safety=0.9, fac_min=0.2, fac_max=5.0)

Adaptive embedded Dormand-Prince 5(4) Runge-Kutta solver with FSAL
(First Same As Last) stage reuse.
"""
struct DormandPrince45 <: AbstractSolver
    rtol::Float64
    atol::Float64
    dt_init::Union{Nothing,Float64}
    dt_min::Float64
    dt_max::Union{Nothing,Float64}
    max_steps::Int
    safety::Float64
    fac_min::Float64
    fac_max::Float64

    function DormandPrince45(;
        rtol::Real = 1e-6,
        atol::Real = 1e-9,
        dt_init::Union{Nothing,Real} = nothing,
        dt_min::Real = 1e-12,
        dt_max::Union{Nothing,Real} = nothing,
        max_steps::Integer = 100_000,
        safety::Real = 0.9,
        fac_min::Real = 0.2,
        fac_max::Real = 5.0,
    )
        rtol > 0 || throw(ArgumentError("rtol must be positive."))
        atol > 0 || throw(ArgumentError("atol must be positive."))
        dt_min > 0 || throw(ArgumentError("dt_min must be positive."))
        max_steps > 0 || throw(ArgumentError("max_steps must be positive."))
        (0 < safety < 1) || throw(ArgumentError("safety must be in (0, 1)."))
        (0 < fac_min < 1 < fac_max) ||
            throw(ArgumentError("Expected 0 < fac_min < 1 < fac_max."))
        di = dt_init === nothing ? nothing : Float64(dt_init)
        dm = dt_max === nothing ? nothing : Float64(dt_max)
        (di !== nothing && di <= 0) && throw(ArgumentError("dt_init must be positive."))
        (dm !== nothing && dm <= 0) && throw(ArgumentError("dt_max must be positive."))
        return new(
            Float64(rtol),
            Float64(atol),
            di,
            Float64(dt_min),
            dm,
            Int(max_steps),
            Float64(safety),
            Float64(fac_min),
            Float64(fac_max),
        )
    end
end

"""
    BackwardEuler(; newton_tol=1e-10, max_iter=25, fd_eps=nothing)

Implicit first-order Backward Euler method solving
``G(u) = u - u_n - h f(t_{n+1}, u) = 0`` at each step via Newton's method with
a forward finite-difference Jacobian.
"""
struct BackwardEuler <: AbstractSolver
    newton_tol::Float64
    max_iter::Int
    fd_eps::Union{Nothing,Float64}

    function BackwardEuler(;
        newton_tol::Real = 1e-10,
        max_iter::Integer = 25,
        fd_eps::Union{Nothing,Real} = nothing,
    )
        newton_tol > 0 || throw(ArgumentError("newton_tol must be positive."))
        max_iter > 0 || throw(ArgumentError("max_iter must be positive."))
        fe = fd_eps === nothing ? nothing : Float64(fd_eps)
        (fe !== nothing && fe <= 0) && throw(ArgumentError("fd_eps must be positive."))
        return new(Float64(newton_tol), Int(max_iter), fe)
    end
end

"""
    ConvergenceResult

Results from empirical convergence-order verification via Richardson pairwise
slopes and log-log ordinary least-squares regression.
"""
struct ConvergenceResult
    solver_name::String
    dts::Vector{Float64}
    errors::Vector{Float64}
    pairwise_orders::Vector{Float64}
    estimated_order::Float64
    r_squared::Float64
end

"""
    StiffnessReport

Jacobian eigenvalue, spectral-radius, stiffness-ratio, and Forward Euler
stability step-size diagnostics evaluated at `(t, u)`.
"""
struct StiffnessReport
    t::Float64
    eigenvalues::Vector{ComplexF64}
    spectral_radius::Float64
    min_nonzero_abs_eig::Float64
    stiffness_ratio::Float64
    max_real_part::Float64
    explicit_euler_dt_limit::Float64
    is_stiff::Bool
    threshold::Float64
end

"""
    EnergyDriftReport

Trajectory drift diagnostics for a scalar conserved invariant / Hamiltonian.
"""
struct EnergyDriftReport
    t::Vector{Float64}
    h0::Float64
    values::Vector{Float64}
    abs_drift::Vector{Float64}
    rel_drift::Vector{Float64}
    max_abs_drift::Float64
    max_rel_drift::Float64
    final_abs_drift::Float64
    final_rel_drift::Float64
end

"""
    BenchmarkEntry

Summary row for comparing solvers on a single `ODEProblem`.
"""
struct BenchmarkEntry
    solver_name::String
    naccepted::Int
    nrejected::Int
    nfev::Int
    njac::Int
    final_error::Float64
    max_error::Float64
    elapsed_ms::Float64
end
