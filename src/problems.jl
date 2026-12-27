"""
    exponential_decay(; lambda=-1.0, u0=[1.0], tspan=(0.0, 2.0))

Linear scalar (or vector decoupled) decay ODE ``u' = \\lambda u`` with exact
solution ``u(t) = u_0 e^{\\lambda (t - t_0)}``.
"""
function exponential_decay(;
    lambda::Real = -1.0,
    u0::AbstractVector{<:Real} = [1.0],
    tspan::Tuple{Real,Real} = (0.0, 2.0),
)
    λ = Float64(lambda)
    t0 = Float64(tspan[1])
    u0_f = Float64.(collect(u0))
    f = (t, u) -> λ .* u
    exact = t -> u0_f .* exp(λ * (t - t0))
    return ODEProblem("exponential_decay", f, u0_f, tspan; exact = exact)
end

"""
    harmonic_oscillator(; omega=1.0, u0=[1.0, 0.0], tspan=(0.0, 10.0))

Simple harmonic oscillator ``q' = p``, ``p' = -\\omega^2 q`` with analytical
solution and conserved Hamiltonian ``H(q, p) = \\frac{1}{2}(p^2 + \\omega^2 q^2)``.
"""
function harmonic_oscillator(;
    omega::Real = 1.0,
    u0::AbstractVector{<:Real} = [1.0, 0.0],
    tspan::Tuple{Real,Real} = (0.0, 10.0),
)
    length(u0) == 2 || throw(ArgumentError("harmonic_oscillator requires u0 of length 2."))
    ω = Float64(omega)
    ω > 0 || throw(ArgumentError("omega must be positive."))
    t0 = Float64(tspan[1])
    q0, p0 = Float64(u0[1]), Float64(u0[2])
    f = (t, u) -> [u[2], -(ω * ω) * u[1]]
    exact = t -> begin
        s, c = sincos(ω * (t - t0))
        [q0 * c + (p0 / ω) * s, p0 * c - ω * q0 * s]
    end
    hamiltonian = u -> 0.5 * (u[2] * u[2] + (ω * ω) * u[1] * u[1])
    return ODEProblem(
        "harmonic_oscillator",
        f,
        [q0, p0],
        tspan;
        exact = exact,
        invariant = hamiltonian,
    )
end

"""
    van_der_pol(; mu=1.0, u0=[2.0, 0.0], tspan=(0.0, 20.0))

Van der Pol relaxation oscillator ``y_1' = y_2``,
``y_2' = \\mu (1 - y_1^2) y_2 - y_1``. Non-stiff for ``\\mu \\approx 1`` and
strongly stiff for ``\\mu \\gtrsim 100``.
"""
function van_der_pol(;
    mu::Real = 1.0,
    u0::AbstractVector{<:Real} = [2.0, 0.0],
    tspan::Tuple{Real,Real} = (0.0, 20.0),
)
    length(u0) == 2 || throw(ArgumentError("van_der_pol requires u0 of length 2."))
    μ = Float64(mu)
    f = (t, u) -> [u[2], μ * (1.0 - u[1] * u[1]) * u[2] - u[1]]
    return ODEProblem("van_der_pol(mu=$(μ))", f, u0, tspan)
end

"""
    stiff_linear_pair(; lambda_fast=-1000.0, lambda_slow=-1.0, u0=[1.0, 2.0], tspan=(0.0, 1.0))

Coupled lower-triangular linear stiff system:
```math
u_1' = \\lambda_s u_1, \\qquad
u_2' = (\\lambda_s - \\lambda_f) u_1 + \\lambda_f u_2
```
with eigenvalues ``\\{\\lambda_s, \\lambda_f\\}``, exact solution
``u_1(t) = a e^{\\lambda_s (t-t_0)}``,
``u_2(t) = a e^{\\lambda_s (t-t_0)} + (b - a) e^{\\lambda_f (t-t_0)}``,
and stiffness ratio ``|\\lambda_f| / |\\lambda_s|``.
"""
function stiff_linear_pair(;
    lambda_fast::Real = -1000.0,
    lambda_slow::Real = -1.0,
    u0::AbstractVector{<:Real} = [1.0, 2.0],
    tspan::Tuple{Real,Real} = (0.0, 1.0),
)
    length(u0) == 2 || throw(ArgumentError("stiff_linear_pair requires u0 of length 2."))
    λf = Float64(lambda_fast)
    λs = Float64(lambda_slow)
    t0 = Float64(tspan[1])
    a, b = Float64(u0[1]), Float64(u0[2])
    f = (t, u) -> [λs * u[1], (λs - λf) * u[1] + λf * u[2]]
    exact = t -> begin
        es = exp(λs * (t - t0))
        ef = exp(λf * (t - t0))
        [a * es, a * es + (b - a) * ef]
    end
    return ODEProblem("stiff_linear_pair", f, [a, b], tspan; exact = exact)
end

"""
    lotka_volterra(; alpha=1.5, beta=1.0, delta=1.0, gamma=3.0, u0=[10.0, 5.0], tspan=(0.0, 15.0))

Predator-prey Lotka-Volterra system with conserved first integral
``H(x, y) = \\delta x - \\gamma \\ln x + \\beta y - \\alpha \\ln y``.
"""
function lotka_volterra(;
    alpha::Real = 1.5,
    beta::Real = 1.0,
    delta::Real = 1.0,
    gamma::Real = 3.0,
    u0::AbstractVector{<:Real} = [10.0, 5.0],
    tspan::Tuple{Real,Real} = (0.0, 15.0),
)
    length(u0) == 2 || throw(ArgumentError("lotka_volterra requires u0 of length 2."))
    α, β, δ, γ = Float64(alpha), Float64(beta), Float64(delta), Float64(gamma)
    f = (t, u) -> [α * u[1] - β * u[1] * u[2], δ * u[1] * u[2] - γ * u[2]]
    invariant = u -> (u[1] > 0 && u[2] > 0) ? (δ * u[1] - γ * log(u[1]) + β * u[2] - α * log(u[2])) : NaN
    return ODEProblem("lotka_volterra", f, u0, tspan; invariant = invariant)
end

"""
    robertson_like(; k1=0.04, k2=1e4, k3=3e7, u0=[1.0, 0.0, 0.0], tspan=(0.0, 1.0))

Classic Robertson chemical kinetics stiff ODE system:
```math
y_1' = -k_1 y_1 + k_2 y_2 y_3, \\quad
y_2' = k_1 y_1 - k_2 y_2 y_3 - k_3 y_2^2, \\quad
y_3' = k_3 y_2^2
```
with exact mass-conservation invariant ``H(y) = y_1 + y_2 + y_3``.
"""
function robertson_like(;
    k1::Real = 0.04,
    k2::Real = 1e4,
    k3::Real = 3e7,
    u0::AbstractVector{<:Real} = [1.0, 0.0, 0.0],
    tspan::Tuple{Real,Real} = (0.0, 1.0),
)
    length(u0) == 3 || throw(ArgumentError("robertson_like requires u0 of length 3."))
    c1, c2, c3 = Float64(k1), Float64(k2), Float64(k3)
    f = (t, u) -> [
        -c1 * u[1] + c2 * u[2] * u[3],
        c1 * u[1] - c2 * u[2] * u[3] - c3 * u[2] * u[2],
        c3 * u[2] * u[2],
    ]
    invariant = u -> u[1] + u[2] + u[3]
    return ODEProblem("robertson_like", f, u0, tspan; invariant = invariant)
end
