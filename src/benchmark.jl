"""
    run_benchmark(prob::ODEProblem, configs; exact=prob.exact)

Run a list of `(solver, dt_or_nothing)` configurations against `prob`,
recording wall-clock runtime (in milliseconds), evaluation counts, final error,
and maximum trajectory error (when an exact solution is available).

Pass `dt = nothing` for adaptive solvers such as `DormandPrince45`.
"""
function run_benchmark(
    prob::ODEProblem,
    configs::AbstractVector;
    exact = prob.exact,
)
    entries = BenchmarkEntry[]
    for cfg in configs
        solver, dt = cfg
        t_start = time_ns()
        sol = dt === nothing ? solve(prob, solver) : solve(prob, solver; dt = dt)
        elapsed_ms = (time_ns() - t_start) / 1e6

        if exact !== nothing
            errs = Float64[norm(sol.u[k] .- Float64.(exact(sol.t[k])), Inf) for k in eachindex(sol.t)]
            final_err = errs[end]
            max_err = maximum(errs)
        else
            final_err = NaN
            max_err = NaN
        end

        label = dt === nothing ? sol.solver_name : @sprintf("%s(dt=%.3g)", sol.solver_name, Float64(dt))
        push!(
            entries,
            BenchmarkEntry(
                label,
                sol.naccepted,
                sol.nrejected,
                sol.nfev,
                sol.njac,
                final_err,
                max_err,
                elapsed_ms,
            ),
        )
    end
    return entries
end

"""
    format_benchmark_table(entries::AbstractVector{BenchmarkEntry})

Render a vector of `BenchmarkEntry` rows as an aligned Markdown table.
"""
function format_benchmark_table(entries::AbstractVector{BenchmarkEntry})
    io = IOBuffer()
    println(io, "| Solver | Accepted | Rejected | RHS Evals | Jac Evals | Final Error | Max Error | Time (ms) |")
    println(io, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in entries
        f_err = isnan(row.final_error) ? "—" : @sprintf("%.3e", row.final_error)
        m_err = isnan(row.max_error) ? "—" : @sprintf("%.3e", row.max_error)
        @printf(
            io,
            "| %s | %d | %d | %d | %d | %s | %s | %.3f |\n",
            row.solver_name,
            row.naccepted,
            row.nrejected,
            row.nfev,
            row.njac,
            f_err,
            m_err,
            row.elapsed_ms,
        )
    end
    return String(take!(io))
end
