# CorrectMatch.jl
# Copyright © 2019 Université catholique de Louvain, UCLouvain
# Copyright © 2019 Imperial College London
# by Luc Rocher, Julien Hendrickx, Yves-Alexandre de Montjoye
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

module Individual

import ..CorrectMatch as CM

using ..Copula
using StatsFuns, Distributions

export smooth_weight, individual_uniqueness

function smooth_weight(
    p::Copula.GaussianCopula{T},
    indiv;
    iter::Int = 100,
    kwargs...,
) where {T<:Real}
    iter > 0 || throw(CM.DataValidationError("iter must be positive"))
    encoded = Copula.encode_record(p, indiv)
    M = length(encoded)
    ΔI = [ismissing(encoded[j]) ? 1.0 : pdf(p.marginals[j], encoded[j]) for j in eachindex(encoded)]
    any(iszero, ΔI) && return zeros(iter)

    cell_probs = Vector{Float64}(undef, iter)
    misses, max_error = 0, 0.0
    @inbounds for i in 1:iter
        lower = rand(M) .* (1 .- ΔI)
        upper = lower .+ ΔI

        # Convert to gaussian marginals
        lower = norminvcdf.(lower)
        upper = norminvcdf.(upper)

        err, value, status = Copula.call_mvndst(lower, upper, p.Σ.mat; kwargs...)
        if status ∉ (0, 1) || !isfinite(err) || err < 0
            throw(CM.NumericalInstabilityError("mvndst failed for $M variables (status $status, estimated error $err)"))
        elseif status == 1
            misses += 1
            max_error = max(max_error, err)
        end
        _validate_probability(value)
        cell_probs[i] = value
    end

    if misses > 0
        @warn "mvndst missed the requested tolerance in $misses of $iter estimates. Try increasing maxpts." max_error
    end
    return cell_probs
end

function _validate_probability(p::Float64)
    0 <= p <= 1 || throw(CM.NumericalInstabilityError("Invalid cell probability $p (must be in [0, 1])"))
end

function _mean_cell_probability(p, indiv, n; kwargs...)
    n > 0 || throw(CM.DataValidationError("Population size must be positive"))
    return mean(smooth_weight(p, indiv; kwargs...))
end

"""Estimate the probability that a specific record is unique within a population of given size."""
function individual_uniqueness(p::Copula.GaussianCopula, indiv, n::Int; kwargs...)
    p_avg = _mean_cell_probability(p, indiv, n; kwargs...)
    return (1 - p_avg)^(n - 1)
end


"""Estimate the probability that a specific record is correctly identified within a population of given size."""
function individual_correctness(p::Copula.GaussianCopula, indiv, n::Int; kwargs...)
    p_avg = _mean_cell_probability(p, indiv, n; kwargs...)
    iszero(p_avg) && return 1.0  # Limit as the probability of another match tends to zero
    return -expm1(n * log1p(-p_avg)) / (n * p_avg)
end


end # module
