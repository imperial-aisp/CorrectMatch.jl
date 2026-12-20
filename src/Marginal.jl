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

module Marginal

import ..CorrectMatch as CM

export fit_histogram, extract_marginal, fit_entropy

include("logarithmic.jl")
using StatsBase, Distributions, Optim
using Discreet
using Roots: find_zero

import Distributions: DiscreteUnivariateDistribution

### Utils

function number_bins(d::DiscreteUnivariateDistribution)
    d isa Categorical && return ncategories(d)
    return typemax(Int)
end

function llog(d::DiscreteUnivariateDistribution, counts::AbstractVector{<:Real})
    slide = minimum(d)
    return sum(logpdf(d, i - 1 + slide) * v for (i, v) in enumerate(counts) if v > 0)
end

import StatsBase.bic
function bic(d::DiscreteUnivariateDistribution, counts::AbstractVector{<:Real})
    nb_params = d isa Categorical ? ncategories(d) : length(params(d))
    return -2 * llog(d, counts) + log(sum(counts)) * nb_params
end

### Fitting routines

function fit_entropy(h::Float64, S::Int; ϵ::Float64 = 1e-6)
    ee(p) = estimate_entropy(rand(Logarithmic(p), S))

    b_min = ee(ϵ)
    b_max = ee(1-ϵ)
    h >= b_max && return 1-ϵ
    h <= b_min && return ϵ

    try
        find_zero(p -> ee(p) - h, (ϵ, 1-ϵ))
    catch ArgumentError
        abs(h - b_min) < abs(h - b_max) ? ϵ : 1-ϵ
    end
end

"""Fit a count distribution from a sorted histogram sample."""
function fit_histogram(counts::AbstractVector{<:Real}; ϵ::Float64 = 1e-5)
    counts = convert(Vector{Float64}, counts)
    S = sum(counts)
    all(>=(0), counts) && 0 < S < Inf ||
        throw(CM.DataValidationError("Counts must be non-negative with a finite, positive sum"))

    try
        p = counts / S
        rvs = DiscreteUnivariateDistribution[
            Categorical(p),
            Logarithmic(fit_entropy(entropy(p), max(1, round(Int, S)))),
        ]

        # NegativeBinom
        df = OnceDifferentiable(x::Vector -> -llog(NegativeBinomial(x[1], x[2]), counts), [1.0, 0.5])
        results = optimize(df, [ϵ, ϵ], [Inf, 1.0 - ϵ], [1.0, 0.5], Fminbox(LBFGS()))
        if Optim.converged(results)
            push!(rvs, NegativeBinomial(results.minimizer...))
        end

        # Geometric distribution
        results = optimize(x -> -llog(Geometric(x), counts), ϵ, 1 - ϵ)
        if Optim.converged(results)
            push!(rvs, Geometric(results.minimizer))
        end

        return argmin(rv -> bic(rv, counts), rvs)
    catch e
        throw(CM.ModelFittingError("Failed to fit marginal distribution", e))
    end
end

function extract_marginal(row::AbstractVector; exact::Bool = true, weights = nothing)
    return _extract_marginal(row, exact, CM.row_weights(weights, length(row)))
end

function _extract_marginal(row, exact, weights)
    isempty(row) && throw(CM.DataValidationError("row cannot be empty"))
    if isnothing(weights)
        row = skipmissing(row)
        isempty(row) && throw(CM.InsufficientDataError("Column has only missing values. Remove or recode them first."))
    elseif any(ismissing, row)
        keep = .!ismissing.(row)
        row, weights = row[keep], weights[keep]
        any(>(0), weights) || throw(CM.InsufficientDataError("Column has no observations with positive weight"))
        weights = CM.row_weights(weights, length(row))
    end
    any(!isfinite, row) && throw(CM.DataValidationError("row contains non-finite values"))

    counts = isnothing(weights) ? countmap(row; alg = :dict) : countmap(row, weights)
    cm = [counts[k] for k in sort!(collect(keys(counts)))]
    exact && return Categorical(cm / sum(cm))

    # Fit positive counts by rank, keeping zero-mass levels in their original slots.
    order = filter!(i -> cm[i] > 0, sortperm(cm; rev = true))
    fitted = fit_histogram(cm[order])
    p = zeros(length(cm))
    p[order] = [pdf(fitted, minimum(fitted) + i - 1) for i in eachindex(order)]
    return Categorical(p / sum(p))
end

end
