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

module Copula

import ..CorrectMatch as CM

using ..Marginal
using Distributions, PDMats, StatsFuns, Roots
using Discreet
using mvndst_jll
using LinearAlgebra
using CategoricalArrays
using DataFrames

using Distributions: DiscreteMultivariateDistribution, DiscreteUnivariateDistribution

#=
================================================================================
MVNDST Fortran Interface
================================================================================
=#

"""
Call the Fortran 'mvndst' routine to integrate multivariate Gaussian distribution.
"""
function call_mvndst(lo::Vector{Float64}, hi::Vector{Float64}, corr_mat::AbstractMatrix{<:Real}; kwargs...)
    N = length(lo)

    # Compute infin flags for bound types
    infin = [
        if lo[i] == -Inf && hi[i] == Inf
            -1
        elseif lo[i] == -Inf
            0
        elseif hi[i] == Inf
            1
        else
            2
        end for i in 1:N
    ]

    flat_corr = [corr_mat[i, j] for i in 1:N for j in 1:(i-1)]
    return mvndst(lo, hi, infin, flat_corr; kwargs...)
end

function mvndst(
    lower::Vector{Float64},
    upper::Vector{Float64},
    infin::Vector{Int},
    correl::Vector{Float64};
    maxpts::Int = 2000,
    abseps::Float64 = 1e-6,
    releps::Float64 = 1e-6,
)
    n = length(lower)
    @assert n == length(upper)
    @assert (n * (n - 1) / 2) == length(correl)

    err, value, inform = Ref(1.0), Ref(1.0), Ref(1)
    ccall(
        (:mvndst_, libmvndst),
        Cvoid,
        (
            Ref{Int},
            Ptr{Float64},
            Ptr{Float64},
            Ptr{Int},
            Ptr{Float64},
            Ref{Int},
            Ref{Float64},
            Ref{Float64},
            Ref{Float64},
            Ref{Float64},
            Ref{Int},
        ),
        n,
        lower,
        upper,
        infin,
        correl,
        maxpts,
        abseps,
        releps,
        err,
        value,
        inform,
    )

    return err[], value[], inform[]
end

#=
================================================================================
GaussianCopula Distribution
================================================================================
=#

"""A discrete multivariate distribution modeled using a Gaussian copula."""
struct GaussianCopula{T<:Real} <: DiscreteMultivariateDistribution
    Σ::PDMat{T}
    marginals::Vector{DiscreteUnivariateDistribution}
    categories::Vector{CategoricalVector}  # Stores levels for encoding
    returns_dataframe::Bool  # Whether rand() should return DataFrame or Matrix

    function GaussianCopula{T}(Σ::PDMat{T}, marginals::AbstractVector{<:DiscreteUnivariateDistribution}, categories::AbstractVector{<:CategoricalVector}, returns_dataframe::Bool) where {T<:Real}
        return new{T}(Σ, collect(marginals), collect(categories), returns_dataframe)
    end
end

function GaussianCopula(Σ::PDMat{T}, marginals::AbstractVector{<:DiscreteUnivariateDistribution}, categories::AbstractVector{<:CategoricalVector}, returns_dataframe::Bool=true) where {T<:Real}
    return GaussianCopula{T}(Σ, marginals, categories, returns_dataframe)
end

# Backward-compatible constructor: create default 1:K categories for each marginal (returns Matrix)
function GaussianCopula(Σ::PDMat{T}, marginals::AbstractVector{<:DiscreteUnivariateDistribution}) where {T<:Real}
    function default_categories(m)
        try
            categorical(1:ncategories(m))
        catch
            categorical(1:1000)  # Default for unbounded distributions
        end
    end
    categories = [default_categories(m) for m in marginals]
    return GaussianCopula{T}(Σ, marginals, categories, false)
end

params(d::GaussianCopula{T}) where {T} = (d.Σ, d.marginals)

"""Check whether `rand(G, n)` will return a `DataFrame` or a `Matrix{Int}`."""
returns_dataframe(G::GaussianCopula) = G.returns_dataframe


"""Encode a record to 1-based indices using the copula's stored categories."""
function encode_record(G::GaussianCopula, record::DataFrameRow)
    encode_record(G, collect(record))
end

function encode_record(G::GaussianCopula, record::AbstractVector)
    [findfirst(==(record[j]), levels(G.categories[j])) for j in eachindex(G.categories)]
end

"""Decode a 1-based index vector back to original category values."""
function decode_record(G::GaussianCopula, encoded::AbstractVector{<:Integer})
    [levels(G.categories[j])[encoded[j]] for j in eachindex(G.categories)]
end

### Sampling

function gaussian_rvs(Σ::AbstractPDMat{T}, n::Int) where {T<:Real}
    X = rand(MvNormal(Σ), n)'
    return StatsFuns.normcdf.(X)
end

function encode(d::DiscreteUnivariateDistribution, column::AbstractVector{T}) where {T<:Real}
    K = ncategories(d)
    return [clamp(quantile(d, c), 1, K) for c in column]
end

function apply_marginals(
    data::AbstractMatrix{T},
    marginals::AbstractVector{<:DiscreteUnivariateDistribution},
) where {T<:Real}
    discrete_data = Matrix{Int}(undef, size(data))
    @inbounds for (i, (col, marginal)) in enumerate(zip(eachcol(data), marginals))
        discrete_data[:, i] = encode(marginal, col)
    end
    return discrete_data
end

import Random: rand

# Internal sampling function that returns encoded matrix (used during fitting)
function _sample_encoded(d::GaussianCopula{T}, n::Int) where {T<:Real}
    continuous_sample = gaussian_rvs(d.Σ, n)
    return apply_marginals(continuous_sample, d.marginals)
end

function rand(d::GaussianCopula{T}, n::Int) where {T<:Real}
    encoded = _sample_encoded(d, n)

    if d.returns_dataframe
        # Decode to original category values and return as DataFrame
        cols = [levels(d.categories[j])[encoded[:, j]] for j in axes(encoded, 2)]
        return DataFrame(cols, Symbol.(1:length(cols)))
    else
        # Return as Matrix{Int} for models fitted from matrices
        return encoded
    end
end

rand(d::GaussianCopula) = rand(d, 1)[1, :]

#=
================================================================================
Maximum Likelihood Estimation
================================================================================
=#

include("mutual_information.jl")

"""Objective function for correlation estimation via mutual information matching."""
function obj_using_samples(
    theta::Float64,
    nb_rows::Int,
    marginals::AbstractVector{<:DiscreteUnivariateDistribution},
    mi_opt::Float64,
)
    (theta < 0) && return -Inf
    (theta >= 1) && return Inf

    G = GaussianCopula(PDMat([1.0 theta; theta 1.0]), marginals)
    discrete_sample = _sample_encoded(G, nb_rows)
    mi_sample = mutual_information(discrete_sample; normalize = false, adjusted = true)[2, 1]
    return mi_sample - mi_opt
end

### Fit data

import Distributions.fit_mle

"""Fit a Gaussian copula model from a DataFrame."""
function fit_mle(::Type{GaussianCopula}, df::DataFrame; kwargs...)
    # Convert each column to CategoricalArray and extract level codes
    categories = [droplevels!(categorical(col)) for col in eachcol(df)]
    encoded = stack(levelcode.(cat) for cat in categories)

    G = fit_mle(GaussianCopula, encoded; kwargs...)
    return GaussianCopula(G.Σ, G.marginals, categories)
end

"""Fit a Gaussian copula model to discrete multivariate data using maximum likelihood estimation."""
function fit_mle(::Type{GaussianCopula}, data::AbstractMatrix{<:Integer}; exact_marginal::Bool = true, kwargs...)
    return _fit_copula(data, nothing, exact_marginal; kwargs...)
end

function fit_mle(
    ::Type{GaussianCopula}, Σ::PDMat{<:Real}, data::AbstractMatrix{<:Integer};
    weights = nothing, exact_marginal::Bool = true,
)
    return _fit_copula(data, nothing, exact_marginal, Σ; weights)
end

function fit_mle(
    ::Type{GaussianCopula}, marginals::Vector{<:DiscreteUnivariateDistribution}, data::AbstractMatrix{<:Integer};
    kwargs...,
)
    return _fit_copula(data, marginals; kwargs...)
end

function _fit_copula(
    data, marginals, exact_marginal = true, Σ = nothing;
    weights = nothing,
    samples::Int = 10000,
    adaptative_threshold::Int = 100,  # Accepted for backwards compatibility
    mi_abs_tol::Float64 = 1e-5,
)
    CM.validate_discrete_data(data)
    N, M = size(data)
    if !isnothing(Σ)
        CM.validate_correlation_matrix(Σ.mat)
        size(Σ, 1) == M || throw(CM.DataValidationError(
            "Correlation matrix dimension ($(size(Σ, 1))) must match number of variables ($M)",
        ))
    end
    weights = CM.row_weights(weights, N)

    try
        if isnothing(marginals)
            marginals = [Marginal._extract_marginal(col, exact_marginal, weights) for col in eachcol(data)]
        elseif length(marginals) != M
            throw(CM.DataValidationError("Number of marginals ($(length(marginals))) must match number of variables ($M)"))
        end

        isnothing(Σ) || return GaussianCopula(Σ, marginals)
        if M == 1 || all(m -> Marginal.number_bins(m) == 1, marginals)
            return GaussianCopula(PDMat(Matrix{Float64}(I, M, M)), marginals)
        end

        mi = isnothing(weights) ? mutual_information(data; adjusted = true) :
             _weighted_mutual_information(data, weights)
        all(isfinite, mi) || throw(CM.NumericalInstabilityError("Mutual information matrix contains non-finite values"))
        return _fit_mle_mi_matrix(marginals, mi, samples, mi_abs_tol)
    catch e
        CM.wrap_fitting_error(e, "Failed to fit Gaussian copula model")
    end
end

function _fit_mle_mi_matrix(marginals, mi, samples, mi_abs_tol)
    M = length(marginals)
    corr_up = zeros(M, M)
    for i in 1:M, j in (i+1):M
        target = mi[i, j]
        target < mi_abs_tol && continue
        pair = [marginals[i], marginals[j]]
        obj_fun(t) = obj_using_samples(t, samples, pair, target)
        try
            ϵ = eps(Float64)
            ρ = find_zero(obj_fun, (-ϵ, 1.0 + ϵ), Bisection())
            -1 <= ρ <= 1 || throw(CM.NumericalInstabilityError("Invalid correlation estimate: $ρ"))
            corr_up[i, j] = ρ
        catch e
            e isa CM.NumericalInstabilityError && rethrow()
            throw(CM.NumericalInstabilityError("Failed to estimate correlation for variables $i and $j", e))
        end
    end

    # Correct numerical errors: ensure symmetric positive-definite correlation matrix
    try
        B = corr_up + corr_up' + diagm(ones(M))
        F = eigen(B)
        D, V = F.values, F.vectors

        if any(!isfinite, D) || any(!isfinite, V)
            throw(
                CM.NumericalInstabilityError("Eigendecomposition produced non-finite values", "matrix diagonalization"),
            )
        end

        corr_mat_fixed = V * diagm(max.(D, 1e-10)) * V'
        corr_mat_fixed = (corr_mat_fixed + corr_mat_fixed') / 2

        if any(!isfinite, corr_mat_fixed)
            throw(
                CM.NumericalInstabilityError(
                    "Correlation matrix contains non-finite values after correction",
                    "matrix correction",
                ),
            )
        end

        return GaussianCopula(PDMat(corr_mat_fixed), marginals)
    catch e
        CM.wrap_fitting_error(e, "Failed to construct valid correlation matrix")
    end
end

end
