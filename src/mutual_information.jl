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

using Random: randperm
using StatsBase: countmap, entropy

# Weighted shuffle without replacement for pairs of rows. Takes 1D weights
# and returns pairs of row indices (left, right) and the weight of each pair.
function _weighted_shuffle(weights)
    n = length(weights)
    a, b = randperm(n), randperm(n)
    wa, wb = weights[a], weights[b]
    matches = (Int[], Int[], Float64[])
    i = j = 1
    while i <= n && j <= n
        w = min(wa[i], wb[j])
        map(push!, matches, (a[i], b[j], w))
        wa[i], wb[j] = wa[i] - w, wb[j] - w
        i += iszero(wa[i])
        j += iszero(wb[j])
    end
    return matches
end

function _joint_entropy(x, y, weights)
    joint = countmap(tuple.(x, y), weights)
    return entropy(collect(values(joint)) / sum(weights))
end

_mi(data, ::Nothing) = mutual_information(data; adjusted = true)
_mi(data, weights) = _weighted_mutual_information(data, weights)

function _pairwise_mutual_information(data, weights)
    observed = .!ismissing.(data)
    isnothing(weights) || (observed .&= weights .> 0)
    all(any, eachcol(observed)) || throw(CM.InsufficientDataError("A column has no usable observations"))

    m = size(data, 2)
    mi = zeros(m, m)
    @views for i in 1:m, j in (i+1):m
        keep = observed[:, i] .& observed[:, j]
        any(keep) || throw(CM.InsufficientDataError("Columns $i and $j have no jointly observed values with positive weight"))
        w = isnothing(weights) ? nothing : weights[keep]
        mi[i, j] = mi[j, i] = _mi(data[keep, [i, j]], w)[1, 2]
    end
    return mi
end

function _weighted_mutual_information(data, weights)
    if any(iszero, weights)
        keep = weights .> 0
        data, weights = data[keep, :], weights[keep]
    end
    m = size(data, 2)
    mi = zeros(m, m)    
    cols = findall(col -> !allequal(col) && !allunique(col), eachcol(data))
    length(cols) < 2 && return mi
    left, right, pair_weight = _weighted_shuffle(weights)
    @views for (k, i) in enumerate(cols), j in cols[k+1:end]
        x, y = data[:, i], data[:, j]
        shuffled = (_joint_entropy(x[left], y[right], pair_weight) + _joint_entropy(y[left], x[right], pair_weight)) / 2
        mi[i, j] = mi[j, i] = max(shuffled - _joint_entropy(x, y, weights), 0.0)
    end
    return mi
end
