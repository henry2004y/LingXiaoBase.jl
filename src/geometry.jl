"""
    signed_distance(shape::AbstractGeoShape, x, y, z) -> Real
    signed_distance(shape::AbstractGeoShape, r::AbstractVector) -> Real

Evaluate the signed distance from point `(x, y, z)` to `shape` (`<= 0` inside or on boundary,
`> 0` outside).
"""
function signed_distance end

@inline signed_distance(shape::AbstractGeoShape, r::AbstractVector) =
    signed_distance(shape, r[1], r[2], r[3])

"""
    contains_point(shape::AbstractGeoShape, x, y, z) -> Bool
    contains_point(shape::AbstractGeoShape, r::AbstractVector) -> Bool

Return `true` when `(x, y, z)` lies inside or on the surface of `shape` (`signed_distance <= 0`).
"""
@inline contains_point(shape::AbstractGeoShape, x, y, z)::Bool =
    signed_distance(shape, x, y, z) <= 0

@inline contains_point(shape::AbstractGeoShape, r::AbstractVector)::Bool =
    contains_point(shape, r[1], r[2], r[3])

"""
    surface_normal(shape::AbstractGeoShape, x, y, z; h = 1.0e-6) -> SVector{3}
    surface_normal(shape::AbstractGeoShape, r::AbstractVector; h = 1.0e-6) -> SVector{3}

Return the unit outward surface normal of `shape` at `(x, y, z)`. Defaults to central
finite differences over `signed_distance`; concrete shapes may override with exact
analytical formulas.
"""
@inline function surface_normal(shape::AbstractGeoShape, x, y, z; h = 1.0e-6)
    inv2h = inv(2 * h)
    gx = (signed_distance(shape, x + h, y, z) - signed_distance(shape, x - h, y, z)) * inv2h
    gy = (signed_distance(shape, x, y + h, z) - signed_distance(shape, x, y - h, z)) * inv2h
    gz = (signed_distance(shape, x, y, z + h) - signed_distance(shape, x, y, z - h)) * inv2h
    nrm = hypot(gx, gy, gz)
    return nrm > 0 ? SVector(gx / nrm, gy / nrm, gz / nrm) : SVector(one(gx), zero(gx), zero(gx))
end

@inline surface_normal(shape::AbstractGeoShape, r::AbstractVector; kwargs...) =
    surface_normal(shape, r[1], r[2], r[3]; kwargs...)
