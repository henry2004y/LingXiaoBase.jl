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
    contains_point(shape::AbstractGeoShape, x, y, z, ndim::Integer) -> Bool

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

"""
    BoxShape{FT<:AbstractFloat} <: AbstractGeoShape

Axis-aligned box centered at `center` with half-extents `half_extents`.
"""
struct BoxShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    half_extents::SVector{3, FT}
end

function BoxShape(
        cx::Real, cy::Real, cz::Real,
        hx::Real, hy::Real, hz::Real,
    )
    FT = promote_type(Float64, typeof(cx), typeof(cy), typeof(cz), typeof(hx), typeof(hy), typeof(hz))
    return BoxShape{FT}(SVector{3, FT}(cx, cy, cz), SVector{3, FT}(hx, hy, hz))
end

function BoxShape(lo::NTuple{3, Real}, hi::NTuple{3, Real})
    FT = promote_type(Float64, eltype(lo), eltype(hi))
    l = SVector{3, FT}(lo)
    h = SVector{3, FT}(hi)
    return BoxShape{FT}(FT(0.5) * (l + h), FT(0.5) * (h - l))
end

@inline function Base.getproperty(s::BoxShape, sym::Symbol)
    if sym === :lo
        return Tuple(getfield(s, :center) - getfield(s, :half_extents))
    elseif sym === :hi
        return Tuple(getfield(s, :center) + getfield(s, :half_extents))
    end
    return getfield(s, sym)
end

Base.propertynames(::BoxShape) = (:center, :half_extents, :lo, :hi)

@inline function signed_distance(s::BoxShape{FT}, x::Real, y::Real, z::Real) where {FT}
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    qx = abs(FT(x) - c[1]) - h[1]
    qy = abs(FT(y) - c[2]) - h[2]
    qz = abs(FT(z) - c[3]) - h[3]
    outside = sqrt(max(qx, zero(FT))^2 + max(qy, zero(FT))^2 + max(qz, zero(FT))^2)
    inside = min(max(qx, max(qy, qz)), zero(FT))
    return outside + inside
end

@inline function contains_point(s::BoxShape, x::Real, y::Real, z::Real, ndim::Integer)::Bool
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    in_x = abs(x - c[1]) <= h[1]
    in_y = ndim < 2 || (abs(y - c[2]) <= h[2])
    in_z = ndim < 3 || (abs(z - c[3]) <= h[3])
    return in_x && in_y && in_z
end

"""
    SphereShape{FT<:AbstractFloat} <: AbstractGeoShape

Sphere centered at `center` with radius `radius`.
"""
struct SphereShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    radius::FT
end

SphereShape(r::Real) = SphereShape{Float64}(SVector{3, Float64}(0.0, 0.0, 0.0), Float64(r))
SphereShape(center::NTuple{3, Real}, radius::Real) =
    SphereShape(center[1], center[2], center[3], radius)
function SphereShape(cx::Real, cy::Real, cz::Real, r::Real)
    FT = promote_type(Float64, typeof(cx), typeof(cy), typeof(cz), typeof(r))
    return SphereShape{FT}(SVector{3, FT}(cx, cy, cz), FT(r))
end

@inline function signed_distance(s::SphereShape{FT}, x::Real, y::Real, z::Real) where {FT}
    return sqrt((FT(x) - s.center[1])^2 + (FT(y) - s.center[2])^2 + (FT(z) - s.center[3])^2) - s.radius
end

@inline function contains_point(s::SphereShape, x::Real, y::Real, z::Real, ndim::Integer)::Bool
    c = s.center
    dx = x - c[1]
    dy = ndim >= 2 ? (y - c[2]) : zero(dx)
    dz = ndim >= 3 ? (z - c[3]) : zero(dx)
    return (dx * dx + dy * dy + dz * dz) <= s.radius * s.radius
end

"""
    CylinderShape{FT<:AbstractFloat} <: AbstractGeoShape

Finite right circular cylinder centered at `center`, oriented along unit vector `axis`
(defaults to `+z`), with `radius` and `half_height`.
"""
struct CylinderShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    axis::SVector{3, FT}
    radius::FT
    half_height::FT
end

function CylinderShape(
        center::SVector{3, FT},
        radius::Real,
        half_height::Real;
        axis::SVector{3, FT} = SVector{3, FT}(0, 0, 1),
    ) where {FT <: AbstractFloat}
    a = axis / norm(axis)
    return CylinderShape{FT}(center, a, FT(radius), FT(half_height))
end

function CylinderShape(r::Real, half_height::Real)
    return CylinderShape(SVector{3, Float64}(0.0, 0.0, 0.0), r, half_height)
end

@inline function signed_distance(s::CylinderShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(x, y, z) - s.center
    zproj = dot(p, s.axis)
    rperp = norm(p - zproj * s.axis)
    dr = rperp - s.radius
    dz = abs(zproj) - s.half_height
    return min(max(dr, dz), zero(FT)) + sqrt(max(dr, zero(FT))^2 + max(dz, zero(FT))^2)
end

"""
    EllipsoidShape{FT<:AbstractFloat} <: AbstractGeoShape

Tri-axial ellipsoid centered at `center` with semi-axes `radii`.
"""
struct EllipsoidShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    radii::SVector{3, FT}
end

function EllipsoidShape(rx::Real, ry::Real, rz::Real; center::SVector{3, Float64} = SVector(0.0, 0.0, 0.0))
    return EllipsoidShape{Float64}(center, SVector{3, Float64}(rx, ry, rz))
end

@inline function signed_distance(s::EllipsoidShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(x, y, z) - s.center
    k0 = norm(p ./ s.radii)
    k0 == zero(FT) && return -minimum(s.radii)
    k1 = norm(p ./ (s.radii .^ 2))
    return k0 * (k0 - one(FT)) / k1
end

"""
    ShellShape{FT<:AbstractFloat} <: AbstractGeoShape

Spherical shell centered at `center` with inner radius `r_inner` and outer radius `r_outer`.
"""
struct ShellShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    r_inner::FT
    r_outer::FT
end

function ShellShape(r_inner::Real, r_outer::Real; center::SVector{3, Float64} = SVector(0.0, 0.0, 0.0))
    return ShellShape{Float64}(center, Float64(r_inner), Float64(r_outer))
end

function ShellShape(center::NTuple{3, Real}, r_inner::Real, r_outer::Real)
    FT = promote_type(Float64, eltype(center), typeof(r_inner), typeof(r_outer))
    return ShellShape{FT}(SVector{3, FT}(center), FT(r_inner), FT(r_outer))
end

@inline function signed_distance(s::ShellShape{FT}, x::Real, y::Real, z::Real) where {FT}
    r = sqrt((FT(x) - s.center[1])^2 + (FT(y) - s.center[2])^2 + (FT(z) - s.center[3])^2)
    return max(r - s.r_outer, s.r_inner - r)
end

@inline function contains_point(s::ShellShape, x::Real, y::Real, z::Real, ndim::Integer)::Bool
    c = s.center
    dx = x - c[1]
    dy = ndim >= 2 ? (y - c[2]) : zero(dx)
    dz = ndim >= 3 ? (z - c[3]) : zero(dx)
    r2 = dx * dx + dy * dy + dz * dz
    return (s.r_inner * s.r_inner <= r2) && (r2 <= s.r_outer * s.r_outer)
end

"""
    ParaboloidShape{FT<:AbstractFloat} <: AbstractGeoShape

Bow-shock-like paraboloid `x <= standoff - curvature * (y^2 + z^2)` along `axis`.
Negative inside (downstream of nose `nose`), positive outside (upstream).
"""
struct ParaboloidShape{FT <: AbstractFloat} <: AbstractGeoShape
    nose::SVector{3, FT}
    axis::SVector{3, FT}
    curvature::FT
end

function ParaboloidShape(
        nose::SVector{3, FT},
        curvature::Real;
        axis::SVector{3, FT} = SVector{3, FT}(1, 0, 0),
    ) where {FT <: AbstractFloat}
    a = axis / norm(axis)
    return ParaboloidShape{FT}(nose, a, FT(curvature))
end

@inline function signed_distance(s::ParaboloidShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(x, y, z) - s.nose
    axial = dot(p, s.axis)
    rperp2 = max(dot(p, p) - axial^2, zero(FT))
    return axial + s.curvature * rperp2
end

"""
    CustomSDFShape{F} <: AbstractGeoShape

Wrapper around a user-supplied callable `f(x, y, z) -> Real` returning a signed distance.
"""
struct CustomSDFShape{F} <: AbstractGeoShape
    f::F
end

@inline signed_distance(s::CustomSDFShape, x::Real, y::Real, z::Real) = s.f(x, y, z)

"""
    UnionShape{A<:AbstractGeoShape, B<:AbstractGeoShape} <: AbstractGeoShape

Boolean union (`min` signed distance) of two `AbstractGeoShape` objects.
"""
struct UnionShape{A <: AbstractGeoShape, B <: AbstractGeoShape} <: AbstractGeoShape
    a::A
    b::B
end

@inline function signed_distance(s::UnionShape, x::Real, y::Real, z::Real)
    return min(signed_distance(s.a, x, y, z), signed_distance(s.b, x, y, z))
end
