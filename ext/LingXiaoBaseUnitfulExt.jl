module LingXiaoBaseUnitfulExt

using LingXiaoBase: LingXiaoBase, HermiteUnits, HybridUnits, MhdUnits, NormalizedUnits,
    PhysicalUnits, QUANTITY_KINDS, _KB_SI, _canonical_kind, _si2no, _unit_scale
using Unitful: Unitful

const _KIND_EXAMPLES = Dict{Symbol, String}(
    :length => "100u\"km\"", :time => "1u\"s\"", :velocity => "400u\"km/s\"",
    :number_density => "5u\"cm^-3\"", :mass_density => "1e-20u\"kg/m^3\"",
    :magnetic_field => "10u\"nT\"", :electric_field => "1u\"mV/m\"",
    :pressure => "1u\"nPa\"", :current_density => "1u\"nA/m^2\"",
    :temperature => "1u\"eV\" or 1e4u\"K\"", :energy => "13.6u\"eV\"",
    :frequency => "1e-6u\"s^-1\"", :rate_coefficient => "1e-10u\"cm^3/s\"",
    :cross_section => "1e-19u\"m^2\"", :source_rate => "1e3u\"m^-3*s^-1\"",
    :mass => "16u\"u\"", :charge => "1.602176634e-19u\"C\"",
    :resistivity => "1u\"Ω*m\"", :hyper_resistivity => "1u\"Ω*m^3\"",
)

_example(kind::Symbol) = get(_KIND_EXAMPLES, _canonical_kind(kind), "")

@noinline _throw_unknown_kind_ext(kind::Symbol) =
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))

@noinline _throw_dim_mismatch(kind::Symbol, q) =
    throw(ArgumentError("expected a $kind quantity (e.g. $(_example(kind))), got $q"))

@noinline _throw_temp_error(q) =
    throw(ArgumentError("expected a temperature (e.g. $(_example(:temperature))), got $q"))

@noinline function _throw_norm_unitful_error(kind::Symbol, x)
    throw(
        ArgumentError(
            "NormalizedUnits takes bare numbers in code units; got the physical quantity $x for $kind. " *
                "Use PhysicalUnits/PlanetaryUnits to supply physical inputs."
        )
    )
end

@noinline _throw_dimensionless_error(x) =
    throw(ArgumentError("expected a dimensionless value, got $x"))

Base.@constprop :aggressive @inline function _si_unit(kind::Symbol)
    k = _canonical_kind(kind)
    k === :length && return Unitful.u"m"
    k === :time && return Unitful.u"s"
    k === :velocity && return Unitful.u"m/s"
    k === :number_density && return Unitful.u"m^-3"
    k === :mass_density && return Unitful.u"kg/m^3"
    k === :magnetic_field && return Unitful.u"T"
    k === :electric_field && return Unitful.u"V/m"
    k === :pressure && return Unitful.u"Pa"
    k === :current_density && return Unitful.u"A/m^2"
    k === :temperature && return Unitful.u"K"
    k === :energy && return Unitful.u"J"
    k === :frequency && return Unitful.u"s^-1"
    k === :rate_coefficient && return Unitful.u"m^3/s"
    k === :cross_section && return Unitful.u"m^2"
    k === :source_rate && return Unitful.u"m^-3*s^-1"
    k === :mass && return Unitful.u"kg"
    k === :charge && return Unitful.u"C"
    k === :resistivity && return Unitful.u"Ω*m"
    k === :hyper_resistivity && return Unitful.u"Ω*m^3"
    _throw_unknown_kind_ext(kind)
end

Base.@constprop :aggressive @inline function _strip_si(::Type{T}, q::Unitful.Quantity, kind::Symbol)::T where {T <: AbstractFloat}
    u = _si_unit(kind)
    Unitful.dimension(q) == Unitful.dimension(u) || _throw_dim_mismatch(kind, q)
    return T(Unitful.ustrip(u, q))
end

Base.@constprop :aggressive @inline LingXiaoBase._strip_si_loose(q::Unitful.Quantity, kind::Symbol)::Float64 =
    _strip_si(Float64, q, kind)

Base.@constprop :aggressive @inline function LingXiaoBase._strip_si_loose(::Type{T}, q::Unitful.Quantity, kind::Symbol)::T where {T <: AbstractFloat}
    return _strip_si(T, q, kind)
end

Base.@constprop :aggressive @inline LingXiaoBase._strip_si_strict(q::Unitful.Quantity, kind::Symbol)::Float64 =
    _strip_si(Float64, q, kind)

Base.@constprop :aggressive @inline function _temperature_si(q::Unitful.Quantity)::Float64
    d = Unitful.dimension(q)
    if d == Unitful.dimension(Unitful.u"K")
        return Float64(Unitful.ustrip(Unitful.u"K", q))
    elseif d == Unitful.dimension(Unitful.u"J")
        return Float64(Unitful.ustrip(Unitful.u"J", q)) / _KB_SI
    end
    _throw_temp_error(q)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(us::PhysicalUnits, kind::Symbol, x::Unitful.Quantity)::Float64
    k = _canonical_kind(kind)
    if k === :temperature
        return _temperature_si(x) * _si2no(us, k)
    elseif k === :dimensionless
        Unitful.dimension(x) == Unitful.NoDims || _throw_dimensionless_error(x)
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    return _strip_si(Float64, x, k) * _si2no(us, k)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(::NormalizedUnits, kind::Symbol, x::Unitful.Quantity)::Float64
    if Unitful.dimension(x) == Unitful.NoDims
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    _throw_norm_unitful_error(kind, x)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(nu::NormalizedUnits, x::Unitful.Quantity, kind::Symbol)::Float64
    return LingXiaoBase.to_code(nu, kind, x)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::MhdUnits, val::Unitful.Quantity, kind::Symbol)::Float64
    return _strip_si(Float64, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::MhdUnits, kind::Symbol, val::Unitful.Quantity)::Float64
    return _strip_si(Float64, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::HybridUnits{T}, val::Unitful.Quantity, kind::Symbol)::T where {T}
    return _strip_si(T, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::HybridUnits{T}, kind::Symbol, val::Unitful.Quantity)::T where {T}
    return _strip_si(T, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::HermiteUnits, val::Unitful.Quantity, kind::Symbol)::Float64
    return _strip_si(Float64, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase.to_code(u::HermiteUnits, kind::Symbol, val::Unitful.Quantity)::Float64
    return _strip_si(Float64, val, kind) / _unit_scale(u, kind)
end

Base.@constprop :aggressive @inline function LingXiaoBase._to_physical_unitful(us::PhysicalUnits, kind::Symbol, x::Real)
    k = _canonical_kind(kind)
    k === :dimensionless && return Float64(x)
    return (Float64(x) / _si2no(us, k)) * _si_unit(k)
end

Base.@constprop :aggressive @inline function LingXiaoBase._to_physical_unitful(us::PhysicalUnits, kind::Symbol, x::Real, unit)
    k = _canonical_kind(kind)
    q = LingXiaoBase._to_physical_unitful(us, k, x)
    if k === :temperature && Unitful.dimension(unit) == Unitful.dimension(Unitful.u"J")
        return Unitful.uconvert(unit, Unitful.ustrip(Unitful.u"K", q) * _KB_SI * Unitful.u"J")
    end
    return Unitful.uconvert(unit, q)
end

end # module LingXiaoBaseUnitfulExt
