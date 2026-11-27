module LingXiaoBaseUnitfulExt

using LingXiaoBase: LingXiaoBase, HybridUnits, MhdUnits, NormalizedUnits, PhysicalUnits,
    QUANTITY_KINDS, _KB_SI, _canonical_kind, _si2no, _unit_scale
using Unitful: Unitful

function _si_unit(kind::Symbol)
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
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
end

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

function LingXiaoBase._strip_si_loose(q::Unitful.Quantity, kind::Symbol)::Float64
    u = _si_unit(kind)
    if Unitful.dimension(q) != Unitful.dimension(u)
        throw(ArgumentError("expected a $kind quantity (e.g. $(_example(kind))), got $q"))
    end
    return Float64(Unitful.ustrip(u, q))
end

function LingXiaoBase._strip_si_strict(q::Unitful.Quantity, kind::Symbol)::Float64
    u = _si_unit(kind)
    if Unitful.dimension(q) != Unitful.dimension(u)
        throw(ArgumentError("expected a $kind quantity (e.g. $(_example(kind))), got $q"))
    end
    return Float64(Unitful.ustrip(u, q))
end

function _temperature_si(q::Unitful.Quantity)::Float64
    d = Unitful.dimension(q)
    if d == Unitful.dimension(Unitful.u"K")
        return Float64(Unitful.ustrip(Unitful.u"K", q))
    elseif d == Unitful.dimension(Unitful.u"J")
        return Float64(Unitful.ustrip(Unitful.u"J", q)) / _KB_SI
    end
    throw(ArgumentError("expected a temperature (e.g. $(_example(:temperature))), got $q"))
end

function LingXiaoBase.to_code(us::PhysicalUnits, kind::Symbol, x::Unitful.Quantity)::Float64
    k = _canonical_kind(kind)
    if k === :temperature
        return _temperature_si(x) * _si2no(us, k)
    elseif k === :dimensionless
        Unitful.dimension(x) == Unitful.NoDims ||
            throw(ArgumentError("expected a dimensionless value, got $x"))
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    return LingXiaoBase._strip_si_strict(x, k) * _si2no(us, k)
end

function LingXiaoBase.to_code(::NormalizedUnits, kind::Symbol, x::Unitful.Quantity)
    if Unitful.dimension(x) == Unitful.NoDims
        return Float64(Unitful.ustrip(Unitful.NoUnits, x))
    end
    throw(
        ArgumentError(
            "NormalizedUnits takes bare numbers in code units; got the physical quantity $x for $kind. " *
                "Use PhysicalUnits/PlanetaryUnits to supply physical inputs."
        )
    )
end

function LingXiaoBase.to_code(::NormalizedUnits, x::Unitful.Quantity, kind::Symbol)
    throw(ArgumentError("Cannot convert Unitful.Quantity ($kind) with NormalizedUnits"))
end

@inline function LingXiaoBase.to_code(u::MhdUnits, val::Unitful.Quantity, kind::Symbol)::Float64
    return LingXiaoBase._strip_si_loose(val, kind) / _unit_scale(u, kind)
end

@inline function LingXiaoBase.to_code(u::MhdUnits, kind::Symbol, val::Unitful.Quantity)::Float64
    return LingXiaoBase._strip_si_loose(val, kind) / _unit_scale(u, kind)
end

@inline function LingXiaoBase.to_code(u::HybridUnits, val::Unitful.Quantity, kind::Symbol)
    return LingXiaoBase._strip_si_loose(val, kind) / _unit_scale(u, kind)
end

@inline function LingXiaoBase.to_code(u::HybridUnits, kind::Symbol, val::Unitful.Quantity)
    return LingXiaoBase._strip_si_loose(val, kind) / _unit_scale(u, kind)
end

function LingXiaoBase._to_physical_unitful(us::PhysicalUnits, kind::Symbol, x::Real)
    k = _canonical_kind(kind)
    k === :dimensionless && return Float64(x)
    return (Float64(x) / _si2no(us, k)) * _si_unit(k)
end

function LingXiaoBase._to_physical_unitful(us::PhysicalUnits, kind::Symbol, x::Real, unit)
    k = _canonical_kind(kind)
    q = LingXiaoBase._to_physical_unitful(us, k, x)
    if k === :temperature && Unitful.dimension(unit) == Unitful.dimension(Unitful.u"J")
        return Unitful.uconvert(unit, Unitful.ustrip(Unitful.u"K", q) * _KB_SI * Unitful.u"J")
    end
    return Unitful.uconvert(unit, q)
end

end # module LingXiaoBaseUnitfulExt
