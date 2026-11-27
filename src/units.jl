# ==============================================================================
# Unified Plasma Unit & Normalization Systems
# ==============================================================================

# Exact CODATA 2018 scalar constants (matching PlasmaPopulations.jl) so
# LingXiaoBase stays free of heavy dependencies.
const _MP_SI = 1.67262192369e-27
const _ME_SI = 9.1093837015e-31
const _E_SI = 1.602176634e-19
const _KB_SI = 1.380649e-23
const _C_SI = 299792458.0
const _MU0_SI = 1.25663706212e-6
const _RE_SI = 6.371e6

"""
    AbstractUnitSystem

Alias for [`AbstractPlasmaUnits`](@ref), retained for solver compatibility.
"""
const AbstractUnitSystem = AbstractPlasmaUnits

"""
    NormalizedUnits()

Dimensionless unit system where every quantity is already in code units.
Passing a `Unitful.Quantity` to `to_code` raises an `ArgumentError`.
"""
struct NormalizedUnits <: AbstractPlasmaUnits end

# ------------------------------------------------------------------------------
# HybridUnits (Alfvénic / ion-inertial normalization for hybrid-Vlasov solvers)
# ------------------------------------------------------------------------------

"""
    HybridUnits(; B0=1e-9, n0=5e6, m_i=_MP_SI, q_i=_E_SI, mu0=_MU0_SI, T=Float64)

Alfvénic + ion-inertial normalization container (`vA = 1`, `Omega_ci = 1`, `di = 1`).
"""
struct HybridUnits{T <: AbstractFloat} <: AbstractPlasmaUnits
    B0::T
    n0::T
    m_i::T
    q_i::T
    vA::T
    Omega_ci::T
    di::T
    E0::T
    J0::T
    P0::T
end

function HybridUnits(;
        B0::Real = 1.0e-9,
        n0::Real = 5.0e6,
        m_i::Real = _MP_SI,
        q_i::Real = _E_SI,
        mu0::Real = _MU0_SI,
        T::Type{<:AbstractFloat} = Float64,
    )
    B0_T = T(B0)
    n0_T = T(n0)
    mi_T = T(m_i)
    qi_T = T(q_i)
    mu0_T = T(mu0)
    vA = B0_T / sqrt(mu0_T * n0_T * mi_T)
    Omega_ci = qi_T * B0_T / mi_T
    di = vA / Omega_ci
    E0 = vA * B0_T
    J0 = B0_T / (mu0_T * di)
    P0 = (B0_T^2) / mu0_T
    return HybridUnits{T}(B0_T, n0_T, mi_T, qi_T, vA, Omega_ci, di, E0, J0, P0)
end

to_normalized_velocity(u_si, units::HybridUnits) = u_si / units.vA
to_si_velocity(u_norm, units::HybridUnits) = u_norm * units.vA

to_normalized_length(x_si, units::HybridUnits) = x_si / units.di
to_si_length(x_norm, units::HybridUnits) = x_norm * units.di

to_normalized_time(t_si, units::HybridUnits) = t_si * units.Omega_ci
to_si_time(t_norm, units::HybridUnits) = t_norm / units.Omega_ci

to_normalized_B(B_si, units::HybridUnits) = B_si / units.B0
to_si_B(B_norm, units::HybridUnits) = B_norm * units.B0

to_normalized_E(E_si, units::HybridUnits) = E_si / units.E0
to_si_E(E_norm, units::HybridUnits) = E_norm * units.E0

to_normalized_density(n_si, units::HybridUnits) = n_si / units.n0
to_si_density(n_norm, units::HybridUnits) = n_norm * units.n0

# ------------------------------------------------------------------------------
# MhdUnits & PlanetaryMhdUnits (BATSRUS / FLX normalization: mu0 = 1)
# ------------------------------------------------------------------------------

"""
    MhdUnits(; L0=_RE_SI, rho0=1e6*_MP_SI, U0=1e5)

Physical MHD unit system following BATS-R-US / FLX normalization (`mu0 = 1` in code units).
Accepts either SI `Real` scalars or `Unitful.Quantity` inputs (when `Unitful` is loaded).
"""
struct MhdUnits <: AbstractPlasmaUnits
    L0::Float64
    U0::Float64
    T0::Float64
    rho0::Float64
    n0::Float64
    P0::Float64
    B0::Float64
    E0::Float64
    J0::Float64
    c_no::Float64
end

# Hooks extended by LingXiaoBaseUnitfulExt
@inline function _strip_si_loose(x::Real, ::Symbol)::Float64
    return Float64(x)
end
@inline function _strip_si_loose(x, kind::Symbol)::Float64
    throw(ArgumentError("Expected Real or Unitful.Quantity for $kind (load Unitful to pass quantities), got $(typeof(x))"))
end

function MhdUnits(;
        L0 = _RE_SI,
        rho0 = 1.0e6 * _MP_SI,
        U0 = 1.0e5,
    )
    l0 = _strip_si_loose(L0, :length)
    r0 = _strip_si_loose(rho0, :density)
    u0 = _strip_si_loose(U0, :velocity)
    (l0 > 0 && r0 > 0 && u0 > 0) || throw(ArgumentError("MhdUnits: L0, rho0, U0 must be positive"))
    t0 = l0 / u0
    p0 = r0 * u0 * u0
    b0 = sqrt(_MU0_SI * p0)
    e0 = u0 * b0
    j0 = b0 / (_MU0_SI * l0)
    n0 = r0 / _MP_SI
    c_no = _C_SI / u0
    return MhdUnits(l0, u0, t0, r0, n0, p0, b0, e0, j0, c_no)
end

"""
    PlanetaryMhdUnits(; R_planet=_RE_SI, n_ref=1e6, U_ref=1e5)

Convenience [`MhdUnits`](@ref) constructor for planetary magnetosphere simulations.
"""
function PlanetaryMhdUnits(;
        R_planet = _RE_SI,
        n_ref = 1.0e6,
        U_ref = 1.0e5,
    )
    l0 = _strip_si_loose(R_planet, :length)
    n0 = _strip_si_loose(n_ref, :number_density)
    u0 = _strip_si_loose(U_ref, :velocity)
    return MhdUnits(; L0 = l0, rho0 = n0 * _MP_SI, U0 = u0)
end

# ------------------------------------------------------------------------------
# PhysicalUnits / PICUnits / PlanetaryUnits (FLEKS CGS-Gaussian, c = 1)
# ------------------------------------------------------------------------------

"""
    PhysicalUnits(; L, c=nothing, scaling=1.0)
    PICUnits

FLEKS normalized CGS-Gaussian unit system (`c = 1` and proton `q/m = 1` in code units).
Requires `Unitful` quantities for dimensional inputs (`L`, and `c` when provided).
"""
struct PhysicalUnits <: AbstractPlasmaUnits
    L0::Float64
    U0::Float64
    T0::Float64
    M0::Float64
    rho0::Float64
    n0::Float64
    B0::Float64
    E0::Float64
    P0::Float64
    J0::Float64
    scaling::Float64
end

const PICUnits = PhysicalUnits

function _strip_si_strict(x, kind::Symbol)::Float64
    throw(ArgumentError("expected a $kind quantity with units (e.g. via Unitful), got $(repr(x))"))
end

function PhysicalUnits(; L, c = nothing, scaling::Real = 1.0)
    L0 = _strip_si_strict(L, :length)
    U0 = c === nothing ? _C_SI : _strip_si_strict(c, :velocity)
    (L0 > 0 && U0 > 0) || throw(ArgumentError("PhysicalUnits: L and c must be positive"))
    scaling > 0 || throw(ArgumentError("PhysicalUnits: scaling must be positive"))
    S = Float64(scaling)
    T0 = L0 / U0
    M0 = 1.0e7 * L0 * (_MP_SI / _E_SI * S)^2
    rho0 = M0 / L0^3
    n0 = rho0 / _MP_SI
    B0 = sqrt(1.0e-7 * rho0) * U0
    E0 = U0 * B0
    P0 = rho0 * U0^2
    Lcgs = 100.0 * L0
    Ucgs = 100.0 * U0
    Mcgs = 1000.0 * M0
    Qcgs = sqrt(Mcgs * Lcgs) * Ucgs
    Jcgs = Qcgs * Ucgs / Lcgs^3
    J0 = Jcgs / (1.0e-5 * Ucgs)
    return PhysicalUnits(L0, U0, T0, M0, rho0, n0, B0, E0, P0, J0, S)
end

"""
    PlanetaryUnits(R_planet; c=nothing, scaling=1.0)

Convenience [`PhysicalUnits`](@ref) whose code length unit is `R_planet`.
"""
PlanetaryUnits(R_planet; c = nothing, scaling::Real = 1.0) =
    PhysicalUnits(; L = R_planet, c = c, scaling = scaling)

code_speed_of_light(::AbstractPlasmaUnits) = 1.0

# ------------------------------------------------------------------------------
# Quantity kinds & conversion scales
# ------------------------------------------------------------------------------

const QUANTITY_KINDS = (
    :length, :time, :velocity, :number_density, :mass_density, :magnetic_field,
    :electric_field, :pressure, :current_density, :temperature, :energy, :frequency,
    :rate_coefficient, :cross_section, :source_rate, :mass, :charge, :resistivity,
    :hyper_resistivity, :dimensionless,
)

@inline function _canonical_kind(kind::Symbol)::Symbol
    kind === :density && return :mass_density
    kind === :magnetic && return :magnetic_field
    kind === :B && return :magnetic_field
    kind === :electric && return :electric_field
    kind === :E && return :electric_field
    kind === :current && return :current_density
    return kind
end

function _si2no(us::PhysicalUnits, kind::Symbol)::Float64
    k = _canonical_kind(kind)
    k === :length && return 1.0 / us.L0
    k === :time && return 1.0 / us.T0
    k === :velocity && return 1.0 / us.U0
    k === :number_density && return 1.0 / us.n0
    k === :mass_density && return 1.0 / us.rho0
    k === :magnetic_field && return 1.0 / us.B0
    k === :electric_field && return 1.0 / us.E0
    k === :pressure && return 1.0 / us.P0
    k === :current_density && return 1.0 / us.J0
    k === :temperature && return _KB_SI / (_MP_SI * us.U0^2)
    k === :energy && return 1.0 / (_MP_SI * us.U0^2)
    k === :frequency && return us.T0
    k === :rate_coefficient && return us.n0 * us.T0
    k === :cross_section && return us.n0 * us.L0
    k === :source_rate && return us.T0 / us.n0
    k === :mass && return 1.0 / _MP_SI
    k === :charge && return 1.0 / _E_SI
    k === :resistivity && return us.J0 / us.E0
    k === :hyper_resistivity && return us.J0 / (us.E0 * us.L0^2)
    k === :dimensionless && return 1.0
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
end

@inline function _unit_scale(u::MhdUnits, kind::Symbol)::Float64
    k = _canonical_kind(kind)
    k === :length && return u.L0
    k === :velocity && return u.U0
    k === :time && return u.T0
    k === :mass_density && return u.rho0
    k === :number_density && return u.n0
    k === :pressure && return u.P0
    k === :magnetic_field && return u.B0
    k === :electric_field && return u.E0
    k === :current_density && return u.J0
    k === :frequency && return inv(u.T0)
    k === :dimensionless && return 1.0
    throw(ArgumentError("Unknown quantity kind for MhdUnits: :$kind"))
end

@inline function _unit_scale(u::HybridUnits, kind::Symbol)
    k = _canonical_kind(kind)
    k === :length && return u.di
    k === :velocity && return u.vA
    k === :time && return inv(u.Omega_ci)
    k === :frequency && return u.Omega_ci
    k === :number_density && return u.n0
    k === :mass_density && return u.n0 * u.m_i
    k === :magnetic_field && return u.B0
    k === :electric_field && return u.E0
    k === :current_density && return u.J0
    k === :pressure && return u.P0
    k === :mass && return u.m_i
    k === :charge && return u.q_i
    k === :dimensionless && return one(u.B0)
    throw(ArgumentError("Unknown quantity kind for HybridUnits: :$kind"))
end

function si2no_factors(us::PhysicalUnits)
    return (
        Si2NoL = _si2no(us, :length), Si2NoV = _si2no(us, :velocity),
        Si2NoRho = _si2no(us, :mass_density), Si2NoB = _si2no(us, :magnetic_field),
        Si2NoE = _si2no(us, :electric_field), Si2NoP = _si2no(us, :pressure),
        Si2NoJ = _si2no(us, :current_density), Si2NoT = _si2no(us, :time),
        Si2NoN = _si2no(us, :number_density),
    )
end

Base.show(io::IO, us::PhysicalUnits) = print(
    io,
    "PhysicalUnits(L0=", us.L0, " m, U0=", us.U0, " m/s, n0=", us.n0, " m^-3, B0=", us.B0,
    " T, scaling=", us.scaling, ")"
)

"""
    to_code(u::AbstractPlasmaUnits, kind::Symbol, x)
    to_code(u::AbstractPlasmaUnits, val, kind::Symbol)

Convert a physical scalar/quantity/tuple/vector `x` into normalized code units.
"""
function to_code end

to_code(u::AbstractPlasmaUnits, kind::Symbol, x::Tuple) = map(v -> to_code(u, kind, v), x)
to_code(u::AbstractPlasmaUnits, kind::Symbol, x::AbstractVector) = Tuple(to_code(u, kind, v) for v in x)
to_code(::AbstractPlasmaUnits, ::Symbol, ::Nothing) = nothing

function to_code(us::PhysicalUnits, kind::Symbol, x::Real)::Float64
    k = _canonical_kind(kind)
    k === :dimensionless && return Float64(x)
    k in QUANTITY_KINDS || throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
    iszero(x) && return 0.0
    throw(ArgumentError("PhysicalUnits requires Unitful units for $kind inputs; got bare number $x"))
end

function to_code(::NormalizedUnits, kind::Symbol, x::Real)::Float64
    k = _canonical_kind(kind)
    k === :dimensionless || k in QUANTITY_KINDS ||
        throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))
    return Float64(x)
end

@inline to_code(::NormalizedUnits, val::Real, ::Symbol)::Float64 = Float64(val)
@inline to_code(u::MhdUnits, val::Real, kind::Symbol)::Float64 = Float64(val) / _unit_scale(u, kind)
@inline to_code(u::MhdUnits, kind::Symbol, val::Real)::Float64 = Float64(val) / _unit_scale(u, kind)
@inline to_code(u::HybridUnits, val::Real, kind::Symbol) = val / _unit_scale(u, kind)
@inline to_code(u::HybridUnits, kind::Symbol, val::Real) = val / _unit_scale(u, kind)

"""
    to_physical(u::AbstractPlasmaUnits, kind::Symbol, x[, unit])
    to_physical(u::AbstractPlasmaUnits, val::Real, kind::Symbol)

Convert a normalized code-unit value back to physical/SI units.
For `PhysicalUnits`, returns a `Unitful.Quantity` (requires `Unitful` loaded).
"""
function to_physical end

function _to_physical_unitful(args...)
    error("Unitful must be loaded (`using Unitful`) to convert PhysicalUnits code values to physical quantities.")
end

@inline to_physical(us::PhysicalUnits, kind::Symbol, x::Real) = _to_physical_unitful(us, kind, x)
@inline to_physical(us::PhysicalUnits, kind::Symbol, x::Real, unit) = _to_physical_unitful(us, kind, x, unit)

to_physical(::NormalizedUnits, kind::Symbol, x::Real) = throw(
    ArgumentError("NormalizedUnits has no physical scale; cannot convert $kind back to physical units")
)
to_physical(::NormalizedUnits, kind::Symbol, x::Real, unit) = throw(
    ArgumentError("NormalizedUnits has no physical scale; cannot convert $kind back to physical units")
)

@inline to_physical(::NormalizedUnits, val::Real, ::Symbol)::Float64 = Float64(val)
@inline to_physical(u::MhdUnits, val::Real, kind::Symbol)::Float64 = Float64(val) * _unit_scale(u, kind)
@inline to_physical(u::MhdUnits, kind::Symbol, val::Real)::Float64 = Float64(val) * _unit_scale(u, kind)
@inline to_physical(u::HybridUnits, val::Real, kind::Symbol) = val * _unit_scale(u, kind)
@inline to_physical(u::HybridUnits, kind::Symbol, val::Real) = val * _unit_scale(u, kind)
