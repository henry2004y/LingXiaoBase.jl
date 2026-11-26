"""
    AbstractPlasmaProblem

Abstract supertype for plasma simulation problem specifications passed to `init` or `solve`.
"""
abstract type AbstractPlasmaProblem end

"""
    AbstractPlasmaSimulation

Abstract supertype for all plasma solver simulation drivers (`Simulation`, `FluidSolver`,
`HybridSimulation`, `ImplicitPICSimulation`, `ExplicitPICSimulation`, etc.).
"""
abstract type AbstractPlasmaSimulation end

"""
    AbstractPlasmaGrid{ND}

Abstract supertype for `ND`-dimensional spatial or phase-space grids.
"""
abstract type AbstractPlasmaGrid{ND} end

"""
    AbstractPlasmaUnits

Abstract supertype for unit conversion and plasma normalization systems.
"""
abstract type AbstractPlasmaUnits end

"""
    AbstractPlasmaSpecies

Abstract supertype for ion, electron, or neutral particle/fluid species descriptors.
"""
abstract type AbstractPlasmaSpecies end

"""
    AbstractObstacle

Abstract supertype for immersed obstacles and planetary bodies carrying boundary conditions.
"""
abstract type AbstractObstacle end

"""
    AbstractGeoShape

Abstract supertype for pure `isbits` or functional 3D signed-distance shapes.
"""
abstract type AbstractGeoShape end

"""
    AbstractCallback

Abstract supertype for diagnostic, visualization, and checkpoint callbacks invoked during stepping.
"""
abstract type AbstractCallback end

"""
    AbstractTimedObject

Mixin supertype for solver objects carrying a `TimerOutput` field named `timer`.
"""
abstract type AbstractTimedObject end

"""
    simulation_time(sim::AbstractPlasmaSimulation) -> Real

Return the current physical or normalized simulation time of `sim`.
"""
simulation_time(sim::AbstractPlasmaSimulation) = sim.time

"""
    simulation_step(sim::AbstractPlasmaSimulation) -> Integer

Return the current integer time-step counter of `sim`.
"""
simulation_step(sim::AbstractPlasmaSimulation) = sim.step

"""
    grid(sim::AbstractPlasmaSimulation)

Return the underlying spatial or AMR grid object of `sim`.
"""
grid(sim::AbstractPlasmaSimulation) = sim.grid

"""
    units(sim::AbstractPlasmaSimulation)

Return the unit/normalization system associated with `sim`.
"""
units(sim::AbstractPlasmaSimulation) = sim.units

"""
    timer(obj::AbstractTimedObject) -> TimerOutput

Return the `TimerOutput` profiler attached to `obj`.
"""
@inline timer(obj::AbstractTimedObject)::TimerOutput = obj.timer

"""
    reset_timer!(obj::AbstractTimedObject)

Reset all accumulated timings on `obj`'s `TimerOutput`.
"""
function TimerOutputs.reset_timer!(obj::AbstractTimedObject)
    TimerOutputs.reset_timer!(timer(obj))
    return nothing
end

"""
    print_timer([io::IO = stdout], obj::AbstractTimedObject; allocations::Bool = true, sortby::Symbol = :time)

Print the hierarchical `TimerOutputs` table for `obj`.
"""
function TimerOutputs.print_timer(
        io::IO, obj::AbstractTimedObject;
        allocations::Bool = true, sortby::Symbol = :time
    )
    TimerOutputs.print_timer(io, timer(obj); allocations = allocations, sortby = sortby)
    println(io)
    return nothing
end

TimerOutputs.print_timer(obj::AbstractTimedObject; kwargs...) = TimerOutputs.print_timer(stdout, obj; kwargs...)
