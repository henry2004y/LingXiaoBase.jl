"""
    LingXiaoBase

Zero-solver foundation package defining shared abstract types, `CommonSolve` verbs,
`TimerOutputs` helpers, status bitmasks (`Bit`), signed-distance geometry traits, and
callback interfaces across the LingXiaoPlasma suite.
"""
module LingXiaoBase

using CommonSolve: CommonSolve, init, solve, solve!, step!
using StaticArrays: SVector
using TimerOutputs: TimerOutputs, TimerOutput, print_timer, reset_timer!

include("interfaces.jl")
include("bitflags.jl")
include("geometry.jl")
include("callbacks.jl")

export init, solve, solve!, step!
export AbstractPlasmaProblem, AbstractPlasmaSimulation, AbstractPlasmaGrid
export AbstractPlasmaUnits, AbstractPlasmaSpecies, AbstractObstacle, AbstractGeoShape
export AbstractCallback, AbstractTimedObject
export simulation_time, simulation_step, grid, units
export timer, reset_timer!, print_timer
export Bit
export signed_distance, contains_point, surface_normal
export initialize_callback!, finalize_callback!

end # module LingXiaoBase
