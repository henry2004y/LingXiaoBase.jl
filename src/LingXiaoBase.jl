"""
    LingXiaoBase

Zero-solver foundation package defining shared abstract types, `CommonSolve` verbs,
`TimerOutputs` helpers, status bitmasks (`Bit`), signed-distance geometry traits, and
callback interfaces across the LingXiaoPlasma suite.
"""
module LingXiaoBase

using CommonSolve: CommonSolve, init, solve, solve!, step!
using PrecompileTools: @compile_workload, @setup_workload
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

@setup_workload begin
    @compile_workload begin
        s = Bit.set_owner(Int32(0))
        s = Bit.set_body(s)
        s = Bit.set_pic_active(s)
        _ = Bit.is_leaf(s)
        _ = Bit.is_true_leaf(s)
        _ = Bit.is_pic_active(s)
        _ = Bit.has_bit(Bit.SOLID | Bit.BOUNDARY, Bit.BOUNDARY)
        _ = Bit.clear_bit(Bit.SOLID | Bit.BOUNDARY, Bit.SOLID)
        to = TimerOutput()
        reset_timer!(to)
    end
end

end # module LingXiaoBase
