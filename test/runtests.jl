using Test
using Aqua
using LingXiaoBase
using StaticArrays
using TimerOutputs

@testset "LingXiaoBase.jl" begin
    @testset "Code Quality & Hygiene (Aqua.jl)" begin
        Aqua.test_all(
            LingXiaoBase;
            ambiguities = true,
            piracies = true,
            stale_deps = true,
            deps_compat = (check_extras = false,),
        )
    end

    @testset "CommonSolve verbs & abstract hierarchy" begin
        struct DummyProb <: AbstractPlasmaProblem end
        struct DummyUnit <: AbstractPlasmaUnits end
        mutable struct DummyGrid <: AbstractPlasmaGrid{2} end
        mutable struct DummySim <: AbstractPlasmaSimulation
            time::Float64
            step::Int
            grid::DummyGrid
            units::DummyUnit
        end

        sim = DummySim(1.25, 4, DummyGrid(), DummyUnit())
        @test simulation_time(sim) == 1.25
        @test simulation_step(sim) == 4
        @test grid(sim) === sim.grid
        @test units(sim) === sim.units

        for f in (init, solve, solve!, step!)
            @test f isa Function
        end
    end

    @testset "AbstractTimedObject" begin
        struct TimedBox <: AbstractTimedObject
            timer::TimerOutput
        end
        tb = TimedBox(TimerOutput())
        @test timer(tb) === tb.timer
        TimerOutputs.@timeit timer(tb) "work" begin
            sum(1:10)
        end
        io = IOBuffer()
        print_timer(io, tb)
        @test occursin("work", String(take!(io)))
        reset_timer!(tb)
    end

    @testset "Bit status masks (Int32 & UInt32)" begin
        s = Int32(0)
        s = Bit.set_owner(s)
        @test Bit.is_owner(s)
        @test Bit.is_leaf(s)
        @test Bit.is_true_leaf(s)
        s = Bit.set_body(s)
        @test Bit.is_leaf(s)
        @test !Bit.is_true_leaf(s)
        s = Bit.set_refined(s)
        @test !Bit.is_leaf(s)
        s = Bit.set_pic_active(s)
        @test Bit.is_pic_active(s)
        s = Bit.remove_pic_active(s)
        @test !Bit.is_pic_active(s)

        m = Bit.NONE
        m = Bit.set_bit(m, Bit.GAS_SOURCE)
        @test Bit.is_gas_source(m)
        @test Bit.is_fluid(m)
        @test Bit.is_true_leaf(m)
        m = Bit.set_bit(m, Bit.GHOST)
        @test Bit.is_leaf(m)
        @test !Bit.is_true_leaf(m)
        m = Bit.set_bit(m, Bit.SOLID)
        @test Bit.is_solid(m)
        @test !Bit.is_fluid(m)
        m = Bit.clear_bit(m, Bit.SOLID)
        @test Bit.is_fluid(m)
    end

    @testset "AbstractGeoShape & AbstractCallback" begin
        struct UnitSphere <: AbstractGeoShape end
        LingXiaoBase.signed_distance(::UnitSphere, x, y, z) = hypot(x, y, z) - 1.0
        sh = UnitSphere()
        @test signed_distance(sh, 0.0, 0.0, 0.0) ≈ -1.0
        @test contains_point(sh, SVector(0.5, 0.0, 0.0))
        @test !contains_point(sh, 2.0, 0.0, 0.0)
        n = surface_normal(sh, 1.0, 0.0, 0.0)
        @test n ≈ SVector(1.0, 0.0, 0.0) atol = 1.0e-5

        struct NoOpCb <: AbstractCallback end
        cb = NoOpCb()
        @test initialize_callback!(cb, nothing) === nothing
        @test finalize_callback!(cb, nothing) === nothing
    end
end
