using MPI
using LingXiaoBase
using StaticArrays: MVector, SMatrix, SVector
using Test

MPI.Init()

comm = MPI.COMM_WORLD
rk = comm_rank(comm)
nr = comm_size(comm)

@testset "LingXiaoBaseMPIExt (rank $rk/$nr)" begin
    @test nr >= 1
    @test mpi_barrier(comm) === nothing
    @test global_reduce(Float64(rk + 1), +, comm) == Float64(nr * (nr + 1) ÷ 2)
    @test global_reduce(ComplexF64(rk + 1, 1.0), +, comm) ==
        ComplexF64(Float64(nr * (nr + 1) ÷ 2), Float64(nr))
    @test global_reduce(SVector(1.0, Float64(rk)), +, comm) ==
        SVector(Float64(nr), Float64(nr * (nr - 1) ÷ 2))
    @test global_reduce(SMatrix{2, 2, Float64}(rk, 1.0, 2.0, -Float64(rk)), +, comm) ==
        SMatrix{2, 2, Float64}(Float64(nr * (nr - 1) ÷ 2), Float64(nr), 2.0 * nr, -Float64(nr * (nr - 1) ÷ 2))
    @test global_reduce([1.0, Float64(rk + 1)], +, comm) ==
        [Float64(nr), Float64(nr * (nr + 1) ÷ 2)]
    buf = Float64[rk + 1, 2.0]
    global_reduce!(buf, +, comm)
    @test buf == Float64[nr * (nr + 1) ÷ 2, 2.0 * nr]

    mv = MVector{2, Float64}(Float64(rk + 1), 2.0)
    global_reduce!(mv, +, comm)
    @test mv == MVector{2, Float64}(Float64(nr * (nr + 1) ÷ 2), 2.0 * nr)

    sub_arr = Float64[rk + 1, 99.0, 2.0]
    global_reduce!(view(sub_arr, 1:2:3), +, comm)
    @test sub_arr == Float64[nr * (nr + 1) ÷ 2, 99.0, 2.0 * nr]

    # Verify StaticArray reduction allocates no heap Vector (at most small Ref boxing if any)
    _alloc_sv_reduce(v, c) = @allocated global_reduce(v, +, c)
    sv_test = SVector(1.0, Float64(rk))
    _alloc_sv_reduce(sv_test, comm)
    @test _alloc_sv_reduce(sv_test, comm) <= 32

    sub = comm_split(comm, rk % 2, rk)
    @test sub !== nothing

    if nr >= 2
        peer_next = mod(rk + 1, nr)
        peer_prev = mod(rk - 1, nr)
        send_peers = [peer_next]
        send_bufs = [Float64[rk + 10.0, rk + 20.0]]
        send_counts = [2]
        recv_peers = [peer_prev]
        recv_bufs = [zeros(Float64, 2)]
        recv_counts = [2]
        mpi_p2p_exchange!(send_peers, send_bufs, send_counts, recv_peers, recv_bufs, recv_counts, comm)
        @test recv_bufs[1] == Float64[peer_prev + 10.0, peer_prev + 20.0]

        rbuf32 = [zeros(Float32, 2)]
        mpi_p2p_exchange!(Int32[peer_next], [Float32[rk + 10, rk + 20]], Int32[2], Int32[peer_prev], rbuf32, Int32[2], comm)
        @test rbuf32[1] == Float32[peer_prev + 10, peer_prev + 20]

        rbuf_i64 = [zeros(Int64, 2)]
        mpi_p2p_exchange!([peer_next], [Int64[rk + 1, rk + 2]], [2], [peer_prev], rbuf_i64, [2], comm)
        @test rbuf_i64[1] == Int64[peer_prev + 1, peer_prev + 2]
    end
end

MPI.Finalize()
