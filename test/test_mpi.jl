using MPI
using LingXiaoBase
using StaticArrays: SVector
using Test

MPI.Init()

comm = MPI.COMM_WORLD
rk = comm_rank(comm)
nr = comm_size(comm)

@testset "LingXiaoBaseMPIExt (rank $rk/$nr)" begin
    @test nr >= 1
    @test mpi_barrier(comm) === nothing
    @test global_reduce(Float64(rk + 1), +, comm) == Float64(nr * (nr + 1) ÷ 2)
    @test global_reduce(SVector(1.0, Float64(rk)), +, comm) ==
        SVector(Float64(nr), Float64(nr * (nr - 1) ÷ 2))
    @test global_reduce([1.0, Float64(rk + 1)], +, comm) ==
        [Float64(nr), Float64(nr * (nr + 1) ÷ 2)]
    buf = Float64[rk + 1, 2.0]
    global_reduce!(buf, +, comm)
    @test buf == Float64[nr * (nr + 1) ÷ 2, 2.0 * nr]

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
    end
end

MPI.Finalize()
