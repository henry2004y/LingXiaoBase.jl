using MPI
using LingXiaoBase
using StaticArrays: MVector, SMatrix, SVector
using Test

struct _MockDeviceDenseVector{T} <: DenseVector{T}
    host_data::Vector{T}
end
Base.size(v::_MockDeviceDenseVector) = size(v.host_data)
Base.IndexStyle(::Type{<:_MockDeviceDenseVector}) = IndexLinear()
Base.getindex(v::_MockDeviceDenseVector, i::Int) = error("scalar getindex called on _MockDeviceDenseVector")
Base.setindex!(v::_MockDeviceDenseVector, x, i::Int) = error("scalar setindex! called on _MockDeviceDenseVector")
Base.pointer(::_MockDeviceDenseVector) = error("host pointer() called on non-host DenseArray!")
Base.unsafe_convert(::Type{Ptr{T}}, ::_MockDeviceDenseVector{T}) where {T} =
    error("host unsafe_convert(Ptr) called on non-host DenseArray!")
Base.copyto!(dst::Vector{T}, src::_MockDeviceDenseVector{T}) where {T} = (copyto!(dst, src.host_data); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, src::Vector{T}) where {T} = (copyto!(dst.host_data, src); dst)
Base.copyto!(dst::Vector{T}, doffs::Integer, src::_MockDeviceDenseVector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst, doffs, src.host_data, soffs, n); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, doffs::Integer, src::Vector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst.host_data, doffs, src, soffs, n); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, doffs::Integer, src::_MockDeviceDenseVector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst.host_data, doffs, src.host_data, soffs, n); dst)

MPI.Init()

comm = MPI.COMM_WORLD
rk = comm_rank(comm)
nr = comm_size(comm)

@testset "LingXiaoBaseMPIExt (rank $rk/$nr)" begin
    @test nr >= 1
    lr = local_comm_rank(comm)
    ls = local_comm_size(comm)
    @test 0 <= lr < ls <= nr
    @test bind_local_gpu!(comm) == -1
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

    @testset "Non-host DenseArray MPI safety" begin
        mbuf = _MockDeviceDenseVector(Float64[rk + 1, 2.0])
        @test !LingXiaoBase._is_host_array(mbuf)
        @test !LingXiaoBase._is_contiguous_dense(mbuf)
        @test LingXiaoBase._is_device_contiguous(mbuf)
        global_reduce!(mbuf, +, comm; gpu_aware = false)
        @test mbuf.host_data == Float64[nr * (nr + 1) ÷ 2, 2.0 * nr]

        mbuf2 = _MockDeviceDenseVector(Float64[rk + 1, 3.0])
        global_reduce!(mbuf2, +, comm; gpu_aware = :auto)
        @test mbuf2.host_data == Float64[nr * (nr + 1) ÷ 2, 3.0 * nr]

        @test_throws ArgumentError global_reduce!(mbuf2, +, comm; gpu_aware = :invalid)

        peer_next = mod(rk + 1, nr)
        peer_prev = mod(rk - 1, nr)
        msend = _MockDeviceDenseVector(Float64[rk + 10.0, rk + 20.0])
        mrecv = _MockDeviceDenseVector(zeros(Float64, 2))
        mpi_p2p_exchange!([peer_next], [msend], [2], [peer_prev], [mrecv], [2], comm; gpu_aware = false)
        @test mrecv.host_data == Float64[peer_prev + 10.0, peer_prev + 20.0]

        mrecv2 = _MockDeviceDenseVector(zeros(Float64, 2))
        mpi_p2p_exchange!([peer_next], [msend], [2], [peer_prev], [mrecv2], [2], comm; gpu_aware = :auto)
        @test mrecv2.host_data == Float64[peer_prev + 10.0, peer_prev + 20.0]
        @test_throws ArgumentError mpi_p2p_exchange!([peer_next], [msend], [2], [peer_prev], [mrecv2], [2], comm; gpu_aware = :invalid)
    end
end

MPI.Finalize()
