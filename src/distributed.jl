# ==============================================================================
# Generic MPI primitives, processor factorization, and SimulatedMPIComm harness
# ==============================================================================

function _compute_process_dims_2d(nr::Int, global_N)::Tuple{Int, Int}
    best_score = (typemax(Int), typemax(Int), typemax(Int), typemax(Int))
    best_dims = (nr, 1)
    for px in 1:nr
        nr % px == 0 || continue
        py = nr ÷ px
        feas = global_N === nothing || (px <= Int(global_N[1]) && py <= Int(global_N[2])) ? 0 : 1
        surf = if global_N === nothing
            0
        else
            lx = Int(global_N[1]) ÷ px
            ly = Int(global_N[2]) ÷ py
            (px > 1 ? ly : 0) + (py > 1 ? lx : 0)
        end
        imbal = (px - py)^2
        order_pen = px >= py ? 0 : 1
        score = (feas, surf, imbal, order_pen)
        if score < best_score
            best_score = score
            best_dims = (px, py)
        end
    end
    return best_dims
end

function _compute_process_dims_3d(nr::Int, global_N)::Tuple{Int, Int, Int}
    best_score = (typemax(Int), typemax(Int), typemax(Int), typemax(Int))
    best_dims = (nr, 1, 1)
    for px in 1:nr
        nr % px == 0 || continue
        rem_yz = nr ÷ px
        for py in 1:rem_yz
            rem_yz % py == 0 || continue
            pz = rem_yz ÷ py
            feas = if global_N === nothing
                0
            else
                (px <= Int(global_N[1]) && py <= Int(global_N[2]) && pz <= Int(global_N[3])) ? 0 : 1
            end
            surf = if global_N === nothing
                0
            else
                lx = Int(global_N[1]) ÷ px
                ly = Int(global_N[2]) ÷ py
                lz = Int(global_N[3]) ÷ pz
                (px > 1 ? ly * lz : 0) + (py > 1 ? lx * lz : 0) + (pz > 1 ? lx * ly : 0)
            end
            imbal = (px - py)^2 + (py - pz)^2 + (px - pz)^2
            order_pen = (px >= py ? 0 : 1) + (py >= pz ? 0 : 1)
            score = (feas, surf, imbal, order_pen)
            if score < best_score
                best_score = score
                best_dims = (px, py, pz)
            end
        end
    end
    return best_dims
end

"""
    compute_process_dims(n_ranks::Integer, dim::Integer, global_N = nothing) -> NTuple{D, Int}
    compute_process_dims(n_ranks::Integer, ::Val{D}, global_N = nothing) -> NTuple{D, Int}

Factor `n_ranks` into an automatic balanced Cartesian processor grid `Px × [Py × [Pz]]`
for spatial dimension `dim ∈ {1, 2, 3}`, minimizing inter-rank halo surface area (when
`global_N` is given) and aspect imbalance (`Px >= Py >= Pz`).
"""
function compute_process_dims(n_ranks::Integer, ::Val{D}, global_N = nothing) where {D}
    nr = Int(n_ranks)
    nr >= 1 || throw(ArgumentError("n_ranks must be >= 1, got $n_ranks"))
    1 <= D <= 3 || throw(ArgumentError("dim must be 1, 2, or 3, got $D"))
    if global_N !== nothing && length(global_N) != D
        throw(ArgumentError("global_N must have length $D, got $(length(global_N))"))
    end
    D == 1 && return (nr,)
    D == 2 && return _compute_process_dims_2d(nr, global_N)
    return _compute_process_dims_3d(nr, global_N)
end

Base.@constprop :aggressive function compute_process_dims(n_ranks::Integer, dim::Integer, global_N = nothing)
    D = Int(dim)
    1 <= D <= 3 || throw(ArgumentError("dim must be 1, 2, or 3, got $dim"))
    D == 1 && return compute_process_dims(n_ranks, Val(1), global_N)
    D == 2 && return compute_process_dims(n_ranks, Val(2), global_N)
    return compute_process_dims(n_ranks, Val(3), global_N)
end

"""
    comm_rank(comm) -> Int

Zero-based rank index within `comm` (`0` when `comm === nothing`).
"""
comm_rank(::Nothing) = 0

"""
    comm_size(comm) -> Int

Total rank count within `comm` (`1` when `comm === nothing`).
"""
comm_size(::Nothing) = 1

"""
    local_comm_rank(comm) -> Int

Zero-based node-local rank index within `comm` (computed via `MPI.COMM_TYPE_SHARED` under
`LingXiaoBaseMPIExt`; `0` when `comm === nothing`).
"""
local_comm_rank(::Nothing) = 0

"""
    local_comm_size(comm) -> Int

Number of ranks on the local shared-memory node within `comm` (computed via
`MPI.COMM_TYPE_SHARED` under `LingXiaoBaseMPIExt`; `1` when `comm === nothing`).
"""
local_comm_size(::Nothing) = 1

"""
    mpi_has_cuda(comm) -> Bool

Return `true` when `comm` is backed by a CUDA-aware MPI library (`MPI.has_cuda()` under
`LingXiaoBaseMPIExt`), and `false` for serial (`nothing`), `SimulatedMPIComm`, or host MPI.
"""
mpi_has_cuda(::Any) = false

"""
    mpi_barrier(comm)

Collectively synchronize all ranks in `comm` (no-op when `comm === nothing`).
"""
mpi_barrier(::Nothing) = nothing

"""
    global_reduce(value, [op = +, ] comm)

Reduce scalar, `SVector`, or `AbstractArray` diagnostic `value` across all ranks in `comm`.
Returns `value` unchanged when `comm === nothing` or single-rank.
"""
@inline global_reduce(value, comm) = global_reduce(value, +, comm)
@inline global_reduce(value, ::Any, ::Nothing) = value

"""
    global_reduce!(buf::AbstractArray, [op = +, ] comm; gpu_aware = :auto) -> buf

In-place elementwise global reduction across all MPI ranks (`MPI.Allreduce!` under
`LingXiaoBaseMPIExt`, deterministic in-process reduction under `SimulatedMPIComm`, and a
no-op when `comm === nothing`). When `buf` resides on a GPU, `gpu_aware ∈ (:auto, true, false)`
controls direct GPU-aware MPI vs host staging (with stream synchronization before GPU-aware calls).
"""
@inline global_reduce!(buf::AbstractArray, comm; gpu_aware::Union{Bool, Symbol} = :auto) =
    global_reduce!(buf, +, comm; gpu_aware = gpu_aware)
@inline function global_reduce!(buf::AbstractArray, ::Any, ::Nothing; gpu_aware::Union{Bool, Symbol} = :auto)
    _validate_gpu_aware_arg(gpu_aware)
    return buf
end

@inline function _validate_gpu_aware_arg(gpu_aware::Union{Bool, Symbol})
    if gpu_aware !== true && gpu_aware !== false && gpu_aware !== :auto
        throw(ArgumentError("gpu_aware must be true, false, or :auto, got $(repr(gpu_aware))"))
    end
    return nothing
end

"""
    mpi_waitall!(reqs[, comm])

Wait until all communication handles in `reqs` complete.
"""
function mpi_waitall! end

"""
    mpi_p2p_exchange!(send_peers, send_bufs, send_counts, recv_peers, recv_bufs, recv_counts, comm; tag=700, gpu_aware=:auto)

Execute a general non-blocking point-to-point vector exchange between arbitrary rank pairs
in `comm` (handling local self-transfers via direct `copyto!`). For device-resident buffers,
`gpu_aware ∈ (:auto, true, false)` selects CUDA-aware direct transfers vs host staging.
"""
function mpi_p2p_exchange! end

"""
    comm_split(comm, color::Int, key::Int)

Split communicator `comm` into disjoint sub-communicators grouped by non-negative `color`
(ordered by `key`). Ranks passing `color < 0` receive `nothing` (mirroring `MPI_UNDEFINED`).
"""
function comm_split end

"""
    SimulatedCluster

Concretely typed in-process channel fabric backing `SimulatedMPIComm` across `n_ranks`
tasks for deterministic lockstep halo exchanges, barriers, and reductions.
"""
struct SimulatedCluster
    n_ranks::Int
    p2p::Array{Channel{Vector{UInt8}}, 3}
    p2p_gen::Matrix{Channel{Vector{UInt8}}}
    reduce_in::Vector{Channel{Vector{UInt8}}}
    reduce_out::Vector{Channel{Vector{UInt8}}}
    barrier_in::Vector{Channel{Nothing}}
    barrier_out::Vector{Channel{Nothing}}
    split_in::Vector{Channel{Tuple{Int, Int, Int}}}
    split_out::Vector{Channel{Any}}
end

function SimulatedCluster(n_ranks::Integer)
    nr = Int(n_ranks)
    nr >= 1 || throw(ArgumentError("n_ranks must be >= 1, got $n_ranks"))
    p2p = [Channel{Vector{UInt8}}(64) for _ in 1:nr, _ in 1:nr, _ in 1:6]
    p2p_gen = [Channel{Vector{UInt8}}(64) for _ in 1:nr, _ in 1:nr]
    reduce_in = [Channel{Vector{UInt8}}(64) for _ in 1:nr]
    reduce_out = [Channel{Vector{UInt8}}(64) for _ in 1:nr]
    barrier_in = [Channel{Nothing}(64) for _ in 1:nr]
    barrier_out = [Channel{Nothing}(64) for _ in 1:nr]
    split_in = [Channel{Tuple{Int, Int, Int}}(64) for _ in 1:nr]
    split_out = [Channel{Any}(64) for _ in 1:nr]
    return SimulatedCluster(nr, p2p, p2p_gen, reduce_in, reduce_out, barrier_in, barrier_out, split_in, split_out)
end

"""
    SimulatedMPIComm(rank, size[, cluster])

In-process deterministic communicator supporting barriers, reductions, communicator splitting,
point-to-point exchanges, and solver halo sweeps inside single-process `Pkg.test()` runs
without requiring `mpiexec`.
"""
struct SimulatedMPIComm
    rank::Int
    size::Int
    cluster::SimulatedCluster
end

SimulatedMPIComm(rank::Integer, size::Integer) =
    SimulatedMPIComm(Int(rank), Int(size), SimulatedCluster(size))

"""
    make_simulated_comms(n_ranks::Integer) -> Vector{SimulatedMPIComm}

Create a coupled set of `n_ranks` `SimulatedMPIComm` handles sharing one `SimulatedCluster`.
"""
function make_simulated_comms(n_ranks::Integer)
    cluster = SimulatedCluster(n_ranks)
    nr = Int(n_ranks)
    return [SimulatedMPIComm(r - 1, nr, cluster) for r in 1:nr]
end

"""
    run_simulated_ranks(fn, comms::AbstractVector{SimulatedMPIComm}) -> Vector

Launch one cooperative coroutine (`@async`) per rank in `comms`, execute `fn(comm)` on
each rank concurrently, and return the rank-ordered vector of results.
"""
function run_simulated_ranks(fn, comms::AbstractVector{SimulatedMPIComm})
    isempty(comms) && throw(ArgumentError("comms must be non-empty"))
    tasks = Task[
        let c = comm
            @async fn(c)
        end for comm in comms
    ]
    return fetch.(tasks)
end

@inline comm_rank(comm::SimulatedMPIComm) = comm.rank
@inline comm_size(comm::SimulatedMPIComm) = comm.size
@inline local_comm_rank(comm::SimulatedMPIComm) = comm.rank
@inline local_comm_size(comm::SimulatedMPIComm) = comm.size

function mpi_barrier(comm::SimulatedMPIComm)
    comm.size == 1 && return nothing
    cl = comm.cluster
    put!(cl.barrier_in[comm.rank + 1], nothing)
    if comm.rank == 0
        for r in 1:(comm.size)
            take!(cl.barrier_in[r])
        end
        for r in 1:(comm.size)
            put!(cl.barrier_out[r], nothing)
        end
    end
    take!(cl.barrier_out[comm.rank + 1])
    return nothing
end

@inline _is_contiguous_dense(A::DenseArray) = _is_host_array(A)
@inline _is_contiguous_dense(A::Base.FastContiguousSubArray) = _is_host_array(A)
@inline _is_contiguous_dense(::AbstractArray) = false

function _vec_to_bytes(v::AbstractArray{T}, n_elem::Int) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits element type, got $T"))
    n_bytes = n_elem * sizeof(T)
    bytes = Vector{UInt8}(undef, n_bytes)
    if _is_contiguous_dense(v)
        GC.@preserve v bytes begin
            unsafe_copyto!(Ptr{UInt8}(pointer(bytes)), Ptr{UInt8}(pointer(v)), n_bytes)
        end
    elseif _is_host_array(v)
        copyto!(reinterpret(T, bytes), 1, v, 1, n_elem)
    else
        tmp = Vector{T}(undef, n_elem)
        copyto!(tmp, 1, v, 1, n_elem)
        GC.@preserve tmp bytes begin
            unsafe_copyto!(Ptr{UInt8}(pointer(bytes)), Ptr{UInt8}(pointer(tmp)), n_bytes)
        end
    end
    return bytes
end

function _bytes_to_vec!(v::AbstractArray{T}, bytes::Vector{UInt8}, n_elem::Int) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits element type, got $T"))
    n_bytes = n_elem * sizeof(T)
    length(bytes) >= n_bytes ||
        throw(ArgumentError("Received $(length(bytes)) bytes, expected $n_bytes bytes"))
    if _is_contiguous_dense(v)
        GC.@preserve v bytes begin
            unsafe_copyto!(Ptr{UInt8}(pointer(v)), Ptr{UInt8}(pointer(bytes)), n_bytes)
        end
    elseif _is_host_array(v)
        copyto!(v, 1, reinterpret(T, bytes), 1, n_elem)
    else
        tmp = Vector{T}(undef, n_elem)
        GC.@preserve tmp bytes begin
            unsafe_copyto!(Ptr{UInt8}(pointer(tmp)), Ptr{UInt8}(pointer(bytes)), n_bytes)
        end
        copyto!(v, 1, tmp, 1, n_elem)
    end
    return nothing
end

function _val_to_bytes(val::T) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits value for SimulatedMPIComm reduction, got $T"))
    bytes = Vector{UInt8}(undef, sizeof(T))
    GC.@preserve bytes unsafe_store!(Ptr{T}(pointer(bytes)), val)
    return bytes
end

function _bytes_to_val(::Type{T}, bytes::Vector{UInt8}) where {T}
    isbitstype(T) || throw(ArgumentError("Expected isbits type for SimulatedMPIComm reduction, got $T"))
    n_bytes = sizeof(T)
    length(bytes) == n_bytes || throw(ArgumentError("Expected $n_bytes bytes for $T, got $(length(bytes))"))
    return GC.@preserve bytes unsafe_load(Ptr{T}(pointer(bytes)))
end

function _sim_reduce_isbits(value::T, op, comm::SimulatedMPIComm) where {T}
    comm.size == 1 && return value
    cl = comm.cluster
    put!(cl.reduce_in[comm.rank + 1], _val_to_bytes(value))
    if comm.rank == 0
        acc = _bytes_to_val(T, take!(cl.reduce_in[1]))
        for r in 2:(comm.size)
            acc = op(acc, _bytes_to_val(T, take!(cl.reduce_in[r])))
        end
        out_bytes = _val_to_bytes(acc)
        for r in 1:(comm.size)
            put!(cl.reduce_out[r], out_bytes)
        end
    end
    return _bytes_to_val(T, take!(cl.reduce_out[comm.rank + 1]))
end

global_reduce(value::Number, op, comm::SimulatedMPIComm) =
    _sim_reduce_isbits(value, op, comm)

global_reduce(value::StaticArray{S, T}, op, comm::SimulatedMPIComm) where {S, T <: Number} =
    _sim_reduce_isbits(value, op, comm)

function global_reduce(value::AbstractArray{T}, op, comm::SimulatedMPIComm) where {T <: Number}
    out = collect(value)
    return global_reduce!(out, op, comm)
end

global_reduce(value::AbstractArray, op, comm::SimulatedMPIComm) =
    map(v -> global_reduce(v, op, comm), value)

function global_reduce!(
        buf::AbstractArray{T},
        op,
        comm::SimulatedMPIComm;
        gpu_aware::Union{Bool, Symbol} = :auto,
    ) where {T <: Number}
    _validate_gpu_aware_arg(gpu_aware)
    isbitstype(T) || throw(ArgumentError("Expected isbits element type for SimulatedMPIComm reduction, got $T"))
    comm.size == 1 && return buf
    cl = comm.cluster
    n = length(buf)
    raw = _vec_to_bytes(buf, n)
    put!(cl.reduce_in[comm.rank + 1], raw)
    if comm.rank == 0
        out_raw = take!(cl.reduce_in[1])
        acc = reinterpret(T, out_raw)
        for r in 2:(comm.size)
            other = reinterpret(T, take!(cl.reduce_in[r]))
            @inbounds for i in 1:n
                acc[i] = op(acc[i], other[i])
            end
        end
        for r in 1:(comm.size)
            put!(cl.reduce_out[r], out_raw)
        end
    end
    res_raw = take!(cl.reduce_out[comm.rank + 1])
    _bytes_to_vec!(buf, res_raw, n)
    return buf
end

function comm_split(comm::SimulatedMPIComm, color::Int, key::Int)
    if comm.size == 1
        return color < 0 ? nothing : SimulatedMPIComm(0, 1)
    end
    cl = comm.cluster
    put!(cl.split_in[comm.rank + 1], (comm.rank, color, key))
    if comm.rank == 0
        entries = Tuple{Int, Int, Int}[take!(cl.split_in[r]) for r in 1:(comm.size)]
        groups = Dict{Int, Vector{Tuple{Int, Int}}}()
        for (rk, col, ky) in entries
            col < 0 && continue
            push!(get!(groups, col, Tuple{Int, Int}[]), (ky, rk))
        end
        results = Vector{Any}(fill(nothing, comm.size))
        for (_col, members) in groups
            sort!(members)
            sub_cl = SimulatedCluster(length(members))
            for (idx, (_ky, orig_rk)) in enumerate(members)
                results[orig_rk + 1] = SimulatedMPIComm(idx - 1, length(members), sub_cl)
            end
        end
        for r in 1:(comm.size)
            put!(cl.split_out[r], results[r])
        end
    end
    res = take!(cl.split_out[comm.rank + 1])
    return res === nothing ? nothing : (res::SimulatedMPIComm)
end

"""
    SimulatedMPIRequest{FT}

Waitable communication handle returned by non-blocking [`SimulatedMPIComm`](@ref)
point-to-point or halo exchanges.
"""
struct SimulatedMPIRequest{FT, Dest <: AbstractArray{FT}}
    recv_chan::Channel{Vector{UInt8}}
    dest_buf::Dest
    n_elem::Int
end

function mpi_waitall!(requests::AbstractVector{<:SimulatedMPIRequest}, _comm = nothing)
    for req in requests
        bytes = take!(req.recv_chan)
        _bytes_to_vec!(req.dest_buf, bytes, req.n_elem)
    end
    return nothing
end

function mpi_p2p_exchange!(
        send_peers::AbstractVector{<:Integer},
        send_bufs::AbstractVector{<:AbstractVector{T}},
        send_counts::AbstractVector{<:Integer},
        recv_peers::AbstractVector{<:Integer},
        recv_bufs::AbstractVector{<:AbstractVector{T}},
        recv_counts::AbstractVector{<:Integer},
        comm::SimulatedMPIComm;
        tag::Int = 700,
        gpu_aware::Union{Bool, Symbol} = :auto,
    ) where {T}
    _validate_gpu_aware_arg(gpu_aware)
    _ = tag
    my_r = comm.rank
    cl = comm.cluster
    self_j = 0
    for i in eachindex(send_peers)
        p = Int(send_peers[i])
        n = Int(send_counts[i])
        n == 0 && continue
        if p == my_r
            while true
                self_j += 1
                if Int(recv_peers[self_j]) == my_r && Int(recv_counts[self_j]) > 0
                    copyto!(recv_bufs[self_j], 1, send_bufs[i], 1, n)
                    break
                end
            end
        else
            put!(cl.p2p_gen[my_r + 1, p + 1], _vec_to_bytes(send_bufs[i], n))
        end
    end
    for j in eachindex(recv_peers)
        p = Int(recv_peers[j])
        n = Int(recv_counts[j])
        (n == 0 || p == my_r) && continue
        bytes = take!(cl.p2p_gen[p + 1, my_r + 1])
        _bytes_to_vec!(recv_bufs[j], bytes, n)
    end
    return nothing
end
