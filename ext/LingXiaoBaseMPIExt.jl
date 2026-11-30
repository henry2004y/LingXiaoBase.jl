module LingXiaoBaseMPIExt

using LingXiaoBase: _is_contiguous_dense
using MPI: MPI
using StaticArrays: StaticArray
import LingXiaoBase:
    comm_rank,
    comm_size,
    comm_split,
    global_reduce,
    global_reduce!,
    mpi_barrier,
    mpi_has_cuda,
    mpi_p2p_exchange!,
    mpi_waitall!

comm_rank(comm::MPI.Comm) = Int(MPI.Comm_rank(comm))
comm_size(comm::MPI.Comm) = Int(MPI.Comm_size(comm))
mpi_barrier(comm::MPI.Comm) = (MPI.Barrier(comm); nothing)
mpi_has_cuda(::MPI.Comm) = MPI.has_cuda()

function comm_split(comm::MPI.Comm, color::Int, key::Int)
    sub = MPI.Comm_split(comm, color < 0 ? nothing : Cint(color), Cint(key))
    return sub == MPI.COMM_NULL ? nothing : sub
end

global_reduce(value::Number, op::F, comm::MPI.Comm) where {F} = MPI.Allreduce(value, op, comm)

function global_reduce(value::StaticArray{S, T}, op::F, comm::MPI.Comm) where {S, T <: Number, F}
    ref = Ref(value)
    GC.@preserve ref begin
        ptr = Ptr{T}(Base.unsafe_convert(Ptr{typeof(value)}, ref))
        MPI.Allreduce!(MPI.RBuffer(MPI.IN_PLACE, ptr, Cint(length(value)), MPI.Datatype(T)), op, comm)
    end
    return ref[]
end

function global_reduce(value::AbstractArray{T}, op::F, comm::MPI.Comm) where {T <: Number, F}
    out = collect(value)
    MPI.Allreduce!(out, op, comm)
    return out
end

global_reduce(value::AbstractArray, op::F, comm::MPI.Comm) where {F} =
    map(v -> global_reduce(v, op, comm), value)

function global_reduce!(buf::AbstractArray{T}, op::F, comm::MPI.Comm) where {T <: Number, F}
    if _is_contiguous_dense(buf)
        MPI.Allreduce!(buf, op, comm)
        return buf
    end
    tmp = collect(buf)
    MPI.Allreduce!(tmp, op, comm)
    copyto!(buf, tmp)
    return buf
end

function mpi_waitall!(mreqs::MPI.MultiRequest, _comm = nothing)
    MPI.Waitall(mreqs)
    return nothing
end

function mpi_waitall!(requests::AbstractVector{MPI.Request}, _comm = nothing)
    isempty(requests) && return nothing
    reqs = requests isa Vector{MPI.Request} ? requests : collect(requests)
    MPI.Waitall(reqs)
    return nothing
end

function mpi_p2p_exchange!(
        send_peers::AbstractVector{<:Integer},
        send_bufs::AbstractVector{<:AbstractVector{T}},
        send_counts::AbstractVector{<:Integer},
        recv_peers::AbstractVector{<:Integer},
        recv_bufs::AbstractVector{<:AbstractVector{T}},
        recv_counts::AbstractVector{<:Integer},
        comm::MPI.Comm;
        tag::Int = 700,
    ) where {T}
    my_r = comm_rank(comm)
    dt = MPI.Datatype(T)
    n_rem = 0
    for i in eachindex(send_peers)
        (Int(send_counts[i]) > 0 && Int(send_peers[i]) != my_r) && (n_rem += 1)
    end
    for j in eachindex(recv_peers)
        (Int(recv_counts[j]) > 0 && Int(recv_peers[j]) != my_r) && (n_rem += 1)
    end
    mreqs = n_rem > 0 ? MPI.MultiRequest(n_rem) : nothing
    slot = 0
    for j in eachindex(recv_peers)
        p = Int(recv_peers[j])
        n = Int(recv_counts[j])
        (n == 0 || p == my_r) && continue
        slot += 1
        MPI.Irecv!(MPI.Buffer(recv_bufs[j], Cint(n), dt), p, tag, comm, mreqs[slot])
    end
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
            slot += 1
            MPI.Isend(MPI.Buffer(send_bufs[i], Cint(n), dt), p, tag, comm, mreqs[slot])
        end
    end
    mreqs !== nothing && MPI.Waitall(mreqs)
    return nothing
end

end # module LingXiaoBaseMPIExt
