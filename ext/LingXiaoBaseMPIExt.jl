module LingXiaoBaseMPIExt

using MPI: MPI
using StaticArrays: SVector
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

global_reduce(value::Real, op, comm::MPI.Comm) = MPI.Allreduce(value, op, comm)

function global_reduce(value::SVector{C, FT}, op, comm::MPI.Comm) where {C, FT <: Real}
    buf = Vector{FT}(undef, C)
    @inbounds for c in 1:C
        buf[c] = value[c]
    end
    MPI.Allreduce!(buf, op, comm)
    return SVector{C, FT}(ntuple(c -> @inbounds(buf[c]), Val(C)))
end

global_reduce(value::AbstractArray, op, comm::MPI.Comm) =
    map(v -> global_reduce(v, op, comm), value)

function global_reduce!(buf::Array{FT}, op, comm::MPI.Comm) where {FT <: Real}
    MPI.Allreduce!(buf, op, comm)
    return buf
end

function mpi_waitall!(mreqs::MPI.MultiRequest, _comm = nothing)
    MPI.Waitall(mreqs)
    return nothing
end

function mpi_waitall!(requests::Vector{MPI.Request}, _comm = nothing)
    isempty(requests) || MPI.Waitall(requests)
    return nothing
end

function mpi_p2p_exchange!(
        send_peers::Vector{Int},
        send_bufs::Vector{Vector{FT}},
        send_counts::Vector{Int},
        recv_peers::Vector{Int},
        recv_bufs::Vector{Vector{FT}},
        recv_counts::Vector{Int},
        comm::MPI.Comm;
        tag::Int = 700,
    ) where {FT <: AbstractFloat}
    my_r = comm_rank(comm)
    dt = MPI.Datatype(FT)
    n_rem = 0
    for i in eachindex(send_peers)
        (send_counts[i] > 0 && send_peers[i] != my_r) && (n_rem += 1)
    end
    for j in eachindex(recv_peers)
        (recv_counts[j] > 0 && recv_peers[j] != my_r) && (n_rem += 1)
    end
    mreqs = n_rem > 0 ? MPI.MultiRequest(n_rem) : nothing
    slot = 0
    for j in eachindex(recv_peers)
        p = recv_peers[j]
        n = recv_counts[j]
        (n == 0 || p == my_r) && continue
        slot += 1
        MPI.Irecv!(MPI.Buffer(recv_bufs[j], Cint(n), dt), p, tag, comm, mreqs[slot])
    end
    self_j = 0
    for i in eachindex(send_peers)
        p = send_peers[i]
        n = send_counts[i]
        n == 0 && continue
        if p == my_r
            while true
                self_j += 1
                if recv_peers[self_j] == my_r && recv_counts[self_j] > 0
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
