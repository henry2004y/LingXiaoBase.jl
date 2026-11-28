module LingXiaoBaseKAExt

using KernelAbstractions: Backend, CPU, KernelAbstractions, get_backend, synchronize
using LingXiaoBase: LingXiaoBase
import LingXiaoBase: allocate_backend, device_kind, device_workspace, sync_backend

"""
    device_workspace(::CPU, ::Type{T}, dims...) -> Array

Allocate a zero-initialized host workspace `Array` on `KernelAbstractions.CPU()`.
"""
device_workspace(::CPU, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)
@inline device_workspace(::CPU, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = zeros(T, Int.(dims))

"""
    device_workspace(backend::Backend, ::Type{T}, dims...) -> AbstractArray

Allocate and zero-initialize a reusable workspace array on a `KernelAbstractions` backend.
"""
function device_workspace(backend::Backend, ::Type{T}, dims::Integer...) where {T}
    arr = allocate_backend(backend, T, dims...)
    fill!(arr, zero(T))
    return arr
end

function device_workspace(backend::Backend, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T}
    arr = allocate_backend(backend, T, dims)
    fill!(arr, zero(T))
    return arr
end

"""
    allocate_backend(backend::Backend, ::Type{T}, dims...) -> AbstractArray

Allocate an uninitialized buffer of element type `T` and shape `dims` on `backend`.
"""
@inline function allocate_backend(backend::Backend, ::Type{T}, dims::Integer...) where {T}
    return KernelAbstractions.allocate(backend, T, dims...)
end

@inline function allocate_backend(backend::Backend, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T}
    return KernelAbstractions.allocate(backend, T, Int.(dims)...)
end

"""
    sync_backend(backend::Backend)

Block until all queued operations on `backend` have finished.
"""
sync_backend(backend::Backend) = synchronize(backend)

@inline device_kind(::CPU) = "CPU"

function __init__()
    LingXiaoBase._STAGE_SYNC_FN[] = function (src::AbstractArray)
        be = get_backend(src)
        if !(be isa CPU)
            synchronize(be)
        end
        return nothing
    end
    return nothing
end

end # module LingXiaoBaseKAExt
