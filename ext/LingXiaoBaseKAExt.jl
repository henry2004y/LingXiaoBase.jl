module LingXiaoBaseKAExt

using KernelAbstractions: Backend, CPU, KernelAbstractions, get_backend, synchronize
using LingXiaoBase: LingXiaoBase
import LingXiaoBase: allocate_backend, device_workspace, sync_backend

"""
    device_workspace(::CPU, ::Type{T}, dims...) -> Array

Allocate a zero-initialized host workspace `Array` on `KernelAbstractions.CPU()`.
"""
device_workspace(::CPU, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)

"""
    device_workspace(backend::Backend, ::Type{T}, dims...) -> AbstractArray

Allocate and zero-initialize a reusable workspace array on a `KernelAbstractions` backend.
"""
function device_workspace(backend::Backend, ::Type{T}, dims::Integer...) where {T}
    arr = allocate_backend(backend, T, dims...)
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

"""
    sync_backend(backend::Backend)

Block until all queued operations on `backend` have finished.
"""
sync_backend(backend::Backend) = synchronize(backend)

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
