module LingXiaoBaseCUDAExt

using CUDA: CUDA, CUDABackend, CuArray
using LingXiaoBase: LingXiaoBase
import LingXiaoBase:
    device_kind,
    device_workspace,
    pinned_buffer,
    stage_to_host!,
    sync_backend

"""
    device_workspace(::CUDABackend, ::Type{T}, dims...) -> CuArray

Allocate a zero-initialized `CuArray` workspace buffer on the active CUDA device.
"""
device_workspace(::CUDABackend, ::Type{T}, dims::Integer...) where {T} = CUDA.zeros(T, dims...)

"""
    pinned_buffer(::CUDABackend, ::Type{T}, dims...) -> Array

Allocate page-locked host memory (`CUDA.pin`) for asynchronous host-device staging.
"""
pinned_buffer(::CUDABackend, ::Type{T}, dims::Integer...) where {T} = CUDA.pin(zeros(T, dims...))

"""
    stage_to_host!(dst, src::CuArray)

Copy device array `src` into host buffer `dst` and synchronize the CUDA stream before
returning `dst`.
"""
function stage_to_host!(dst::AbstractArray, src::CuArray)
    copyto!(dst, src)
    CUDA.synchronize()
    return dst
end

"""
    sync_backend(::CUDABackend)

Block until all queued CUDA kernels and transfers on the active device have completed.
"""
sync_backend(::CUDABackend) = CUDA.synchronize()

"""
    device_kind(::CUDABackend) -> String

Return a human-readable identifier for the active CUDA device.
"""
device_kind(::CUDABackend) =
    CUDA.functional() ? "CUDA ($(CUDA.name(CUDA.device())))" : "CUDA (unavailable)"

function __init__()
    LingXiaoBase._CUDA_BACKEND_FN[] = CUDA.CUDABackend
    return nothing
end

end # module LingXiaoBaseCUDAExt
