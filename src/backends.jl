# ==============================================================================
# Backend-agnostic workspace allocation, host staging, and synchronization
# ==============================================================================

const _STAGE_SYNC_FN = Ref{Any}(nothing)
const _CUDA_BACKEND_FN = Ref{Any}(nothing)

"""
    device_workspace(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a zero-initialized reusable workspace array on `backend`. Host/CPU backends return
`zeros(T, dims...)`; GPU backends are extended by `LingXiaoBaseKAExt` and
`LingXiaoBaseCUDAExt`.
"""
device_workspace(::Nothing, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)
@inline device_workspace(::Nothing, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = zeros(T, Int.(dims))

"""
    allocate_backend(backend, ::Type{T}, dims...) -> AbstractArray

Allocate an uninitialized buffer of element type `T` and shape `dims` on `backend`.
Extended for `KernelAbstractions.Backend` by `LingXiaoBaseKAExt`.
"""
allocate_backend(::Nothing, ::Type{T}, dims::Integer...) where {T} = Array{T}(undef, dims...)
@inline allocate_backend(::Nothing, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = Array{T}(undef, Int.(dims))

"""
    pinned_buffer(::Type{T}, dims...) -> AbstractArray
    pinned_buffer(backend, ::Type{T}, dims...) -> AbstractArray

Allocate a host staging buffer. Returns a standard `Array` on CPU; `LingXiaoBaseCUDAExt`
overrides this with page-locked host memory (`CUDA.pin`) for asynchronous transfers.
"""
pinned_buffer(::Type{T}, dims::Integer...) where {T} = pinned_buffer(nothing, T, dims...)
@inline pinned_buffer(::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = pinned_buffer(nothing, T, dims)
pinned_buffer(::Any, ::Type{T}, dims::Integer...) where {T} = zeros(T, dims...)
@inline pinned_buffer(::Any, ::Type{T}, dims::Tuple{Vararg{Integer}}) where {T} = zeros(T, Int.(dims))

@noinline function _stage_sync(src::AbstractArray)
    sync_fn = _STAGE_SYNC_FN[]
    sync_fn !== nothing && sync_fn(src)
    return nothing
end

"""
    stage_to_host!(dst, src)

Copy `src` (possibly device-resident) into host buffer `dst` and block until completion on
asynchronous backends.
"""
@inline function stage_to_host!(dst::AbstractArray, src::AbstractArray)
    copyto!(dst, src)
    _is_host_array(src) || _stage_sync(src)
    return dst
end

"""
    sync_backend(backend)

Block until all queued operations on `backend` have finished.
Extended for `KernelAbstractions.Backend` and `CUDA.CUDABackend` by package extensions.
"""
sync_backend(::Nothing) = nothing

"""
    device_kind(backend) -> String

Return a human-readable identifier for `backend`.
"""
@inline device_kind(::Nothing) = "Nothing"
device_kind(backend) = string(typeof(backend))

"""
    cuda_backend()

Return `CUDA.CUDABackend()` when `CUDA.jl` is loaded (via `LingXiaoBaseCUDAExt`).
"""
function cuda_backend()
    fn = _CUDA_BACKEND_FN[]
    fn === nothing && error(
        "CUDA.jl is not loaded; run `using CUDA` to enable the LingXiaoBaseCUDAExt GPU backend.",
    )
    return fn()
end
