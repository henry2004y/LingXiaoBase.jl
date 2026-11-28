# ==============================================================================
# Zero-allocation CPU threading, IEEE FMA, optional timing, and host staging
# ==============================================================================

@inline _exact_fma(a::T, b::T, c::T) where {T <: Base.IEEEFloat} = fma(a, b, c)
@inline _exact_fma(a, b, c) = muladd(a, b, c)

_to_exact_fma(x) = x === Base.muladd ? _exact_fma : x
_to_exact_fma(ex::Expr) = Expr(ex.head, map(_to_exact_fma, ex.args)...)

"""
    @_fma expr
    @_fma a b c

Rewrite `a * b + c` expressions via `MuladdMacro.to_muladd` (or evaluate 3-arg FMA) using an
exact hardware FMA helper (`Base.fma` for IEEE floats, `Base.muladd` otherwise).
"""
macro _fma(ex)
    return esc(_to_exact_fma(MuladdMacro.to_muladd(ex)))
end

macro _fma(a, b, c)
    return :($_exact_fma($(esc(a)), $(esc(b)), $(esc(c))))
end

"""
    _IN_CPU_BATCH

Global atomic flag preventing nested `Polyester.@batch` invocations from deadlocking.
"""
const _IN_CPU_BATCH = Threads.Atomic{Int}(0)

@inline function _try_enter_cpu_batch()
    Threads.nthreads() <= 1 && return false
    return Threads.atomic_cas!(_IN_CPU_BATCH, 0, 1) == 0
end

@inline function _exit_cpu_batch()
    _IN_CPU_BATCH[] = 0
    return nothing
end

"""
    @optional_timeit(to, label, expr)

Evaluate `expr`, recording elapsed time and allocations under `label` in `to` when
`to !== nothing`. When `to === nothing`, evaluates `expr` directly with zero overhead.
"""
macro optional_timeit(to, label, expr)
    return quote
        local _to = $(esc(to))
        if _to === nothing
            $(esc(expr))
        else
            @timeit _to $(esc(label)) $(esc(expr))
        end
    end
end

"""
    @_cpu_batch for idx in range ... end

Execute a host CPU loop across threads via `Polyester.@batch` with zero heap
allocations, falling back safely to serial `@inbounds` when nested or single-threaded.
"""
macro _cpu_batch(loop_expr)
    batch_call = Expr(:macrocall, GlobalRef(Polyester, Symbol("@batch")), __source__, loop_expr)
    return quote
        if $_try_enter_cpu_batch()
            try
                $(esc(batch_call))
            finally
                $_exit_cpu_batch()
            end
        else
            @inbounds $(esc(loop_expr))
        end
    end
end

@inline _is_host_array(::Array) = true
@inline _is_host_array(A::SubArray) = _is_host_array(parent(A))
@inline _is_host_array(A::Base.ReshapedArray) = _is_host_array(parent(A))
@inline _is_host_array(A::Base.ReinterpretArray) = _is_host_array(parent(A))
@inline _is_host_array(A::PermutedDimsArray) = _is_host_array(parent(A))
@inline _is_host_array(::AbstractArray) = false

@inline _is_host_strided(::Array) = true
@inline _is_host_strided(A::StridedArray) = _is_host_array(A)
@inline _is_host_strided(::AbstractArray) = false

"""
    @_fast_bcast!(dst, assign_expr)

Execute an in-place broadcast assignment targeting `dst` without heap allocations.
"""
macro _fast_bcast!(dst, assign_expr)
    fb_true = Expr(
        :macrocall,
        GlobalRef(FastBroadcast, Symbol("@..")),
        __source__,
        :(thread = true),
        assign_expr,
    )
    fb_false = Expr(
        :macrocall,
        GlobalRef(FastBroadcast, Symbol("@..")),
        __source__,
        :(thread = false),
        assign_expr,
    )
    return quote
        if $_is_host_strided($(esc(dst)))
            if $_try_enter_cpu_batch()
                try
                    $(esc(fb_true))
                finally
                    $_exit_cpu_batch()
                end
            else
                $(esc(fb_false))
            end
        else
            @. $(esc(assign_expr))
        end
    end
end

"""
    _host_array(A::AbstractArray) -> Array

Return `A` directly if it is already a host `Array`, otherwise materialize a host copy.
"""
@inline _host_array(A::Array) = A
@inline _host_array(A::AbstractArray) = Array(A)
