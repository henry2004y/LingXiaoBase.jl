"""
    initialize_callback!(cb::AbstractCallback, sim)

Prepare callback `cb` before a time-stepping loop begins on `sim`.
"""
initialize_callback!(::AbstractCallback, _) = nothing

"""
    finalize_callback!(cb::AbstractCallback, sim)

Flush and release resources held by `cb` after a time-stepping loop completes on `sim`.
"""
finalize_callback!(::AbstractCallback, _) = nothing
