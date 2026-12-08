# ==============================================================================
# Self-Describing Benchmark Result Container & Disk I/O
# ==============================================================================

"""
    BenchmarkResult

Dimension-agnostic container for cross-model benchmark outputs normalized to
canonical `(d_i, Omega_ci^-1, v_A, B0, n0)` units.
"""
struct BenchmarkResult
    case_id::Symbol
    profile::Symbol
    solver::String
    model::String
    tier::Symbol
    params::Dict{String, Any}
    coords::Dict{String, Vector{Float64}}
    fields::Dict{String, Array{Float64}}
    timeseries::Dict{String, Vector{Float64}}
    metrics::Dict{String, Float64}
end

function BenchmarkResult(;
        case_id::Symbol,
        profile::Symbol = :physics,
        solver::AbstractString,
        model::AbstractString,
        tier::Symbol,
        params::Dict{String, Any} = Dict{String, Any}(),
        coords::Dict{String, Vector{Float64}} = Dict{String, Vector{Float64}}(),
        fields::Dict{String, Array{Float64}} = Dict{String, Array{Float64}}(),
        timeseries::Dict{String, Vector{Float64}} = Dict{String, Vector{Float64}}(),
        metrics::Dict{String, Float64} = Dict{String, Float64}(),
    )
    _validate_profile(profile)
    tier_from_symbol(tier)
    return BenchmarkResult(
        case_id, profile, String(solver), String(model), tier,
        params, coords, fields, timeseries, metrics,
    )
end

function _sanitize_toml_value(v)
    if v isa Symbol
        return String(v)
    elseif v isa AbstractDict
        return Dict{String, Any}(string(k) => _sanitize_toml_value(val) for (k, val) in v)
    elseif v isa AbstractVector
        return [_sanitize_toml_value(x) for x in v]
    elseif v isa Tuple
        return [_sanitize_toml_value(x) for x in v]
    elseif v isa AbstractFloat
        return Float64(v)
    elseif v isa Integer || v isa Bool || v isa AbstractString
        return v
    else
        return string(v)
    end
end

function _write_timeseries_csv(path::AbstractString, ts::Dict{String, Vector{Float64}})
    isempty(ts) && return nothing
    keys_sorted = sort!(collect(keys(ts)))
    # Keep "step" and "t" first when present for readability
    ordered = String[]
    for k in ("step", "t")
        if k in keys_sorted
            push!(ordered, k)
        end
    end
    for k in keys_sorted
        k in ordered || push!(ordered, k)
    end
    nrows = maximum(length(ts[k]) for k in ordered)
    open(path, "w") do io
        println(io, join(ordered, ","))
        row = Vector{String}(undef, length(ordered))
        for r in 1:nrows
            for (c, k) in enumerate(ordered)
                v = ts[k]
                row[c] = r <= length(v) ? (k == "step" && isfinite(v[r]) && v[r] == round(v[r]) ? string(round(Int, v[r])) : string(v[r])) : ""
            end
            println(io, join(row, ","))
        end
    end
    return path
end

function _read_timeseries_csv(path::AbstractString)::Dict{String, Vector{Float64}}
    ts = Dict{String, Vector{Float64}}()
    isfile(path) || return ts
    lines = filter(!isempty, strip.(readlines(path)))
    length(lines) < 1 && return ts
    headers = String.(strip.(split(lines[1], ',')))
    for h in headers
        ts[h] = Float64[]
    end
    for line in @view(lines[2:end])
        vals = strip.(split(line, ','))
        for (c, h) in enumerate(headers)
            raw = c <= length(vals) ? vals[c] : ""
            v = isempty(raw) ? NaN : something(tryparse(Float64, raw), NaN)
            push!(ts[h], v)
        end
    end
    return ts
end

"""
    write_benchmark_result(dir::AbstractString, res::BenchmarkResult) -> String

Write `res` to `dir` as `meta.toml`, `timeseries.csv`, and packed Float64 `fields.bin`.
Returns `dir`.
"""
function write_benchmark_result(dir::AbstractString, res::BenchmarkResult)::String
    mkpath(dir)
    coord_names = sort!(collect(keys(res.coords)))
    field_names = sort!(collect(keys(res.fields)))

    coord_manifest = Vector{Dict{String, Any}}()
    field_manifest = Vector{Dict{String, Any}}()
    offset = 0

    open(joinpath(dir, "fields.bin"), "w") do io
        for cname in coord_names
            arr = Vector{Float64}(res.coords[cname])
            write(io, arr)
            nbytes = sizeof(arr)
            push!(
                coord_manifest,
                Dict{String, Any}("name" => cname, "length" => length(arr), "offset" => offset),
            )
            offset += nbytes
        end
        for fname in field_names
            arr = Array{Float64}(res.fields[fname])
            write(io, arr)
            nbytes = sizeof(arr)
            push!(
                field_manifest,
                Dict{String, Any}(
                    "name" => fname,
                    "shape" => collect(size(arr)),
                    "offset" => offset,
                ),
            )
            offset += nbytes
        end
    end

    ts_path = joinpath(dir, "timeseries.csv")
    if isempty(res.timeseries)
        isfile(ts_path) && rm(ts_path)
    else
        _write_timeseries_csv(ts_path, res.timeseries)
    end

    meta = Dict{String, Any}(
        "schema_version" => 1,
        "case_id" => String(res.case_id),
        "profile" => String(res.profile),
        "solver" => res.solver,
        "model" => res.model,
        "tier" => String(res.tier),
        "params" => _sanitize_toml_value(res.params),
        "metrics" => Dict{String, Any}(k => Float64(v) for (k, v) in res.metrics),
        "coords_manifest" => coord_manifest,
        "fields_manifest" => field_manifest,
    )
    open(joinpath(dir, "meta.toml"), "w") do io
        TOML.print(io, meta)
    end
    return String(dir)
end

"""
    read_benchmark_result(dir::AbstractString) -> BenchmarkResult

Load a [`BenchmarkResult`](@ref) previously written with [`write_benchmark_result`](@ref).
"""
function read_benchmark_result(dir::AbstractString)::BenchmarkResult
    meta = TOML.parsefile(joinpath(dir, "meta.toml"))
    coords = Dict{String, Vector{Float64}}()
    fields = Dict{String, Array{Float64}}()
    bin_path = joinpath(dir, "fields.bin")
    if isfile(bin_path)
        open(bin_path, "r") do io
            for entry in get(meta, "coords_manifest", Any[])
                seek(io, Int(entry["offset"]))
                vec = Vector{Float64}(undef, Int(entry["length"]))
                read!(io, vec)
                coords[String(entry["name"])] = vec
            end
            for entry in get(meta, "fields_manifest", Any[])
                seek(io, Int(entry["offset"]))
                shp = Tuple(Int.(entry["shape"]))
                arr = Array{Float64}(undef, shp...)
                read!(io, arr)
                fields[String(entry["name"])] = arr
            end
        end
    end

    ts = _read_timeseries_csv(joinpath(dir, "timeseries.csv"))
    params = Dict{String, Any}(String(k) => v for (k, v) in get(meta, "params", Dict{String, Any}()))
    metrics = Dict{String, Float64}(String(k) => Float64(v) for (k, v) in get(meta, "metrics", Dict{String, Any}()))

    return BenchmarkResult(
        Symbol(meta["case_id"]),
        Symbol(meta["profile"]),
        String(meta["solver"]),
        String(meta["model"]),
        Symbol(meta["tier"]),
        params,
        coords,
        fields,
        ts,
        metrics,
    )
end

"""
    import_legacy_magnetosphere_snapshot(bin_path; solver, model, tier, profile=:physics) -> BenchmarkResult

Import a legacy 8-Float64-header + 10-matrix `snapshot_<tag>.bin` (and sibling
`timeseries_<tag>.csv` if present) into a unified [`BenchmarkResult`](@ref).
"""
function import_legacy_magnetosphere_snapshot(
        bin_path::AbstractString;
        solver::AbstractString,
        model::AbstractString,
        tier::Symbol,
        profile::Symbol = :physics,
    )::BenchmarkResult
    coords = Dict{String, Vector{Float64}}()
    fields = Dict{String, Array{Float64}}()
    params = Dict{String, Any}("legacy_snapshot_path" => String(bin_path))

    open(bin_path, "r") do io
        hdr = Vector{Float64}(undef, 8)
        read!(io, hdr)
        nx = round(Int, hdr[1])
        ny = round(Int, hdr[2])
        x0, x1, y0, y1 = hdr[3], hdr[4], hdr[5], hdr[6]
        R_body, R_collar = hdr[7], hdr[8]
        coords["x"] = collect(range(x0, x1; length = nx))
        coords["y"] = collect(range(y0, y1; length = ny))
        params["nx"] = nx
        params["ny"] = ny
        params["dx_di"] = nx > 1 ? (x1 - x0) / (nx - 1) : NaN
        params["dy_di"] = ny > 1 ? (y1 - y0) / (ny - 1) : NaN
        params["R_body_di"] = R_body
        params["R_collar_di"] = R_collar
        names = ("ni", "ne", "rhoq", "epar", "bx", "by", "bz", "ex", "ey", "ez")
        for fname in names
            mat = Matrix{Float64}(undef, nx, ny)
            read!(io, mat)
            fields[fname] = mat
        end
    end

    tag = replace(basename(bin_path), r"^snapshot_" => "", r"\.bin$" => "")
    csv_path = joinpath(dirname(bin_path), "timeseries_$(tag).csv")
    ts = _read_timeseries_csv(csv_path)
    # Normalize legacy time column names if needed
    if !haskey(ts, "t")
        for alt in ("t_wci", "t_omega_ci")
            if haskey(ts, alt)
                ts["t"] = ts[alt]
                break
            end
        end
    end

    metrics = Dict{String, Float64}()
    if haskey(ts, "t") && !isempty(ts["t"])
        metrics["t_final_wci"] = ts["t"][end]
        params["t_final_wci"] = ts["t"][end]
    end
    if haskey(ts, "wall_s") && !isempty(ts["wall_s"])
        metrics["wall_s"] = ts["wall_s"][end]
        params["wall_s"] = ts["wall_s"][end]
    elseif haskey(ts, "wall_time") && !isempty(ts["wall_time"])
        metrics["wall_s"] = ts["wall_time"][end]
        params["wall_s"] = ts["wall_time"][end]
    end
    if haskey(ts, "step") && !isempty(ts["step"])
        params["n_steps"] = round(Int, ts["step"][end])
    end

    return BenchmarkResult(;
        case_id = :magnetosphere_2d,
        profile = profile,
        solver = solver,
        model = model,
        tier = tier,
        params = params,
        coords = coords,
        fields = fields,
        timeseries = ts,
        metrics = metrics,
    )
end
