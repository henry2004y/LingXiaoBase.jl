module LingXiaoBaseAMReXExt

using AMReX: AMReX, cell_center
using LingXiaoBase: AbstractAMReXGrid, AbstractGeoShape, Bit, amr_core, bounding_box,
    contains_point, is_fake_1d, is_fake_2d
import LingXiaoBase: cell_volume, inv_cell_volume, mark_refined_cells!, register_refine_shape!,
    total_spatial_cells, update_cell_status!, update_node_status!

# Forwarding AMReX hierarchy & allocation accessors owned by AbstractAMReXGrid (zero piracy)
@inline AMReX.finest_level(g::AbstractAMReXGrid)::Int = Int(AMReX.finest_level(amr_core(g)))
@inline AMReX.max_level(g::AbstractAMReXGrid)::Int = Int(AMReX.max_level(amr_core(g)))
@inline AMReX.n_levels(g::AbstractAMReXGrid)::Int = AMReX.finest_level(g) + 1

@inline function AMReX.geometry(g::AbstractAMReXGrid, lev::Integer = 0)
    if hasfield(typeof(g), :geoms)
        return getfield(g, :geoms)[Int(lev) + 1]
    end
    return AMReX.geometry(amr_core(g), Int32(lev))
end
@inline AMReX.box_array(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.box_array(amr_core(g), Int32(lev))
@inline AMReX.node_box_array(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.nodal_box_array(AMReX.box_array(g, lev))
@inline AMReX.face_box_array(g::AbstractAMReXGrid, lev::Integer, dir::Integer) =
    AMReX.face_box_array(AMReX.box_array(g, lev), dir)
@inline AMReX.dist_map(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.dist_map(amr_core(g), Int32(lev))
@inline AMReX.cell_sizes(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_sizes(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.cell_size(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_size(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.prob_lo_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_lo(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))
@inline AMReX.ref_ratio_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.ref_ratio_tuple(amr_core(g), Int32(lev))

@inline function AMReX.allocate_cell_mf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_cell_mf(amr_core(g), lev, ncomp, nghost; init_val = init_val)
end

@inline function AMReX.allocate_face_mf(
        g::AbstractAMReXGrid, lev::Integer, dir::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_face_mf(amr_core(g), lev, dir, ncomp, nghost; init_val = init_val)
end

@inline function AMReX.allocate_node_mf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Float64 = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_node_mf(amr_core(g), lev, ncomp, nghost; init_val = init_val)
end

@inline function AMReX.allocate_cell_imf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_cell_imf(amr_core(g), lev, ncomp, nghost; init_val = init_val)
end

@inline function AMReX.allocate_node_imf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Int32 = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_node_imf(amr_core(g), lev, ncomp, nghost; init_val = init_val)
end

@inline function AMReX.checkout_scratch_mf!(
        pool::AMReX.ScratchMultiFabPool,
        g::AbstractAMReXGrid,
        lev::Integer,
        ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        dirs::NTuple{3, Bool} = (false, false, false),
        init_val::Union{Nothing, Float64} = nothing,
    )::AMReX.JlMultiFabAllocated
    return AMReX.checkout_scratch_mf!(
        pool, amr_core(g), lev, ncomp, nghost; dirs = dirs, init_val = init_val,
    )
end

@inline function AMReX.with_scratch_mf!(
        f,
        pool::AMReX.ScratchMultiFabPool,
        g::AbstractAMReXGrid,
        lev::Integer,
        ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        dirs::NTuple{3, Bool} = (false, false, false),
        init_val::Union{Nothing, Float64} = nothing,
    )
    return AMReX.with_scratch_mf!(
        f, pool, amr_core(g), lev, ncomp, nghost; dirs = dirs, init_val = init_val,
    )
end

function AMReX.write_plotfile(
        filename::AbstractString,
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        g::AbstractAMReXGrid;
        varnames::AbstractVector{<:AbstractString} = String[],
        time::Real = 0.0,
        step::Union{Integer, AbstractVector{<:Integer}} = 0,
    )
    nlev = length(mfs)
    geoms = [AMReX.geometry(g, lev) for lev in 0:(nlev - 1)]
    vnames = String.(varnames)
    if nlev == 1
        st = step isa Integer ? Int(step) : Int(step[1])
        return AMReX.write_plotfile(filename, mfs[1], geoms[1]; varnames = vnames, time = time, step = st)
    else
        rrs = [AMReX.ref_ratio_tuple(g, lev) for lev in 0:(nlev - 2)]
        return AMReX.write_plotfile(filename, mfs, geoms; varnames = vnames, time = time, step = step, ref_ratio = rrs)
    end
end

# Geometric & dimensionality helpers on AbstractAMReXGrid
@inline function cell_volume(g::AbstractAMReXGrid, lev::Integer = 0)::Float64
    dx = AMReX.cell_sizes(g, lev)
    is_fake_1d(g) && return dx[1]
    is_fake_2d(g) && return dx[1] * dx[2]
    return dx[1] * dx[2] * dx[3]
end

@inline inv_cell_volume(g::AbstractAMReXGrid, lev::Integer = 0)::Float64 = 1.0 / cell_volume(g, lev)

@inline function total_spatial_cells(g::AbstractAMReXGrid{ND}, lev::Integer = 0)::Int where {ND}
    dom = AMReX.domain(AMReX.geometry(g, lev))
    rx, ry, rz = AMReX.bounds(dom)
    return length(rx) * (ND >= 2 ? length(ry) : 1) * (ND >= 3 ? length(rz) : 1)
end

function register_refine_shape!(amr::AMReX.JlAmrCore, shape::AbstractGeoShape; lev::Integer = 0)
    bb = bounding_box(shape)
    if bb !== nothing
        lo, hi = bb
        AMReX.add_tag_box!(
            amr,
            Float64(lo[1]), Float64(lo[2]), Float64(lo[3]),
            Float64(hi[1]), Float64(hi[2]), Float64(hi[3]);
            lev = lev,
        )
    end
    return nothing
end

# LingXiaoBase.Bit status-mask builders
@inline function _point_in_body(
        x::Float64, y::Float64, z::Float64,
        fake_2d::Bool,
        use_body::Bool,
        body_center::NTuple{3, Float64},
        body_radius::Float64,
        body_shape::Union{Nothing, AbstractGeoShape},
        strict_lt::Bool,
    )::Bool
    use_body || return false
    if body_shape !== nothing
        zc = fake_2d ? body_center[3] : z
        return contains_point(body_shape, x, y, zc)
    end
    dx = x - body_center[1]
    dy = y - body_center[2]
    dz = fake_2d ? 0.0 : (z - body_center[3])
    r2 = dx * dx + dy * dy + dz * dz
    brad2 = body_radius * body_radius
    return strict_lt ? (r2 < brad2) : (r2 <= brad2)
end

function update_cell_status!(
        cs::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry,
        is_periodic::NTuple{3, Bool};
        is_fake_2d::Bool = false,
        use_body::Bool = false,
        body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_radius::Float64 = 0.0,
        body_shape::Union{Nothing, AbstractGeoShape} = nothing,
        mark_edges_and_new::Bool = false,
    )
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)

    init_ghost = Bit.set_lev_boundary(Int32(0))
    init_valid = Bit.set_owner(Int32(0))
    if mark_edges_and_new
        init_ghost = Bit.set_new(init_ghost)
        init_valid = Bit.set_new(init_valid)
    end
    AMReX.set_val!(cs, init_ghost)

    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = init_valid
        end
    end

    AMReX.fill_boundary!(cs, geom)

    ignore_fake2d_z = is_fake_2d && mark_edges_and_new
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)

        @inbounds for k in az, j in ay, i in ax
            s = arr[i, j, k, 1]
            if mark_edges_and_new
                in_valid = (vlo[1] <= i <= vhi[1]) && (vlo[2] <= j <= vhi[2]) && (vlo[3] <= k <= vhi[3])
                in_valid || (s = Bit.remove_owner(s))
            end

            out_x = !is_periodic[1] && (i < dlo[1] || i > dhi[1])
            out_y = !is_periodic[2] && (j < dlo[2] || j > dhi[2])
            out_z = !(ignore_fake2d_z || is_periodic[3]) && (k < dlo[3] || k > dhi[3])
            if out_x || out_y || out_z
                s = Bit.set_domain_boundary(s)
                if mark_edges_and_new
                    s = Bit.set_lev_boundary(s)
                end
            elseif mark_edges_and_new
                is_edge = (!is_periodic[1] && (i == dlo[1] || i == dhi[1])) ||
                    (!is_periodic[2] && (j == dlo[2] || j == dhi[2])) ||
                    (!is_fake_2d && !is_periodic[3] && (k == dlo[3] || k == dhi[3]))
                is_edge && (s = Bit.set_domain_edge(s))
            end

            if use_body
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                if _point_in_body(xc, yc, zc, is_fake_2d, true, body_center, body_radius, body_shape, mark_edges_and_new)
                    s = Bit.set_body(s)
                end
            end
            arr[i, j, k, 1] = s
        end

        if mark_edges_and_new
            k_off = is_fake_2d ? 0 : 1
            @inbounds for k in rz, j in ry, i in rx
                st = arr[i, j, k, 1]
                has_lev_bny_nbr = false
                all_body_nbr = Bit.is_body(st)
                for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                    nst = arr[i + di, j + dj, k + dk, 1]
                    Bit.is_lev_boundary(nst) && (has_lev_bny_nbr = true)
                    Bit.is_body(nst) || (all_body_nbr = false)
                end
                has_lev_bny_nbr && (st = Bit.set_lev_edge(st))
                all_body_nbr && (st = Bit.set_body_interior(st))
                arr[i, j, k, 1] = st
            end
        end
    end
    return cs
end

function update_node_status!(
        ns::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry,
        is_periodic::NTuple{3, Bool};
        is_fake_2d::Bool = false,
        use_body::Bool = false,
        body_center::NTuple{3, Float64} = (0.0, 0.0, 0.0),
        body_radius::Float64 = 0.0,
        body_shape::Union{Nothing, AbstractGeoShape} = nothing,
    )
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)

    init_ghost = Bit.set_new(Bit.set_lev_boundary(Int32(0)))
    init_valid = Bit.set_owner(Bit.set_new(Int32(0)))
    AMReX.set_val!(ns, init_ghost)

    AMReX.each_fab(ns) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = init_valid
        end
    end

    AMReX.fill_boundary!(ns, geom)

    AMReX.each_fab(ns) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        vlo = (first(rx), first(ry), first(rz))
        vhi = (last(rx), last(ry), last(rz))
        frx, fry, frz = axes(arr, 1), axes(arr, 2), axes(arr, 3)

        @inbounds for k in frz, j in fry, i in frx
            st = arr[i, j, k, 1]
            in_valid = (vlo[1] <= i <= vhi[1]) && (vlo[2] <= j <= vhi[2]) && (vlo[3] <= k <= vhi[3])
            owned_x = !in_valid ? false : ((i < vhi[1]) || (!is_periodic[1] && i == dhi[1]) || Bit.is_lev_boundary(arr[i + 1, j, k, 1]))
            owned_y = !in_valid ? false : ((j < vhi[2]) || (!is_periodic[2] && j == dhi[2]) || Bit.is_lev_boundary(arr[i, j + 1, k, 1]))
            owned_z = !in_valid ? false : (is_fake_2d ? (k == dlo[3]) : ((k < vhi[3]) || (!is_periodic[3] && k == dhi[3]) || Bit.is_lev_boundary(arr[i, j, k + 1, 1])))
            is_unique_owner = in_valid && owned_x && owned_y && owned_z &&
                !(is_periodic[1] && i == dhi[1]) &&
                !(is_periodic[2] && j == dhi[2]) &&
                !(is_fake_2d && k > dlo[3]) &&
                !(!is_fake_2d && is_periodic[3] && k == dhi[3])
            is_unique_owner || (st = Bit.remove_owner(st))

            is_dom_bny = (!is_periodic[1] && (i < dlo[1] || i > dhi[1])) ||
                (!is_periodic[2] && (j < dlo[2] || j > dhi[2])) ||
                (!is_fake_2d && !is_periodic[3] && (k < dlo[3] || k > dhi[3]))
            if is_dom_bny
                st = Bit.set_domain_boundary(st)
                st = Bit.set_lev_boundary(st)
            else
                is_dom_edge = (!is_periodic[1] && (i == dlo[1] || i == dhi[1])) ||
                    (!is_periodic[2] && (j == dlo[2] || j == dhi[2])) ||
                    (!is_fake_2d && !is_periodic[3] && (k == dlo[3] || k == dhi[3]))
                is_dom_edge && (st = Bit.set_domain_edge(st))
            end

            if use_body
                xn = plo[1] + i * dx[1]
                yn = plo[2] + j * dx[2]
                zn = is_fake_2d ? body_center[3] : (plo[3] + k * dx[3])
                if _point_in_body(xn, yn, zn, is_fake_2d, true, body_center, body_radius, body_shape, true)
                    st = Bit.set_body(st)
                end
            end
            arr[i, j, k, 1] = st
        end

        k_off = is_fake_2d ? 0 : 1
        @inbounds for k in rz, j in ry, i in rx
            st = arr[i, j, k, 1]
            if !Bit.is_lev_boundary(st)
                has_lev_bny_nbr = false
                all_body_nbr = Bit.is_body(st)
                for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                    nst = arr[i + di, j + dj, k + dk, 1]
                    Bit.is_lev_boundary(nst) && (has_lev_bny_nbr = true)
                    Bit.is_body(nst) || (all_body_nbr = false)
                end
                has_lev_bny_nbr && (st = Bit.set_lev_edge(st))
                all_body_nbr && (st = Bit.set_body_interior(st))
                arr[i, j, k, 1] = st
            end
        end
    end
    return ns
end

function mark_refined_cells!(
        cell_status::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid;
        mark_neighbours::Bool = false,
    )
    nlev = AMReX.n_levels(g)
    fake_2d = is_fake_2d(g)
    for lev in 0:(nlev - 2)
        cs = cell_status[lev + 1]
        fba = AMReX.box_array(g, lev + 1)
        rr = AMReX.ref_ratio_tuple(g, lev)
        rrx, rry, rrz = Int(rr[1]), Int(rr[2]), Int(rr[3])
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                fi = i * rrx
                fj = j * rry
                fk = fake_2d ? k : k * rrz
                if AMReX.contains_cell(fba, Int32(fi), Int32(fj), Int32(fk))
                    arr[i, j, k, 1] = Bit.set_refined(arr[i, j, k, 1])
                end
            end
        end
        geom = AMReX.geometry(g, lev)
        AMReX.fill_boundary!(cs, geom)

        if mark_neighbours
            k_off = fake_2d ? 0 : 1
            AMReX.each_fab(cs) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    st = arr[i, j, k, 1]
                    if !Bit.is_refined(st)
                        has_ref = false
                        for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                            if Bit.is_refined(arr[i + di, j + dj, k + dk, 1])
                                has_ref = true
                                break
                            end
                        end
                        has_ref && (arr[i, j, k, 1] = Bit.set_refined_neighbour(st))
                    end
                end
            end
            AMReX.fill_boundary!(cs, geom)
        end
    end
    return nothing
end

end # module LingXiaoBaseAMReXExt
