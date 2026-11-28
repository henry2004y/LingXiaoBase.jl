# LingXiaoBase.jl

Zero-solver foundation package and common execution/MPI/backend substrate for the **LingXiaoPlasma** suite.

Provides:
- Re-exported `CommonSolve` verbs (`init`, `solve`, `solve!`, `step!`).
- Abstract simulation hierarchy (`AbstractPlasmaProblem`, `AbstractPlasmaSimulation`, `AbstractPlasmaGrid`, `AbstractPlasmaUnits`, `AbstractPlasmaSpecies`, `AbstractObstacle`, `AbstractGeoShape`, `AbstractCallback`).
- Unified `TimerOutputs` mixin (`AbstractTimedObject`, `timer`, `reset_timer!`, `print_timer`).
- Canonical `Bit` cell/node status masks (`0..9, 16..17`) shared across Fluid, PIC, LBM, and Boltz solvers.
- Pure geometric SDF traits (`signed_distance`, `contains_point`, `surface_normal`) and concrete shapes (`BoxShape`, `SphereShape`, `CylinderShape`, `EllipsoidShape`, `ShellShape`, `ParaboloidShape`, `CustomSDFShape`, `UnionShape`).
- Plasma unit normalization systems (`NormalizedUnits`, `HybridUnits`, `MhdUnits`, `PlanetaryMhdUnits`, `PhysicalUnits`/`PICUnits`/`PlanetaryUnits`) with optional `Unitful` extension (`LingXiaoBaseUnitfulExt`).
- Callback lifecycle hooks (`initialize_callback!`, `finalize_callback!`).
- Allocation-free CPU threading, broadcast, IEEE FMA, and optional timing utilities (`@optional_timeit`, `@_cpu_batch`, `@_fast_bcast!`, `@_fma`, `_host_array`).
- Backend-agnostic workspace allocation and staging (`device_workspace`, `allocate_backend`, `pinned_buffer`, `stage_to_host!`, `sync_backend`, `device_kind`, `cuda_backend`), extended on demand via weakdeps `LingXiaoBaseKAExt` (`KernelAbstractions`) and `LingXiaoBaseCUDAExt` (`CUDA`).
- Generic MPI collectives/point-to-point helpers (`comm_rank`, `comm_size`, `comm_split`, `mpi_has_cuda`, `mpi_barrier`, `global_reduce`, `global_reduce!`, `mpi_p2p_exchange!`, `mpi_waitall!`), `compute_process_dims`, and the deterministic `SimulatedCluster`/`SimulatedMPIComm` in-process test harness, extended by `LingXiaoBaseMPIExt` (`MPI`).
- Pure-Julia, zero-allocation nodal Gauss-Lobatto-Legendre (GLL) spectral-element basis operators (`GLLBasis`, `GLLBasis4`, `gll_basis`, `gll_basis4`, `gll_basis_nodes`, `gll_basis_degree`, `gll_nodes_weights`), 2:1 AMR mortar operators (`GLLMortar`, `gll_mortar`), and tensor-product indexing/coordinate utilities (`node_index_1d/2d/3d`, `cell_node_coord`, `spatial_node_weights`).
