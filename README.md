# LingXiaoBase.jl

Zero-solver interface layer and foundational abstractions for the **LingXiaoPlasma** suite.

Provides:
- Re-exported `CommonSolve` verbs (`init`, `solve`, `solve!`, `step!`).
- Abstract simulation hierarchy (`AbstractPlasmaProblem`, `AbstractPlasmaSimulation`, `AbstractPlasmaGrid`, `AbstractPlasmaUnits`, `AbstractPlasmaSpecies`, `AbstractObstacle`, `AbstractGeoShape`, `AbstractCallback`).
- Unified `TimerOutputs` mixin (`AbstractTimedObject`, `timer`, `reset_timer!`, `print_timer`).
- Canonical `Bit` cell/node status masks (`0..9, 16..17`) shared across Fluid, PIC, LBM, and Boltz solvers.
- Pure geometric SDF traits (`signed_distance`, `contains_point`, `surface_normal`) and callback lifecycle hooks (`initialize_callback!`, `finalize_callback!`).
