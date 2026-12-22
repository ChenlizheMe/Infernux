# inxphygpu

`inxphygpu` is Infernux's native GPU rigid-body and articulated-body physics backend. Its discrete constraints use **Augmented Vertex Block Descent (AVBD)** (Giles, Diaz & Yuksel, *Augmented Vertex Block Descent*, SIGGRAPH 2025; Chen et al., *Vertex Block Descent*, SIGGRAPH 2024). Broadphase, convex GJK/EPA narrowphase, and tree kinematics and inertia retain Apache-2.0 upstream structures ([license](../../../../../../licenses/mujoco_warp/LICENSE)).

On Vulkan, a fixed step can replay the recorded compute commands for each numerical substep. Replay requires the same pipelines, bindings, and dispatch parameters. Indirect dispatch counts continue to come from device buffers. Uploads, contact collection, and result publication are recorded for the current step.

Scene participants run Predict before collision, Prepare and Exchange after collision, and Accept after integration. An Exchange with rigid targets gathers their current device motion, runs the project recipe, and applies its impulse before the constraint solve. If a fixed step with project work exceeds solver capacity, its rigid motion is restored and the publication flags the project state as invalidated.

A replacement scene layout can initialize from its last accepted device publication. It matches worlds by ID and simulation epoch, then matches surviving bodies by ID and actor generation. A compute pass imports the matching body poses, velocities, and fixed clocks in the initialization packet.

Scene rigidbody motion settings are shared across a compiled batch. Linear and angular damping and speed limits act on the free velocity before contact and joint solving. Pose integration advances the center of mass and converts the result back to the published body origin.

Scene rigidbodies in Continuous or ContinuousDynamic mode run a swept CCD pass after velocity and pose integration. Worlds below the inner-radius relative-motion threshold skip BVH refit and sweep rounds via indirect dispatch. At each impact on an articulated tree, CCD forms and factors its mass at the impact pose. The normal and tangential impulse solves reuse that factor before publishing corrected poses, velocities, and acceleration history.

## Pipeline stages

| Module | Responsibility | Primary Slang entries |
|---|---|---|
| `position.slang` | Branch kinematics, body inertial frames, geometry transforms | `kinematics_branch`, `body_inertial_frames`, `geom_local_to_global` |
| `inertia.slang` | Subtree center of mass, body-centered inertia, spatial DOFs, and packed mass assembly | `subtree_com`, `cinert`, `cdof`, `assemble_mass`, `assemble_mass_and_composite` |
| `bias.slang` | Subtree velocity and recursive Newton–Euler Coriolis/centrifugal/gravity bias | `comvel_branch`, `bias_acceleration_branch`, `bias_force_body` |
| `passive.slang` | Generalized joint spring and damping forces | `joint_passive_force` |
| `wrench.slang`, `body_controls.slang` | Direct rigid-body force/torque/velocity commands and prescribed kinematic targets | `apply_scene_body_commands`, `project_scene_wrenches`, `restore_rejected_body_commands` |
| `acceleration.slang` | Subtree bias aggregation, DOF projection, and smooth generalized forces | `assemble_smooth_force` |
| `mass_solve.slang` | Compact, small dense, tiled, and sparse tree mass factorization and unconstrained solve | `factor_small_mass`, `factor_tiled_mass`, `factor_sparse_mass`, `solve_small_mass`, `solve_tiled_mass`, `solve_sparse_mass` |
| `broadphase.slang` | Single-tile pair testing and segmented sweep-and-prune broadphase | `collide_candidate_tile`, `sap_project_tiles`, `sap_merge`, `sap_find_ranges`, `sap_scan_tiles`, `sap_emit_pairs` |
| `primitive_contacts.slang`, `box_contacts.slang`, `capsule_box.slang` | Primitive narrowphase with hysteresis-stabilized 4-point SAT box manifolds | `prepare_single_world_narrowphase`, `prepare_narrowphase`, `collide_primitives` |
| `convex_contacts.slang`, `heightfield_contacts.slang` | Native GJK/EPA convex manifolds and heightfield prism traversal | `collide_convex`, `collide_heightfield` |
| `mesh_speculative_motion.slang`, `triangle_mesh_contacts.slang` | Triangle BVH contact generation with motion bounds for independent discrete boxes against static meshes | `prepare_mesh_speculative_motion`, `collide_triangle_mesh_fast`, `collide_triangle_mesh` |
| `ray_bvh_refit.slang`, `ray_queries.slang` | GPU scene-bound BVH refit and batched closest ray hits | `refit_ray_bvh`, `refit_ccd_bvh`, `raycast_worlds` |
| `contact_constraints.slang` | Wake-filtered contact sorting, prefix reservation, and kinematic AVBD contact row emission | `plan_contact_work`, `filter_active_scene_contacts`, `sort_contact_tiles`, `merge_contact_tiles`, `measure_scene_contact_tiles`, `scan_contact_tiles`, `build_tiled_controlled_contact_rows` |
| `joint_constraints.slang`, `spatial_constraints.slang` | Articulation joint limits/drives, six-DOF scene joints, and axis locks | `emit_joint_constraint_rows`, `emit_scene_joint_rows`, `emit_scene_six_dof_rows`, `emit_scene_axis_locks` |
| `contact_avbd_graph.slang` | Contact-triplet CSR graph construction and mass-ordered shared-memory Jones–Plassmann coloring | `clear_avbd_graph`, `count_avbd_incidence`, `scan_avbd_incidence`, `scatter_avbd_incidence`, `sort_avbd_incidence`, `color_avbd_single_world`, `pack_avbd_graph` |
| `contact_avbd_primal.slang`, `contact_avbd_dual.slang`, `contact_avbd_status.slang` | Four 6-DOF block primal and dual sweeps, followed by scene position projection | `avbd_setup_rows`, `avbd_warm_contacts`, `avbd_primal_color`, `avbd_primal_overflow_components`, `avbd_update_leader_dual`, `avbd_project_color`, `avbd_publish_reactions`, `avbd_publish_history` |
| `contact_avbd_reduced_graph.slang`, `contact_avbd_reduced_mass.slang`, `contact_avbd_reduced_primal.slang` | Reduced-coordinate AVBD with parallel directional tree mobility and constraint island solving | `avbd_reduced_prepare_penalties`, `avbd_reduced_solve_islands`, `avbd_reduced_finalize` |
| `euler.slang`, `scene_ccd.slang`, `sleep.slang` | Symplectic/AVBD displacement integration, swept TOI continuous collision, and island sleep/wake management | `seed_avbd_scene_displacement`, `seed_avbd_model_displacement`, `advance_avbd_scene_contact_position`, `prepare_scene_ccd`, `init_scene_ccd`, `search_scene_ccd`, `respond_free_scene_ccd`, `publish_scene_ccd`, `finish_scene_sleep` |
| `constraint_transpose.slang`, `constraint_adjoint.slang`, `constraint_kkt.slang` | Sparse Jacobian transpose tape and implicit KKT MINRES vector-Jacobian products for differentiable physics | `clear_tape_transpose`, `scatter_tape_transpose`, `apply_constraint_curvature`, `project_kkt_rhs` |
| `state_snapshot.slang`, `render_poses.slang` | Contiguous state snapshots and direct GPU render-instance pose export | `snapshot_generalized_state`, `snapshot_contact_state` |

## AVBD formulation

The mesh broadphase includes the box's linear and angular extent over the substep. The narrowphase adds a normal-only speculative constraint when a box corner reaches the front of a finite triangle. These rows keep the original corner distance and material skin, including when the configured speculative gap is zero.

### Independent rigid bodies (`AppendAvbdSolver`)

1. **Inertial target and adaptive warmstart iterate**: Each 6-DOF free body seeds its displacement target $\tilde{\Delta x} = h v^n + h^2 a_{\text{smooth}}$ and adjusts its initial primal iterate along the previous step's supported load fraction while keeping the inertial energy $\frac{1}{2 h^2} (\Delta x - \tilde{\Delta x})^T M (\Delta x - \tilde{\Delta x})$ exact.
2. **Triplet-compressed CSR & mass-ordered coloring**: 3-DOF contacts (1 unilateral normal + 2 tangential friction rows) occupy a single triplet entry per incident body in the CSR graph. `color_avbd_single_world` colors up to 8,192 bodies per world inside workgroup shared memory in a single dispatch, ordering lighter bodies ahead of heavier bodies so free light objects yield with physical inertia $\frac{k K_{\text{light}}}{k + K_{\text{light}}}$ rather than acting as artificial rigid walls during early sweeps.
3. **Parallel body blocks**. The primal uses 64-lane workgroups on SPIR-V and WGSL. Within a color, four invocations gather each ordinary body's incident rows and accumulate its matrix entries in row order. High-degree bodies use a full workgroup and a reduction indexed by workgroup invocation. Bodies left outside the palette are partitioned by the edges between them. Each component is solved in ascending body order, with independent components dispatched in parallel. Each body assembles a six-component gradient and a symmetric $6 \times 6$ Hessian before the block solve and bounds the energy from unilateral rows that activate along the proposed Newton step.
4. **Dual update and witness warm start**. The independent-body dispatch processes one leader per contact and shares the same two body displacements across its axes. The reduced solver reads sparse Jacobians and uses the same unilateral and Coulomb projections. Penalties grow with active constraint violations and are capped per body pair. `avbd_publish_history` records body-local material witnesses for warm starting across steps.

### Articulated trees (`AppendReducedAvbdSolver`)

Models containing `ArticulationBody` trees or generalized joint constraints evaluate exact directional mobility $J M^{-1} J^T$ for each active row (`avbd_reduced_prepare_penalties`). The model maps each DOF to its factor so the row solves only the blocks it touches. The model's inertia sparsity also seeds the constraint islands. Each substep merges islands on the device through the active rows and their shared Coulomb bounds. Sparse incidence lists are deduplicated and sorted by row. Independent islands solve in parallel within each world (`avbd_reduced_solve_islands`), with each island visiting its joint blocks in ascending order.

## Shader compilation

The engine shader cooker builds the `inxphygpu` program archive for both SPIR-V and WGSL, retaining each entry's storage bindings and workgroup dimensions. For isolated entry checks:

```sh
slangc position.slang -entry kinematics_branch -target spirv -profile spirv_1_5 -o kinematics_branch.spv
```
