# Unity 6.7 Physics & Time Parity Specification

This document records the authoritative alignment between **Unity 6 (6000.x / 6.7)** physics and time settings and **Infernux** (`CPU / Jolt` and `GPU / InxPhyGPU`), along with native solver calibration, P99/P99.5 slow-frame elimination architecture, and physics state and control interfaces.

---

## 1. Official Reference URLs & Global Default Values

- **Time Settings** (`Edit > Project Settings > Time` — https://docs.unity3d.com/6000.0/Documentation/Manual/class-TimeManager.html, Scripting API `UnityEngine.Time` https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Time.html):
  - `Fixed Timestep` (`Time.fixedDeltaTime`): **`0.02`** seconds (**`50 Hz`** across all new projects, scenes, tests, and benchmarks)
  - `Maximum Allowed Timestep` (`Time.maximumDeltaTime`): **`0.3333333333333333`** seconds (`1/3 s`, allowing up to 16 catch-up steps at 50 Hz without dropping simulation time)
  - `Time Scale` (`Time.timeScale`): **`1.0`**

- **Physics Global Settings** (`Edit > Project Settings > Physics` — https://docs.unity3d.com/6000.0/Documentation/Manual/class-PhysicsManager.html, Scripting API `UnityEngine.Physics` https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Physics.html):
  - `Gravity` (`Physics.gravity`): **`(0, -9.81, 0)`** $\text{m/s}^2$
  - `Bounce Threshold` (`Physics.bounceThreshold`): **`2.0`** $\text{m/s}$ (relative normal impact speed below $2.0\text{ m/s}$ suppresses restitution completely to prevent contact chattering)
  - `Default Max Depenetration Velocity` (`Physics.defaultMaxDepenetrationVelocity`): **`10.0`** $\text{m/s}$ (enforced on both CPU Jolt and GPU `InxPhyGPU` static overlap recovery)
  - `Sleep Threshold` (`Physics.sleepThreshold`): **`0.005`** (mass-normalized kinetic / surface point velocity threshold $0.005\text{ m/s}$, quiet time $0.5\text{ s}$)
  - `Default Contact Offset` (`Physics.defaultContactOffset`): **`0.01`** $\text{m}$ (`speculative_contact_distance = c_A + c_B = 0.02 m`)
  - `Default Max Angular Speed` (`Physics.defaultMaxAngularSpeed`): **`50.0`** $\text{rad/s}$ (note: legacy Unity 5 defaulted to `7.0 rad/s`; Unity 6+ defaults to `50.0 rad/s` for both global `Physics.defaultMaxAngularSpeed` and `Rigidbody.maxAngularVelocity`)
  - `Collision Steps per Fixed Tick`: **`1`** (`50 Hz` solver step matching Unity 6.7 `FixedUpdate`; articulated RL environments use `substeps = 4` at $0.005\text{ s}$ for $50\text{ Hz}$ policy control)
  - `Simulation Mode` (`Physics.simulationMode`): **`SimulationMode.FixedUpdate`** for gameplay and in-scene training
  - `Auto Sync Transforms` (`Physics.autoSyncTransforms`): **`false`** (`Physics.sync_transforms()` explicit)
  - `Queries Hit Triggers` / `Queries Hit Backfaces`: **`true`** / **`false`**

- **Rigidbody & PhysicsMaterial Defaults** (https://docs.unity3d.com/6000.0/Documentation/ScriptReference/Rigidbody.html, https://docs.unity3d.com/6000.0/Documentation/ScriptReference/PhysicsMaterial.html):
  - `Rigidbody.mass`: **`1.0`** kg
  - `Rigidbody.linearDamping` (`drag`): **`0.0`**
  - `Rigidbody.angularDamping` (`angularDrag`): **`0.05`**
  - `Rigidbody.useGravity`: **`true`**
  - `Rigidbody.isKinematic`: **`false`**
  - `Rigidbody.interpolation`: **`RigidbodyInterpolation.None`** (supports `Interpolate`)
  - `Rigidbody.collisionDetectionMode`: **`CollisionDetectionMode.Discrete`** (supports `Continuous`, `ContinuousDynamic`)
  - `Rigidbody.maxLinearVelocity`: **`500.0`** $\text{m/s}$
  - `Rigidbody.maxAngularVelocity`: **`50.0`** $\text{rad/s}$
  - `Rigidbody.maxDepenetrationVelocity`: **`10.0`** $\text{m/s}$
  - Default `PhysicsMaterial`: `dynamicFriction = 0.6`, `staticFriction = 0.6`, `bounciness = 0.0`, `frictionCombine = Average`, `bounceCombine = Average`

---

## 2. Native Solver Calibration & P99 / P99.5 Latency Elimination

Per project architecture policy, **no artificial PhysX `6+1` PGS compatibility mode is imposed** and **solver iterations are not artificially capped**. Both CPU (`Jolt`) and GPU (`InxPhyGPU`) solvers are natively calibrated to simultaneously satisfy game-grade stability (20-layer pyramids, 10-box towers, crisp sleeping, frame-rate independence) and embodied-AI accuracy (Coulomb friction cones, ground reaction forces within $\le 1\%$ of $Mg$, 1:100 mass-ratio chains, PD motor + rotor armature response, and bitwise determinism).

### 2.1 GPU Backend (`InxPhyGPU`) contact solver

1. Independent rigid bodies use a six-DOF AVBD primal block. The graph colors bodies that share a constraint. A 32-thread workgroup gathers each body's frozen Jacobians, reduces the local gradient and symmetric Hessian in a fixed order, and solves the full block. Colors run in order, followed by any bodies in the ordered overflow group.
2. Reduced-coordinate scenes use the coupled mass factors and per-joint incidence lists. Both paths update the contact and joint forces after each primal sweep. The normal force sets the radius of the tangential friction disk. Only accepted substeps publish history and reactions.
3. **Optimistic Asynchronous Fixed-Step Pipelining, In-Place `RenderPoseBuffer` Publication & 16-Slot Compute Queue (`InxPhyGpuSceneRuntime`, `PhysicsGpuRenderBindings`, `VulkanComputeQueue`)**:
   - The scene runtime uses `kMaxInFlightFixed = 4` to pipeline eligible GPU fixed steps and their `Packet::Preserve` copies on the FIFO queue.
   - Static-topology `RenderPoseBuffer` updates advance `PoseRevision` in $O(1)$ (`sync_rigidbodies_ms = 0.000 ms`) instead of scanning all scene renderers on the CPU.
   - Training code collects observations and applies actions through regular scene and component APIs. The world lifecycle advances physics, and supported compute consumers can use the published buffers.
   - 8-byte `[rejectedStatus, activeBodies]` device status summaries track convergence without reading back body states; once `m_quiescentStreak >= 2`, completely sleeping worlds skip GPU dispatch (`0.00 ms`).

### 2.2 CPU Backend (`Jolt`) Calibration & Hybrid Core Scheduling

1. **50 Hz Solver & Slop Calibration**:
   - Removed the legacy unconditional `1e-4 m` penetration-slop clamp when `speculative_contact_distance = 0.02 m`; calibrated `numVelocitySteps = 10`, `numPositionSteps = 3`, `penetrationSlop = 0.002 m`, `baumgarte = 0.2`, and `maxDepenetrationVelocity = 10.0 m/s`.
2. **Lock-Free / Bounded-Spin JobSystem & Lazy Transform Sync**:
   - Pre-allocated worker slots with short spin-wait before parking eliminate `200 us` barrier polling tails and E-core wakeup spikes on hybrid CPUs (Intel Core Ultra 7 265K 8P+12E).
   - `TransformECSStore` defers quaternion-to-Euler conversion until explicit Euler inspection and updates only dirty transform subtrees.

---

## 3. State and Control Interfaces

Physics state and commands are exposed through the following APIs without a DLPack dependency.

| Mode | Read Path | Write Path | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **1. `inx.buffer` & `infernux.nn.Tensor`** | `inx.batch_read(..., fields=..., out=...)` reads named properties into CPU buffers. Use `deferred=True` for managed snapshots. `Physics.get_rigidbody_states(..., out=...)` also supports device-resident solver output. | `inx.batch_write(..., prop="motor_target_angle")` writes target angles in degrees and accepts the read buffer's `stamp`. `Physics.apply_rigidbody_impulses(...)` and `Physics.reset_rigidbodies(...)` apply physics operations. | Policies and custom compute that consume physics state |
| **2. `numpy.ndarray`** | Zero-temp-allocation readback into caller-supplied contiguous `float32` `np.ndarray` via persistent `CachedReadbackSlot` | Contiguous staging upload into coalesced GPU/CPU command batches | Vectorized Python controllers, evaluation scripts, CPU multi-world RL |
| **3. Standalone Component Properties (No Buffers)** | `rb.position`, `rb.rotation`, `rb.linear_velocity`, `joint.current_angle` read in $O(1)$ from sticky host-coherent observation mirrors (`0` `vkWaitForFences`) | `rb.position = p`, `rb.linear_velocity = v`, `rb.add_force(f)`, `joint.motor_target_angle = a` append to per-domain dirty command queues with immediate **Read-Your-Own-Writes (RYOW)** coherence | Standard gameplay scripts (`FixedUpdate` / `Update`) touching individual variables without buffers (`<= 0.25 ms` P99 impact for 32 active objects/frame) |

---

## 4. Historical 50 Hz calibration of the CG solver

| GPU Solver Config `(iterations, impedanceRatio, lineTol)` | 20-Layer Pyramid (60s) | 30° Hold / 32° Slide Ramp | Static GRF Error | `microduck` Determinism | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `(16, 3.0, 0.01)` | FAIL (Step 1 cold-start short of layer 20) | PASS (`< 0.1 mm`) | `0.02%` | Bitwise Identical | Insufficient graph diameter reach for 20 layers |
| `(20, 6.0, 0.01)` | WARN (Residual tangential micro-slip) | PASS (`< 0.1 mm`) | `0.03%` | Bitwise Identical | Over-stiffened tangential rows slow CG conditioning |
| **`(20, 3.0, 0.01)` + Strong Wolfe (previous production configuration)** | **PASS (`< 0.2 mm` drift, 0 collapse)** | **PASS (`< 0.1 mm` / `< 1.5%` accel err)** | **`< 0.05%`** | **Bitwise Identical** | **Optimal physical accuracy + minimum CG / line-search cost** |
