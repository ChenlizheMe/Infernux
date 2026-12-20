import numpy as np
import pytest

from infernux import compute, nn
from infernux.lib import PhysicsBackend, Vector3, _Infernux
from infernux.physics import Physics, RecordedConstraintStep, differentiable_contact_force, differentiable_rigid_step

from tests.python.test_physics_unity67_accuracy_and_rw import _enter_play_single_world, _step_world
from tests.python.test_play_enter_recovery import authoring_project as authoring_project


@pytest.fixture
def compute_host(engine, monkeypatch):
    host = engine._acquire_compute_host()
    monkeypatch.setattr(compute, "_native_compute_host", lambda: host)
    try:
        yield host
    finally:
        compute.synchronize(host)
        host._release_lease()


def test_rigid_adjoint_matches_finite_difference_without_readback(compute_host, monkeypatch):
    rng = np.random.default_rng(2407)
    position = np.asarray([[0, 1, 0, 1, 0, 0, 0], [1, 0, 2, .8, .3, -.1, .1]], dtype=np.float32)
    position[:, 3:] /= np.linalg.norm(position[:, 3:], axis=-1, keepdims=True)
    velocity = np.asarray([[.1, .3, 0, 0, 0, 0], [.7, -1.5, .2, 1.2, .6, -.1]], dtype=np.float32)
    acceleration = np.asarray([[.1, -.3, .3, 0, 0, 0], [.2, .5, 1, -.2, .4, 1]], dtype=np.float32)
    parameters = np.asarray([[0, 0, 0, 10, 5, .05], [.1, -.3, .3, .55, .7, .05]], dtype=np.float32)
    frozen = np.asarray([0, (1 << 0) | (1 << 4)], dtype=np.uint32)
    seeds = (rng.normal(size=position.shape).astype(np.float32), rng.normal(size=velocity.shape).astype(np.float32))
    state = (position, velocity, acceleration)
    inputs = tuple(nn.tensor(value, device="gpu", requires_grad=True) for value in state)
    constant = (nn.tensor(parameters, device="gpu"), nn.tensor(frozen, device="gpu", dtype="uint32"))
    seed_tensors = tuple(nn.tensor(seed, device="gpu") for seed in seeds)

    def never_readback(*args, **kwargs):
        pytest.fail("InxPhyGPU forward or backward tried to read a GPU tensor on the host")

    with monkeypatch.context() as guard:
        guard.setattr(compute.Buffer, "cpu", never_readback)
        outputs = differentiable_rigid_step(*inputs, *constant)
        gradients = nn.autograd.grad(outputs, inputs, grad_outputs=seed_tensors)
        with pytest.raises(NotImplementedError, match="first-order"):
            higher_order = differentiable_rigid_step(*inputs, *constant)
            nn.autograd.grad(higher_order, inputs, grad_outputs=seed_tensors, create_graph=True)
    out_p, out_v = (value.cpu().numpy() for value in outputs)
    np.testing.assert_allclose(out_p[0, :3], position[0, :3] + .05 * (velocity[0, :3] + .05 * acceleration[0, :3]))
    np.testing.assert_allclose(out_v[0, :3], velocity[0, :3] + .05 * acceleration[0, :3])
    # Test the unit-length invariant directly. Renormalizing on the host
    # introduces another rounding step for each float32 component.
    lengths = np.linalg.norm(out_p[:, 3:], axis=-1)
    np.testing.assert_allclose(lengths, 1.0, rtol=0, atol=np.finfo(out_p.dtype).eps)

    def objective(values):
        gpu = tuple(nn.tensor(value, device="gpu") for value in values)
        y = differentiable_rigid_step(*gpu, *constant)
        return sum(np.sum(value.cpu().numpy().astype(np.float64) * seed) for value, seed in zip(y, seeds, strict=True))

    epsilon = .002
    for index, gradient in enumerate(gradients):
        derivative = np.empty_like(state[index])
        for j in np.ndindex(*gradient.shape):
            before = [array.copy() for array in state]
            after = [array.copy() for array in state]
            before[index][j] -= epsilon
            after[index][j] += epsilon
            derivative[j] = (objective(after) - objective(before)) / (2 * epsilon)
        np.testing.assert_allclose(gradient.cpu().numpy(), derivative, atol=1e-4, rtol=2e-3)


def test_rigid_adjoint_primal_matches_live_inxphygpu_step(authoring_project, compute_host):
    state = authoring_project
    obj = state.scene.create_game_object("InxPhyGPU forward parity sphere")
    obj.transform.position = Vector3(1, 2, 3)
    obj.add_component("SphereCollider")
    rb = obj.add_component("Rigidbody")
    rb.use_gravity = False
    rb.drag = rb.angular_drag = 0
    rb.max_linear_velocity = rb.max_angular_velocity = 10
    world = _enter_play_single_world(state, PhysicsBackend.GPU)
    try:
        with _Infernux._RuntimeWorldScope(world.id):
            body = world.get_active_scene().find(obj.name).get_component("Rigidbody")
            body.velocity = Vector3(.8, -.2, .4)
            body.angular_velocity = Vector3(-.6, .2, .4)
            snapshot = Physics.get_rigidbody_states([body])

        pos = np.concatenate((snapshot["position"], snapshot["rotation"][:, [3, 0, 1, 2]]), axis=-1)
        vel = np.concatenate((snapshot["linear_velocity"], snapshot["angular_velocity"]), axis=-1)
        np.testing.assert_allclose(pos[0, 3:], [1, 0, 0, 0], atol=1e-6)
        step = .02
        arrays = (pos, vel, np.zeros_like(vel), np.asarray([[0, 0, 0, 10, 10, step]], dtype=np.float32))
        tensors = tuple(nn.tensor(value, device="gpu") for value in arrays)
        prediction, _ = differentiable_rigid_step(*tensors, nn.zeros((1,), device="gpu", dtype="uint32"))
        _step_world(state, delta_time=step)
        with _Infernux._RuntimeWorldScope(world.id):
            actual = Physics.get_rigidbody_states([body], fields=("position", "rotation"))
        pose = np.concatenate((actual["position"], actual["rotation"][:, [3, 0, 1, 2]]), axis=-1)
        np.testing.assert_allclose(prediction.cpu().numpy(), pose, atol=2e-5)
    finally:
        state.manager.exit_play_mode()


def test_constraint_tape_freezes_each_accepted_scene_substep(authoring_project, compute_host, monkeypatch):
    from infernux.lib import EngineConfig, Physics as NativePhysics
    from infernux.physics._rigid_adjoint import _dispatch
    from tests.python.test_physics_unity67_accuracy_and_rw import _add_ground

    state = authoring_project
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 2)
    _add_ground(state.scene)
    obj = state.scene.create_game_object("Constraint recorder box")
    obj.transform.position = Vector3(0, .485, 0)
    obj.add_component("BoxCollider")
    rb = obj.add_component("Rigidbody")
    rb.drag = rb.angular_drag = 0
    world = _enter_play_single_world(state, PhysicsBackend.GPU)
    try:
        with _Infernux._RuntimeWorldScope(world.id):
            body = world.get_active_scene().find(obj.name).get_component("Rigidbody")
            body.velocity = Vector3(.8, -.1, .3)
            assert NativePhysics._get_constraint_tape() is None
            assert RecordedConstraintStep.latest() is None
            RecordedConstraintStep.record()
        _step_world(state)
        with _Infernux._RuntimeWorldScope(world.id):
            tape = NativePhysics._get_constraint_tape()
            recorded = RecordedConstraintStep.latest()
        assert tape is not None and len(tape["substeps"]) == 2
        assert recorded is not None and recorded.substep_count == 2 and recorded.fixed_step == tape["fixed_step"]
        dofs, worlds = tape["dofs"], tape["worlds"]
        capacity, world_row = tape["row_capacity"], tape["world_row"]
        assert dofs == 6 and worlds == 1

        def tensor(buffer, dtype=np.uint32):
            view = compute.Buffer._wrap_native(buffer, shape=(buffer.byte_size // 4,), dtype=dtype,
                                               readonly=True, host=compute_host)
            return nn.from_buffer(view)

        def read(buffer, dtype=np.uint32):
            return tensor(buffer, dtype).detach().cpu().numpy().copy()

        first, second = tape["substeps"]
        assert first["rows"] is not second["rows"]
        first_counts = read(first["counts"])
        count = int(first_counts[2 * world_row])
        assert 3 <= count <= capacity
        first_states = read(first["row_states"], np.float32).reshape(worlds, capacity, 6)[world_row, :count]
        assert np.all(np.isfinite(first_states[:, [0, 2, 4]]))
        assert np.max(first_states[:, 2]) > 0.0
        assert np.any(first_states[:, 4] > 0.0)
        second_count = int(read(second["counts"])[2 * world_row])
        assert second_count > 0
        second_states = read(second["row_states"], np.float32).reshape(worlds, capacity, 6)[world_row, :second_count]
        assert count != second_count or not np.array_equal(first_states[:, 0], second_states[:, 0])

        # Run the actual GPU adjoint stages on the frozen buffers from scene Play.
        project, curvature, gather = NativePhysics._constraint_adjoint_kernels(compute_host)
        values = np.linspace(.25, 1.5, dofs, dtype=np.float32)
        direction = nn.tensor(np.tile(values, (worlds, 1)), device="gpu")
        settings, counts, rows, columns, states, contacts = (
            tensor(first[key]) for key in ("settings", "counts", "rows", "columns", "row_states", "contacts")
        )
        projected, = _dispatch(project, compute_host, (settings, counts, rows, columns, direction),
                               ((worlds, capacity),), worlds * capacity)
        curved, = _dispatch(curvature, compute_host, (settings, counts, rows, projected, states, contacts),
                            ((worlds, capacity),), worlds * capacity)
        offsets = tensor(first["transpose_offsets"])
        entries = tensor(first["transpose_entries"])
        topology = tensor(first["mass_topology"])
        mass_tensor = tensor(first["mass"], np.float32)
        product, = _dispatch(gather, compute_host, (settings, direction, curved, offsets, entries, topology, mass_tensor),
                             ((worlds, dofs),), worlds * dofs)
        row_table = read(first["rows"]).reshape(worlds, capacity, 12)[world_row]
        all_columns = read(first["columns"]).reshape(worlds, tape["column_capacity"], 2)[world_row]
        jacobian = np.zeros((count, dofs), dtype=np.float32)
        for row, (start, size) in enumerate(row_table[:count, :2]):
            active = all_columns[int(start):int(start) + int(size)]
            np.add.at(jacobian[row], active[:, 0], active[:, 1].view(np.float32))
        np.testing.assert_allclose(projected.detach().cpu().numpy()[world_row, :count], jacobian @ values, atol=2.e-6)
        curvature_values = curved.detach().cpu().numpy()[world_row, :count]
        assert np.linalg.norm(curvature_values) > 0
        mass = read(first["mass"], np.float32)
        assert np.all(np.isfinite(mass)) and np.max(mass) > 0.0
        mass_matrix = np.zeros((dofs, dofs), dtype=np.float32)
        lower = np.tril_indices(dofs)
        mass_matrix[lower] = mass
        mass_matrix[(lower[1], lower[0])] = mass
        seed_values = mass_matrix @ values + jacobian.T @ curvature_values
        np.testing.assert_allclose(product.detach().cpu().numpy()[world_row], seed_values, rtol=2.e-5, atol=2.e-5)

        with _Infernux._RuntimeWorldScope(world.id):
            body.velocity = Vector3(-1.1, -.2, .5)
        _step_world(state)
        with _Infernux._RuntimeWorldScope(world.id):
            latest = NativePhysics._get_constraint_tape()
            assert latest["fixed_step"] == tape["fixed_step"] + 1
            RecordedConstraintStep.record(False)
        stale = read(first["row_states"], np.float32).reshape(worlds, capacity, 6)[world_row, :count]
        np.testing.assert_array_equal(stale, first_states)
        np.testing.assert_array_equal(read(first["mass"], np.float32), mass)
        _step_world(state)
        with _Infernux._RuntimeWorldScope(world.id):
            assert RecordedConstraintStep.latest() is None

        # Independently assemble the accepted active-set KKT system. The box
        # manifold can contain redundant hard rows with nonunique multipliers.
        active = first_states[:, 3].view(np.uint32) == 1
        projector = np.diag(active.astype(np.float64))
        compliance = np.zeros(count, dtype=np.float64)
        for index, row in enumerate(row_table[:count]):
            axis, kind = row[3], row[10]
            if kind == 6 and axis == 1 and not active[index] and first_states[index, 4] > 0:
                pair = slice(index, index + 2)
                slip = first_states[pair, 1].astype(np.float64)
                length = np.linalg.norm(slip)
                normal = slip / length if length else first_states[pair, 2] / np.linalg.norm(first_states[pair, 2])
                projector[pair, pair] = np.eye(2) - np.outer(normal, normal)
                compliance[pair] = length / first_states[index, 4]
            elif kind not in (0, 6) and active[index] and not (int(row[11]) & 0x80000000):
                compliance[index] = 1 / row[8].view(np.float32)
        constraint = projector @ jacobian
        resistance = np.diag(compliance) @ projector + np.eye(count) - projector
        kkt = np.block([[mass_matrix, constraint.T], [constraint, -resistance]])
        rhs = np.r_[seed_values, np.zeros(count)]
        expected = np.linalg.lstsq(kkt, rhs, rcond=1.e-10)[0]

        # The native batch consumes the old tape after subsequent live ticks.
        with compute.recording():
            seed = nn.tensor(seed_values, device="gpu")
            gradients = recorded.vjp(0, seed, iterations=32)
        words = gradients.diagnostics.cpu().numpy()
        assert words[0] == 1 and 0 < words[1] <= 32
        residual, reference = words[2:].view(np.float32)
        assert residual <= 1.e-10 * reference
        force_gradient = gradients.generalized_force.cpu().numpy()
        reference_gradient = gradients.reference_acceleration.cpu().numpy()
        np.testing.assert_allclose(force_gradient, expected[:dofs], rtol=2.e-4, atol=2.e-4)
        measured = np.r_[force_gradient, reference_gradient[:count]]
        np.testing.assert_allclose(kkt @ measured, rhs, rtol=2.e-4, atol=2.e-4)
        np.testing.assert_array_equal(reference_gradient[count:], 0.0)

        limited = recorded.vjp(0, seed, iterations=1)
        assert tuple(limited.diagnostics.cpu().numpy()[:2]) == (2, 1)
        zero = recorded.vjp(0, nn.zeros(dofs, device="gpu"), iterations=2)
        np.testing.assert_array_equal(zero.diagnostics.cpu().numpy(), [1, 0, 0, 0])
        np.testing.assert_array_equal(zero.generalized_force.cpu().numpy(), 0.0)
        np.testing.assert_array_equal(zero.reference_acceleration.cpu().numpy(), 0.0)
    finally:
        state.manager.exit_play_mode()


@pytest.mark.parametrize("height, velocity, axis, collider", [
    pytest.param(.482, (0., -.25, 0.), 1, "SphereCollider", id="normal"),
    pytest.param(.482, (0., -.25, 0.), 0, "SphereCollider", id="stick-and-roll"),
    pytest.param(.482, (2., -.25, 0.), 0, "SphereCollider", id="along-slip"),
    pytest.param(.482, (2., -.25, 0.), 2, "SphereCollider", id="across-slip"),
    pytest.param(.485, (0., -.25, 0.), 1, "BoxCollider", id="normal-manifold"),
    pytest.param(2., (0., 0., 0.), 1, "SphereCollider", id="separated"),
])
def test_live_constraint_force_vjp_matches_scene_finite_difference(
        authoring_project, compute_host, monkeypatch, height, velocity, axis, collider):
    from infernux.lib import EngineConfig, ForceMode
    from tests.python.test_physics_unity67_accuracy_and_rw import _add_ground
    from tests.python.test_play_enter_recovery import complete_transition

    state = authoring_project
    monkeypatch.setattr(EngineConfig.get(), "physics_collision_steps", 1)
    _add_ground(state.scene)
    obj = state.scene.create_game_object("Force VJP contact sphere")
    obj.transform.position = Vector3(0, height, 0)
    obj.add_component(collider)
    rb = obj.add_component("Rigidbody")
    rb.mass = 2.5
    rb.drag = rb.angular_drag = 0
    dt = .02

    def first_step(force, *, record=False):
        world = _enter_play_single_world(state, PhysicsBackend.GPU)
        try:
            with _Infernux._RuntimeWorldScope(world.id):
                body = world.get_active_scene().find(obj.name).get_component("Rigidbody")
                body.velocity = Vector3(*velocity)
                load = [0., -7., 0.]
                load[axis] = force
                body.add_force(Vector3(*load), ForceMode.Force)
                RecordedConstraintStep.record(record)
            _step_world(state, delta_time=dt)
            with _Infernux._RuntimeWorldScope(world.id):
                output = Physics.get_rigidbody_states([body], fields=("linear_velocity",))
                tape = RecordedConstraintStep.latest()
            return float(output["linear_velocity"][0, axis]), tape
        finally:
            assert state.manager.exit_play_mode()
            complete_transition(state)

    force = -7. if axis == 1 else 0.
    step = .5
    _, tape = first_step(force, record=True)
    above, _ = first_step(force + step)
    below, _ = first_step(force - step)
    finite_difference = (above - below) / (2 * step)
    assert tape is not None and tape.substep_count == 1 and tape.dofs == 6
    seed = nn.tensor(np.eye(6, dtype=np.float32)[axis] * dt, device="gpu")
    gradient = tape.vjp(0, seed, iterations=16)
    assert gradient.diagnostics.cpu().numpy()[0] == 1
    if axis == 1 and height < .5:
        assert abs(finite_difference) < .9 * dt / rb.mass, "A live normal constraint must change the free-body derivative"
    np.testing.assert_allclose(gradient.generalized_force.cpu().numpy()[axis], finite_difference, rtol=2.e-2, atol=5.e-6)


def _reference_contact_force(residual, diagonals, coefficients, mode):
    result = np.zeros_like(residual)
    for rows, diagonal, coefficient, force in zip(residual, diagonals, coefficients, result, strict=True):
        if diagonal[1] == 0:
            force[0] = max(0., -diagonal[0] * rows[0])
        elif mode == "coulomb":
            force[0] = max(0., -diagonal[0] * rows[0])
            tangent = -diagonal[1] * rows[1:3]
            magnitude = np.linalg.norm(tangent)
            force[1:3] = tangent if magnitude <= coefficient[1] else tangent * coefficient[1] / magnitude
            force[3:] = np.clip(-diagonal[3:] * rows[3:], -coefficient[3:], coefficient[3:])
        else:
            mu = coefficient[0]
            s = coefficient[1:]
            axes = np.r_[rows[0] * mu, rows[1:] * s]
            length = np.linalg.norm(axes[1:])
            if axes[0] >= mu * length:
                continue
            if mu * axes[0] + length <= 0 or length == 0:
                force[:] = -diagonal * rows
            else:
                scale = diagonal[0] / (mu**2 * (1 + mu**2))
                force[0] = -scale * mu * (axes[0] - mu * length)
                force[1:] = -force[0] * axes[1:] / length * s
    return result


@pytest.mark.parametrize("mode", ("coulomb", "elliptic"))
def test_sparse_constraint_adjoint_matches_stationarity_difference(compute_host, mode):
    from infernux.lib import Physics as NativePhysics
    from infernux.physics._rigid_adjoint import _dispatch

    worlds, dofs, capacity, active_rows = 2, 4, 8, 6
    column_capacity = capacity * dofs
    settings = np.zeros((2 + worlds, 4), dtype=np.uint32)
    settings[0] = (0, 1, capacity, column_capacity)
    settings[1] = (0, dofs, worlds, 1 | (32 if mode == "coulomb" else 0))
    ratios = np.array([1.2, 0.7], dtype=np.float32)
    settings[2:, 1] = ratios.view(np.uint32)
    counts = np.zeros((worlds, 2), dtype=np.uint32)
    rows = np.zeros((worlds, capacity, 12), dtype=np.uint32)
    states = np.zeros((worlds, capacity, 6), dtype=np.float32)
    columns = np.zeros((worlds, column_capacity, 2), dtype=np.uint32)
    transpose = np.zeros_like(columns)
    offsets = np.zeros((worlds, 2 * dofs + 1), dtype=np.uint32)
    contact = np.zeros((worlds, 40), dtype=np.uint32)
    friction = np.array([.55, .85], dtype=np.float32)
    contact[:, 24:26] = friction.view(np.uint32)
    contact[:, 34] = 3
    diag = np.array([2.1, 1.7, 1.4, 1.9, 3.5, 2.7], dtype=np.float32)
    residual = np.array([[-.21, .67, -.63, .45, 1.1, -.34],
                         [-1.4, .01, .04, -.15, -.05, .5]], dtype=np.float32)
    bounds = np.array([.35, .84], dtype=np.float32)
    states[:, :active_rows, 0] = residual
    states[:, 1:3, 4] = bounds[:, None]
    rng = np.random.default_rng(1029)
    jacobian = rng.normal(size=(worlds, active_rows, dofs)).astype(np.float32)
    jacobian[np.abs(jacobian) < .45] = 0
    factor = rng.normal(size=(worlds, dofs, dofs)).astype(np.float32)
    mass = factor @ factor.transpose((0, 2, 1)) + np.eye(dofs, dtype=np.float32)
    direction = rng.normal(size=(worlds, dofs)).astype(np.float32)
    u32 = lambda value: np.float32(value).view(np.uint32)
    for world in range(worlds):
        cursor = 0
        for ordinal in range(active_rows):
            sparse = np.flatnonzero(jacobian[world, ordinal])
            rows[world, ordinal, :4] = (cursor, len(sparse), 0, ordinal if ordinal < 3 else 0)
            rows[world, ordinal, 8:11] = (
                u32(diag[ordinal]), u32(.6 if ordinal == 4 else 0.0),
                (0, 6, 6, 1, 3, 2)[ordinal] if mode == "coulomb" else (0, 0, 0, 1, 3, 2)[ordinal],
            )
            for col in sparse:
                columns[world, cursor] = (col, u32(jacobian[world, ordinal, col]))
                cursor += 1
        counts[world] = (active_rows, cursor)
        cursor = 0
        for dof in range(dofs):
            offsets[world, dof] = cursor
            for row in np.flatnonzero(jacobian[world, :, dof]):
                transpose[world, cursor] = (row, u32(jacobian[world, row, dof]))
                cursor += 1
        offsets[world, dofs] = cursor
    mass_topology = np.array(list(range(0, dofs * (dofs + 1), dofs)) + [
        word for row in range(dofs) for col in range(dofs) for word in (col, dofs * row + col)
    ], dtype=np.uint32)

    settings, counts, rows, columns, states, contact, offsets, transpose, mass_topology, mass_tensor, direction_tensor = (
        nn.tensor(value, device="gpu") for value in
        (settings, counts, rows, columns, states, contact, offsets, transpose, mass_topology, mass, direction)
    )
    project, curvature, gather = NativePhysics._constraint_adjoint_kernels(compute_host)
    row_shape = ((worlds, capacity),)
    projected, = _dispatch(project, compute_host, (settings, counts, rows, columns, direction_tensor),
                            row_shape, worlds * capacity)
    curved, = _dispatch(curvature, compute_host, (settings, counts, rows, projected, states, contact),
                         row_shape, worlds * capacity)
    output, = _dispatch(gather, compute_host, (settings, direction_tensor, curved, offsets, transpose,
                                              mass_topology, mass_tensor), (direction.shape,), direction.size)

    coefficient = np.zeros((worlds, 6), dtype=np.float64)
    if mode == "coulomb":
        coefficient[:, 1] = bounds
    else:
        coefficient[:, 0] = friction[0] * ratios
        coefficient[:, 1:3] = friction
    padded_diag = np.broadcast_to(np.r_[diag[:3], 0.0, 0.0, 0.0], (worlds, 6))
    j = jacobian.astype(np.float64)

    def stationarity(variation):
        r = residual.astype(np.float64) + (j @ variation[..., None])[..., 0]
        f = np.empty_like(r)
        padded = np.pad(r[:, :3], ((0, 0), (0, 3)))
        f[:, :3] = _reference_contact_force(padded, padded_diag, coefficient, mode)[:, :3]
        f[:, 3] = -diag[3] * r[:, 3]
        f[:, 4] = np.clip(-diag[4] * r[:, 4], -.6, .6)
        f[:, 5] = -diag[5] * np.minimum(r[:, 5], 0.0)
        return (mass @ variation[..., None] - j.transpose((0, 2, 1)) @ f[..., None])[..., 0]

    h = 1.e-4
    expected = (stationarity(h * direction) - stationarity(-h * direction)) / (2 * h)
    np.testing.assert_allclose(output.detach().cpu().numpy(), expected, rtol=2.e-5, atol=2.e-5)
    np.testing.assert_array_equal(projected.detach().cpu().numpy()[:, active_rows:], 0.0)
    np.testing.assert_array_equal(curved.detach().cpu().numpy()[:, active_rows:], 0.0)


@pytest.mark.parametrize("mode", ("coulomb", "elliptic"))
def test_contact_force_adjoint_matches_active_regions(compute_host, monkeypatch, mode):
    residual = np.asarray([
        [3., .2, .3, .4, .5, .6],   # Inactive normal-only contact.
        [-3., 0., 0., .4, .5, .6], # Normal-only contact with no friction coefficient.
        [-3., 0., 0., .08, .5, .05], # Zero slip, with active scalar spin and roll limits.
        [-.2, .6, -.75, .5, -.1, .8], # Circular sliding or elliptic cone middle.
        [2., .03, .07, .2, .5, .1],   # Satisfied elliptic cone or zero Coulomb bound.
        [-3., .03, -.07, .2, .5, .1], # Active force with the last three axes padded.
    ], dtype=np.float64)
    diagonals = np.asarray([
        [2, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [3, 2, 2, 1, 2, 3],
        [3, 2, 2, 1, 2, 3], [2, 4, 4, 0, 0, 0], [2, 4, 4, 0, 0, 0],
    ], dtype=np.float64)
    coefficients = np.asarray([
        [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [.7, .4, .4, .3, .4, .2],
        [.7, .4, .4, .3, .4, .2], [.7, 0, 0, 0, 0, 0] if mode == "coulomb" else [.7, .4, .4, 0, 0, 0],
        [.7, .4, .4, 0, 0, 0],
    ], dtype=np.float64)
    seed = np.random.default_rng(194).normal(size=residual.shape).astype(np.float32)
    # A force seed along the slip has zero residual slope in the sliding disk.
    if mode == "coulomb":
        seed[3, 1:3] = residual[3, 1:3]
    data = (residual, diagonals, coefficients)
    source = compute.Buffer(shape=(residual.shape[0] + 1, 6), device="gpu")
    r = nn.from_buffer(source.view(offset=6, shape=residual.shape), requires_grad=True)
    d, c = (nn.tensor(value.astype(np.float32), device="gpu", requires_grad=True) for value in data[1:])
    inputs = (r, d, c)
    s = nn.tensor(seed, device="gpu")

    def never_readback(*args, **kwargs):
        pytest.fail("Contact force differentiation tried to read a GPU tensor on the host")

    with monkeypatch.context() as guard:
        guard.setattr(compute.Buffer, "cpu", never_readback)
        with compute.recording():
            source.set_data(residual.astype(np.float32), offset=6)
            f = differentiable_contact_force(*inputs, mode=mode)
            source.set_data(-residual.astype(np.float32), offset=6)
            gradients = nn.autograd.grad(f, inputs, grad_outputs=s)

    reference_force = _reference_contact_force(residual, diagonals, coefficients, mode)
    np.testing.assert_allclose(f.cpu().numpy(), reference_force, atol=2e-6)
    epsilon = 1e-5
    actual_vjps = tuple(gradient.cpu().numpy() for gradient in gradients)
    for parameter, (values, actual_vjp) in enumerate(zip(data, actual_vjps, strict=True)):
        reference_vjp = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            # Zero diagonals are padding. A zero bound chooses the disabled
            # contact branch, whose derivative is defined one-sided.
            if parameter != 0 and values[index] == 0.0:
                continue
            plus = [array.copy() for array in data]
            minus = [array.copy() for array in data]
            plus[parameter][index] += epsilon
            minus[parameter][index] -= epsilon
            delta = _reference_contact_force(*plus, mode)
            delta -= _reference_contact_force(*minus, mode)
            reference_vjp[index] = np.sum(delta * seed) / (2 * epsilon)
        np.testing.assert_allclose(actual_vjp, reference_vjp, atol=3e-6)
    if mode == "coulomb":
        np.testing.assert_allclose(actual_vjps[0][3, 1:3], 0., atol=2e-6)
