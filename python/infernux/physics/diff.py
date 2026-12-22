"""Differentiable point masses with a smooth ground-contact penalty.

The point model runs on CPU or in resident Slang kernels.
``infernux.physics.RecordedConstraintStep`` differentiates accepted production
InxPhyGPU constraint solves. ``infernux.physics.differentiable_rigid_step``
differentiates the subsequent rigid-body advance.
"""

from __future__ import annotations

import struct
import threading

import numpy as np

import infernux as inx
from infernux import compute
from infernux.nn._autograd_tape import attach_multi_output_grad_fn
from infernux.nn._tensor import Tensor, as_tensor
from infernux.nn.arena import alloc_gpu_f32_slab, recycle_gpu_slab
from infernux.nn.dtypes import float32 as _f32


_SLANG_DIFF_PHYSICS_COMMON = r"""
struct DiffStepConfig
{
    float dt;
    float gx;
    float gy;
    float gz;
    float ground_y;
    float k_ground;
    float c_ground;
    float lin_damp;
    float scalar_inv_mass;
    uint n_bodies;
    uint mass_mode;
    uint groups_x;
};

INX_ROOT_CONSTANTS ConstantBuffer<DiffStepConfig> cfg;

float resolve_inv_mass(StructuredBuffer<float> mbuf, uint body_idx)
{
    if (cfg.mass_mode == 1u)
    {
        return 1.0f / mbuf[body_idx];
    }
    if (cfg.mass_mode == 2u)
    {
        return 1.0f / mbuf[0u];
    }
    return cfg.scalar_inv_mass;
}

[Differentiable]
float2 euler_lane_step(float p, float v, float f, no_diff uint axis, no_diff float im)
{
    float g = (axis == 0u) ? cfg.gx : ((axis == 1u) ? cfg.gy : cfg.gz);
    float contact_f = 0.0f;
    if (axis == 1u)
    {
        float pen = cfg.ground_y - p;
        if (pen > 0.0f)
        {
            float denom = pen + 0.01f;
            float smooth_h = (pen * pen) / denom;
            float gate = pen / denom;
            float v_in = (v < 0.0f) ? v : 0.0f;
            contact_f = cfg.k_ground * smooth_h - cfg.c_ground * v_in * gate;
        }
    }
    float acc = g + (f + contact_f) * im - cfg.lin_damp * v;
    float v_next = v + acc * cfg.dt;
    float p_next = p + v_next * cfg.dt;
    return float2(p_next, v_next);
}
"""

_SLANG_DIFF_PHYSICS_FWD_SOURCE = (
    _SLANG_DIFF_PHYSICS_COMMON
    + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> pos;
[[vk::binding(1, 0)]] StructuredBuffer<float> vel;
[[vk::binding(2, 0)]] StructuredBuffer<float> force;
[[vk::binding(3, 0)]] StructuredBuffer<float> mass_buf;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> next_pos;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> next_vel;

[shader("compute")]
[numthreads(256, 1, 1)]
void forward_step(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * cfg.groups_x * 256u;
    uint total_lanes = cfg.n_bodies * 3u;
    if (idx >= total_lanes)
        return;
    uint body_idx = idx / 3u;
    uint axis = idx - body_idx * 3u;
    float im = resolve_inv_mass(mass_buf, body_idx);
    float2 out_pv = euler_lane_step(pos[idx], vel[idx], force[idx], axis, im);
    next_pos[idx] = out_pv.x;
    next_vel[idx] = out_pv.y;
}
"""
)

_SLANG_DIFF_PHYSICS_BWD_SOURCE = (
    _SLANG_DIFF_PHYSICS_COMMON
    + r"""
[[vk::binding(0, 0)]] StructuredBuffer<float> pos;
[[vk::binding(1, 0)]] StructuredBuffer<float> vel;
[[vk::binding(2, 0)]] StructuredBuffer<float> mass_buf;
[[vk::binding(3, 0)]] StructuredBuffer<float> d_next_pos;
[[vk::binding(4, 0)]] StructuredBuffer<float> d_next_vel;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> d_pos;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> d_vel;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> d_force;

[shader("compute")]
[numthreads(256, 1, 1)]
void backward_step(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x + tid.y * cfg.groups_x * 256u;
    uint total_lanes = cfg.n_bodies * 3u;
    if (idx >= total_lanes)
        return;
    uint body_idx = idx / 3u;
    uint axis = idx - body_idx * 3u;
    float im = resolve_inv_mass(mass_buf, body_idx);

    DifferentialPair<float> dp_p = diffPair(pos[idx], 0.0f);
    DifferentialPair<float> dp_v = diffPair(vel[idx], 0.0f);
    DifferentialPair<float> dp_f = diffPair(0.0f, 0.0f);
    bwd_diff(euler_lane_step)(
        dp_p,
        dp_v,
        dp_f,
        axis,
        im,
        float2(d_next_pos[idx], d_next_vel[idx])
    );
    d_pos[idx] = dp_p.d;
    d_vel[idx] = dp_v.d;
    d_force[idx] = dp_f.d;
}
"""
)

_KERNEL_LOCK = threading.Lock()
_FWD_KERNEL: compute.Kernel | None = None
_BWD_KERNEL: compute.Kernel | None = None
_DUMMY_MASS_BUFFERS: dict[int, compute.Buffer] = {}


def _get_physics_kernels() -> tuple[compute.Kernel, compute.Kernel]:
    global _FWD_KERNEL, _BWD_KERNEL
    with _KERNEL_LOCK:
        if _FWD_KERNEL is None:
            _FWD_KERNEL = compute.Kernel._from_inline_slang(
                _SLANG_DIFF_PHYSICS_FWD_SOURCE,
                "forward_step",
                name="diff_physics_euler_fwd",
                domain=None,
                complete_writes=("next_pos", "next_vel"),
                work_read_indices=(0, 1, 2, 3),
                work_write_indices=(4, 5),
            )
        if _BWD_KERNEL is None:
            _BWD_KERNEL = compute.Kernel._from_inline_slang(
                _SLANG_DIFF_PHYSICS_BWD_SOURCE,
                "backward_step",
                name="diff_physics_euler_bwd",
                domain=None,
                complete_writes=("d_pos", "d_vel", "d_force"),
                work_read_indices=(0, 1, 2, 3, 4),
                work_write_indices=(5, 6, 7),
            )
        return _FWD_KERNEL, _BWD_KERNEL


def _get_dummy_mass_buffer(host) -> compute.Buffer:
    host_id = int(host.identity)
    with _KERNEL_LOCK:
        buf = _DUMMY_MASS_BUFFERS.get(host_id)
        if buf is None or buf.closed or getattr(buf, "_host", None) is not host:
            buf = compute.Buffer(
                shape=(1,),
                dtype=np.float32,
                device="gpu",
                data=np.ones((1,), dtype=np.float32),
            )
            _DUMMY_MASS_BUFFERS[host_id] = buf
        return buf


def _dispatch_groups_1d(total_lanes: int, host) -> tuple[int, int, int]:
    total_groups = max(1, (total_lanes + 255) // 256)
    max_x = int(host.max_dispatch_groups_x) if host is not None else 65535
    gx = min(total_groups, max_x)
    gy = max(1, (total_groups + gx - 1) // gx)
    return gx, gy, 1


def _pack_physics_push_constants(
    *,
    dt: float,
    gravity: tuple[float, float, float],
    ground_height: float,
    contact_stiffness: float,
    contact_damping: float,
    linear_damping: float,
    scalar_inv_mass: float,
    n_bodies: int,
    mass_mode: int,
    groups_x: int,
) -> bytes:
    return struct.pack(
        "<9f3I",
        float(dt),
        float(gravity[0]),
        float(gravity[1]),
        float(gravity[2]),
        float(ground_height),
        float(contact_stiffness),
        float(contact_damping),
        float(linear_damping),
        float(scalar_inv_mass),
        int(n_bodies),
        int(mass_mode),
        int(groups_x),
    )


def _ensure_f32_tensor(x, device: str | None = None) -> Tensor:
    t = x if isinstance(x, Tensor) else as_tensor(x)
    if device is not None and t.device != device:
        t = t.to(device)
    if t._dtype_desc != _f32:
        t = t.to(dtype=_f32)
    return t.contiguous()


def _resolve_gpu_mass(
    mass: float | Tensor | compute.Buffer,
    n_bodies: int,
    host,
) -> tuple[compute.Buffer, float, int, bool]:
    """Return ``(mass_buf, scalar_inv_mass, mass_mode, should_close_view)`` without host readbacks."""
    from infernux.nn._gpu_tensor_kernels import gpu_strided_contiguous

    if isinstance(mass, compute.Buffer):
        if mass.device != "gpu":
            raise ValueError("GPU diff_step requires GPU mass Buffer/Tensor or Python float")
        cnt = int(mass.element_count)
        if cnt not in (1, n_bodies):
            raise ValueError(f"diff_step mass Buffer must have 1 or {n_bodies} elements, got {cnt}")
        if mass._dtype.scalar != np.dtype(np.float32) or mass._dtype.lanes != 1:
            raise TypeError("diff_step mass Buffer must have scalar float32 dtype")
        mode = 2 if cnt == 1 else 1
        if len(mass.shape) == 1:
            return mass, 1.0, mode, False
        return mass.view(offset=0, count=cnt, shape=(cnt,), readonly=True), 1.0, mode, True

    if isinstance(mass, Tensor):
        mt = mass if mass.device == "gpu" else mass.to("gpu")
        if mt._dtype_desc != _f32:
            mt = mt.to(dtype=_f32)
        cnt = int(mt.numel())
        if cnt not in (1, n_bodies):
            raise ValueError(f"diff_step mass Tensor must have 1 or {n_bodies} elements, got {cnt}")
        mode = 2 if cnt == 1 else 1
        ft = mt.reshape((cnt,))
        if ft.is_contiguous() and ft._storage_offset == 0:
            if ft._data.shape == (cnt,):
                return ft._data, 1.0, mode, False
            return ft._data.view(offset=0, count=cnt, shape=(cnt,), readonly=True), 1.0, mode, True
        return gpu_strided_contiguous(ft), 1.0, mode, True

    inv_m = 1.0 / float(mass)
    return _get_dummy_mass_buffer(host), inv_m, 0, False


def _cpu_diff_step(
    pos: np.ndarray,
    vel: np.ndarray,
    force_np: np.ndarray,
    inv_mass_np: np.ndarray,
    cfg_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    im = inv_mass_np[:, None]
    dt = float(cfg_np[0])
    g = cfg_np[1:4][None, :]
    ground_y = float(cfg_np[4])
    k_ground = float(cfg_np[5])
    c_ground = float(cfg_np[6])
    lin_damp = float(cfg_np[7])

    contact_f = np.zeros_like(pos)
    pen = ground_y - pos[:, 1]
    mask = pen > 0.0
    if np.any(mask):
        pm = pen[mask]
        denom = pm + 0.01
        smooth_h = (pm * pm) / denom
        gate = pm / denom
        v_in = np.minimum(vel[mask, 1], 0.0)
        contact_f[mask, 1] = k_ground * smooth_h - c_ground * v_in * gate

    acc = g + (force_np + contact_f) * im - lin_damp * vel
    v_next = (vel + acc * dt).astype(np.float32, copy=False)
    p_next = (pos + v_next * dt).astype(np.float32, copy=False)
    return p_next, v_next


def _cpu_diff_vjp(
    g_p_next: np.ndarray,
    g_v_next_seed: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    inv_mass_np: np.ndarray,
    cfg_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    im = inv_mass_np[:, None]
    dt = float(cfg_np[0])
    ground_y = float(cfg_np[4])
    k_ground = float(cfg_np[5])
    c_ground = float(cfg_np[6])
    lin_damp = float(cfg_np[7])

    g_v_next = g_v_next_seed + g_p_next * dt
    g_acc = g_v_next * dt

    g_force = g_acc * im
    g_vel = g_v_next - g_acc * lin_damp
    g_pos = g_p_next.copy()

    pen = ground_y - pos[:, 1]
    mask = pen > 0.0
    if np.any(mask):
        pm = pen[mask]
        denom = pm + 0.01
        dsmooth_dpen = (pm * (pm + 0.02)) / (denom * denom)
        dgate_dpen = 0.01 / (denom * denom)
        v_y = vel[mask, 1]
        v_in = np.minimum(v_y, 0.0)
        dv_in_dv = (v_y < 0.0).astype(np.float32)
        gate = pm / denom
        ga_y = g_acc[mask, 1] * inv_mass_np[mask]
        dcontact_dpen = k_ground * dsmooth_dpen - c_ground * v_in * dgate_dpen
        dcontact_dv = -c_ground * gate * dv_in_dv
        g_pos[mask, 1] -= ga_y * dcontact_dpen
        g_vel[mask, 1] += ga_y * dcontact_dv

    return (
        g_pos.astype(np.float32, copy=False),
        g_vel.astype(np.float32, copy=False),
        g_force.astype(np.float32, copy=False),
    )


def diff_step(
    positions: Tensor,
    velocities: Tensor,
    forces: Tensor,
    *,
    mass: float | Tensor | compute.Buffer = 1.0,
    dt: float = 1.0 / 60.0,
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
    ground_height: float = 0.0,
    contact_stiffness: float = 2000.0,
    contact_damping: float = 20.0,
    linear_damping: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Advance ``(N, 3)`` positions and velocities by one differentiable step.

    All intermediate buffers and ``mass`` remain 100% device-resident when inputs
    live on ``"gpu"``, with scalar config passed via ``INX_ROOT_CONSTANTS`` push
    constants (0 config SSBOs, <= 8 bindings for Vulkan and baseline WebGPU).
    Gradients propagate wrt ``positions``, ``velocities``, and ``forces``.
    """
    pos = _ensure_f32_tensor(positions)
    dev = pos.device
    vel = _ensure_f32_tensor(velocities, dev)
    frc = _ensure_f32_tensor(forces, dev)
    if pos.ndim != 2 or pos.shape[1] != 3 or vel.shape != pos.shape or frc.shape != pos.shape:
        raise ValueError("diff_step expects positions, velocities, and forces of shape (N, 3)")
    n_bodies = pos.shape[0]
    total_lanes = n_bodies * 3

    if dev == "gpu":
        from infernux.nn._gpu_tensor_kernels import gpu_strided_contiguous

        def _exact_flat_f32_buf(t: Tensor) -> tuple[compute.Buffer, bool]:
            ft = _ensure_f32_tensor(t, "gpu").reshape((total_lanes,))
            if ft.is_contiguous() and ft._storage_offset == 0:
                if ft._data.shape == (total_lanes,):
                    return ft._data, False
                return ft._data.view(offset=0, count=total_lanes, shape=(total_lanes,), readonly=True), True
            return gpu_strided_contiguous(ft), True

        fwd_kern, bwd_kern = _get_physics_kernels()
        host = pos._data._host
        groups = _dispatch_groups_1d(total_lanes, host)

        pos_buf, close_pos = _exact_flat_f32_buf(pos)
        vel_buf, close_vel = _exact_flat_f32_buf(vel)
        frc_buf, close_frc = _exact_flat_f32_buf(frc)
        mass_buf, scalar_im, mass_mode, close_mass = _resolve_gpu_mass(mass, n_bodies, host)

        pc_bytes = _pack_physics_push_constants(
            dt=dt,
            gravity=gravity,
            ground_height=ground_height,
            contact_stiffness=contact_stiffness,
            contact_damping=contact_damping,
            linear_damping=linear_damping,
            scalar_inv_mass=scalar_im,
            n_bodies=n_bodies,
            mass_mode=mass_mode,
            groups_x=groups[0],
        )

        out_pos_buf = alloc_gpu_f32_slab(total_lanes)
        out_vel_buf = alloc_gpu_f32_slab(total_lanes)
        try:
            with compute._coalesce_commands():
                compute.launch(
                    fwd_kern,
                    (pos_buf, vel_buf, frc_buf, mass_buf, out_pos_buf, out_vel_buf),
                    *groups,
                    push_constants=pc_bytes,
                )
            next_pos_raw = Tensor._from_buffer(out_pos_buf, (n_bodies, 3), dtype_desc=_f32)
            next_vel_raw = Tensor._from_buffer(out_vel_buf, (n_bodies, 3), dtype_desc=_f32)
        finally:
            if close_frc:
                frc_buf._close(flush=False)
            out_pos_buf._close(flush=False)
            out_vel_buf._close(flush=False)

        track_grad = inx.nn.is_grad_enabled() and (
            positions.requires_grad or velocities.requires_grad or forces.requires_grad
        )
        if not track_grad:
            if close_pos:
                pos_buf._close(flush=False)
            if close_vel:
                vel_buf._close(flush=False)
            if close_mass:
                mass_buf._close(flush=False)
            return next_pos_raw, next_vel_raw

        saved_pos = pos.detach()
        saved_vel = vel.detach()
        saved_mass_ref = mass.detach() if isinstance(mass, Tensor) else mass
        if close_pos:
            pos_buf._close(flush=False)
        if close_vel:
            vel_buf._close(flush=False)
        if close_mass:
            mass_buf._close(flush=False)

        def _gpu_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
            gp_t, gv_t = grad_outs
            d_out_pos, c_dp = _exact_flat_f32_buf(gp_t)
            d_out_vel, c_dv = _exact_flat_f32_buf(gv_t)
            p_bwd_buf, c_pb = _exact_flat_f32_buf(saved_pos)
            v_bwd_buf, c_vb = _exact_flat_f32_buf(saved_vel)
            m_bwd_buf, _sim, _mm, c_mb = _resolve_gpu_mass(saved_mass_ref, n_bodies, host)

            d_pos_buf = alloc_gpu_f32_slab(total_lanes)
            d_vel_buf = alloc_gpu_f32_slab(total_lanes)
            d_frc_buf = alloc_gpu_f32_slab(total_lanes)
            try:
                with compute._coalesce_commands():
                    compute.launch(
                        bwd_kern,
                        (
                            p_bwd_buf,
                            v_bwd_buf,
                            m_bwd_buf,
                            d_out_pos,
                            d_out_vel,
                            d_pos_buf,
                            d_vel_buf,
                            d_frc_buf,
                        ),
                        *groups,
                        push_constants=pc_bytes,
                    )
                g_pos = (
                    Tensor._from_buffer(d_pos_buf, (n_bodies, 3), dtype_desc=_f32)
                    if positions.requires_grad
                    else None
                )
                g_vel = (
                    Tensor._from_buffer(d_vel_buf, (n_bodies, 3), dtype_desc=_f32)
                    if velocities.requires_grad
                    else None
                )
                g_frc = (
                    Tensor._from_buffer(d_frc_buf, (n_bodies, 3), dtype_desc=_f32)
                    if forces.requires_grad
                    else None
                )
                if g_pos is None:
                    recycle_gpu_slab(d_pos_buf)
                if g_vel is None:
                    recycle_gpu_slab(d_vel_buf)
                if g_frc is None:
                    recycle_gpu_slab(d_frc_buf)
                return (g_pos, g_vel, g_frc)
            finally:
                if c_dp:
                    d_out_pos._close(flush=False)
                if c_dv:
                    d_out_vel._close(flush=False)
                if c_pb:
                    p_bwd_buf._close(flush=False)
                if c_vb:
                    v_bwd_buf._close(flush=False)
                if c_mb:
                    m_bwd_buf._close(flush=False)
                if not d_pos_buf.closed:
                    d_pos_buf._close(flush=False)
                if not d_vel_buf.closed:
                    d_vel_buf._close(flush=False)
                if not d_frc_buf.closed:
                    d_frc_buf._close(flush=False)

        saved_state = (
            (saved_pos, saved_vel, saved_mass_ref)
            if isinstance(saved_mass_ref, Tensor)
            else (saved_pos, saved_vel)
        )
        return attach_multi_output_grad_fn(
            (next_pos_raw, next_vel_raw),
            (positions, velocities, forces),
            _gpu_bwd,
            name="diff_physics_step_gpu",
            saved=saved_state,
        )  # type: ignore[return-value]

    cfg_arr = np.array(
        [
            float(dt),
            float(gravity[0]),
            float(gravity[1]),
            float(gravity[2]),
            float(ground_height),
            float(contact_stiffness),
            float(contact_damping),
            float(linear_damping),
        ],
        dtype=np.float32,
    )
    if isinstance(mass, compute.Buffer):
        m_arr = mass.cpu().numpy(copy=False).astype(np.float32).reshape((-1,))
        inv_m_np = np.broadcast_to(1.0 / m_arr, (n_bodies,)).copy()
    elif isinstance(mass, Tensor):
        m_arr = mass.detach().cpu().numpy().astype(np.float32).reshape((-1,))
        inv_m_np = np.broadcast_to(1.0 / m_arr, (n_bodies,)).copy()
    else:
        inv_m_np = np.full((n_bodies,), 1.0 / float(mass), dtype=np.float32)

    pos_np = pos.detach().numpy()
    vel_np = vel.detach().numpy()
    frc_np = frc.detach().numpy()
    p_next_np, v_next_np = _cpu_diff_step(pos_np, vel_np, frc_np, inv_m_np, cfg_arr)
    next_pos_cpu = Tensor(p_next_np, dtype=_f32, device="cpu")
    next_vel_cpu = Tensor(v_next_np, dtype=_f32, device="cpu")

    def _cpu_bwd(grad_outs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
        gp_np = grad_outs[0].detach().cpu().numpy().astype(np.float32, copy=False)
        gv_np = grad_outs[1].detach().cpu().numpy().astype(np.float32, copy=False)
        g_pos_np, g_vel_np, g_frc_np = _cpu_diff_vjp(gp_np, gv_np, pos_np, vel_np, inv_m_np, cfg_arr)
        return (
            Tensor(g_pos_np, dtype=_f32, device="cpu") if positions.requires_grad else None,
            Tensor(g_vel_np, dtype=_f32, device="cpu") if velocities.requires_grad else None,
            Tensor(g_frc_np, dtype=_f32, device="cpu") if forces.requires_grad else None,
        )

    if inx.nn.is_grad_enabled() and (positions.requires_grad or velocities.requires_grad or forces.requires_grad):
        return attach_multi_output_grad_fn(
            (next_pos_cpu, next_vel_cpu),
            (positions, velocities, forces),
            _cpu_bwd,
            name="diff_physics_step_cpu",
        )  # type: ignore[return-value]
    return next_pos_cpu, next_vel_cpu


class DifferentiablePhysicsStep(inx.nn.Module):
    """Reusable ``nn.Module`` wrapper around :func:`diff_step`."""

    def __init__(
        self,
        *,
        mass: float | Tensor | compute.Buffer = 1.0,
        dt: float = 1.0 / 60.0,
        gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
        ground_height: float = 0.0,
        contact_stiffness: float = 2000.0,
        contact_damping: float = 20.0,
        linear_damping: float = 0.05,
    ) -> None:
        super().__init__()
        self.mass = mass if isinstance(mass, (Tensor, compute.Buffer)) else float(mass)
        self.dt = float(dt)
        self.gravity = (float(gravity[0]), float(gravity[1]), float(gravity[2]))
        self.ground_height = float(ground_height)
        self.contact_stiffness = float(contact_stiffness)
        self.contact_damping = float(contact_damping)
        self.linear_damping = float(linear_damping)

    def forward(self, positions: Tensor, velocities: Tensor, forces: Tensor) -> tuple[Tensor, Tensor]:
        return diff_step(
            positions,
            velocities,
            forces,
            mass=self.mass,
            dt=self.dt,
            gravity=self.gravity,
            ground_height=self.ground_height,
            contact_stiffness=self.contact_stiffness,
            contact_damping=self.contact_damping,
            linear_damping=self.linear_damping,
        )


__all__ = ["DifferentiablePhysicsStep", "diff_step"]
