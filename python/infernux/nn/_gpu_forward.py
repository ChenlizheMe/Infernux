"""Whole forward lowering to the common native compute-work recipe."""
import math
import struct
from types import SimpleNamespace

from infernux import compute
from infernux.lib import _Infernux as native
from . import _primitives as p
from ._tensor import Tensor, _empty


class GpuForward:
    def __init__(self, plan, inputs, *, run=None, for_training: bool = False):
        from infernux._compiler.kernel_contract import ARRAY_KINDS
        from ._gpu_ops import (
            build_static_conv_fwd_op,
            build_static_flash_attn_bwd_ops,
            build_static_flash_attn_fwd_op,
            build_static_layer_norm_fwd_op,
            build_static_rms_norm_fwd_op,
            build_static_softmax_fwd_op,
            build_static_swiglu_bwd_op,
            build_static_swiglu_op,
            build_static_tiled_gemm_op,
        )
        from .arena import ArenaSlotSpec, LivenessArenaPlanner, TransientArena
        from .dtypes import resolve_dtype
        from ._plan import _softmax_geometry

        is_training = (run is not None) or bool(for_training)

        self.plan = plan
        self.layout = self.input_layout(inputs)
        self.work = None
        self._native_inference = None
        self.arena_plan = None
        self.fused_backward: dict[int, tuple] = {}
        self.flash_lse_shapes: dict[int, tuple[int, ...]] = {}
        self.non_retained_layer_indices: frozenset[int] = frozenset()
        self.parameters = tuple(sorted(plan.definition.used_parameters))
        self.buffers = tuple(sorted(plan.used_buffers))
        self.inline_constants = tuple(range(len(plan.inline_constants)))
        prototypes = []
        arena = None
        try:
            def prototype(value, *, readonly=True):
                result = value.view(readonly=readonly)
                prototypes.append(result)
                return result

            values = tuple(prototype(value._data) for value in inputs)
            state = tuple(prototype(value) for value in (plan.root._state if run is None else run.state))
            buf_state = tuple(prototype(value) for value in plan.root._buffer_state)
            const_state = tuple(prototype(value) for value in plan.inline_constants)
            prog_src = plan.root._program_source

            # Map start_layer_idx -> (kind, final_layer_idx, elided_layer_indices, payload)
            fused_chains: dict[int, tuple[str, int, tuple[int, ...], tuple]] = {}
            consumer_counts: dict[int, int] = {}
            for lyr in plan.layers:
                for src_idx in lyr.inputs:
                    consumer_counts[src_idx] = consumer_counts.get(src_idx, 0) + 1
            for res_idx in plan.result_specs:
                consumer_counts[res_idx] = consumer_counts.get(res_idx, 0) + 1

            def _elidable(layer_pos: int) -> bool:
                v_id = layer_pos + plan.input_count
                return consumer_counts.get(v_id, 0) == 1 and v_id not in plan.result_specs

            dummy_f32 = _empty((1,), "gpu", "float32")
            prototypes.append(dummy_f32)
            dummy_b = dummy_f32

            def _probe_flash_sdpa(bh_a: int, lq_a: int, lk_a: int, d_a: int, dv_a: int, is_c: bool, sm_sc: float) -> bool:
                if not is_training:
                    return (
                        build_static_flash_attn_fwd_op(
                            dummy_b, dummy_b, dummy_b, dummy_b,
                            bh=bh_a, lq=lq_a, lk=lk_a, d_dim=d_a, dv_dim=dv_a,
                            is_causal=is_c, sm_scale=sm_sc, program_source=prog_src,
                        )
                        is not None
                    )
                fwd_p = build_static_flash_attn_fwd_op(
                    dummy_b, dummy_b, dummy_b, dummy_b,
                    bh=bh_a, lq=lq_a, lk=lk_a, d_dim=d_a, dv_dim=dv_a,
                    is_causal=is_c, sm_scale=sm_sc, lse_buf=dummy_b, program_source=prog_src,
                )
                bwd_p = (
                    build_static_flash_attn_bwd_ops(
                        dummy_b, dummy_b, dummy_b, dummy_b, dummy_b, dummy_b, dummy_b, dummy_b, dummy_b,
                        bh=bh_a, lq=lq_a, lk=lk_a, d_dim=d_a, dv_dim=dv_a,
                        is_causal=is_c, sm_scale=sm_sc, program_source=prog_src,
                    )
                    if fwd_p is not None
                    else None
                )
                return fwd_p is not None and bwd_p is not None

            n_layers = len(plan.layers)
            idx = 0
            while idx < n_layers:
                lyr = plan.layers[idx]
                lin_val = idx + plan.input_count

                # 1. SDPA / FlashAttention-2 subgraph fusion (5 to 9 layers -> 1 kernel, O(N) memory)
                if (
                    lyr.kind == "transpose"
                    and lyr.dtype == "float32"
                    and len(lyr.input_shape) == 3
                    and lyr.options == (1, 2)
                    and _elidable(idx)
                    and idx + 4 < n_layers
                    and plan.layers[idx + 1].kind == "matmul"
                ):
                    l_mm1 = plan.layers[idx + 1]
                    l_aff = plan.layers[idx + 2]
                    bh_a, lq_a, d_a = l_mm1.input_shape
                    lk_a = l_mm1.output_shape[-1]
                    if (
                        min(bh_a, lq_a, lk_a, d_a) > 0
                        and l_mm1.dtype == "float32"
                        and l_mm1.inputs[1] == lin_val
                        and _elidable(idx + 1)
                        and l_aff.kind == "affine"
                        and l_aff.inputs == (idx + 1 + plan.input_count,)
                        and l_aff.options[1] == 0.0
                        and _elidable(idx + 2)
                    ):
                        sm_scale = float(l_aff.options[0])
                        # Non-causal SDPA: transpose -> matmul -> affine -> softmax -> matmul
                        l_sm = plan.layers[idx + 3]
                        l_mm2 = plan.layers[idx + 4]
                        if (
                            l_sm.kind == "softmax"
                            and l_sm.options == (2,)
                            and l_sm.inputs == (idx + 2 + plan.input_count,)
                            and _elidable(idx + 3)
                            and l_mm2.kind == "matmul"
                            and l_mm2.dtype == "float32"
                            and l_mm2.inputs[0] == idx + 3 + plan.input_count
                            and max(d_a, l_mm2.output_shape[-1]) <= 128
                        ):
                            if _probe_flash_sdpa(bh_a, lq_a, lk_a, d_a, l_mm2.output_shape[-1], False, sm_scale):
                                elided = (idx, idx + 1, idx + 2, idx + 3)
                                fused_chains[idx] = (
                                    "flash_sdpa",
                                    idx + 4,
                                    elided,
                                    (l_mm1.inputs[0], lyr.inputs[0], l_mm2.inputs[1], bh_a, lq_a, lk_a, d_a, l_mm2.output_shape[-1], False, sm_scale),
                                )
                                idx += 5
                                continue
                        # Causal SDPA: transpose -> matmul -> affine -> inline_constant -> reshape [-> expand] -> add -> softmax -> matmul
                        c_step = idx + 3
                        if c_step + 4 < n_layers and plan.layers[c_step].kind == "inline_constant" and _elidable(c_step):
                            r_step = c_step + 1
                            if plan.layers[r_step].kind == "reshape" and plan.layers[r_step].inputs == (c_step + plan.input_count,) and _elidable(r_step):
                                add_step = r_step + 1
                                extra_elided = [c_step, r_step]
                                if (
                                    add_step < n_layers
                                    and plan.layers[add_step].kind == "expand"
                                    and plan.layers[add_step].inputs == (r_step + plan.input_count,)
                                    and _elidable(add_step)
                                ):
                                    extra_elided.append(add_step)
                                    add_step += 1
                                if add_step + 2 < n_layers:
                                    l_add = plan.layers[add_step]
                                    l_sm_c = plan.layers[add_step + 1]
                                    l_mm2_c = plan.layers[add_step + 2]
                                    mask_v = extra_elided[-1] + plan.input_count
                                    aff_v = idx + 2 + plan.input_count
                                    if (
                                        l_add.kind == "add"
                                        and set(l_add.inputs) == {aff_v, mask_v}
                                        and _elidable(add_step)
                                        and l_sm_c.kind == "softmax"
                                        and l_sm_c.options == (2,)
                                        and l_sm_c.inputs == (add_step + plan.input_count,)
                                        and _elidable(add_step + 1)
                                        and l_mm2_c.kind == "matmul"
                                        and l_mm2_c.dtype == "float32"
                                        and l_mm2_c.inputs[0] == add_step + 1 + plan.input_count
                                        and max(d_a, l_mm2_c.output_shape[-1]) <= 128
                                        and plan._is_causal_mask_constant(plan.layers[c_step].options[0], lq_a, lk_a)
                                    ):
                                        if _probe_flash_sdpa(bh_a, lq_a, lk_a, d_a, l_mm2_c.output_shape[-1], True, sm_scale):
                                            elided_c = (idx, idx + 1, idx + 2, *extra_elided, add_step, add_step + 1)
                                            fused_chains[idx] = (
                                                "flash_sdpa",
                                                add_step + 2,
                                                elided_c,
                                                (l_mm1.inputs[0], lyr.inputs[0], l_mm2_c.inputs[1], bh_a, lq_a, lk_a, d_a, l_mm2_c.output_shape[-1], True, sm_scale),
                                            )
                                            idx = add_step + 3
                                            continue

                # 2. Linear + Bias (+ Act) (+ Residual) / Linear + Bias + Residual (+ Act)
                if (
                    lyr.kind == "linear"
                    and lyr.dtype == "float32"
                    and plan._value_dtype(lyr.inputs[0]) == "float32"
                    and plan.root._named[lyr.weight][1]._dtype_desc.name == "float32"
                    and _elidable(idx)
                    and idx + 1 < n_layers
                ):
                    nxt = plan.layers[idx + 1]
                    m_rows = math.prod(lyr.input_shape[:-1])
                    k_dim = lyr.input_shape[-1]
                    n_cols = lyr.output_shape[-1]
                    can_lin_gemm = k_dim >= 16 or m_rows < 16
                    if can_lin_gemm:
                        # Linear -> Act [-> Residual]
                        if nxt.kind in ("relu", "silu", "gelu") and nxt.inputs == (lin_val,):
                            act_code = {"relu": 1, "silu": 2, "gelu": 3}[nxt.kind]
                            act_val = idx + 1 + plan.input_count
                            if (
                                not is_training
                                and idx + 2 < n_layers
                                and _elidable(idx + 1)
                                and plan.layers[idx + 2].kind == "add"
                                and act_val in plan.layers[idx + 2].inputs
                                and plan.layers[idx + 2].inputs[0] != plan.layers[idx + 2].inputs[1]
                            ):
                                add_lyr = plan.layers[idx + 2]
                                res_val = add_lyr.inputs[1] if add_lyr.inputs[0] == act_val else add_lyr.inputs[0]
                                probe = build_static_tiled_gemm_op(
                                    dummy_b, dummy_b, dummy_b, dummy_b,
                                    batch=1, m_rows=m_rows, n_cols=n_cols, k_dim=k_dim,
                                    trans_a=False, trans_b=True, has_bias=(lyr.bias is not None),
                                    act_code=act_code, residual_buf=dummy_b, residual_mode=2, program_source=prog_src,
                                )
                                if probe is not None:
                                    fused_chains[idx] = ("linear_epilogue", idx + 2, (idx, idx + 1), (act_code, res_val, 2))
                                    idx += 3
                                    continue
                            if not is_training or act_code == 1:
                                probe = build_static_tiled_gemm_op(
                                    dummy_b, dummy_b, dummy_b, dummy_b,
                                    batch=1, m_rows=m_rows, n_cols=n_cols, k_dim=k_dim,
                                    trans_a=False, trans_b=True, has_bias=(lyr.bias is not None),
                                    act_code=act_code, program_source=prog_src,
                                )
                                if probe is not None:
                                    fused_chains[idx] = ("linear_epilogue", idx + 1, (idx,), (act_code, None, 0))
                                    idx += 2
                                    continue
                        # Linear -> Residual [-> Act]
                        if nxt.kind == "add" and lin_val in nxt.inputs and nxt.inputs[0] != nxt.inputs[1]:
                            res_val = nxt.inputs[1] if nxt.inputs[0] == lin_val else nxt.inputs[0]
                            add_val = idx + 1 + plan.input_count
                            if (
                                not is_training
                                and idx + 2 < n_layers
                                and _elidable(idx + 1)
                                and plan.layers[idx + 2].kind in ("relu", "silu", "gelu")
                                and plan.layers[idx + 2].inputs == (add_val,)
                            ):
                                act_code = {"relu": 1, "silu": 2, "gelu": 3}[plan.layers[idx + 2].kind]
                                probe = build_static_tiled_gemm_op(
                                    dummy_b, dummy_b, dummy_b, dummy_b,
                                    batch=1, m_rows=m_rows, n_cols=n_cols, k_dim=k_dim,
                                    trans_a=False, trans_b=True, has_bias=(lyr.bias is not None),
                                    act_code=act_code, residual_buf=dummy_b, residual_mode=1, program_source=prog_src,
                                )
                                if probe is not None:
                                    fused_chains[idx] = ("linear_epilogue", idx + 2, (idx, idx + 1), (act_code, res_val, 1))
                                    idx += 3
                                    continue
                            probe = build_static_tiled_gemm_op(
                                dummy_b, dummy_b, dummy_b, dummy_b,
                                batch=1, m_rows=m_rows, n_cols=n_cols, k_dim=k_dim,
                                trans_a=False, trans_b=True, has_bias=(lyr.bias is not None),
                                act_code=0, residual_buf=dummy_b, residual_mode=2, program_source=prog_src,
                            )
                            if probe is not None:
                                fused_chains[idx] = ("linear_epilogue", idx + 1, (idx,), (0, res_val, 2))
                                idx += 2
                                continue

                # 2b. Conv2d + Bias (+ Act) (+ Residual) / Conv2d + Bias + Residual (+ Act)
                if (
                    lyr.kind == "conv2d"
                    and lyr.dtype == "float32"
                    and _elidable(idx)
                    and idx + 1 < n_layers
                ):
                    nxt = plan.layers[idx + 1]
                    w_shp = plan.definition.parameters[lyr.weight].shape
                    if nxt.kind in ("relu", "silu", "gelu") and nxt.inputs == (lin_val,):
                        act_code = {"relu": 1, "silu": 2, "gelu": 3}[nxt.kind]
                        act_val = idx + 1 + plan.input_count
                        if (
                            not is_training
                            and idx + 2 < n_layers
                            and _elidable(idx + 1)
                            and plan.layers[idx + 2].kind == "add"
                            and act_val in plan.layers[idx + 2].inputs
                            and plan.layers[idx + 2].inputs[0] != plan.layers[idx + 2].inputs[1]
                        ):
                            add_lyr = plan.layers[idx + 2]
                            res_val = add_lyr.inputs[1] if add_lyr.inputs[0] == act_val else add_lyr.inputs[0]
                            probe = build_static_conv_fwd_op(
                                dummy_b, dummy_b, dummy_b, dummy_b,
                                in_shape=lyr.input_shape, weight_shape=w_shp, out_shape=lyr.output_shape,
                                options=lyr.options, has_bias=(lyr.bias is not None),
                                act_code=act_code, residual_buf=dummy_b, residual_mode=2, program_source=prog_src,
                            )
                            if probe is not None:
                                fused_chains[idx] = ("conv_epilogue", idx + 2, (idx, idx + 1), (act_code, res_val, 2))
                                idx += 3
                                continue
                        if not is_training or act_code == 1:
                            probe = build_static_conv_fwd_op(
                                dummy_b, dummy_b, dummy_b, dummy_b,
                                in_shape=lyr.input_shape, weight_shape=w_shp, out_shape=lyr.output_shape,
                                options=lyr.options, has_bias=(lyr.bias is not None),
                                act_code=act_code, program_source=prog_src,
                            )
                            if probe is not None:
                                fused_chains[idx] = ("conv_epilogue", idx + 1, (idx,), (act_code, None, 0))
                                idx += 2
                                continue
                    if nxt.kind == "add" and lin_val in nxt.inputs and nxt.inputs[0] != nxt.inputs[1]:
                        res_val = nxt.inputs[1] if nxt.inputs[0] == lin_val else nxt.inputs[0]
                        add_val = idx + 1 + plan.input_count
                        if (
                            not is_training
                            and idx + 2 < n_layers
                            and _elidable(idx + 1)
                            and plan.layers[idx + 2].kind in ("relu", "silu", "gelu")
                            and plan.layers[idx + 2].inputs == (add_val,)
                        ):
                            act_code = {"relu": 1, "silu": 2, "gelu": 3}[plan.layers[idx + 2].kind]
                            probe = build_static_conv_fwd_op(
                                dummy_b, dummy_b, dummy_b, dummy_b,
                                in_shape=lyr.input_shape, weight_shape=w_shp, out_shape=lyr.output_shape,
                                options=lyr.options, has_bias=(lyr.bias is not None),
                                act_code=act_code, residual_buf=dummy_b, residual_mode=1, program_source=prog_src,
                            )
                            if probe is not None:
                                fused_chains[idx] = ("conv_epilogue", idx + 2, (idx, idx + 1), (act_code, res_val, 1))
                                idx += 3
                                continue
                        probe = build_static_conv_fwd_op(
                            dummy_b, dummy_b, dummy_b, dummy_b,
                            in_shape=lyr.input_shape, weight_shape=w_shp, out_shape=lyr.output_shape,
                            options=lyr.options, has_bias=(lyr.bias is not None),
                            act_code=0, residual_buf=dummy_b, residual_mode=2, program_source=prog_src,
                        )
                        if probe is not None:
                            fused_chains[idx] = ("conv_epilogue", idx + 1, (idx,), (0, res_val, 2))
                            idx += 2
                            continue

                # 3. SwiGLU: silu(gate) -> multiply(silu_out, val)
                if (
                    lyr.kind == "silu"
                    and lyr.dtype == "float32"
                    and _elidable(idx)
                    and idx + 1 < n_layers
                    and plan.layers[idx + 1].kind == "multiply"
                    and lin_val in plan.layers[idx + 1].inputs
                    and plan.layers[idx + 1].inputs[0] != plan.layers[idx + 1].inputs[1]
                ):
                    mul_lyr = plan.layers[idx + 1]
                    up_val = mul_lyr.inputs[1] if mul_lyr.inputs[0] == lin_val else mul_lyr.inputs[0]
                    numel_sw = math.prod(mul_lyr.output_shape)
                    probe = build_static_swiglu_op(dummy_b, dummy_b, dummy_b, numel=numel_sw, program_source=prog_src)
                    bwd_ok = (
                        not is_training
                        or (
                            build_static_swiglu_bwd_op(
                                dummy_b, dummy_b, dummy_b, dummy_b, dummy_b, numel=numel_sw, program_source=prog_src
                            )
                            is not None
                        )
                    )
                    if probe is not None and bwd_ok:
                        fused_chains[idx] = ("swiglu", idx + 1, (idx,), (lyr.inputs[0], up_val, numel_sw))
                        idx += 2
                        continue

                idx += 1

            fused_elided_vals: set[int] = set()
            fused_final_to_start: dict[int, int] = {}
            fused_skip_steps: set[int] = set()
            for start_step, (fkind, final_step, elided_steps, fpayload) in fused_chains.items():
                fused_final_to_start[final_step] = start_step
                if is_training:
                    self.fused_backward[final_step] = (fkind, start_step, elided_steps, fpayload)
                for estep in elided_steps:
                    fused_elided_vals.add(estep + plan.input_count)
                    if estep != start_step:
                        fused_skip_steps.add(estep)
                fused_skip_steps.add(final_step)

            arena_views = []
            standalone_outputs = {}
            lse_prototypes: dict[int, compute.Buffer] = {}

            result_val_ids = set(plan.result_specs)
            if not result_val_ids and plan.layers:
                result_val_ids.add(len(plan.layers) - 1 + plan.input_count)

            self.saved_for_backward = frozenset(plan._compute_saved_for_backward_ids(fused_chains) if is_training else ())
            retained_val_ids = result_val_ids | self.saved_for_backward

            last_read_step: dict[int, int] = {}
            for step_idx, lyr in enumerate(plan.layers):
                if step_idx in fused_skip_steps:
                    eff_step = fused_final_to_start.get(step_idx)
                    if eff_step is not None:
                        for src_idx in lyr.inputs:
                            if src_idx not in fused_elided_vals:
                                last_read_step[src_idx] = max(last_read_step.get(src_idx, eff_step), eff_step)
                    continue
                for src_idx in lyr.inputs:
                    if src_idx not in fused_elided_vals:
                        last_read_step[src_idx] = max(last_read_step.get(src_idx, step_idx), step_idx)
            for start_step, (fkind, _, _, fpayload) in fused_chains.items():
                if fkind == "flash_sdpa":
                    for src_idx in fpayload[:3]:
                        last_read_step[src_idx] = max(last_read_step.get(src_idx, start_step), start_step)

            transient_specs: list[ArenaSlotSpec] = []
            transient_layouts: dict[int, tuple[tuple[int, ...], object]] = {}
            non_retained: list[int] = []
            for layer_idx, layer in enumerate(plan.layers):
                val_id = layer_idx + plan.input_count
                if val_id in fused_elided_vals:
                    non_retained.append(layer_idx)
                    continue
                if val_id in retained_val_ids:
                    continue
                non_retained.append(layer_idx)
                dt = resolve_dtype(layer.dtype)
                count = max(1, math.prod(layer.output_shape))
                if dt.name in ARRAY_KINDS:
                    carrier = dt.carrier_np_dtype
                    buf_shape = (count,)
                    nbytes = count * int(carrier.itemsize)
                else:
                    carrier = "uint32"
                    nbytes = max(4, ((dt.storage_bytes(math.prod(layer.output_shape)) + 3) // 4) * 4)
                    buf_shape = (nbytes // 4,)
                first_step = fused_final_to_start.get(layer_idx, layer_idx)
                last_step = max(first_step, last_read_step.get(val_id, first_step))
                transient_specs.append(ArenaSlotSpec(val_id, nbytes, first_step, last_step))
                transient_layouts[val_id] = (buf_shape, carrier)

            self.non_retained_layer_indices = frozenset(non_retained)
            if transient_specs:
                self.arena_plan = LivenessArenaPlanner().plan(transient_specs)
                arena = TransientArena(self.arena_plan, device="gpu")

            outputs_list = []
            for layer_idx, layer in enumerate(plan.layers):
                val_id = layer_idx + plan.input_count
                if val_id in fused_elided_vals:
                    dummy = _empty((1,), "gpu", layer.dtype)
                    prototypes.append(dummy)
                    outputs_list.append(dummy)
                elif val_id in transient_layouts and arena is not None:
                    buf_shape, carrier = transient_layouts[val_id]
                    view = arena.slice_buffer(val_id, buf_shape, carrier)
                    prototypes.append(view)
                    arena_views.append(view)
                    outputs_list.append(view)
                elif (
                    run is not None
                    and val_id < len(run.values)
                    and run.values[val_id].nbytes >= max(4, resolve_dtype(layer.dtype).storage_bytes(math.prod(layer.output_shape)))
                ):
                    buf = prototype(run.values[val_id], readonly=False)
                    standalone_outputs[val_id] = buf
                    outputs_list.append(buf)
                else:
                    buf = _empty(layer.output_shape, "gpu", layer.dtype)
                    prototypes.append(buf)
                    standalone_outputs[val_id] = buf
                    outputs_list.append(buf)
            outputs = tuple(outputs_list)

            sim_run = SimpleNamespace(
                values=(*values, *outputs),
                state=state,
                buffer_state=buf_state,
                inline_constants=const_state,
                random_keys={index: (0, 0, 0, 0) for index, _ in plan.random_layers},
            )
            operations_list = []
            layer_to_op_idx: dict[int, int] = {}
            op_to_layer_idx: dict[int, int] = {}
            for index in range(len(plan.operations)):
                if index in fused_skip_steps:
                    continue
                layer = plan.layers[index]
                out_buf = sim_run.values[index + plan.input_count]
                cur_op_pos = len(operations_list)

                if index in fused_chains:
                    fkind, final_step, _, fpayload = fused_chains[index]
                    target_out_buf = sim_run.values[final_step + plan.input_count]
                    if fkind == "flash_sdpa":
                        q_id, k_id, v_id, bh_a, lq_a, lk_a, d_a, dv_a, is_c, sm_sc = fpayload
                        extra_flash_kw = {}
                        if is_training:
                            lse_shp = (max(1, bh_a * lq_a),)
                            lse_proto = _empty(lse_shp, "gpu", "float32")
                            prototypes.append(lse_proto)
                            lse_prototypes[index] = lse_proto
                            self.flash_lse_shapes[index] = lse_shp
                            extra_flash_kw["lse_buf"] = lse_proto
                        built = build_static_flash_attn_fwd_op(
                            sim_run.values[q_id],
                            sim_run.values[k_id],
                            sim_run.values[v_id],
                            target_out_buf,
                            bh=bh_a, lq=lq_a, lk=lk_a, d_dim=d_a, dv_dim=dv_a,
                            is_causal=is_c, sm_scale=sm_sc, program_source=prog_src,
                            **extra_flash_kw,
                        )
                        built = plan._require_static_gpu_dispatch(index, f"fused {fkind} forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue
                    if fkind == "linear_epilogue":
                        act_code, res_val, res_mode = fpayload
                        x_b = sim_run.values[layer.inputs[0]]
                        w_b = state[layer.weight]
                        b_b = w_b if layer.bias is None else state[layer.bias]
                        res_b = None if res_val is None else sim_run.values[res_val]
                        built = build_static_tiled_gemm_op(
                            x_b, w_b, b_b, target_out_buf,
                            batch=1,
                            m_rows=math.prod(layer.input_shape[:-1]),
                            n_cols=layer.output_shape[-1],
                            k_dim=layer.input_shape[-1],
                            trans_a=False, trans_b=True,
                            has_bias=(layer.bias is not None),
                            act_code=act_code,
                            residual_buf=res_b,
                            residual_mode=res_mode,
                            program_source=prog_src,
                        )
                        built = plan._require_static_gpu_dispatch(index, f"fused {fkind} forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue
                    if fkind == "conv_epilogue":
                        act_code, res_val, res_mode = fpayload
                        x_b = sim_run.values[layer.inputs[0]]
                        w_b = state[layer.weight]
                        b_b = w_b if layer.bias is None else state[layer.bias]
                        res_b = None if res_val is None else sim_run.values[res_val]
                        w_shp = plan.definition.parameters[layer.weight].shape
                        built = build_static_conv_fwd_op(
                            x_b, w_b, b_b, target_out_buf,
                            in_shape=layer.input_shape,
                            weight_shape=w_shp,
                            out_shape=layer.output_shape,
                            options=layer.options,
                            has_bias=(layer.bias is not None),
                            act_code=act_code,
                            residual_buf=res_b,
                            residual_mode=res_mode,
                            program_source=prog_src,
                        )
                        built = plan._require_static_gpu_dispatch(index, f"fused {fkind} forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue
                    if fkind == "swiglu":
                        gate_id, up_id, numel_sw = fpayload
                        built = build_static_swiglu_op(
                            sim_run.values[gate_id],
                            sim_run.values[up_id],
                            target_out_buf,
                            numel=numel_sw,
                            program_source=prog_src,
                        )
                        built = plan._require_static_gpu_dispatch(index, f"fused {fkind} forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue

                if prog_src is not None:
                    kernel, arguments = plan._forward_operation(sim_run, index)
                    layer_to_op_idx[index] = cur_op_pos
                    op_to_layer_idx[cur_op_pos] = index
                    operations_list.append((kernel, tuple(arguments)))
                    continue

                if layer.kind == "linear":
                    x_b = sim_run.values[layer.inputs[0]]
                    w_b = state[layer.weight]
                    b_b = w_b if layer.bias is None else state[layer.bias]
                    dt_a = plan._value_dtype(layer.inputs[0])
                    dt_b = plan.root._named[layer.weight][1]._dtype_desc.name
                    m_r = math.prod(layer.input_shape[:-1])
                    k_d = layer.input_shape[-1]
                    if k_d >= 16 or m_r < 16 or dt_a != "float32" or dt_b != "float32" or layer.dtype != "float32":
                        built = build_static_tiled_gemm_op(
                            x_b,
                            w_b,
                            b_b,
                            out_buf,
                            batch=1,
                            m_rows=m_r,
                            n_cols=layer.output_shape[-1],
                            k_dim=k_d,
                            trans_a=False,
                            trans_b=True,
                            has_bias=(layer.bias is not None),
                            act_code=0,
                            dt_a=dt_a,
                            dt_b=dt_b,
                            dt_c=layer.dtype,
                            program_source=prog_src,
                        )
                        built = plan._require_static_gpu_dispatch(index, "native forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue
                if layer.kind == "matmul":
                    a_b = sim_run.values[layer.inputs[0]]
                    b_b = sim_run.values[layer.inputs[1]]
                    B_batch, M_rows, K_dim = layer.input_shape
                    N_cols = layer.output_shape[-1]
                    sa, sb = layer.options
                    dt_a = plan._value_dtype(layer.inputs[0])
                    dt_b = plan._value_dtype(layer.inputs[1])
                    if K_dim >= 16 or M_rows < 16 or dt_a != "float32" or dt_b != "float32" or layer.dtype != "float32":
                        built = build_static_tiled_gemm_op(
                            a_b,
                            b_b,
                            a_b,
                            out_buf,
                            batch=B_batch,
                            m_rows=M_rows,
                            n_cols=N_cols,
                            k_dim=K_dim,
                            trans_a=False,
                            trans_b=False,
                            has_bias=False,
                            stride_a_b=sa,
                            stride_b_b=sb,
                            dt_a=dt_a,
                            dt_b=dt_b,
                            dt_c=layer.dtype,
                            program_source=prog_src,
                        )
                        built = plan._require_static_gpu_dispatch(index, "native forward", built)
                        layer_to_op_idx[index] = cur_op_pos
                        op_to_layer_idx[cur_op_pos] = index
                        operations_list.append(built)
                        continue
                if layer.kind in ("conv2d", "conv3d") and layer.dtype == "float32":
                    x_b = sim_run.values[layer.inputs[0]]
                    w_b = state[layer.weight]
                    b_b = w_b if layer.bias is None else state[layer.bias]
                    w_shp = plan.definition.parameters[layer.weight].shape
                    built = build_static_conv_fwd_op(
                        x_b,
                        w_b,
                        b_b,
                        out_buf,
                        in_shape=layer.input_shape,
                        weight_shape=w_shp,
                        out_shape=layer.output_shape,
                        options=layer.options,
                        has_bias=(layer.bias is not None),
                        act_code=0,
                        program_source=prog_src,
                    )
                    built = plan._require_static_gpu_dispatch(index, "native forward", built)
                    layer_to_op_idx[index] = cur_op_pos
                    op_to_layer_idx[cur_op_pos] = index
                    operations_list.append(built)
                    continue
                if layer.kind in ("softmax", "log_softmax") and layer.dtype == "float32":
                    rows_sm, cols_sm, stride = _softmax_geometry(layer)
                    built = build_static_softmax_fwd_op(
                        sim_run.values[layer.inputs[0]],
                        out_buf,
                        rows=rows_sm,
                        cols=cols_sm,
                        log_mode=(layer.kind == "log_softmax"),
                        program_source=prog_src,
                        inner=stride,
                    )
                    built = plan._require_static_gpu_dispatch(index, "native forward", built)
                    layer_to_op_idx[index] = cur_op_pos
                    op_to_layer_idx[cur_op_pos] = index
                    operations_list.append(built)
                    continue
                if layer.kind == "rms_norm":
                    norm_sz, eps_v = layer.options
                    rows_n = max(1, math.prod(layer.input_shape) // norm_sz)
                    built = build_static_rms_norm_fwd_op(
                        sim_run.values[layer.inputs[0]],
                        state[layer.weight],
                        out_buf,
                        rows=rows_n,
                        norm_size=norm_sz,
                        eps=eps_v,
                        program_source=prog_src,
                    )
                    built = plan._require_static_gpu_dispatch(index, "native forward", built)
                    layer_to_op_idx[index] = cur_op_pos
                    op_to_layer_idx[cur_op_pos] = index
                    operations_list.append(built)
                    continue
                if layer.kind == "layer_norm":
                    norm_sz, eps_v = layer.options
                    rows_n = max(1, math.prod(layer.input_shape) // norm_sz)
                    w_b = state[layer.weight]
                    b_b = w_b if layer.bias is None else state[layer.bias]
                    built = build_static_layer_norm_fwd_op(
                        sim_run.values[layer.inputs[0]],
                        w_b,
                        b_b,
                        out_buf,
                        rows=rows_n,
                        norm_size=norm_sz,
                        has_bias=(layer.bias is not None),
                        eps=eps_v,
                        program_source=prog_src,
                    )
                    built = plan._require_static_gpu_dispatch(index, "native forward", built)
                    layer_to_op_idx[index] = cur_op_pos
                    op_to_layer_idx[cur_op_pos] = index
                    operations_list.append(built)
                    continue
                layer_to_op_idx[index] = cur_op_pos
                op_to_layer_idx[cur_op_pos] = index
                fwd_prog, fwd_params = plan._forward_operation(sim_run, index)
                operations_list.append((fwd_prog, tuple(fwd_params)))
            operations = tuple(operations_list)
            self._accelerated_kernels = tuple(
                dict.fromkeys(kern for kern, _ in operations if getattr(kern, "_slang_source", None) is not None)
            )
            used = {id(value) for _, params in operations for value in params if isinstance(value, compute.Buffer)}
            standalone_slots = (
                *values,
                *standalone_outputs.values(),
                *lse_prototypes.values(),
                *state,
                *buf_state,
                *const_state,
            )
            private_list = [value for value in standalone_slots if id(value) in used]
            if arena is not None and any(id(v) in used for v in arena_views):
                private_list.append(arena._backing)
            if not is_training:
                work_outputs = {
                    f"y{index}": sim_run.values[index]
                    for index in (plan.result_specs or standalone_outputs)
                    if index in standalone_outputs or index < plan.input_count
                }
            else:
                work_outputs = {
                    f"y{index}": sim_run.values[index]
                    for index in sorted(retained_val_ids)
                    if index in standalone_outputs or (index < plan.input_count and index in plan.result_specs)
                }
                for s_idx, lse_proto in lse_prototypes.items():
                    if id(lse_proto) in used:
                        work_outputs[f"lse{s_idx}"] = lse_proto
            self.work = compute._prepare_work(
                operations,
                private_buffers=tuple(private_list),
                inputs={
                    **{f'x{index}': value for index, value in enumerate(values) if id(value) in used},
                    **{f'p{index}': state[index] for index in self.parameters if id(state[index]) in used},
                    **{f'b{index}': buf_state[index] for index in self.buffers if id(buf_state[index]) in used},
                    **{f'c{index}': const_state[index] for index in self.inline_constants if id(const_state[index]) in used},
                },
                outputs=work_outputs,
                argument_ports={
                    layer_to_op_idx[index]: f'rng{index}'
                    for index, _ in plan.random_layers
                    if index in layer_to_op_idx
                },
                logical_slots={value._generation: ('value', index) for index, value in enumerate(standalone_slots)},
            )
            ports = {entry[0]: index for index, entry in enumerate(self.work._ports)}
            self._input_ports = tuple((index, ports[f"x{index}"])
                                      for index, value in enumerate(values) if id(value) in used)
            self._parameter_ports = tuple((index, ports[f"p{index}"])
                                          for index in self.parameters if id(state[index]) in used)
            self._buffer_ports = tuple((index, ports[f"b{index}"])
                                       for index in self.buffers if id(buf_state[index]) in used)
            self._constant_bindings = tuple((ports[f"c{index}"], const_state[index]._native)
                                            for index in self.inline_constants if id(const_state[index]) in used)
            self._cached_state = None
            self._cached_buf_state = None
            self.outputs = {
                int(name[1:]): (ports[name], slot, offset)
                for name, slot, offset, _, is_input in self.work._ports
                if not is_input and name.startswith("y")
            }
            self.lse_outputs = {
                int(name[3:]): ports[name]
                for name, _, _, _, is_input in self.work._ports
                if not is_input and name.startswith("lse")
            }
            uniforms = []
            for op_index, (slot, template) in self.work._argument_templates.items():
                artifact = plan._gpu_forward_executables[operations[op_index][0], False].artifact
                fields = artifact.argument_layout["parameters"][1:5]
                if len(fields) != 4 or any(field["kind"] != "int32" for field in fields):
                    raise ValueError("Neural random kernels require four int32 seed and counter words")
                offsets = tuple(int(field["offset"]) for field in fields)
                uniforms.append((op_to_layer_idx[op_index], slot, template, offsets))
            self.uniforms = tuple(uniforms)
            self._uniform_layout = tuple((slot, template, offsets) for _, slot, template, offsets in uniforms)
            self.storage = native._ComputeStorageGroup(tuple(slot[3] for slot in self.work._native.slots if slot[3] is not None))
        except BaseException:
            self.close()
            raise
        finally:
            p.retire(prototypes, flush=False)
            if arena is not None:
                arena.close(flush=False)

    @staticmethod
    def input_layout(inputs):
        return GpuForward.storage_layout(value._data for value in inputs)

    @staticmethod
    def storage_layout(values):
        return tuple((value._native.element_count, value._native.lanes, value._byte_offset) for value in values)

    def close(self):
        self._native_inference = None
        self._cached_state = self._cached_buf_state = None
        if self.work is not None:
            self.work.close()
            self.work = None

    def _resident_bindings(self, state, buffer_state):
        return (
            *((port, state[index]._native) for index, port in self._parameter_ports),
            *((port, buffer_state[index]._native) for index, port in self._buffer_ports),
            *self._constant_bindings,
        )

    def _execute(self, bindings, keys):
        compute._collect_launch_retirements()
        instance, updates = None, []
        try:
            instance = self.work._native.instantiate_indexed(bindings)
            if instance is None:
                raise MemoryError('native neural forward storage cannot be admitted')
            for index, slot, template, offsets in self.uniforms:
                arguments = bytearray(template)
                for offset, value in zip(offsets, keys[index], strict=True):
                    struct.pack_into("<i", arguments, offset, value)
                updates.append((instance.buffer(slot), bytes(arguments), 0))
            compute._execute_work_instance(instance, self.work._host, updates, wait=False)
            return instance
        finally:
            bindings.clear()
            updates.clear()
            instance = None

    def forward_run(self, run):
        run._fused_backward = self.fused_backward
        bindings = list(self._resident_bindings(run.state, self.plan.root._buffer_state))
        bindings.extend((port, run.values[index]._native) for index, port in self._input_ports)
        bindings.extend((port, run.values[index]._native) for index, (port, _, _) in self.outputs.items())
        if self.lse_outputs:
            lse_map = run._flash_lse
            if lse_map is None:
                lse_map = run._flash_lse = {}
            for s_idx, port in self.lse_outputs.items():
                if s_idx not in lse_map:
                    lse_map[s_idx] = _empty(self.flash_lse_shapes[s_idx], "gpu", "float32")
                bindings.append((port, lse_map[s_idx]._native))
        instance = None
        try:
            instance = self._execute(bindings, run.random_keys)
            while run.cursor.current() is not None:
                run.cursor.complete()
        finally:
            bindings.clear()
            del instance

    def _invoke_inference(self, inputs, state):
        from infernux._compute_work import _execute_work_batch

        buffer_state = self.plan.root._buffer_state
        if self._native_inference is not None and state is self._cached_state and buffer_state is self._cached_buf_state:
            inference = self._native_inference
        else:
            inference = native._NeuralForwardPlan(self.work._native, self._input_ports,
                                                  self._resident_bindings(state, buffer_state), self._uniform_layout)
            if state is self.plan.root._state:
                self._native_inference = inference
                self._cached_state = state
                self._cached_buf_state = buffer_state
        compute._collect_launch_retirements()
        buffers = tuple(value._data._native for value in inputs)
        if not self.uniforms:
            return _execute_work_batch(self.work._host, lambda: inference.prepare_invocation(buffers), wait=False)

        from ._random import _current_random_state

        instance = inference.bind(buffers)
        random_layers = self.plan.random_layers
        reserved = _current_random_state().reserve_many(tuple(count for _, count in random_layers))
        keys = dict(zip((index for index, _ in random_layers), reserved, strict=True))
        selected = tuple(keys[index] for index, _, _, _ in self.uniforms)
        return _execute_work_batch(self.work._host, lambda: (inference.prepare(instance, selected), instance), wait=False)

    def forward(self, inputs, *, state):
        from infernux._compiler.kernel_contract import ARRAY_KINDS
        from ._plan import _map_result
        from .dtypes import resolve_dtype

        instance = None
        try:
            instance = self._invoke_inference(inputs, state)
            def tensor(index):
                _, slot, offset = self.outputs[index]
                result = self.plan.result_specs[index]
                dt = resolve_dtype(result.dtype)
                numel = math.prod(result.shape)
                if dt.name in ARRAY_KINDS:
                    buf_shape = (max(1, numel),)
                else:
                    buf_shape = (max(1, ((max(4, dt.storage_bytes(numel)) + 3) // 4)),)
                storage = compute.Buffer._from_native(
                    instance.buffer(slot).freeze(), shape=buf_shape, byte_offset=offset
                )
                return Tensor._from_buffer(
                    storage,
                    result.shape,
                    value_plan=self.plan,
                    value_index=index,
                    _adopt_readonly=True,
                    dtype_desc=dt,
                )
            return _map_result(self.plan.result, tensor)
        finally:
            instance = None
