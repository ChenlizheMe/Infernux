"""Finite typed recipes lowered through existing CPU ranges or GPU kernels."""
from contextlib import contextmanager
import math

import infernux as inx
from infernux._work import (prepare as _prepare_work, _deferred_prepares, _prepare_gpu, _prepare_gpu_family,
    program_family, inner_range, domain_parameter, accesses, inner_domain, gpu_arguments, retire)

_K, _M, _B, _COUNT, _INV_N = 1, 1, 1, 1, 1.0
_WIDTH, _STRIDE = 1, 1
_BATCH, _FROM_PROBS = 1, 0
_SAMPLES, _IGNORE_INDEX, _MEAN = 1, -100, 1
_LABEL_WORDS, _IGNORE_HIGH = 1, 0
_MOMENT_POWER = 1
_BINARY_OP, _SIDE = 0, 0
_ALPHA, _MINIMUM, _MAXIMUM = 1.0, 0.0, 0.0
_HAS_MINIMUM, _HAS_MAXIMUM = 0, 0
_SCALE, _OFFSET = 1.0, 0
_SHIFT = 0.0
_LEFT, _RIGHT, _PART = 1, 1, 1
_CI, _CO, _CIG, _COG = 1, 1, 1, 1
_IH, _IW, _OH, _OW, _KH, _KW = 1, 1, 1, 1, 1, 1
_SH, _SW, _DH, _DW, _H_SHIFT, _W_SHIFT = 1, 1, 1, 1, 1, 1
_PAD_TOP, _PAD_LEFT = 0, 0
_TOP, _FACTOR = 0, 1
_AXIS_A, _AXIS_B, _BETWEEN, _TAIL = 1, 1, 1, 1
_STEP, _START, _NUMERATOR, _DENOMINATOR, _BIAS = 1, 0, 1, 1, 0
_INV_DENOMINATOR = 1.0
_INTERPOLATE = 1
_PAD = 0
_HAS_BIAS = 1
_X_SCALE, _Y_SCALE, _X_SHIFT, _Y_SHIFT, _X_LIMIT, _Y_LIMIT = 1.0, 1.0, 0.0, 0.0, 1.0, 1.0
_TILE_SIZE, _NUM_TILES = 64, 1
_N_COLS, _SA, _SB = 1, 1, 1
_ID, _OD, _KD, _SD, _DD, _PAD_FRONT, _D_SHIFT = 1, 1, 1, 1, 1, 0, 1
_NUM_EMB, _DIM, _TOKENS, _PAD_IDX = 1, 1, 1, -1
_KEEP, _INV_KEEP = 0.5, 2.0
_APPROX_TANH = 0
_EPS = 1e-5


def linear(x, weight, bias, y):
    i = inx.compute.index(y)
    total = 0.0
    for k in range(_K):
        total += x[(i // _M) * _K + k] * weight[(i % _M) * _K + k]
    y[i] = total + (bias[i % _M] if _HAS_BIAS else 0.0)


def pull_dx(weight, dy, dx):
    j = inx.compute.index(dx)
    total = 0.0
    for m in range(_M):
        total += weight[m * _K + j % _K] * dy[(j // _K) * _M + m]
    dx[j] = total


def pull_dw(x, dy, dw):
    j = inx.compute.index(dw)
    total = 0.0
    for b in range(_B):
        total += x[b * _K + j % _K] * dy[b * _M + j // _K]
    dw[j] = total


def pull_db(dy, db):
    j = inx.compute.index(db)
    total = 0.0
    for b in range(_B):
        total += dy[b * _M + j]
    db[j] = total


def matmul(a, b, y):
    i = inx.compute.index(y)
    total = 0.0
    for k in range(_K):
        total += (a[(i // (_M * _N_COLS)) * _SA + (i // _N_COLS) % _M * _K + k]
                  * b[(i // (_M * _N_COLS)) * _SB + k * _N_COLS + i % _N_COLS])
    y[i] = total


def matmul_da(b, dy, da):
    i = inx.compute.index(da)
    total = 0.0
    for col in range(_N_COLS):
        total += (dy[(i // _K) * _N_COLS + col]
                  * b[(i // (_M * _K)) * _SB + (i % _K) * _N_COLS + col])
    da[i] = total


def matmul_db(a, dy, db):
    i = inx.compute.index(db)
    total = 0.0
    for row in range(_M):
        total += (a[(i // (_K * _N_COLS)) * _SA + row * _K + (i // _N_COLS) % _K]
                  * dy[(i // (_K * _N_COLS)) * (_M * _N_COLS) + row * _N_COLS + i % _N_COLS])
    db[i] = total


def dropout_mask(uniform, output):
    i = inx.compute.index(output)
    output[i] = _INV_KEEP if uniform[i] < _KEEP else 0.0


def embedding_fwd(indices, weight, output):
    i = inx.compute.index(output)
    tok = i // _DIM
    d = i % _DIM
    idx = float(indices[tok])
    valid = idx >= 0.0 and idx < float(_NUM_EMB) and idx != float(_PAD_IDX)
    # The bounded work-item compiler proves this clipped address before launch.
    row = int(min(float(_NUM_EMB - 1), max(0.0, idx if idx == idx else 0.0)))
    output[i] = weight[row * _DIM + d] if valid and float(row) == idx else 0.0


def embedding_dw(indices, dy, dw):
    i = inx.compute.index(dw)
    row = i // _DIM
    d = i % _DIM
    total = 0.0
    for t in range(_TOKENS):
        total += dy[t * _DIM + d] if (indices[t] == row and row != _PAD_IDX) else 0.0
    dw[i] = total


def max_pool2d(x, output):
    i = inx.compute.index(output)
    ow = i % _OW
    oh = (i // _OW) % _OH
    bc = i // (_OH * _OW)
    base = bc * (_IH * _IW)
    best = -math.inf
    for k in range(_KH * _KW):
        kr = k // _KW
        kc = k % _KW
        ir = oh * _SH + kr
        ic = ow * _SW + kc
        in_bounds = _PAD_TOP <= ir and ir < _PAD_TOP + _IH and _PAD_LEFT <= ic and ic < _PAD_LEFT + _IW
        safe_r = min(_IH - 1, max(_PAD_TOP, ir) - _PAD_TOP)
        safe_c = min(_IW - 1, max(_PAD_LEFT, ic) - _PAD_LEFT)
        val = x[base + safe_r * _IW + safe_c] if in_bounds else -math.inf
        best = val if val > best else best
    output[i] = best


def max_pool2d_argmax(x, argmax_out):
    i = inx.compute.index(argmax_out)
    ow = i % _OW
    oh = (i // _OW) % _OH
    bc = i // (_OH * _OW)
    base = bc * (_IH * _IW)
    best = -math.inf
    best_idx = -1
    for k in range(_KH * _KW):
        kr = k // _KW
        kc = k % _KW
        ir = oh * _SH + kr
        ic = ow * _SW + kc
        ok = _PAD_TOP <= ir and ir < _PAD_TOP + _IH and _PAD_LEFT <= ic and ic < _PAD_LEFT + _IW
        sr = min(_IH - 1, max(_PAD_TOP, ir) - _PAD_TOP)
        sc = min(_IW - 1, max(_PAD_LEFT, ic) - _PAD_LEFT)
        v = x[base + sr * _IW + sc] if ok else -math.inf
        take = ok and (best_idx < 0 or v > best)
        best = v if take else best
        best_idx = (base + sr * _IW + sc) if take else best_idx
    argmax_out[i] = best_idx


def max_pool2d_vjp(argmax_out, upstream, downstream):
    i = inx.compute.index(downstream)
    bc = i // (_IH * _IW)
    ir = (i // _IW) % _IH + _PAD_TOP
    ic = i % _IW + _PAD_LEFT
    row_first = (max(_KH, ir + _SH) - _KH) // _SH
    row_end = min(_OH, ir // _SH + 1)
    col_first = (max(_KW, ic + _SW) - _KW) // _SW
    col_end = min(_OW, ic // _SW + 1)
    total = 0.0
    for k in range(((_KH + _SH - 1) // _SH) * ((_KW + _SW - 1) // _SW)):
        row = row_first + k // ((_KW + _SW - 1) // _SW)
        col = col_first + k % ((_KW + _SW - 1) // _SW)
        valid = row < row_end and col < col_end
        offset = (bc * _OH + min(row, _OH - 1)) * _OW + min(col, _OW - 1)
        total += upstream[offset] if valid and argmax_out[offset] == i else 0.0
    downstream[i] = total


def avg_pool2d(x, output):
    i = inx.compute.index(output)
    ow = i % _OW
    oh = (i // _OW) % _OH
    bc = i // (_OH * _OW)
    base = bc * (_IH * _IW)
    total = 0.0
    for k in range(_KH * _KW):
        kr = k // _KW
        kc = k % _KW
        ir = oh * _SH + kr - _PAD_TOP
        ic = ow * _SW + kc - _PAD_LEFT
        ok = ir >= 0 and ir < _IH and ic >= 0 and ic < _IW
        sr = ir if ok else 0
        sc = ic if ok else 0
        total += x[base + sr * _IW + sc] if ok else 0.0
    output[i] = total * _INV_N


def avg_pool2d_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    ic = i % _IW
    ir = (i // _IW) % _IH
    bc = i // (_IH * _IW)
    total = 0.0
    for k in range(_OH * _OW):
        oh = k // _OW
        ow = k % _OW
        hit = (
            ir >= oh * _SH - _PAD_TOP
            and ir < oh * _SH - _PAD_TOP + _KH
            and ic >= ow * _SW - _PAD_LEFT
            and ic < ow * _SW - _PAD_LEFT + _KW
        )
        total += upstream[(bc * _OH + oh) * _OW + ow] * _INV_N if hit else 0.0
    downstream[i] = total


def adaptive_avg_pool2d(x, output):
    i = inx.compute.index(output)
    ow = i % _OW
    oh = (i // _OW) % _OH
    bc = i // (_OH * _OW)
    base = bc * (_IH * _IW)
    r0 = (oh * _IH) // _OH
    r1 = ((oh + 1) * _IH + _OH - 1) // _OH
    c0 = (ow * _IW) // _OW
    c1 = ((ow + 1) * _IW + _OW - 1) // _OW
    total = 0.0
    for k in range(_IH * _IW):
        r = k // _IW
        c = k % _IW
        inside = r >= r0 and r < r1 and c >= c0 and c < c1
        total += x[base + k] if inside else 0.0
    area = float(max(1, (r1 - r0) * (c1 - c0)))
    output[i] = total / area


def adaptive_avg_pool2d_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    ic = i % _IW
    ir = (i // _IW) % _IH
    bc = i // (_IH * _IW)
    total = 0.0
    for k in range(_OH * _OW):
        oh = k // _OW
        ow = k % _OW
        r0 = (oh * _IH) // _OH
        r1 = ((oh + 1) * _IH + _OH - 1) // _OH
        c0 = (ow * _IW) // _OW
        c1 = ((ow + 1) * _IW + _OW - 1) // _OW
        inside = ir >= r0 and ir < r1 and ic >= c0 and ic < c1
        area = float(max(1, (r1 - r0) * (c1 - c0)))
        total += (upstream[(bc * _OH + oh) * _OW + ow] / area) if inside else 0.0
    downstream[i] = total


def conv3d(x, weight, bias, y):
    i = inx.compute.index(y)
    ow = i % _OW
    oh = (i // _OW) % _OH
    od = (i // (_OH * _OW)) % _OD
    channel = (i // (_OD * _OH * _OW)) % _CO
    batch = i // (_CO * _OD * _OH * _OW)
    total = 0.0
    for k in range(_CIG * _KD * _KH * _KW):
        kw = k % _KW
        kh = (k // _KW) % _KH
        kd = (k // (_KH * _KW)) % _KD
        cg = k // (_KD * _KH * _KW)
        id_p = od * _SD + kd * _DD - _PAD_FRONT
        ih_p = oh * _SH + kh * _DH - _PAD_TOP
        iw_p = ow * _SW + kw * _DW - _PAD_LEFT
        ok = id_p >= 0 and id_p < _ID and ih_p >= 0 and ih_p < _IH and iw_p >= 0 and iw_p < _IW
        sd = (od * _SD + kd * _DD + _ID - _PAD_FRONT % _ID) % _ID
        sh = (oh * _SH + kh * _DH + _IH - _PAD_TOP % _IH) % _IH
        sw = (ow * _SW + kw * _DW + _IW - _PAD_LEFT % _IW) % _IW
        cin = (channel // _COG) * _CIG + cg
        xv = x[(((batch * _CI + cin) * _ID + sd) * _IH + sh) * _IW + sw] if ok else 0.0
        total += xv * weight[channel * (_CIG * _KD * _KH * _KW) + k]
    y[i] = total + (bias[channel] if _HAS_BIAS else 0.0)


def conv3d_dx(weight, dy, dx):
    i = inx.compute.index(dx)
    iw = i % _IW
    ih = (i // _IW) % _IH
    id_c = (i // (_IH * _IW)) % _ID
    channel = (i // (_ID * _IH * _IW)) % _CI
    batch = i // (_CI * _ID * _IH * _IW)
    d_pad = id_c + _PAD_FRONT
    r_pad = ih + _PAD_TOP
    c_pad = iw + _PAD_LEFT
    total = 0.0
    for k in range(_COG * _KD * _KH * _KW):
        kw = k % _KW
        kh = (k // _KW) % _KH
        kd = (k // (_KH * _KW)) % _KD
        cog = k // (_KD * _KH * _KW)
        co = (channel // _CIG) * _COG + cog
        ok = (
            d_pad >= kd * _DD and (d_pad - kd * _DD) % _SD == 0 and (d_pad - kd * _DD) // _SD < _OD
            and r_pad >= kh * _DH and (r_pad - kh * _DH) % _SH == 0 and (r_pad - kh * _DH) // _SH < _OH
            and c_pad >= kw * _DW and (c_pad - kw * _DW) % _SW == 0 and (c_pad - kw * _DW) // _SW < _OW
        )
        od = ((d_pad + _D_SHIFT - kd * _DD) // _SD) % _OD
        oh = ((r_pad + _H_SHIFT - kh * _DH) // _SH) % _OH
        ow = ((c_pad + _W_SHIFT - kw * _DW) // _SW) % _OW
        w_idx = (co * _CIG + channel % _CIG) * (_KD * _KH * _KW) + (kd * _KH + kh) * _KW + kw
        dy_v = dy[(((batch * _CO + co) * _OD + od) * _OH + oh) * _OW + ow] if ok else 0.0
        total += weight[w_idx] * dy_v
    dx[i] = total


def conv3d_dw(x, dy, dw):
    i = inx.compute.index(dw)
    kw = i % _KW
    kh = (i // _KW) % _KH
    kd = (i // (_KH * _KW)) % _KD
    cg = (i // (_KD * _KH * _KW)) % _CIG
    co = i // (_CIG * _KD * _KH * _KW)
    cin = (co // _COG) * _CIG + cg
    total = 0.0
    for idx in range(_B * _OD * _OH * _OW):
        ow = idx % _OW
        oh = (idx // _OW) % _OH
        od = (idx // (_OH * _OW)) % _OD
        b = idx // (_OD * _OH * _OW)
        id_p = od * _SD + kd * _DD - _PAD_FRONT
        ih_p = oh * _SH + kh * _DH - _PAD_TOP
        iw_p = ow * _SW + kw * _DW - _PAD_LEFT
        ok = id_p >= 0 and id_p < _ID and ih_p >= 0 and ih_p < _IH and iw_p >= 0 and iw_p < _IW
        sd = (od * _SD + kd * _DD + _ID - _PAD_FRONT % _ID) % _ID
        sh = (oh * _SH + kh * _DH + _IH - _PAD_TOP % _IH) % _IH
        sw = (ow * _SW + kw * _DW + _IW - _PAD_LEFT % _IW) % _IW
        xv = x[(((b * _CI + cin) * _ID + sd) * _IH + sh) * _IW + sw] if ok else 0.0
        total += xv * dy[(((b * _CO + co) * _OD + od) * _OH + oh) * _OW + ow]
    dw[i] = total


def conv3d_db(dy, db):
    i = inx.compute.index(db)
    total = 0.0
    for k in range(_B * _OD * _OH * _OW):
        total += dy[((k // (_OD * _OH * _OW)) * _CO + i) * (_OD * _OH * _OW) + k % (_OD * _OH * _OW)]
    db[i] = total


def conv_transpose2d(x, weight, bias, y):
    i = inx.compute.index(y)
    ow = i % _OW
    oh = (i // _OW) % _OH
    co = (i // (_OH * _OW)) % _CO
    batch = i // (_CO * _OH * _OW)
    r_full = oh + _PAD_TOP
    c_full = ow + _PAD_LEFT
    grp = co // _COG
    cog = co % _COG
    total = 0.0
    for k in range(_CIG * _KH * _KW):
        kw = k % _KW
        kh = (k // _KW) % _KH
        cig = k // (_KH * _KW)
        cin = grp * _CIG + cig
        ok = (
            r_full >= kh * _DH and (r_full - kh * _DH) % _SH == 0 and (r_full - kh * _DH) // _SH < _IH
            and c_full >= kw * _DW and (c_full - kw * _DW) % _SW == 0 and (c_full - kw * _DW) // _SW < _IW
        )
        ir = ((r_full + _H_SHIFT - kh * _DH) // _SH) % _IH
        ic = ((c_full + _W_SHIFT - kw * _DW) // _SW) % _IW
        xv = x[((batch * _CI + cin) * _IH + ir) * _IW + ic] if ok else 0.0
        wv = weight[((cin * _COG + cog) * _KH + kh) * _KW + kw]
        total += xv * wv
    y[i] = total + (bias[co] if _HAS_BIAS else 0.0)


def conv_transpose2d_dx(weight, dy, dx):
    i = inx.compute.index(dx)
    ic = i % _IW
    ir = (i // _IW) % _IH
    cin = (i // (_IH * _IW)) % _CI
    batch = i // (_CI * _IH * _IW)
    grp = cin // _CIG
    total = 0.0
    for k in range(_COG * _KH * _KW):
        kw = k % _KW
        kh = (k // _KW) % _KH
        cog = k // (_KH * _KW)
        co = grp * _COG + cog
        oh = ir * _SH + kh * _DH - _PAD_TOP
        ow = ic * _SW + kw * _DW - _PAD_LEFT
        ok = oh >= 0 and oh < _OH and ow >= 0 and ow < _OW
        sr = (ir * _SH + kh * _DH + _OH - _PAD_TOP % _OH) % _OH
        sc = (ic * _SW + kw * _DW + _OW - _PAD_LEFT % _OW) % _OW
        dyv = dy[((batch * _CO + co) * _OH + sr) * _OW + sc] if ok else 0.0
        wv = weight[((cin * _COG + cog) * _KH + kh) * _KW + kw]
        total += dyv * wv
    dx[i] = total


def conv_transpose2d_dw(x, dy, dw):
    i = inx.compute.index(dw)
    kw = i % _KW
    kh = (i // _KW) % _KH
    cog = (i // (_KH * _KW)) % _COG
    cin = i // (_COG * _KH * _KW)
    co = (cin // _CIG) * _COG + cog
    total = 0.0
    for idx in range(_B * _IH * _IW):
        ic = idx % _IW
        ir = (idx // _IW) % _IH
        b = idx // (_IH * _IW)
        oh = ir * _SH + kh * _DH - _PAD_TOP
        ow = ic * _SW + kw * _DW - _PAD_LEFT
        ok = oh >= 0 and oh < _OH and ow >= 0 and ow < _OW
        sr = (ir * _SH + kh * _DH + _OH - _PAD_TOP % _OH) % _OH
        sc = (ic * _SW + kw * _DW + _OW - _PAD_LEFT % _OW) % _OW
        dyv = dy[((b * _CO + co) * _OH + sr) * _OW + sc] if ok else 0.0
        xv = x[((b * _CI + cin) * _IH + ir) * _IW + ic]
        total += xv * dyv
    dw[i] = total


def conv_transpose2d_db(dy, db):
    i = inx.compute.index(db)
    total = 0.0
    for k in range(_B * _OH * _OW):
        total += dy[((k // (_OH * _OW)) * _CO + i) * (_OH * _OW) + k % (_OH * _OW)]
    db[i] = total


def conv2d(x, weight, bias, y):
    i = inx.compute.index(y)
    batch = i // (_CO * _OH * _OW)
    channel = (i // (_OH * _OW)) % _CO
    row = (i // _OW) % _OH
    column = i % _OW
    total = 0.0
    for k in range(_CIG * _KH * _KW):
        total += (
            x[((batch * _CI + (channel // _COG) * _CIG + k // (_KH * _KW)) * _IH
               + (row * _SH + ((k // _KW) % _KH) * _DH + _IH - (_PAD_TOP % _IH)) % _IH) * _IW
              + (column * _SW + (k % _KW) * _DW + _IW - (_PAD_LEFT % _IW)) % _IW]
            * weight[channel * (_CIG * _KH * _KW) + k]
            if row * _SH + ((k // _KW) % _KH) * _DH >= _PAD_TOP
            and row * _SH + ((k // _KW) % _KH) * _DH < _IH + _PAD_TOP
            and column * _SW + (k % _KW) * _DW >= _PAD_LEFT
            and column * _SW + (k % _KW) * _DW < _IW + _PAD_LEFT
            else 0.0
        )
    y[i] = total + (bias[channel] if _HAS_BIAS else 0.0)


def conv2d_dx(weight, dy, dx):
    i = inx.compute.index(dx)
    batch = i // (_CI * _IH * _IW)
    channel = (i // (_IH * _IW)) % _CI
    row = (i // _IW) % _IH + _PAD_TOP
    column = i % _IW + _PAD_LEFT
    total = 0.0
    for k in range(_COG * _KH * _KW):
        total += (
            weight[(((channel // _CIG) * _COG + k // (_KH * _KW)) * _CIG + channel % _CIG)
                   * (_KH * _KW) + k % (_KH * _KW)]
            * dy[((batch * _CO + (channel // _CIG) * _COG + k // (_KH * _KW)) * _OH
                  + ((row + _H_SHIFT - ((k // _KW) % _KH) * _DH) // _SH) % _OH) * _OW
                 + ((column + _W_SHIFT - (k % _KW) * _DW) // _SW) % _OW]
            if row >= ((k // _KW) % _KH) * _DH and column >= (k % _KW) * _DW
            and (row - ((k // _KW) % _KH) * _DH) % _SH == 0 and (column - (k % _KW) * _DW) % _SW == 0
            and (row - ((k // _KW) % _KH) * _DH) // _SH < _OH
            and (column - (k % _KW) * _DW) // _SW < _OW else 0.0)
    dx[i] = total


def conv2d_dw(x, dy, dw):
    i = inx.compute.index(dw)
    channel = i // (_CIG * _KH * _KW)
    input_channel = (channel // _COG) * _CIG + (i // (_KH * _KW)) % _CIG
    row = (i // _KW) % _KH
    column = i % _KW
    total = 0.0
    for k in range(_B * _OH * _OW):
        total += (
            x[(((k // (_OH * _OW)) * _CI + input_channel) * _IH
               + (((k // _OW) % _OH) * _SH + row * _DH + _IH - (_PAD_TOP % _IH)) % _IH) * _IW
              + ((k % _OW) * _SW + column * _DW + _IW - (_PAD_LEFT % _IW)) % _IW]
            * dy[((k // (_OH * _OW)) * _CO + channel) * (_OH * _OW) + k % (_OH * _OW)]
            if ((k // _OW) % _OH) * _SH + row * _DH >= _PAD_TOP
            and ((k // _OW) % _OH) * _SH + row * _DH < _IH + _PAD_TOP
            and (k % _OW) * _SW + column * _DW >= _PAD_LEFT
            and (k % _OW) * _SW + column * _DW < _IW + _PAD_LEFT
            else 0.0
        )
    dw[i] = total


def conv2d_db(dy, db):
    i = inx.compute.index(db)
    total = 0.0
    for k in range(_B * _OH * _OW):
        total += dy[((k // (_OH * _OW)) * _CO + i) * (_OH * _OW) + k % (_OH * _OW)]
    db[i] = total


def pad2d(x, output):
    i = inx.compute.index(output)
    row = (i // _OW) % _OH
    column = i % _OW
    value = 0.0
    if row >= _TOP and row < _TOP + _IH and column >= _LEFT and column < _LEFT + _IW:
        value = x[(i // (_OH * _OW)) * (_IH * _IW) + ((row + _IH - (_TOP % _IH)) % _IH) * _IW + (column + _IW - (_LEFT % _IW)) % _IW]
    output[i] = value


def pad2d_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[(i // (_IH * _IW)) * (_OH * _OW) + ((i // _IW) % _IH + _TOP) * _OW + i % _IW + _LEFT]


def pixel_shuffle(x, output):
    i = inx.compute.index(output)
    batch = i // (_CO * _OH * _OW)
    channel = (i // (_OH * _OW)) % _CO
    row = (i // _OW) % _OH
    column = i % _OW
    output[i] = x[((batch * _CI + channel * _FACTOR * _FACTOR + (row % _FACTOR) * _FACTOR + column % _FACTOR) * _IH + row // _FACTOR) * _IW + column // _FACTOR]


def pixel_shuffle_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    batch = i // (_CI * _IH * _IW)
    channel = (i // (_IH * _IW)) % _CI
    row = (i // _IW) % _IH
    column = i % _IW
    downstream[i] = upstream[((batch * _CO + channel // (_FACTOR * _FACTOR)) * _OH + row * _FACTOR + (channel // _FACTOR) % _FACTOR) * _OW + column * _FACTOR + channel % _FACTOR]


def sigmoid(x, y):
    i = inx.compute.index(x)
    v = x[i]
    if v >= 0.0:
        z = math.exp(-v)
        y[i] = 1.0 / (1.0 + z)
    else:
        z = math.exp(v)
        y[i] = z / (1.0 + z)


def sigmoid_vjp(x, upstream, downstream):
    i = inx.compute.index(x)
    v = x[i]
    if v >= 0.0:
        z = math.exp(-v)
    else:
        z = math.exp(v)
    denominator = 1.0 + z
    downstream[i] = upstream[i] * z / (denominator * denominator)


def relu(x, y):
    i = inx.compute.index(y)
    if x[i] > 0.0:
        y[i] = x[i]
    else:
        y[i] = 0.0


def relu_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    if x[i] > 0.0:
        downstream[i] = upstream[i]
    else:
        downstream[i] = 0.0


def gelu(x, y):
    i = inx.compute.index(y)
    v = x[i]
    if _APPROX_TANH:
        inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        y[i] = 0.5 * v * (1.0 + math.tanh(inner))
    else:
        u = v * 0.7071067811865475
        au = -u if u < 0.0 else u
        t = 1.0 / (1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t
        erf_u = (1.0 if u >= 0.0 else -1.0) * (1.0 - poly * math.exp(-au * au))
        y[i] = 0.5 * v * (1.0 + erf_u)


def gelu_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    v = x[i]
    if _APPROX_TANH:
        inner = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        th = math.tanh(inner)
        sech2 = 1.0 - th * th
        d_inner = 0.7978845608028654 * (1.0 + 0.134145 * v * v)
        downstream[i] = upstream[i] * (0.5 * (1.0 + th) + 0.5 * v * sech2 * d_inner)
    else:
        u = v * 0.7071067811865475
        au = -u if u < 0.0 else u
        t = 1.0 / (1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t
        erf_u = (1.0 if u >= 0.0 else -1.0) * (1.0 - poly * math.exp(-au * au))
        pdf = 0.3989422804014327 * math.exp(-0.5 * v * v)
        downstream[i] = upstream[i] * (0.5 * (1.0 + erf_u) + v * pdf)


def elu(x, y):
    i = inx.compute.index(y)
    value = x[i]
    if value != value:
        y[i] = value
    elif value > 0.0:
        y[i] = value
    elif value > -.01:
        y[i] = _ALPHA * value * (1.0 + value * (.5 + value * (0.16666666666666666 + value * 0.041666666666666664)))
    else:
        y[i] = _ALPHA * (math.exp(value) - 1.0)


def elu_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = x[i] if x[i] != x[i] else upstream[i] if x[i] > 0.0 else upstream[i] * (_ALPHA * math.exp(x[i]))


def clamp(x, y):
    i = inx.compute.index(y)
    value = _MINIMUM if _HAS_MINIMUM and x[i] < _MINIMUM else x[i]
    y[i] = _MAXIMUM if _HAS_MAXIMUM and value > _MAXIMUM else value


def clamp_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    active = (not _HAS_MINIMUM or x[i] >= _MINIMUM) and (not _HAS_MAXIMUM or x[i] <= _MAXIMUM)
    downstream[i] = upstream[i] if active else 0.0


def tanh(x, y):
    i = inx.compute.index(y)
    y[i] = math.tanh(x[i])


def tanh_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    value = math.tanh(x[i])
    downstream[i] = upstream[i] * (1.0 - value * value)


def sine(x, y):
    i = inx.compute.index(y)
    y[i] = math.sin(x[i])


def sine_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i] * math.cos(x[i])


def cosine(x, y):
    i = inx.compute.index(y)
    y[i] = math.cos(x[i])


def cosine_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = -upstream[i] * math.sin(x[i])


def square(x, y):
    i = inx.compute.index(y)
    y[i] = x[i] * x[i]


def square_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = 2.0 * x[i] * upstream[i]


def exponential(x, y):
    i = inx.compute.index(y)
    y[i] = math.exp(x[i])


def exponential_vjp(y, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i] * y[i]


def logarithm(x, y):
    i = inx.compute.index(y)
    y[i] = math.log(x[i])


def logarithm_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i] / x[i]


def square_root(x, y):
    i = inx.compute.index(y)
    y[i] = math.sqrt(x[i])


def square_root_vjp(y, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i] * .5 / y[i]


def silu(x, y):
    i = inx.compute.index(y)
    value = x[i]
    if value >= 0.0:
        z = math.exp(-value)
        y[i] = value / (1.0 + z)
    else:
        z = math.exp(value)
        y[i] = value * z / (1.0 + z)


def silu_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    value = x[i]
    if value >= 0.0:
        z = math.exp(-value)
        s = 1.0 / (1.0 + z)
    else:
        z = math.exp(value)
        s = z / (1.0 + z)
    downstream[i] = upstream[i] * s * (1.0 + value * (1.0 - s))


def softmax(x, y):
    i = inx.compute.index(y)
    base = (i // (_WIDTH * _STRIDE)) * (_WIDTH * _STRIDE) + i % _STRIDE
    maximum = x[base]
    for j in range(_WIDTH):
        maximum = max(maximum, x[base + j * _STRIDE])
    total = 0.0
    for j in range(_WIDTH):
        total += math.exp(x[base + j * _STRIDE] - maximum)
    y[i] = math.exp(x[i] - maximum) / total


def softmax_vjp(y, upstream, downstream):
    i = inx.compute.index(downstream)
    base = (i // (_WIDTH * _STRIDE)) * (_WIDTH * _STRIDE) + i % _STRIDE
    total = 0.0
    for j in range(_WIDTH):
        total += upstream[base + j * _STRIDE] * y[base + j * _STRIDE]
    downstream[i] = y[i] * (upstream[i] - total)


def log_softmax(x, y):
    i = inx.compute.index(y)
    base = (i // (_WIDTH * _STRIDE)) * (_WIDTH * _STRIDE) + i % _STRIDE
    maximum = x[base]
    for j in range(_WIDTH):
        maximum = max(maximum, x[base + j * _STRIDE])
    total = 0.0
    for j in range(_WIDTH):
        total += math.exp(x[base + j * _STRIDE] - maximum)
    y[i] = x[i] - maximum - math.log(total)


def log_softmax_vjp(y, upstream, downstream):
    i = inx.compute.index(downstream)
    base = (i // (_WIDTH * _STRIDE)) * (_WIDTH * _STRIDE) + i % _STRIDE
    total = 0.0
    for j in range(_WIDTH):
        total += upstream[base + j * _STRIDE]
    downstream[i] = upstream[i] - math.exp(y[i]) * total


def probability_log(x, y):
    i = inx.compute.index(y)
    y[i] = math.log(min(0.9999998807907104, max(0.00000011920928955078125, x[i])))


def random_uniform(output, seed0, seed1, counter0, counter1):
    # Threefry2x32-20 (Salmon et al., SC11). Canonical signed words keep
    # Python/LLVM and SPIR-V's 32-bit wrap arithmetic on the same bit sequence.
    # Each row owns a counter; scheduling and continuation never advance it.
    i = inx.compute.index(output)
    low = (counter0 & 65535) + (i & 65535)
    high = ((counter0 >> 16) & 65535) + (i >> 16) + (low >> 16)
    x0 = ((high & 65535) << 16) + (low & 65535) + seed0
    x1 = counter1 + (high >> 16) + seed1
    k2 = 466688986 ^ seed0 ^ seed1
    for j in range(20):
        rotation = (13 if j % 8 == 0 else 15 if j % 8 == 1 else 26 if j % 8 == 2 else 6 if j % 8 == 3
                    else 17 if j % 8 == 4 else 29 if j % 8 == 5 else 16 if j % 8 == 6 else 24)
        added = x0 + x1
        x0 = (added & 2147483647) + ((added >> 31) & 1) * -2147483648
        mixed = ((x1 << rotation) | ((x1 >> (32 - rotation)) & ((1 << rotation) - 1))) ^ x0
        x1 = (mixed & 2147483647) + ((mixed >> 31) & 1) * -2147483648
        injection = (j + 1) // 4
        key0 = seed0 if injection % 3 == 0 else seed1 if injection % 3 == 1 else k2
        key1 = seed1 if injection % 3 == 0 else k2 if injection % 3 == 1 else seed0
        x0 = x0 + key0 if (j + 1) % 4 == 0 else x0
        x1 = x1 + key1 + injection if (j + 1) % 4 == 0 else x1
    output[i] = (float((x0 >> 8) & 16777215) * 0.000000059604644775390625) * _SCALE + _SHIFT


def categorical_sample(probs, uniform, output):
    i = inx.compute.index(output)
    total = 0.0
    for j in range(_WIDTH):
        total += probs[(i % _BATCH) * _WIDTH + j]
    threshold = uniform[i] * total
    cumulative = 0.0
    selected = 0
    for j in range(_WIDTH):
        selected = j if probs[(i % _BATCH) * _WIDTH + j] > 0.0 and cumulative <= threshold else selected
        cumulative = cumulative + probs[(i % _BATCH) * _WIDTH + j]
    output[i] = selected


def probability_log_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = (upstream[i] / x[i] if x[i] >= 0.00000011920928955078125 and x[i] <= 0.9999998807907104 else 0.0)


def categorical_select(logits, action, output):
    i = inx.compute.index(output)
    selected = -math.inf
    for j in range(_WIDTH):
        selected = logits[i * _WIDTH + j] if action[i] == j else selected
    output[i] = selected


def categorical_select_vjp(action, upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i // _WIDTH] if action[i // _WIDTH] == i % _WIDTH else 0.0


def categorical_entropy(x, output):
    i = inx.compute.index(output)
    total = 0.0
    for j in range(_WIDTH):
        value = x[i * _WIDTH + j]
        probability = value if _FROM_PROBS else math.exp(value)
        logarithm = (math.log(min(0.9999998807907104, max(0.00000011920928955078125, value)))
                     if _FROM_PROBS else max(-3.4028234663852886e38, value))
        total += -logarithm * probability
    output[i] = total


def categorical_entropy_vjp(x, upstream, downstream):
    i = inx.compute.index(downstream)
    value = x[i]
    derivative = (-math.log(min(0.9999998807907104, max(0.00000011920928955078125, value)))
                  - (1.0 if value >= 0.00000011920928955078125 and value <= 0.9999998807907104 else 0.0)
                  if _FROM_PROBS else -math.exp(value) * (max(-3.4028234663852886e38, value)
                      + (1.0 if value >= -3.4028234663852886e38 else 0.0)))
    downstream[i] = derivative * upstream[i // _WIDTH]


# Two-stage tiled loss reductions


def mse_tiles(prediction, target, tiles):
    i = inx.compute.index(tiles)
    total = 0.0
    for k in range(_WIDTH):
        idx = i * _WIDTH + k
        diff = (prediction[idx % _COUNT] - target[idx % _COUNT]) if idx < _COUNT else 0.0
        total += diff * diff * _INV_N if idx < _COUNT else 0.0
    tiles[i] = total


def weighted_log_tiles(log_probability, target, tiles):
    i = inx.compute.index(tiles)
    total = 0.0
    for k in range(_WIDTH):
        idx = i * _WIDTH + k
        total += (-log_probability[idx % _COUNT] * target[idx % _COUNT] * _INV_N) if idx < _COUNT else 0.0
    tiles[i] = total


def class_loss_tiles(rows, tiles):
    i = inx.compute.index(tiles)
    total = 0.0
    for k in range(_WIDTH):
        idx = i * _WIDTH + k
        total += rows[idx % _SAMPLES] if idx < _SAMPLES else 0.0
    tiles[i] = total


def reduce_sum_tiles(tiles, output):
    i = inx.compute.index(output)
    total = 0.0
    for k in range(_WIDTH):
        idx = i * _WIDTH + k
        total += tiles[idx % _COUNT] if idx < _COUNT else 0.0
    output[i] = total


def finalize_class_loss(sum_buf, scale, loss):
    i = inx.compute.index(loss)
    loss[i] = math.nan if _MEAN and scale[0] == 0.0 else sum_buf[0] * scale[0]


def mse_mean(prediction, target, loss):
    i = inx.compute.index(loss)
    total = 0.0
    for k in range(_COUNT):
        total += (prediction[k] - target[k]) * (prediction[k] - target[k]) * _INV_N
    loss[i] = total


def mse_vjp(prediction, target, gradient):
    i = inx.compute.index(prediction)
    gradient[i] = 2.0 * (prediction[i] - target[i]) * _INV_N


def weighted_log_mean(log_probability, target, loss):
    i = inx.compute.index(loss)
    total = 0.0
    for k in range(_COUNT):
        total += -log_probability[k] * target[k] * _INV_N
    loss[i] = total


def indexed_log_rows(log_probability, target, rows):
    i = inx.compute.index(rows)
    label = target[i * _LABEL_WORDS]
    high = target[i * _LABEL_WORDS + (_LABEL_WORDS - 1)] if _LABEL_WORDS == 2 else 0
    base = (i // _STRIDE) * _WIDTH * _STRIDE + i % _STRIDE
    selected = math.nan
    for k in range(_WIDTH):
        selected = log_probability[base + k * _STRIDE] if label == k and high == 0 else selected
    rows[i] = 0.0 if label == _IGNORE_INDEX and high == _IGNORE_HIGH else -selected


def scaled_class_loss(rows, scale, loss):
    i = inx.compute.index(loss)
    total = 0.0
    for sample in range(_SAMPLES):
        total += rows[sample]
    loss[i] = math.nan if _MEAN and scale[0] == 0.0 else total * scale[0]


def class_normalization(target, scale):
    i = inx.compute.index(scale)
    count = 0.0
    for sample in range(_SAMPLES):
        label = target[sample * _LABEL_WORDS]
        high = target[sample * _LABEL_WORDS + (_LABEL_WORDS - 1)] if _LABEL_WORDS == 2 else 0
        count += 1.0 if label != _IGNORE_INDEX or high != _IGNORE_HIGH else 0.0
    scale[i] = 1.0 / count if count > 0.0 else 0.0


def indexed_cross_entropy_vjp(prediction, target, scale, gradient):
    i = inx.compute.index(gradient)
    sample = (i // (_WIDTH * _STRIDE)) * _STRIDE + i % _STRIDE
    label = target[sample * _LABEL_WORDS]
    high = target[sample * _LABEL_WORDS + (_LABEL_WORDS - 1)] if _LABEL_WORDS == 2 else 0
    base = (sample // _STRIDE) * _WIDTH * _STRIDE + sample % _STRIDE
    maximum = prediction[base]
    for k in range(_WIDTH):
        maximum = max(maximum, prediction[base + k * _STRIDE])
    total = 0.0
    for k in range(_WIDTH):
        total += math.exp(prediction[base + k * _STRIDE] - maximum)
    value = (math.exp(prediction[i] - maximum) / total
             - (1.0 if label == (i // _STRIDE) % _WIDTH else 0.0)) * scale[0]
    selected = value if high == 0 and label >= 0 and label < _WIDTH else math.nan
    gradient[i] = 0.0 if label == _IGNORE_INDEX and high == _IGNORE_HIGH else selected


def cross_entropy_vjp(prediction, target, gradient):
    i = inx.compute.index(gradient)
    base = (i // (_WIDTH * _STRIDE)) * _WIDTH * _STRIDE + i % _STRIDE
    maximum = prediction[base]
    for k in range(_WIDTH):
        maximum = max(maximum, prediction[base + k * _STRIDE])
    total = 0.0
    for k in range(_WIDTH):
        total += math.exp(prediction[base + k * _STRIDE] - maximum)
    target_sum = 0.0
    for k in range(_WIDTH):
        target_sum += target[base + k * _STRIDE]
    gradient[i] = (math.exp(prediction[i] - maximum) / total * target_sum - target[i]) * _INV_N


def sgd(current, gradient, updated, learning_rate):
    i = inx.compute.index(current)
    updated[i] = current[i] - learning_rate * gradient[i]


def sgd_momentum_velocity(current, gradient, prev_vel, next_vel, momentum, dampening, weight_decay, reset):
    i = inx.compute.index(next_vel)
    g = gradient[i] + weight_decay * current[i]
    if reset != 0.0:
        next_vel[i] = g
    else:
        next_vel[i] = momentum * prev_vel[i] + (1.0 - dampening) * g


def sgd_momentum_apply(current, gradient, next_vel, updated, learning_rate, momentum, weight_decay, nesterov):
    i = inx.compute.index(updated)
    g = gradient[i] + weight_decay * current[i]
    step_dir = (g + momentum * next_vel[i]) if nesterov != 0.0 else next_vel[i]
    updated[i] = current[i] - learning_rate * step_dir


def adam_moment(current, gradient, previous, updated, beta, complement, weight_decay, reset):
    i = inx.compute.index(updated)
    value = gradient[i] + weight_decay * current[i]
    if _MOMENT_POWER == 2:
        value = value * value
    old = 0.0
    if reset == 0.0:
        old = previous[i]
    updated[i] = beta * old + complement * value


def adam_update(current, first, second, updated, learning_rate, correction1, correction2, epsilon):
    i = inx.compute.index(updated)
    mean = first[i] * correction1
    variance = second[i] * correction2
    updated[i] = current[i] - learning_rate * mean / (math.sqrt(variance) + epsilon)


def adamw_update(current, first, second, updated, learning_rate, correction1, correction2, epsilon, decoupled_decay):
    i = inx.compute.index(updated)
    mean = first[i] * correction1
    variance = second[i] * correction2
    decayed = current[i] * (1.0 - learning_rate * decoupled_decay)
    updated[i] = decayed - learning_rate * mean / (math.sqrt(variance) + epsilon)


def adam_fused_step(
    current,
    gradient,
    prev_first,
    prev_second,
    first_out,
    second_out,
    updated,
    learning_rate,
    beta1,
    complement1,
    beta2,
    complement2,
    correction1,
    correction2,
    epsilon,
    weight_decay,
    reset,
):
    i = inx.compute.index(updated)
    w = current[i]
    g = gradient[i] + weight_decay * w
    m_old = 0.0
    v_old = 0.0
    if reset == 0.0:
        m_old = prev_first[i]
        v_old = prev_second[i]
    m_new = beta1 * m_old + complement1 * g
    v_new = beta2 * v_old + complement2 * (g * g)
    first_out[i] = m_new
    second_out[i] = v_new
    mean = m_new * correction1
    variance = v_new * correction2
    updated[i] = w - learning_rate * mean / (math.sqrt(variance) + epsilon)


def adamw_fused_step(
    current,
    gradient,
    prev_first,
    prev_second,
    first_out,
    second_out,
    updated,
    learning_rate,
    beta1,
    complement1,
    beta2,
    complement2,
    correction1,
    correction2,
    epsilon,
    decoupled_decay,
    reset,
):
    i = inx.compute.index(updated)
    w = current[i]
    g = gradient[i]
    m_old = 0.0
    v_old = 0.0
    if reset == 0.0:
        m_old = prev_first[i]
        v_old = prev_second[i]
    m_new = beta1 * m_old + complement1 * g
    v_new = beta2 * v_old + complement2 * (g * g)
    first_out[i] = m_new
    second_out[i] = v_new
    mean = m_new * correction1
    variance = v_new * correction2
    decayed = w * (1.0 - learning_rate * decoupled_decay)
    updated[i] = decayed - learning_rate * mean / (math.sqrt(variance) + epsilon)


def rms_norm_fwd(x, weight, bias, y):
    i = inx.compute.index(y)
    row_base = (i // _M) * _M
    col = i % _M
    sq = 0.0
    for j in range(_M):
        v = x[row_base + j]
        sq += v * v
    rstd = 1.0 / math.sqrt(sq * _INV_N + _EPS)
    y[i] = x[i] * rstd * weight[col]


def rms_norm_stats(x, weight, dy, rstd_out, dot_out):
    r = inx.compute.index(rstd_out)
    base = r * _M
    sq = 0.0
    dot = 0.0
    for j in range(_M):
        xj = x[base + j]
        sq = sq + xj * xj
        dot = dot + dy[base + j] * weight[j] * xj
    rstd = 1.0 / math.sqrt(sq * _INV_N + _EPS)
    rstd_out[r] = rstd
    dot_out[r] = dot * rstd * rstd * rstd * _INV_N


def rms_norm_dx(x, weight, dy, rstd_in, coeff_in, dx):
    i = inx.compute.index(dx)
    row = i // _M
    col = i % _M
    dx[i] = dy[i] * weight[col] * rstd_in[row] - x[i] * coeff_in[row]


def rms_norm_dw(x, dy, rstd_in, dw):
    j = inx.compute.index(dw)
    total = 0.0
    for b in range(_B):
        total += dy[b * _M + j] * x[b * _M + j] * rstd_in[b]
    dw[j] = total


def layer_norm_fwd(x, weight, bias, y):
    i = inx.compute.index(y)
    row_base = (i // _M) * _M
    col = i % _M
    sum_x = 0.0
    sum_x2 = 0.0
    for j in range(_M):
        v = x[row_base + j]
        sum_x = sum_x + v
        sum_x2 = sum_x2 + v * v
    mu = sum_x * _INV_N
    var_v = sum_x2 * _INV_N - mu * mu
    var_pos = var_v if var_v > 0.0 else 0.0
    rstd = 1.0 / math.sqrt(var_pos + _EPS)
    b_val = bias[col] if _HAS_BIAS else 0.0
    y[i] = (x[i] - mu) * rstd * weight[col] + b_val


def layer_norm_stats(x, weight, dy, mean_out, rstd_out, c1_out, c2_out):
    r = inx.compute.index(mean_out)
    base = r * _M
    sum_x = 0.0
    sum_x2 = 0.0
    for j in range(_M):
        v = x[base + j]
        sum_x = sum_x + v
        sum_x2 = sum_x2 + v * v
    mu = sum_x * _INV_N
    var_v = sum_x2 * _INV_N - mu * mu
    var_pos = var_v if var_v > 0.0 else 0.0
    rstd = 1.0 / math.sqrt(var_pos + _EPS)
    sum_dyw = 0.0
    sum_dyw_xhat = 0.0
    for j in range(_M):
        dyw = dy[base + j] * weight[j]
        xhat = (x[base + j] - mu) * rstd
        sum_dyw = sum_dyw + dyw
        sum_dyw_xhat = sum_dyw_xhat + dyw * xhat
    mean_out[r] = mu
    rstd_out[r] = rstd
    c1_out[r] = sum_dyw * _INV_N
    c2_out[r] = sum_dyw_xhat * _INV_N


def layer_norm_dx(x, weight, dy, mean_in, rstd_in, c1_in, c2_in, dx):
    i = inx.compute.index(dx)
    row = i // _M
    col = i % _M
    rstd = rstd_in[row]
    xhat = (x[i] - mean_in[row]) * rstd
    dyw = dy[i] * weight[col]
    dx[i] = rstd * (dyw - c1_in[row] - xhat * c2_in[row])


def layer_norm_dw(x, dy, mean_in, rstd_in, dw):
    j = inx.compute.index(dw)
    total = 0.0
    for b in range(_B):
        total += dy[b * _M + j] * (x[b * _M + j] - mean_in[b]) * rstd_in[b]
    dw[j] = total


def add(left, right, output):
    i = inx.compute.index(output)
    output[i] = left[i] + right[i]


def binary(left, right, output):
    i = inx.compute.index(output)
    if _BINARY_OP == 0:
        output[i] = left[i] - right[i]
    elif _BINARY_OP == 1:
        output[i] = left[i] * right[i]
    elif _BINARY_OP == 2:
        output[i] = left[i] / right[i]
    else:
        a = left[i]
        b = right[i]
        output[i] = a if a != a else b if b != b else (a if a <= b else b) if _BINARY_OP == 3 else (a if a >= b else b)


def binary_vjp(left, right, upstream, downstream):
    i = inx.compute.index(downstream)
    if _BINARY_OP == 0:
        if _SIDE == 0:
            downstream[i] = upstream[i]
        else:
            downstream[i] = -upstream[i]
    elif _BINARY_OP == 1:
        if _SIDE == 0:
            downstream[i] = upstream[i] * right[i]
        else:
            downstream[i] = upstream[i] * left[i]
    elif _BINARY_OP == 2:
        if _SIDE == 0:
            downstream[i] = upstream[i] / right[i]
        else:
            downstream[i] = -upstream[i] * left[i] / (right[i] * right[i])
    else:
        a = left[i]
        b = right[i]
        inactive = (a > b if _SIDE == 0 else a < b) if _BINARY_OP == 3 else (a < b if _SIDE == 0 else a > b)
        downstream[i] = 0.0 if inactive else upstream[i] * .5 if a == b else upstream[i]


def affine(x, output):
    i = inx.compute.index(output)
    output[i] = x[i] * _SCALE + _SHIFT


def affine_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    downstream[i] = upstream[i] * _SCALE


def scale_values(values, scalar, output):
    i = inx.compute.index(output)
    output[i] = values[i] * scalar[0]


def copy_values(x, output):
    i = inx.compute.index(output)
    output[i] = x[i]


def norm_tiles(x, output):
    i = inx.compute.index(output)
    maximum = 0.0
    total = 0.0
    for k in range(_WIDTH):
        value = x[(i * _WIDTH + k) % _COUNT] if i * _WIDTH + k < _COUNT else 0.0
        magnitude = value if value >= 0.0 else -value
        larger = magnitude != magnitude or magnitude > maximum
        ratio = maximum / magnitude if larger and magnitude > 0.0 and magnitude <= _MAXIMUM else 1.0
        maximum = magnitude if larger else maximum
        scaled = value / maximum if maximum > 0.0 and maximum <= _MAXIMUM else 0.0
        total = total * ratio * ratio + 1.0 if larger else total + scaled * scaled
    output[i] = maximum * math.sqrt(total) if maximum <= _MAXIMUM else maximum


def norm_merge(left, right, output):
    i = inx.compute.index(output)
    a = left[i]
    b = right[i]
    maximum = a if a != a or a >= b else b
    x = a / maximum if maximum > 0.0 and maximum <= _MAXIMUM else 0.0
    y = b / maximum if maximum > 0.0 and maximum <= _MAXIMUM else 0.0
    output[i] = maximum * math.sqrt(x * x + y * y) if maximum <= _MAXIMUM else maximum


def clip_gradient(x, norm, output, max_norm):
    i = inx.compute.index(output)
    coefficient = max_norm / (norm[0] + 1e-6)
    coefficient = 1.0 if coefficient > 1.0 else coefficient
    output[i] = x[i] * coefficient


def fill_values(output):
    i = inx.compute.index(output)
    output[i] = _SHIFT


def expand_axis(x, output):
    i = inx.compute.index(output)
    output[i] = x[(i // (_WIDTH * _STRIDE)) * _STRIDE + i % _STRIDE]


def expand_axis_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    base = (i // _STRIDE) * _WIDTH * _STRIDE + i % _STRIDE
    total = 0.0
    for j in range(_WIDTH):
        total += upstream[base + j * _STRIDE]
    downstream[i] = total


def reduce_axis(x, output):
    i = inx.compute.index(output)
    base = (i // _STRIDE) * _WIDTH * _STRIDE + i % _STRIDE
    total = 0.0
    for k in range(_WIDTH):
        total += x[base + k * _STRIDE]
    output[i] = total


def argmax_axis(x, output):
    i = inx.compute.index(output)
    base = (i // _STRIDE) * _WIDTH * _STRIDE + i % _STRIDE
    maximum = x[base]
    position = 0
    for k in range(_WIDTH):
        value = x[base + k * _STRIDE]
        selected = value > maximum or (value != value and maximum == maximum)
        maximum = value if selected else maximum
        position = k if selected else position
    output[i] = position


def transpose(x, output):
    i = inx.compute.index(output)
    outer = i // (_AXIS_B * _BETWEEN * _AXIS_A * _TAIL)
    b = (i // (_BETWEEN * _AXIS_A * _TAIL)) % _AXIS_B
    middle = (i // (_AXIS_A * _TAIL)) % _BETWEEN
    a = (i // _TAIL) % _AXIS_A
    output[i] = x[(((outer * _AXIS_A + a) * _BETWEEN + middle) * _AXIS_B + b) * _TAIL + i % _TAIL]


def concatenate(left, right, output):
    i = inx.compute.index(output)
    outer = i // (_WIDTH * _STRIDE)
    axis = (i // _STRIDE) % _WIDTH
    offset = i % _STRIDE
    output[i] = (left[outer * _LEFT * _STRIDE + (axis % _LEFT) * _STRIDE + offset] if axis < _LEFT else
                 right[outer * _RIGHT * _STRIDE + ((axis + _RIGHT - (_LEFT % _RIGHT)) % _RIGHT) * _STRIDE + offset])


def concatenate_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    source = (i // (_PART * _STRIDE)) * _WIDTH * _STRIDE + ((i // _STRIDE) % _PART + _OFFSET) * _STRIDE + i % _STRIDE
    downstream[i] = upstream[source]


def zero(output):
    i = inx.compute.index(output)
    output[i] = 0.0


def slice_axis(x, output):
    i = inx.compute.index(output)
    source = ((i // (_COUNT * _STRIDE)) * _WIDTH * _STRIDE
              + (_START + ((i // _STRIDE) % _COUNT) * _STEP) * _STRIDE + i % _STRIDE)
    output[i] = x[source]


def slice_axis_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    coordinate = (i // _STRIDE) % _WIDTH
    distance = max(coordinate, _START) - _START
    source = ((i // (_WIDTH * _STRIDE)) * _COUNT * _STRIDE
              + min(_COUNT - 1, distance // _STEP) * _STRIDE + i % _STRIDE)
    downstream[i] = (upstream[source] if coordinate >= _START and distance % _STEP == 0
                     and distance // _STEP < _COUNT else 0.0)


def resample_axis(x, output):
    i = inx.compute.index(output)
    coordinate = (i // _STRIDE) % _COUNT
    numerator = min((_WIDTH - 1) * _DENOMINATOR,
                    max(_BIAS, coordinate * _NUMERATOR + _NUMERATOR // 2) - _BIAS)
    left = numerator // _DENOMINATOR
    right = min(_WIDTH - 1, left + 1)
    fraction = float(numerator % _DENOMINATOR) * _INV_DENOMINATOR
    base = (i // (_COUNT * _STRIDE)) * _WIDTH * _STRIDE + i % _STRIDE
    value = x[base + left * _STRIDE]
    if _INTERPOLATE:
        value = value * (1.0 - fraction) + x[base + right * _STRIDE] * fraction
    output[i] = value


def resample_axis_vjp(upstream, downstream):
    i = inx.compute.index(downstream)
    coordinate = (i // _STRIDE) % _WIDTH
    base = (i // (_WIDTH * _STRIDE)) * _COUNT * _STRIDE + i % _STRIDE
    total = 0.0
    for k in range(_COUNT):
        numerator = min((_WIDTH - 1) * _DENOMINATOR,
                        max(_BIAS, k * _NUMERATOR + _NUMERATOR // 2) - _BIAS)
        left = numerator // _DENOMINATOR
        right = min(_WIDTH - 1, left + 1)
        fraction = float(numerator % _DENOMINATOR) * _INV_DENOMINATOR
        total += (upstream[base + k * _STRIDE] * ((1.0 - fraction if coordinate == left else 0.0)
                    + (fraction if coordinate == right else 0.0))
                  if coordinate == left or (_INTERPOLATE and coordinate == right) else 0.0)
    downstream[i] = total


def grid_sample(x, grid, output):
    i = inx.compute.index(output)
    batch = i // (_CI * _OH * _OW)
    channel = (i // (_OH * _OW)) % _CI
    point = (batch * _OH * _OW + i % (_OH * _OW)) * 2
    gx = grid[point]
    gy = grid[point + 1]
    px = (gx if gx == gx else -1.0) * _X_SCALE + _X_SHIFT
    py = (gy if gy == gy else -1.0) * _Y_SCALE + _Y_SHIFT
    left = int(min(float(_IW - 1), max(0.0, px if px == px else 0.0)))
    top = int(min(float(_IH - 1), max(0.0, py if py == py else 0.0)))
    right = min(_IW - 1, left + 1)
    bottom = min(_IH - 1, top + 1)
    fx = min(_X_LIMIT, max(0.0, px if px == px else 0.0)) - float(left)
    fy = min(_Y_LIMIT, max(0.0, py if py == py else 0.0)) - float(top)
    nearest_x = min(_IW - 1, left + (1 if fx > .5 or (fx == .5 and (left + _PAD) % 2 == 1) else 0))
    nearest_y = min(_IH - 1, top + (1 if fy > .5 or (fy == .5 and (top + _PAD) % 2 == 1) else 0))
    base = (batch * _CI + channel) * _IH * _IW
    value = x[base + nearest_y * _IW + nearest_x]
    if _INTERPOLATE:
        value = ((x[base + top * _IW + left] * (1.0 - fx) + x[base + top * _IW + right] * fx) * (1.0 - fy)
                 + (x[base + bottom * _IW + left] * (1.0 - fx) + x[base + bottom * _IW + right] * fx) * fy)
    output[i] = value


# Channel-Hoisted Precomputed Footprint grid_sample_dx (O(1) precompute + fast integer prune)


def grid_sample_precompute_coords(grid, coords_out):
    """Precompute [left, right, top, bottom] integer bounds once per (batch, oh, ow) point."""
    idx = inx.compute.index(coords_out)
    slot = idx % 4
    point = idx // 4
    gx = grid[point * 2]
    gy = grid[point * 2 + 1]
    px = (gx if gx == gx else -1.0) * _X_SCALE + _X_SHIFT
    py = (gy if gy == gy else -1.0) * _Y_SCALE + _Y_SHIFT
    left = int(min(float(_IW - 1), max(0.0, px if px == px else 0.0)))
    top = int(min(float(_IH - 1), max(0.0, py if py == py else 0.0)))
    right = min(_IW - 1, left + 1)
    bottom = min(_IH - 1, top + 1)
    fx = min(_X_LIMIT, max(0.0, px if px == px else 0.0)) - float(left)
    fy = min(_Y_LIMIT, max(0.0, py if py == py else 0.0)) - float(top)
    nearest_x = min(_IW - 1, left + (1 if fx > .5 or (fx == .5 and (left + _PAD) % 2 == 1) else 0))
    nearest_y = min(_IH - 1, top + (1 if fy > .5 or (fy == .5 and (top + _PAD) % 2 == 1) else 0))
    l_val = left if _INTERPOLATE else nearest_x
    r_val = right if _INTERPOLATE else nearest_x
    t_val = top if _INTERPOLATE else nearest_y
    b_val = bottom if _INTERPOLATE else nearest_y
    coords_out[idx] = l_val if slot == 0 else (r_val if slot == 1 else (t_val if slot == 2 else b_val))


def grid_sample_precompute_weights(grid, weights_out):
    """Precompute [w00, w10, w01, w11] bilinear weights once per (batch, oh, ow) point."""
    idx = inx.compute.index(weights_out)
    slot = idx % 4
    point = idx // 4
    gx = grid[point * 2]
    gy = grid[point * 2 + 1]
    px = (gx if gx == gx else -1.0) * _X_SCALE + _X_SHIFT
    py = (gy if gy == gy else -1.0) * _Y_SCALE + _Y_SHIFT
    left = int(min(float(_IW - 1), max(0.0, px if px == px else 0.0)))
    top = int(min(float(_IH - 1), max(0.0, py if py == py else 0.0)))
    fx = min(_X_LIMIT, max(0.0, px if px == px else 0.0)) - float(left)
    fy = min(_Y_LIMIT, max(0.0, py if py == py else 0.0)) - float(top)
    w00 = (1.0 - fx) * (1.0 - fy) if _INTERPOLATE else 1.0
    w10 = fx * (1.0 - fy) if _INTERPOLATE else 0.0
    w01 = (1.0 - fx) * fy if _INTERPOLATE else 0.0
    w11 = fx * fy if _INTERPOLATE else 0.0
    weights_out[idx] = w00 if slot == 0 else (w10 if slot == 1 else (w01 if slot == 2 else w11))


def grid_sample_dx_fast(coords, weights, upstream, downstream):
    """Fast channel-shared integer footprint gather eliminating per-channel float grid math."""
    i = inx.compute.index(downstream)
    batch = i // (_CI * _IH * _IW)
    channel = (i // (_IH * _IW)) % _CI
    row = (i // _IW) % _IH
    column = i % _IW
    total = 0.0
    for k in range(_OH * _OW):
        l = coords[(batch * _OH * _OW + k) * 4]
        r = coords[(batch * _OH * _OW + k) * 4 + 1]
        t = coords[(batch * _OH * _OW + k) * 4 + 2]
        b = coords[(batch * _OH * _OW + k) * 4 + 3]
        hit = column >= l and column <= r and row >= t and row <= b
        w = (
            (weights[(batch * _OH * _OW + k) * 4] if column == l and row == t else 0.0)
            + (weights[(batch * _OH * _OW + k) * 4 + 1] if column == r and row == t else 0.0)
            + (weights[(batch * _OH * _OW + k) * 4 + 2] if column == l and row == b else 0.0)
            + (weights[(batch * _OH * _OW + k) * 4 + 3] if column == r and row == b else 0.0)
        ) if hit else 0.0
        total += (upstream[(batch * _CI + channel) * _OH * _OW + k] * w if hit else 0.0)
    downstream[i] = total


def grid_sample_dx(grid, upstream, downstream):
    i = inx.compute.index(downstream)
    batch = i // (_CI * _IH * _IW)
    channel = (i // (_IH * _IW)) % _CI
    row = (i // _IW) % _IH
    column = i % _IW
    total = 0.0
    for k in range(_OH * _OW):
        gx = grid[(batch * _OH * _OW + k) * 2]
        gy = grid[(batch * _OH * _OW + k) * 2 + 1]
        px = (gx if gx == gx else -1.0) * _X_SCALE + _X_SHIFT
        py = (gy if gy == gy else -1.0) * _Y_SCALE + _Y_SHIFT
        left = int(min(float(_IW - 1), max(0.0, px if px == px else 0.0)))
        top = int(min(float(_IH - 1), max(0.0, py if py == py else 0.0)))
        right = min(_IW - 1, left + 1)
        bottom = min(_IH - 1, top + 1)
        fx = min(_X_LIMIT, max(0.0, px if px == px else 0.0)) - float(left)
        fy = min(_Y_LIMIT, max(0.0, py if py == py else 0.0)) - float(top)
        nearest_x = min(_IW - 1, left + (1 if fx > .5 or (fx == .5 and (left + _PAD) % 2 == 1) else 0))
        nearest_y = min(_IH - 1, top + (1 if fy > .5 or (fy == .5 and (top + _PAD) % 2 == 1) else 0))
        weight_x = (1.0 - fx if column == left else 0.0) + (fx if column == right else 0.0)
        weight_y = (1.0 - fy if row == top else 0.0) + (fy if row == bottom else 0.0)
        weight = weight_x * weight_y if _INTERPOLATE else (1.0 if column == nearest_x and row == nearest_y else 0.0)
        total += (upstream[(batch * _CI + channel) * _OH * _OW + k] * weight if weight != 0.0 else 0.0)
    downstream[i] = total


def grid_sample_dgrid(x, grid, upstream, downstream):
    i = inx.compute.index(downstream)
    batch = i // (_OH * _OW * 2)
    point = i // 2
    gx = grid[point * 2]
    gy = grid[point * 2 + 1]
    px = (gx if gx == gx else -1.0) * _X_SCALE + _X_SHIFT
    py = (gy if gy == gy else -1.0) * _Y_SCALE + _Y_SHIFT
    left = int(min(float(_IW - 1), max(0.0, px if px == px else 0.0)))
    top = int(min(float(_IH - 1), max(0.0, py if py == py else 0.0)))
    right = min(_IW - 1, left + 1)
    bottom = min(_IH - 1, top + 1)
    fx = min(_X_LIMIT, max(0.0, px if px == px else 0.0)) - float(left)
    fy = min(_Y_LIMIT, max(0.0, py if py == py else 0.0)) - float(top)
    active = (((px >= 0.0 if _PAD else px > 0.0) and px < _X_LIMIT) if i % 2 == 0 else
              ((py >= 0.0 if _PAD else py > 0.0) and py < _Y_LIMIT))
    scale = _X_SCALE if i % 2 == 0 else _Y_SCALE
    total = 0.0
    for k in range(_CI):
        base = (batch * _CI + k) * _IH * _IW
        a = x[base + top * _IW + left]
        b = x[base + top * _IW + right]
        c = x[base + bottom * _IW + left]
        d = x[base + bottom * _IW + right]
        derivative = ((b - a) * (1.0 - fy) + (d - c) * fy) if i % 2 == 0 else ((c - a) * (1.0 - fx) + (d - b) * fx)
        total += (upstream[(batch * _CI + k) * _OH * _OW + point % (_OH * _OW)] * derivative * scale
                  if _INTERPOLATE and active else 0.0)
    downstream[i] = total


def scalar_slang_definition(entry_point, source, libraries=()):
    if (type(entry_point) is not str or not entry_point.isascii() or not entry_point.isidentifier()
            or type(source) is not str or not source.strip() or "\0" in source):
        raise ValueError("SlangUnary requires a Slang module source and an ASCII entry point identifier")
    if not libraries:
        return entry_point, source
    names = set()
    modules = []
    for name, path, text in libraries:
        if (type(name) is not str or not name.isascii() or not name.isidentifier()
                or name in ("inx_nn_scalar", "inx_nn_scalar_jvp") or name in names):
            raise ValueError("SlangUnary requires distinct Slang library identifiers")
        if type(path) is not str or type(text) is not str:
            raise ValueError("SlangUnary library definitions require a source path and text")
        names.add(name)
        modules.append((name, path, text))
    return entry_point, source, tuple(sorted(modules))


def _prepare_scalar_slang(function, params, definition, *, jvp, own_deferred_samples):
    if params[0].device != "gpu":
        raise inx.compute.ComputeCapabilityError("SlangUnary requires a GPU tensor; its Slang definition has no CPU implementation")
    declaration = _prepare_work(function, params)
    declaration._scalar_slang = definition, jvp
    declaration.__name__ = declaration.__qualname__ = "SlangUnary JVP" if jvp else "SlangUnary"
    if not jvp:
        _prepare_gpu(declaration, params, own_deferred_samples=own_deferred_samples,
                     autodiff_mode="reverse", gradient_parameters=(0, 1))
    return declaration


def prepare(function, params, *, own_deferred_samples=False, source=None, **facts):
    """Add a model build recipe to the common numerical program contract."""
    if source is None:
        from ._programs import recipe
        definition = facts.get("_SCALAR_SLANG")
        program = (_prepare_work(function, params, **facts) if definition is None
                   else _prepare_scalar_slang(function, params, definition, jvp=facts.get("_SCALAR_SLANG_JVP", False),
                                              own_deferred_samples=own_deferred_samples))
        program._nn_recipe = recipe(function, params, facts)
    else:
        program = source.prepare(function, params, **facts)
    if isinstance(program, inx.compute.Kernel):
        _prepare_gpu_family(program, params, own_deferred_samples=own_deferred_samples)
    return program


def run(program, *params, reverse=False, executable=None):
    if isinstance(program, inx.compute.Kernel):
        arguments, gradients = gpu_arguments(params, reverse=reverse)
        if executable is None:
            inx.compute.launch(program, arguments,
                               autodiff_mode="reverse" if reverse else "none", gradients=gradients)
        else:
            inx.compute._launch_executable(executable, arguments, gradients=gradients)
    else:
        program(*params, begin=0, end=len(params[program.domain_parameter]))


def prepare_reverse(program, params):
    _prepare_gpu(program, params, own_deferred_samples=True,
                 autodiff_mode="reverse", gradient_parameters=(0, 1))


@contextmanager
def stage(device, programs):
    """Synchronous offline boundary over the original recording/FIFO, no new executor."""
    if device == "cpu":
        yield
        return
    from ._tensor import _check_options
    _check_options(None, device, require_unrecorded=True)
    try:
        with inx.compute.recording():
            yield
    except Exception as error:
        for declaration in programs:
            for executable in declaration._executables.values():
                stream = inx.compute._command_streams().get(int(executable.host.identity))
                if stream is not None:
                    inx.compute._fail_command_stream(stream, error)
        raise
    finally:
        inx.compute._finish_kernels(programs)


def release_bindings(values):
    """Completed run values may outlive a stage, but its LRU must not own them."""
    for value in values:
        if value.device == "gpu" and not value.closed:
            inx.compute._discard_buffer_launches(value)
