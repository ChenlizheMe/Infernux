"""Portable vectorized C99 code generator for proved CPU range work-items."""

from __future__ import annotations

import ast
import math
from typing import Any

from .kernel_contract import ARRAY_DTYPES
from infernux.jit_hir import _extent_has_domain

_C_ARRAY_TYPES = {
    "array_f32": "float",
    "array_i32": "int32_t",
    "array_u32": "uint32_t",
    "array_i64": "int64_t",
}

_C_SCALAR_TYPES = {
    "float32": "float",
    "int32": "int32_t",
}

_C99_PREAMBLE = """\
#include <math.h>
#include <stdint.h>

#if defined(_WIN32)
#define INX_EXPORT __declspec(dllexport)
#define INX_RESTRICT __restrict
#else
#define INX_EXPORT __attribute__((visibility("default")))
#define INX_RESTRICT __restrict__
#endif

static inline int64_t inx_min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t inx_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
static inline int64_t inx_fdiv_i64(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    return ((r != 0) && ((r < 0) != (b < 0))) ? (q - 1) : q;
}
static inline int64_t inx_fmod_i64(int64_t a, int64_t b) {
    int64_t r = a % b;
    return ((r != 0) && ((r < 0) != (b < 0))) ? (r + b) : r;
}
static inline float inx_fdiv_f32(float a, float b) { return floorf(a / b); }
static inline float inx_fmod_f32(float a, float b) {
    float r = fmodf(a, b);
    return ((r != 0.0f) && ((r < 0.0f) != (b < 0.0f))) ? (r + b) : r;
}
static inline float inx_min_f32(float a, float b) { return (isnan(a)) ? a : (isnan(b) ? b : (a < b ? a : b)); }
static inline float inx_max_f32(float a, float b) { return (isnan(a)) ? a : (isnan(b) ? b : (a > b ? a : b)); }
"""


def _format_f32(val: float) -> str:
    if math.isnan(val):
        return "NAN"
    if math.isinf(val):
        return "INFINITY" if val > 0 else "(-INFINITY)"
    # Round-trip through IEEE float32 hex literal for bit-exact emission
    import struct

    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    if math.isnan(f32):
        return "NAN"
    if math.isinf(f32):
        return "INFINITY" if f32 > 0 else "(-INFINITY)"
    return f"{f32.hex()}f"


def _extent_c_expr(expr: tuple, count_var: str = "n") -> str:
    op = expr[0]
    if op == "c":
        return f"INT64_C({int(expr[1])})"
    if op == "n":
        return count_var
    lhs = _extent_c_expr(expr[1], count_var)
    rhs = _extent_c_expr(expr[2], count_var)
    if op == "add":
        return f"({lhs} + {rhs})"
    if op == "sub":
        return f"({lhs} - {rhs})"
    if op == "mul":
        return f"({lhs} * {rhs})"
    if op == "div":
        return f"inx_fdiv_i64({lhs}, {rhs})"
    if op == "min":
        return f"inx_min_i64({lhs}, {rhs})"
    if op == "max":
        return f"inx_max_i64({lhs}, {rhs})"
    raise ValueError(f"Unsupported extent operator: {op!r}")


class _C99Emitter:
    """Typed AST-to-C99 translator for normalized WorkItem definitions."""

    def __init__(
        self,
        item: Any,
        parameter_names: tuple[str, ...],
        parameter_kinds: tuple[str, ...],
    ) -> None:
        self.item = item
        self.param_names = parameter_names
        self.param_kinds = parameter_kinds
        self.var_types: dict[str, str] = {}
        self.array_elem_types: dict[str, str] = {}
        for name, kind in zip(parameter_names, parameter_kinds):
            if kind in _C_ARRAY_TYPES:
                self.array_elem_types[name] = _C_ARRAY_TYPES[kind]
            else:
                self.var_types[name] = "float" if kind == "float32" else "int64_t"
        self.var_types[item.index_name] = "int64_t"
        self.compile_consts: dict[str, tuple[str, str]] = {}
        # compile_values contains artifact identities, while the normalized AST
        # names frozen values retained in globals_map (including helper captures).
        for cname, cval in item.globals_map.items():
            if isinstance(cval, bool):
                self.compile_consts[cname] = ("int64_t", "1" if cval else "0")
            elif isinstance(cval, int):
                self.compile_consts[cname] = ("int64_t", f"INT64_C({cval})")
            elif isinstance(cval, float):
                self.compile_consts[cname] = ("float", _format_f32(cval))
        self.helpers_by_name: dict[str, ast.FunctionDef] = {h.name: h for h in item.helpers}
        self.emitted_helpers: dict[tuple[str, tuple[str, ...]], tuple[str, str, str]] = {}
        self.local_decls: list[tuple[str, str]] = []
        self._declared: set[str] = set(self.var_types)

    def _declare_local(self, name: str, ctype: str) -> None:
        if name not in self._declared:
            self._declared.add(name)
            self.var_types[name] = ctype
            self.local_decls.append((ctype, name))
        elif self.var_types[name] == "int64_t" and ctype == "float":
            # Promote numeric local if assigned float later
            self.var_types[name] = "float"
            self.local_decls = [(("float" if n == name else t), n) for t, n in self.local_decls]

    @staticmethod
    def _coerce(expr: tuple[str, str], target_type: str) -> str:
        t, code = expr
        if t == target_type:
            return code
        if target_type == "float":
            return f"((float)({code}))"
        if target_type == "int64_t":
            return f"((int64_t)({code}))"
        if target_type == "int32_t":
            return f"((int32_t)({code}))"
        if target_type == "uint32_t":
            return f"((uint32_t)({code}))"
        return code

    def emit_expr(self, node: ast.AST) -> tuple[str, str]:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                return "int", ("1" if val else "0")
            if isinstance(val, int):
                return "int64_t", f"INT64_C({val})"
            if isinstance(val, float):
                return "float", _format_f32(val)
            raise TypeError(f"Unsupported C99 constant: {val!r}")

        if isinstance(node, ast.Name):
            nid = node.id
            if nid in self.var_types:
                return self.var_types[nid], f"_v_{nid}"
            if nid in self.compile_consts:
                return self.compile_consts[nid]
            if nid == "inf":
                return "float", "INFINITY"
            if nid == "nan":
                return "float", "NAN"
            raise TypeError(f"Unbound identifier in C99 emitter: {nid!r}")

        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in ("math", "np"):
                if node.attr == "inf":
                    return "float", "INFINITY"
                if node.attr == "nan":
                    return "float", "NAN"
                if node.attr == "pi":
                    return "float", _format_f32(math.pi)
                if node.attr == "e":
                    return "float", _format_f32(math.e)
            raise TypeError(f"Unsupported attribute in C99 emitter: {ast.dump(node)}")

        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name) or node.value.id not in self.array_elem_types:
                raise TypeError("C99 subscript requires a declared array parameter")
            arr_name = node.value.id
            elem_t = self.array_elem_types[arr_name]
            idx_t, idx_c = self.emit_expr(node.slice)
            if idx_t == "float":
                raise TypeError("Array index must be an integer")
            raw = f"_arr_{arr_name}[{idx_c}]"
            if elem_t == "float":
                return "float", raw
            return "int64_t", f"((int64_t)({raw}))"

        if isinstance(node, ast.UnaryOp):
            ot, oc = self.emit_expr(node.operand)
            if isinstance(node.op, ast.USub):
                return ot, f"(-({oc}))"
            if isinstance(node.op, ast.UAdd):
                return ot, f"(+({oc}))"
            if isinstance(node.op, ast.Not):
                return "int", f"(!({oc}))"
            if isinstance(node.op, ast.Invert):
                return "int64_t", f"(~((int64_t)({oc})))"
            raise TypeError(f"Unsupported unary op: {type(node.op).__name__}")

        if isinstance(node, ast.BoolOp):
            op_str = " && " if isinstance(node.op, ast.And) else " || "
            parts = [f"({self.emit_expr(v)[1]})" for v in node.values]
            return "int", "(" + op_str.join(parts) + ")"

        if isinstance(node, ast.Compare):
            left_e = self.emit_expr(node.left)
            terms: list[str] = []
            cur_l = left_e
            for op, comp in zip(node.ops, node.comparators):
                cur_r = self.emit_expr(comp)
                use_f = cur_l[0] == "float" or cur_r[0] == "float"
                lc = self._coerce(cur_l, "float" if use_f else "int64_t")
                rc = self._coerce(cur_r, "float" if use_f else "int64_t")
                sym = {
                    ast.Eq: "==",
                    ast.NotEq: "!=",
                    ast.Lt: "<",
                    ast.LtE: "<=",
                    ast.Gt: ">",
                    ast.GtE: ">=",
                }[type(op)]
                terms.append(f"({lc} {sym} {rc})")
                cur_l = cur_r
            return "int", ("(" + " && ".join(terms) + ")" if len(terms) > 1 else terms[0])

        if isinstance(node, ast.IfExp):
            _, tc = self.emit_expr(node.test)
            bt = self.emit_expr(node.body)
            ot = self.emit_expr(node.orelse)
            res_t = "float" if (bt[0] == "float" or ot[0] == "float") else "int64_t"
            return res_t, f"(({tc}) ? {self._coerce(bt, res_t)} : {self._coerce(ot, res_t)})"

        if isinstance(node, ast.BinOp):
            le = self.emit_expr(node.left)
            re_ = self.emit_expr(node.right)
            if isinstance(node.op, ast.Div):
                return "float", f"({self._coerce(le, 'float')} / {self._coerce(re_, 'float')})"
            is_f = le[0] == "float" or re_[0] == "float"
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                li = self._coerce(le, "int64_t")
                ri = self._coerce(re_, "int64_t")
                bop = {
                    ast.BitAnd: "&",
                    ast.BitOr: "|",
                    ast.BitXor: "^",
                    ast.LShift: "<<",
                    ast.RShift: ">>",
                }[type(node.op)]
                return "int64_t", f"({li} {bop} {ri})"
            ct = "float" if is_f else "int64_t"
            lc = self._coerce(le, ct)
            rc = self._coerce(re_, ct)
            if isinstance(node.op, ast.Add):
                return ct, f"({lc} + {rc})"
            if isinstance(node.op, ast.Sub):
                return ct, f"({lc} - {rc})"
            if isinstance(node.op, ast.Mult):
                return ct, f"({lc} * {rc})"
            if isinstance(node.op, ast.FloorDiv):
                return ct, (f"inx_fdiv_f32({lc}, {rc})" if is_f else f"inx_fdiv_i64({lc}, {rc})")
            if isinstance(node.op, ast.Mod):
                return ct, (f"inx_fmod_f32({lc}, {rc})" if is_f else f"inx_fmod_i64({lc}, {rc})")
            if isinstance(node.op, ast.Pow):
                return "float", f"powf({self._coerce(le, 'float')}, {self._coerce(re_, 'float')})"
            raise TypeError(f"Unsupported binary op: {type(node.op).__name__}")

        if isinstance(node, ast.Call):
            args_e = [self.emit_expr(a) for a in node.args]
            fn_name = self._call_name(node.func)
            if fn_name in ("float", "np.float32"):
                return "float", self._coerce(args_e[0], "float")
            if fn_name in ("int", "np.int32", "np.int64"):
                return "int64_t", self._coerce(args_e[0], "int64_t")
            if fn_name == "abs":
                if args_e[0][0] == "float":
                    return "float", f"fabsf({args_e[0][1]})"
                return "int64_t", f"({args_e[0][1]} < 0 ? -({args_e[0][1]}) : ({args_e[0][1]}))"
            if fn_name == "min":
                is_f = any(a[0] == "float" for a in args_e)
                ct = "float" if is_f else "int64_t"
                acc = self._coerce(args_e[0], ct)
                for nxt in args_e[1:]:
                    nc = self._coerce(nxt, ct)
                    acc = f"inx_min_f32({acc}, {nc})" if is_f else f"inx_min_i64({acc}, {nc})"
                return ct, acc
            if fn_name == "max":
                is_f = any(a[0] == "float" for a in args_e)
                ct = "float" if is_f else "int64_t"
                acc = self._coerce(args_e[0], ct)
                for nxt in args_e[1:]:
                    nc = self._coerce(nxt, ct)
                    acc = f"inx_max_f32({acc}, {nc})" if is_f else f"inx_max_i64({acc}, {nc})"
                return ct, acc
            math_f1 = {
                "math.sqrt": "sqrtf",
                "math.exp": "expf",
                "math.log": "logf",
                "math.sin": "sinf",
                "math.cos": "cosf",
                "math.tanh": "tanhf",
                "math.erf": "erff",
                "math.floor": "floorf",
                "math.ceil": "ceilf",
                "math.fabs": "fabsf",
                "sqrt": "sqrtf",
                "exp": "expf",
                "log": "logf",
                "sin": "sinf",
                "cos": "cosf",
                "tanh": "tanhf",
                "erf": "erff",
                "floor": "floorf",
                "ceil": "ceilf",
            }
            if fn_name in math_f1 and len(args_e) == 1:
                return "float", f"{math_f1[fn_name]}({self._coerce(args_e[0], 'float')})"
            if fn_name in ("math.isnan", "isnan") and len(args_e) == 1:
                return "int", f"(isnan({self._coerce(args_e[0], 'float')}) ? 1 : 0)"
            if fn_name in ("math.isinf", "isinf") and len(args_e) == 1:
                return "int", f"(isinf({self._coerce(args_e[0], 'float')}) ? 1 : 0)"
            if fn_name in ("math.atan2", "atan2") and len(args_e) == 2:
                return "float", f"atan2f({self._coerce(args_e[0], 'float')}, {self._coerce(args_e[1], 'float')})"
            if fn_name in ("math.pow", "pow") and len(args_e) == 2:
                return "float", f"powf({self._coerce(args_e[0], 'float')}, {self._coerce(args_e[1], 'float')})"
            if fn_name in self.helpers_by_name:
                return self._emit_helper_call(self.helpers_by_name[fn_name], args_e)
            raise TypeError(f"Unsupported C99 call: {fn_name!r}")

        raise TypeError(f"Unsupported AST expression in C99 emitter: {type(node).__name__}")

    @staticmethod
    def _call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return f"{func.value.id}.{func.attr}"
        return ""

    def _emit_helper_call(
        self, helper: ast.FunctionDef, args_e: list[tuple[str, str]]
    ) -> tuple[str, str]:
        arg_types = tuple("float" if t == "float" else "int64_t" for t, _ in args_e)
        key = (helper.name, arg_types)
        if key not in self.emitted_helpers:
            sub = _C99Emitter(self.item, (), ())
            sub.compile_consts = dict(self.compile_consts)
            sub.helpers_by_name = self.helpers_by_name
            sub.emitted_helpers = self.emitted_helpers
            sub.var_types = {}
            sub._declared = set()
            pnames = [a.arg for a in (*helper.args.posonlyargs, *helper.args.args)]
            for pn, pt in zip(pnames, arg_types):
                sub.var_types[pn] = pt
                sub._declared.add(pn)
            body_lines, ret_t = sub._emit_helper_body(helper.body)
            cname = f"_inx_hlp_{helper.name}_{len(self.emitted_helpers)}"
            params_sig = ", ".join(f"{pt} _v_{pn}" for pn, pt in zip(pnames, arg_types)) or "void"
            decls = [f"    {lt} _v_{ln} = 0;" for lt, ln in sub.local_decls]
            helper_src = "\n".join([f"static inline {ret_t} {cname}({params_sig}) {{", *decls, *body_lines, "}"])
            self.emitted_helpers[key] = (cname, ret_t, helper_src)
        cname, ret_t, _ = self.emitted_helpers[key]
        call_args = ", ".join(self._coerce(ae, pt) for ae, pt in zip(args_e, arg_types))
        return ret_t, f"{cname}({call_args})"

    def _emit_helper_body(self, stmts: list[ast.stmt]) -> tuple[list[str], str]:
        lines: list[str] = []
        ret_type = "float"
        for st in stmts:
            if isinstance(st, ast.Return) and st.value is not None:
                rt, rc = self.emit_expr(st.value)
                ret_type = "float" if rt == "float" else "int64_t"
                lines.append(f"    return {self._coerce((rt, rc), ret_type)};")
            else:
                lines.extend(self.emit_stmt(st, indent="    "))
        return lines, ret_type

    def emit_stmt(self, stmt: ast.stmt, *, indent: str = "        ") -> list[str]:
        if isinstance(stmt, ast.Pass):
            return []
        if isinstance(stmt, ast.Continue):
            return [f"{indent}continue;"]
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise TypeError("C99 emitter requires single-target assignments")
            target = stmt.targets[0]
            vt, vc = self.emit_expr(stmt.value)
            if isinstance(target, ast.Name):
                ctype = "float" if vt == "float" else "int64_t"
                self._declare_local(target.id, ctype)
                dst_t = self.var_types[target.id]
                return [f"{indent}_v_{target.id} = {self._coerce((vt, vc), dst_t)};"]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                arr_name = target.value.id
                elem_t = self.array_elem_types[arr_name]
                _, idx_c = self.emit_expr(target.slice)
                return [f"{indent}_arr_{arr_name}[{idx_c}] = {self._coerce((vt, vc), elem_t)};"]
            raise TypeError(f"Unsupported assignment target: {ast.dump(target)}")

        if isinstance(stmt, ast.AugAssign):
            target = stmt.target
            if isinstance(target, ast.Name):
                synthetic = ast.BinOp(left=ast.Name(id=target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                vt, vc = self.emit_expr(synthetic)
                ctype = "float" if vt == "float" else "int64_t"
                self._declare_local(target.id, ctype)
                dst_t = self.var_types[target.id]
                return [f"{indent}_v_{target.id} = {self._coerce((vt, vc), dst_t)};"]
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                arr_name = target.value.id
                elem_t = self.array_elem_types[arr_name]
                _, idx_c = self.emit_expr(target.slice)
                load_sub = ast.Subscript(value=ast.Name(id=arr_name, ctx=ast.Load()), slice=target.slice, ctx=ast.Load())
                vt, vc = self.emit_expr(ast.BinOp(left=load_sub, op=stmt.op, right=stmt.value))
                return [f"{indent}_arr_{arr_name}[{idx_c}] = {self._coerce((vt, vc), elem_t)};"]
            raise TypeError(f"Unsupported augmented assignment: {ast.dump(stmt)}")

        if isinstance(stmt, ast.If):
            _, tc = self.emit_expr(stmt.test)
            out = [f"{indent}if ({tc}) {{"]
            for b in stmt.body:
                out.extend(self.emit_stmt(b, indent=indent + "    "))
            if stmt.orelse:
                out.append(f"{indent}}} else {{")
                for o in stmt.orelse:
                    out.extend(self.emit_stmt(o, indent=indent + "    "))
            out.append(f"{indent}}}")
            return out

        if isinstance(stmt, ast.For):
            if (
                not isinstance(stmt.target, ast.Name)
                or not isinstance(stmt.iter, ast.Call)
                or not isinstance(stmt.iter.func, ast.Name)
                or stmt.iter.func.id != "range"
            ):
                raise TypeError("C99 emitter requires range(...) for-loops")
            loop_var = stmt.target.id
            self._declare_local(loop_var, "int64_t")
            rargs = stmt.iter.args
            if len(rargs) == 1:
                start_c = "INT64_C(0)"
                stop_c = self._coerce(self.emit_expr(rargs[0]), "int64_t")
                step_c = "INT64_C(1)"
                step_pos = True
            elif len(rargs) == 2:
                start_c = self._coerce(self.emit_expr(rargs[0]), "int64_t")
                stop_c = self._coerce(self.emit_expr(rargs[1]), "int64_t")
                step_c = "INT64_C(1)"
                step_pos = True
            elif len(rargs) == 3:
                start_c = self._coerce(self.emit_expr(rargs[0]), "int64_t")
                stop_c = self._coerce(self.emit_expr(rargs[1]), "int64_t")
                step_e = self.emit_expr(rargs[2])
                step_c = self._coerce(step_e, "int64_t")
                step_pos = not step_c.startswith("(-") and "INT64_C(-" not in step_c
            else:
                raise TypeError("Invalid range() arity")
            cmp_op = "<" if step_pos else ">"
            out = [f"{indent}for (_v_{loop_var} = {start_c}; _v_{loop_var} {cmp_op} {stop_c}; _v_{loop_var} += {step_c}) {{"]
            for b in stmt.body:
                out.extend(self.emit_stmt(b, indent=indent + "    "))
            out.append(f"{indent}}}")
            return out

        raise TypeError(f"Unsupported statement in C99 emitter: {type(stmt).__name__}")


def emit_c99_range_function(
    item: Any,
    parameter_names: tuple[str, ...],
    parameter_kinds: tuple[str, ...],
    plan: Any,
    symbol: str,
) -> tuple[list[str], str]:
    """Emit one C99 range function matching ``NativeCpuProgram`` ABI plus any helper functions."""
    emitter = _C99Emitter(item, parameter_names, parameter_kinds)
    body_lines: list[str] = []
    for st in item.definition.body:
        body_lines.extend(emitter.emit_stmt(st, indent="        "))

    lines: list[str] = [
        f"INX_EXPORT int32_t {symbol}(void *const *slots, const int32_t *lengths, int32_t count, int32_t begin, int32_t end) {{",
        "    if (count < 0 || begin < 0 || begin > end || end > count) return 1;",
        "    const int64_t n = (int64_t)count;",
    ]
    for extent in plan.resource_extents:
        pidx = extent.parameter
        lines.append(f"    if (lengths[{pidx}] < 0) return 1;")
        if extent.exact_domain:
            lines.append(f"    if ((int64_t)lengths[{pidx}] != n) return 1;")
        for low, high in extent.bounds:
            lo_c = _extent_c_expr(low, "n")
            hi_c = _extent_c_expr(high, "n")
            lines.append(f"    if (n > 0 && ({lo_c} < 0 || {lo_c} > {hi_c} || {hi_c} > INT64_C(2147483647))) return 1;")
        for upper in extent.upper_indices:
            req_c = f"({_extent_c_expr(upper, 'n')} + 1)"
            if _extent_has_domain(upper):
                lines.append(f"    if (n > 0 && (int64_t)lengths[{pidx}] < {req_c}) return 1;")
            else:
                lines.append(f"    if ((int64_t)lengths[{pidx}] < {req_c}) return 1;")

    for idx, kind in enumerate(parameter_kinds):
        if kind not in ARRAY_DTYPES:
            lines.append(f"    if (lengths[{idx}] != 1) return 1;")
    lines.append("    if (begin == end) return 0;")

    outputs_set = set(plan.outputs)
    for idx, (pname, kind) in enumerate(zip(parameter_names, parameter_kinds)):
        if kind in _C_ARRAY_TYPES:
            ct = _C_ARRAY_TYPES[kind]
            qual = "" if pname in outputs_set else "const "
            lines.append(f"    {qual}{ct} *INX_RESTRICT _arr_{pname} = ({qual}{ct} *)slots[{idx}];")
        elif kind == "float32":
            lines.append(f"    const float _v_{pname} = *(const float *)slots[{idx}];")
        else:
            lines.append(f"    const int64_t _v_{pname} = (int64_t)(*(const int32_t *)slots[{idx}]);")

    if plan.inner_range is not None:
        ctrl = plan.inner_range
        bp = f"_v_{parameter_names[ctrl.begin_parameter]}"
        ep = f"_v_{parameter_names[ctrl.end_parameter]}"
        cnt = f"INT64_C({ctrl.count})"
        lines.append(f"    if (!({bp} >= 0 && {bp} < {ep} && {ep} <= {cnt})) return 1;")
        if ctrl.kind == "initial":
            lines.append(f"    if ({bp} != 0 || {ep} >= {cnt}) return 1;")
        elif ctrl.kind == "resume":
            lines.append(f"    if ({bp} <= 0 || {ep} >= {cnt}) return 1;")
        elif ctrl.kind == "final":
            lines.append(f"    if ({bp} <= 0 || {ep} != {cnt}) return 1;")

    lines.append("#if defined(__clang__)")
    lines.append("    #pragma clang loop vectorize(enable)")
    lines.append("#elif defined(_MSC_VER)")
    lines.append("    __pragma(loop(ivdep))")
    lines.append("#endif")
    idx_name = item.index_name
    lines.append(f"    for (int64_t _v_{idx_name} = (int64_t)begin; _v_{idx_name} < (int64_t)end; ++_v_{idx_name}) {{")
    for lt, ln in emitter.local_decls:
        if ln != idx_name:
            lines.append(f"        {lt} _v_{ln} = 0;")
    lines.extend(body_lines)
    lines.append("    }")
    lines.append("    return 0;")
    lines.append("}")

    helpers = [h_src for _, _, h_src in emitter.emitted_helpers.values()]
    return helpers, "\n".join(lines)


def emit_c99_translation_unit(entries: list[tuple[str, Any]]) -> str:
    """Emit one self-contained C99 translation unit for ``[(symbol, CpuRangeProgram), ...]``."""
    parts = [_C99_PREAMBLE]
    seen_helpers: set[str] = set()
    funcs: list[str] = []
    for symbol, program in entries:
        item = getattr(program, "_work_item", None)
        if item is None:
            raise TypeError(f"CPU program '{symbol}' does not retain a normalized WorkItem for C99 lowering")
        helpers, fn_src = emit_c99_range_function(
            item,
            program.parameter_names,
            program.parameter_kinds,
            program.continuation_plan,
            symbol,
        )
        for h in helpers:
            if h not in seen_helpers:
                seen_helpers.add(h)
                parts.append(h)
        funcs.append(fn_src)
    parts.extend(funcs)
    return "\n\n".join(parts) + "\n"
