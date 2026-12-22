"""Static work estimates for scalar Slang calls in managed GPU dispatches."""
from collections import Counter
from graphlib import CycleError, TopologicalSorter
import re
import struct


_OP_ENTRY_POINT = 15
_OP_CAPABILITY = 17
_OP_FUNCTION = 54
_OP_FUNCTION_END = 56
_OP_FUNCTION_CALL = 57
_OP_VARIABLE = 59
_OP_CONTROL_BARRIER = 224
_OP_MEMORY_BARRIER = 225
_OP_LOOP_MERGE = 246
_WORKGROUP_STORAGE = 4
# Scalar Shader capabilities and float controls. Group, ray and cooperative
# capabilities cannot rely on the same independent-row execution contract.
_SCALAR_CAPABILITIES = {1, 9, 10, 11, 22, 39, 4464, 4465, 4466, 4467, 4468}


def _expanded_cost(entry, functions):
    """Count both branch arms and charge every syntactic call site."""
    if entry not in functions or any(callee not in functions for _, calls in functions.values() for callee in calls):
        return 0
    costs = {}
    try:
        order = TopologicalSorter({name: calls for name, (_, calls) in functions.items()}).static_order()
        for name in order:
            local, calls = functions[name]
            costs[name] = local + sum(costs[callee] * sites for callee, sites in calls.items())
    except CycleError:
        return 0
    return costs[entry]


def _spirv_cost(code):
    # Slang emits a Vulkan Shader module. Its loops use OpLoopMerge.
    words = tuple(word for word, in struct.iter_unpack("<I", code))
    entry, function = None, None
    functions = {}
    offset = 5
    while offset < len(words):
        count, opcode = words[offset] >> 16, words[offset] & 0xffff
        if not count or offset + count > len(words):
            return 0
        if opcode == _OP_ENTRY_POINT:
            entry = words[offset + 2]
        elif opcode == _OP_CAPABILITY and words[offset + 1] not in _SCALAR_CAPABILITIES:
            return 0
        elif opcode == _OP_FUNCTION:
            function, cost, calls = words[offset + 2], 0, Counter()
        elif opcode == _OP_FUNCTION_END:
            functions[function] = cost, calls
            function = None
        elif opcode in (_OP_LOOP_MERGE, _OP_CONTROL_BARRIER, _OP_MEMORY_BARRIER):
            return 0
        elif opcode == _OP_VARIABLE and words[offset + 3] == _WORKGROUP_STORAGE:
            return 0
        elif function is not None:
            cost += 1
            if opcode == _OP_FUNCTION_CALL:
                calls[words[offset + 3]] += 1
        offset += count
    return _expanded_cost(entry, functions)


def _wgsl_cost(code, entry):
    # WGSL has no function pointers. Count only source tokens emitted by
    # Slang, excluding its comments and global declarations.
    source = re.sub(r"//[^\n]*|/\*.*?\*/", " ", code.decode("utf-8"), flags=re.S)
    tokens = re.findall(r"\w+|[{}(]", source)
    if {"for", "while", "loop", "workgroup", "workgroupBarrier", "storageBarrier",
        "textureBarrier", "workgroupUniformLoad"}.intersection(tokens):
        return 0
    if any(token.startswith(("subgroup", "quadBroadcast", "quadSwap")) for token in tokens):
        return 0
    functions = {}
    for index, token in enumerate(tokens):
        if token != "fn":
            continue
        name = tokens[index + 1]
        start = tokens.index("{", index + 2) + 1
        depth = 1
        for end in range(start, len(tokens)):
            depth += (tokens[end] == "{") - (tokens[end] == "}")
            if depth == 0:
                functions[name] = tokens[start:end]
                break
    return _expanded_cost(entry, {
        name: (len(body), Counter(a for a, b in zip(body, body[1:]) if b == "(" and a in functions))
        for name, body in functions.items()
    })


def scalar_dispatch_cost(target, code, entry):
    """Return a nonzero static estimate only for acyclic scalar work."""
    if target == "spirv":
        return _spirv_cost(code)
    if target == "wgsl":
        return _wgsl_cost(code, entry)
    return 0
