#pragma once

#include "SlangCompiler.h"

namespace infernux
{

// Hardware-gated cooperative vector helpers for small in-shader MLP evaluation.
// Callers must verify device cooperative_vector_fp16 support before compiling
// shaders that import this module on SPIR-V targets.
inline const ShaderSourceModule &GetSlangNeuralCoopVecModule()
{
    static const ShaderSourceModule module{"inx_neural_coopvec", "<infernux/shader/neural_coopvec>", R"slang(
namespace inx_neural_coopvec
{
[ForceInline]
[require(spirv, spvCooperativeVectorNV)]
public CoopVec<half, OutDim> linear_fp16<let OutDim : int, let InDim : int>(
    CoopVec<half, InDim> input,
    StructuredBuffer<uint> weightsPackedFp16,
    int matrixByteOffset)
{
    return coopVecMatMul<half, OutDim, InDim, half>(
        input,
        CoopVecComponentType.Float16,
        weightsPackedFp16,
        matrixByteOffset,
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.RowMajor,
        false,
        uint(InDim * 2));
}

[ForceInline]
[require(spirv, spvCooperativeVectorNV)]
public CoopVec<half, Dim> relu<let Dim : int>(CoopVec<half, Dim> x)
{
    CoopVec<half, Dim> result;
    [ForceUnroll]
    for (int i = 0; i < Dim; ++i)
        result[i] = max(x[i], half(0.0));
    return result;
}
}
)slang"};
    return module;
}

} // namespace infernux
