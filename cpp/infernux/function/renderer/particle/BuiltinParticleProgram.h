#pragma once

#include <function/renderer/shader/ShaderTargetArchive.h>

extern "C" const void *InfernuxParticleShaderArchive(unsigned program, size_t *size);

namespace infernux::particle
{

enum class BuiltinParticleProgram : unsigned
{
    SortSmall,
    SortGenerate,
    SortHistogram,
    SortScan,
    SortScatter,
    CullReset,
    Cull,
    CullFinalize,
    BoundsPrepare,
    BoundsReset,
    BoundsReduce,
    MigrationReset,
    Migration,
    SpawnAdvance,
    SpawnPrepare,
    RibbonReset,
    RibbonInitialize,
    RibbonHistogram,
    RibbonScan,
    RibbonScatter,
    StateGather,
    Billboard,
    Mesh,
    Ribbon,
    Count
};

inline ShaderTargetCode LoadBuiltinParticleProgram(BuiltinParticleProgram program)
{
    size_t size;
    const auto *bytes = static_cast<const char *>(InfernuxParticleShaderArchive(static_cast<unsigned>(program), &size));
    return DecodeShaderTarget({bytes, size});
}

} // namespace infernux::particle
