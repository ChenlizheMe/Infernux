#pragma once

#include "ParticleGpuProgramTypes.h"

namespace infernux::particle
{

struct GpuParticleCullProgramStorage;
struct GpuParticleSortProgramStorage;
struct GpuParticleRibbonProgramStorage;

struct ParticleBuiltinComputePrograms
{
    const GpuParticleSpawnProgramStorage &spawn;
    const GpuParticleBoundsProgramStorage &bounds;
    const GpuParticleMigrationProgramStorage &migration;
    const GpuParticleCullProgramStorage *cull;
    const GpuParticleSortProgramStorage *sort;
    const GpuParticleRibbonProgramStorage *ribbon;
};

[[nodiscard]] INFERNUX_PARTICLE_RUNTIME_API bool
PrepareParticleEmitterCompute(ParticleComputeProgramCache &cache, const GpuParticleEmitterProgram &program,
                              const ParticleBuiltinComputePrograms &builtins, bool usesGraphSpawnLayout,
                              bool supportsFusedUpdate, bool wait = false);

} // namespace infernux::particle
