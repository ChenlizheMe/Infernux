// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <function/renderer/rhi/RhiComputeKernel.h>

namespace infernux::physics::inxphygpu
{

struct InxPhyGpuConstraintTape;

struct PreparedConstraintAdjoint
{
    std::shared_ptr<rhi::PreparedComputeBatch> batch;
    std::shared_ptr<rhi::ComputeBuffer> forceGradient;
    std::shared_ptr<rhi::ComputeBuffer> referenceGradient;
    std::shared_ptr<rhi::ComputeBuffer> diagnostics;
};

[[nodiscard]] PreparedConstraintAdjoint
PrepareConstraintAdjoint(rhi::ComputeHost &host, const InxPhyGpuConstraintTape &tape, uint32_t world, uint32_t substep,
                         const std::shared_ptr<rhi::ComputeBuffer> &seed, uint32_t iterations, float tolerance);

} // namespace infernux::physics::inxphygpu
