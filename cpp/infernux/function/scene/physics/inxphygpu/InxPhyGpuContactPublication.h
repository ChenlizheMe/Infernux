// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../PhysicsContactPublication.h"
#include "InxPhyGpuStep.h"

namespace infernux::physics::inxphygpu
{

/// Resolve each reported manifold against the actor and collider identities
/// captured in the accepted world's layout.
[[nodiscard]] PhysicsContactPublication::Frame
DecodeInxPhyGpuContactFrame(const std::vector<InxPhyGpuContactReport> &reports, size_t geometryCount,
                            const std::function<PhysicsContactPublication::Endpoint(uint32_t)> &resolveGeometry,
                            const PhysicsContactPublication::Policy &policy);

[[nodiscard]] PhysicsContactPublication::Frame
DecodeInxPhyGpuContactFrameFast(const std::vector<InxPhyGpuContactReport> &reports, size_t geometryCount,
                                const void *context,
                                PhysicsContactPublication::Surface (*resolveSurface)(const void *, uint32_t),
                                PhysicsContactPublication::Endpoint (*resolveGeometry)(const void *, uint32_t),
                                const PhysicsContactPublication::Policy &policy);

} // namespace infernux::physics::inxphygpu
