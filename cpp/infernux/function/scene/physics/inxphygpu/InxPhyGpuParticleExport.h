// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../PhysicsContactTypes.h"
#include "../PhysicsGpuPoseSource.h"
#include "InxPhyGpuModel.h"
#include <function/renderer/particle/ParticleGpuCollisionScene.h>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/renderer/shader/ShaderProgramCode.h>

namespace infernux
{
class Scene;
}

namespace infernux::physics::inxphygpu
{

struct InxPhyGpuParticleGeometry
{
    std::shared_ptr<rhi::ComputeBuffer> localPoses, shapes, cold;
};

struct InxPhyGpuParticleRow
{
    ModelWords selection, identity, attributes;
    ModelVector halfBounds, boundsCenter, material;
};

struct InxPhyGpuParticleSurface
{
    particle::GpuParticleCollisionRowKey identity;
    InxPhyGpuParticleRow row;
    PhysicsTargetReference target;
    bool isStatic;
};

class InxPhyGpuParticleExport
{
  public:
    struct Source
    {
        InxPhyGpuParticleGeometry geometry;
        PhysicsGpuPoseSource poses;
        const std::vector<InxPhyGpuParticleSurface> &surfaces;
        ContactStreamIdentity identity;
        std::shared_ptr<const void> retained;
    };
    struct Work
    {
        std::shared_ptr<rhi::PreparedComputeBatch> packet;
        [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch> PrepareGrid(rhi::ComputeHost &host);
        [[nodiscard]] std::shared_ptr<particle::GpuParticleCollisionDevicePayload> Finish();
        [[nodiscard]] std::shared_ptr<particle::GpuParticleCollisionDevicePayload>
        TryFinishInline(const rhi::PreparedComputeBatch &batch);
        [[nodiscard]] const std::shared_ptr<particle::GpuParticleCollisionDevicePayload> &Payload() const noexcept
        {
            return payload;
        }

      private:
        friend class InxPhyGpuParticleExport;
        struct CachedInputs;
        std::shared_ptr<particle::GpuParticleCollisionDevicePayload> payload;
        rhi::ComputeDispatchDesc scatter;
        std::shared_ptr<rhi::ComputeBuffer> status;
        std::shared_ptr<rhi::ComputeBuffer> pendingInputs;
        std::shared_ptr<CachedInputs> pendingCacheEntry;
        const InxPhyGpuParticleExport *owner = nullptr;
        std::array<ModelWords, 2> parameters{};
        ModelWords inlineInfo{};
        uint32_t inlineRefCapacity = 0;
        size_t readbackIndex = 0;
        bool completedInline = false;
    };

    InxPhyGpuParticleExport(rhi::ComputeHost &host, ShaderCodeTarget target);
    [[nodiscard]] Work Prepare(rhi::ComputeHost &host, const Source &source, const Scene *scene,
                               const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous,
                               uint64_t revision, std::vector<rhi::ComputeBufferUpdate> updates = {},
                               std::vector<rhi::ComputeDispatchDesc> initialize = {}) const;
    [[nodiscard]] Work PrepareInline(rhi::ComputeHost &host, const Source &source, const Scene *scene,
                                     const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous,
                                     uint64_t revision, uint32_t estimatedGridRefCount,
                                     std::vector<rhi::ComputeBufferUpdate> &updates,
                                     std::vector<rhi::ComputeDispatchDesc> &dispatches,
                                     std::vector<rhi::ComputeBufferRead> &reads,
                                     uint32_t minRefsPerRow = 32u, uint32_t refMultiplier = 4u) const;

  private:
    static constexpr size_t InputCacheSlots = 4;
    [[nodiscard]] std::shared_ptr<Work::CachedInputs>
    FindCachedInputs(const Source &source, const Scene *scene, uint64_t sceneStructureVersion,
                     const std::shared_ptr<const particle::GpuParticleCollisionDevicePayload> &previous) const;
    void StoreCachedInputs(std::shared_ptr<Work::CachedInputs> entry) const;

    std::shared_ptr<rhi::ComputeKernel> m_project, m_count, m_scatter;
    mutable std::array<std::shared_ptr<Work::CachedInputs>, InputCacheSlots> m_cachedInputs;
    mutable size_t m_nextCacheSlot = 0;
};

} // namespace infernux::physics::inxphygpu
