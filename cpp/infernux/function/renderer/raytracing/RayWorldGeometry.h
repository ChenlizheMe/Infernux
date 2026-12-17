#pragma once

#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <function/renderer/rhi/RhiSubmission.h>

#include <memory>
#include <string>
#include <vector>

namespace infernux
{
class RenderWorldFrame;
namespace rhi
{
class BufferResource;
class ComputeQueue;
class Device;
} // namespace rhi

namespace raytracing
{
class RayDeformationProgram;
class RayDeformation;
class RayWorldGeometryPublication;
class RayWorldGeometryBuild;

struct RayWorldGeometryBinding
{
    std::shared_ptr<const rhi::BufferResource> buffer;
    std::shared_ptr<const rhi::BufferResource> meshes;
    bool pending = false;
    uint32_t visibilitySerial = 0;
    uint64_t visibilityLighting = 0;
    rhi::SubmissionTicket producer;
};

[[nodiscard]] rhi::SubmissionTicket
RayGeometryProducer(const std::shared_ptr<const RayWorldGeometryPublication> &publication) noexcept;
[[nodiscard]] bool IsRayGeometryReady(const std::shared_ptr<const RayWorldGeometryPublication> &publication) noexcept;
[[nodiscard]] std::string RayGeometryProgress(const std::shared_ptr<const RayWorldGeometryPublication> &publication);

/// Device-local presentation of immutable World geometry requested by a view.
/// All request, upload and publication operations run on the frame owner.
class RayWorldGeometry final
{
  public:
    RayWorldGeometry(FrameWorkOwner &owner, rhi::Device &device, rhi::ComputeQueue &queue);
    ~RayWorldGeometry();

    [[nodiscard]] RayWorldGeometryBinding Acquire(const std::shared_ptr<const RenderWorldFrame> &world,
                                                  std::shared_ptr<const RayWorldGeometryPublication> &publication);

    [[nodiscard]] FrameWorkOwner::SourceId PreparationSource() const noexcept
    {
        return m_source;
    }

    [[nodiscard]] std::string
    DescribePreparation(const std::shared_ptr<const RayWorldGeometryPublication> &publication) const;

  private:
    bool TryPublishPoseOnlyInstances(const std::shared_ptr<RayWorldGeometryPublication> &publication,
                                     const RayWorldGeometryPublication *poseBasis);
    bool TryPublishInlineInstances(const std::shared_ptr<RayWorldGeometryPublication> &publication);
    bool SubmitDeformation(RayWorldGeometryBuild &build, RayWorldGeometryPublication &publication);
    void Observe();
    void CollectReceipt();
    RayDeformationProgram &PrepareDeformationProgram();
    [[nodiscard]] FrameWorkFacts Describe();
    bool Advance(bool gpu);
    [[nodiscard]] std::shared_ptr<RayWorldGeometryPublication> FindPending() const;

    FrameWorkOwner &m_owner;
    rhi::Device &m_device;
    rhi::ComputeQueue &m_queue;
    FrameWorkOwner::SourceId m_source = 0;
    std::vector<std::weak_ptr<RayWorldGeometryPublication>> m_publications;
    std::shared_ptr<RayWorldGeometryBuild> m_active;
    std::shared_ptr<const rhi::BufferResource> m_unavailableBuffer, m_emptyMeshBuffer;
    std::shared_ptr<RayDeformationProgram> m_deformationProgram;
    struct PendingDeformation
    {
        std::shared_ptr<RayDeformation> job;
        uint64_t opportunity;
        uint64_t gpuGrant;
        uint64_t transferGrant;
    };
    std::vector<PendingDeformation> m_deformations;
    uint64_t m_deformationNanoseconds = 0;
    JobHandle m_job;
    FrameWorkResource m_workResource = FrameWorkResource::Cpu;
    uint64_t m_submittedOpportunity = 0;
    uint64_t m_workGrant = 0;
};
} // namespace raytracing
} // namespace infernux
