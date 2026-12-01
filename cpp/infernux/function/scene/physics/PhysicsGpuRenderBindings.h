#pragma once

#include "PhysicsBodyState.h"
#include "PhysicsECSStore.h"
#include "PhysicsGpuPoseSource.h"
#include "inxphygpu/render_pose_layout.slang"
#include <function/renderer/rhi/RhiSubmission.h>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace infernux
{
class RuntimeWorld;
class PhysicsGpuRenderPoses;
struct PhysicsGpuRenderPoseBatch;
struct PhysicsGpuRenderPoseOutput;
namespace physics::inxphygpu
{
struct InxPhyGpuSceneLayout;
}
namespace rhi
{
class ComputeHost;
class PreparedComputeBatch;
struct ComputeBufferUpdate;
struct ComputeDispatchDesc;
struct ComputeBufferRead;
} // namespace rhi

struct PhysicsGpuMotionBinding
{
    PhysicsGpuBodyPoseBinding pose;
    uint64_t shapeRevision = 0;
    float inverseMass = 0;
    glm::vec3 inverseInertia{0.0f};
    glm::quat inertiaFrame{1.0f, 0.0f, 0.0f, 0.0f};
    uint32_t frozenTranslation = 0, frozenRotation = 0;
};

struct PhysicsGpuMotionExport
{
    PhysicsGpuPoseSource poses;
    std::vector<PhysicsGpuMotionBinding> bodies;
};

/// Reads only the selected channels of frozen body rows. Mass, lock axes and
/// shape identity belong to the same accepted author record as the motion.
struct PhysicsGpuMotionRead
{
    using Word = std::array<float, 4>;
    std::shared_ptr<rhi::PreparedComputeBatch> packet;

    [[nodiscard]] static PhysicsGpuMotionRead Prepare(rhi::ComputeHost &host, const PhysicsGpuPoseSource &source,
                                                      std::vector<PhysicsGpuMotionBinding> selected,
                                                      PhysicsStateFields fields, bool includeActivity = false,
                                                      const PhysicsGpuRenderPoses *packer = nullptr);
    [[nodiscard]] static PhysicsGpuMotionRead
    Append(const PhysicsGpuPoseSource &source, std::vector<PhysicsGpuMotionBinding> selected, PhysicsStateFields fields,
           bool includeActivity, const PhysicsGpuRenderPoses *packer, std::vector<rhi::ComputeBufferUpdate> &updates,
           std::vector<rhi::ComputeDispatchDesc> &dispatches, std::vector<rhi::ComputeBufferRead> &reads,
           const std::shared_ptr<rhi::ComputeBuffer> &fixedStatus = {});
    [[nodiscard]] bool Empty() const noexcept
    {
        return m_selected.empty();
    }
    /// Activity is available whenever preparation selected the center-of-mass lane.
    [[nodiscard]] std::vector<PhysicsBodyMotionState> Read(std::vector<bool> *sleeping = nullptr) const;
    [[nodiscard]] bool PacksFixedStatus() const noexcept
    {
        return m_packsFixedStatus;
    }
    void ReadWords(const rhi::PreparedComputeBatch *source, std::vector<Word> &raw) const;
    [[nodiscard]] std::vector<PhysicsBodyMotionState> Decode(const std::vector<Word> &raw,
                                                             std::vector<bool> *sleeping = nullptr) const;

  private:
    PhysicsStateFields m_fields = PhysicsStateFields::None;
    std::vector<PhysicsGpuMotionBinding> m_selected;
    std::vector<uint32_t> m_rows;
    std::array<uint8_t, PhysicsGpuPoseSource::RowWords> m_laneOffsets{};
    std::vector<size_t> m_transferWords;
    uint8_t m_rowWords = 0;
    size_t m_uniqueRows = 0;
    bool m_packsFixedStatus = false;
};

struct PhysicsGpuRenderPoseInputs
{
    std::vector<physics::gpu_render::PoseNode> nodes;
    std::vector<physics::gpu_render::PoseBinding> bindings;
};

class PhysicsGpuRenderBindings final
{
  public:
    struct Snapshot;
    using SnapshotPtr = std::shared_ptr<const Snapshot>;
    using ResolveBody = std::function<std::optional<PhysicsGpuBodyPoseBinding>(PhysicsActorHandle, uint32_t bodyId)>;
    struct Prepared
    {
      private:
        friend class PhysicsGpuRenderBindings;
        PhysicsGpuRenderPoseInputs poses;
        struct Target
        {
            size_t renderer = 0;
            PhysicsActorHandle actor;
            uint32_t bodyId = UINT32_MAX;
            uint64_t continuity = 0;
        };
        SnapshotPtr snapshot;
        std::vector<Target> targets;
    };

    struct Export
    {
      private:
        friend class PhysicsGpuRenderBindings;
        std::shared_ptr<const Prepared> bindings;
        uint32_t firstOutput = 0;
        std::shared_ptr<rhi::ComputeBuffer> models, bounds;
        std::optional<rhi::SubmissionTicket> producer{};
        std::shared_ptr<const void> sliceLease{};
    };

    PhysicsGpuRenderBindings();
    ~PhysicsGpuRenderBindings();
    PhysicsGpuRenderBindings(const PhysicsGpuRenderBindings &) = delete;
    PhysicsGpuRenderBindings &operator=(const PhysicsGpuRenderBindings &) = delete;

    /// Capture at the logical job's author boundary. Ordinary local channels
    /// come directly from CPU storage; physics frame-cache world channels are
    /// resolved through cached local getters without acquiring GPU samples.
    [[nodiscard]] SnapshotPtr Capture(RuntimeWorld &world, uint64_t bodyIdentityRevision, bool reuseAccepted) const;
    [[nodiscard]] bool NeedsExport(const Snapshot &snapshot, uint64_t numericalGeneration) const;
    /// Resolves accepted actor identities and COMs against the captured author
    /// hierarchy. Never reads newer Transform values while preparing GPU work.
    [[nodiscard]] Export PrepareExport(SnapshotPtr snapshot,
                                       const std::shared_ptr<const physics::inxphygpu::InxPhyGpuSceneLayout> &layout,
                                       const ResolveBody &resolve) const;
    /// Body rows in all exports address the same immutable publication.
    [[nodiscard]] static PhysicsGpuRenderPoseBatch PrepareDeviceExports(const PhysicsGpuPoseSource &source,
                                                                        const std::vector<Export *> &exports,
                                                                        const PhysicsGpuRenderPoses &program);
    /// Seal only after the shared export receipt. Each world keeps its own output range.
    static void SealDeviceExports(const std::vector<Export *> &exports, const PhysicsGpuRenderPoseOutput &completed,
                                  std::optional<rhi::SubmissionTicket> producer = std::nullopt);

    /// Called only for the completed export packet, including an empty mapping.
    /// Each renderer selects a row in its world's shared published pose range.
    /// A previously accepted mapping can be reused while its author revisions match.
    /// False retains the previous automatic generation when live author
    /// metadata no longer matches. Manual and retired targets leave this set.
    [[nodiscard]] bool Publish(const Export &output, uint64_t numericalGeneration, bool authorUnchanged,
                               bool *reboundTargets = nullptr);
    /// World calls this for teleport/reset, independently of ordinary ticks.
    void MarkDiscontinuity(uint32_t bodyId);
    void RetireBody(uint32_t bodyId) noexcept;
    /// Stop/retirement clears only bindings still owned by this producer.
    void Clear() noexcept;

  private:
    [[nodiscard]] Prepared Prepare(SnapshotPtr snapshot, const ResolveBody &resolve) const;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace infernux
