#pragma once

#include "PhysicsDeviceQueryOutput.h"
#include "PhysicsGpuPoseSource.h"
#include "inxphygpu/render_pose_layout.slang"
#include <array>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/renderer/shader/ShaderProgramCode.h>

namespace infernux
{
struct PhysicsGpuMotionExport;
struct PhysicsGpuRenderPoseInputs;

struct PhysicsGpuRenderPoseOutput
{
    /// Float32 buffers: four model columns and two world AABB records per mesh.
    std::shared_ptr<rhi::ComputeBuffer> models;
    std::shared_ptr<rhi::ComputeBuffer> bounds;
    uint32_t firstOutput = 0;
    std::shared_ptr<const void> sliceLease{};
};

struct PhysicsGpuRenderPoseBatch
{
    std::vector<rhi::ComputeBufferUpdate> uploads;
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    std::shared_ptr<PhysicsGpuRenderPoseOutput> output;
};

/// Topological node levels and a final mesh dispatch share one immutable state. The
/// caller supplies generated author bindings and publishes RenderPoseBuffer
/// only after its owning scene reaches the corresponding complete boundary.
/// Compilation, submission, budgets and retirement remain shared engine work.
class PhysicsGpuRenderPoses final
{
  public:
    PhysicsGpuRenderPoses(rhi::ComputeHost &host, const ShaderTargetCode &target);

    /// Prepare only: no submission, wait or state readback. Generated nodes
    /// contain finite author affine data and authored quaternion products;
    /// signed/zero scales are valid. This boundary checks snapshot ownership,
    /// sizes and bounded node/index domains, not dynamic GPU numerical state.
    /// The input is either a frozen state or the body-state writer earlier in
    /// the same ordered compute batch. Empty bindings allocate no output.
    [[nodiscard]] PhysicsGpuRenderPoseBatch
    Prepare(const PhysicsGpuPoseSource &source,
            const std::vector<std::shared_ptr<const PhysicsGpuRenderPoseInputs>> &inputs) const;

    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareMotion(const PhysicsGpuMotionExport &source, const std::vector<PhysicsDeviceQueryOutput> &outputs,
                  const std::vector<size_t> &scatter = {}) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareBoxes(const PhysicsGpuBoxExport &source, const std::vector<PhysicsDeviceQueryOutput> &outputs,
                 const std::vector<size_t> &scatter = {}) const;
    void AppendMotionReadback(const PhysicsGpuPoseSource &source, const std::vector<uint32_t> &rows, uint32_t mask,
                              uint32_t lanes, std::vector<rhi::ComputeBufferUpdate> &updates,
                              std::vector<rhi::ComputeDispatchDesc> &dispatches,
                              std::vector<rhi::ComputeBufferRead> &reads,
                              const std::shared_ptr<rhi::ComputeBuffer> &fixedStatus) const;

  private:
    struct Entry
    {
        std::shared_ptr<rhi::ComputeKernel> kernel;
        std::vector<uint8_t> ports;
    };
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareFields(const Entry &entry, const PhysicsGpuPoseSource &source, std::vector<uint32_t> packed, uint32_t stride,
                  const std::vector<PhysicsDeviceQueryOutput> &outputs, const std::vector<size_t> &scatter) const;
    struct InputCache
    {
        std::vector<uint8_t> bytes;
        std::shared_ptr<rhi::ComputeBuffer> buffer;

        void Set(const void *data, size_t byteSize);
    };
    struct Layout
    {
        std::vector<std::weak_ptr<const PhysicsGpuRenderPoseInputs>> inputs;
        std::vector<std::array<uint32_t, 2>> levels;
        uint32_t bodyCount = 0, nodeCount = 0, bindingCount = 0;
    };
    void PrepareLayout(const std::vector<std::shared_ptr<const PhysicsGpuRenderPoseInputs>> &inputs,
                       uint32_t bodyCount) const;
    rhi::ComputeHost m_host;
    Entry m_nodes, m_meshes, m_motion, m_box, m_motionReadback, m_fixedMotionReadback;
    mutable InputCache m_parameters, m_nodeInputs, m_bindingInputs;
    mutable Layout m_layout;
    mutable InputCache m_motionReadbackRows;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_packedMotion;
    struct OutputSlot
    {
        std::shared_ptr<rhi::ComputeBuffer> nodeModels;
        InputCache meshParameters;
        std::weak_ptr<const void> sliceLease;
    };
    static constexpr size_t kOutputRingSlots = 16;
    mutable std::vector<InputCache> m_levelParameters;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_models, m_bounds;
    mutable std::array<OutputSlot, kOutputRingSlots> m_outputSlots;
    mutable size_t m_nextOutputSlot = 0;
};

} // namespace infernux
