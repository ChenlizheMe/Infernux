#pragma once

#include "PhysicsDeviceQueryOutput.h"
#include "PhysicsGpuPoseSource.h"
#include "inxphygpu/render_pose_layout.slang"
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/renderer/shader/ShaderProgramCode.h>

namespace infernux
{
struct PhysicsGpuMotionExport;

struct PhysicsGpuRenderPoseOutput
{
    /// Float32 buffers: four model columns and two world AABB records per mesh.
    std::shared_ptr<rhi::ComputeBuffer> models;
    std::shared_ptr<rhi::ComputeBuffer> bounds;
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
    Prepare(const PhysicsGpuPoseSource &output, const std::vector<physics::gpu_render::PoseNode> &nodes,
            const std::vector<physics::gpu_render::PoseBinding> &bindings) const;

    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareMotion(const PhysicsGpuMotionExport &source, const std::vector<PhysicsDeviceQueryOutput> &outputs,
                  const std::vector<size_t> &scatter = {}) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch>
    PrepareBoxes(const PhysicsGpuBoxExport &source, const std::vector<PhysicsDeviceQueryOutput> &outputs,
                 const std::vector<size_t> &scatter = {}) const;
    void AppendMotionReadback(const PhysicsGpuPoseSource &source, const std::vector<uint32_t> &rows,
                              uint32_t mask, uint32_t lanes, std::vector<rhi::ComputeBufferUpdate> &updates,
                              std::vector<rhi::ComputeDispatchDesc> &dispatches,
                              std::vector<rhi::ComputeBufferRead> &reads) const;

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
    };
    rhi::ComputeHost m_host;
    Entry m_nodes, m_meshes, m_motion, m_box, m_motionReadback;
    mutable InputCache m_parameters, m_nodeInputs, m_bindingInputs;
    mutable InputCache m_motionReadbackRows;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_packedMotion;
    mutable std::vector<InputCache> m_levelParameters;
    mutable std::shared_ptr<rhi::ComputeBuffer> m_nodeModels, m_models, m_bounds;
    mutable std::weak_ptr<const PhysicsGpuRenderPoseOutput> m_pendingOutput;
};

} // namespace infernux
