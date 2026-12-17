#include "RhiRenderGraphCompute.h"

#include <algorithm>
#include <stdexcept>

namespace infernux
{

GraphResourceHandle RhiRenderGraph::ComputePassBuilder::ImportBuffer(std::string_view name, rhi::BufferHandle buffer,
                                                                     uint64_t bytes)
{
    auto &g = *m_graph.m_computeGraph;
    if (!buffer.IsValid() || buffer.Device() != g.device || bytes == 0 || name.empty()) {
        g.validPasses[m_pass] = false;
        return {};
    }
    const auto resource = m_graph.m_program->ImportBuffer(GraphStorageIdentity(buffer));
    auto &declaration = m_graph.m_program->DeclareResource(resource.id);
    if (resource.id == g.buffers.size()) {
        g.buffers.push_back(buffer);
        declaration.name = name;
        declaration.type = GraphResourceType::Buffer;
        declaration.device = g.device;
        declaration.imported = true;
    }
    declaration.buffer.byteSize = std::max(declaration.buffer.byteSize, bytes);
    return resource;
}

void RhiRenderGraph::ComputePassBuilder::Read(GraphResourceHandle resource, rhi::Access access,
                                              rhi::PipelineStage stages)
{
    auto &g = *m_graph.m_computeGraph;
    if (!m_graph.m_program->ResourceVersions().Owns(resource)) {
        g.validPasses[m_pass] = false;
        return;
    }
    auto &pass = m_graph.m_program->Declarations()[m_pass];
    DeclareGraphBufferRead(pass, DescribeGraphBufferAccess(resource, access, stages));
}

GraphResourceHandle RhiRenderGraph::ComputePassBuilder::Write(GraphResourceHandle resource, rhi::PipelineStage stages)
{
    auto &g = *m_graph.m_computeGraph;
    const auto next = m_graph.m_program->ResourceVersions().Advance(resource);
    if (!next.IsValid()) {
        g.validPasses[m_pass] = false;
        return {};
    }
    auto &declaration = m_graph.m_program->Declarations()[m_pass];
    declaration.writes.push_back(DescribeGraphBufferAccess(next, rhi::Access::ShaderWrite, stages, true));
    declaration.externalWrite = true;
    return next;
}

void RhiRenderGraph::ComputePassBuilder::ReadStorageBuffer(GraphResourceHandle resource)
{
    Read(resource, rhi::Access::ShaderRead, rhi::PipelineStage::ComputeShader);
}

void RhiRenderGraph::ComputePassBuilder::ReadUniformBuffer(GraphResourceHandle resource)
{
    Read(resource, rhi::Access::UniformRead, rhi::PipelineStage::ComputeShader);
}

void RhiRenderGraph::ComputePassBuilder::ReadIndirectBuffer(GraphResourceHandle resource)
{
    Read(resource, rhi::Access::IndirectRead, rhi::PipelineStage::DrawIndirect);
}

GraphResourceHandle RhiRenderGraph::ComputePassBuilder::WriteStorageBuffer(GraphResourceHandle resource)
{
    return Write(resource, rhi::PipelineStage::ComputeShader);
}

GraphResourceHandle RhiRenderGraph::ComputePassBuilder::ReadWrite(GraphResourceHandle resource,
                                                                  rhi::PipelineStage stages)
{
    Read(resource, rhi::Access::ShaderRead, stages);
    return Write(resource, stages);
}

GraphPassHandle RhiRenderGraph::AddComputeWorkPass(const std::string &name, const ComputeWorkSetup &setup)
{
    auto &g = *m_computeGraph;
    m_program->Clear();
    const auto pass = m_program->AddPass({name, GraphPassType::Compute, g.device});
    g.validPasses.push_back(true);
    ComputePassBuilder builder(*this, pass.id);
    m_program->DeclarePassWork(pass.id).commands = setup(builder);
    return pass;
}

void RhiRenderGraph::SetSubmissionBoundaryBefore(GraphPassHandle pass)
{
    auto &g = *m_computeGraph;
    if (pass.scope != m_program->ResourceVersions().Scope() || pass.id >= g.validPasses.size())
        throw std::invalid_argument("Compute submission boundary belongs to another graph");
    m_program->Clear();
    m_program->Declarations()[pass.id].submissionBoundary = true;
}

bool RhiRenderGraph::CompileComputePasses()
{
    const auto &g = *m_computeGraph;
    m_program->Clear();
    for (uint32_t index = 0; index < g.validPasses.size(); ++index) {
        if (!g.validPasses[index] || !m_program->PassWork(index).HasCommands())
            return false;
        auto stages = rhi::PipelineStage::None;
        m_program->Declarations()[index].VisitAccesses(
            [&](const auto &access, bool) { stages = stages | access.stages; });
        m_program->Pass(index).waitStages = stages;
    }
    GraphPreparedBindings bindings;
    bindings.recording = GraphPreparedBindings::RecordingMode::BorrowedEncoder;
    bindings.storage = [](uint32_t id) { return id; };
    bindings.fixedBorrowedBuffers = [&](uint32_t id) { return g.Resolve(id); };
    std::string error;
    return CompilePrepared(g.device, {}, bindings, error);
}

const rhi::SubmissionPlan &RhiRenderGraph::ComputeSubmissionPlan() const noexcept
{
    return SubmissionPlan();
}

void RhiRenderGraph::RecordComputeBatch(const rhi::CommandEncoder &encoder, uint32_t batch) const
{
    const auto &g = *m_computeGraph;
    RecordCompiledBatch(
        batch, encoder,
        [&](const GraphPassRecording &recording) {
            RecordPassWork(recording.pass, encoder, PassName(recording.pass), nullptr, {}, {}, {});
        },
        [&](uint32_t resource) { return g.Resolve(resource); }, rhi::QueueRole::Compute);
}

} // namespace infernux
