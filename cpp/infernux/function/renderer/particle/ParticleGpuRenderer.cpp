#include "ParticleGpuRenderer.h"

#include <function/renderer/EngineGlobals.h>
#include <function/renderer/particle/ParticleGpuGraphicsProgram.h>
#include <function/renderer/rhi/RhiDevice.h>

#include <algorithm>

namespace infernux::particle
{

ParticleGpuRenderer::ParticleGpuRenderer() = default;

ParticleGpuRenderer::~ParticleGpuRenderer()
{
    Destroy();
}

bool ParticleGpuRenderer::Create(rhi::Device &device, const GpuParticleRendererDesc &desc)
{
    Destroy();
    m_device = &device;
    m_type = desc.type;
    m_semantics = desc.semantics;
    m_meshOwner = desc.meshOwner;
    m_ribbon = desc.ribbon;
    m_columns = desc.flipbookColumns;
    m_rows = desc.flipbookRows;
    m_uvMode = desc.ribbonUvMode;
    m_uvScale = desc.ribbonUvScale;
    const auto cull = m_type == GpuParticleOutputType::Mesh ? rhi::CullMode::Back : rhi::CullMode::None;
    m_program = desc.programCache
                    ? desc.programCache->Acquire(desc.geometry, desc.surface, desc.semantics.softParticles, cull)
                    : ParticleGpuGraphicsProgram::Create(device, desc.geometry, desc.surface,
                                                         desc.semantics.softParticles, cull);
    if (!m_program || !m_surface.Create(device, desc.surface, desc.material, desc.materialState, desc.semantics,
                                        desc.textureResolver, desc.retirement, m_program->MaterialLayout())) {
        Destroy();
        return false;
    }
    m_buffers = {desc.instances, desc.renderIndices, desc.meshVertices.buffer, desc.meshIndices.buffer};
    m_viewIndexSlot = m_type == GpuParticleOutputType::Ribbon ? 2 : 1;
    m_vertexCount = m_type == GpuParticleOutputType::Mesh ? desc.indexCount : 6;
    if (m_type == GpuParticleOutputType::Ribbon) {
        m_buffers = {m_ribbon->InstanceBuffer(), m_ribbon->SortedIndexBuffer(), m_ribbon->SortedIndexBuffer(),
                     m_ribbon->SourceIndirectBuffer()};
        m_semantics.sortMode = ParticleSortMode::None;
    } else if (m_type == GpuParticleOutputType::Mesh) {
        m_staticBuffers = {desc.meshVertices, desc.meshIndices};
    }

    return true;
}

void ParticleGpuRenderer::Destroy() noexcept
{
    if (m_device) {
        for (const auto &entry : m_viewGroups)
            m_device->Release(entry.group);
    }
    m_surface.Destroy();
    m_program.reset();
    m_device = nullptr;
    m_meshOwner.reset();
    m_ribbon.reset();
    m_buffers = {};
    m_staticBuffers.clear();
    m_viewGroups.clear();
}

bool ParticleGpuRenderer::IsValid() const noexcept
{
    return m_device && m_program && m_surface.IsValid();
}

int32_t ParticleGpuRenderer::RenderQueue() const noexcept
{
    return m_surface.ResolveMaterialState().renderQueue;
}

bool ParticleGpuRenderer::RequiresSceneDepth() const noexcept
{
    return m_program && (m_program->DepthBinding(1) || m_program->DepthBinding(2));
}

bool ParticleGpuRenderer::CanCastShadows() const noexcept
{
    return m_program && m_program->CanCastShadows();
}

uint32_t ParticleGpuRenderer::VertexCount() const noexcept
{
    return m_vertexCount;
}

rhi::BufferHandle ParticleGpuRenderer::InstanceBuffer() const noexcept
{
    return m_buffers[0];
}

rhi::BufferHandle ParticleGpuRenderer::RenderIndexBuffer() const noexcept
{
    return m_buffers[1];
}

size_t ParticleGpuRenderer::ViewBindingCount() const noexcept
{
    return m_viewGroups.size();
}

const std::vector<GpuParticleStaticBuffer> &ParticleGpuRenderer::StaticVertexStorageBuffers() const noexcept
{
    return m_staticBuffers;
}

rhi::BindGroupHandle ParticleGpuRenderer::GeometryGroup(rhi::BufferHandle indices, rhi::BufferHandle globals,
                                                        rhi::TextureViewHandle sceneDepth, uint8_t depthKind)
{
    if (!indices.IsValid())
        indices = RenderIndexBuffer();
    const auto found = std::find_if(m_viewGroups.begin(), m_viewGroups.end(),
                                    [indices, globals, sceneDepth, depthKind](const auto &entry) {
                                        return entry.indices == indices && entry.globals == globals &&
                                               entry.sceneDepth == sceneDepth && entry.depthKind == depthKind;
                                    });
    if (found != m_viewGroups.end())
        return found->group;
    auto buffers = m_buffers;
    buffers[m_viewIndexSlot] = indices;
    rhi::BindGroupDesc group;
    group.layout = m_program->GeometryLayout(depthKind);
    group.buffers[group.bufferCount++] = {0, rhi::BindingType::UniformBuffer, globals, 0, sizeof(EngineGlobalsUBO)};
    for (const auto &slot : m_program->BufferSlots())
        group.buffers[group.bufferCount++] = {slot.binding, rhi::BindingType::StorageBuffer, buffers[slot.source], 0,
                                              0};
    if (const auto depthBinding = m_program->DepthBinding(depthKind)) {
        group.textures[0] = {*depthBinding, rhi::BindingType::SampledTexture, sceneDepth, {}, depthKind == 1};
        group.textureCount = 1;
    }
    const auto handle = m_device->CreateBindGroup(group);
    if (handle.IsValid())
        m_viewGroups.push_back({indices, globals, sceneDepth, depthKind, handle});
    return handle;
}

void ParticleGpuRenderer::ReleaseViewBinding(rhi::BufferHandle indices) noexcept
{
    m_viewGroups.erase(std::remove_if(m_viewGroups.begin(), m_viewGroups.end(),
                                      [&](const auto &entry) {
                                          if (entry.indices != indices)
                                              return false;
                                          m_device->Release(entry.group);
                                          return true;
                                      }),
                       m_viewGroups.end());
}

void ParticleGpuRenderer::ReleaseView(rhi::BufferHandle globals) noexcept
{
    m_viewGroups.erase(std::remove_if(m_viewGroups.begin(), m_viewGroups.end(),
                                      [&](const auto &entry) {
                                          if (entry.globals != globals)
                                              return false;
                                          m_device->Release(entry.group);
                                          return true;
                                      }),
                       m_viewGroups.end());
}

GpuParticleViewConstants ParticleGpuRenderer::DrawConstants(const GpuParticleViewConstants &view,
                                                            ShaderCompileTarget pass, rhi::BufferHandle indices) const
{
    auto result = view;
    result.cameraRight[3] = m_semantics.softDistance;
    const bool color = pass == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(pass);
    result.cameraUp[3] = color && m_semantics.softParticles ? 1.0f : 0.0f;
    result.lightingControl[0] = IsForwardPlusMaterialPass(pass) && m_semantics.receiveSceneLighting ? 1.0f : 0.0f;
    result.lightingControl[1] = m_semantics.sortMode != ParticleSortMode::None ? 1.0f : 0.0f;
    result.lightingControl[2] = m_surface.ResolveMaterialFloat("softness", 0.18f);
    result.lightingControl[3] = m_semantics.receiveSceneLighting ? 1.0f : 0.0f;
    result.renderingControl[0] = m_semantics.receiveShadows ? 1.0f : 0.0f;
    result.renderingControl[1] = m_surface.ResolveMaterialState().premultipliedAlpha ? 1.0f : 0.0f;
    result.renderingControl[2] = static_cast<float>(m_columns);
    result.renderingControl[3] = static_cast<float>(m_rows);
    if (m_type == GpuParticleOutputType::Ribbon) {
        result.lightingControl[1] = 0.0f;
        result.alignmentReference = {m_uvScale, m_uvMode == ParticleRibbonUvMode::Repeat ? 1.0f : 0.0f,
                                     indices.IsValid() && indices != RenderIndexBuffer() ? 1.0f : 0.0f, -1.0f};
    } else {
        result.alignmentReference[3] = static_cast<float>(m_semantics.spriteAlignment);
        if (m_semantics.spriteAlignment == ParticleSpriteAlignment::Axis)
            std::copy(m_semantics.alignmentAxis.begin(), m_semantics.alignmentAxis.end(),
                      result.alignmentReference.begin());
    }
    return result;
}

MaterialPassPipelineDescriptor ParticleGpuRenderer::ResolveDrawPass(MaterialPassPipelineDescriptor pass) const
{
    if (pass.target == ShaderCompileTarget::ForwardPlus && !m_semantics.receiveSceneLighting)
        pass.target = ShaderCompileTarget::Forward;
    return pass;
}

uint8_t ParticleGpuRenderer::DepthKind(ShaderCompileTarget target, bool sceneDepthIsDepth) const noexcept
{
    const bool color = target == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(target);
    return color && m_semantics.softParticles ? (sceneDepthIsDepth ? 1 : 2) : 0;
}

bool ParticleGpuRenderer::PrepareDrawPipeline(const MaterialPassPipelineDescriptor &pass,
                                              rhi::BindingLayoutHandle perViewLayout, bool sceneDepthIsDepth,
                                              const rhi::GraphicsPipelinePreparer &prepare)
{
    return m_program->Prepare(ResolveDrawPass(pass), m_surface.ResolveMaterialState(), perViewLayout,
                              DepthKind(pass.target, sceneDepthIsDepth), prepare);
}

bool ParticleGpuRenderer::RecordDraw(const rhi::GraphicsCommandEncoder &encoder,
                                     const MaterialPassPipelineDescriptor &pass, rhi::BufferHandle indirectArguments,
                                     const GpuParticleViewConstants &view, const ShaderViewBindings &perView,
                                     rhi::BufferHandle indices, rhi::TextureViewHandle sceneDepth,
                                     bool sceneDepthIsDepth)
{
    const uint8_t depthKind = DepthKind(pass.target, sceneDepthIsDepth);
    if (!m_surface.RefreshMaterialBuffer(false) || !m_surface.RefreshTextureBindings(false))
        return false;
    const bool readsDepth = m_program->DepthBinding(depthKind).has_value();
    if (readsDepth && !sceneDepth.IsValid())
        return false;
    const auto pipeline =
        m_program->Get(ResolveDrawPass(pass), m_surface.ResolveMaterialState(), perView.layout, depthKind);
    const auto geometry =
        GeometryGroup(indices, perView.globals, readsDepth ? sceneDepth : rhi::TextureViewHandle{}, depthKind);
    const auto surface = m_surface.ResolveBindGroup();
    if (!pipeline.IsValid() || !geometry.IsValid() || !surface.IsValid())
        return false;
    const auto constants = DrawConstants(view, pass.target, indices);
    encoder.BindPipeline(pipeline);
    encoder.BindGroup(pipeline, 0, surface);
    encoder.BindGroup(pipeline, 1, perView.group);
    encoder.BindGroup(pipeline, 2, geometry);
    encoder.PushConstants(pipeline, rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment, sizeof(constants),
                          &constants);
    encoder.DrawIndirect(indirectArguments);
    return true;
}

bool ParticleGpuRenderer::RecordPickingDraw(const rhi::GraphicsCommandEncoder &encoder,
                                            const MaterialPassPipelineDescriptor &pass,
                                            rhi::BufferHandle indirectArguments, const GpuParticleViewConstants &view,
                                            uint64_t ownerObjectId, const ShaderViewBindings &perView,
                                            rhi::BufferHandle indices)
{
    auto selected = view;
    selected.objectData[0] = static_cast<uint32_t>(ownerObjectId);
    selected.objectData[1] = static_cast<uint32_t>(ownerObjectId >> 32u);
    return RecordDraw(encoder, pass, indirectArguments, selected, perView, indices);
}

} // namespace infernux::particle
