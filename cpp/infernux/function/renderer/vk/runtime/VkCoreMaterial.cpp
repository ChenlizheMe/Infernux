/**
 * @file VkCoreMaterial.cpp
 * @brief Material resources, material pipeline preparation, and shadow material bindings.
 */

#include "InxError.h"
#include "InxVkCoreModular.h"
#include "MaterialPassPipeline.h"
#include "MaterialPipelineState.h"
#include "MeshVertexLayout.h"
#include "MsaaPolicy.h"
#include "gui/GPUMaterialPreview.h"
#include "gui/GPUMeshPreview.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiRenderTexture.h"
#include "vk/DescriptorBindTrace.h"
#include "vk/MaterialRenderStateVulkan.h"
#include "vk/RhiVulkanTypes.h"

#include <function/renderer/vk/runtime/shader/ShaderProgram.h>
#include <function/renderer/vk/runtime/shader/ShaderReflection.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>

#include <algorithm>
#include <array>
#include <glm/glm.hpp>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

// ============================================================================
// Material UBO Management
// ============================================================================

void InxVkCoreModular::UpdateMaterialUBO(InxMaterial &material)
{
    const bool hasPendingTextures = m_materialPipelineManagerInitialized &&
                                    m_materialPipelineManager.HasPendingTextureProperties(material.GetMaterialKey());
    if (!material.IsPropertiesDirty() && !hasPendingTextures) {
        return;
    }

    if (m_materialPipelineManagerInitialized) {
        MaterialRenderData *renderData = m_materialPipelineManager.GetRenderData(material.GetMaterialKey());
        if (renderData && renderData->isValid && renderData->shaderProgram &&
            renderData->descriptorSet != VK_NULL_HANDLE &&
            m_materialPipelineManager.IsDescriptorSetLive(renderData->descriptorSet)) {
            const bool published =
                m_materialPipelineManager.UpdateMaterialProperties(material.GetMaterialKey(), material);
            if (published && !m_materialPipelineManager.HasPendingTextureProperties(material.GetMaterialKey())) {
                material.ClearPropertiesDirty();
            }
            return;
        }
    }

    // Material GPU data is owned exclusively by the descriptor manager. A
    // material that has not acquired valid render data must keep its dirty
    // state until its first complete publication; no shared scratch-UBO writes.
}

// ============================================================================
// Material / Pipeline System
// ============================================================================

void InxVkCoreModular::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties,
                                    VkBuffer &buffer, VmaAllocation &allocation)
{
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocator allocator = m_backend.Device().GetVmaAllocator();
    VmaAllocationCreateInfo allocCreateInfo{};

    if (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
        if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            allocCreateInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        } else {
            allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        }
    } else if (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocCreateInfo.requiredFlags = properties;
        if (usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        } else {
            allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        }
    } else {
        allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
    }

    VkResult result = vmaCreateBuffer(allocator, &bufferInfo, &allocCreateInfo, &buffer, &allocation, nullptr);
    if (result != VK_SUCCESS) {
        INXLOG_ERROR("CreateBuffer: failed to create buffer via VMA");
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
    }
}

void InxVkCoreModular::InitializeMaterialSystem()
{
    if (m_materialSystemInitialized) {
        return;
    }

    AssetRegistry::Instance().InitializeBuiltinMaterials();

    if (!m_materialPipelineManagerInitialized) {
        // A retry/reinitialization must not carry shader-program publications
        // owned by the previous manager generation into the new one.
        ReleaseMaterialPassResolutionCache();

        // Use SceneRenderTarget-compatible formats: HDR R16G16B16A16_SFLOAT color + device depth format
        VkFormat colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
        VkFormat depthFormat = m_backend.Device().FindDepthFormat();
        const auto colorSamples = m_backend.Device().GetImageSampleCountMask(
            colorFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        const auto resolveSamples = m_backend.Device().GetImageSampleCountMask(
            colorFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        const auto depthSamples =
            m_backend.Device().GetImageSampleCountMask(depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        const auto supportedSamples = GetSceneTargetSampleCountMask(colorSamples, resolveSamples, depthSamples);
        const int requestedSamples = static_cast<int>(m_msaaSampleCount);
        if (!SupportsMsaaSampleCount(supportedSamples, requestedSamples)) {
            const int fallbackSamples = SelectSupportedMsaaAtOrBelow(supportedSamples, requestedSamples);
            if (fallbackSamples == 0) {
                throw std::runtime_error(
                    "No common MSAA sample count is supported by the scene color and depth formats");
            }
            INXLOG_WARN("Default ", requestedSamples,
                        "x MSAA is unsupported for the HDR color/depth target pair; using ", fallbackSamples,
                        "x. Runtime requests remain strict and will not silently downgrade.");
            m_msaaSampleCount = rhi::ToVkSampleCount(ToRhiSampleCount(fallbackSamples));
        }
        m_materialPipelineManager.Initialize(m_backend.Device(), colorFormat, depthFormat, m_msaaSampleCount,
                                             m_shaderCache.GetProgramCache(), &m_deletionQueue);
        m_materialPipelineManagerInitialized = true;

        auto &materialDescriptors = m_materialPipelineManager.GetDescriptorManager();
        auto &rhiDevice = m_backend.Device().GetRhiDevice();
        materialDescriptors.SetBindlessMaterialMode(rhiDevice.GetBindlessTextureTableBinding().IsValid());
        materialDescriptors.SetBindlessTextureResolver(
            [device = &rhiDevice](const std::shared_ptr<const rhi::TextureGpuView> &view) -> rhi::ResourceIndex {
                return device->PublishBindlessTexture(view);
            });
        materialDescriptors.SetBufferResolver(
            [device =
                 &rhiDevice](const std::shared_ptr<rhi::ComputeBufferAllocation> &buffer) -> VkDescriptorBufferInfo {
                VkDescriptorBufferInfo result{};
                if (!buffer || buffer->GetBuffer().Device() != device->GetDeviceId())
                    return result;
                result.buffer = device->Resolve(buffer->GetBuffer());
                result.offset = 0;
                result.range = buffer->GetByteSize();
                return result;
            });
        materialDescriptors.SetBufferCapture([this](const std::shared_ptr<rhi::ComputeBuffer> &buffer) {
            if (!buffer)
                return std::shared_ptr<rhi::ComputeBufferAllocation>{};
            if (!m_drawBufferBindings)
                return buffer->GetAllocation(); // Standalone material and preview preparation.
            const auto found = m_drawBufferBindings->find(buffer.get());
            if (found == m_drawBufferBindings->end())
                throw std::logic_error("Material compute input was not captured by its render view");
            return found->second;
        });

        auto whiteSlot = m_textureCache.Find("white", m_ensureFrameCounter);
        auto whiteTex = whiteSlot ? whiteSlot->Acquire() : nullptr;
        if (whiteTex) {
            auto &rhiDevice = m_backend.Device().GetRhiDevice();
            m_materialPipelineManager.SetDefaultTexture(rhiDevice.Resolve(whiteTex->GetView()),
                                                        rhiDevice.Resolve(whiteTex->GetSampler()), whiteTex);
        }

        auto normalSlot = m_textureCache.Find("_default_normal", m_ensureFrameCounter);
        auto normalTex = normalSlot ? normalSlot->Acquire() : nullptr;
        if (normalTex) {
            auto &rhiDevice = m_backend.Device().GetRhiDevice();
            m_materialPipelineManager.SetDefaultNormalTexture(rhiDevice.Resolve(normalTex->GetView()),
                                                              rhiDevice.Resolve(normalTex->GetSampler()), normalTex);
        }

        auto blackSlot = m_textureCache.Find("_default_black", m_ensureFrameCounter);
        auto blackTex = blackSlot ? blackSlot->Acquire() : nullptr;
        if (blackTex) {
            auto &rhiDevice = m_backend.Device().GetRhiDevice();
            m_materialPipelineManager.SetDefaultBlackTexture(rhiDevice.Resolve(blackTex->GetView()),
                                                             rhiDevice.Resolve(blackTex->GetSampler()), blackTex);
        }

        // Set up texture resolver for material Texture2D properties
        // Delegates to ResolveTextureForMaterial which uses GUID-based cache keys.
        m_materialPipelineManager.SetTextureResolver(
            [this](const std::string &textureRef, const std::string &bindingName,
                   const MaterialTextureSampler *sampler) -> TextureResolveResult {
                return ResolveTextureForMaterial(textureRef, bindingName, sampler);
            });
        m_materialPipelineManager.GetDescriptorManager().SetRenderTextureResolver(
            [this](const std::shared_ptr<const rhi::RenderTextureGeneration> &texture) {
                MaterialDescriptorSet::TextureBinding binding;
                binding.gpuView = texture->sampledColor;
                auto &device = m_backend.Device().GetRhiDevice();
                binding.imageView = device.Resolve(binding.gpuView->GetView());
                binding.sampler = device.Resolve(binding.gpuView->GetSampler());
                return binding;
            });
    }

    m_materialSystemInitialized = true;
}

bool InxVkCoreModular::CommitMaterialPipelineGeneration(VkSampleCountFlagBits newSampleCount)
{
    if (!m_materialPipelineManagerInitialized) {
        m_msaaSampleCount = newSampleCount;
        return true;
    }

    if (!m_materialPipelineManager.ReconfigureSampleCount(newSampleCount))
        return false;
    m_msaaSampleCount = newSampleCount;

    // Preview render targets cache a render pass / framebuffer that must stay
    // compatible with the material pipelines' MSAA sample count. Keep the old
    // previews alive until every queue that may reference them has completed.
    if (m_gpuMaterialPreview) {
        std::shared_ptr<GPUMaterialPreview> retired(m_gpuMaterialPreview.release());
        m_deletionQueue.Retire([retired = std::move(retired)] {});
    }
    if (m_gpuMeshPreview) {
        std::shared_ptr<GPUMeshPreview> retired(m_gpuMeshPreview.release());
        m_deletionQueue.Retire([retired = std::move(retired)] {});
    }
    if (m_gpuAnimationPreview) {
        std::shared_ptr<GPUMeshPreview> retired(m_gpuAnimationPreview.release());
        m_deletionQueue.Retire([retired = std::move(retired)] {});
    }
    return true;
}

void InxVkCoreModular::PrepareMaterialAuthoring(const std::shared_ptr<InxMaterial> &material)
{
    if (!material)
        return;
    if (material->IsRenderPublication()) {
        if (!material->GetSelectedShaderArtifact())
            throw ShaderProgramSelectionError("Render publication has no prepared shader author contract");
        return;
    }
    const auto stages = material->GetShaderStages();
    const auto previous = material->GetSelectedShaderArtifact();
    try {
        // The existing author resolver validates current source even when an
        // older linked artifact is already resident. Its own revision cache
        // avoids recompilation/publication for unchanged source.
        if (m_shaderCache.FindProgramArtifact(stages) && m_shaderProgramArtifactResolver)
            m_shaderProgramArtifactResolver(material, ShaderProgramDomain::Mesh);
        (void)ResolveShaderProgramArtifact(material, stages, ShaderProgramDomain::Mesh);
        auto selected = m_shaderCache.ShareProgramArtifact(stages);
        if (!selected)
            throw ShaderProgramSelectionError("Mesh author program is unavailable before material publication: " +
                                              stages.ToString());
        if (previous != selected) {
            // Shader/schema selection and explicit author-contract invalidation
            // require rehydration. Ordinary per-F scalar writes do not.
            material->InvalidateShaderSelection();
            material->SynchronizeShaderPropertyDefaults(*selected);
            if (const auto *meta = m_shaderCache.GetRenderMeta(stages.fragmentKey))
                material->ApplyShaderRenderMeta(meta->cullMode, meta->depthWrite, meta->depthTest, meta->blend,
                                                meta->queue, meta->passTag, meta->stencil, meta->alphaClip);
        }
        if (material->NeedsTextureAssetResolution())
            PrepareMaterialTextureAssets(material);
        // Publish the selected immutable program only after its author values
        // and resource bindings are ready. Failure cannot leave it marked ready.
        material->m_selectedShaderArtifact = std::move(selected);
        material->m_rejectedRenderPublication.reset();
        material->m_shaderProgramDiagnostic.reset();
    } catch (const ShaderProgramDomainMismatch &error) {
        // Domain rejection belongs to this material, not the World transaction.
        // Keep the complete accepted values/layout together; never attach an
        // old shader ABI to the newly authored fields of an incompatible pair.
        auto accepted = material->m_cachedRenderPublication.lock();
        if (!accepted)
            accepted = material->m_rejectedRenderPublication;
        if (!accepted || !accepted->GetSelectedShaderArtifact() ||
            accepted->GetSelectedShaderArtifact()->domain != ShaderProgramDomain::Mesh) {
            // A cold mismatch has no prior layout. Publish a complete error
            // surface so unrelated objects and cameras can still be extracted.
            if (material->GetFragShaderName() == "infernux/internal/error")
                throw;
            const auto surface = InxMaterial::CreateErrorMaterial();
            PrepareMaterialAuthoring(surface);
            accepted = surface->CaptureRenderPublication();
        }
        material->m_selectedShaderArtifact.reset();
        material->m_rejectedRenderPublication = std::move(accepted);
        material->ReportShaderProgramError(error.what());
    } catch (const ShaderProgramSelectionError &error) {
        // Preserve the source token across identical retry failures. Clearing it
        // here would resolve/recreate a Console row on every Host opportunity.
        material->m_selectedShaderArtifact.reset();
        material->ReportShaderProgramError(error.what());
        throw;
    } catch (...) {
        material->InvalidateShaderSelection();
        throw;
    }
}

void InxVkCoreModular::PrepareMaterialRenderState(const std::shared_ptr<InxMaterial> &material)
{
    if (!material || material->IsRenderPublication())
        return;
    if (!material->IsPipelineDirty() && m_materialPipelineManager.GetRenderData(material->GetMaterialKey()))
        return;
    const auto stages = material->GetShaderStages();
    const std::string rejectionKey = material->GetMaterialKey() + "|" + stages.ToString() + "|Mesh";
    if (m_rejectedGeometryMaterialPrograms.count(rejectionKey))
        return;
    const ShaderProgramArtifact *artifact;
    try {
        // Queue classification is part of geometry publication. A rejected
        // shader must not change blending, depth or routing on the retained
        // valid pipeline before ResolveMeshMaterial reports the bad selection.
        artifact = ResolveShaderProgramArtifact(material, stages, ShaderProgramDomain::Mesh);
    } catch (const ShaderProgramSelectionError &) {
        return;
    }
    const std::string &fragment = artifact ? stages.fragmentKey : material->GetFragShaderName();
    if (const auto *meta = m_shaderCache.GetRenderMeta(fragment)) {
        material->ApplyShaderRenderMeta(meta->cullMode, meta->depthWrite, meta->depthTest, meta->blend, meta->queue,
                                        meta->passTag, meta->stencil, meta->alphaClip);
    }
}

bool InxVkCoreModular::RefreshMaterialPipeline(std::shared_ptr<InxMaterial> material)
{
    return RefreshPreviewMaterialPipeline(std::move(material));
}

void InxVkCoreModular::ReleaseGpuPreviews()
{
    m_resourceManager.DrainAsyncGraphicsSubmissions();
    m_gpuAnimationPreview.reset();
    m_gpuMeshPreview.reset();
    m_gpuMaterialPreview.reset();
}

MaterialRenderData *InxVkCoreModular::PreparedMeshMaterial::Resolve(InxVkCoreModular &core,
                                                                    const std::shared_ptr<InxMaterial> &material)
{
    const auto &pipelines = core.GetMaterialPipelineManager();
    if (!forward || generation != pipelines.GetPublicationGeneration() || !material->IsRenderPublication() ||
        material->IsPipelineDirty() || material->IsPropertiesDirty()) {
        forward = core.ResolveMeshMaterial(material);
        generation = pipelines.GetPublicationGeneration();
        hash.reset();
    }
    return forward;
}

MaterialRenderData *InxVkCoreModular::ResolveMeshMaterial(const std::shared_ptr<InxMaterial> &material)
{
    if (!material)
        return nullptr;
    const bool publication = material->IsRenderPublication();
    const auto &selected = material->GetSelectedShaderArtifact();
    if (publication && !selected)
        throw ShaderProgramSelectionError("Render publication has no prepared shader author contract");
    const std::string &materialKey = material->GetMaterialKey();
    auto *forward = m_materialPipelineManager.GetRenderData(materialKey);
    if (forward && forward->descriptorSet != VK_NULL_HANDLE &&
        !m_materialPipelineManager.IsDescriptorSetLive(forward->descriptorSet)) {
        m_materialPipelineManager.RemoveRenderData(materialKey);
        forward = nullptr;
    }
    if (forward && !material->IsPipelineDirty()) {
        if ((!material->GetBuffers().empty() || material->IsPropertiesDirty()) &&
            !m_materialPipelineManager.RefreshMaterialBindings(*material, *forward))
            return nullptr;
        if (!forward->isValid || forward->descriptorSet == VK_NULL_HANDLE)
            return nullptr;
        UpdateMaterialUBO(*material);
        return forward;
    }

    const auto requestedStages = material->GetShaderStages();
    const std::string rejectionKey = materialKey + "|" + requestedStages.ToString() + "|Mesh";
    const auto *requestedArtifact = publication ? selected.get() : m_shaderCache.FindProgramArtifact(requestedStages);
    bool domainRejected = !publication && m_rejectedGeometryMaterialPrograms.find(rejectionKey) !=
                                              m_rejectedGeometryMaterialPrograms.end();
    if (!publication && !domainRejected && !requestedArtifact && (!forward || material->IsPipelineDirty()) &&
        m_shaderProgramArtifactResolver) {
        try {
            m_shaderProgramArtifactResolver(material, ShaderProgramDomain::Mesh);
            requestedArtifact = m_shaderCache.FindProgramArtifact(requestedStages);
        } catch (const ShaderProgramSelectionError &) {
            domainRejected = true;
        }
        forward = m_materialPipelineManager.GetRenderData(materialKey);
    }
    if (domainRejected || (requestedArtifact && requestedArtifact->domain != ShaderProgramDomain::Mesh)) {
        if (m_rejectedGeometryMaterialPrograms.insert(rejectionKey).second)
            RefreshMaterialPipeline(material);
        // A rejected edit cannot replace an already committed geometry ABI.
        material->ClearPipelineDirty();
    } else if (!forward || material->IsPipelineDirty()) {
        if (requestedStages.fragmentKey.empty() || !RefreshMaterialPipeline(material))
            return nullptr;
        forward = m_materialPipelineManager.GetRenderData(materialKey);
    }
    if (!forward || !forward->isValid || forward->descriptorSet == VK_NULL_HANDLE ||
        !m_materialPipelineManager.IsDescriptorSetLive(forward->descriptorSet))
        return nullptr;
    UpdateMaterialUBO(*material);
    return forward;
}

bool InxVkCoreModular::RefreshPreviewMaterialPipeline(std::shared_ptr<InxMaterial> material, bool reportDomainMismatch)
{
    if (!material) {
        return false;
    }
    const bool publication = material->IsRenderPublication();
    if (!publication)
        PrepareMaterialTextureAssets(material);

    const auto stages = material->GetShaderStages();
    std::shared_ptr<const ShaderProgramArtifact> artifact;
    try {
        if (publication) {
            artifact = material->GetSelectedShaderArtifact();
            if (!artifact)
                throw ShaderProgramSelectionError("Render publication has no prepared shader author contract");
        } else {
            // Live previews retain the existing author resolver path.
            if (m_shaderCache.FindProgramArtifact(stages) && m_shaderProgramArtifactResolver)
                m_shaderProgramArtifactResolver(material, ShaderProgramDomain::Mesh);
            const auto *resolved = ResolveShaderProgramArtifact(material, stages, ShaderProgramDomain::Mesh);
            if (resolved) {
                artifact = m_shaderCache.ShareProgramArtifact(stages);
                if (!artifact || artifact.get() != resolved)
                    throw std::logic_error("Selected Forward shader artifact changed during owner-thread preparation");
            }
        }
    } catch (const ShaderProgramDomainMismatch &) {
        if (reportDomainMismatch)
            m_rejectedGeometryMaterialPrograms.insert(material->GetMaterialKey() + "|" + stages.ToString() + "|Mesh");
        MaterialRenderData *previous = m_materialPipelineManager.GetRenderData(material->GetMaterialKey());
        const bool hasLastKnownGood = previous && previous->isValid && previous->shaderProgram &&
                                      previous->pipelineLayout != VK_NULL_HANDLE &&
                                      previous->descriptorSet != VK_NULL_HANDLE &&
                                      m_materialPipelineManager.IsDescriptorSetLive(previous->descriptorSet);

        // Shader selection dirties the material before its domain is known. A
        // previous geometry generation remains valid and is intentionally kept
        // active until the user selects another shader pair.
        if (hasLastKnownGood) {
            material->ClearPipelineDirty();
            return true;
        }
        return false;
    } catch (const ShaderProgramSelectionError &) {
        if (publication)
            throw;
        // The resolver already reported the source/pair error. Retain the
        // complete previous publication, including every pass and its layout.
        const auto *previous = m_materialPipelineManager.GetRenderData(material->GetMaterialKey());
        material->ClearPipelineDirty();
        return previous && previous->isValid && previous->shaderProgram &&
               m_materialPipelineManager.IsDescriptorSetLive(previous->descriptorSet);
    }

    if (!publication) {
        // Live material preparation keeps its existing default/meta behavior.
        // Completed-World copies already captured both from their selected artifact.
        if (artifact)
            material->SynchronizeShaderPropertyDefaults(*artifact);
        const auto *renderMeta =
            m_shaderCache.GetRenderMeta(artifact ? stages.fragmentKey : material->GetFragShaderName());
        if (renderMeta) {
            material->ApplyShaderRenderMeta(renderMeta->cullMode, renderMeta->depthWrite, renderMeta->depthTest,
                                            renderMeta->blend, renderMeta->queue, renderMeta->passTag,
                                            renderMeta->stencil, renderMeta->alphaClip);
        }
    }
    const auto *forward = artifact ? artifact->FindVariant(ShaderCompileTarget::Forward) : nullptr;
    if (publication && !forward)
        throw ShaderProgramSelectionError("Prepared material artifact has no Forward program");
    if (forward && m_materialPipelineManagerInitialized) {
        auto *renderData = m_materialPipelineManager.GetOrCreateRenderData(material, artifact);

        bool forwardOk = renderData && renderData->isValid;
        if (forwardOk)
            m_rejectedGeometryMaterialPrograms.erase(material->GetMaterialKey() + "|" + stages.ToString() + "|Mesh");

        return forwardOk;
    }

    return false;
}

MaterialPassRenderData *InxVkCoreModular::GetOrCreatePreviewMaterialPass(std::shared_ptr<InxMaterial> material)
{
    if (!material)
        return nullptr;

    auto &pipelineManager = GetMaterialPipelineManager();
    auto *forward = pipelineManager.GetRenderData(material->GetMaterialKey());
    if (!forward || !forward->isValid || !forward->shaderProgram)
        return nullptr;

    auto descriptor = pipelineManager.GetDefaultPassPipelineDescriptor(ShaderCompileTarget::Forward);
    return pipelineManager.GetOrCreatePassRenderData(std::move(material), forward->shaderProgram, descriptor);
}

// ============================================================================
// Buffer / Shader Accessors (for OutlineRenderer)
// ============================================================================

bool InxVkCoreModular::BindObjectGeometry(VkCommandBuffer commands, uint64_t objectId) const
{
    const auto it = m_perObjectBuffers.find(objectId);
    if (it == m_perObjectBuffers.end() || !it->second.HasVertexBuffer() || !it->second.indexBuffer)
        return false;
    const auto &geometry = it->second;
    if (auto *reads = vk::SubmissionReadScope::Current(commands)) {
        if (!geometry.residentVertexHandle)
            reads->Add(geometry.vertexBuffer->GetUploadSubmission(), VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
        reads->Add(geometry.indexBuffer->GetUploadSubmission(), VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
    }
    const VkBuffer vertices = geometry.GetVertexHandle();
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commands, 0, 1, &vertices, &offset);
    vkCmdBindIndexBuffer(commands, geometry.indexBuffer->GetBuffer(), 0,
                         geometry.indexFormat == MeshIndexFormat::UInt16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    return true;
}

void InxVkCoreModular::PrepareMaterialTextureAssets(const std::shared_ptr<InxMaterial> &material)
{
    if (!material)
        return;
    const auto graph = AssetDependencyGraph::Current();
    material->BindDependencyGraph(graph);
    if (!material->NeedsTextureAssetResolution())
        return;
    const auto dependencies = material->ResolveRenderTextureAssets(m_renderTextureAssetLoader);
    const auto owner = material->GetTextureDependencyOwner();
    graph->ClearRuntimeDependenciesOf(owner);
    if (dependencies.empty()) {
        m_materialTextureOwners.erase(owner);
    } else {
        m_materialTextureOwners[owner] = material;
        for (const auto &guid : dependencies)
            graph->AddRuntimeDependency(owner, guid);
    }
}

bool InxVkCoreModular::InvalidateMaterialTextureAssets(const std::string &owner, const std::string &guid, bool deleted)
{
    const auto found = m_materialTextureOwners.find(owner);
    if (found == m_materialTextureOwners.end())
        return false;
    if (auto material = found->second.lock())
        material->InvalidateTextureAssets(guid, deleted);
    else {
        AssetDependencyGraph::Instance().ClearRuntimeDependenciesOf(owner);
        m_materialTextureOwners.erase(found);
    }
    return true;
}

void InxVkCoreModular::CollectUnusedMaterialTextureOwners()
{
    for (auto owner = m_materialTextureOwners.begin(); owner != m_materialTextureOwners.end();) {
        if (owner->second.expired()) {
            AssetDependencyGraph::Instance().ClearRuntimeDependenciesOf(owner->first);
            owner = m_materialTextureOwners.erase(owner);
        } else
            ++owner;
    }
}

VkShaderModule InxVkCoreModular::GetShaderModule(const std::string &name, const std::string &type)
{
    if (!EnsureShaderAvailable(name, type))
        return VK_NULL_HANDLE;
    return m_shaderCache.GetModule(name, type);
}

// ============================================================================
// Shared shadow material bindings and pipeline creation
// ============================================================================

ShaderProgramPublication InxVkCoreModular::ResolveMaterialShadowProgram(MaterialRenderData &forward,
                                                                        bool alphaClipEnabled, bool rigidGeometry)
{
    const ShaderStagePair &stagePair = forward.programKey.stages;
    const auto &artifact = forward.shaderArtifact;
    const auto &forwardProgram = forward.shaderProgram;
    if (!artifact || !forwardProgram || artifact->key != forward.programKey ||
        !artifact->FindVariant(ShaderCompileTarget::Shadow))
        return {};
    const uint32_t slot = (alphaClipEnabled ? 1u : 0u) | (rigidGeometry ? 2u : 0u);
    auto &cachedShadow = forward.shadowShaderPrograms[slot];
    if (!cachedShadow || cachedShadow->GetVariantKey().program != forward.programKey ||
        cachedShadow->GetDescriptorSetLayout(0) != forwardProgram->GetDescriptorSetLayout(0)) {
        auto publication = m_shaderCache.MaterializeProgramVariant(
            artifact, ShaderCompileTarget::Shadow, forwardProgram, false, alphaClipEnabled, rigidGeometry);
        if (!publication) {
            INXLOG_ERROR("Failed to materialize committed Shadow variant for '", stagePair.ToString(), "'");
            return {};
        }
        cachedShadow = std::move(publication);
    }
    return cachedShadow;
}

bool InxVkCoreModular::PrepareMaterialShadowPipeline(const ShaderProgramPublication &program, MaterialCullMode cullMode,
                                                     VkFormat depthFormat, bool alphaClipEnabled)
{
    const ShadowPipelineKey key{program, vk::ToVkCullMode(cullMode), depthFormat, alphaClipEnabled};
    auto entry = m_shadowPipelineCache.find(key);
    if (entry != m_shadowPipelineCache.end()) {
        auto &cached = entry->second;
        if (cached.preparation.publish) {
            if (!cached.preparation.completion.IsComplete())
                return false;
            cached.pipeline = cached.preparation.publish();
            cached.preparation = {};
            if (cached.pipeline == VK_NULL_HANDLE)
                INXLOG_WARN("Failed to prepare linked Shadow pipeline for '",
                            program->GetProgramKey().stages.ToString(), "'");
        }
        return true;
    }

    MaterialPassPipelineDescriptor pass;
    pass.target = ShaderCompileTarget::Shadow;
    pass.depthFormat = rhi::FromVkFormat(depthFormat);
    RenderState state;
    state.cullMode = cullMode;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthCompareOp = MaterialCompareOp::LessOrEqual;
    state.alphaClipEnabled = alphaClipEnabled;

    auto description = MaterialPipelineDescription(state, pass);
    description.vertexEntryPoint = program->GetVertexEntryPoint().c_str();
    description.fragmentEntryPoint = program->GetFragmentEntryPoint().c_str();
    description.vertexInput = MeshVertexLayout(program->GetVertexReflection().GetInputs());

    auto &device = m_backend.Device().GetRhiDevice();
    auto inserted = m_shadowPipelineCache.try_emplace(key).first;
    try {
        const VkShaderModule fragmentModule = alphaClipEnabled ? program->GetFragmentModule() : VK_NULL_HANDLE;
        inserted->second.preparation = device.PrepareNativeGraphicsPipeline(
            description, program->GetVertexModule(), fragmentModule, program->GetPipelineLayout(), program);
    } catch (...) {
        m_shadowPipelineCache.erase(inserted);
        throw;
    }
    if (inserted->second.preparation.publish && inserted->second.preparation.completion.IsComplete()) {
        inserted->second.pipeline = inserted->second.preparation.publish();
        inserted->second.preparation = {};
        if (!inserted->second.pipeline)
            INXLOG_WARN("Failed to prepare linked Shadow pipeline for '", program->GetProgramKey().stages.ToString(),
                        "'");
        return true;
    }
    return false;
}

void InxVkCoreModular::WaitPreparedScenePipelines()
{
    m_materialPipelineManager.WaitAndPublishPreparedScenePipelines();
    for (auto &[key, cached] : m_shadowPipelineCache) {
        if (!cached.preparation.publish)
            continue;
        if (!cached.preparation.completion.IsComplete())
            JobSystem::Get().WaitPassiveCompletion(cached.preparation.completion);
        cached.pipeline = cached.preparation.publish();
        cached.preparation = {};
        if (!cached.pipeline)
            INXLOG_WARN("Failed to prepare linked Shadow pipeline for '",
                        key.program->GetProgramKey().stages.ToString(), "'");
    }
}

VkDescriptorSet InxVkCoreModular::EnsureMaterialShadowPipeline(const std::shared_ptr<InxMaterial> &material,
                                                               VkFormat depthFormat, const ShaderProgram *&outProgram,
                                                               VkPipeline &outPipeline, bool rigidGeometry)
{
    outProgram = nullptr;
    outPipeline = {};
    if (!m_shadowPipelineReady || depthFormat == VK_FORMAT_UNDEFINED || !material)
        return {};
    auto *forward = ResolveMeshMaterial(material);
    if (!forward)
        return {};
    const auto &renderState = material->GetRenderState();
    const bool alphaClipEnabled = renderState.alphaClipEnabled || forward->programKey.authoredClip;
    const auto program = ResolveMaterialShadowProgram(*forward, alphaClipEnabled, rigidGeometry);
    if (!program)
        return {};
    const MaterialCullMode cullMode = renderState.cullMode;
    const ShadowPipelineKey key{program, vk::ToVkCullMode(cullMode), depthFormat, alphaClipEnabled};
    auto cached = m_shadowPipelineCache.find(key);
    if (cached == m_shadowPipelineCache.end()) {
        (void)PrepareMaterialShadowPipeline(program, cullMode, depthFormat, alphaClipEnabled);
        cached = m_shadowPipelineCache.find(key);
    }
    if (cached != m_shadowPipelineCache.end() && cached->second.preparation.publish) {
        if (!cached->second.preparation.completion.IsComplete())
            JobSystem::Get().WaitPassiveCompletion(cached->second.preparation.completion);
        cached.operator->()->second.pipeline = cached->second.preparation.publish();
        cached->second.preparation = {};
        if (!cached->second.pipeline)
            INXLOG_WARN("Failed to prepare linked Shadow pipeline for '", program->GetProgramKey().stages.ToString(),
                        "'");
    }
    if (cached == m_shadowPipelineCache.end() || !cached->second.pipeline)
        return {};

    const auto *descriptor = forward->materialDescSet;
    if (program->UsesBindlessTextureABI())
        m_backend.Device().GetRhiDevice().MarkBindlessTexturesUsed(descriptor->bindlessTextureIndices.data(),
                                                                   descriptor->bindlessTextureIndices.size());
    outProgram = program.get();
    outPipeline = cached->second.pipeline;
    return descriptor->descriptorSet;
}

// ============================================================================
// GPU Material Preview
// ============================================================================

std::shared_ptr<PreviewImage> InxVkCoreModular::BeginMaterialPreviewGPU(const std::shared_ptr<InxMaterial> &material,
                                                                        int size, bool &progressed,
                                                                        bool *texturePending)
{
    if (!material || size <= 0 || !m_materialPipelineManagerInitialized)
        return nullptr;

    if (!m_gpuMaterialPreview) {
        m_gpuMaterialPreview = std::make_unique<GPUMaterialPreview>(this);
        progressed = true;
    }

    return m_gpuMaterialPreview->BeginRender(*material, size, progressed, texturePending);
}

bool InxVkCoreModular::PrepareMeshPreviewMaterials(const std::vector<std::shared_ptr<InxMaterial>> &sources,
                                                   std::vector<std::shared_ptr<InxMaterial>> &prepared,
                                                   bool &progressed)
{
    if (!m_materialPipelineManagerInitialized)
        return false;
    if (!m_gpuMeshPreview) {
        m_gpuMeshPreview = std::make_unique<GPUMeshPreview>(this);
        progressed = true;
    }
    return m_gpuMeshPreview->PrepareMaterials(sources, prepared, progressed);
}

std::shared_ptr<PreviewImage>
InxVkCoreModular::BeginMeshPreviewGPU(const InxMesh &mesh, const std::vector<std::shared_ptr<InxMaterial>> &materials,
                                      int size, std::shared_ptr<PreviewGeometryUpload> &geometry, bool &progressed,
                                      bool &materialsChanged)
{
    if (!m_gpuMeshPreview) {
        materialsChanged = true;
        return nullptr;
    }
    return m_gpuMeshPreview->BeginRender(mesh, materials, size, geometry, progressed, materialsChanged);
}

uint64_t InxVkCoreModular::RenderMeshPreviewGPUImGuiCamera(const InxMesh &mesh,
                                                           const std::vector<std::shared_ptr<InxMaterial>> &materials,
                                                           int size, const glm::mat4 &view, const glm::mat4 &proj,
                                                           const glm::vec3 &cameraPos,
                                                           std::shared_ptr<PreviewGeometryUpload> &geometry,
                                                           bool &progressed, bool cloneMaterials)
{
    if (size <= 0 || !m_materialPipelineManagerInitialized)
        return 0;

    if (!m_gpuMeshPreview) {
        m_gpuMeshPreview = std::make_unique<GPUMeshPreview>(this);
        progressed = true;
    }

    return m_gpuMeshPreview->RenderToImGuiTextureCamera(mesh, materials, size, view, proj, cameraPos, geometry,
                                                        progressed, cloneMaterials);
}

uint64_t InxVkCoreModular::GetMeshPreviewDisplayTextureId() const
{
    return m_gpuMeshPreview ? m_gpuMeshPreview->GetDisplayTextureId() : 0;
}

MeshIndexFormat InxVkCoreModular::GetObjectIndexFormat(uint64_t objectId) const
{
    const auto it = m_perObjectBuffers.find(objectId);
    if (it == m_perObjectBuffers.end() || !it->second.indexBuffer)
        throw std::out_of_range("Object has no published GPU index buffer");
    return it->second.indexFormat;
}

uint64_t InxVkCoreModular::GetObjectIndexBufferBytes(uint64_t objectId) const
{
    const auto it = m_perObjectBuffers.find(objectId);
    if (it == m_perObjectBuffers.end() || !it->second.indexBuffer)
        return 0;
    return it->second.indexBuffer->GetSize();
}

uint64_t InxVkCoreModular::RenderModelAnimationPreview(const std::shared_ptr<InxMesh> &mesh, const std::string &take,
                                                       float seconds, int size, uint64_t dependencyRevision)
{
    if (!m_materialPipelineManagerInitialized)
        return 0;
    if (!m_gpuAnimationPreview)
        m_gpuAnimationPreview = std::make_unique<GPUMeshPreview>(this);
    return m_gpuAnimationPreview->RenderAnimation(mesh, take, seconds, size, dependencyRevision);
}

} // namespace infernux
