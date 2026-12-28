#include "MaterialPipelineManager.h"
#include "MaterialPipelineState.h"
#include "MeshVertexLayout.h"
#include "MsaaPolicy.h"
#include "vk/VkDeviceContext.h"
#include "vk/VulkanRhiDevice.h"
#include <algorithm>
#include <core/log/InxLog.h>
#include <platform/filesystem/InxPath.h>
#include <stdexcept>

namespace infernux
{

namespace
{

void HashCombine(size_t &hash, size_t value)
{
    hash ^= value + static_cast<size_t>(0x9e3779b97f4a7c15ull) + (hash << 6u) + (hash >> 2u);
}

rhi::GraphicsPipelineDesc DescribeMaterialPipeline(const ShaderProgram &program, const RenderState &state,
                                                   const MaterialPassPipelineDescriptor &pass)
{
    auto description = MaterialPipelineDescription(state, pass);
    description.vertexEntryPoint = program.GetVertexEntryPoint().c_str();
    description.fragmentEntryPoint = program.GetFragmentEntryPoint().c_str();
    description.vertexInput = MeshVertexLayout(program.GetVertexReflection().GetInputs());
    return description;
}

} // namespace

size_t MaterialPassRenderDataKeyHash::operator()(const MaterialPassRenderDataKey &key) const noexcept
{
    size_t hash = std::hash<std::string>{}(key.materialKey);
    HashCombine(hash, ShaderProgramVariantKeyHash{}(key.programKey));
    HashCombine(hash, MaterialPassPipelineDescriptorHash{}(key.pipeline));
    HashCombine(hash, key.renderStateHash);
    return hash;
}

bool MaterialPipelineManager::IsPipelineSharedByOthers(const std::string &excludeName, VkPipeline pipeline) const
{
    for (const auto &[name, data] : m_renderDataMap) {
        if (name == excludeName || !data)
            continue;
        if (data->pipeline == pipeline)
            return true;
    }
    for (const auto &[key, data] : m_passRenderDataMap) {
        (void)key;
        if (data && data->pipeline == pipeline)
            return true;
    }
    return false;
}

MaterialPipelineManager::~MaterialPipelineManager()
{
    Shutdown();
}

void MaterialPipelineManager::Initialize(vk::VkDeviceContext &context, VkFormat colorFormat, VkFormat depthFormat,
                                         VkSampleCountFlagBits sampleCount, ShaderProgramCache &shaderProgramCache,
                                         GpuRetirementQueue *deletionQueue)
{
    AdvancePipelinePublicationGeneration();
    m_device = context.GetDevice();
    m_rhiDevice = &context.GetRhiDevice();
    m_allocator = context.GetVmaAllocator();
    m_physicalDevice = context.GetPhysicalDevice();
    m_colorFormat = colorFormat;
    m_depthFormat = depthFormat;
    m_sampleCount = sampleCount;
    m_shaderProgramCache = &shaderProgramCache;
    const auto &caps = context.GetCapabilities();
    m_shaderDeviceContractKey = rhi::ComputeDeviceShaderContractKey(caps.portable, caps.BackendName());
    m_deletionQueue = deletionQueue;

    // Initialize shader program cache
    m_shaderProgramCache->Initialize(m_device);
    m_shaderProgramCache->SetDeviceContractKey(m_shaderDeviceContractKey);

    // Material descriptors are immutable copy-on-write publications. Keeping
    // set 0 in the ordinary persistent arena avoids requiring optional
    // per-descriptor-type UPDATE_AFTER_BIND features (notably storage buffers
    // on mobile GPUs) without weakening live-update correctness.
    ShaderProgram::SetUpdateAfterBindEnabled(false);
    m_descriptorManager.SetUpdateAfterBindEnabled(false);
    m_descriptorManager.SetRetirementQueue(deletionQueue);
    m_descriptorManager.Initialize(m_allocator, m_device, m_physicalDevice, &m_rhiDevice->GetDescriptorManager());
}

void MaterialPipelineManager::Shutdown(bool skipWaitIdle)
{
    if (m_device == VK_NULL_HANDLE) {
        return;
    }

    AdvancePipelinePublicationGeneration();

    if (!skipWaitIdle) {
        vkDeviceWaitIdle(m_device);
    }

    for (auto &[hash, work] : m_preparedScenePipelines)
        if (!work.completion.IsComplete())
            JobSystem::Get().WaitPassiveCompletion(work.completion);
    m_preparedScenePipelines.clear();
    m_preparedScenePipelinePrograms.clear();
    m_failedScenePipelines.clear();
    m_unreferencedPipelineOrder.clear();

    // Release render-data publications before tearing down the shader program cache
    // so shared ShaderProgram handles release while m_device is still valid.
    m_passRenderDataMap.clear();
    m_renderDataMap.clear();
    m_failedForwardPipelineHashes.clear();
    m_pipelinePrograms.clear();

    // Shutdown descriptor manager
    m_descriptorManager.Shutdown();

    // Shutdown shader program cache
    if (m_shaderProgramCache) {
        m_shaderProgramCache->Shutdown();
        m_shaderProgramCache = nullptr;
    }

    // Destroy all pipelines
    for (auto &[hash, pipeline] : m_pipelineCache) {
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, pipeline, nullptr);
        }
    }
    m_pipelineCache.clear();

    m_defaultRenderData = nullptr;
    m_device = VK_NULL_HANDLE;
    m_rhiDevice = nullptr;
    m_allocator = VK_NULL_HANDLE;
    m_physicalDevice = VK_NULL_HANDLE;
    m_deletionQueue = nullptr;
}

bool MaterialPipelineManager::ReconfigureSampleCount(VkSampleCountFlagBits sampleCount)
{
    if (sampleCount == m_sampleCount)
        return true;
    if (m_device == VK_NULL_HANDLE || !m_deletionQueue)
        throw std::logic_error("Material pipeline MSAA reconfiguration requires an initialized retirement queue");

    struct PreparedGeneration
    {
        explicit PreparedGeneration(VkDevice target) : device(target)
        {
        }

        ~PreparedGeneration()
        {
            for (const auto &[hash, work] : pending)
                if (work.completion.IsValid() && !work.completion.IsComplete())
                    JobSystem::Get().WaitPassiveCompletion(work.completion);
            for (const auto &[hash, pipeline] : pipelines)
                if (pipeline != VK_NULL_HANDLE)
                    vkDestroyPipeline(device, pipeline, nullptr);
        }

        VkDevice device;
        std::unordered_map<size_t, vk::NativeGraphicsPipelinePreparation> pending;
        std::unordered_map<size_t, VkPipeline> pipelines;
        std::unordered_map<size_t, ShaderProgramPublication> programs;
        std::unordered_map<std::string, std::pair<VkPipeline, size_t>> forward;
    } prepared(m_device);

    const MaterialPassPipelineDescriptor newDefault =
        GetDefaultPassPipelineDescriptorFor(sampleCount, ShaderCompileTarget::Forward);
    const auto preparePipeline = [&](size_t hash, const ShaderProgramPublication &program, const RenderState &state,
                                     const MaterialPassPipelineDescriptor &pass) {
        if (GetCachedPipeline(hash) != VK_NULL_HANDLE)
            return;
        // Insert storage before scheduling so the transaction owns every submitted job.
        auto [entry, inserted] = prepared.pending.try_emplace(hash);
        if (!inserted)
            return;
        prepared.programs.try_emplace(hash, program);
        auto &work = entry->second;
        const auto description = DescribeMaterialPipeline(*program, state, pass);
        work = m_rhiDevice->PrepareNativeGraphicsPipeline(description, program->GetVertexModule(),
                                                          program->GetFragmentModule(), program->GetPipelineLayout(),
                                                          program);
    };

    for (const auto &[name, data] : m_renderDataMap) {
        if (!data || !data->isValid || !data->material || !data->shaderProgram)
            continue;
        size_t hash = data->material->GetPipelineHash();
        hash = FoldPassPipelineHash(
            hash, newDefault,
            ShaderProgramVariantKey{data->programKey, ShaderCompileTarget::Forward, m_shaderDeviceContractKey});
        if (data->pipeline != VK_NULL_HANDLE)
            preparePipeline(hash, data->shaderProgram, data->material->GetRenderState(), newDefault);
        prepared.forward.emplace(name, std::make_pair(data->pipeline, hash));
    }

    // Explicit view passes already key their PSOs by the resolved attachment
    // contract. A change of the default does not change those contracts.
    // Every distinct pipeline can compile concurrently. Publish only after
    // the entire attachment generation is ready.
    for (auto &[hash, work] : prepared.pending) {
        JobSystem::Get().WaitPassiveCompletion(work.completion);
        auto &pipeline = prepared.pipelines[hash];
        pipeline = work.publish();
        if (pipeline == VK_NULL_HANDLE) {
            INXLOG_ERROR("MaterialPipelineManager: failed to prepare ", static_cast<int>(sampleCount),
                         "x MSAA pipeline generation");
            return false;
        }
    }
    const auto pipelineFor = [&](size_t hash) {
        const auto replacement = prepared.pipelines.find(hash);
        return replacement == prepared.pipelines.end() ? GetCachedPipeline(hash) : replacement->second;
    };

    EvictUnreferencedPipelines();

    std::unordered_set<VkPipeline> retiredPipelines;
    retiredPipelines.reserve(prepared.forward.size());
    for (const auto &[name, data] : m_renderDataMap) {
        if (data && data->pipeline != VK_NULL_HANDLE && prepared.forward.find(name) != prepared.forward.end())
            retiredPipelines.insert(data->pipeline);
    }

    m_pipelineCache.reserve(m_pipelineCache.size() + prepared.pipelines.size());
    m_sampleCount = sampleCount;

    for (auto &[name, replacement] : prepared.forward) {
        auto existing = m_renderDataMap.find(name);
        if (existing == m_renderDataMap.end() || !existing->second)
            continue;
        auto &data = *existing->second;
        data.pipeline = replacement.first != VK_NULL_HANDLE ? pipelineFor(replacement.second) : VK_NULL_HANDLE;
        data.pipelineHash = replacement.second;
        if (data.pipeline != VK_NULL_HANDLE)
            TouchCachedPipeline(data.pipelineHash);
        if (data.material)
            data.material->ClearPipelineDirty();
    }
    m_failedForwardPipelineHashes.clear();
    m_pipelineCache.merge(prepared.pipelines);
    m_pipelinePrograms.merge(prepared.programs);

    for (VkPipeline pipeline : retiredPipelines)
        RetirePipelineIfUnreferenced(pipeline, true);

    AdvancePipelinePublicationGeneration();

    return true;
}

VkShaderModule MaterialPipelineManager::CreateShaderModule(const std::vector<char> &code)
{
    if (code.empty()) {
        INXLOG_ERROR("Cannot create shader module from empty code");
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t *>(code.data());

    VkShaderModule shaderModule;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        INXLOG_ERROR("Failed to create shader module");
        return VK_NULL_HANDLE;
    }

    return shaderModule;
}

MaterialRenderData *MaterialPipelineManager::GetRenderData(const std::string &materialName)
{
    auto it = m_renderDataMap.find(materialName);
    if (it != m_renderDataMap.end() && it->second->isValid) {
        return it->second.get();
    }
    return nullptr;
}

bool MaterialPipelineManager::HasRenderData(const std::string &materialName) const
{
    auto it = m_renderDataMap.find(materialName);
    return it != m_renderDataMap.end() && it->second->isValid;
}

MaterialRenderData *MaterialPipelineManager::GetDefaultRenderData()
{
    return m_defaultRenderData;
}

MaterialPassPipelineDescriptor
MaterialPipelineManager::GetDefaultPassPipelineDescriptor(ShaderCompileTarget target) const
{
    return GetDefaultPassPipelineDescriptorFor(m_sampleCount, target);
}

MaterialPassPipelineDescriptor
MaterialPipelineManager::GetDefaultPassPipelineDescriptorFor(VkSampleCountFlagBits sampleCount,
                                                             ShaderCompileTarget target) const
{
    MaterialPassPipelineDescriptor pipeline;
    pipeline.target = target;
    pipeline.samples = ToRhiSampleCount(static_cast<int>(sampleCount));
    pipeline.depthFormat =
        m_depthFormat == VK_FORMAT_UNDEFINED ? rhi::PixelFormat::Undefined : rhi::FromVkFormat(m_depthFormat);
    switch (target) {
    case ShaderCompileTarget::Depth:
    case ShaderCompileTarget::Shadow:
        break;
    case ShaderCompileTarget::Picking:
        pipeline.colorFormats = {rhi::PixelFormat::RG32UInt};
        pipeline.samples = rhi::SampleCount::One;
        break;
    case ShaderCompileTarget::RaySurface:
        pipeline.colorFormats = {rhi::PixelFormat::RGBA32UInt, rhi::PixelFormat::RG16SFloat};
        pipeline.depthFormat = rhi::PixelFormat::D32SFloat;
        pipeline.samples = rhi::SampleCount::One;
        break;
    case ShaderCompileTarget::Forward:
    case ShaderCompileTarget::ForwardPlus:
        pipeline.colorFormats = {rhi::FromVkFormat(m_colorFormat)};
        break;
    case ShaderCompileTarget::GBuffer:
        pipeline.colorFormats.assign(kGBufferColorFormats.begin(), kGBufferColorFormats.end());
        pipeline.samples = rhi::SampleCount::One;
        break;
    case ShaderCompileTarget::Motion:
        pipeline.colorFormats = {rhi::PixelFormat::RG16SFloat};
        pipeline.samples = rhi::SampleCount::One;
        break;
    case ShaderCompileTarget::Normal:
    case ShaderCompileTarget::BaseColor:
        pipeline.colorFormats = {rhi::PixelFormat::RGBA16SFloat};
        break;
    case ShaderCompileTarget::Count:
        break;
    }
    return pipeline;
}

bool MaterialPipelineManager::IsMaterialDescriptorSetCompatible(const ShaderProgram &forward, const ShaderProgram &pass)
{
    const auto hasSameUniformLayout = [](const MaterialUBOLayout *lhs, const MaterialUBOLayout *rhs) {
        if (!lhs || !rhs)
            return lhs == rhs;
        if (lhs->binding != rhs->binding || lhs->size != rhs->size || lhs->members.size() != rhs->members.size())
            return false;
        for (const auto &member : lhs->members) {
            const auto other = std::find_if(rhs->members.begin(), rhs->members.end(),
                                            [&](const ShaderValueLayout &value) { return value.name == member.name; });
            if (other == rhs->members.end() || !(*other == member))
                return false;
        }
        return true;
    };

    if ((pass.GetMaterialUBOLayout() &&
         !hasSameUniformLayout(forward.GetMaterialUBOLayout(), pass.GetMaterialUBOLayout())) ||
        (pass.GetVertexMaterialUBOLayout() &&
         !hasSameUniformLayout(forward.GetVertexMaterialUBOLayout(), pass.GetVertexMaterialUBOLayout())) ||
        (pass.UsesBindlessTextureABI() && !forward.UsesBindlessTextureABI()) ||
        (pass.GetBindlessTextureIndexLayout() &&
         !hasSameUniformLayout(forward.GetBindlessTextureIndexLayout(), pass.GetBindlessTextureIndexLayout())))
        return false;

    // Bindings are linked in (set, binding) order. A borrowed Forward set-0
    // descriptor set is ABI-compatible whenever every set-0 binding consumed by
    // the pass exists in Forward with matching type, count, read-only contract,
    // and superset stage visibility.
    const auto &forwardBindings = forward.GetDescriptorBindings();
    const auto &passBindings = pass.GetDescriptorBindings();
    const auto materialEnd = [](const auto &bindings) {
        return std::find_if(bindings.begin(), bindings.end(), [](const auto &binding) { return binding.set != 0; });
    };
    auto fwdIt = forwardBindings.begin();
    const auto fwdEnd = materialEnd(forwardBindings);
    const auto passEnd = materialEnd(passBindings);
    for (auto passIt = passBindings.begin(); passIt != passEnd; ++passIt) {
        while (fwdIt != fwdEnd && fwdIt->binding < passIt->binding)
            ++fwdIt;
        if (fwdIt == fwdEnd || fwdIt->binding != passIt->binding || fwdIt->type != passIt->type ||
            fwdIt->descriptorCount != passIt->descriptorCount || (passIt->stageFlags & ~fwdIt->stageFlags) != 0 ||
            fwdIt->name != passIt->name || (fwdIt->readOnly && !passIt->readOnly))
            return false;
    }
    return true;
}

size_t MaterialPipelineManager::FoldPassPipelineHash(size_t baseHash, const MaterialPassPipelineDescriptor &pipeline,
                                                     const ShaderProgramVariantKey &programKey)
{
    HashCombine(baseHash, MaterialPassPipelineDescriptorHash{}(pipeline));
    HashCombine(baseHash, ShaderProgramVariantKeyHash{}(programKey));
    return baseHash;
}

MaterialPassRenderData *
MaterialPipelineManager::GetOrCreatePassRenderData(std::shared_ptr<InxMaterial> material,
                                                   ShaderProgramPublication programPublication,
                                                   const MaterialPassPipelineDescriptor &pipeline)
{
    if (!programPublication)
        return nullptr;
    const ShaderProgram &program = *programPublication;
    if (!material || !pipeline.IsValid() || program.GetCompileTarget() != pipeline.target)
        return nullptr;

    MaterialRenderData *forward = GetRenderData(material->GetMaterialKey());
    if (!forward || !forward->isValid || !forward->shaderProgram || forward->descriptorSet == VK_NULL_HANDLE ||
        !IsDescriptorSetLive(forward->descriptorSet))
        return nullptr;
    if (program.GetVariantKey().program != forward->programKey ||
        ((pipeline.target != ShaderCompileTarget::Forward || program.GetVariantKey().visibleInstances) &&
         program.GetDescriptorSetLayout(0) != forward->shaderProgram->GetDescriptorSetLayout(0))) {
        INXLOG_ERROR("Semantic material pipeline does not belong to the committed Forward generation");
        return nullptr;
    }
    if (!IsMaterialDescriptorSetCompatible(*forward->shaderProgram, program)) {
        INXLOG_ERROR("Material pass '", ShaderCompileTargetName(pipeline.target), "' changed set-0 ABI for '",
                     material->GetName(), "'; linked variants must preserve the Forward material layout");
        return nullptr;
    }

    const ShaderProgramVariantKey programKey = program.GetVariantKey();
    MaterialPassRenderDataKey key{material->GetMaterialKey(), programKey, pipeline, material->GetRenderState().Hash()};
    auto existing = m_passRenderDataMap.find(key);
    if (existing != m_passRenderDataMap.end() && existing->second && existing->second->isValid) {
        auto &cached = *existing->second;
        if (cached.shaderProgram.get() == &program && cached.pipelineLayout == program.GetPipelineLayout()) {
            // Pass pipelines borrow set 0 from the Forward generation. Refresh
            // that borrowed handle on every cache hit so an unusual invalidation
            // order cannot resurrect a retired descriptor.
            cached.material = material;
            cached.descriptorSet = forward->descriptorSet;
            return &cached;
        }

        const VkPipeline stalePipeline = cached.pipeline;
        m_passRenderDataMap.erase(existing);
        RetirePipelineIfUnreferenced(stalePipeline);
    }

    auto data = std::make_unique<MaterialPassRenderData>();
    data->key = key;
    data->material = material;
    data->shaderProgram = std::move(programPublication);
    data->pipelineLayout = program.GetPipelineLayout();
    data->descriptorSet = forward->descriptorSet;
    data->pipelineHash = FoldPassPipelineHash(material->GetPipelineHash(), pipeline, programKey);

    data->pipeline =
        AcquireScenePipeline(data->pipelineHash, data->shaderProgram, material->GetRenderState(), pipeline);
    if (data->pipeline == VK_NULL_HANDLE)
        return nullptr;
    data->isValid = true;

    MaterialPassRenderData *result = data.get();
    m_passRenderDataMap.emplace(std::move(key), std::move(data));
    return result;
}

VkPipeline MaterialPipelineManager::GetCachedPipeline(size_t pipelineHash) const
{
    auto it = m_pipelineCache.find(pipelineHash);
    if (it != m_pipelineCache.end()) {
        return it->second;
    }
    return VK_NULL_HANDLE;
}

// ============================================================================
// New Shader Reflection API
// ============================================================================

MaterialRenderData *
MaterialPipelineManager::GetOrCreateRenderData(std::shared_ptr<InxMaterial> material,
                                               std::shared_ptr<const ShaderProgramArtifact> shaderArtifact)
{
    const auto &programKey = shaderArtifact->key;
    const std::string name = material->GetMaterialKey();
    size_t currentHash = material->GetPipelineHash();
    currentHash = FoldPassPipelineHash(
        currentHash, GetDefaultPassPipelineDescriptor(),
        ShaderProgramVariantKey{programKey, ShaderCompileTarget::Forward, m_shaderDeviceContractKey});

    // A changed configuration is prepared transactionally below. The current
    // generation stays active until both the new pipeline and descriptor set
    // have been created successfully.
    auto it = m_renderDataMap.find(name);
    MaterialRenderData *lastKnownGood = nullptr;
    if (it != m_renderDataMap.end()) {
        if (it->second->isValid) {
            if (it->second->pipelineHash == currentHash) {
                material->ClearPipelineDirty();
                it->second->material = material; // update cached reference
                return it->second.get();
            }
            lastKnownGood = it->second.get();
            const auto failed = m_failedForwardPipelineHashes.find(name);
            if (failed != m_failedForwardPipelineHashes.end() && failed->second == currentHash) {
                material->ClearPipelineDirty();
                lastKnownGood->material = material;
                return lastKnownGood;
            }
            INXLOG_INFO("Material '", name, "' config changed, preparing replacement pipeline");
        } else {
            // Render data exists but is invalid (previous creation attempt failed).
            // Only retry if the material config actually changed (user might have fixed it).
            if (it->second->pipelineHash == currentHash) {
                // Config unchanged since last failure — don't spam retries every frame.
                return nullptr;
            }
            INXLOG_INFO("Material '", name, "' config changed after failure, retrying pipeline creation");
        }
    }

    const auto keepLastKnownGood = [&]() -> MaterialRenderData * {
        m_failedForwardPipelineHashes[name] = currentHash;
        if (!lastKnownGood) {
            auto failed = m_renderDataMap.find(name);
            if (failed == m_renderDataMap.end()) {
                auto failedData = std::make_unique<MaterialRenderData>();
                failedData->material = material;
                failedData->pipelineHash = currentHash;
                failedData->programKey = programKey;
                failedData->isValid = false;
                m_renderDataMap[name] = std::move(failedData);
            } else {
                failed->second->material = material;
                failed->second->pipelineHash = currentHash;
                failed->second->programKey = programKey;
                failed->second->isValid = false;
            }
            return nullptr;
        }
        material->ClearPipelineDirty();
        lastKnownGood->material = material;
        return lastKnownGood;
    };

    const auto *forward = shaderArtifact->FindPassCode(ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV);
    if (!forward || !forward->vertex) {
        INXLOG_ERROR("Material has no SPIR-V Forward graphics program: ", name);
        return keepLastKnownGood();
    }
    ShaderProgramPublication program = m_shaderProgramCache->GetOrCreateProgram(
        {programKey, ShaderCompileTarget::Forward}, forward->vertex->code, forward->fragment->code,
        {shaderArtifact->domain, forward->vertex->name, forward->fragment->name, *forward->module, *forward->module});
    if (!program || !program->IsValid()) {
        INXLOG_ERROR("Failed to get shader program for material: ", name);
        return keepLastKnownGood();
    }

    // Create new render data
    auto renderData = std::make_unique<MaterialRenderData>();
    renderData->material = material;
    renderData->pipelineHash = currentHash;
    renderData->programKey = programKey;
    renderData->shaderProgram = program;
    renderData->shaderArtifact = std::move(shaderArtifact);
    renderData->vertModule = program->GetVertexModule();
    renderData->fragModule = program->GetFragmentModule();
    renderData->pipelineLayout = program->GetPipelineLayout();

    // Semantic passes share the Forward layout and descriptor set. Only the
    // default Forward draw needs the matching Vulkan pipeline. Keep replacement
    // transactional when the previous generation already used that pipeline.
    if (!material->IsRenderPublication() || (lastKnownGood && lastKnownGood->pipeline != VK_NULL_HANDLE)) {
        renderData->pipeline = AcquireDefaultForwardPipeline(*renderData);
        if (renderData->pipeline == VK_NULL_HANDLE) {
            INXLOG_ERROR("Failed to create pipeline for material: ", name);
            return keepLastKnownGood();
        }
    }

    renderData->materialDescSet = m_descriptorManager.GetOrCreateDescriptorSet(*material, *program);
    if (!renderData->materialDescSet || renderData->materialDescSet->descriptorSet == VK_NULL_HANDLE) {
        INXLOG_ERROR("Failed to create descriptor set for material: ", name);
        return keepLastKnownGood();
    }
    renderData->descriptorSet = renderData->materialDescSet->descriptorSet;
    renderData->isValid = true;

    // Commit only after the full replacement is valid. Semantic pass entries
    // borrow Forward set 0 and are invalidated at this same commit point.
    // A pass can only be created from a live Forward entry. New publications
    // therefore have no borrowers, even when other materials use this shader.
    if (it != m_renderDataMap.end()) {
        const uint64_t pipelineGenBeforeRemove = m_pipelinePublicationGeneration;
        RemovePassRenderData(name);
        if (m_pipelinePublicationGeneration == pipelineGenBeforeRemove)
            AdvancePipelinePublicationGeneration();
    }
    m_failedForwardPipelineHashes.erase(name);
    material->ClearPipelineDirty();

    MaterialRenderData *result = renderData.get();
    m_renderDataMap[name] = std::move(renderData);

    return result;
}

bool MaterialPipelineManager::PrepareScenePassPipeline(const InxMaterial &material, size_t materialHash,
                                                       const ShaderProgramPublication &program,
                                                       const MaterialPassPipelineDescriptor &pass)
{
    const auto hash = FoldPassPipelineHash(materialHash, pass, program->GetVariantKey());
    if (const auto cached = m_pipelineCache.find(hash); cached != m_pipelineCache.end() && cached->second) {
        const auto progIt = m_pipelinePrograms.find(hash);
        if (progIt == m_pipelinePrograms.end() || progIt->second.get() == program.get()) {
            TouchCachedPipeline(hash);
            return true;
        }
        DestroyCachedPipeline(hash);
    }
    if (m_failedScenePipelines.count(hash))
        return true;
    if (m_preparedScenePipelines.find(hash) == m_preparedScenePipelines.end()) {
        const auto &renderState = material.GetRenderState();
        const auto resolvedState = ResolveMaterialPassState(renderState, pass);
        const bool needsCoverage = renderState.alphaClipEnabled || program->GetVariantKey().program.authoredClip;
        const bool useEarlyZFragment = (!needsCoverage || !resolvedState.depthWriteEnable) &&
                                       resolvedState.depthTestEnable && !resolvedState.stencilTestEnable &&
                                       pass.target != ShaderCompileTarget::Shadow;
        const auto description = DescribeMaterialPipeline(*program, renderState, pass);
        const auto fragmentModule =
            (pass.target == ShaderCompileTarget::Depth && pass.colorFormats.empty() && !needsCoverage)
                ? decltype(program->GetFragmentModule()){}
                : program->GetFragmentModule();
        auto earlyZSpirv =
            useEarlyZFragment && fragmentModule ? program->BuildEarlyZFragmentSpirv() : std::vector<char>{};
        auto entry = m_preparedScenePipelines.try_emplace(hash).first;
        m_preparedScenePipelinePrograms[hash] = program;
        try {
            entry->second = m_rhiDevice->PrepareNativeGraphicsPipeline(description, program->GetVertexModule(),
                                                                       fragmentModule, program->GetPipelineLayout(),
                                                                       program, std::move(earlyZSpirv));
        } catch (...) {
            m_preparedScenePipelines.erase(entry);
            m_preparedScenePipelinePrograms.erase(hash);
            throw;
        }
    }
    return PublishScenePipeline(hash);
}

void MaterialPipelineManager::WaitAndPublishPreparedScenePipelines()
{
    if (m_preparedScenePipelines.empty())
        return;
    std::vector<size_t> pendingHashes;
    pendingHashes.reserve(m_preparedScenePipelines.size());
    for (const auto &[hash, prep] : m_preparedScenePipelines) {
        if (!prep.completion.IsComplete())
            JobSystem::Get().WaitPassiveCompletion(prep.completion);
        pendingHashes.push_back(hash);
    }
    for (const size_t hash : pendingHashes)
        (void)PublishScenePipeline(hash);
}

bool MaterialPipelineManager::PublishScenePipeline(size_t hash)
{
    auto entry = m_preparedScenePipelines.find(hash);
    if (!entry->second.completion.IsComplete())
        return false;
    ShaderProgramPublication program;
    if (auto progIt = m_preparedScenePipelinePrograms.find(hash); progIt != m_preparedScenePipelinePrograms.end()) {
        program = std::move(progIt->second);
        m_preparedScenePipelinePrograms.erase(progIt);
    }
    auto [cached, inserted] = m_pipelineCache.try_emplace(hash);
    if (inserted)
        cached->second = entry->second.publish();
    m_preparedScenePipelines.erase(entry);
    if (!cached->second) {
        m_pipelineCache.erase(cached);
        m_failedScenePipelines.insert(hash);
        INXLOG_ERROR("Scene material pipeline worker failed to create a Vulkan pipeline");
    } else {
        if (program)
            m_pipelinePrograms[hash] = std::move(program);
        TouchCachedPipeline(hash);
    }
    return true;
}

VkPipeline MaterialPipelineManager::AcquireScenePipeline(size_t hash, const ShaderProgramPublication &program,
                                                         const RenderState &state,
                                                         const MaterialPassPipelineDescriptor &pass)
{
    if (const auto cached = m_pipelineCache.find(hash); cached != m_pipelineCache.end() && cached->second) {
        const auto progIt = m_pipelinePrograms.find(hash);
        if (progIt == m_pipelinePrograms.end() || progIt->second.get() == program.get()) {
            TouchCachedPipeline(hash);
            return cached->second;
        }
        DestroyCachedPipeline(hash);
    }
    if (const auto entry = m_preparedScenePipelines.find(hash); entry != m_preparedScenePipelines.end()) {
        JobSystem::Get().WaitPassiveCompletion(entry->second.completion);
        PublishScenePipeline(hash);
        if (auto published = GetCachedPipeline(hash); published)
            return published;
    }
    if (m_failedScenePipelines.count(hash))
        return {};
    const auto pipeline = CreatePipelineWithProgram(program.get(), state, pass);
    if (pipeline) {
        m_pipelineCache.emplace(hash, pipeline);
        m_pipelinePrograms[hash] = program;
        TouchCachedPipeline(hash);
    }
    return pipeline;
}

VkPipeline MaterialPipelineManager::AcquireDefaultForwardPipeline(const MaterialRenderData &data)
{
    return AcquireScenePipeline(data.pipelineHash, data.shaderProgram, data.material->GetRenderState(),
                                GetDefaultPassPipelineDescriptor());
}

VkPipeline MaterialPipelineManager::ResolveDefaultForwardPipeline(MaterialRenderData &data)
{
    if (data.pipeline != VK_NULL_HANDLE)
        return data.pipeline;
    const auto &name = data.material->GetMaterialKey();
    const auto failed = m_failedForwardPipelineHashes.find(name);
    if (failed != m_failedForwardPipelineHashes.end() && failed->second == data.pipelineHash)
        return VK_NULL_HANDLE;
    data.pipeline = AcquireDefaultForwardPipeline(data);
    if (data.pipeline == VK_NULL_HANDLE) {
        m_failedForwardPipelineHashes[name] = data.pipelineHash;
        return VK_NULL_HANDLE;
    }
    data.material->ClearPipelineDirty();
    return data.pipeline;
}

VkPipeline MaterialPipelineManager::CreatePipelineWithProgram(const ShaderProgram *program,
                                                              const RenderState &renderState)
{
    return CreatePipelineWithProgram(program, renderState, GetDefaultPassPipelineDescriptor());
}

VkPipeline MaterialPipelineManager::CreatePipelineWithProgram(const ShaderProgram *program,
                                                              const RenderState &renderState,
                                                              const MaterialPassPipelineDescriptor &pipelineDesc)
{
    if (!program || !program->IsValid() || !pipelineDesc.IsValid() ||
        program->GetCompileTarget() != pipelineDesc.target) {
        INXLOG_ERROR("Invalid shader program for pipeline creation");
        return VK_NULL_HANDLE;
    }

    const auto resolvedState = ResolveMaterialPassState(renderState, pipelineDesc);
    const bool needsCoverage = renderState.alphaClipEnabled || program->GetVariantKey().program.authoredClip;
    const bool useEarlyZFragment = (!needsCoverage || !resolvedState.depthWriteEnable) &&
                                   resolvedState.depthTestEnable && !resolvedState.stencilTestEnable &&
                                   pipelineDesc.target != ShaderCompileTarget::Shadow;
    const auto description = DescribeMaterialPipeline(*program, renderState, pipelineDesc);
    const auto fragmentModule =
        (pipelineDesc.target == ShaderCompileTarget::Depth && pipelineDesc.colorFormats.empty() && !needsCoverage)
            ? decltype(program->GetFragmentModule()){}
            : program->GetFragmentModule();
    const auto earlyZSpirv =
        useEarlyZFragment && fragmentModule ? program->BuildEarlyZFragmentSpirv() : std::vector<char>{};

    VkPipeline pipeline = VK_NULL_HANDLE;
    if (!m_rhiDevice->CreateNativeGraphicsPipeline(description, program->GetVertexModule(), fragmentModule,
                                                   program->GetPipelineLayout(), pipeline,
                                                   earlyZSpirv.empty() ? nullptr : &earlyZSpirv)) {
        INXLOG_ERROR("Failed to create graphics pipeline with shader program");
        return VK_NULL_HANDLE;
    }

    return pipeline;
}

bool MaterialPipelineManager::RefreshMaterialBindings(const InxMaterial &material)
{
    const auto forward = m_renderDataMap.find(material.GetMaterialKey());
    if (forward == m_renderDataMap.end() || !forward->second || !forward->second->shaderProgram)
        return false;
    auto &data = *forward->second;
    auto *descriptor = m_descriptorManager.GetOrCreateDescriptorSet(material, *data.shaderProgram);
    if (!descriptor || !descriptor->isValid)
        return false;
    if (data.materialDescSet != descriptor || data.descriptorSet != descriptor->descriptorSet) {
        data.materialDescSet = descriptor;
        RefreshPublishedDescriptorHandle(material.GetMaterialKey());
    }
    return true;
}

bool MaterialPipelineManager::UpdateMaterialProperties(const std::string &materialName, const InxMaterial &material)
{
    const auto forward = m_renderDataMap.find(materialName);
    if (forward == m_renderDataMap.end() || !forward->second || !forward->second->shaderProgram ||
        !m_descriptorManager.UpdateMaterialProperties(material, *forward->second->shaderProgram))
        return false;
    RefreshPublishedDescriptorHandle(materialName);
    return true;
}

void MaterialPipelineManager::BindMaterialTexture(const std::string &materialName, uint32_t binding,
                                                  VkImageView imageView, VkSampler sampler)
{
    m_descriptorManager.BindTexture(materialName, binding, imageView, sampler);
    RefreshPublishedDescriptorHandle(materialName);
}

void MaterialPipelineManager::RefreshPublishedDescriptorHandle(const std::string &materialName)
{
    const auto forward = m_renderDataMap.find(materialName);
    if (forward == m_renderDataMap.end() || !forward->second || !forward->second->materialDescSet)
        return;

    const VkDescriptorSet published = forward->second->materialDescSet->descriptorSet;
    if (published == forward->second->descriptorSet || published == VK_NULL_HANDLE ||
        !m_descriptorManager.IsDescriptorSetLive(published))
        return;

    forward->second->descriptorSet = published;
    for (auto &[key, passData] : m_passRenderDataMap) {
        if (key.materialKey == materialName && passData)
            passData->descriptorSet = published;
    }
    ++m_publicationGeneration;
}

void MaterialPipelineManager::SetDefaultTexture(VkImageView imageView, VkSampler sampler,
                                                std::shared_ptr<const rhi::TextureGpuView> gpuView)
{
    m_descriptorManager.SetDefaultTexture(imageView, sampler, std::move(gpuView));
}

void MaterialPipelineManager::SetDefaultNormalTexture(VkImageView imageView, VkSampler sampler,
                                                      std::shared_ptr<const rhi::TextureGpuView> gpuView)
{
    m_descriptorManager.SetDefaultNormalTexture(imageView, sampler, std::move(gpuView));
}

void MaterialPipelineManager::SetDefaultBlackTexture(VkImageView imageView, VkSampler sampler,
                                                     std::shared_ptr<const rhi::TextureGpuView> gpuView)
{
    m_descriptorManager.SetDefaultBlackTexture(imageView, sampler, std::move(gpuView));
}

void MaterialPipelineManager::InvalidateMaterialsUsingShader(const std::string &shaderId)
{
    INXLOG_INFO("Invalidating materials using shader: ", shaderId);

    std::vector<std::string> materialsToRemove;
    for (const auto &[name, data] : m_renderDataMap)
        if (data && data->programKey.stages.UsesShader(shaderId))
            materialsToRemove.push_back(name);

    // Remove render data for affected materials (force recreation)
    for (const auto &name : materialsToRemove) {
        RemoveRenderData(name);
    }

    for (auto it = m_preparedScenePipelines.begin(); it != m_preparedScenePipelines.end();) {
        const auto progIt = m_preparedScenePipelinePrograms.find(it->first);
        if (progIt == m_preparedScenePipelinePrograms.end() || !progIt->second ||
            progIt->second->GetProgramKey().stages.UsesShader(shaderId)) {
            if (it->second.completion.IsValid() && !it->second.completion.IsComplete())
                JobSystem::Get().WaitPassiveCompletion(it->second.completion);
            m_preparedScenePipelinePrograms.erase(it->first);
            it = m_preparedScenePipelines.erase(it);
        } else {
            ++it;
        }
    }

    std::vector<size_t> cachedToEvict;
    for (const auto &[hash, pipeline] : m_pipelineCache) {
        const auto progIt = m_pipelinePrograms.find(hash);
        if (progIt == m_pipelinePrograms.end() || !progIt->second ||
            progIt->second->GetProgramKey().stages.UsesShader(shaderId)) {
            if (!pipeline || !IsPipelineSharedByOthers("", pipeline))
                cachedToEvict.push_back(hash);
        }
    }
    for (const size_t hash : cachedToEvict)
        DestroyCachedPipeline(hash);
    m_failedScenePipelines.clear();

    INXLOG_INFO("Invalidated ", materialsToRemove.size(), " materials using shader '", shaderId, "'");
}

void MaterialPipelineManager::InvalidateMaterialsUsingProgramPair(const ShaderStagePair &stages)
{
    if (!stages.IsValid())
        throw std::invalid_argument("Material program-pair invalidation requires both shader identifiers");

    std::vector<std::string> materialsToRemove;
    for (const auto &[name, data] : m_renderDataMap) {
        if (data && data->programKey.stages == stages)
            materialsToRemove.push_back(name);
    }
    for (const auto &name : materialsToRemove)
        RemoveRenderData(name);

    for (auto it = m_preparedScenePipelines.begin(); it != m_preparedScenePipelines.end();) {
        const auto progIt = m_preparedScenePipelinePrograms.find(it->first);
        if (progIt == m_preparedScenePipelinePrograms.end() || !progIt->second ||
            progIt->second->GetProgramKey().stages == stages) {
            if (it->second.completion.IsValid() && !it->second.completion.IsComplete())
                JobSystem::Get().WaitPassiveCompletion(it->second.completion);
            m_preparedScenePipelinePrograms.erase(it->first);
            it = m_preparedScenePipelines.erase(it);
        } else {
            ++it;
        }
    }

    std::vector<size_t> cachedToEvict;
    for (const auto &[hash, pipeline] : m_pipelineCache) {
        const auto progIt = m_pipelinePrograms.find(hash);
        if (progIt == m_pipelinePrograms.end() || !progIt->second || progIt->second->GetProgramKey().stages == stages) {
            if (!pipeline || !IsPipelineSharedByOthers("", pipeline))
                cachedToEvict.push_back(hash);
        }
    }
    for (const size_t hash : cachedToEvict)
        DestroyCachedPipeline(hash);
    m_failedScenePipelines.clear();

    INXLOG_INFO("Invalidated ", materialsToRemove.size(), " materials using shader program '", stages.ToString(), "'");
}

bool MaterialPipelineManager::HasMaterialProgramOwner(const ShaderProgramKey &key) const
{
    for (const auto &[name, data] : m_renderDataMap) {
        (void)name;
        if (data && data->programKey == key)
            return true;
    }
    for (const auto &[passKey, data] : m_passRenderDataMap) {
        if (data && passKey.programKey.program == key)
            return true;
    }
    return false;
}

uint32_t MaterialPipelineManager::RefreshMaterialsUsingTexture(const std::string &textureGuid)
{
    // Texture2D properties hold validated GUIDs or builtin tokens, so equality is sufficient.
    if (textureGuid.empty()) {
        return 0;
    }

    std::vector<std::string> materialsToRefresh;
    materialsToRefresh.reserve(m_renderDataMap.size());

    for (const auto &[name, data] : m_renderDataMap) {
        if (!data || !data->material) {
            continue;
        }

        bool matches = false;
        for (const auto &[propName, prop] : data->material->GetAllProperties()) {
            (void)propName;
            if (prop.type != MaterialPropertyType::Texture2D) {
                continue;
            }

            const auto *value = std::get_if<std::string>(&prop.value);
            if (value && *value == textureGuid) {
                matches = true;
                break;
            }
        }

        if (matches) {
            materialsToRefresh.push_back(name);
        }
    }

    for (const auto &name : materialsToRefresh) {
        const auto found = m_renderDataMap.find(name);
        if (found != m_renderDataMap.end() && found->second && found->second->material)
            UpdateMaterialProperties(name, *found->second->material);
    }

    if (!materialsToRefresh.empty()) {
        INXLOG_INFO("Refreshed ", materialsToRefresh.size(), " material texture publications for GUID '", textureGuid,
                    "'");
    }

    return static_cast<uint32_t>(materialsToRefresh.size());
}

void MaterialPipelineManager::InvalidateAllMaterialPipelines()
{
    RemoveAllPassRenderData();
    uint32_t count = 0;
    for (auto &[name, data] : m_renderDataMap) {
        if (!data || !data->material)
            continue;
        data->material->MarkPipelineDirty();
        ++count;
    }
    EvictUnreferencedPipelines();
    m_failedScenePipelines.clear();
    // MarkPipelineDirty is intentionally a material-local flag and does not
    // change InxMaterial::GetVersion(). Publish a manager generation as well so
    // renderer-side resolved-pass caches cannot reuse the old pipeline.
    AdvancePipelinePublicationGeneration();
    (void)count;
}

void MaterialPipelineManager::RemovePassRenderData(const std::string &materialKey)
{
    bool removed = false;
    std::unordered_set<VkPipeline> pipelines;
    for (auto it = m_passRenderDataMap.begin(); it != m_passRenderDataMap.end();) {
        if (it->first.materialKey == materialKey) {
            removed = true;
            if (it->second && it->second->pipeline)
                pipelines.insert(it->second->pipeline);
            it = m_passRenderDataMap.erase(it);
        } else {
            ++it;
        }
    }
    for (auto pipeline : pipelines)
        RetirePipelineIfUnreferenced(pipeline);
    if (removed)
        AdvancePipelinePublicationGeneration();
}

void MaterialPipelineManager::RemoveAllPassRenderData()
{
    std::unordered_set<VkPipeline> pipelines;
    pipelines.reserve(m_passRenderDataMap.size());
    for (const auto &[key, data] : m_passRenderDataMap) {
        (void)key;
        if (data && data->pipeline)
            pipelines.insert(data->pipeline);
    }
    m_passRenderDataMap.clear();
    for (auto pipeline : pipelines)
        RetirePipelineIfUnreferenced(pipeline);
    if (!pipelines.empty())
        AdvancePipelinePublicationGeneration();
}

void MaterialPipelineManager::DestroyCachedPipeline(size_t hash)
{
    TouchCachedPipeline(hash);

    decltype(m_pipelineCache)::mapped_type pipeline{};
    if (const auto pipeIt = m_pipelineCache.find(hash); pipeIt != m_pipelineCache.end()) {
        pipeline = pipeIt->second;
        m_pipelineCache.erase(pipeIt);
    }
    ShaderProgramPublication program;
    if (const auto progIt = m_pipelinePrograms.find(hash); progIt != m_pipelinePrograms.end()) {
        program = std::move(progIt->second);
        m_pipelinePrograms.erase(progIt);
    }

    if (pipeline) {
        // Render-data entries borrow the cache's pipeline. Replacing a shader
        // publication can retire it before the materials are refreshed.
        bool invalidated = false;
        for (auto &entry : m_renderDataMap) {
            auto &data = entry.second;
            if (data && data->pipeline == pipeline) {
                data->pipeline = VK_NULL_HANDLE;
                invalidated = true;
            }
        }
        for (auto entry = m_passRenderDataMap.begin(); entry != m_passRenderDataMap.end();) {
            if (entry->second && entry->second->pipeline == pipeline) {
                entry = m_passRenderDataMap.erase(entry);
                invalidated = true;
            } else {
                ++entry;
            }
        }
        if (invalidated)
            AdvancePipelinePublicationGeneration();

        if (m_deletionQueue) {
            const auto device = m_device;
            m_deletionQueue->Retire([device, pipeline, program = std::move(program)]() mutable {
                vkDestroyPipeline(device, pipeline, nullptr);
                program.reset();
            });
        } else {
            vkDestroyPipeline(m_device, pipeline, nullptr);
            program.reset();
        }
    }
}

void MaterialPipelineManager::TouchCachedPipeline(size_t hash)
{
    m_unreferencedPipelineOrder.erase(
        std::remove(m_unreferencedPipelineOrder.begin(), m_unreferencedPipelineOrder.end(), hash),
        m_unreferencedPipelineOrder.end());
}

void MaterialPipelineManager::TrimUnreferencedPipelines()
{
    m_unreferencedPipelineOrder.erase(std::remove_if(m_unreferencedPipelineOrder.begin(),
                                                     m_unreferencedPipelineOrder.end(),
                                                     [this](size_t hash) {
                                                         const auto found = m_pipelineCache.find(hash);
                                                         return found == m_pipelineCache.end() || !found->second ||
                                                                IsPipelineSharedByOthers("", found->second);
                                                     }),
                                      m_unreferencedPipelineOrder.end());
    while (m_unreferencedPipelineOrder.size() > kMaxRetainedUnreferencedPipelines) {
        const size_t oldest = m_unreferencedPipelineOrder.front();
        m_unreferencedPipelineOrder.erase(m_unreferencedPipelineOrder.begin());
        DestroyCachedPipeline(oldest);
    }
}

void MaterialPipelineManager::EvictUnreferencedPipelines()
{
    std::vector<size_t> toDestroy;
    toDestroy.reserve(m_pipelineCache.size());
    for (const auto &[hash, pipeline] : m_pipelineCache) {
        if (!pipeline || !IsPipelineSharedByOthers("", pipeline))
            toDestroy.push_back(hash);
    }
    for (const size_t hash : toDestroy)
        DestroyCachedPipeline(hash);
    m_unreferencedPipelineOrder.clear();
}

void MaterialPipelineManager::RetirePipelineIfUnreferenced(VkPipeline pipeline, bool forceDestroy)
{
    if (!pipeline || IsPipelineSharedByOthers("", pipeline))
        return;

    std::vector<size_t> matchingHashes;
    for (const auto &[hash, cached] : m_pipelineCache) {
        if (cached == pipeline)
            matchingHashes.push_back(hash);
    }

    // Only the cache owns native pipelines. A borrowed handle can refer to a
    // pipeline already queued for retirement after a shader publication change.
    for (const size_t hash : matchingHashes) {
        const auto progIt = m_pipelinePrograms.find(hash);
        const bool canRetain = !forceDestroy && m_deletionQueue != nullptr && progIt != m_pipelinePrograms.end() &&
                               progIt->second && progIt->second->GetDomain() == ShaderProgramDomain::Mesh;
        if (!canRetain) {
            DestroyCachedPipeline(hash);
        } else {
            TouchCachedPipeline(hash);
            m_unreferencedPipelineOrder.push_back(hash);
        }
    }
    TrimUnreferencedPipelines();
}

void MaterialPipelineManager::RemoveRenderData(const std::string &materialName)
{
    m_failedForwardPipelineHashes.erase(materialName);
    RemovePassRenderData(materialName);
    // Also remove the cached descriptor set so that pipeline re-creation
    // builds a fresh one with current texture bindings (avoids stale refs).
    m_descriptorManager.RemoveDescriptorSet(materialName);

    auto it = m_renderDataMap.find(materialName);
    if (it == m_renderDataMap.end()) {
        return;
    }

    const auto forwardPipeline = it->second ? it->second->pipeline : decltype(m_pipelineCache)::mapped_type{};
    m_renderDataMap.erase(it);
    RetirePipelineIfUnreferenced(forwardPipeline);
    AdvancePipelinePublicationGeneration();
}

size_t MaterialPipelineManager::CollectUnusedRenderData()
{
    // Forward and semantic pass caches all keep strong references to the same
    // material. Comparing use_count() with one makes every material that has
    // ever rendered a Shadow/Depth/Picking pass immortal. Count only references
    // owned by this manager; a material is live when somebody outside these
    // caches still owns it.
    std::unordered_map<const InxMaterial *, size_t> internalReferences;
    internalReferences.reserve(m_renderDataMap.size());
    for (const auto &[name, data] : m_renderDataMap) {
        (void)name;
        if (data && data->material)
            ++internalReferences[data->material.get()];
    }
    for (const auto &[key, data] : m_passRenderDataMap) {
        (void)key;
        if (data && data->material)
            ++internalReferences[data->material.get()];
    }

    std::unordered_set<std::string> unused;
    unused.reserve(m_renderDataMap.size());
    for (const auto &[name, data] : m_renderDataMap) {
        if (!data || !data->material || data.get() == m_defaultRenderData)
            continue;
        // Registry-owned builtins naturally have another strong owner. Do not
        // use IsBuiltin() as a lifetime signal: runtime materials created from
        // a built-in shader carry that flag too and still need reclamation.
        const auto internal = internalReferences.find(data->material.get());
        const size_t internalCount = internal == internalReferences.end() ? 0u : internal->second;
        if (data->material.use_count() <= internalCount)
            unused.insert(name);
    }
    if (unused.empty())
        return 0;

    std::unordered_set<VkPipeline> candidatePipelines;
    candidatePipelines.reserve(unused.size() * 2);
    for (auto it = m_passRenderDataMap.begin(); it != m_passRenderDataMap.end();) {
        if (unused.count(it->first.materialKey) != 0) {
            if (it->second && it->second->pipeline != VK_NULL_HANDLE)
                candidatePipelines.insert(it->second->pipeline);
            it = m_passRenderDataMap.erase(it);
        } else {
            ++it;
        }
    }

    for (const auto &name : unused) {
        m_failedForwardPipelineHashes.erase(name);
        m_descriptorManager.RemoveDescriptorSet(name);
        const auto it = m_renderDataMap.find(name);
        if (it != m_renderDataMap.end()) {
            if (it->second && it->second->pipeline != VK_NULL_HANDLE)
                candidatePipelines.insert(it->second->pipeline);
            m_renderDataMap.erase(it);
        }
    }

    if (!candidatePipelines.empty()) {
        std::unordered_set<VkPipeline> livePipelines;
        livePipelines.reserve(m_renderDataMap.size() + m_passRenderDataMap.size());
        for (const auto &[name, data] : m_renderDataMap) {
            (void)name;
            if (data && data->pipeline != VK_NULL_HANDLE)
                livePipelines.insert(data->pipeline);
        }
        for (const auto &[key, data] : m_passRenderDataMap) {
            (void)key;
            if (data && data->pipeline != VK_NULL_HANDLE)
                livePipelines.insert(data->pipeline);
        }

        std::vector<size_t> hashesToDestroy;
        for (const auto &[hash, cached] : m_pipelineCache) {
            if (!cached || candidatePipelines.count(cached) == 0 || livePipelines.count(cached) != 0)
                continue;
            const auto progIt = m_pipelinePrograms.find(hash);
            const bool canRetain = m_deletionQueue != nullptr && progIt != m_pipelinePrograms.end() && progIt->second &&
                                   progIt->second->GetDomain() == ShaderProgramDomain::Mesh;
            if (!canRetain) {
                hashesToDestroy.push_back(hash);
            } else {
                TouchCachedPipeline(hash);
                m_unreferencedPipelineOrder.push_back(hash);
            }
        }
        for (const size_t hash : hashesToDestroy)
            DestroyCachedPipeline(hash);
        TrimUnreferencedPipelines();
    }

    return unused.size();
}

MaterialGpuResidencySnapshot MaterialPipelineManager::GetResidencySnapshot() const
{
    MaterialGpuResidencySnapshot snapshot;
    snapshot.renderDataCount = m_renderDataMap.size();
    snapshot.pipelineCount = m_pipelineCache.size();
    snapshot.descriptorSetCount = m_descriptorManager.GetDescriptorSetCount();
    snapshot.pendingTextureDescriptorSetCount = m_descriptorManager.GetPendingTextureDescriptorSetCount();
    snapshot.retiredDescriptorSetCount = m_descriptorManager.GetRetiredDescriptorSetCount();
    snapshot.descriptorPoolCount = m_descriptorManager.GetDescriptorPoolCount();
    for (const auto &[key, data] : m_renderDataMap) {
        (void)key;
        if (!data || !data->material)
            continue;
        if (data->material->GetGuid().empty())
            ++snapshot.runtimeMaterialCount;
        else
            ++snapshot.assetMaterialCount;
        if (data->materialDescSet)
            snapshot.uboBytes += data->materialDescSet->GetAllocatedUboBytes();
    }
    return snapshot;
}

} // namespace infernux
