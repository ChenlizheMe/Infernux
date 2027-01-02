#pragma once

#include "MaterialDescriptor.h"
#include "shader/ShaderProgram.h"
#include <array>
#include <function/renderer/GpuResidency.h>
#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/rhi/GpuRetirementQueue.h>
#include <function/renderer/vk/VkPipelinePreparation.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <vulkan/vulkan.h>

namespace infernux
{

namespace vk
{
class VkDeviceContext;
class VulkanRhiDevice;
} // namespace vk

// Forward declaration
class ShaderProgram;

/**
 * @brief MaterialRenderData - Runtime render data for a material
 *
 * Contains the Vulkan resources needed to render with a material.
 */
struct MaterialRenderData
{
    std::shared_ptr<InxMaterial> material;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkShaderModule vertModule = VK_NULL_HANDLE;
    VkShaderModule fragModule = VK_NULL_HANDLE;
    ShaderProgramPublication shaderProgram;
    std::array<ShaderProgramPublication, 4> shadowShaderPrograms;
    // A new committed Forward artifact/layout always owns new render data.
    // Most materials use only a few of the possible pass/vertex combinations.
    std::vector<std::pair<uint32_t, ShaderProgramPublication>> meshPassPrograms;
    // Same complete compiled artifact as this committed Forward pipeline and
    // descriptor generation. Optional passes never rediscover it by stages.
    std::shared_ptr<const ShaderProgramArtifact> shaderArtifact;
    ShaderProgramKey programKey;
    MaterialDescriptorSet *materialDescSet = nullptr; // Per-material descriptor set
    size_t pipelineHash = 0;
    bool isValid = false;
};

struct MaterialPassRenderDataKey
{
    std::string materialKey;
    ShaderProgramVariantKey programKey;
    MaterialPassPipelineDescriptor pipeline;
    size_t renderStateHash = 0;

    friend bool operator==(const MaterialPassRenderDataKey &lhs, const MaterialPassRenderDataKey &rhs) noexcept
    {
        return lhs.materialKey == rhs.materialKey && lhs.programKey == rhs.programKey && lhs.pipeline == rhs.pipeline &&
               lhs.renderStateHash == rhs.renderStateHash;
    }
};

struct MaterialPassRenderDataKeyHash
{
    [[nodiscard]] size_t operator()(const MaterialPassRenderDataKey &key) const noexcept;
};

/// Pipeline state for a semantic material pass. Descriptor ownership remains
/// with the material's Forward render data; linked variants must preserve the
/// same set-0 ABI and can therefore reuse it without replacing the cache entry.
struct MaterialPassRenderData
{
    MaterialPassRenderDataKey key;
    std::shared_ptr<InxMaterial> material;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    ShaderProgramPublication shaderProgram;
    size_t pipelineHash = 0;
    bool isValid = false;
};

/**
 * @brief MaterialPipelineManager - Manages material-to-pipeline mappings
 *
 * This class handles:
 * - Creating Vulkan pipelines for materials
 * - Caching pipelines by material configuration hash
 * - Shader module management for materials
 * - Descriptor set creation for material properties
 */
class MaterialPipelineManager
{
  public:
    MaterialPipelineManager() = default;
    ~MaterialPipelineManager();

    // Non-copyable
    MaterialPipelineManager(const MaterialPipelineManager &) = delete;
    MaterialPipelineManager &operator=(const MaterialPipelineManager &) = delete;

    /**
     * @brief Initialize the manager
     * @param context Device that owns allocations, descriptors and the driver pipeline cache
     * @param colorFormat Default color attachment format
     * @param depthFormat Default depth attachment format
     * @param sampleCount MSAA sample count
     * @param shaderProgramCache Externally owned ShaderProgramCache instance
     */
    void Initialize(vk::VkDeviceContext &context, VkFormat colorFormat, VkFormat depthFormat,
                    VkSampleCountFlagBits sampleCount, ShaderProgramCache &shaderProgramCache,
                    GpuRetirementQueue *deletionQueue);

    /**
     * @brief Cleanup all resources
     * @param skipWaitIdle If true, skip vkDeviceWaitIdle (caller already drained GPU)
     */
    void Shutdown(bool skipWaitIdle = false);

    /**
     * @brief Transactionally switch the manager to a new MSAA sample count.
     *
     * All live Forward and
     * semantic-pass pipelines are prepared first. The
     * published generation changes only after every replacement
     * is valid;
     * shader programs, material descriptors, and material objects remain
     * resident. Replaced
     * Vulkan objects are retired through the GPU completion
     * epoch rather than forcing a device/queue idle.
     */
    [[nodiscard]] bool ReconfigureSampleCount(VkSampleCountFlagBits sampleCount);

    /// Publish a material's Forward program and bindings. Completed-World materials create
    /// their default Forward pipeline only when the default Forward draw actually uses it.
    MaterialRenderData *GetOrCreateRenderData(std::shared_ptr<InxMaterial> material,
                                              std::shared_ptr<const ShaderProgramArtifact> shaderArtifact);
    VkPipeline ResolveDefaultForwardPipeline(MaterialRenderData &data);

    /**
     * @brief Get existing render data for a material (doesn't create new)
     */
    MaterialRenderData *GetRenderData(const std::string &materialName);

    /**
     * @brief Check if render data exists for a material
     */
    bool HasRenderData(const std::string &materialName) const;

    /**
     * @brief Get the default material render data
     */
    MaterialRenderData *GetDefaultRenderData();

    /// Get or create a semantic pass pipeline without replacing the material's
    /// Forward pipeline or descriptor set.
    MaterialPassRenderData *GetOrCreatePassRenderData(std::shared_ptr<InxMaterial> material,
                                                      ShaderProgramPublication program,
                                                      const MaterialPassPipelineDescriptor &pipeline);

    [[nodiscard]] MaterialPassPipelineDescriptor
    GetDefaultPassPipelineDescriptor(ShaderCompileTarget target = ShaderCompileTarget::Forward) const;

    /**
     * @brief Get pipeline by hash (for caching)
     */
    [[nodiscard]] bool PrepareScenePassPipeline(const InxMaterial &material, size_t materialHash,
                                                const ShaderProgramPublication &program,
                                                const MaterialPassPipelineDescriptor &pass);
    void WaitAndPublishPreparedScenePipelines();
    VkPipeline GetCachedPipeline(size_t pipelineHash) const;

    /**
     * @brief Update material UBO with current property values
     */
    bool UpdateMaterialProperties(const std::string &materialName, const InxMaterial &material);
    bool RefreshMaterialBindings(const InxMaterial &material, MaterialRenderData &forward);

    [[nodiscard]] bool HasPendingTextureProperties(const std::string &materialName) const
    {
        return m_descriptorManager.HasPendingTextureProperties(materialName);
    }

    [[nodiscard]] bool HasUnresolvedExplicitTextureProperties(const std::string &materialName) const
    {
        return m_descriptorManager.HasUnresolvedExplicitTextureProperties(materialName);
    }

    /**
     * @brief Bind a texture to a material
     */
    void BindMaterialTexture(const std::string &materialName, uint32_t binding, VkImageView imageView,
                             VkSampler sampler);

    /**
     * @brief Set default texture for fallback
     */
    void SetDefaultTexture(VkImageView imageView, VkSampler sampler,
                           std::shared_ptr<const rhi::TextureGpuView> gpuView);

    /**
     * @brief Set default flat normal map texture for fallback
     */
    void SetDefaultNormalTexture(VkImageView imageView, VkSampler sampler,
                                 std::shared_ptr<const rhi::TextureGpuView> gpuView);
    void SetDefaultBlackTexture(VkImageView imageView, VkSampler sampler,
                                std::shared_ptr<const rhi::TextureGpuView> gpuView);

    /**
     * @brief Set texture resolver for material Texture2D properties
     *
     * When a material has Texture2D properties, this resolver is called to
     * load the texture file and return VkImageView + VkSampler pairs.
     */
    void SetTextureResolver(TextureResolver resolver)
    {
        m_descriptorManager.SetTextureResolver(std::move(resolver));
    }

    /**
     * @brief Get the material descriptor manager
     */
    MaterialDescriptorManager &GetDescriptorManager()
    {
        return m_descriptorManager;
    }
    const MaterialDescriptorManager &GetDescriptorManager() const
    {
        return m_descriptorManager;
    }

    /**
     * @brief Returns true if the VkDescriptorSet belongs to this manager and is still live.
     */
    [[nodiscard]] bool IsDescriptorSetLive(VkDescriptorSet ds) const
    {
        return m_descriptorManager.IsDescriptorSetLive(ds);
    }

    /**
     * @brief Invalidate render data for materials using a specific shader
     *
     * This should be called when a shader is hot-reloaded to force pipeline recreation.
     * @param shaderId The shader identifier that was modified
     */
    void InvalidateMaterialsUsingShader(const std::string &shaderId);

    void InvalidateMaterialsUsingProgramPair(const ShaderStagePair &stages);
    [[nodiscard]] bool HasMaterialProgramOwner(const ShaderProgramKey &key) const;

    /**
     * @brief Refresh descriptor publications for materials referencing a texture.
     *
     * Texture reimport preserves the previous complete GPU publication until a
     * newer revision is resident. This updates only descriptor generations and
     * also covers runtime-only material instances outside the dependency graph.
     *
     * GUID-only contract: material Texture2D values are normalized to GUIDs
     * at the setter boundary, so matching is plain GUID equality.
     *
     * @param textureGuid The texture asset GUID
     * @return Number of matching materials refreshed
     */
    uint32_t RefreshMaterialsUsingTexture(const std::string &textureGuid);

    /**
     * @brief Mark ALL cached material pipelines as dirty.
     *
     * Reserved for global material ABI changes. Render-graph topology changes
     * do not require this: semantic pass caches already include compile target,
     * attachment formats and sample count in their keys, while MSAA changes use
     * ReconfigureSampleCount transactionally.
     */
    void InvalidateAllMaterialPipelines();

    /**
     * @brief Remove render data for a specific material (force recreation)
     */
    void RemoveRenderData(const std::string &materialName);
    [[nodiscard]] size_t CollectUnusedRenderData();
    [[nodiscard]] MaterialGpuResidencySnapshot GetResidencySnapshot() const;

    /// @brief Get the color attachment format used for pipeline creation.
    [[nodiscard]] VkFormat GetColorFormat() const
    {
        return m_colorFormat;
    }

    /// @brief Get the depth attachment format used for pipeline creation.
    [[nodiscard]] VkFormat GetDepthFormat() const
    {
        return m_depthFormat;
    }

    /// @brief Get the MSAA sample count used for pipeline creation.
    [[nodiscard]] VkSampleCountFlagBits GetSampleCount() const
    {
        return m_sampleCount;
    }

    /// Monotonic publication generation for renderer-side pass caches.
    ///
    /// The generation changes whenever a forward/semantic pipeline or its
    /// descriptor publication can become stale. Callers can therefore keep a
    /// resolved pass across frames without repeating shader reflection and
    /// pass-ABI validation on every draw.
    [[nodiscard]] uint64_t GetPublicationGeneration() const noexcept
    {
        return m_publicationGeneration;
    }

    /// Monotonic generation for pipeline/program invalidations only.
    /// Does not advance on in-place material uniform or texture descriptor updates.
    [[nodiscard]] uint64_t GetPipelinePublicationGeneration() const noexcept
    {
        return m_pipelinePublicationGeneration;
    }

  private:
    void AdvancePipelinePublicationGeneration() noexcept
    {
        ++m_pipelinePublicationGeneration;
        ++m_publicationGeneration;
    }

    VkDevice m_device = VK_NULL_HANDLE;
    vk::VulkanRhiDevice *m_rhiDevice = nullptr;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat m_depthFormat = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits m_sampleCount = VK_SAMPLE_COUNT_1_BIT;
    uint64_t m_publicationGeneration = 1;
    uint64_t m_pipelinePublicationGeneration = 1;

    // Injected dependency — owned externally by InxVkCoreModular
    ShaderProgramCache *m_shaderProgramCache = nullptr;
    uint64_t m_shaderDeviceContractKey = 0;

    // Material name -> render data
    std::unordered_map<std::string, std::unique_ptr<MaterialRenderData>> m_renderDataMap;

    // Last Forward configuration that failed while a valid generation was
    // still available. Keep drawing that generation without retrying the same
    // invalid shader pairing every frame.
    std::unordered_map<std::string, size_t> m_failedForwardPipelineHashes;

    std::unordered_map<MaterialPassRenderDataKey, std::unique_ptr<MaterialPassRenderData>,
                       MaterialPassRenderDataKeyHash>
        m_passRenderDataMap;

    // Pipeline hash -> pipeline (for sharing pipelines across materials with same config)
    static constexpr size_t kMaxRetainedUnreferencedPipelines = 64;
    std::unordered_map<size_t, vk::NativeGraphicsPipelinePreparation> m_preparedScenePipelines;
    std::unordered_map<size_t, ShaderProgramPublication> m_preparedScenePipelinePrograms;
    std::unordered_set<size_t> m_failedScenePipelines;
    std::unordered_map<size_t, VkPipeline> m_pipelineCache;
    std::unordered_map<size_t, ShaderProgramPublication> m_pipelinePrograms;
    std::vector<size_t> m_unreferencedPipelineOrder;

    // Default material render data
    MaterialRenderData *m_defaultRenderData = nullptr;

    // Material descriptor manager for per-material descriptor sets
    MaterialDescriptorManager m_descriptorManager;
    GpuRetirementQueue *m_deletionQueue = nullptr;

    /**
     * @brief Create a shader module from SPIR-V code
     */
    VkShaderModule CreateShaderModule(const std::vector<char> &code);

    /**
     * @brief Create pipeline using shader program (new method)
     */
    VkPipeline CreatePipelineWithProgram(const ShaderProgram *program, const RenderState &renderState);
    VkPipeline AcquireScenePipeline(size_t hash, const ShaderProgramPublication &program, const RenderState &state,
                                    const MaterialPassPipelineDescriptor &pass);
    bool PublishScenePipeline(size_t hash);
    VkPipeline AcquireDefaultForwardPipeline(const MaterialRenderData &data);
    VkPipeline CreatePipelineWithProgram(const ShaderProgram *program, const RenderState &renderState,
                                         const MaterialPassPipelineDescriptor &pipeline);
    [[nodiscard]] MaterialPassPipelineDescriptor GetDefaultPassPipelineDescriptorFor(VkSampleCountFlagBits sampleCount,
                                                                                     ShaderCompileTarget target) const;
    [[nodiscard]] static bool IsMaterialDescriptorSetCompatible(const ShaderProgram &forward,
                                                                const ShaderProgram &pass);
    [[nodiscard]] static size_t FoldPassPipelineHash(size_t baseHash, const MaterialPassPipelineDescriptor &pipeline,
                                                     size_t programHash);
    void RemovePassRenderData(const std::string &materialKey);
    void RemoveAllPassRenderData();
    void RetirePipelineIfUnreferenced(VkPipeline pipeline, bool forceDestroy = false);
    void DestroyCachedPipeline(size_t hash);
    void TouchCachedPipeline(size_t hash);
    void TrimUnreferencedPipelines();
    void EvictUnreferencedPipelines();
    void RefreshPublishedDescriptorHandle(const std::string &materialName);

    /**
     * @brief Check whether another Forward or semantic pass entry references the same VkPipeline.
     */
    bool IsPipelineSharedByOthers(const std::string &excludeName, VkPipeline pipeline) const;
};

} // namespace infernux
