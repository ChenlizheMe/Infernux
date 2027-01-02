#pragma once

#include "ShaderReflection.h"
#include <core/types/ShaderProgramArtifact.h>
#include <function/renderer/shader/ShaderProgramCode.h>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <vulkan/vulkan.h>

namespace infernux
{

/**
 * @brief Merged descriptor binding info from multiple shader stages
 */
struct MergedDescriptorBinding
{
    uint32_t binding;
    uint32_t set;
    VkDescriptorType type;
    uint32_t descriptorCount;
    VkShaderStageFlags stageFlags; // Combined from all stages using this binding
    std::string name;
    bool readOnly = false; ///< Storage-buffer input is non-writable in every consuming stage.
};

/**
 * @brief Material uniform buffer layout
 *
 * Describes the layout of a material's UBO that can be
 * updated from material properties.
 */
struct MaterialUBOLayout
{
    uint32_t binding;
    uint32_t size;
    std::vector<ShaderValueLayout> members;
};

class ShaderProgram;

/// Input metadata is borrowed only during native program creation. Publications
/// own their entry names and parameter layouts independently of the compiler.
struct ShaderProgramMetadata
{
    ShaderProgramDomain domain = ShaderProgramDomain::Mesh;
    std::string_view vertexEntryPoint = "main";
    std::string_view fragmentEntryPoint = "main";
    const ShaderTargetCode &vertexTarget;
    const ShaderTargetCode &fragmentTarget;
    /// Semantic passes borrow the Forward publication's material layout.
    std::shared_ptr<const ShaderProgram> materialLayoutOwner;
};

/**
 * @brief ShaderProgram - Combined vert + frag shader with merged reflection
 *
 * This class represents a complete shader program (vert + frag) and provides:
 * - Merged descriptor set layouts from both stages
 * - Auto-generated VkDescriptorSetLayout
 * - Material UBO layout extraction
 * - VkPipelineLayout generation
 */
class ShaderProgram
{
  public:
    // Authoritative graphics parameter domains. They are separate ABI
    // spaces, not similarly named dictionaries with fallback precedence.
    static constexpr uint32_t MaterialDescriptorSet = 0;
    static constexpr uint32_t ViewDescriptorSet = 1;
    static constexpr uint32_t EngineDescriptorSet = 2;
    static constexpr uint32_t BindlessTextureSet = 3;
    static constexpr uint32_t BindlessTextureBinding = 0;
    static constexpr uint32_t MaterialTextureIndexBinding = 15;
    static constexpr uint32_t MaterialTextureIndexCapacity = 64;

    ShaderProgram() = default;
    ~ShaderProgram();

    // Non-copyable
    ShaderProgram(const ShaderProgram &) = delete;
    ShaderProgram &operator=(const ShaderProgram &) = delete;

    // Movable
    ShaderProgram(ShaderProgram &&other) noexcept;
    ShaderProgram &operator=(ShaderProgram &&other) noexcept;

    /**
     * @brief Create shader program from SPIR-V code
     * @param device Vulkan device
     * @param vertSpirv Vertex shader SPIR-V
     * @param fragSpirv Fragment shader SPIR-V
     * @param shaderId Unique identifier for this program
     * @return true if creation succeeded
     */
    bool Create(VkDevice device, const std::vector<char> &vertSpirv, const std::vector<char> &fragSpirv,
                const ShaderProgramVariantKey &variantKey, const ShaderProgramMetadata &metadata);

    /**
     * @brief Destroy all Vulkan resources
     */
    void Destroy();

    // Getters
    [[nodiscard]] const std::string &GetShaderId() const
    {
        return m_shaderId;
    }

    [[nodiscard]] const ShaderProgramKey &GetProgramKey() const noexcept
    {
        return m_variantKey.program;
    }

    [[nodiscard]] ShaderCompileTarget GetCompileTarget() const noexcept
    {
        return m_variantKey.target;
    }

    [[nodiscard]] const ShaderProgramVariantKey &GetVariantKey() const noexcept
    {
        return m_variantKey;
    }

    [[nodiscard]] size_t GetVariantKeyHash() const noexcept
    {
        return m_variantKeyHash;
    }

    [[nodiscard]] ShaderProgramDomain GetDomain() const noexcept
    {
        return m_domain;
    }

    /// True only for shaders that explicitly declare the engine bindless
    /// texture ABI. Bounded samplers remain untouched on the same device.
    [[nodiscard]] bool UsesBindlessTextureABI() const noexcept
    {
        return m_usesBindlessTextureABI;
    }

    [[nodiscard]] VkShaderModule GetVertexModule() const
    {
        return m_vertModule;
    }
    [[nodiscard]] VkShaderModule GetFragmentModule() const
    {
        return m_fragModule;
    }
    [[nodiscard]] std::vector<char> BuildEarlyZFragmentSpirv() const;

    [[nodiscard]] const std::string &GetVertexEntryPoint() const noexcept
    {
        return m_vertexEntryPoint;
    }
    [[nodiscard]] const std::string &GetFragmentEntryPoint() const noexcept
    {
        return m_fragmentEntryPoint;
    }

    [[nodiscard]] VkDescriptorSetLayout GetDescriptorSetLayout(uint32_t set = 0) const
    {
        auto it = m_descriptorSetLayouts.find(set);
        return it != m_descriptorSetLayouts.end() ? it->second : VK_NULL_HANDLE;
    }

    [[nodiscard]] bool HasDeclaredDescriptorSet(uint32_t set) const;

    [[nodiscard]] VkPipelineLayout GetPipelineLayout() const
    {
        return m_pipelineLayout;
    }

    [[nodiscard]] const std::vector<MergedDescriptorBinding> &GetDescriptorBindings() const
    {
        return m_descriptorBindings;
    }

    [[nodiscard]] const MaterialUBOLayout *GetMaterialUBOLayout() const
    {
        return m_hasMaterialUBO ? &m_materialUBOLayout : nullptr;
    }

    [[nodiscard]] const MaterialUBOLayout *GetVertexMaterialUBOLayout() const
    {
        return m_hasVertexMaterialUBO ? &m_vertexMaterialUBOLayout : nullptr;
    }

    /// Layout of the optional domain-local texture-index block. Its
    /// members are the authored Texture2D property names, allowing the
    /// descriptor manager to update indices by semantic name rather than by
    /// an unordered material-property iteration.
    [[nodiscard]] const MaterialUBOLayout *GetBindlessTextureIndexLayout() const
    {
        return m_hasBindlessTextureIndexLayout ? &m_bindlessTextureIndexLayout : nullptr;
    }

    [[nodiscard]] const std::shared_ptr<const ShaderProgram> &GetMaterialLayoutOwner() const noexcept
    {
        return m_materialLayoutOwner;
    }

    [[nodiscard]] const ShaderReflection &GetVertexReflection() const
    {
        return m_vertReflection;
    }
    [[nodiscard]] const ShaderReflection &GetFragmentReflection() const
    {
        return m_fragReflection;
    }

    [[nodiscard]] bool HasVertexPushConstants() const noexcept
    {
        return !m_vertReflection.GetPushConstants().empty();
    }

    /**
     * @brief Get the number of texture bindings
     */
    [[nodiscard]] uint32_t GetTextureBindingCount() const;

    /**
     * @brief Check if shader has a material properties UBO
     */
    [[nodiscard]] bool HasMaterialUBO() const
    {
        return m_hasMaterialUBO;
    }

    [[nodiscard]] bool HasVertexMaterialUBO() const
    {
        return m_hasVertexMaterialUBO;
    }

    [[nodiscard]] bool UsesDevicePoseABI() const noexcept
    {
        for (const auto &binding : GetDescriptorBindings())
            if (binding.set == 2 && binding.binding == 6)
                return true;
        return false;
    }

    /**
     * @brief Check if valid
     */
    [[nodiscard]] bool IsValid() const
    {
        return m_vertModule != VK_NULL_HANDLE && m_fragModule != VK_NULL_HANDLE;
    }

    /**
     * @brief Set the engine-globals descriptor set layout (set 2).
     * Called once at startup; all ShaderProgram instances will include this
     * layout in their pipeline layouts so that the globals UBO can be bound.
     */
    static void SetGlobalsDescSetLayout(VkDescriptorSetLayout layout);
    [[nodiscard]] static VkDescriptorSetLayout GetGlobalsDescSetLayout();

    static void SetPerViewDescSetLayout(VkDescriptorSetLayout layout);
    [[nodiscard]] static VkDescriptorSetLayout GetPerViewDescSetLayout();

    /**
     * @brief Globally enable VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND on
     * material-set sampler bindings. Set once at startup based on the
     * device's Vulkan 1.2 descriptor-indexing support; when true, the
     * material descriptor pool/layout pair is created with the matching
     * UPDATE_AFTER_BIND_POOL bit so MaterialDescriptorManager can rewrite
     * bindings without a full GPU drain.
     */
    static void SetUpdateAfterBindEnabled(bool enabled);
    [[nodiscard]] static bool IsUpdateAfterBindEnabled();

    static void SetBindlessTextureDescSetLayout(VkDescriptorSetLayout layout);
    [[nodiscard]] static VkDescriptorSetLayout GetBindlessTextureDescSetLayout();
    static void SetBindlessTextureEnabled(bool enabled);
    [[nodiscard]] static bool IsBindlessTextureEnabled();

  private:
    VkDevice m_device = VK_NULL_HANDLE;
    std::string m_shaderId;
    ShaderProgramVariantKey m_variantKey;
    size_t m_variantKeyHash = 0;

    static VkDescriptorSetLayout s_globalsDescSetLayout;
    static VkDescriptorSetLayout s_perViewDescSetLayout;
    static bool s_updateAfterBindEnabled;
    static VkDescriptorSetLayout s_bindlessTextureDescSetLayout;
    static bool s_bindlessTextureEnabled;

    // Shader modules
    VkShaderModule m_vertModule = VK_NULL_HANDLE;
    VkShaderModule m_fragModule = VK_NULL_HANDLE;
    bool m_ownsVertModule = true;
    std::vector<char> m_fragSpirv;
    std::string m_vertexEntryPoint;
    std::string m_fragmentEntryPoint;
    ShaderProgramDomain m_domain = ShaderProgramDomain::Mesh;

    // Reflection data
    ShaderReflection m_vertReflection;
    ShaderReflection m_fragReflection;

    // Merged descriptor bindings
    std::vector<MergedDescriptorBinding> m_descriptorBindings;

    // Vulkan resources (auto-generated from reflection)
    std::unordered_map<uint32_t, VkDescriptorSetLayout> m_descriptorSetLayouts;
    std::shared_ptr<const ShaderProgram> m_materialLayoutOwner;
    VkDescriptorSetLayout m_borrowedMaterialLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;

    // Material UBO layout (if present)
    MaterialUBOLayout m_materialUBOLayout;
    bool m_hasMaterialUBO = false;

    // Vertex-stage material UBO layout (if present, binding 14)
    MaterialUBOLayout m_vertexMaterialUBOLayout;
    bool m_hasVertexMaterialUBO = false;
    MaterialUBOLayout m_bindlessTextureIndexLayout;
    bool m_hasBindlessTextureIndexLayout = false;
    bool m_usesBindlessTextureABI = false;

    /**
     * @brief Create shader module from SPIR-V
     */
    VkShaderModule CreateShaderModule(const std::vector<char> &code);

    /// Translate the shared linked resource contract into Vulkan bindings.
    void MergeBindings(const std::vector<ShaderResourceLayout> &resources);

    /**
     * @brief Create descriptor set layouts from merged bindings
     */
    bool CreateDescriptorSetLayouts();

    /**
     * @brief Create pipeline layout
     */
    bool CreatePipelineLayout();

    /**
     * @brief Extract the canonical MaterialProperties UBO layout.
     */
    void ExtractMaterialUBOLayout();
};

/// Immutable, revision-carrying GPU shader publication. ShaderProgram is
/// mutable only while Create() builds a complete candidate; every cache and
/// renderer consumer receives this const shared owner after publication.
using ShaderProgramPublication = std::shared_ptr<const ShaderProgram>;

/**
 * @brief ShaderProgramCache - Cache for shader programs
 *
 * Manages shader program creation and caching by shader ID.
 */
class ShaderProgramCache
{
  public:
    ShaderProgramCache() = default;
    ~ShaderProgramCache() = default;

    // Non-copyable
    ShaderProgramCache(const ShaderProgramCache &) = delete;
    ShaderProgramCache &operator=(const ShaderProgramCache &) = delete;

    /**
     * @brief Initialize the cache
     */
    void Initialize(VkDevice device);

    /// Adds the enabled device shader ABI to every canonicalized variant key.
    /// This prevents a program created before a device capability change from
    /// being reused with an incompatible descriptor-set layout.
    void SetDeviceContractKey(uint64_t key) noexcept
    {
        m_deviceContractKey = key;
    }

    [[nodiscard]] uint64_t GetDeviceContractKey() const noexcept
    {
        return m_deviceContractKey;
    }

    /**
     * @brief Shutdown and cleanup all programs
     */
    void Shutdown();

    /**
     * @brief Get or create a shader program
     */
    ShaderProgramPublication GetOrCreateProgram(const ShaderProgramVariantKey &variantKey,
                                                const std::vector<char> &vertSpirv, const std::vector<char> &fragSpirv,
                                                const ShaderProgramMetadata &metadata);
    [[nodiscard]] std::shared_ptr<ShaderProgram> CreateDetachedProgram(const ShaderProgramVariantKey &variantKey,
                                                                       const std::vector<char> &vertSpirv,
                                                                       const std::vector<char> &fragSpirv,
                                                                       const ShaderProgramMetadata &metadata) const;
    ShaderProgramPublication AdoptPreparedProgram(const ShaderProgramVariantKey &variantKey,
                                                  std::shared_ptr<ShaderProgram> prepared);

    /**
     * @brief Get existing program
     */
    ShaderProgramPublication GetProgram(const ShaderProgramKey &programKey) const;
    ShaderProgramPublication GetProgram(const ShaderProgramVariantKey &variantKey,
                                        const ShaderProgramPublication &materialLayoutOwner = {}) const;

    /**
     * @brief Check if program exists
     */
    bool HasProgram(const ShaderProgramKey &programKey) const;
    bool HasProgram(const ShaderProgramVariantKey &variantKey,
                    const ShaderProgramPublication &materialLayoutOwner = {}) const;

    [[nodiscard]] ShaderProgramPublication TakeProgram(const ShaderProgramKey &programKey);
    [[nodiscard]] ShaderProgramPublication TakeProgram(const ShaderProgramVariantKey &variantKey,
                                                       const ShaderProgramPublication &materialLayoutOwner = {});

    /// Transfer every semantic pass program belonging to one artifact revision.
    [[nodiscard]] std::vector<ShaderProgramPublication> TakePrograms(const ShaderProgramKey &programKey);

    /**
     * @brief Transfer ownership of all programs using the specified shader.
     * @param shaderName Simple
     * shader name (e.g., "123", not full path)
     */
    [[nodiscard]] std::vector<ShaderProgramPublication> TakeProgramsContainingShader(const std::string &shaderName);

    /**
     * @brief Clear all cached programs
     */
    void Clear();

  private:
    [[nodiscard]] ShaderProgramVariantKey CanonicalKey(const ShaderProgramVariantKey &key) const noexcept
    {
        ShaderProgramVariantKey canonical = key;
        canonical.deviceContract = m_deviceContractKey;
        return canonical;
    }

    VkDevice m_device = VK_NULL_HANDLE;
    uint64_t m_deviceContractKey = 0;
    struct ProgramCacheKey
    {
        ShaderProgramVariantKey variant;
        // Real resource ownership identity, not an extra artifact revision.
        // The failed-key set also retains this lease, preventing address reuse
        // from making a later owner inherit another owner's failed build.
        ShaderProgramPublication materialLayoutOwner;

        bool operator==(const ProgramCacheKey &other) const noexcept
        {
            return variant == other.variant && materialLayoutOwner.get() == other.materialLayoutOwner.get();
        }
    };
    struct ProgramCacheKeyHash
    {
        size_t operator()(const ProgramCacheKey &key) const noexcept
        {
            size_t hash = ShaderProgramVariantKeyHash{}(key.variant);
            const size_t ownerHash = std::hash<const ShaderProgram *>{}(key.materialLayoutOwner.get());
            return hash ^ (ownerHash + static_cast<size_t>(0x9e3779b97f4a7c15ull) + (hash << 6u) + (hash >> 2u));
        }
    };
    std::unordered_map<ProgramCacheKey, ShaderProgramPublication, ProgramCacheKeyHash> m_programs;
    std::unordered_set<ProgramCacheKey, ProgramCacheKeyHash> m_failedPrograms;
    // Publications can outlive their cache entries through materials and
    // frame retirement. The device owns their Vulkan handles until shutdown.
    std::vector<std::weak_ptr<ShaderProgram>> m_devicePrograms;
};

} // namespace infernux
