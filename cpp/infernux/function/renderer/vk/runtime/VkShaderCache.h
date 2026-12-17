/**
 * @file VkShaderCache.h
 * @brief Extracted shader-module and SPIR-V code cache from InxVkCoreModular.
 *
 * Owns VkShaderModule handles, raw SPIR-V code bytes, shader render-state
 * annotations, and the ShaderProgramCache.  InxVkCoreModular delegates
 * all shader-related data access to this class.
 */

#pragma once

#include <function/renderer/vk/runtime/shader/ShaderProgram.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan.h>

namespace infernux
{

namespace vk
{
class VkPipelineManager;
}

struct ShaderProgramArtifactPublishResult
{
    bool accepted = false;
    bool changed = false;
    std::optional<ShaderProgramKey> replacedProgram;
};

/**
 * @brief Own cached Vulkan shader modules, SPIR-V, render-state metadata,
 *        and the ShaderProgramCache.
 *
 * InxVkCoreModular coordinates device idle waits and material pipeline updates.
 */
class VkShaderCache
{
  public:
    VkShaderCache() = default;
    ~VkShaderCache() = default;

    VkShaderCache(const VkShaderCache &) = delete;
    VkShaderCache &operator=(const VkShaderCache &) = delete;

    // Module Management

    /// Load a shader (vert/frag) from SPIR-V code, creating a VkShaderModule.
    void LoadShader(const char *name, const std::vector<char> &spirvCode, const char *type, vk::VkPipelineManager &pm);

    /// Unload (destroy) a shader module and erase its cached code/meta.
    void UnloadShader(const char *name, vk::VkPipelineManager &pm, const std::string &shaderType = "");

    /// Check if a module exists for the given name and type ("vert"/"frag").
    [[nodiscard]] bool HasShader(const std::string &name, const std::string &type) const;

    /// Retrieve a VkShaderModule handle (VK_NULL_HANDLE if not found).
    [[nodiscard]] VkShaderModule GetModule(const std::string &name, const std::string &type) const;

    // Render-State Annotations

    void StoreRenderMeta(const std::string &shaderId, const std::string &cullMode, const std::string &depthWrite,
                         const std::string &depthTest, const std::string &blend, int queue,
                         const std::string &passTag = "", const std::string &stencil = "",
                         const std::string &alphaClip = "");

    /// Get render-state annotations (nullptr if none stored).
    [[nodiscard]] const ShaderRenderMeta *GetRenderMeta(const std::string &shaderId) const;
    [[nodiscard]] uint64_t GetRenderMetaRevision() const noexcept
    {
        return m_renderMetaRevision;
    }

    // SPIR-V Code Lookup

    /// Find vertex SPIR-V code by exact name, filename, or stem.
    [[nodiscard]] const std::vector<char> *FindVertCode(const std::string &id) const;

    /// Find fragment SPIR-V code by exact name, filename, or stem.
    [[nodiscard]] const std::vector<char> *FindFragCode(const std::string &id) const;

    /// Stable content fingerprint of one resident SPIR-V stage (0 when absent).
    [[nodiscard]] uint64_t GetCodeFingerprint(const std::string &name, const std::string &type) const;

    [[nodiscard]] ShaderProgramArtifactPublishResult PublishProgramArtifact(const ShaderProgramArtifact &artifact)
    {
        return PublishPreparedProgramArtifact(artifact, nullptr);
    }
    [[nodiscard]] ShaderProgramArtifactPublishResult
    PublishPreparedProgramArtifact(const ShaderProgramArtifact &artifact, std::shared_ptr<ShaderProgram> prepared);
    [[nodiscard]] std::shared_ptr<ShaderProgram>
    CreatePreparedForwardProgram(const ShaderProgramArtifact &artifact) const
    {
        if (!artifact.IsValid() || artifact.domain == ShaderProgramDomain::ParticleSprite)
            return nullptr;
        const auto *forward = artifact.FindPassCode(ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV);
        if (!forward || !forward->vertex || !forward->fragment || !forward->module)
            return nullptr;
        const ShaderProgramVariantKey forwardKey{artifact.key, ShaderCompileTarget::Forward};
        return m_programCache.CreateDetachedProgram(
            forwardKey, forward->vertex->code, forward->fragment->code,
            {artifact.domain, forward->vertex->name, forward->fragment->name, *forward->module, *forward->module});
    }
    /// Materialize the mandatory program without changing the active artifact.
    [[nodiscard]] bool PrepareProgramArtifact(const ShaderProgramArtifact &artifact);
    void DiscardPreparedProgramArtifact(const ShaderProgramKey &key);
    [[nodiscard]] const ShaderProgramArtifact *FindProgramArtifact(const ShaderStagePair &stages) const;
    [[nodiscard]] std::shared_ptr<const ShaderProgramArtifact>
    ShareProgramArtifact(const ShaderStagePair &stages) const;
    /// Removes only the exact UI-domain revision. Mesh/particle publications are never owned by UI.
    [[nodiscard]] std::shared_ptr<const ShaderProgramArtifact> TakeUIProgramArtifact(const ShaderProgramKey &key);
    [[nodiscard]] std::shared_ptr<const ShaderProgramArtifact> TakeProgramArtifact(const ShaderProgramKey &key);
    /// Materialize from the exact artifact retained by committed Forward data.
    /// Mesh semantic passes require that Forward publication as layout owner;
    /// no active-stage lookup or recursive latest-Forward materialization occurs.
    [[nodiscard]] ShaderProgramPublication
    MaterializeProgramVariant(const std::shared_ptr<const ShaderProgramArtifact> &artifact, ShaderCompileTarget target,
                              ShaderProgramPublication forwardLayoutOwner, bool visibleInstances = false,
                              bool alphaClipEnabled = true, bool rigidGeometry = false);

    // ShaderProgramCache Access

    [[nodiscard]] ShaderProgramCache &GetProgramCache()
    {
        return m_programCache;
    }
    [[nodiscard]] const ShaderProgramCache &GetProgramCache() const
    {
        return m_programCache;
    }

    // Lifecycle

    /// Destroy all shader modules via VkPipelineManager (removes from tracking).
    void DestroyModules(vk::VkPipelineManager &pm);

    /// Clear all data containers (modules should already be destroyed).
    void Clear();

    // Debug Helpers

    /// Dump available shader code keys (for diagnostics).

  private:
    /// Path-aware lookup: tries exact match, filename, then stem.
    static const std::vector<char> *FindCodeInMap(const std::unordered_map<std::string, std::vector<char>> &map,
                                                  const std::string &path);

    std::unordered_map<std::string, VkShaderModule> m_vertModules;
    std::unordered_map<std::string, VkShaderModule> m_fragModules;
    std::unordered_map<std::string, std::vector<char>> m_vertCodes;
    std::unordered_map<std::string, std::vector<char>> m_fragCodes;
    std::unordered_map<std::string, ShaderRenderMeta> m_renderMetas;
    uint64_t m_renderMetaRevision = 0;
    std::unordered_map<ShaderStagePair, std::shared_ptr<const ShaderProgramArtifact>, ShaderStagePairHash>
        m_programArtifacts;
    ShaderProgramCache m_programCache;
};

} // namespace infernux
