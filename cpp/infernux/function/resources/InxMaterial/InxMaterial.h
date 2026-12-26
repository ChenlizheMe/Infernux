#pragma once

#include "MaterialProperty.h"
#include "MaterialRenderState.h"

#include <array>
#include <core/types/InxFwdType.h>
#include <core/types/ShaderAssetReference.h>
#include <core/types/ShaderProgramArtifact.h>
#include <core/types/ShaderTypes.h>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace infernux
{

// Forward declarations
class MeshRenderer;
class OwnedDiagnostic;
class AssetDependencyGraph;
struct ShaderProgramArtifact;
namespace rhi
{
class RenderTexture;
class ComputeBuffer;
struct RenderTextureGeneration;
} // namespace rhi

/**
 * @brief Shader stage type for the material system
 */
enum class ShaderStageType
{
    Vertex,
    Fragment,
    Geometry,
    TessControl,
    TessEval
};

/**
 * @brief Identify render-state fields explicitly set by the material.
 *
 * ApplyShaderRenderMeta() supplies defaults for fields without overrides.
 * Switching shaders clears the overrides and applies the new defaults.
 */
enum class RenderStateOverride : uint32_t
{
    None = 0,
    CullMode = 1 << 0,
    DepthWrite = 1 << 1,
    DepthTest = 1 << 2,
    DepthCompareOp = 1 << 3,
    BlendEnable = 1 << 4,
    BlendMode = 1 << 5,
    RenderQueue = 1 << 6,
    SurfaceType = 1 << 7,
    AlphaClip = 1 << 8,
};

/// Every authorable RenderState override bit. Used by SetRenderState() to
/// claim full authorship of the render state in one call.
inline constexpr uint32_t kAllRenderStateOverrides =
    static_cast<uint32_t>(RenderStateOverride::CullMode) | static_cast<uint32_t>(RenderStateOverride::DepthWrite) |
    static_cast<uint32_t>(RenderStateOverride::DepthTest) | static_cast<uint32_t>(RenderStateOverride::DepthCompareOp) |
    static_cast<uint32_t>(RenderStateOverride::BlendEnable) | static_cast<uint32_t>(RenderStateOverride::BlendMode) |
    static_cast<uint32_t>(RenderStateOverride::RenderQueue) | static_cast<uint32_t>(RenderStateOverride::SurfaceType) |
    static_cast<uint32_t>(RenderStateOverride::AlphaClip);

/**
 * @brief InxMaterial - Material definition for rendering
 *
 * A material in Infernux consists of:
 * - A shader name (e.g. "lit") identifying all pass variants
 * - Render state configuration
 * - Material properties (uniforms, textures)
 * - Per-pass pipeline storage (Forward, GBuffer, Shadow)
 */
class InxMaterial : public std::enable_shared_from_this<InxMaterial>
{
  public:
    InxMaterial() = default;
    InxMaterial(const std::string &name);
    InxMaterial(const std::string &name, const std::string &shaderName);
    ~InxMaterial();

    // Copying creates a distinct runtime material identity.
    InxMaterial(const InxMaterial &other);
    InxMaterial &operator=(const InxMaterial &other);

    // ========================================================================
    // Identity
    // ========================================================================

    [[nodiscard]] const std::string &GetName() const
    {
        return m_name;
    }
    void SetName(const std::string &name)
    {
        if (m_name != name)
            AdvanceAuthorVersion();
        m_name = name;
    }

    [[nodiscard]] const std::string &GetGuid() const
    {
        return m_guid;
    }

    [[nodiscard]] const std::string &GetFilePath() const
    {
        return m_filePath;
    }
    void SetFilePath(const std::string &path)
    {
        m_filePath = path;
    }

    /// Bind at runtime publication, never while preparing a private candidate.
    void BindDependencyGraph(std::shared_ptr<AssetDependencyGraph> graph);

    // ========================================================================
    // Deleted flag — set when the backing .mat file is removed from disk.
    // A deleted material should not be rendered or saved.
    // ========================================================================

    [[nodiscard]] bool IsDeleted() const
    {
        return m_isDeleted;
    }
    void MarkAsDeleted()
    {
        m_shaderProgramDiagnostic.reset();
        m_isDeleted = true;
    }

    // ========================================================================
    // Built-in flag (built-in materials cannot have their shader changed)
    // ========================================================================

    [[nodiscard]] bool IsBuiltin() const
    {
        return m_builtin;
    }
    void SetBuiltin(bool builtin)
    {
        m_builtin = builtin;
    }

    /// @brief Save material to its file path (if set)
    bool SaveToFile() const;

    /// @brief Save material to specified file path
    bool SaveToFile(const std::string &path);

    // ========================================================================
    // Shader identity
    // ========================================================================

    /// Switching to another shader hands render-state authorship back to that
    /// shader's defaults. Declared before the inline shader setters so every
    /// supported compiler resolves the call consistently.
    void ResetRenderStateAuthorship();
    void PrepareShaderDefaults();

    /// @brief Set both vertex and fragment shader to the same name (convenience).
    void SetShader(const std::string &shaderName);

    /// @brief Set vertex shader name independently.
    void SetVertShader(const std::string &name)
    {
        SetVertShaderReference({"", name, ""});
    }

    /// @brief Set fragment shader name independently.
    void SetFragShader(const std::string &name);

    void SetVertShaderReference(ShaderAssetReference reference)
    {
        reference = ResolveShaderReference(std::move(reference), "vertex");
        if (m_vertexShader == reference)
            return;
        m_vertexShader = std::move(reference);
        InvalidateShaderSelection();
        TrackRuntimeShaderReferences();
        m_pipelineDirty = true;
        ++m_resourceVersion;
        AdvanceAuthorVersion();
        NotifyRoutingChanged();
        PublishDependencies();
    }

    void SetFragShaderReference(ShaderAssetReference reference)
    {
        reference = ResolveShaderReference(std::move(reference), "fragment");
        if (m_fragmentShader == reference)
            return;
        const bool switched = !ReferencesSameShader(m_fragmentShader, reference);
        m_fragmentShader = std::move(reference);
        InvalidateShaderSelection();
        TrackRuntimeShaderReferences();
        if (switched)
            ResetRenderStateAuthorship();
        m_pipelineDirty = true;
        ++m_resourceVersion;
        AdvanceAuthorVersion();
        NotifyRoutingChanged();
        PublishDependencies();
    }

    /// @brief Get the fragment shader name (primary identity for render meta).
    [[nodiscard]] const std::string &GetShaderName() const
    {
        return m_fragmentShader.shaderId;
    }

    /// @brief Get vertex shader name.
    [[nodiscard]] const std::string &GetVertShaderName() const
    {
        return m_vertexShader.shaderId;
    }

    /// @brief Get fragment shader name.
    [[nodiscard]] const std::string &GetFragShaderName() const
    {
        return m_fragmentShader.shaderId;
    }

    [[nodiscard]] const ShaderAssetReference &GetVertShaderReference() const noexcept
    {
        return m_vertexShader;
    }

    [[nodiscard]] const ShaderAssetReference &GetFragShaderReference() const noexcept
    {
        return m_fragmentShader;
    }

    /// Asset-backed stages use GUIDs; symbolic built-ins use their registered key.
    /// Display names and paths never participate in program cache identity.
    [[nodiscard]] ShaderStagePair GetShaderStages() const
    {
        return {m_vertexShader.StableKey(), m_fragmentShader.StableKey()};
    }

    // ========================================================================
    // Render State
    // ========================================================================

    /// Queue, pass-tag, shader and render-state edits invalidate retained draw
    /// routing. Value/texture animation does not change this publication.
    [[nodiscard]] static uint64_t GetRoutingPublicationRevision() noexcept;
    static void NotifyRoutingChanged() noexcept;

    [[nodiscard]] const RenderState &GetRenderState() const
    {
        return m_renderState;
    }
    /// @brief Explicitly author the full render state. Every field becomes an
    /// override, so shader annotation defaults can never replace it — the
    /// shader only supplies defaults for fields the material has not authored
    /// (at creation, or again after a shader switch clears authorship).
    void SetRenderState(const RenderState &state)
    {
        if (m_renderState == state && (m_renderStateOverrides & kAllRenderStateOverrides) == kAllRenderStateOverrides)
            return;
        m_renderState = state;
        m_renderStateOverrides |= kAllRenderStateOverrides;
        m_pipelineDirty = true;
        ++m_resourceVersion;
        AdvanceAuthorVersion();
        NotifyRoutingChanged();
    }

    [[nodiscard]] int32_t GetRenderQueue() const
    {
        return m_renderState.renderQueue;
    }
    void SetRenderQueue(int32_t queue)
    {
        if (m_renderState.renderQueue == queue && HasOverride(RenderStateOverride::RenderQueue))
            return;
        m_renderState.renderQueue = queue;
        m_renderStateOverrides |= static_cast<uint32_t>(RenderStateOverride::RenderQueue);
        ++m_resourceVersion;
        AdvanceAuthorVersion();
        NotifyRoutingChanged();
    }

    [[nodiscard]] const std::string &GetPassTag() const
    {
        return m_passTag;
    }
    void SetPassTag(const std::string &tag)
    {
        if (m_passTag != tag) {
            ++m_resourceVersion;
            AdvanceAuthorVersion();
            NotifyRoutingChanged();
        }
        m_passTag = tag;
    }

    /// @brief Apply shader render-state annotations to this material.
    /// Render-state defaults imported from ShaderInfo.
    /// Set defaults for render-state fields that have no explicit override.
    void ApplyShaderRenderMeta(const std::string &cullMode, const std::string &depthWrite, const std::string &depthTest,
                               const std::string &blend, int queue, const std::string &passTag = "",
                               const std::string &stencil = "", const std::string &alphaClip = "");

    /// @brief Sync the internal _alpha_clip_threshold material property from the RenderState.
    /// Must be called after any change to alphaClipEnabled / alphaClipThreshold.
    void SyncAlphaClipProperty();

    // ========================================================================
    // RenderState Override Mechanism
    // ========================================================================

    /// @brief Get the current override bitmask.
    [[nodiscard]] uint32_t GetRenderStateOverrides() const
    {
        return m_renderStateOverrides;
    }

    /// @brief Set the entire override bitmask.
    void SetRenderStateOverrides(uint32_t overrides)
    {
        if (m_renderStateOverrides != overrides) {
            InvalidateShaderSelection();
            ++m_resourceVersion;
            AdvanceAuthorVersion();
            NotifyRoutingChanged();
        }
        m_renderStateOverrides = overrides;
    }

    /// @brief Mark a specific render-state field as user-overridden.
    void MarkOverride(RenderStateOverride flag)
    {
        SetRenderStateOverrides(m_renderStateOverrides | static_cast<uint32_t>(flag));
        m_pipelineDirty = true;
    }

    /// @brief Clear a specific override (revert to shader default on next apply).
    void ClearOverride(RenderStateOverride flag)
    {
        SetRenderStateOverrides(m_renderStateOverrides & ~static_cast<uint32_t>(flag));
        m_pipelineDirty = true;
    }

    /// @brief Check if a specific field is user-overridden.
    [[nodiscard]] bool HasOverride(RenderStateOverride flag) const
    {
        return (m_renderStateOverrides & static_cast<uint32_t>(flag)) != 0;
    }

    // ========================================================================
    // Material Properties
    // ========================================================================

    void SetFloat(const std::string &name, float value);
    void SetVector2(const std::string &name, const glm::vec2 &value);
    void SetVector3(const std::string &name, const glm::vec3 &value);
    void SetVector4(const std::string &name, const glm::vec4 &value);
    void SetColor(const std::string &name, const glm::vec4 &color);
    void SetParameter(const std::string &name, MaterialPropertyValue value);
    void SetInt(const std::string &name, int value);
    void SetBool(const std::string &name, bool value);
    void SetUInt(const std::string &name, uint32_t value);
    void SetMatrix(const std::string &name, const glm::mat4 &matrix);
    void SetMatrix(const std::string &name, const glm::mat3 &matrix);
    void SetFloatArray(const std::string &name, const std::vector<float> &values);
    void SetVector4Array(const std::string &name, const std::vector<glm::vec4> &values);
    void SetTextureGuid(const std::string &name, const std::string &textureGuid);
    /// Override sampling for one Texture2D binding without changing the shared
    /// Texture asset.  Passing an all-Inherit state removes the override.
    void SetTextureSampler(const std::string &name, const MaterialTextureSampler &sampler);
    [[nodiscard]] const MaterialTextureSampler *GetTextureSampler(const std::string &name) const noexcept;
    void ClearTextureSampler(const std::string &name);
    /// Runtime sampled output; authored texture GUIDs remain unchanged on disk.
    void SetRenderTexture(const std::string &name, std::shared_ptr<rhi::RenderTexture> texture);
    /// Bind a runtime GPU-resident storage buffer declared by shader reflection.
    /// Buffer references are not serialized; the material keeps the resource alive.
    void SetBuffer(const std::string &name, std::shared_ptr<rhi::ComputeBuffer> buffer);
    [[nodiscard]] std::shared_ptr<rhi::ComputeBuffer> GetBuffer(const std::string &name) const;
    [[nodiscard]] const auto &GetBuffers() const noexcept
    {
        return m_buffers;
    }
    [[nodiscard]] std::shared_ptr<rhi::RenderTexture> GetRenderTexture(const std::string &name) const;
    [[nodiscard]] const auto &GetRenderTextures() const noexcept
    {
        return m_renderTextures;
    }
    [[nodiscard]] bool NeedsTextureAssetResolution() const noexcept
    {
        return m_textureAssetsPending;
    }
    /// Transient notification revision; ordinary animated properties do not
    /// request another resolution of a failed texture asset.
    [[nodiscard]] uint64_t GetTextureAssetRevision() const noexcept
    {
        return m_textureAssetRevision;
    }
    [[nodiscard]] bool HasRuntimeTextureOverride(const std::string &name) const
    {
        return m_runtimeTextureOverrides.count(name) != 0;
    }
    [[nodiscard]] std::string GetTextureDependencyOwner() const
    {
        return "material-textures:" + std::to_string(m_runtimeId);
    }
    void PublishTextureAssets(std::unordered_map<std::string, std::shared_ptr<rhi::RenderTexture>> textures);
    std::unordered_set<std::string>
    ResolveRenderTextureAssets(const std::function<std::shared_ptr<rhi::RenderTexture>(const std::string &)> &load);
    void InvalidateTextureAssets(const std::string &guid, bool deleted);

    /// Validate a Texture/RenderTexture asset GUID or builtin white/black/normal token.
    /// Empty input explicitly clears the property; paths and missing assets fail.
    static std::string RequireTextureGuid(const std::string &textureGuid, bool allowRenderTexture = false);
    void ClearTexture(const std::string &name);
    bool RemoveProperty(const std::string &name);

    [[nodiscard]] bool HasProperty(const std::string &name) const;
    [[nodiscard]] const MaterialProperty *GetProperty(const std::string &name) const;
    /// Typed public access resolves a field once. Rendering uses the prepared
    /// property/layout indices rather than repeating name/type checks.
    [[nodiscard]] const MaterialProperty &RequireProperty(const std::string &name, MaterialPropertyType type) const;
    [[nodiscard]] float GetFloat(const std::string &name) const;
    [[nodiscard]] int GetInt(const std::string &name) const;
    [[nodiscard]] bool GetBool(const std::string &name) const;
    [[nodiscard]] uint32_t GetUInt(const std::string &name) const;
    [[nodiscard]] glm::vec2 GetVector2(const std::string &name) const;
    [[nodiscard]] glm::vec3 GetVector3(const std::string &name) const;
    [[nodiscard]] glm::vec4 GetVector4(const std::string &name) const;
    [[nodiscard]] glm::vec4 GetColor(const std::string &name) const;
    [[nodiscard]] glm::mat4 GetMatrix(const std::string &name) const;
    [[nodiscard]] glm::mat3 GetMatrix3(const std::string &name) const;
    [[nodiscard]] const std::string &GetTextureGuid(const std::string &name) const;
    [[nodiscard]] std::string_view GetTextureDefault(const std::string &name) const;
    [[nodiscard]] const std::unordered_map<std::string, MaterialProperty> &GetAllProperties() const
    {
        return m_properties;
    }

    /// Fill properties omitted by a sparse material document from the linked
    /// shader contract. Existing authored values remain authoritative.
    bool SynchronizeShaderPropertyDefaults(const ShaderProgramArtifact &artifact);

    // ========================================================================
    // Pipeline State
    // ========================================================================

    [[nodiscard]] bool IsPipelineDirty() const
    {
        return m_pipelineDirty;
    }
    void ClearPipelineDirty()
    {
        m_pipelineDirty = false;
    }
    void MarkPipelineDirty()
    {
        m_pipelineDirty = true;
    }

    /// @brief Get a unique hash for this material's pipeline configuration
    [[nodiscard]] size_t GetPipelineHash() const;

    // ========================================================================
    // ShaderProgram integration (reflection-based UBO layout)
    // ========================================================================

    /// @brief Get unique shader ID for pipeline caching.
    [[nodiscard]] std::string GetShaderId() const
    {
        return GetShaderStages().ToString();
    }

    /// @brief Get a unique key for this material (for pipeline/render-data caching)
    [[nodiscard]] const std::string &GetMaterialKey() const
    {
        if (!m_guid.empty())
            return m_guid;
        // A source path is provenance, not identity: separate embedded/runtime
        // material instances can originate from the same model and slot.
        return m_runtimeKey;
    }

    static void RegisterRuntimeMaterial(const std::shared_ptr<InxMaterial> &material);
    [[nodiscard]] static std::shared_ptr<InxMaterial> FindRuntimeMaterial(const std::string &runtimeKey);

    // ========================================================================
    // Serialization
    // ========================================================================

    [[nodiscard]] std::string Serialize() const;
    bool Deserialize(const std::string &jsonStr);
    [[nodiscard]] nlohmann::json SerializeDocument() const;
    [[nodiscard]] nlohmann::json SerializeAuthoringDocument() const;
    bool DeserializeDocument(const nlohmann::json &document);

    // ========================================================================
    // Transient Preview Overlay Stack (isolates uncommitted drag/hover state)
    // ========================================================================

    void BeginPreviewOverlay();
    void EndPreviewOverlay(bool commit = false);
    void ClearPreviewOverlays(bool commit = false);
    [[nodiscard]] bool HasPreviewOverlay() const noexcept
    {
        return !m_previewOverlays.empty();
    }
    [[nodiscard]] size_t GetPreviewOverlayDepth() const noexcept
    {
        return m_previewOverlays.size();
    }

    /// @brief Create a default lit opaque material (engine built-in)
    static std::shared_ptr<InxMaterial> CreateDefaultLit();

    /// @brief Create a default unlit opaque material
    static std::shared_ptr<InxMaterial> CreateDefaultUnlit();

    /// @brief Create the default double-sided transparent LineRenderer material.
    static std::shared_ptr<InxMaterial> CreateDefaultLineMaterial();

    /// @brief Create the default GPU ParticleGraph sprite material.
    static std::shared_ptr<InxMaterial> CreateParticleSpriteMaterial();

    /// @brief Create the read-only built-in six-way lit smoke particle material.
    static std::shared_ptr<InxMaterial> CreateParticleSixWaySmokeMaterial();

    /// @brief Create a gizmo material (uses gizmo shader, unlit, no depth write)
    static std::shared_ptr<InxMaterial> CreateGizmoMaterial();

    /// @brief Create a grid material (distance-fading alpha-blended grid)
    static std::shared_ptr<InxMaterial> CreateGridMaterial();

    /// @brief Create the editor tools material (translate/rotate/scale handles, no depth test)
    static std::shared_ptr<InxMaterial> CreateEditorToolsMaterial();

    /// @brief Create the component gizmos material (script-side, depth-tested, queue 30000)
    static std::shared_ptr<InxMaterial> CreateComponentGizmosMaterial();

    /// @brief Create the component gizmo icon material (TRIANGLE_LIST billboards, queue 31000)
    static std::shared_ptr<InxMaterial> CreateComponentGizmoIconMaterial();

    /// @brief Create the built-in textured camera icon billboard material.
    static std::shared_ptr<InxMaterial> CreateComponentGizmoCameraIconMaterial();

    /// @brief Create the built-in textured light icon billboard material.
    static std::shared_ptr<InxMaterial> CreateComponentGizmoLightIconMaterial();

    /// @brief Create the built-in textured particle-system icon billboard material.
    static std::shared_ptr<InxMaterial> CreateComponentGizmoParticleIconMaterial();

    /// @brief Create a procedural skybox material (gradient sky + sun)
    static std::shared_ptr<InxMaterial> CreateSkyboxProceduralMaterial();

    /// @brief Create the error material (purple-black checkerboard for shader mismatch)
    static std::shared_ptr<InxMaterial> CreateErrorMaterial();

    // ========================================================================
    // Clone (Unity-style Object.Instantiate for materials)
    // ========================================================================

    /// @brief Create a deep copy of this material (Unity: Object.Instantiate).
    /// Copies all properties, shader names, and render state.
    /// The renderer recreates the pipeline and uniform buffer as needed.
    /// The clone has no GUID and no file path (runtime-only instance).
    [[nodiscard]] std::shared_ptr<InxMaterial> Clone() const;
    // Immutable authoring values, with renderer-owned mutable GPU caches.
    // Cached by real material/resource publication changes, never by Host/F.
    [[nodiscard]] std::shared_ptr<InxMaterial> CaptureRenderPublication() const;
    [[nodiscard]] bool IsRenderPublication() const noexcept
    {
        return m_isRenderPublication;
    }
    [[nodiscard]] const std::shared_ptr<const ShaderProgramArtifact> &GetSelectedShaderArtifact() const noexcept
    {
        return m_selectedShaderArtifact;
    }
    [[nodiscard]] std::shared_ptr<const rhi::RenderTextureGeneration>
    GetRenderTextureGeneration(const std::string &name) const;
    /// Renderer-owned copies keep inheriting asset publications for fields
    /// the instance has not authored locally.
    [[nodiscard]] std::shared_ptr<InxMaterial> CloneRendererInstance() const;
    [[nodiscard]] size_t GetRuntimeMemoryBytes() const noexcept;

    void SetGuid(const std::string &guid)
    {
        m_guid = guid;
    }

  private:
    static uint64_t AllocateRuntimeId() noexcept;
    static ShaderAssetReference ResolveShaderReference(ShaderAssetReference reference, const char *stage);
    void TrackRuntimeShaderReferences();
    void PublishDependencies();
    void ApplyDocument(const nlohmann::json &document);
    void PublishDocument(InxMaterial &&staged, bool keepRuntimeBuffers = false);
    void RebaseRendererInstance(const InxMaterial &previous, const InxMaterial &next);
    void AdvanceAuthorVersion();
    void NotifyPresentationContentChanged();
    void SetPropertyValue(const std::string &name, MaterialPropertyType type, MaterialPropertyValue value);

    friend class MaterialLoader;
    friend class ShaderLoader;
    friend class Infernux;
    void ReportShaderProgramError(const std::string &message);
    void InvalidateShaderSelection() noexcept
    {
        m_selectedShaderArtifact.reset();
        m_rejectedRenderPublication.reset();
        m_shaderProgramDiagnostic.reset();
    }

    std::string m_name;
    uint64_t m_runtimeId = AllocateRuntimeId();
    const std::string m_runtimeKey = "runtime-material:" + std::to_string(m_runtimeId);
    std::string m_guid;
    std::string m_filePath; // File path for saving
    std::shared_ptr<AssetDependencyGraph> m_dependencyGraph;
    bool m_builtin = false; // Built-in materials cannot have shader changed

    // Shader identity — separate vert/frag names allow different combinations.
    ShaderAssetReference m_vertexShader;
    ShaderAssetReference m_fragmentShader;

    // Pass tag for draw call filtering, initialized from ShaderInfo.
    std::string m_passTag;

    // Render state
    RenderState m_renderState;

    // Override bitmask: tracks which RenderState fields were set by the user
    // via the Material Inspector (survives shader annotation reapplication).
    uint32_t m_renderStateOverrides = 0;

    // Material properties
    std::unordered_map<std::string, MaterialProperty> m_properties;
    std::unordered_map<std::string, MaterialTextureSampler> m_textureSamplers;
    struct RendererMaterialOverrides
    {
        // An instance remains a user of the source asset after the renderer
        // has replaced its direct asset slot with the local material.
        std::shared_ptr<const InxMaterial> source;
        std::unordered_set<std::string> properties;
        std::unordered_set<std::string> samplers;
    };
    std::unique_ptr<RendererMaterialOverrides> m_rendererMaterialOverrides;
    mutable std::vector<std::weak_ptr<InxMaterial>> m_rendererMaterialInstances;
    std::unordered_map<std::string, std::shared_ptr<rhi::RenderTexture>> m_renderTextures;
    std::unordered_map<std::string, std::shared_ptr<rhi::ComputeBuffer>> m_buffers;
    bool m_isRenderPublication = false;
    std::shared_ptr<const ShaderProgramArtifact> m_selectedShaderArtifact;
    // Only a rejected domain selection retains a complete accepted draw publication.
    std::shared_ptr<InxMaterial> m_rejectedRenderPublication;
    // Source ownership only; copies/publications do not inherit diagnostics.
    std::shared_ptr<OwnedDiagnostic> m_shaderProgramDiagnostic;
    mutable std::weak_ptr<InxMaterial> m_cachedRenderPublication;
    mutable uint64_t m_cachedRenderPublicationVersion = 0;
    std::unordered_map<std::string, std::shared_ptr<const rhi::RenderTextureGeneration>> m_renderTextureGenerations;
    std::unordered_set<std::string> m_runtimeTextureOverrides;
    bool m_textureAssetsPending = true;
    uint64_t m_textureAssetRevision = 0;
    std::vector<std::string> m_shaderPropertyOrder;

    // Dirty flag for pipeline recreation
    bool m_pipelineDirty = true;

    // Dirty flag for properties (UBO needs update)
    bool m_propertiesDirty = true;

    // Monotonic version counter — bumped on every property/state change.
    // Python Inspector can poll this instead of full serialize() each frame.
    uint64_t m_version = 0;
    // Shader-default hydration and texture publication invalidate GPU caches,
    // but do not turn an imported default into an authored material override.
    uint64_t m_derivedVersion = 0;
    // Resource/routing version — unchanged by pure numeric uniform edits.
    uint64_t m_resourceVersion = 0;

    struct PreviewOverlayFrame
    {
        std::string name;
        ShaderAssetReference vertexShader;
        ShaderAssetReference fragmentShader;
        std::string passTag;
        RenderState renderState;
        uint32_t renderStateOverrides = 0;
        std::unordered_map<std::string, MaterialProperty> properties;
        std::unordered_map<std::string, MaterialTextureSampler> textureSamplers;
        std::vector<std::string> shaderPropertyOrder;
        uint64_t version = 0;
        uint64_t derivedVersion = 0;
        uint64_t resourceVersion = 0;
    };
    std::vector<PreviewOverlayFrame> m_previewOverlays;

    // True when the backing .mat file has been deleted from disk.
    // All holders should release or ignore a deleted material.
    bool m_isDeleted = false;

    friend class Infernux;
    friend class InxVkCoreModular;

  public:
    // ========================================================================
    // Properties Dirty Flag (for UBO sync optimization)
    // ========================================================================

    [[nodiscard]] bool IsPropertiesDirty() const
    {
        return m_propertiesDirty;
    }
    void ClearPropertiesDirty()
    {
        m_propertiesDirty = false;
    }
    void MarkPropertiesDirty()
    {
        m_propertiesDirty = true;
    }

    /// Monotonic version — incremented on every property / render-state change.
    [[nodiscard]] uint64_t GetVersion() const
    {
        return m_version;
    }
    [[nodiscard]] uint64_t GetAuthoredVersion() const
    {
        return m_version - m_derivedVersion;
    }
    /// Monotonic version for resource bindings and render-state routing; ignores pure numeric uniform edits.
    [[nodiscard]] uint64_t GetResourceVersion() const noexcept
    {
        return m_resourceVersion;
    }
};

} // namespace infernux
