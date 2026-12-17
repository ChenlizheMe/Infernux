#pragma once

#include "Component.h"
#include "function/renderer/InxRenderStruct.h"
#include "function/renderer/RendererParameterBlock.h"
#include <array>
#include <cstdint>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetRef.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace infernux
{

struct SemanticTypeDescriptor;

namespace rhi
{
class ComputeBuffer;
}

/**
 * @brief Reference to a mesh resource for rendering.
 *
 * This is a lightweight reference to mesh data stored elsewhere.
 * The actual vertex/index data is managed by the resource system.
 */
struct MeshRef
{
    uint64_t meshId = 0; // Resource ID for the mesh

    bool IsValid() const
    {
        return meshId != 0;
    }
};

/// Derive standard rendering attributes from authored triangle topology.
/// Equal positions are not welded; UV/hard-edge splits remain authoritative.
void RecalculateMeshNormals(std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices);
void RecalculateMeshTangents(std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices);

/**
 * @brief MeshRenderer component for rendering 3D meshes.
 *
 * Attach to a GameObject to make it render a mesh.
 * The renderer uses the Transform of the GameObject for positioning.
 *
 * Material reference uses a single AssetRef<InxMaterial> identified by GUID.
 * Serialization writes only "materialGuid"; deserialization resolves via
 * AssetRegistry to obtain the live InxMaterial pointer.
 */
class MeshRenderer : public Component
{
    struct ImportedMaterialState
    {
        std::string guid;
        uint64_t authoredVersion = 0;
    };

  public:
    // Opaque in Python: an editor preview owns only material bindings, not a
    // complete mesh snapshot or a second material asset document.
    struct MaterialBindingsSnapshot
    {
        std::string owner;
        std::vector<AssetRef<InxMaterial>> materials;
        std::vector<bool> instanced;
        std::vector<std::optional<ImportedMaterialState>> imported;
        std::array<size_t, 3> parameterSizes{};
    };
    [[nodiscard]] static SemanticTypeDescriptor DescribeSemanticType();

    [[nodiscard]] static ComponentTypeConstraints GetTypeConstraints()
    {
        ComponentTypeConstraints constraints;
        constraints.allowMultiple = false;
        constraints.exclusiveGroups = {"renderer-owner"};
        return constraints;
    }

    MeshRenderer() = default;
    ~MeshRenderer() override;

    [[nodiscard]] const char *GetTypeName() const override
    {
        return "MeshRenderer";
    }

    // ========================================================================
    // Lifecycle — register/unregister with SceneManager component registry
    // ========================================================================

    void OnEnable() override;
    void OnDisable() override;

    // ========================================================================
    // Mesh
    // ========================================================================

    [[nodiscard]] const MeshRef &GetMesh() const
    {
        return m_mesh;
    }
    void SetMesh(const MeshRef &mesh)
    {
        m_mesh = mesh;
        ++m_geometryVersion;
    }
    void SetMesh(uint64_t meshId)
    {
        m_mesh.meshId = meshId;
        m_useInlineMesh = false;
        ++m_geometryVersion;
    }

    /// @brief Set mesh from inline vertex/index data (for primitives)
    void SetMesh(std::vector<Vertex> vertices, std::vector<uint32_t> indices);

    /// Replace visual geometry without automatically recooking colliders.
    /// Existing drawable renderers use the render-content invalidation path.
    void SetProceduralMesh(std::vector<Vertex> vertices, std::vector<uint32_t> indices);

    /// Rebuild CPU-resident inline attributes. Resident compute meshes derive
    /// these attributes on the GPU instead of forcing a readback.
    void RecalculateInlineNormals();
    void RecalculateInlineTangents();
    void RecalculateInlineBounds();

    /// @brief Set mesh from shared static primitive data (zero-copy).
    /// The referenced vectors must outlive this MeshRenderer.
    void SetSharedPrimitiveMesh(const std::vector<Vertex> &vertices, const std::vector<uint32_t> &indices,
                                const std::string &primitiveName);

    /// @brief Get/set the display name for inline (primitive) meshes.
    [[nodiscard]] const std::string &GetInlineMeshName() const
    {
        return m_inlineMeshName;
    }
    void SetInlineMeshName(const std::string &name)
    {
        m_inlineMeshName = name;
    }

    // ========================================================================
    // Mesh asset reference (for model-file meshes managed by AssetRegistry)
    // ========================================================================

    /// @brief Set mesh from asset GUID + pre-resolved pointer
    void SetMeshAsset(const std::string &guid, std::shared_ptr<InxMesh> mesh);

    /// @brief Set mesh from asset GUID only (resolution deferred)
    void SetMeshAssetGuid(const std::string &guid);

    /// @brief Clear the asset-managed mesh reference.
    void ClearMeshAsset();

    /// @brief Handle asset graph notifications for the referenced mesh asset.
    virtual void OnMeshAssetEvent(const std::string &meshGuid, AssetEvent event);

    /// @brief Invalidate or reconnect material slots without changing GUIDs.
    void OnMaterialAssetEvent(const std::string &guid, AssetEvent event);

    /// Republish an effective renderer-local texture after its asset generation changes.
    void OnParameterTextureAssetEvent(const std::string &guid, AssetEvent event);

    /// @brief Get the mesh asset reference
    [[nodiscard]] const AssetRef<InxMesh> &GetMeshAssetRef() const
    {
        return m_meshAsset;
    }

    /// @brief Get the mesh asset GUID (empty if using inline or no asset)
    [[nodiscard]] const std::string &GetMeshAssetGuid() const
    {
        return m_meshAsset.GetGuid();
    }

    /// @brief Check if this renderer uses an asset-managed mesh
    [[nodiscard]] bool HasMeshAsset() const
    {
        return m_meshAsset.HasGuid();
    }

    /// @brief Mark the mesh GPU buffer as needing re-upload (after asset reload)
    void MarkMeshBufferDirty()
    {
        m_meshBufferDirty = true;
        s_globalMeshBufferDirtyRevision.fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] static uint64_t GetGlobalMeshBufferDirtyRevision() noexcept
    {
        return s_globalMeshBufferDirtyRevision.load(std::memory_order_relaxed);
    }

    /// @brief Check and consume the dirty flag
    [[nodiscard]] bool ConsumeMeshBufferDirty();

    /// @brief Inline check for pending non-procedural mesh buffer dirty flag
    [[nodiscard]] bool HasRawMeshBufferDirty() const noexcept
    {
        return m_meshBufferDirty;
    }

  private:
    inline static std::atomic<uint64_t> s_globalMeshBufferDirtyRevision{1};

  public:
    /// @brief Check if this renderer uses inline mesh data
    [[nodiscard]] bool HasInlineMesh() const
    {
        EnsureProceduralGeometryCurrent();
        return m_useInlineMesh;
    }

    /// Shared inline meshes are immutable engine-owned primitive streams.
    /// Their pointer identity is stable for the process lifetime, so render
    /// extraction can retain the stream directly instead of snapshotting the
    /// same Cube/Quad data once per GameObject.
    [[nodiscard]] bool HasSharedInlineMesh() const
    {
        EnsureProceduralGeometryCurrent();
        return m_useInlineMesh && m_sharedVertices != nullptr && m_sharedIndices != nullptr;
    }

    /// Stable cache identity for an engine-owned inline primitive.
    [[nodiscard]] std::string GetSharedInlineMeshGuid() const
    {
        if (HasSharedInlineMesh() && m_cachedInlineMesh)
            return CachedMeshGuidPrefix + m_inlineArtifactKey;
        return HasSharedInlineMesh() && !m_inlineMeshName.empty() ? BuiltinMeshGuidPrefix + m_inlineMeshName : "";
    }

    [[nodiscard]] std::shared_ptr<const void> GetSharedInlineMeshOwner() const
    {
        return m_cachedInlineMesh;
    }

    /// @brief Get inline vertex data
    [[nodiscard]] const std::vector<Vertex> &GetInlineVertices() const
    {
        EnsureProceduralGeometryCurrent();
        return m_sharedVertices ? *m_sharedVertices : m_inlineVertices;
    }

    /// @brief Get inline index data
    [[nodiscard]] const std::vector<uint32_t> &GetInlineIndices() const
    {
        EnsureProceduralGeometryCurrent();
        return m_sharedIndices ? *m_sharedIndices : m_inlineIndices;
    }

    /// Identity of the authored geometry used by rendering and pending result bindings.
    [[nodiscard]] uint64_t GetInlineMeshVersion() const
    {
        EnsureProceduralGeometryCurrent();
        return m_geometryVersion;
    }

    /// Bind canonical interleaved Vertex storage owned by inx.buffer. The
    /// authored mesh continues to own topology and all initial attributes;
    /// compute may update the resident stream in place without CPU readback.
    void SetVertexBuffer(std::shared_ptr<rhi::ComputeBuffer> buffer, const glm::vec3 &boundsMin,
                         const glm::vec3 &boundsMax, bool worldSpace = false);
    void ClearVertexBuffer();
    /// Bind a resident model/bounds publication without updating CPU Transform.
    void SetPoseBuffer(std::shared_ptr<RenderPoseBuffer> source, uint32_t element, uint64_t continuity = 0);
    void ClearPoseBuffer();
    [[nodiscard]] const std::shared_ptr<RenderPoseBuffer> &GetPoseBuffer() const noexcept
    {
        return m_poseBuffer;
    }
    [[nodiscard]] RenderPoseBinding GetDevicePose() const noexcept
    {
        return {m_poseBuffer ? m_poseBuffer->Acquire() : nullptr, m_poseElement, m_poseContinuity};
    }
    [[nodiscard]] const std::shared_ptr<rhi::ComputeBuffer> &GetVertexBuffer() const noexcept
    {
        return m_vertexBuffer;
    }
    [[nodiscard]] bool HasVertexBuffer() const noexcept
    {
        return static_cast<bool>(m_vertexBuffer);
    }
    [[nodiscard]] bool IsVertexBufferWorldSpace() const noexcept
    {
        return m_vertexBuffer && m_vertexBufferWorldSpace;
    }
    /// Allocated canonical-Vertex slots in the resident stream.  The effective
    /// draw count remains the authored mesh's vertex count; spare slots allow
    /// compute workloads to keep one allocation while their active range
    /// changes within an explicitly chosen capacity.
    [[nodiscard]] size_t GetVertexBufferCapacity() const noexcept;

    // ========================================================================
    // Materials (multi-slot, submesh-indexed)
    // ========================================================================

    /// @brief Get the number of material slots.
    [[nodiscard]] uint32_t GetMaterialCount() const
    {
        return static_cast<uint32_t>(m_materials.size());
    }

    /// @brief Get material on a specific slot (nullptr if not assigned).
    [[nodiscard]] std::shared_ptr<InxMaterial> GetMaterial(uint32_t slot = 0) const;
    [[nodiscard]] std::shared_ptr<InxMaterial> GetInstancedMaterial(uint32_t slot = 0);
    [[nodiscard]] bool IsMaterialInstantiated(uint32_t slot = 0) const
    {
        return slot < m_materialInstanced.size() && m_materialInstanced[slot];
    }
    [[nodiscard]] MaterialBindingsSnapshot CaptureMaterialBindings() const;
    void RestoreMaterialBindings(const MaterialBindingsSnapshot &snapshot);

    /// @brief Get the effective material for a slot (returns default if none).
    [[nodiscard]] virtual std::shared_ptr<InxMaterial> GetEffectiveMaterial(uint32_t slot = 0) const;

    /// @brief Get the GUID of the material at a specific slot.
    [[nodiscard]] std::string GetMaterialGuid(uint32_t slot = 0) const;

    /// @brief Get all material GUIDs.
    [[nodiscard]] std::vector<std::string> GetMaterialGuids() const;

    /// @brief Set a material on a specific slot by GUID (resolution deferred).
    void SetMaterial(uint32_t slot, const std::string &guid);

    /// @brief Set a material on a specific slot by pointer.
    void SetMaterial(uint32_t slot, std::shared_ptr<InxMaterial> material);

    /// @brief Bulk-set all materials from GUID list.
    void SetMaterials(const std::vector<std::string> &guids);

    using MaterialSlotValue = std::variant<std::string, std::shared_ptr<InxMaterial>>;
    /// Replace all slots, preserving explicit native instances and unresolved GUIDs.
    void SetMaterialSlots(const std::vector<MaterialSlotValue> &materials);

    /// @brief Resize the material slot array (new slots get empty refs).
    void SetMaterialSlotCount(uint32_t count);

    /// @brief Get all material AssetRefs.
    [[nodiscard]] const std::vector<AssetRef<InxMaterial>> &GetMaterialRefs() const
    {
        return m_materials;
    }

    /// @brief Synchronize material slot count to match mesh submesh count.
    void SyncMaterialSlotsToMesh();

    // ========================================================================
    // Per-renderer material parameters
    // ========================================================================

    /// Publish one parameter override for a material slot. The value type must
    /// exactly match the shader-reflected material property type. Persistent
    /// values are serialized; runtime values live only for this component
    /// lifetime and take precedence over persistent values.
    void SetParameter(uint32_t slot, const std::string &name, MaterialPropertyValue value, bool persistent = false,
                      const std::string &owner = "script");
    [[nodiscard]] const MaterialProperty *GetParameter(uint32_t slot, const std::string &name,
                                                       bool persistentOnly = false,
                                                       const std::string &owner = "") const;
    [[nodiscard]] bool RemoveParameter(uint32_t slot, const std::string &name, bool persistent = false,
                                       const std::string &owner = "script");
    void ClearParameters(uint32_t slot, bool persistent = false, const std::string &owner = "script");
    [[nodiscard]] std::shared_ptr<const RendererParameterBlock> GetParameterBlock(uint32_t slot = 0) const;

    // ========================================================================
    // Rendering flags
    // ========================================================================

    // ========================================================================
    // Submesh filtering
    // ========================================================================

    /// @brief Get the submesh index filter (-1 = render all submeshes).
    [[nodiscard]] int32_t GetSubmeshIndex() const
    {
        return m_submeshIndex;
    }

    /// @brief Set which submesh to render (-1 = all, >= 0 = specific submesh).
    void SetSubmeshIndex(int32_t index);

    /// @brief Get the mesh pivot offset (pre-transform to re-center submesh geometry).
    [[nodiscard]] const glm::vec3 &GetMeshPivotOffset() const
    {
        return m_meshPivotOffset;
    }

    /// @brief Set the mesh pivot offset (used to re-center submesh geometry around the transform).
    void SetMeshPivotOffset(const glm::vec3 &offset);

    /// @brief Get the node group filter (-1 = render all nodes, >= 0 = specific node group).
    [[nodiscard]] int32_t GetNodeGroup() const
    {
        return m_nodeGroup;
    }

    /// @brief Set which node group to render (-1 = all, >= 0 = specific node group).
    void SetNodeGroup(int32_t group);

    /// Imported hierarchy instances consume node-local geometry; ordinary mesh
    /// assignments retain the merged model-space view. Persisted with the binding.
    void SetModelMeshAsset(const std::string &guid, std::shared_ptr<InxMesh> mesh, std::vector<std::string> path);
    [[nodiscard]] const std::vector<std::string> &GetModelNodePath() const noexcept
    {
        return m_modelNodePath;
    }
    /// Stable imported subresource identity used to reconcile DCC renames.
    [[nodiscard]] const std::string &GetModelSubresourceId() const noexcept
    {
        return m_modelSubresourceId;
    }
    [[nodiscard]] bool IsModelNodeLocal() const noexcept
    {
        return !m_modelNodePath.empty() || !m_modelSubresourceId.empty();
    }
    [[nodiscard]] bool IsModelNodeMissing() const noexcept
    {
        return IsModelNodeLocal() && m_nodeGroup < 0;
    }
    [[nodiscard]] std::shared_ptr<const MeshGeometry> GetAssetGeometry() const;

    [[nodiscard]] bool CastsShadows() const
    {
        return m_castShadows;
    }
    void SetCastShadows(bool cast);

    [[nodiscard]] bool ReceivesShadows() const
    {
        return m_receiveShadows;
    }
    void SetReceivesShadows(bool receive);

    // ========================================================================
    // Bounds (for culling)
    // ========================================================================

    /// @brief Get local-space bounding box (from mesh)
    [[nodiscard]] const glm::vec3 &GetLocalBoundsMin() const
    {
        EnsureProceduralGeometryCurrent();
        return m_localBoundsMin;
    }
    [[nodiscard]] const glm::vec3 &GetLocalBoundsMax() const
    {
        EnsureProceduralGeometryCurrent();
        return m_localBoundsMax;
    }

    /// @brief Set local bounds (usually from mesh loading)
    void SetLocalBounds(const glm::vec3 &min, const glm::vec3 &max)
    {
        m_localBoundsMin = min;
        m_localBoundsMax = max;
    }

    /// @brief Get world-space bounding box (transformed by GameObject)
    void GetWorldBounds(glm::vec3 &outMin, glm::vec3 &outMax) const;

    /// @brief Compute world bounds from a pre-computed world matrix (avoids double GetWorldMatrix)
    virtual void ComputeWorldBounds(const glm::mat4 &worldMatrix, glm::vec3 &outMin, glm::vec3 &outMax) const;

    /// @brief Resolve the matrix submitted to rendering for this renderer.
    /// Procedural renderers may override this when their authored geometry is
    /// already expressed in world space.
    [[nodiscard]] virtual glm::mat4 ResolveRenderWorldMatrix(const glm::mat4 &objectWorldMatrix) const
    {
        return IsVertexBufferWorldSpace() ? glm::mat4(1.0f) : objectWorldMatrix;
    }

    /// Static selected meshes are recentered; a skin already supplies its root-space positions.
    [[nodiscard]] virtual glm::mat4 ResolveSubmeshWorldMatrix(const glm::mat4 &rendererWorldMatrix) const
    {
        return GetSubmeshIndex() >= 0 ? glm::translate(rendererWorldMatrix, GetMeshPivotOffset()) : rendererWorldMatrix;
    }

    /// Resolve the transform applied to authored bounds. World-space resident
    /// vertices bypass the render transform, but their conservative bounds
    /// remain attached to the GameObject pose captured when the buffer was
    /// bound. This keeps culling, picking and editor tools on the same moving
    /// Transform anchor without reading vertex data back from the GPU.
    [[nodiscard]] virtual glm::mat4 ResolveBoundsWorldMatrix(const glm::mat4 &objectWorldMatrix) const
    {
        return IsVertexBufferWorldSpace() ? objectWorldMatrix * m_vertexBufferWorldBoundsAnchorInverse
                                          : objectWorldMatrix;
    }

    /// Refresh transform-dependent procedural data before render extraction.
    virtual void RefreshProceduralGeometry(const glm::mat4 &objectWorldMatrix)
    {
        (void)objectWorldMatrix;
    }

    /// CPU-authored geometry or bounds may still consume a transform when a
    /// device pose drives rasterization. Ordinary object-space meshes do not.
    [[nodiscard]] virtual bool RequiresCpuPoseForGeometry() const noexcept
    {
        return IsVertexBufferWorldSpace();
    }

    [[nodiscard]] virtual bool IsLineGeometry() const noexcept
    {
        return false;
    }

    /// @brief Recompute local bounds from inline vertex positions.
    void ComputeLocalBoundsFromInlineVertices();

    /// @brief Recompute local bounds for a specific node group.
    void UpdateBoundsForMeshSelection(const std::shared_ptr<InxMesh> &mesh);

    // ========================================================================
    // Serialization
    // ========================================================================

    [[nodiscard]] nlohmann::json SerializeDocument() const override;
    static void ValidateSerializedDocument(const nlohmann::json &document);
    bool DeserializeDocument(const nlohmann::json &document) override;
    [[nodiscard]] std::unique_ptr<Component> Clone() const override;

  protected:
    friend class SceneRenderExtractor;
    virtual void OnMeshSourceChanged()
    {
    }
    virtual void ApplyRendererDocumentFields(const nlohmann::json &)
    {
    }
    void CopyMaterialBindingsTo(MeshRenderer &destination) const;
    /// Procedural authors may coalesce edits until a geometry consumer asks
    /// for the current snapshot. Ordinary mesh renderers have no pending work.
    virtual void EnsureProceduralGeometryCurrent() const
    {
    }
    static void ValidateSerializedDocumentForType(const nlohmann::json &document, std::string_view expectedType);

    // Engine-derived parameters have a component-defined type before a shader
    // is linked. Callers validate their value; publication shares the same
    // owner/precedence/dependency path as the public reflected parameter API.
    void SetRuntimeParameterProperty(uint32_t slot, MaterialProperty property, const std::string &owner);

    /// Derived renderers may generate their inline mesh entirely from their
    /// authored fields and omit that cache from scene documents.
    [[nodiscard]] virtual bool ShouldSerializeInlineMeshData() const
    {
        return true;
    }

  private:
    /// Populate empty slots and refresh untouched imported defaults. Explicit
    /// assignments and authored material edits survive model reimport.
    void ApplyEmbeddedMaterialsFromMesh(const std::shared_ptr<InxMesh> &mesh);
    void ResolveModelNodeBinding();
    void ApplyMeshAsset(AssetRef<InxMesh> asset, std::vector<std::string> path, std::string identity, int32_t group);
    [[nodiscard]] bool IsUnmodifiedEmbeddedMaterial(size_t slot) const;

    void MarkMeshSourceDirty()
    {
        ++m_geometryVersion;
        MarkMeshBufferDirty();
    }

    MeshRef m_mesh;

    // Material slots — one per submesh, GUID-based, resolved via AssetRegistry
    struct RuntimeParameterEntry
    {
        MaterialProperty property;
        uint64_t writeRevision = 0;
    };
    using RuntimeParameterLayer = std::unordered_map<std::string, RuntimeParameterEntry>;
    using RuntimeParameterOwners = std::unordered_map<std::string, RuntimeParameterLayer>;

    std::vector<AssetRef<InxMaterial>> m_materials;
    std::vector<bool> m_materialInstanced;
    // Imported defaults are derived data. An explicit assignment or a material
    // edit becomes an authored override; untouched defaults follow reimport.
    std::vector<std::optional<ImportedMaterialState>> m_embeddedMaterialVersions;
    std::vector<std::unordered_map<std::string, MaterialProperty>> m_persistentParameters;
    std::vector<RuntimeParameterOwners> m_runtimeParameters;
    std::vector<std::shared_ptr<const RendererParameterBlock>> m_parameterBlocks;
    std::unordered_set<std::string> m_parameterTextureDependencies;
    uint64_t m_runtimeParameterWriteRevision = 0;
    uint64_t m_parameterRevision = 0;

    void EnsureParameterSlot(uint32_t slot);
    void PublishParameterSlot(uint32_t slot, bool refreshTextures = true);
    void RefreshParameterTextureDependencies();

    // Mesh asset reference (for model-file meshes managed by AssetRegistry)
    AssetRef<InxMesh> m_meshAsset;
    bool m_meshBufferDirty = false;
    uint64_t m_geometryVersion = 1;

    // Inline mesh data (for primitives, not using resource system)
    std::vector<Vertex> m_inlineVertices;
    std::vector<uint32_t> m_inlineIndices;
    // Shared primitive mesh data (zero-copy pointer to static data)
    const std::vector<Vertex> *m_sharedVertices = nullptr;
    const std::vector<uint32_t> *m_sharedIndices = nullptr;
    std::shared_ptr<InxMesh> m_cachedInlineMesh;
    std::string m_inlineArtifactKey;
    bool m_useInlineMesh = false;
    std::string m_inlineMeshName; // display name for inline (primitive) meshes
    // Runtime-only GPU vertex storage is deliberately absent from scene
    // serialization and cloning. Scripts recreate it for each Play lifetime.
    std::shared_ptr<rhi::ComputeBuffer> m_vertexBuffer;
    std::shared_ptr<RenderPoseBuffer> m_poseBuffer;
    uint32_t m_poseElement = 0;
    uint64_t m_poseContinuity = 0;
    bool m_vertexBufferWorldSpace = false;
    glm::mat4 m_vertexBufferWorldBoundsAnchorInverse{1.0f};

    int32_t m_submeshIndex = -1; // -1 = render all submeshes, >= 0 = single submesh
    int32_t m_nodeGroup = -1;    // -1 = render all node groups, >= 0 = specific node group
    std::vector<std::string> m_modelNodePath;
    std::string m_modelSubresourceId;
    glm::vec3 m_meshPivotOffset{0.0f}; // Pre-transform to re-center submesh geometry

    bool m_castShadows = true;
    bool m_receiveShadows = true;

    // Local-space bounding box
    glm::vec3 m_localBoundsMin{-0.5f};
    glm::vec3 m_localBoundsMax{0.5f};
};

} // namespace infernux
