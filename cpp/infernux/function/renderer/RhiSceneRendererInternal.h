#pragma once

#include "RhiSceneRenderer.h"

#include "RenderInstanceHistory.h"
#include "RenderPoseBuffer.h"
#include "RhiRenderGraph.h"
#include "SceneDrawRouting.h"
#include "SceneMaterialPass.h"
#include "SceneMeshVisibility.h"
#include "SceneShadowMeshDemand.h"
#include "lighting/ForwardPlusLightGrid.h"
#include "lighting/ViewLighting.h"
#include "rhi/RenderTextureRegistry.h"
#include "rhi/RhiBuffer.h"
#include "rhi/RhiComputeHost.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

struct RhiSceneRenderer::Impl
{
    using Buffer = std::shared_ptr<rhi::BufferResource>;
    using Texture = std::shared_ptr<const rhi::TextureResource>;

    struct Geometry
    {
        std::shared_ptr<const void> owner;
        const std::vector<Vertex> *sourceVertices = nullptr;
        const std::vector<uint32_t> *sourceIndices = nullptr;
        uint64_t revision = 0;
        uint64_t lastFrame = 0;
        size_t vertexCount = 0;
        size_t indexCount = 0;
        MeshIndexFormat sourceFormat = MeshIndexFormat::Auto;
        MeshIndexFormat format = MeshIndexFormat::Auto;
        Buffer vertices;
        Buffer indices;
    };

    struct MaterialKey
    {
        const InxMaterial *material = nullptr;
        const RendererParameterBlock *parameters = nullptr;
        RenderPoseAllocations pose{};

        bool operator==(const MaterialKey &other) const noexcept
        {
            return material == other.material && parameters == other.parameters && pose == other.pose;
        }
    };

    struct MaterialKeyHash
    {
        size_t operator()(const MaterialKey &key) const noexcept
        {
            size_t seed = std::hash<const void *>{}(key.material);
            seed ^= std::hash<const void *>{}(key.parameters) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
            seed ^=
                std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.models)) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
            seed ^= std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.previousModels)) + 0x9e3779b9u + (seed << 6) +
                    (seed >> 2);
            seed ^=
                std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.bounds)) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
            return seed;
        }
    };

    struct Material
    {
        std::shared_ptr<const ShaderProgramArtifact> artifact;
        RenderState state;
        bool invertCulling = false;
        uint64_t lastFrame = 0;

        struct Program
        {
            MaterialPassPipelineDescriptor pass;
            std::unique_ptr<SceneMaterialPass> bindings;
            std::array<uint64_t, 8> preparedFrame{};
            std::array<const rhi::TextureResource *, 8> preparedMask{};
            std::array<bool, 8> preparedReady{};
        };

        std::unordered_map<const GraphCommandDesc *, std::array<Program, 2>> programs;
    };

    struct MaterialPipelineKey
    {
        const ShaderProgramArtifact *artifact;
        RenderState state;
        MaterialPassPipelineDescriptor pass;
        bool visibleInstances;

        bool operator==(const MaterialPipelineKey &other) const noexcept
        {
            return artifact == other.artifact && state == other.state && pass == other.pass &&
                   visibleInstances == other.visibleInstances;
        }
    };

    struct MaterialPipelineKeyHash
    {
        size_t operator()(const MaterialPipelineKey &key) const noexcept
        {
            size_t seed = std::hash<const ShaderProgramArtifact *>{}(key.artifact);
            const auto combine = [&seed](size_t value) { seed ^= value + 0x9e3779b9u + (seed << 6) + (seed >> 2); };
            combine(key.state.Hash());
            combine(MaterialPassPipelineDescriptorHash{}(key.pass));
            combine(key.visibleInstances);
            return seed;
        }
    };

    struct Draw
    {
        DrawCall source;
        Buffer vertices;
        Buffer indices;
        std::shared_ptr<rhi::ComputeBuffer> residentVertices;
        rhi::BufferHandle vertexBuffer;
        uint64_t vertexBytes = 0;
        MeshIndexFormat indexFormat = MeshIndexFormat::UInt32;
        std::shared_ptr<const RenderPoseValue> previousPose;
        uint32_t instance = 0;
        uint32_t directInstance = 0;
        uint32_t visibilityBatch = UINT32_MAX;
        uint64_t shadowMask = 0;
        bool sky = false;
        bool gpuVisibility = false;
        bool visibilityHead = false;
    };

    struct OrderedDraw
    {
        size_t index = 0;
        float depth = 0.0f;
        SceneDrawMaterialBinding binding;
        Material::Program *program = nullptr;
        bool indirect = false;
    };

    struct PreparedDrawPass
    {
        const GraphCommandDesc *command = nullptr;
        ShaderCompileTarget target = ShaderCompileTarget::Forward;
        std::vector<OrderedDraw> draws;
        std::vector<std::vector<uint32_t>> shadowDraws;
    };

    struct ViewResources
    {
        struct VisibilityInputs
        {
            struct BatchDraw
            {
                RenderDrawIdentity identity;
                std::optional<SceneMeshBatchKey> key;
                SceneMeshVisibilityPlan::BatchLocation location{};
            };

            std::array<uint64_t, 8> sourceRevision{};
            uint64_t inputRevision = 0;
            SceneMeshVisibilityPlan plan;
            std::vector<SceneMeshInstanceSeed> seeds;
            std::vector<BatchDraw> draws;
            std::vector<uint8_t> batchStationaryMotion;
            bool fits = true;
        };

        Buffer camera;
        Buffer globals;
        Buffer lighting;
        Buffer canonicalLights;
        Buffer models;
        Buffer skins;
        Buffer bones;
        Buffer instances;
        lighting::ViewLighting viewLighting;
        SceneShadowMeshDemand shadowDemand;
        SceneShadowCasterGroups shadowWorldGroups;
        std::vector<uint64_t> shadowWorldMasks;
        std::optional<std::array<uint64_t, 2>> shadowWorldRevision;
        std::optional<RenderEnvironmentImage> environmentImage;
        Texture environmentPanorama;
        bool environmentPending = false;
        uint64_t canonicalGeneration = 0;
        uint64_t canonicalDataBytes = 0;
        uint32_t screenDirectionalShadowOverride = 0;
        std::shared_ptr<const rhi::BufferResource> surfaceRecords;
        std::vector<Buffer> shadowCameras;
        std::vector<Buffer> shadowParameters;
        Texture shadow;
        rhi::BindGroupDesc particleViewDescription;
        rhi::BindGroupHandle particleDefaultGroup;
        rhi::BindGroupHandle particleMaskGroup;
        rhi::TextureViewHandle particleMaskView;
        FullscreenViewBindings fullscreenBindings;
        std::array<rhi::BufferHandle, 6> fullscreenBuffers{};
        std::unique_ptr<lighting::ForwardPlusLightGrid> grid;
        std::unique_ptr<SceneMeshVisibilityFrame> visibility;
        VisibilityInputs visibilityInputs;
        bool usesGrid = false;
        rhi::TextureViewHandle fullscreenShadow;
        std::shared_ptr<const RenderGraphDescription> graph;
        std::shared_ptr<const RenderViewData> acceptedView;
        glm::mat4 previousViewProjection{1.0f};
        glm::vec2 previousJitter{0.0f};
        float previousTime = 0.0f;
        uint32_t temporalSample = 0;
        bool useMotion = false;
        RenderInstanceHistory motion;
        std::unordered_map<MaterialKey, Material, MaterialKeyHash> materials;
        std::vector<Draw> draws;
        std::vector<PreparedDrawPass> drawPasses;
        std::vector<uint32_t> visibilityBatchInstanceCounts;
        size_t drawPassCount = 0;
    };

    struct RayTextureCacheEntry
    {
        const rhi::TextureResource *source = nullptr;
        uint64_t version = 0;
        std::shared_ptr<const rhi::TextureGpuView> view;
    };

    rhi::Device *device = nullptr;
    RhiSceneTextureCallbacks textureCallbacks;
    rhi::BindingLayoutHandle viewLayout;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t shadowResolution = 0;
    Texture white;
    Texture black;
    Texture normal;
    Texture defaultShadow;
    bool skyEnabled = true;
    bool shadowsEnabled = true;
    uint64_t frameIndex = 0;
    EngineGlobalsUBO frameGlobals{};
    std::shared_ptr<const RenderWorldFrame> frame;
    std::shared_ptr<const RenderViewData> view;
    rhi::RenderTextureRegistry renderTextures;
    uint32_t outputWidth = 1;
    uint32_t outputHeight = 1;
    std::shared_ptr<lighting::ForwardPlusGridPipeline> gridProgram;
    std::shared_ptr<SceneMeshVisibilityProgram> visibilityProgram;
    Buffer dummy;
    std::vector<glm::mat4> modelValues;
    std::vector<glm::mat4> boneValues;
    std::vector<GPUSkinInstanceData> skinValues;
    std::vector<GPUInstanceAuxData> instanceValues;
    std::unordered_map<std::string, RayTextureCacheEntry> rayTextureViews;
    std::unordered_map<const std::vector<Vertex> *, Geometry> geometry;
    const std::vector<Vertex> *lastResolvedVertices = nullptr;
    Geometry *lastResolvedGeometry = nullptr;
    std::unordered_map<RenderDrawIdentity, Geometry, RenderDrawIdentityHash> ownedGeometry;
    std::unordered_map<MaterialPipelineKey, std::shared_ptr<SceneMaterialPipeline>, MaterialPipelineKeyHash>
        materialPipelines;
    std::unordered_map<uint64_t, ViewResources> views;
    ViewResources *current = nullptr;
    glm::mat4 preparedProjection{1.0f};
    glm::mat4 preparedViewProjection{1.0f};
    glm::vec2 preparedJitter{0.0f};

    ~Impl();

    void SelectView(const RenderViewPlan &plan, ViewResources &resources);

    void Upload(Buffer &buffer, const void *data, uint64_t bytes, rhi::BufferUsageFlags usage);
    template <typename T> void Uniform(Buffer &buffer, const T &value)
    {
        Upload(buffer, &value, sizeof(value), rhi::BufferUsageFlags::Uniform);
    }
    template <typename T> void Storage(Buffer &buffer, const std::vector<T> &values)
    {
        Upload(buffer, values.data(), values.size() * sizeof(T), rhi::BufferUsageFlags::Storage);
    }

    Texture CreateDepthAttachment(uint32_t w, uint32_t h, uint32_t sampleCount, bool sampled);
    Texture ResolveTexture(const std::string &guid, const MaterialTextureSampler &sampler, bool requiredAsset = false);
    [[nodiscard]] rhi::BufferHandle AcceptedBuffer(const std::shared_ptr<rhi::ComputeBuffer> &value) const;

    Geometry &ResolveGeometry(const DrawCall &draw);
    Material &ResolveMaterial(const InxMaterial &material, const RendererParameterBlock *parameters,
                              const RenderPoseAllocations &pose);
    std::shared_ptr<SceneMaterialPipeline>
    ResolveMaterialPipeline(const std::shared_ptr<const ShaderProgramArtifact> &artifact, const RenderState &state,
                            const MaterialPassPipelineDescriptor &pass, bool visibleInstances);
    void AddDraw(const DrawCall &source, bool sky, bool cameraVisible, bool gpuVisibility, uint64_t shadowMask);
    void PrepareDirectInstance(Draw &draw);
    void PrepareVisibilityInputs(ViewResources &resources);
    [[nodiscard]] bool PrepareVisibility(const RenderViewData &camera);
    [[nodiscard]] bool PrepareDrawPasses(const RhiRenderGraph &graph);
    [[nodiscard]] bool PrepareDrawPass(const GraphCommandDesc &command, MaterialPassPipelineDescriptor descriptor);
    void PrepareLighting(const RenderViewData &cameraView, RhiRenderGraph &graph,
                         std::initializer_list<lighting::ViewLighting::ReceiverList> receivers);
    void PrepareFullscreenView();

    struct DrawBindState
    {
        rhi::GraphicsPipelineHandle pipeline{};
        const SceneMaterialPass *pass = nullptr;
        uint32_t slot = UINT32_MAX;
        rhi::BufferHandle vertexBuffer{};
        uint64_t vertexBytes = 0;
        rhi::BufferHandle indexBuffer{};
        rhi::IndexFormat indexFormat = rhi::IndexFormat::Uint32;
    };

    [[nodiscard]] bool BindResources(const Draw &draw, uint32_t shadowView, bool visibleInstances,
                                     const rhi::TextureResource *sunShadowMask, const ShaderResourceLayout &resource,
                                     rhi::BindGroupDesc &group);
    void RecordDraw(const rhi::GraphicsCommandEncoder &commands, const OrderedDraw &selected,
                    ShaderCompileTarget target, const rhi::TextureResource *sunShadowMask, DrawBindState &bindState,
                    uint32_t shadowView = UINT32_MAX, uint32_t instanceCount = 1);
};

[[nodiscard]] std::string FormatMaterialSamplerKey(const MaterialTextureSampler &sampler);

} // namespace infernux
