#pragma once

#include "RhiSceneRenderer.h"

#include "RenderInstanceHistory.h"
#include "RenderPoseBuffer.h"
#include "RhiRenderGraph.h"
#include "SceneDrawRouting.h"
#include "SceneMaterialPass.h"
#include "SceneMeshVisibility.h"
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
            seed ^= std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.models)) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
            seed ^= std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.previousModels)) + 0x9e3779b9u + (seed << 6) +
                    (seed >> 2);
            seed ^= std::hash<uint64_t>{}(SceneMeshBufferKey(key.pose.bounds)) + 0x9e3779b9u + (seed << 6) + (seed >> 2);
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
            std::shared_ptr<const ShaderProgramArtifact> artifact;
            RenderState state;
            MaterialPassPipelineDescriptor pass;
            std::unique_ptr<SceneMaterialPass> pipeline;
            std::array<uint64_t, 8> preparedFrame{};
            std::array<const rhi::TextureResource *, 8> preparedMask{};
            std::array<bool, 8> preparedReady{};
        };

        std::unordered_map<const GraphCommandDesc *, std::array<Program, 2>> programs;
    };

    struct ViewResources
    {
        Buffer camera;
        Buffer globals;
        Buffer lighting;
        Buffer canonicalLights;
        Buffer models;
        Buffer skins;
        Buffer bones;
        Buffer instances;
        lighting::ViewLighting viewLighting;
        std::optional<RenderEnvironmentPanorama> environmentSource;
        Texture environmentPanorama;
        bool environmentPending = false;
        uint64_t canonicalGeneration = 0;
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
        bool sky = false;
        bool gpuVisibility = false;
        bool visibilityHead = false;
    };

    struct OrderedDraw
    {
        size_t index = 0;
        float depth = 0.0f;
        SceneDrawMaterialBinding binding;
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
    Texture depth;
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
    std::shared_ptr<const lighting::ForwardPlusGridPipeline> gridProgram;
    std::shared_ptr<const SceneMeshVisibilityProgram> visibilityProgram;
    Buffer dummy;
    std::vector<glm::mat4> modelValues;
    std::vector<glm::mat4> boneValues;
    std::vector<GPUSkinInstanceData> skinValues;
    std::vector<GPUInstanceAuxData> instanceValues;
    std::vector<SceneMeshInstanceSeed> instanceSeeds;
    std::unordered_map<std::string, RayTextureCacheEntry> rayTextureViews;
    std::unordered_map<const std::vector<Vertex> *, Geometry> geometry;
    std::unordered_map<RenderDrawIdentity, Geometry, RenderDrawIdentityHash> ownedGeometry;
    std::unordered_map<uint64_t, ViewResources> views;
    ViewResources *current = nullptr;
    glm::mat4 preparedProjection{1.0f};
    glm::mat4 preparedViewProjection{1.0f};
    glm::vec2 preparedJitter{0.0f};
    std::vector<Draw> draws;
    std::vector<OrderedDraw> orderedDraws;
    SceneMeshVisibilityPlan visibilityPlan;

    ~Impl();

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
    void AddDraw(const DrawCall &source, bool sky = false, bool cameraVisible = true, bool gpuVisibility = false);
    void PrepareDirectInstance(Draw &draw);
    void PrepareVisibility(const RenderViewData &camera);
    void PrepareLighting(const RenderViewData &cameraView, RhiRenderGraph &graph,
                         std::initializer_list<lighting::ViewLighting::ReceiverList> receivers);
    void PrepareFullscreenView();

    [[nodiscard]] bool BindResources(const Draw &draw, uint32_t shadowView, bool visibleInstances,
                                     const rhi::TextureResource *sunShadowMask, const ShaderResourceLayout &resource,
                                     rhi::BindGroupDesc &group);
    void RecordDraw(const rhi::GraphicsCommandEncoder &commands, const Draw &draw, const GraphCommandDesc &command,
                    const SceneDrawMaterialBinding &binding, MaterialPassPipelineDescriptor descriptor,
                    const rhi::TextureResource *sunShadowMask, uint32_t shadowView = UINT32_MAX,
                    bool visibleInstances = false, uint32_t instanceCount = 1);
};

[[nodiscard]] std::string FormatMaterialSamplerKey(const MaterialTextureSampler &sampler);

} // namespace infernux
