#pragma once

#include "CompletedUISnapshot.h"
#include "RhiUIMaterialCache.h"
#include <function/renderer/rhi/RhiTexture.h>
#include <function/renderer/rhi/RhiUpload.h>
#include <glm/mat4x4.hpp>
#include <glm/vec4.hpp>
#include <imgui.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infernux
{

namespace textlayout
{
class TextGeometry;
}
struct TextureCpuData;
struct MaterialTextureSampler;
class RhiSceneRenderer;
class RhiRenderGraph;
struct RenderViewPlan;

/// Backend-neutral RHI Screen & World UI consumer shared across RHI Player hosts.
/// Records runtime UI commands into immutable snapshots and renders them via
/// `rhi::GraphicsCommandEncoder` and `RhiUIMaterialCache`.
class RhiScreenUIRenderer final
{
  public:
    using TextureUploader =
        std::function<std::shared_ptr<rhi::TextureResource>(const rhi::TextureUploadRequest &request)>;

    RhiScreenUIRenderer();
    ~RhiScreenUIRenderer();

    RhiScreenUIRenderer(const RhiScreenUIRenderer &) = delete;
    RhiScreenUIRenderer &operator=(const RhiScreenUIRenderer &) = delete;

    void Initialize(rhi::Device &device, RhiUIMaterialCache::TextureResolver textures,
                    TextureUploader uploader = {});
    void Initialize(rhi::Device &device, RhiSceneRenderer &scene);

    bool SetDefaultFont(const std::string &path, const std::string &cjkPath);
    void StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height);
    void BeginFrame(uint32_t width, uint32_t height);
    void PruneUnusedMaterials();

    void PushClipRect(int list, float minX, float minY, float maxX, float maxY);
    void PopClipRect(int list);
    void SetMaterialBinding(int list, const std::string &guid, uint64_t generation, const std::string &pipelineKey,
                            const std::array<float, 4> &baseColor, bool alphaClipEnabled, float alphaClipThreshold);
    void BeginWorldElement(const std::array<float, 16> &localToWorld, float pivotX, float pivotY, uint32_t layer,
                           bool alwaysOnTop, bool billboard, bool constantScreenSize, uint64_t ignoredOccluderId);
    void EndWorldElement();

    void AddFilledRect(int list, float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                       float rounding, float rotation, bool mirrorH, bool mirrorV);
    void AddImage(int list, uint64_t textureId, float minX, float minY, float maxX, float maxY, float uv0X, float uv0Y,
                  float uv1X, float uv1Y, float r, float g, float b, float a, float rotation, bool mirrorH,
                  bool mirrorV, float rounding);
    void AddFilledImage(int list, uint64_t textureId, float minX, float minY, float maxX, float maxY, float uv0X,
                        float uv0Y, float uv1X, float uv1Y, float r, float g, float b, float a, float fillAmount,
                        int fillMethod, int fillOrigin, bool fillClockwise, float rotation, bool mirrorH, bool mirrorV);
    void AddText(int list, float minX, float minY, float maxX, float maxY, const std::string &text, float r, float g,
                 float b, float a, float alignX, float alignY, float fontSize, float wrapWidth, float rotation,
                 bool mirrorH, bool mirrorV, const std::string &fontPath, float lineHeight, float letterSpacing,
                 bool clip, const std::vector<std::string> &fallbackFontPaths = {});
    void AddTextGeometry(int list, float minX, float minY, float maxX, float maxY, textlayout::TextGeometry &geometry,
                         float r, float g, float b, float a, float alignX, float alignY, float scale, float rotation,
                         bool mirrorH, bool mirrorV, bool clip, float opacity = 1.0f);
    [[nodiscard]] std::pair<float, float> MeasureText(const std::string &text, float fontSize, float wrapWidth,
                                                      const std::string &fontPath, float lineHeight,
                                                      float letterSpacing,
                                                      const std::vector<std::string> &fallbackFontPaths = {});

    [[nodiscard]] uint64_t UploadTexture(const TextureCpuData &texture, uint64_t replaceTextureId = 0,
                                         const std::string &filterMode = "bilinear",
                                         const std::string &wrapMode = "clamp", int anisoLevel = 1);
    void ReleaseTexture(uint64_t textureId);

    struct CommandLists;
    using Commands = std::shared_ptr<const CommandLists>;
    [[nodiscard]] uint64_t TextureRevision() const noexcept
    {
        return m_textureRevision;
    }
    [[nodiscard]] Commands RecordCommands();
    [[nodiscard]] CompletedUIFrame CaptureCommands(std::shared_ptr<const RenderWorldFrame> world, Commands commands);
    [[nodiscard]] CompletedUIFrame CaptureCommands(std::shared_ptr<const RenderWorldFrame> world);

    [[nodiscard]] bool PrepareViewPipelines(const RenderViewPlan &plan, const RhiRenderGraph &graph);
    [[nodiscard]] bool PrepareScreenPipelines(const CompletedUIFrame &ui, int list,
                                              const MaterialPassPipelineDescriptor &target);

    bool Render(const CompletedUIFrame &ui, const rhi::GraphicsCommandEncoder &commands, int list, uint32_t width,
                uint32_t height, const MaterialPassPipelineDescriptor &target);
    bool RenderWorld(const CompletedUIFrame &ui, const rhi::GraphicsCommandEncoder &commands,
                     const RenderViewData &camera, uint32_t width, uint32_t height,
                     const MaterialPassPipelineDescriptor &target, uint32_t layerMask = 0xffffffffu);

  private:
    using MaterialBinding = UIShaderMaterialBinding;
    struct Geometry;
    struct Snapshot;

    [[nodiscard]] bool PrepareWorldPipelines(const CompletedUIFrame &ui, uint32_t cullingMask,
                                             const MaterialPassPipelineDescriptor &target);

    struct BindingBoundary
    {
        int commandStart = 0;
        MaterialBinding binding;
    };

    struct HDRColorRange
    {
        int vertexStart = 0;
        int vertexEnd = 0;
        float scale = 1.0f;
    };

    struct WorldElementSpan
    {
        int vertexStart = 0;
        int vertexEnd = 0;
        int commandStart = 0;
        int commandEnd = 0;
        glm::mat4 localToWorld{1.0f};
        std::vector<float> vertexDepths;
        float pivotX = 0.0f;
        float pivotY = 0.0f;
        uint32_t layer = 0;
        bool alwaysOnTop = false;
        bool billboard = false;
        bool constantScreenSize = false;
        uint64_t ignoredOccluderId = 0;
    };

    using GPUVertex = UIQuadVertex;
    using WorldVertex = UIWorldVertex;
    using WorldConstants = WorldUIPushConstants;
    using ScreenConstants = ScreenUIPushConstants;

    struct GPUTexture
    {
        std::shared_ptr<const rhi::TextureGpuView> resource;
        RhiUIMaterialCache::Group group;
        std::string filterMode = "bilinear";
        std::string wrapMode = "clamp";
        int anisoLevel = 1;
        uint32_t mipLevels = 1;
        bool srgb = false;
    };

    ImDrawList *DrawList(int list) const;
    void RecordHdrRange(int list, int firstVertex, int endVertex, float scale);
    [[nodiscard]] std::string ResolveMaterialSampler(const MaterialBinding &binding, uint64_t textureId);
    bool RefreshFontAtlas();
    bool UploadFontAtlas();
    [[nodiscard]] rhi::BufferHandle PrepareConstants(int list, uint64_t required);
    [[nodiscard]] std::shared_ptr<const Geometry> CaptureGeometry(int list, const ImDrawList &source);
    [[nodiscard]] std::shared_ptr<const Geometry> PublishGeometry(int list, const void *vertices, size_t vertexBytes,
                                                                  const ImDrawIdx *indices, size_t indexBytes);
    [[nodiscard]] bool IsWebBackend() const noexcept;

    rhi::Device *m_device = nullptr;
    TextureUploader m_uploader;
    std::unique_ptr<RhiUIMaterialCache> m_materials;
    std::array<std::vector<std::weak_ptr<const Geometry>>, 3> m_publishedGeometry;
    RhiUIMaterialCache::Group m_fontGroup;
    std::shared_ptr<const rhi::TextureGpuView> m_fontTexture;
    uint64_t m_textureRevision = 0;
    std::array<std::unique_ptr<rhi::BufferResource>, 3> m_drawConstants;
    std::unordered_map<uint64_t, GPUTexture> m_textures;
    std::unordered_map<std::string, std::shared_ptr<const rhi::TextureGpuView>> m_materialSamplers;
    uint64_t m_nextTextureId = 2;
    ImGuiContext *m_context = nullptr;
    ImDrawList *m_camera = nullptr;
    ImDrawList *m_overlay = nullptr;
    ImDrawList *m_world = nullptr;
    std::array<std::vector<BindingBoundary>, 3> m_bindingBoundaries;
    std::array<std::vector<HDRColorRange>, 3> m_hdrRanges;
    std::array<MaterialBinding, 3> m_currentBindings;
    std::vector<WorldElementSpan> m_worldElements;
    WorldElementSpan m_pendingWorldElement;
    bool m_worldElementOpen = false;
    bool m_ownsContext = false;
    bool m_materialUsageDirty = false;
    std::unordered_set<std::string> m_activeMaterials;
    bool m_reportedFirstDraw = false;
    bool m_fontAtlasDirty = false;
    bool m_reportedFirstWorldDraw = false;
    bool m_reportedWorldCommandState = false;
};

} // namespace infernux
