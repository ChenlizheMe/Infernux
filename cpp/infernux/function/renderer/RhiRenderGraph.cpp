#include "RhiRenderGraph.h"
#include "RhiRenderGraphCompute.h"

#include "MaterialPassPipeline.h"
#include "RenderGraphFullscreen.h"
#include "RenderGraphRegionCopy.h"
#include "RenderGraphSampleResolve.h"
#include "RenderGraphSchedule.h"
#include "RenderGraphTemporalHistory.h"
#include "RenderGraphTransfer.h"
#include "RenderGraphWork.h"
#include "SceneDepthResolver.h"
#include "SceneDrawRouting.h"
#include "SceneMeshVisibilityGraph.h"
#include "lighting/ForwardPlusGraph.h"
#include "particle/ParticleViewGraph.h"
#include "raytracing/RayHistoryWorldState.h"
#include "raytracing/RayWorldGeometry.h"
#include "raytracing/RayWorldMaterials.h"
#include "rhi/CameraViewportTarget.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiBuffer.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"
#include "rhi/RhiRenderTexture.h"
#include "shader/BuiltinSceneProgram.h"
#include "shader/ShaderViewBindings.h"

#include <function/scene/Light.h>
#include <function/scene/LightingData.h>

#include <algorithm>
#include <chrono>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace infernux
{

struct RhiRenderGraph::Impl
{
    using FrameBuffers = std::array<rhi::BufferBinding, static_cast<size_t>(GraphFrameBuffer::Count)>;
    using LightGridBindings = std::array<rhi::BufferBinding, lighting::ForwardPlusGraphBuffers.size()>;

    struct ViewRecording
    {
        const FullscreenViewResources &view;
        const FrameBuffers &buffers;
        const RecordRaster &raster;
        const raytracing::RayWorldMaterialPublication *worldRayMaterials;
        const lighting::ForwardPlusGraphWork *forwardPlus;
        const SceneMeshVisibilityFrame *meshVisibility;
        const particle::ParticleViewFrame *particles;
    };

    struct ViewPassBinding
    {
        const rhi::CommandEncoder &encoder;
        const GraphPassRecording &pass;
        ViewRecording &view;
        GraphFrameTransitions &layouts;
        const std::vector<uint32_t> &accessBindings;

        [[nodiscard]] void *Adapter() const noexcept
        {
            return &view;
        }
        [[nodiscard]] bool HasDraws() const noexcept
        {
            return true;
        }
        [[nodiscard]] rhi::TransferCommandEncoder Transfer() const noexcept
        {
            return {};
        }
        [[nodiscard]] rhi::ComputePassContext::DispatchObserver DispatchObserver() const
        {
            return {};
        }
        void BeginBody(bool) const noexcept
        {
        }
        void EndBody(bool) const noexcept
        {
        }

        void BeginReplay(const GraphPassReplay &replay)
        {
            if (!replay.raster && !replay.recordCommands && !pass.publication)
                return;
            if (pass.accesses)
                layouts.Require(*pass.accesses, accessBindings);
            layouts.Flush(encoder);
        }
    };

    struct ViewGraphRecording
    {
        const rhi::CommandEncoder &encoder;
        ViewRecording &view;
        GraphFrameTransitions &layouts;
        const std::vector<uint32_t> &accessBindings;

        [[nodiscard]] const rhi::CommandEncoder &Encoder() const noexcept
        {
            return encoder;
        }
        // The borrowed-queue binding resolves the compiled accesses against
        // the current frame's physical resources at BeginReplay.
        [[nodiscard]] ResolveGraphQueueBinding ResourceResolver() const noexcept
        {
            return {};
        }
        [[nodiscard]] ViewPassBinding BindPass(const GraphPassRecording &prepared) const
        {
            return {encoder, prepared, view, layouts, accessBindings};
        }
    };

    enum class AccessSource : uint8_t
    {
        Texture,
        ResolvedTexture,
        CameraAttachment,
        ViewportAttachment,
        Buffer,
        MaterialTarget,
        LightGrid,
        Visibility,
        VisibilityDraw,
        ParticleStage,
        ParticleDraw,
        ParticleVertex,
    };

    struct AccessBinding
    {
        AccessSource source;
        uint32_t index;
        uint32_t element;
    };

    struct ViewportRasterCopy
    {
        GraphResourceHandle source;
        GraphResourceHandle destination;
        rhi::TextureAspect aspect;
        GraphViewportCopyDirection direction;
        rhi::SampleCount samples;
    };

    struct FullscreenDeclaration
    {
        std::shared_ptr<const FullscreenProgram> program;
        GraphFullscreenBindings bindings;
    };

    using FullscreenDeclarations = std::vector<std::vector<FullscreenDeclaration>>;

    struct Fullscreen
    {
        std::shared_ptr<FullscreenPipeline> pipeline;
        FullscreenParameters parameters;
        std::vector<FullscreenResourceInput> inputs;
        struct FrameBufferInput
        {
            uint32_t index;
            uint32_t bufferIndex;
            FullscreenBufferLayout layout;
        };
        std::vector<FrameBufferInput> frameBufferInputs;
        struct NonFrameBufferInput
        {
            uint32_t index;
            uint32_t bufferIndex;
            FullscreenBufferLayout layout;
        };
        std::vector<NonFrameBufferInput> nonFrameBufferInputs;
        struct SampledTextureInput
        {
            uint32_t index;
            uint32_t textureIndex;
            bool resolved;
        };
        std::vector<SampledTextureInput> sampledTextureInputs;
        struct WorldRayPageInput
        {
            uint32_t index;
            uint32_t textureIndex;
            raytracing::RayTexturePageClass page;
        };
        std::vector<WorldRayPageInput> worldRayPageInputs;
        struct HistoryInput
        {
            uint32_t index;
            uint32_t textureIndex;
        };
        std::vector<HistoryInput> historyInputs;
        std::vector<std::string> parameterNames;
        std::string parameterBlock;
        uint64_t parameterRevision = 0;
        bool parametersUploaded = false;
    };

    struct Pass
    {
        GraphRasterPassPlan raster;
        uint32_t rasterPass = UINT32_MAX;
        MaterialPassPipelineDescriptor material;
        std::optional<GraphTransferPlan> rasterCopy;
        std::vector<Fullscreen> fullscreen;
        Texture particleDepth;
    };

    struct Step
    {
        // Internal view work has no authored pass or authored dispatch.
        uint32_t pass;
        uint32_t dispatch = UINT32_MAX;
        uint32_t resolveTexture = UINT32_MAX;
    };

    rhi::Device &device;
    rhi::ComputeHost *computeHost;
    FullscreenRenderer fullscreen;
    bool pipelinesReady = true;
    RenderGraphRegionCopier regionCopier;
    std::shared_ptr<const RenderGraphDescription> graph;
    std::shared_ptr<const particle::ParticleViewGraphEmitters> particleEmitters;
    std::vector<MaterialTextureRead> materialReads;
    std::unordered_map<std::string, Texture> textures;
    std::unordered_map<std::string, Texture> resolved;
    ViewAttachments viewAttachments;
    std::unordered_map<std::string, GraphTemporalHistory> &histories;
    raytracing::RayHistoryWorldState rayHistoryWorld;
    std::shared_ptr<RenderGraphWorkStorage> workStorage;
    GraphWorkSchedule liveWork;
    GraphWorkReadCache<std::shared_ptr<RenderGraphWorkStorage>> workReads;
    std::array<std::shared_ptr<const rhi::BufferResource>, 2> workGeometry;
    std::shared_ptr<const raytracing::RayWorldMaterialPublication> workMaterials;
    RenderGraphResults results;
    uint64_t historyEpoch = 0;
    uint32_t acceptedSampleIndex = 0;
    bool historyReset = true;
    std::vector<uint32_t> eventPasses;
    std::vector<uint32_t> liveBufferInputs;
    GraphBufferContents bufferContents;
    std::unordered_set<std::string> bufferWrites;
    std::unordered_map<std::string, uint32_t> transientBufferOwners;
    std::vector<Pass> passes;
    std::vector<uint32_t> order;
    RhiRenderGraphProgram &program;
    std::vector<AccessBinding> accessBindings;
    std::unordered_map<uint32_t, AccessBinding> declaredBindings;
    std::vector<ViewportRasterCopy> viewportRasterCopies;
    SceneDepthResolveCache &depthPrograms;
    bool requiresDepthResolve = false;
    SceneDepthResolver depthResolver;
    rhi::RenderViewContext view;
    std::optional<GraphPassDesc> cameraClear;
    rhi::CameraViewportTarget viewport;
    std::shared_ptr<const rhi::RenderTextureGeneration> cameraTarget;
    glm::vec4 cameraRect{0, 0, 1, 1};
    bool sampleParticleDepth = false;
    size_t cameraClearIndex = SIZE_MAX;
    std::unordered_map<std::string, uint32_t> historyAttachmentBindings;
    uint32_t width = 0, height = 0, samples = 0;

    Impl(rhi::Device &rhi, std::shared_ptr<FullscreenRendererHost> host, rhi::ComputeHost *compute,
         std::shared_ptr<FullscreenPipelineCache> pipelines, SceneDepthResolveCache &depthCache,
         RhiRenderGraphProgram &compiled, GraphTemporalHistories &temporal)
        : device(rhi), computeHost(compute), histories(temporal.Entries()), regionCopier(rhi), program(compiled),
          depthPrograms(depthCache)
    {
        fullscreen.Initialize(std::move(host), std::move(pipelines));
    }

    rhi::TextureDesc DescribeGraphTexture(const GraphTextureDesc &source, const rhi::RenderViewContext &viewContext,
                                          bool storage) const
    {
        rhi::TextureDesc description;
        const auto extent = source.ResolveExtent(width, height);
        description.width = extent.first;
        description.height = extent.second;
        description.format = source.EffectiveFormat(viewContext);
        description.samples = static_cast<rhi::SampleCount>(source.EffectiveSamples(samples));
        description.usage =
            rhi::TextureUsageFlags::Sampled | (source.IsDepth() ? rhi::TextureUsageFlags::DepthStencilAttachment
                                                                : rhi::TextureUsageFlags::ColorAttachment);
        if (storage)
            description.usage = description.usage | rhi::TextureUsageFlags::Storage;
        if (description.samples == rhi::SampleCount::One) {
            description.usage = description.usage | rhi::TextureUsageFlags::TransferSource |
                                rhi::TextureUsageFlags::TransferDestination;
        }
        return description;
    }

    Texture Allocate(const std::string &name, const rhi::TextureDesc &description)
    {
        const bool depth = rhi::IsDepthFormat(description.format);
        const bool storage = rhi::HasTextureUsage(description.usage, rhi::TextureUsageFlags::Storage);
        auto imageView =
            rhi::WholeTexture2DView(description, depth ? rhi::TextureAspect::Depth : rhi::TextureAspect::Color);
        const auto allocation = rhi::CreateTextureWithView(
            device, description, imageView, [&](const rhi::TextureDesc &desc) { return device.CreateTexture(desc); });
        if (!allocation.texture.IsValid())
            throw std::runtime_error("Graph texture allocation failed: " + name);
        rhi::SamplerDesc sampler;
        sampler.addressU = sampler.addressV = sampler.addressW = rhi::AddressMode::ClampToEdge;
        sampler.minFilter = sampler.magFilter = sampler.mipFilter =
            storage || depth || rhi::IsIntegerFormat(description.format) ? rhi::FilterMode::Nearest
                                                                         : rhi::FilterMode::Linear;
        return std::make_shared<rhi::TextureResource>(
            device, allocation.texture, allocation.view, device.CreateSampler(sampler),
            rhi::GetPixelFormatLayout(description.format).RowBytes(description.width) * description.height *
                static_cast<uint32_t>(description.samples),
            description.format, imageView);
    }

    Texture Allocate(const GraphTextureDesc &source, const rhi::RenderViewContext &viewContext, bool storage = false)
    {
        return Allocate(source.name, DescribeGraphTexture(source, viewContext, storage));
    }

    Texture SampledTexture(const std::string &name, bool rawSamples, const rhi::RenderViewContext &viewContext)
    {
        const auto &source = TextureDescription(name);
        if (!source.NeedsSampleResolve(samples, rawSamples, source.EffectiveFormat(viewContext)))
            return textures.at(name);
        return ResolveSampledTexture(source, viewContext);
    }

    Texture ResolveSampledTexture(const GraphTextureDesc &source, const rhi::RenderViewContext &viewContext)
    {
        auto &texture = resolved[source.name];
        if (!texture) {
            auto single = source;
            single.samples = 1;
            if (source.IsDepth()) {
                single.role = GraphTextureRole::Transient;
                single.format = rhi::PixelFormat::R32SFloat;
            }
            texture = source.IsViewColor() && cameraTarget ? cameraTarget->color
                                                           : Allocate(single, viewContext, source.IsDepth());
        }
        return texture;
    }

    const GraphTextureDesc &TextureDescription(const std::string &name) const
    {
        return *std::find_if(graph->textures.begin(), graph->textures.end(),
                             [&](const auto &item) { return item.name == name; });
    }

    uint32_t TextureIndex(const std::string &name) const
    {
        const auto found = std::find_if(graph->textures.begin(), graph->textures.end(),
                                        [&](const auto &item) { return item.name == name; });
        return static_cast<uint32_t>(std::distance(graph->textures.begin(), found));
    }

    uint32_t BufferIndex(const std::string &name) const
    {
        const auto found = std::find_if(graph->buffers.begin(), graph->buffers.end(),
                                        [&](const auto &item) { return item.name == name; });
        return static_cast<uint32_t>(std::distance(graph->buffers.begin(), found));
    }

    static bool IsHistory(const GraphTextureDesc &texture) noexcept
    {
        return texture.role == GraphTextureRole::TemporalRead || texture.role == GraphTextureRole::TemporalWrite;
    }

    Texture ViewAttachment(AccessSource source, GraphTextureAttachment attachment) const
    {
        const auto &generation = source == AccessSource::CameraAttachment ? cameraTarget : viewport.Output();
        if (!generation)
            return {};
        const auto *image = ResolveGraphTextureAttachment(*generation, attachment);
        return image ? Texture(generation, image) : Texture{};
    }

    GraphResourceHandle ImportTextureStorage(const rhi::TextureResource &image, const char *name)
    {
        const auto handle = program.ImportTexture(GraphStorageIdentity(image.GetTexture()));
        auto &resource = program.DeclareResource(handle.id);
        if (resource.name.empty()) {
            resource.name = name;
            resource.device = image.GetTexture().Device();
            resource.imported = true;
            (void)device.GetTextureDesc(image.GetTexture(), resource.texture);
            const auto format = image.GetFormat();
            if (rhi::IsDepthFormat(format)) {
                resource.type = GraphResourceType::DepthStencil;
                resource.aspect =
                    rhi::IsStencilFormat(format) ? rhi::TextureAspect::DepthStencil : rhi::TextureAspect::Depth;
            } else if (resource.texture.dimension == rhi::TextureDimension::Texture3D) {
                resource.type = GraphResourceType::Texture3D;
            }
        }
        return handle;
    }

    GraphResourceHandle ImportBufferStorage(const std::string &name, rhi::BufferHandle buffer, uint64_t bytes,
                                            bool local = false)
    {
        const auto handle = program.ImportBuffer(GraphStorageIdentity(buffer));
        auto &resource = program.DeclareResource(handle.id);
        if (resource.name.empty()) {
            resource.name = name;
            resource.type = GraphResourceType::Buffer;
            resource.device = buffer.Device();
            resource.imported = true;
            resource.graphLocalBuffer = local;
            resource.buffer.byteSize = bytes;
        }
        return handle;
    }

    GraphResourceHandle ImportViewAttachment(AccessSource source, GraphTextureAttachment attachment)
    {
        const auto image = ViewAttachment(source, attachment);
        if (!image)
            return {};
        const auto handle = ImportTextureStorage(
            *image, source == AccessSource::CameraAttachment ? "CameraViewport" : "CameraViewportOutput");
        declaredBindings.try_emplace(handle.id, AccessBinding{source, static_cast<uint32_t>(attachment), 0});
        return handle;
    }

    Texture ViewportCopyImage(GraphResourceHandle handle) const
    {
        const auto &binding = declaredBindings.at(handle.id);
        if (binding.source == AccessSource::CameraAttachment || binding.source == AccessSource::ViewportAttachment)
            return ViewAttachment(binding.source, static_cast<GraphTextureAttachment>(binding.index));
        if (binding.source == AccessSource::MaterialTarget)
            return materialReads[binding.index].generation->color;
        const auto &images = binding.source == AccessSource::ResolvedTexture ? resolved : textures;
        return images.at(graph->textures[binding.index].name);
    }

    GraphResourceHandle DeclareViewportCopy(uint32_t pass, GraphResourceHandle source, GraphResourceHandle destination,
                                            rhi::TextureAspect aspect, GraphViewportCopyDirection direction)
    {
        auto transfer =
            PrepareGraphViewportTransfer(viewport, aspect, direction, program.Resource(destination.id).texture);
        const bool native = RenderGraphRegionCopier::CanTransferRegion(program.Resource(source.id).texture.format,
                                                                       program.Resource(destination.id).texture.format,
                                                                       transfer.textureSamples);
        const auto output =
            DeclareGraphTransfer(program, pass, transfer, source, destination,
                                 native ? GraphTransferEncoding::Copy : GraphTransferEncoding::RasterRegion);
        program.Declarations()[pass].sideEffect = true;
        auto &commands = program.PassWork(pass).commands;
        if (native) {
            commands = MakeGraphTransferCommands(
                std::move(transfer), source, output,
                [this](GraphResourceHandle image, bool) -> GraphTransferResource {
                    return ViewportCopyImage(image)->GetTexture();
                },
                [this, aspect, direction] { return GraphViewportCopyRegion(viewport, aspect, direction); });
        } else {
            const auto index = viewportRasterCopies.size();
            viewportRasterCopies.push_back({source, output, aspect, direction, transfer.textureSamples});
            commands = GraphPassWork::Commands([this, index](const rhi::CommandEncoder &encoder) {
                const auto &copy = viewportRasterCopies[index];
                regionCopier.CopyRegion(encoder, ViewportCopyImage(copy.source), ViewportCopyImage(copy.destination),
                                        GraphViewportCopyRegion(viewport, copy.aspect, copy.direction), copy.samples);
            });
        }
        return output;
    }

    static rhi::TextureLayout PersistentAttachmentHandoffLayout(const rhi::TextureResource &attachment,
                                                                rhi::SampleCount samples, bool sampledDepth) noexcept
    {
        return rhi::RenderTextureHandoffLayout(attachment.GetFormat(), samples, sampledDepth);
    }

    void RecordHistoryBindings(const rhi::CommandEncoder &encoder, GraphFrameTransitions &layouts)
    {
        if (histories.empty())
            return;
        const auto rebind = [&](const std::string &name, const Texture &image) {
            textures.at(name) = image;
            if (const auto entry = historyAttachmentBindings.find(name); entry != historyAttachmentBindings.end())
                program.RebindRasterAttachment(entry->second, image->GetView());
        };
        for (const auto &[key, history] : histories) {
            auto read = history.Read();
            rebind(history.readName, read->color);
            rebind(history.writeName, history.Write()->color);
            layouts.Seed(history.Write()->color, rhi::TextureLayout::Undefined);
            if (history.valid) {
                layouts.Seed(read->color, rhi::TextureLayout::ShaderReadOnly);
                continue;
            }
            layouts.Seed(read->color, rhi::TextureLayout::Undefined);
            layouts.Require(read->color, rhi::TextureLayout::ColorAttachment);
            layouts.Flush(encoder);
            history.RecordClear(encoder, *read);
            layouts.Require(read->color, rhi::TextureLayout::ShaderReadOnly);
            layouts.Flush(encoder);
        }
    }

    const rhi::RasterPassDescription &RasterAttachments(const Pass &pass) const
    {
        auto *compiled = program.FindRasterPass(pass.rasterPass);
        return compiled ? compiled->description : pass.raster.attachments;
    }

    rhi::BufferHandle GetBuffer(const std::string &name) const
    {
        const auto owner = workStorage->buffers.find(name);
        if (owner != workStorage->buffers.end())
            return owner->second->GetBuffer();
        return program.FindTransientBuffer(transientBufferOwners.at(name))->GetBuffer();
    }

    std::shared_ptr<RenderGraphWorkStorage> PrepareWorkBuffers(const RenderGraphDescription &description) const
    {
        if (description.workBindings.empty() && std::all_of(description.buffers.begin(), description.buffers.end(),
                                                            [](const auto &buffer) { return buffer.HasFrameBuffer(); }))
            return {};
        if (!computeHost)
            throw std::logic_error("A graph with buffers requires the renderer's compute host");
        const RenderGraphWorkStorage empty;
        auto next = PrepareRenderGraphWork(*computeHost, description, workStorage ? *workStorage : empty);
        if (!next)
            throw std::runtime_error("Could not allocate graph work storage");
        return std::make_shared<RenderGraphWorkStorage>(std::move(*next));
    }

    void PublishWorkBuffers(std::shared_ptr<RenderGraphWorkStorage> work)
    {
        workReads = {};
        workGeometry = {};
        workMaterials.reset();
        if (workStorage == work)
            return;
        workStorage = std::move(work);
        if (workStorage) {
            workStorage->Publish();
            bufferWrites = FindGraphBufferWrites(*graph);
        } else {
            bufferWrites.clear();
        }
    }

    bool StageWorkBufferRebind(const std::shared_ptr<RenderGraphWorkStorage> &next,
                               std::optional<GraphResourceImports> &staged) const
    {
        if (workStorage == next)
            return true;
        if (!workStorage || !next || workStorage->buffers.size() != next->buffers.size())
            return false;

        const auto &imports = program.BufferImports();
        std::vector<GraphResourceImports::Rebind> replacements;
        for (const auto &[name, current] : workStorage->buffers) {
            const auto destination = next->buffers.find(name);
            if (destination == next->buffers.end())
                return false;
            const auto currentAllocation = current->GetAllocation();
            const auto nextAllocation = destination->second->GetAllocation();
            const auto before = currentAllocation->GetBuffer();
            const auto after = nextAllocation->GetBuffer();
            if (before == after)
                continue;
            if (!SameGraphBufferImportLayout(currentAllocation->GetStorageDesc(), nextAllocation->GetStorageDesc()))
                return false;
            const auto storage = GraphStorageIdentity(before);
            replacements.push_back({imports.Find(storage), storage, GraphStorageIdentity(after)});
        }
        return replacements.empty() || imports.PrepareRebind(std::move(replacements), staged.emplace());
    }

    bool IsTransientBuffer(const GraphBufferDesc &buffer) const
    {
        return !buffer.HasFrameBuffer() && !workStorage->buffers.count(buffer.name);
    }

    const GraphPassDesc &EffectivePass(size_t index) const
    {
        const auto &pass = graph->passes[index];
        return cameraClear && cameraClear->name == pass.name ? *cameraClear : pass;
    }

    bool UsesParticleDepth(const GraphPassDesc &source, const GraphRasterPassPlan &layout) const noexcept
    {
        const auto *draw = source.PrimaryCommand();
        return sampleParticleDepth && layout.attachments.depth.readOnly && draw &&
               draw->type == GraphCommandType::DrawRenderers &&
               (draw->shaderTarget == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(draw->shaderTarget));
    }

    void CompileSchedule(RhiRenderGraph &owner, const GraphTextureDesc *shadowAtlas,
                         const GraphResourceHandoffs &handoffs, FullscreenDeclarations &fullscreenDeclarations)
    {
        program.ResetDeclarations();
        declaredBindings.clear();
        accessBindings.clear();
        viewportRasterCopies.clear();
        auto &versions = program.ResourceVersions();
        std::unordered_map<std::string, uint32_t> resources;
        const auto newResource = [&]() { return versions.Add().id; };
        const auto frameBinding = [&](AccessSource source, uint32_t index, uint32_t element = 0) {
            const auto handle = versions.Add();
            auto &resource = program.DeclareResource(handle.id);
            const bool texture = source == AccessSource::ResolvedTexture;
            resource.type = texture ? GraphResourceType::Texture2D : GraphResourceType::Buffer;
            resource.device = device.GetDeviceId();
            resource.imported = !texture;
            declaredBindings.emplace(handle.id, AccessBinding{source, index, element});
            return handle;
        };
        std::unordered_map<std::string_view, uint32_t> inputs;
        for (uint32_t index = 0; index < graph->textures.size(); ++index) {
            const auto &texture = graph->textures[index];
            const auto imported = textures.find(texture.name);
            const auto id = imported == textures.end()
                                ? newResource()
                                : program.ImportTexture(GraphStorageIdentity(imported->second->GetTexture())).id;
            resources.emplace(texture.name, id);
            declaredBindings.try_emplace(id, AccessBinding{AccessSource::Texture, index, 0});
            auto &declaration = program.DeclareResource(id);
            if (declaration.name.empty()) {
                declaration.name = texture.name;
                declaration.type = texture.IsDepth() ? GraphResourceType::DepthStencil : GraphResourceType::Texture2D;
                declaration.device = device.GetDeviceId();
                declaration.texture = DescribeGraphTexture(texture, view, false);
                declaration.imported = imported != textures.end();
                declaration.transientAttachment = texture.role == GraphTextureRole::Transient;
                if (declaration.imported) {
                    declaration.device = imported->second->GetTexture().Device();
                    (void)device.GetTextureDesc(imported->second->GetTexture(), declaration.texture);
                }
                const auto format = declaration.texture.format;
                declaration.aspect = rhi::IsStencilFormat(format) ? rhi::TextureAspect::DepthStencil
                                     : rhi::IsDepthFormat(format) ? rhi::TextureAspect::Depth
                                                                  : rhi::TextureAspect::Color;
                if (declaration.texture.dimension == rhi::TextureDimension::Texture3D)
                    declaration.type = GraphResourceType::Texture3D;
            }
            if (texture.role == GraphTextureRole::Persistent) {
                GraphPersistentTextureImport binding{texture.AcquireRenderTextureGeneration(), texture.attachment};
                if (imported == textures.end() || !binding.generation || !binding.Image() ||
                    binding.Image()->GetTexture() != imported->second->GetTexture())
                    throw std::invalid_argument("Persistent graph import does not match its generation: " +
                                                texture.name);
                program.BindPersistentTexture(id, std::move(binding));
            }
            if (texture.role == GraphTextureRole::Persistent || texture.role == GraphTextureRole::TemporalWrite ||
                texture.IsViewAttachment())
                declaration.observableWrites = true;
        }
        for (uint32_t index = 0; index < graph->buffers.size(); ++index) {
            const auto &buffer = graph->buffers[index];
            const bool transient = IsTransientBuffer(buffer);
            const auto id = buffer.HasFrameBuffer() || transient
                                ? newResource()
                                : program.ImportBuffer(GraphStorageIdentity(GetBuffer(buffer.name))).id;
            resources.emplace(buffer.name, id);
            declaredBindings.try_emplace(id, AccessBinding{AccessSource::Buffer, index, 0});
            auto &declaration = program.DeclareResource(id);
            if (declaration.name.empty()) {
                declaration.name = buffer.name;
                declaration.type = GraphResourceType::Buffer;
                declaration.device = device.GetDeviceId();
                declaration.imported = !transient;
                declaration.buffer = {buffer.byteSize, static_cast<rhi::BufferUsageFlags>(buffer.usage)};
            }
            const auto &storage = ResolveGraphBufferStorage(*graph, buffer);
            if (storage.input)
                inputs.emplace(buffer.name, BufferIndex(storage.name));
        }

        auto &declarations = program.Declarations();
        const auto addPass = [&](std::string name, GraphPassType kind, std::optional<rhi::QueueRole> queue = {}) {
            const auto id = program
                                .AddPass({std::move(name), kind, device.GetDeviceId(), view.id,
                                          rhi::SubmissionDomain::Frame, rhi::PipelineStage::AllCommands},
                                         queue)
                                .id;
            (void)program.DeclarePassWork(id);
            return id;
        };
        std::vector<Step> steps;
        std::unordered_map<std::string_view, std::vector<uint32_t>> materialDependencies;
        for (uint32_t index = 0; index < materialReads.size(); ++index) {
            const auto &read = materialReads[index];
            const auto resource = ImportTextureStorage(*read.generation->color, read.passName.c_str());
            declaredBindings.try_emplace(resource.id, AccessBinding{AccessSource::MaterialTarget, index, 0});
            materialDependencies[read.passName].push_back(resource.id);
        }
        std::vector<std::vector<uint32_t>> inputReads;
        liveBufferInputs.clear();
        const auto addInput = [&](const std::string &name, auto &reads) {
            if (const auto found = inputs.find(name); found != inputs.end())
                reads.push_back(found->second);
        };
        for (const auto &name : handoffs.buffers) {
            program.Resource(resources.at(name)).observableWrites = true;
            addInput(name, liveBufferInputs);
        }
        using Attachment = GraphTextureAttachment;
        using CopyDirection = GraphViewportCopyDirection;
        using Aspect = rhi::TextureAspect;
        const auto copyViewport = [&](const char *name, GraphResourceHandle from, GraphResourceHandle to, Aspect aspect,
                                      CopyDirection direction) {
            if (!from.IsValid() || !to.IsValid() || from.id == to.id)
                return;
            const auto pass = addPass(name, GraphPassType::Copy, rhi::QueueRole::Graphics);
            steps.push_back({UINT32_MAX});
            inputReads.emplace_back();
            (void)DeclareViewportCopy(pass, versions.Latest(from), versions.Latest(to), aspect, direction);
        };
        const auto outerColor = ImportViewAttachment(AccessSource::ViewportAttachment, Attachment::Resolve);
        const auto outerRaster = ImportViewAttachment(AccessSource::ViewportAttachment, Attachment::Color);
        const auto outerDepth = ImportViewAttachment(AccessSource::ViewportAttachment, Attachment::Depth);
        const auto localRaster = ImportViewAttachment(AccessSource::CameraAttachment, Attachment::Color);
        const auto localDepth = ImportViewAttachment(AccessSource::CameraAttachment, Attachment::Depth);
        const auto restore =
            PlanGraphViewportCopies(viewport, CopyDirection::Restore, cameraClear && cameraClear->clearColor,
                                    cameraClear && cameraClear->clearDepth);
        if (restore.color)
            copyViewport("__ViewportRestoreColor", outerRaster, localRaster, Aspect::Color, CopyDirection::Restore);
        if (restore.depth)
            copyViewport("__ViewportRestoreDepth", outerDepth, localDepth, Aspect::Depth, CopyDirection::Restore);

        visibility::GraphBuffers visibilityBuffers{};
        visibility::GraphBuffers visibilityDrawBindings{};
        const auto usesVisibility = [](const GraphPassDesc &pass) {
            return pass.type == GraphPassType::Raster &&
                   std::any_of(pass.commands.begin(), pass.commands.end(), UsesUnorderedSceneMeshBatches);
        };
        if (std::any_of(graph->passes.begin(), graph->passes.end(), usesVisibility)) {
            for (uint32_t slot = 0; slot < visibilityBuffers.size(); ++slot) {
                if (slot != visibility::PoseBounds)
                    visibilityBuffers[slot] = frameBinding(AccessSource::Visibility, slot);
                if (visibility::DrawInputs & visibility::BufferBit(static_cast<visibility::Buffer>(slot)))
                    visibilityDrawBindings[slot] = frameBinding(AccessSource::VisibilityDraw, slot);
            }
            visibility::DeclareBuild(
                program, visibilityBuffers, {frameBinding(AccessSource::Visibility, visibility::PoseBounds)},
                [&](const char *name) {
                    steps.push_back({UINT32_MAX});
                    inputReads.emplace_back();
                    return addPass(name, GraphPassType::Compute);
                },
                [](const void *adapter) { return static_cast<const ViewRecording *>(adapter)->meshVisibility; },
                [](const void *, uint64_t) {});
        }
        std::array<lighting::ForwardPlusGraphResources, 1> forwardPlusResources{};
        if (GraphUsesForwardPlus(*graph)) {
            auto &forwardPlusBuffers = forwardPlusResources.front();
            for (uint32_t index = 0; index < forwardPlusBuffers.size(); ++index)
                forwardPlusBuffers[index] = frameBinding(AccessSource::LightGrid, index);
            const auto id = addPass("ForwardPlus/Geometry/Build", GraphPassType::Compute);
            lighting::DeclareForwardPlusBuild(program, id, forwardPlusResources, [](const void *adapter) {
                const auto *work = static_cast<const ViewRecording *>(adapter)->forwardPlus;
                return work ? *work : lighting::ForwardPlusGraphWork{};
            });
            steps.push_back({UINT32_MAX});
            inputReads.emplace_back();
        }
        using ParticleSlot = particle::ParticleViewBuffer;
        using ParticleBuffers = std::array<GraphResourceHandle, static_cast<size_t>(ParticleSlot::Count)>;
        std::vector<ParticleBuffers> particleResources;
        std::vector<ParticleBuffers> particleDrawBindings;
        std::vector<std::vector<GraphScheduleAccess>> particleVertexReads;
        if (particleEmitters) {
            particleResources.resize(particleEmitters->size());
            particleDrawBindings.resize(particleEmitters->size());
            particleVertexReads.resize(particleEmitters->size());
            for (uint32_t index = 0; index < particleEmitters->size(); ++index) {
                const auto &emitter = (*particleEmitters)[index];
                particleResources[index] = particle::DeclareParticleViewGraph(
                    program, std::shared_ptr<const particle::ParticleViewGraphEmitter>(particleEmitters, &emitter),
                    [&](const std::string &prefix, ParticleSlot slot,
                        const particle::ParticleViewBufferBinding &binding) {
                        const auto element = static_cast<uint32_t>(slot);
                        const auto name = binding.name ? prefix + binding.name : prefix + std::to_string(element);
                        const auto handle =
                            ImportBufferStorage(name, binding.handle, binding.bytes, binding.graphLocal);
                        declaredBindings.try_emplace(handle.id,
                                                     AccessBinding{AccessSource::ParticleStage, index, element});
                        particleDrawBindings[index][element] = frameBinding(AccessSource::ParticleDraw, index, element);
                        return handle;
                    },
                    [&](const std::string &name) {
                        steps.push_back({UINT32_MAX});
                        inputReads.emplace_back();
                        return addPass(name, GraphPassType::Compute);
                    },
                    [](const void *adapter) {
                        return static_cast<const ViewRecording *>(adapter)->particles->cullingMask;
                    },
                    [](const void *adapter,
                       particle::ParticleViewStage::Operation) -> const particle::ParticleViewFrame & {
                        return *static_cast<const ViewRecording *>(adapter)->particles;
                    });
                const auto &vertices = emitter.entry.renderer->StaticVertexStorageBuffers();
                for (uint32_t slot = 0; slot < vertices.size(); ++slot) {
                    if (!vertices[slot].buffer.IsValid())
                        continue;
                    const auto resource =
                        ImportBufferStorage("ParticleVertex", vertices[slot].buffer, vertices[slot].byteSize);
                    auto read =
                        DescribeGraphBufferAccess(resource, rhi::Access::ShaderRead, rhi::PipelineStage::VertexShader);
                    read.binding = frameBinding(AccessSource::ParticleVertex, index, slot).id;
                    particleVertexReads[index].push_back(read);
                }
            }
        }
        auto sunMasks = ResolveGraphSunShadowMasks(*graph);
        GraphSampleResolves sampleResolves;
        std::vector<uint32_t> colorWriters(graph->textures.size(), UINT32_MAX);
        const bool hasMultisampledTextures =
            std::any_of(graph->textures.begin(), graph->textures.end(),
                        [&](const auto &texture) { return texture.EffectiveSamples(samples) > 1; });
        const auto resolve = [&](uint32_t index, bool finalUse = false, bool exportResult = false) {
            const auto &texture = graph->textures[index];
            const auto source = versions.Latest(resources.at(texture.name));
            const auto result = sampleResolves.Get(index, source, {}, [&](GraphRasterTarget target) {
                const auto extent = texture.ResolveExtent(width, height);
                const bool depth = texture.IsDepth();
                if (!target.resource.IsValid()) {
                    if (texture.IsViewColor() && cameraTarget) {
                        target.resource = ImportViewAttachment(AccessSource::CameraAttachment, Attachment::Resolve);
                    } else {
                        target.resource = frameBinding(AccessSource::ResolvedTexture, index);
                        auto single = DescribeGraphTexture(texture, view, depth);
                        single.samples = rhi::SampleCount::One;
                        if (depth)
                            single.format = rhi::PixelFormat::R32SFloat;
                        auto &resource = program.DeclareResource(target.resource.id);
                        resource.name = texture.name + "/Sampled";
                        resource.type = GraphResourceType::Texture2D;
                        resource.device = device.GetDeviceId();
                        resource.texture = single;
                    }
                    target.binding = ResolvedAttachmentIndex(index);
                    target.extent = extent;
                }
                target.resource = versions.Latest(target.resource);
                if (finalUse && !depth) {
                    if (const auto folded =
                            FoldGraphColorResolve(program, colorWriters[index], {source, index, extent}, target)) {
                        steps[folded->pass].resolveTexture = index;
                        return *folded;
                    }
                }
                const auto encoding =
                    depth ? GraphResolveEncoding::DepthCompute : GraphResolveEncoding::ColorAttachment;
                const auto pass = addPass(depth ? "ResolveDepth" : "ResolveColor", ResolvePassType(encoding),
                                          rhi::QueueRole::Graphics);
                steps.push_back({UINT32_MAX, UINT32_MAX, index});
                inputReads.emplace_back();
                return DeclareGraphSampleResolve(
                    program, pass, encoding, {source, index, extent}, target, texture.EffectiveSamples(samples),
                    depthResolver, [this, index](GraphResourceHandle, bool output) {
                        const auto &name = graph->textures[index].name;
                        const auto &image = (output ? resolved : textures).at(name);
                        return GraphSampleResolveImage{image->GetTexture(), image->GetView()};
                    });
            });
            declarations[result.pass].externalWrite |= exportResult;
            return result.output.resource;
        };
        const auto declareRasterOrCopy = [&](uint32_t index) {
            const auto &source = EffectivePass(index);
            const auto *command = source.PrimaryCommand();
            const bool raster = source.type == GraphPassType::Raster;
            auto &prepared = passes[index];
            auto &layout = prepared.raster;
            std::vector<GraphScheduleAccess> sampledReads;
            std::unordered_map<std::string_view, GraphResourceHandle> resolvedInputs;
            const auto sample = [&](const GraphTextureDesc &texture, bool useResolve) {
                if (useResolve) {
                    const auto handle = resolve(TextureIndex(texture.name));
                    resolvedInputs.emplace(texture.name, handle);
                    return DescribeGraphSampledRead(handle, false);
                }
                return DescribeGraphSampledRead(versions.Latest(resources.at(texture.name)), texture.IsDepth());
            };
            if (raster) {
                layout = RhiRenderGraph::PrepareRasterPass(*graph, source, width, height, shadowAtlas,
                                                           std::move(sunMasks[index]));
                if (UsesParticleDepth(source, layout)) {
                    const auto depth = TextureIndex(layout.depth);
                    const auto &texture = graph->textures[depth];
                    sampledReads.push_back(
                        sample(texture, texture.NeedsSampleResolve(samples, false, texture.EffectiveFormat(view))));
                }
                auto &draws = fullscreenDeclarations[index];
                for (size_t drawIndex = 0; drawIndex < source.commands.size(); ++drawIndex) {
                    const auto &draw = source.commands[drawIndex];
                    if (draw.type != GraphCommandType::FullscreenQuad)
                        continue;
                    if (draws.empty())
                        draws.resize(source.commands.size());
                    auto &declaration = draws[drawIndex];
                    declaration.program =
                        draw.fullscreenProgram ? draw.fullscreenProgram : fullscreen.AcquireProgram(draw.shaderName);
                    if (!declaration.program)
                        continue;
                    declaration.bindings = PrepareGraphFullscreenBindings(*graph, source, draw, *declaration.program);
                    for (const auto &input : declaration.bindings.inputs) {
                        if (!input.texture)
                            continue;
                        const auto imported = textures.find(input.texture->name);
                        const auto format = imported == textures.end() ? input.texture->EffectiveFormat(view)
                                                                       : imported->second->GetFormat();
                        const bool useResolve =
                            hasMultisampledTextures && !input.texture->IsWorldRayPage() &&
                            ResolveGraphFullscreenTexture(input, format, samples).resolve != GraphSampleResolve::None;
                        sampledReads.push_back(sample(*input.texture, useResolve));
                    }
                }
            }
            steps.push_back({index});
            const auto passId = addPass(source.name, source.type, rhi::QueueRole::Graphics);
            auto &pass = declarations[passId];
            auto &stepInputs = inputReads.emplace_back();
            pass.sideEffect = source.sideEffect;
            pass.reads = std::move(sampledReads);
            std::optional<GraphTransferPlan> transfer;
            if (command && source.type == GraphPassType::Copy)
                transfer = PrepareGraphTransfer(*graph, *command, view);
            const std::string_view discard =
                transfer && transfer->overwritesDestination ? transfer->destination : std::string_view{};
            struct WriteUse
            {
                bool retain;
                std::optional<GraphRasterAccess> attachment = std::nullopt;
                rhi::Access access = rhi::Access::None;
                rhi::PipelineStage stages = rhi::PipelineStage::None;
            };
            std::unordered_map<uint32_t, WriteUse> writes;
            const auto read = [&](const std::string &name) {
                addInput(name, stepInputs);
                pass.reads.emplace_back(versions.Latest(resources.at(name)));
            };
            const auto write = [&](const std::string &name, bool retain) -> WriteUse & {
                const auto id = resources.at(name);
                auto &use = writes.try_emplace(id, WriteUse{retain}).first->second;
                use.retain |= retain;
                return use;
            };
            if (raster) {
                using rhi::Access;
                using rhi::PipelineStage;
                if (GraphPassUsesForwardPlus(source))
                    lighting::DeclareForwardPlusRead(pass, forwardPlusResources);
                if (usesVisibility(source))
                    visibility::DeclareDrawReads(pass, visibilityBuffers, visibilityDrawBindings);
                for (uint32_t emitterIndex = 0; emitterIndex < particleResources.size(); ++emitterIndex) {
                    const auto &emitter = (*particleEmitters)[emitterIndex];
                    const auto &entry = emitter.entry;
                    const int32_t queue = emitter.renderQueue;
                    for (const auto &draw : source.commands) {
                        const bool shadow = draw.type == GraphCommandType::DrawShadowCasters;
                        const bool color = draw.type == GraphCommandType::DrawRenderers && !draw.rendererSelection &&
                                           !draw.overrideMaterialValue;
                        if (queue < draw.queueMin || queue > draw.queueMax || (!shadow && !color) ||
                            (shadow && (!entry.semantics.castShadows || !entry.renderer->CanCastShadows())))
                            continue;
                        const auto readParticle = [&](ParticleSlot slot, Access access, PipelineStage stages) {
                            const auto index = static_cast<size_t>(slot);
                            auto read = DescribeGraphBufferAccess(
                                versions.Latest(particleResources[emitterIndex][index]), access, stages);
                            read.binding = particleDrawBindings[emitterIndex][index].id;
                            pass.reads.push_back(read);
                        };
                        readParticle(ParticleSlot::Instances, Access::ShaderRead, PipelineStage::VertexShader);
                        readParticle(emitter.RenderIndices(!shadow), Access::ShaderRead, PipelineStage::VertexShader);
                        readParticle(emitter.IndirectArguments(!shadow), Access::IndirectRead,
                                     PipelineStage::DrawIndirect);
                        if (!shadow && entry.cullMode == particle::GpuParticleCullMode::RibbonSegments)
                            readParticle(ParticleSlot::SourceIndices, Access::ShaderRead, PipelineStage::VertexShader);
                        for (auto read : particleVertexReads[emitterIndex]) {
                            read.resource = versions.Latest(read.resource.id);
                            pass.reads.push_back(read);
                        }
                    }
                }
            }
            constexpr auto rasterShaders = rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader;
            if (raster) {
                for (const auto &input : layout.textureReads) {
                    const auto resolved = resolvedInputs.find(input.name);
                    const bool useResolve = resolved != resolvedInputs.end();
                    const auto handle = useResolve ? resolved->second : versions.Latest(resources.at(input.name));
                    pass.reads.push_back(DescribeGraphSampledRead(handle, input.depth && !useResolve, rasterShaders));
                }
                if (layout.attachments.depth.readOnly) {
                    addInput(layout.depth, stepInputs);
                    const auto depth = versions.Latest(resources.at(layout.depth));
                    pass.reads.push_back(DescribeGraphRasterAccess(depth, GraphRasterAccess::ReadOnlyDepth));
                }
            } else {
                for (const auto &name : source.readTextures)
                    read(name);
            }
            if (const auto accesses = materialDependencies.find(source.name); accesses != materialDependencies.end()) {
                for (const auto id : accesses->second)
                    pass.reads.push_back(DescribeGraphSampledRead(versions.Latest(id), false, rasterShaders));
            }
            const auto writeAttachment = [&](const std::string &name, GraphRasterAccess attachment) {
                write(name, false).attachment = attachment;
            };
            for (uint32_t slot = 0; slot < layout.attachments.colorCount; ++slot)
                writeAttachment(layout.colorOutputs[slot], GraphRasterAccess::Color);
            if (!layout.depth.empty() && !layout.attachments.depth.readOnly)
                writeAttachment(layout.depth, GraphRasterAccess::Depth);
            if (!layout.colorResolve.empty())
                writeAttachment(layout.colorResolve, GraphRasterAccess::Resolve);
            if (raster) {
                const auto readBuffer = [&](const std::string &name, rhi::Access access, rhi::PipelineStage stages) {
                    addInput(name, stepInputs);
                    const auto handle = versions.Latest(resources.at(name));
                    DeclareGraphBufferRead(pass, DescribeGraphBufferAccess(handle, access, stages));
                };
                for (const auto &access : layout.bufferAccesses) {
                    if (access.write) {
                        auto &use = write(access.name, true);
                        use.access = use.access | access.access;
                        use.stages = use.stages | access.stages;
                    } else {
                        readBuffer(access.name, access.access, access.stages);
                    }
                }
                for (const auto &draw : fullscreenDeclarations[index])
                    for (const auto &input : draw.bindings.inputs)
                        if (input.buffer)
                            readBuffer(input.buffer->name, rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader);
            } else {
                for (const auto &access : source.bufferAccesses) {
                    if (access.type == GraphBufferAccessType::StorageWrite ||
                        access.type == GraphBufferAccessType::TransferWrite)
                        write(access.resource, access.resource != discard);
                    else
                        read(access.resource);
                }
            }
            if (command) {
                if (!raster)
                    for (const auto &[name, resource] : command->inputBindings)
                        read(resource);
                if (!transfer && !command->sourceResource.empty())
                    read(command->sourceResource);
                if (!transfer && !command->destinationResource.empty())
                    write(command->destinationResource, command->destinationResource != discard);
            }
            if (transfer) {
                addInput(transfer->source, stepInputs);
                const auto from = versions.Latest(resources.at(transfer->source));
                const auto to = versions.Latest(resources.at(transfer->destination));
                if (const auto extra = writes.find(to.id); extra != writes.end()) {
                    transfer->overwritesDestination &= !extra->second.retain;
                    writes.erase(extra);
                }
                const bool rasterCopy = transfer->type == GraphCommandType::CopyTexture &&
                                        !RenderGraphRegionCopier::CanTransferRegion(
                                            program.Resource(from.id).texture.format,
                                            program.Resource(to.id).texture.format, transfer->textureSamples);
                const auto encoding = rasterCopy ? GraphTransferEncoding::RasterRegion : GraphTransferEncoding::Copy;
                const auto output = DeclareGraphTransfer(program, passId, *transfer, from, to, encoding);
                auto &commands = program.DeclarePassWork(passId).commands;
                if (rasterCopy) {
                    prepared.rasterCopy = std::move(*transfer);
                    commands = GraphPassWork::Commands([this, index](const rhi::CommandEncoder &encoder) {
                        const auto &copy = *passes[index].rasterCopy;
                        regionCopier.CopyRegion(encoder, textures.at(copy.source), textures.at(copy.destination),
                                                std::get<rhi::TextureCopyRegion>(copy.region), copy.textureSamples);
                    });
                } else {
                    commands = MakeGraphTransferCommands(
                        std::move(*transfer), from, output,
                        [this](GraphResourceHandle handle, bool texture) -> GraphTransferResource {
                            const auto binding = declaredBindings.at(handle.id).index;
                            if (texture)
                                return textures.at(graph->textures[binding].name)->GetTexture();
                            return GetBuffer(graph->buffers[binding].name);
                        });
                }
            }
            const auto target = [&](const std::string &name) -> GraphRasterTarget {
                if (name.empty())
                    return {};
                const auto binding = TextureIndex(name);
                return {versions.Latest(resources.at(name)), binding,
                        graph->textures[binding].ResolveExtent(width, height)};
            };
            const auto depthInput = layout.attachments.depth.readOnly ? target(layout.depth) : GraphRasterTarget{};
            for (const auto &[id, use] : writes) {
                const auto version = versions.Latest(id);
                const auto output = versions.Advance(version);
                if (use.attachment) {
                    program.DeclareRasterAttachmentWrite(passId, version, output, *use.attachment, use.retain);
                } else {
                    pass.reads.emplace_back(version, use.retain);
                    if (use.access != rhi::Access::None)
                        pass.writes.push_back(DescribeGraphBufferAccess(output, use.access, use.stages, true));
                    else
                        pass.writes.emplace_back(output);
                }
            }
            if (raster) {
                prepared.rasterPass = passId;
                auto &raster = program.DeclareRasterPass(passId);
                raster.description = layout.attachments;
                raster.colors.reserve(layout.attachments.colorCount);
                for (uint32_t slot = 0; slot < layout.attachments.colorCount; ++slot) {
                    raster.colors.push_back(target(layout.colorOutputs[slot]));
                    if (const auto &color = raster.colors.back(); color.resource.IsValid())
                        colorWriters[color.binding] = passId;
                }
                raster.depthInput = depthInput;
                if (!layout.attachments.depth.readOnly)
                    raster.depthOutput = target(layout.depth);
                raster.resolveOutput = target(layout.colorResolve);
            }
        };
        for (uint32_t index = 0; index < graph->passes.size(); ++index) {
            const auto &source = EffectivePass(index);
            const auto *command = source.PrimaryCommand();
            if (command && command->type == GraphCommandType::ComputeWork) {
                DeclareAuthoredGraphWork(program, *graph, source, view, index,
                                         {
                                             [&](const std::string &name, uint32_t dispatch) {
                                                 steps.push_back({index, dispatch});
                                                 inputReads.emplace_back();
                                                 return addPass(name, GraphPassType::Compute);
                                             },
                                             [&](const GraphWorkAccess &access) {
                                                 if (access.Reads())
                                                     addInput(access.resource, inputReads.back());
                                                 return versions.Latest(resources.at(access.resource));
                                             },
                                             [this]() -> const RenderGraphWorkStorage & { return *workStorage; },
                                         });
            } else {
                declareRasterOrCopy(index);
            }
        }
        const auto output = TextureIndex(graph->outputTexture);
        const auto &outputTexture = graph->textures[output];
        const auto graphOutput = outputTexture.NeedsSampleResolve(samples, false, outputTexture.EffectiveFormat(view))
                                     ? resolve(output, true)
                                     : versions.Latest(resources.at(graph->outputTexture));
        if (cameraTarget) {
            for (uint32_t index = 0; index < graph->textures.size(); ++index) {
                const auto &texture = graph->textures[index];
                if (index != output && texture.IsViewColor() &&
                    texture.NeedsSampleResolve(samples, false, texture.EffectiveFormat(view)))
                    (void)resolve(index, true, true);
            }
        }
        const auto publish = PlanGraphViewportCopies(viewport, CopyDirection::Publish);
        if (publish.color)
            copyViewport("__ViewportPublishColor", graphOutput, outerColor, Aspect::Color, CopyDirection::Publish);
        if (publish.multisampleColor)
            copyViewport("__ViewportPublishMsaa", localRaster, outerRaster, Aspect::Color, CopyDirection::Publish);
        if (publish.depth)
            copyViewport("__ViewportPublishDepth", localDepth, outerDepth, Aspect::Depth, CopyDirection::Publish);

        using Layout = rhi::TextureLayout;
        const auto exportId = addPass("__SceneOutputExport", GraphPassType::Present, rhi::QueueRole::Graphics);
        steps.push_back({UINT32_MAX});
        inputReads.emplace_back();
        auto &exportPass = declarations[exportId];
        exportPass.sideEffect = true;
        const bool presents = view.output == rhi::RenderOutputKind::PresentationImage;
        const auto finalLayout = presents ? Layout::Present
                                 : rhi::IsDepthFormat(program.Resource(graphOutput.id).texture.format)
                                     ? Layout::DepthStencilReadOnly
                                     : Layout::ShaderReadOnly;
        DeclareGraphTextureHandoff(exportPass, versions.Latest(graphOutput), finalLayout,
                                   rhi::RenderTextureSampleStages);
        DeclareGraphTextureHandoff(exportPass, versions.Latest(outerColor), Layout::ShaderReadOnly,
                                   rhi::RenderTextureSampleStages);
        if (outerRaster != outerColor)
            DeclareGraphTextureHandoff(exportPass, versions.Latest(outerRaster), Layout::ColorAttachment,
                                       rhi::RenderTextureSampleStages);
        if (outerDepth.IsValid()) {
            const auto &description = viewport.Output()->description;
            const auto layout =
                rhi::RenderTextureHandoffLayout(description.depthFormat, description.samples, description.sampledDepth);
            DeclareGraphTextureHandoff(exportPass, versions.Latest(outerDepth), layout, rhi::RenderTextureSampleStages);
        }
        const auto latestResource = [&](const std::string &name) { return versions.Latest(resources.at(name)); };
        DeclareGraphResourceHandoffs(exportPass, handoffs, latestResource, latestResource);

        GraphPreparedBindings compilation;
        compilation.recording = GraphPreparedBindings::RecordingMode::BorrowedEncoder;
        compilation.rasterAttachmentBindings = graph->textures.size() * 2;
        std::vector<bool> disposableAttachments;
        compilation.allocate = [&] {
            PrepareLivePasses(steps);
            disposableAttachments = AllocateFrameResources(resources, shadowAtlas);
            requiresDepthResolve = program.NeedsSceneDepthResolve();
            for (const auto index : program.StructureCompiler().Result().schedule.order) {
                if (steps[index].resolveTexture != UINT32_MAX) {
                    const auto &texture = graph->textures[steps[index].resolveTexture];
                    ResolveSampledTexture(texture, view);
                }
                for (const auto input : inputReads[index])
                    if (std::find(liveBufferInputs.begin(), liveBufferInputs.end(), input) == liveBufferInputs.end())
                        liveBufferInputs.push_back(input);
            }
            historyAttachmentBindings.clear();
            return true;
        };
        compilation.rasterImage = [&](const GraphRasterTarget &target) {
            return ResolveRasterAttachment(target, disposableAttachments);
        };
        std::vector<uint32_t> slots(versions.Size(), UINT32_MAX);
        compilation.storage = [&](uint32_t resource) { return BindSynchronizationSlot(resource, slots); };
        std::string error;
        if (!owner.CompilePrepared(device.GetDeviceId(), graphOutput, compilation, error))
            throw std::invalid_argument(graph->name + ": " + error);
    }

    void PrepareLivePasses(const std::vector<Step> &steps)
    {
        const auto &schedule = program.StructureCompiler().Result().schedule;
        liveWork.assign(graph->passes.size(), {});
        for (const auto index : schedule.order) {
            const auto step = steps[index];
            if (step.dispatch != UINT32_MAX)
                liveWork[step.pass].push_back(step.dispatch);
        }
        order.clear();
        std::vector<bool> seen(graph->passes.size());
        for (auto id = schedule.order.rbegin(); id != schedule.order.rend(); ++id) {
            const auto pass = steps[*id].pass;
            if (pass != UINT32_MAX && !seen[pass]) {
                seen[pass] = true;
                order.push_back(pass);
            }
        }
        std::reverse(order.begin(), order.end());
    }

    std::vector<bool> AllocateFrameResources(const std::unordered_map<std::string, uint32_t> &ids,
                                             const GraphTextureDesc *shadowAtlas)
    {
        std::vector<GraphTransientStorage> storage;
        std::vector<bool> disposable(program.ResourceVersions().Size());
        for (const auto &texture : graph->textures) {
            if (texture.IsWorldRayPage() || textures.count(texture.name))
                continue;
            const auto id = ids.at(texture.name);
            const bool output = texture.name == graph->outputTexture;
            const bool preserveStorage = &texture == shadowAtlas || output;
            disposable[id] = program.Resource(id).transientAttachment && !preserveStorage;
            storage.push_back(program.DescribeTransientStorage(id, preserveStorage, output));
        }
        for (const auto &buffer : graph->buffers) {
            if (!IsTransientBuffer(buffer))
                continue;
            const auto id = ids.at(buffer.name);
            storage.push_back(program.DescribeTransientStorage(id, buffer.exportLayout.has_value()));
        }

        auto plan = program.PlanTransientStorage(storage, GraphPreparedBindings::RecordingMode::BorrowedEncoder);
        program.BindTransientOwners(std::move(plan.owners));
        const auto allocateImage = [&](uint32_t id, const rhi::TextureDesc &description) {
            return Allocate(program.Resource(id).name, description);
        };
        if (const auto *failed = program.AllocateTransientStorage(plan.allocations, device, allocateImage))
            throw std::runtime_error("Could not allocate graph resource: " + program.Resource(failed->resource).name);
        for (const auto &entry : storage) {
            const auto &name = program.Resource(entry.resource).name;
            const auto owner = program.TransientOwner(entry.resource);
            if (const auto *image = program.TransientImages().Find(owner))
                textures.emplace(name, image->texture);
            else if (program.FindTransientBuffer(owner))
                transientBufferOwners.emplace(name, owner);
        }
        return disposable;
    }

    [[nodiscard]] uint32_t ResolvedAttachmentIndex(uint32_t texture) const noexcept
    {
        return static_cast<uint32_t>(graph->textures.size()) + texture;
    }

    GraphRasterImage ResolveRasterAttachment(const GraphRasterTarget &target, const std::vector<bool> &disposable)
    {
        const bool useResolved = target.binding >= graph->textures.size();
        const auto index = useResolved ? target.binding - graph->textures.size() : target.binding;
        const auto &description = graph->textures[index];
        const auto &texture = *(useResolved ? resolved : textures).at(description.name);
        rhi::TextureDesc allocation;
        if (!device.GetTextureDesc(texture.GetTexture(), allocation))
            throw std::logic_error("Raster attachment has no resident allocation: " + description.name);
        const auto mip = texture.GetViewDesc().baseMip;
        const auto id = target.resource.id;
        const auto binding = description.role != GraphTextureRole::Transient ? target.binding : UINT32_MAX;
        if (!useResolved && IsHistory(description))
            historyAttachmentBindings.try_emplace(description.name, binding);
        return {id,
                texture.GetView(),
                texture.GetFormat(),
                allocation.samples,
                std::max(1u, allocation.width >> mip),
                std::max(1u, allocation.height >> mip),
                disposable[id],
                binding};
    }

    void CompileFullscreenCommand(Pass &pass, size_t commandIndex, const GraphPassDesc &source,
                                  const rhi::RenderViewContext &viewContext, FullscreenDeclaration &declaration)
    {
        const auto &command = source.commands[commandIndex];
        auto &prepared = pass.fullscreen[commandIndex];
        if (!declaration.program)
            throw std::invalid_argument("Fullscreen asset is unavailable: " + command.shaderName);
        prepared.parameters = std::move(declaration.bindings.parameters);
        const auto &inputs = declaration.bindings.inputs;
        prepared.pipeline =
            fullscreen.PreparePipeline(GraphFullscreenPipelineKey(source, command, pass.material, declaration.program));
        pipelinesReady &= prepared.pipeline->TryPublish();
        prepared.parameterBlock = command.parameterBlock;
        for (const auto &[name, value] : command.parameters)
            prepared.parameterNames.push_back(name);
        prepared.inputs.reserve(inputs.size());
        for (const auto &sourceInput : inputs) {
            if (const auto *buffer = sourceInput.buffer) {
                const uint32_t bufferIdx = BufferIndex(buffer->name);
                FullscreenResourceInput input;
                if (buffer->HasFrameBuffer()) {
                    prepared.frameBufferInputs.push_back(
                        {static_cast<uint32_t>(prepared.inputs.size()), bufferIdx, sourceInput.bufferLayout});
                } else {
                    const auto range =
                        sourceInput.bufferLayout.BindRange(*buffer, buffer->byteSize, device.GetCapabilities());
                    input.buffer = GetBuffer(buffer->name);
                    input.byteOffset = range.offset;
                    input.byteSize = range.size;
                    input.dataByteOffset = range.dataOffset;
                    prepared.nonFrameBufferInputs.push_back(
                        {static_cast<uint32_t>(prepared.inputs.size()), bufferIdx, sourceInput.bufferLayout});
                }
                prepared.inputs.push_back(input);
                continue;
            }
            const auto &textureDesc = *sourceInput.texture;
            const auto &resourceName = textureDesc.name;
            const uint32_t texIdx = TextureIndex(resourceName);
            const auto format = textureDesc.IsWorldRayPage() ? textureDesc.EffectiveFormat(viewContext)
                                                             : textures.at(resourceName)->GetFormat();
            const auto use = ResolveGraphFullscreenTexture(sourceInput, format, samples);
            if (textureDesc.IsWorldRayPage()) {
                const auto pageClass = textureDesc.role == GraphTextureRole::WorldRayColorPages
                                           ? raytracing::RayTexturePageClass::Color
                                           : raytracing::RayTexturePageClass::Data;
                prepared.worldRayPageInputs.push_back(
                    {static_cast<uint32_t>(prepared.inputs.size()), texIdx, pageClass});
                prepared.inputs.emplace_back();
                continue;
            }
            const bool useResolve = use.resolve != GraphSampleResolve::None;
            const auto texture =
                useResolve ? ResolveSampledTexture(textureDesc, viewContext) : textures.at(resourceName);
            if (IsHistory(textureDesc))
                prepared.historyInputs.push_back({static_cast<uint32_t>(prepared.inputs.size()), texIdx});
            else
                prepared.sampledTextureInputs.push_back(
                    {static_cast<uint32_t>(prepared.inputs.size()), texIdx, useResolve});
            FullscreenResourceInput input;
            input.view = texture->GetView();
            input.format = texture->GetFormat();
            input.depthRead = rhi::IsDepthFormat(input.format);
            input.sampler = texture->GetSampler();
            prepared.inputs.push_back(input);
        }
    }

    void CompileRaster(size_t index, const rhi::RenderViewContext &viewContext,
                       std::vector<FullscreenDeclaration> &declarations)
    {
        const auto &source = EffectivePass(index);
        if (cameraClear && cameraClear->name == source.name)
            cameraClearIndex = index;
        auto &pass = passes[index];
        auto &layout = pass.raster;
        const auto &depth = layout.depth;
        pass.material = ResolveMaterialPass(*graph, source, viewContext);
        if (const auto *compiled = program.FindRasterPass(pass.rasterPass)) {
            const auto &signature = compiled->signature;
            pass.material.colorFormats.assign(signature.colorFormats.begin(),
                                              signature.colorFormats.begin() + signature.colorFormatCount);
            pass.material.depthFormat = signature.depthFormat;
            pass.material.samples = signature.samples;
        }
        if (UsesParticleDepth(source, layout))
            pass.particleDepth = SampledTexture(depth, false, viewContext);
        pass.fullscreen.resize(source.commands.size());
        for (size_t commandIndex = 0; commandIndex < declarations.size(); ++commandIndex)
            if (source.commands[commandIndex].type == GraphCommandType::FullscreenQuad)
                CompileFullscreenCommand(pass, commandIndex, source, viewContext, declarations[commandIndex]);
        if (!graph->passes[index].commands.empty()) {
            program.PassWork(pass.rasterPass).commands =
                GraphPassWork::AdapterCommands([this, index](const GraphPassCommandsContext &context) {
                    RecordRasterCommands(index, context.graphics, *static_cast<const ViewRecording *>(context.adapter));
                });
        }
    }

    void RecordRasterCommands(size_t index, rhi::GraphicsCommandEncoder commands, const ViewRecording &frame)
    {
        // Camera clear overrides copy the pass. Renderer lists are keyed by the authored command.
        const auto &source = graph->passes[index];
        auto &prepared = passes[index];
        const auto &layout = prepared.raster;
        const auto &rasterPass = RasterAttachments(prepared);
        const auto *sunMask = layout.sunShadowMask.empty() ? nullptr : textures.at(layout.sunShadowMask).get();
        auto passView = frame.view;
        FullscreenViewBindings passBindings;
        if (sunMask && frame.view.perView) {
            passBindings = *frame.view.perView;
            passBindings.textures[kSunShadowMaskViewBinding] = SunShadowMaskBinding(sunMask->GetView());
            passView.perView = &passBindings;
        }
        for (size_t commandIndex = 0; commandIndex < source.commands.size(); ++commandIndex) {
            const auto &command = source.commands[commandIndex];
            if (command.type != GraphCommandType::FullscreenQuad) {
                frame.raster(commands, command, rasterPass, prepared.material, prepared.particleDepth.get(), sunMask);
                continue;
            }
            auto &draw = prepared.fullscreen[commandIndex];
            for (const auto &sourceBuffer : draw.frameBufferInputs) {
                const auto &bufferDesc = graph->buffers[sourceBuffer.bufferIndex];
                auto &input = draw.inputs[sourceBuffer.index];
                const auto &binding = frame.buffers[static_cast<size_t>(bufferDesc.frameBuffer)];
                if (!binding.buffer.IsValid())
                    throw std::logic_error("A fullscreen view frame buffer is unavailable");
                const auto range =
                    sourceBuffer.layout.BindRange(bufferDesc, binding.byteSize, device.GetCapabilities());
                input.buffer = binding.buffer;
                input.byteOffset = binding.offset + range.offset;
                input.byteSize = range.size;
                input.dataByteOffset = range.dataOffset;
            }
            for (const auto &binding : draw.worldRayPageInputs) {
                if (!frame.worldRayMaterials)
                    throw std::logic_error("A world ray Lit view requires its acquired texture pages");
                const auto &texture = frame.worldRayMaterials->pages[static_cast<size_t>(binding.page)];
                auto &input = draw.inputs[binding.index];
                input.view = texture->GetView();
                input.format = texture->GetFormat();
                input.sampler = texture->GetSampler();
            }
            for (const auto &binding : draw.historyInputs) {
                const auto &textureDesc = graph->textures[binding.textureIndex];
                auto &input = draw.inputs[binding.index];
                const auto &texture = textures.at(textureDesc.name);
                input.view = texture->GetView();
                input.sampler = texture->GetSampler();
                input.historyValid =
                    textureDesc.role == GraphTextureRole::TemporalRead && histories.at(textureDesc.temporalKey).valid;
            }
            fullscreen.DrawProgram(commands, draw.pipeline->Entry(), draw.inputs.data(), draw.parameters, nullptr,
                                   passView);
        }
    }

    struct PersistentTextureRebind
    {
        uint32_t index;
        uint32_t resource;
        GraphPersistentTextureImport binding;
    };

    bool StagePersistentTextureRebind(const RenderGraphDescription &description,
                                      std::vector<PersistentTextureRebind> &updates,
                                      std::optional<GraphResourceImports> &stagedImports) const
    {
        const auto &imports = program.TextureImports();
        std::vector<GraphResourceImports::Rebind> replacements;
        for (uint32_t index = 0; index < description.textures.size(); ++index) {
            const auto &source = description.textures[index];
            if (source.role != GraphTextureRole::Persistent)
                continue;
            const auto before = GraphStorageIdentity(textures.at(source.name)->GetTexture());
            const auto resource = imports.Find(before);
            const auto *current = program.PersistentTextures().Find(resource);
            GraphPersistentTextureImport next{source.AcquireRenderTextureGeneration(), source.attachment};
            if (!current || !current->CanRebind(next, device.GetDeviceId()))
                return false;
            if (current->generation == next.generation)
                continue;
            const auto after = GraphStorageIdentity(next.Image()->GetTexture());
            if (before != after)
                replacements.push_back({resource, before, after});
            updates.push_back({index, resource, std::move(next)});
        }
        return replacements.empty() || imports.PrepareRebind(std::move(replacements), stagedImports.emplace());
    }

    void ApplyPersistentTextureRebind(std::vector<PersistentTextureRebind> &updates)
    {
        for (auto &update : updates) {
            const auto &description = graph->textures[update.index];
            auto &image = textures.at(description.name);
            const Texture texture(update.binding.generation, update.binding.Image());
            if (viewAttachments.shadowAtlas == image)
                viewAttachments.shadowAtlas = texture;
            image = texture;
            program.BindPersistentTexture(update.resource, std::move(update.binding));
            program.RebindRasterAttachment(update.index, texture->GetView());
        }
    }

    void RebindLiveResourcesInPlace(const RenderGraphDescription &previousGraph, const ImportTexture &imports)
    {
        for (uint32_t index = 0; index < graph->textures.size(); ++index) {
            const auto &description = graph->textures[index];
            if (description.IsWorldRayPage() || description.role == GraphTextureRole::Transient ||
                description.role == GraphTextureRole::Persistent || IsHistory(description))
                continue;
            Texture texture = CameraAttachment(description);
            if (!texture && imports)
                texture = imports(description);
            if (texture) {
                textures[description.name] = texture;
                program.RebindRasterAttachment(index, texture->GetView());
                if (description.IsViewDepth())
                    viewAttachments.depth = texture;
                if (description.IsViewColor() && cameraTarget && resolved.count(description.name)) {
                    resolved[description.name] = cameraTarget->color;
                    program.RebindRasterAttachment(ResolvedAttachmentIndex(index), cameraTarget->color->GetView());
                }
            }
        }
        const bool newSourceRevision =
            graph->sourceRevision == 0 || graph->sourceRevision != previousGraph.sourceRevision;
        for (const auto index : order) {
            const auto &source = EffectivePass(index);
            auto &pass = passes[index];
            if (source.type != GraphPassType::Raster)
                continue;
            const auto &raster = RasterAttachments(pass);
            if (source.clearColor)
                program.UpdateRasterClearColor(
                    pass.rasterPass, {source.clearColorR, source.clearColorG, source.clearColorB, source.clearColorA});
            const auto &depth = pass.raster.depth;
            if (!depth.empty())
                program.UpdateRasterClearDepth(pass.rasterPass, source.clearDepthValue, raster.depth.clearStencil);
            if (pass.particleDepth && raster.depth.readOnly)
                pass.particleDepth = SampledTexture(depth, false, view);
            for (size_t commandIndex = 0; commandIndex < source.commands.size(); ++commandIndex) {
                const auto &command = source.commands[commandIndex];
                if (command.type != GraphCommandType::FullscreenQuad)
                    continue;
                auto &prepared = pass.fullscreen[commandIndex];
                if (newSourceRevision) {
                    const auto program = command.fullscreenProgram ? command.fullscreenProgram
                                                                   : fullscreen.AcquireProgram(command.shaderName);
                    if (program) {
                        prepared.parameters = FullscreenRenderer::PrepareParameters(*program, command.parameters);
                        prepared.parameterRevision = 0;
                        prepared.parametersUploaded = false;
                    }
                }
                for (const auto &binding : prepared.nonFrameBufferInputs) {
                    const auto &buffer = graph->buffers[binding.bufferIndex];
                    const auto range = binding.layout.BindRange(buffer, buffer.byteSize, device.GetCapabilities());
                    auto &input = prepared.inputs[binding.index];
                    input.buffer = GetBuffer(buffer.name);
                    input.byteOffset = range.offset;
                    input.byteSize = range.size;
                    input.dataByteOffset = range.dataOffset;
                }
                for (const auto &binding : prepared.sampledTextureInputs) {
                    const auto &texDesc = graph->textures[binding.textureIndex];
                    const auto &texture = (binding.resolved ? resolved : textures).at(texDesc.name);
                    auto &input = prepared.inputs[binding.index];
                    input.view = texture->GetView();
                    input.sampler = texture->GetSampler();
                }
            }
        }
        regionCopier.ClearBindings();
        PrepareRegionCopies();
    }

    uint32_t BindSynchronizationSlot(uint32_t resource, std::vector<uint32_t> &slots)
    {
        const auto found = declaredBindings.find(resource);
        if (found == declaredBindings.end())
            return UINT32_MAX;
        auto &slot = slots[resource];
        if (slot == UINT32_MAX) {
            slot = static_cast<uint32_t>(accessBindings.size());
            accessBindings.push_back(found->second);
        }
        return slot;
    }

    std::vector<uint32_t> BindAccesses(GraphFrameTransitions &transitions, const FrameBuffers &frameBuffers,
                                       const LightGridBindings &gridBuffers,
                                       const SceneMeshVisibilityFrame *meshVisibility,
                                       const raytracing::RayWorldMaterialPublication *materials,
                                       uint32_t particleLayerMask) const
    {
        if (!transitions.TracksResources())
            return {};
        std::vector<uint32_t> bindings;
        bindings.reserve(accessBindings.size());
        const auto bindImage = [&](const auto &image) {
            return image && image->IsValid() ? transitions.Bind(image->GetTexture()) : UINT32_MAX;
        };
        const bool drawsVisibleMeshes = meshVisibility && meshVisibility->VisibleInstances().IsValid();
        for (const auto &binding : accessBindings) {
            uint32_t id = UINT32_MAX;
            switch (binding.source) {
            case AccessSource::Buffer: {
                const auto &description = graph->buffers[binding.index];
                const auto buffer = description.HasFrameBuffer()
                                        ? frameBuffers[static_cast<size_t>(description.frameBuffer)].buffer
                                        : GetBuffer(description.name);
                id = transitions.Bind(buffer);
                break;
            }
            case AccessSource::MaterialTarget:
                id = bindImage(materialReads[binding.index].generation->color);
                break;
            case AccessSource::CameraAttachment:
            case AccessSource::ViewportAttachment:
                id = bindImage(ViewAttachment(binding.source, static_cast<GraphTextureAttachment>(binding.index)));
                break;
            case AccessSource::LightGrid:
                id = transitions.Bind(gridBuffers[binding.index].buffer);
                break;
            case AccessSource::VisibilityDraw:
                if (!drawsVisibleMeshes)
                    break;
                if (binding.index == visibility::IndirectArguments) {
                    id = transitions.Bind(meshVisibility->Arguments());
                    break;
                }
                [[fallthrough]];
            case AccessSource::Visibility:
                if (!meshVisibility)
                    break;
                if (binding.index == visibility::PoseBounds) {
                    const auto &poses = meshVisibility->PoseInputs();
                    std::vector<uint32_t> members;
                    members.reserve(poses.size());
                    for (const auto &pose : poses)
                        members.push_back(transitions.Bind(pose->GetBuffer()));
                    id = transitions.BindBufferGroup(std::move(members));
                } else {
                    id = transitions.Bind(meshVisibility->GetBuffer(static_cast<visibility::Buffer>(binding.index)));
                }
                break;
            case AccessSource::ParticleDraw:
            case AccessSource::ParticleVertex:
            case AccessSource::ParticleStage: {
                const auto &emitter = (*particleEmitters)[binding.index];
                if (binding.source != AccessSource::ParticleStage &&
                    (emitter.entry.ownerLayerMask & particleLayerMask) == 0)
                    break;
                const auto buffer = binding.source == AccessSource::ParticleVertex
                                        ? emitter.entry.renderer->StaticVertexStorageBuffers()[binding.element].buffer
                                        : emitter.buffers[binding.element].handle;
                id = transitions.Bind(buffer);
                break;
            }
            case AccessSource::Texture:
            case AccessSource::ResolvedTexture: {
                const auto &description = graph->textures[binding.index];
                const auto &images = binding.source == AccessSource::ResolvedTexture ? resolved : textures;
                if (description.IsWorldRayPage()) {
                    const auto page = description.role == GraphTextureRole::WorldRayColorPages
                                          ? raytracing::RayTexturePageClass::Color
                                          : raytracing::RayTexturePageClass::Data;
                    if (materials)
                        id = bindImage(materials->pages[static_cast<size_t>(page)]);
                } else if (const auto found = images.find(description.name); found != images.end()) {
                    id = bindImage(found->second);
                }
                break;
            }
            }
            bindings.push_back(id);
        }
        return bindings;
    }

    void PrepareRegionCopies()
    {
        for (const auto index : order) {
            if (const auto &transfer = passes[index].rasterCopy) {
                regionCopier.PrepareRegionCopy(textures.at(transfer->source), textures.at(transfer->destination),
                                               transfer->textureSamples);
            }
        }
        for (const auto &copy : viewportRasterCopies)
            regionCopier.PrepareRegionCopy(ViewportCopyImage(copy.source), ViewportCopyImage(copy.destination),
                                           copy.samples);
    }

    Texture CameraAttachment(const GraphTextureDesc &description) const
    {
        if (!cameraTarget || !description.IsViewAttachment())
            return {};
        const auto *attachment =
            description.IsViewDepth() ? cameraTarget->depth.get() : &cameraTarget->ColorAttachment();
        return attachment ? Texture(cameraTarget, attachment) : Texture{};
    }
};

GraphRasterPassPlan RhiRenderGraph::PrepareRasterPass(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                                      uint32_t width, uint32_t height,
                                                      const GraphTextureDesc *viewShadow, std::string sunShadowMask)
{
    GraphRasterPassPlan plan;
    auto &raster = plan.attachments;
    const auto extent = ResolveGraphPassExtent(graph, pass, width, height);
    raster.width = extent.first;
    raster.height = extent.second;
    const auto *command = pass.PrimaryCommand();
    const auto colorLoad = GraphColorAttachmentLoad(pass.clearColor, command);
    const auto clearColor = pass.clearColor
                                ? std::array{pass.clearColorR, pass.clearColorG, pass.clearColorB, pass.clearColorA}
                                : std::array<float, 4>{};
    raster.colors[0].load = colorLoad;
    raster.colors[0].clear = clearColor;
    for (const auto &[slot, name] : pass.writeColors) {
        plan.colorOutputs[slot] = name;
        raster.colors[slot].load = colorLoad;
        raster.colors[slot].clear = clearColor;
        raster.colorCount = std::max(raster.colorCount, static_cast<uint32_t>(slot + 1));
    }
    plan.colorResolve = pass.resolveColor;
    plan.depth = pass.writeDepth;
    if (const auto *depth = ResolveGraphReadOnlyDepth(graph, pass)) {
        plan.depth = depth->name;
        raster.depth.readOnly = true;
    }
    raster.depth.load =
        pass.clearDepth && !raster.depth.readOnly ? rhi::AttachmentLoad::Clear : rhi::AttachmentLoad::Load;
    raster.depth.clear = pass.clearDepthValue;
    plan.implicitViewColor = UsesImplicitCameraColor(pass);
    if (plan.implicitViewColor) {
        const auto output = std::find_if(graph.textures.begin(), graph.textures.end(),
                                         [](const auto &texture) { return texture.IsViewColor(); });
        if (output != graph.textures.end()) {
            plan.colorOutputs[0] = output->name;
            raster.colorCount = 1;
        }
    }
    if (viewShadow && command && ReadsViewShadow(*command))
        plan.viewShadow = viewShadow->name;
    plan.sunShadowMask = std::move(sunShadowMask);
    const auto addRead = [&](const std::string &name) {
        if (name.empty() || pass.WritesTexture(name) || (plan.implicitViewColor && name == plan.colorOutputs[0]) ||
            std::any_of(plan.textureReads.begin(), plan.textureReads.end(),
                        [&](const auto &read) { return read.name == name; }))
            return;
        const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                          [&](const auto &candidate) { return candidate.name == name; });
        if (texture != graph.textures.end())
            plan.textureReads.push_back({name, texture->IsDepth()});
    };
    for (const auto &read : pass.readTextures)
        if (read != plan.depth)
            addRead(read);
    for (const auto &draw : pass.commands)
        for (const auto &binding : draw.inputBindings)
            addRead(binding.second);
    addRead(plan.viewShadow);
    addRead(plan.sunShadowMask);
    const auto bufferAccess = [](const GraphBufferAccessDesc &source) -> GraphRasterBufferAccess {
        using rhi::Access;
        using rhi::PipelineStage;
        constexpr auto shaders = PipelineStage::VertexShader | PipelineStage::FragmentShader;
        switch (source.type) {
        case GraphBufferAccessType::StorageRead:
            return {source.resource, Access::ShaderRead, shaders};
        case GraphBufferAccessType::UniformRead:
            return {source.resource, Access::UniformRead, shaders};
        case GraphBufferAccessType::StorageWrite:
            return {source.resource, Access::ShaderWrite, shaders, true};
        case GraphBufferAccessType::VertexRead:
            return {source.resource, Access::VertexRead, PipelineStage::VertexInput};
        case GraphBufferAccessType::IndexRead:
            return {source.resource, Access::IndexRead, PipelineStage::VertexInput};
        case GraphBufferAccessType::IndirectRead:
            return {source.resource, Access::IndirectRead, PipelineStage::DrawIndirect};
        case GraphBufferAccessType::TransferRead:
            return {source.resource, Access::TransferRead, PipelineStage::Transfer};
        case GraphBufferAccessType::TransferWrite:
            return {source.resource, Access::TransferWrite, PipelineStage::Transfer, true};
        }
        throw std::invalid_argument("Invalid raster buffer access");
    };
    for (const auto &access : pass.bufferAccesses)
        plan.bufferAccesses.push_back(bufferAccess(access));
    return plan;
}

RhiRenderGraph::RhiRenderGraph()
    : m_program(std::make_unique<RhiRenderGraphProgram>()), m_histories(std::make_unique<GraphTemporalHistories>())
{
}

RhiRenderGraph::RhiRenderGraph(rhi::Device &device, std::shared_ptr<FullscreenRendererHost> host,
                               SceneDepthResolveCache &depthPrograms, rhi::ComputeHost *computeHost,
                               std::shared_ptr<FullscreenPipelineCache> pipelines)
    : RhiRenderGraph()
{
    m_impl = std::make_unique<Impl>(device, std::move(host), computeHost, std::move(pipelines), depthPrograms,
                                    *m_program, *m_histories);
}

RhiRenderGraph::RhiRenderGraph(rhi::Device &device) : RhiRenderGraph()
{
    m_computeGraph = std::make_unique<ComputeGraph>(device.GetDeviceId());
}

RhiRenderGraph::~RhiRenderGraph()
{
    if (m_impl)
        m_impl->results.Cancel("render view was destroyed");
}

const rhi::SubmissionPlan &RhiRenderGraph::SubmissionPlan() const noexcept
{
    return m_program->Plan();
}

bool RhiRenderGraph::CompilePrepared(rhi::DeviceId device, GraphResourceHandle output,
                                     const GraphPreparedBindings &bindings, std::string &error)
{
    return m_program->CompilePrepared(device, output, bindings, error);
}

void RhiRenderGraph::ConfigureScreenDirectionalShadow(const RenderGraphDescription &graph)
{
    std::string history;
    bool canOverride = false;
    const auto masks = ResolveGraphSunShadowMasks(graph);
    if (const auto shadow = ResolveNeutralSunShadowElision(graph, masks);
        shadow && std::all_of(masks.begin(), masks.end(),
                              [&](const auto &name) { return name.empty() || name == shadow->mask; })) {
        history = shadow->historyKey;
        const auto &moments = *graph.passes[shadow->momentsPass].PrimaryCommand();
        // The mobile shaders use their fixed primary-light contract.
        canOverride = std::none_of(moments.parameters.begin(), moments.parameters.end(),
                                   [](const auto &param) {
                                       return param.first == "mobile_fast" || param.first == "mobile_low";
                                   }) &&
                      std::none_of(graph.passes.begin(), graph.passes.end(), [](const auto &pass) {
                          const auto *command = pass.PrimaryCommand();
                          return command && command->shaderName == "infernux/internal/deferred_linear_lighting_mobile";
                      });
    }
    if (history == m_screenShadowHistory && canOverride == m_screenShadowCanOverride)
        return;

    m_screenShadowHistory = std::move(history);
    m_screenShadowCanOverride = canOverride;
    m_screenShadowLight = 0;
    m_screenShadowMode = 0;
    if (const auto found = m_histories->Entries().find(m_screenShadowHistory); found != m_histories->Entries().end())
        found->second.Invalidate();
}

uint32_t RhiRenderGraph::UpdateScreenDirectionalShadow(const std::vector<CanonicalLightData> &directional)
{
    if (m_screenShadowHistory.empty())
        return 0;

    constexpr uint32_t noShadows = static_cast<uint32_t>(LightShadows::None);
    const auto hasAtlasShadow = [](const CanonicalLightData &light) {
        return light.identityAndShadow.w > 0 && light.shadowAndInnerCos.x > 0.0f && light.metadata.z != noShadows;
    };
    auto light = directional.begin();
    uint32_t lightOverride = 0;
    if (m_screenShadowCanOverride && light != directional.end() && light->metadata.z == noShadows) {
        light = std::find_if(std::next(light), directional.end(), hasAtlasShadow);
        if (light != directional.end())
            lightOverride = static_cast<uint32_t>(light - directional.begin()) + 1;
    }
    const bool valid = light != directional.end() && hasAtlasShadow(*light);
    const uint64_t identity =
        valid ? (uint64_t(light->identityAndShadow.x) | (uint64_t(light->identityAndShadow.y) << 32u)) : 0;
    const uint32_t mode = valid ? light->metadata.z : noShadows;
    if (identity != m_screenShadowLight || mode != m_screenShadowMode) {
        if (const auto found = m_histories->Entries().find(m_screenShadowHistory);
            found != m_histories->Entries().end())
            found->second.Invalidate();
        m_screenShadowLight = identity;
        m_screenShadowMode = mode;
    }
    return lightOverride;
}

void RhiRenderGraph::PrepareResourceHandoffs(const RenderGraphDescription &graph)
{
    m_handoffs.textures.clear();
    m_handoffs.buffers.clear();
    const auto &histories = m_histories->Entries();
    for (const auto &texture : graph.textures) {
        if (texture.IsTemporalHistory()) {
            const auto history = histories.find(texture.temporalKey);
            if (history != histories.end())
                m_handoffs.textures.push_back(
                    {texture.name, rhi::TextureLayout::ShaderReadOnly, history->second.sampleStages, true});
        } else if (texture.role == GraphTextureRole::Persistent) {
            const GraphPersistentTextureImport binding{texture.AcquireRenderTextureGeneration(), texture.attachment};
            m_handoffs.textures.push_back(
                {texture.name, binding.InitialState().layout, rhi::RenderTextureSampleStages});
        }
    }
    for (const auto &buffer : graph.buffers)
        if (buffer.exportLayout)
            m_handoffs.buffers.push_back(buffer.name);
}

GraphPreviousFrameWaits RhiRenderGraph::PreviousFrameWaits(uint32_t batch) const noexcept
{
    return m_program->PreviousFrameWaits(batch);
}

bool RhiRenderGraph::HasExternalReleases(rhi::QueueRole queue) const noexcept
{
    return m_program->HasExternalReleases(queue);
}

bool RhiRenderGraph::RecordExternalReleases(const rhi::CommandEncoder &encoder, rhi::QueueRole queue,
                                            const ResolveGraphQueueBinding &resolve)
{
    if (!encoder.IsValid() || queue == rhi::QueueRole::Count)
        return false;
    m_program->RecordReleases(encoder, rhi::InvalidSubmissionBatchIndex, queue, resolve);
    return true;
}

bool RhiRenderGraph::RecordCompiledBatch(uint32_t batch, const rhi::CommandEncoder &encoder,
                                         const GraphPassRecorder &record, const ResolveGraphQueueBinding &resolve,
                                         rhi::QueueRole borrowed, const GraphBatchPhaseObserver &observePhase) const
{
    if (!encoder.IsValid() || !m_program->IsCompiled() || batch >= m_program->Plan().batches.size())
        return false;
    if (batch == 0)
        m_program->BeginFrame(borrowed);
    const auto recordBatch = [&](const auto &phase) {
        phase(GraphBatchPhase::Uploads, UINT32_MAX, [&] { m_program->RecordBatchUploads(batch, encoder, resolve); });
        return m_program->RecordBatch(
            batch, borrowed,
            [&](uint32_t pass, GraphRecordingScope scope) {
                GraphPassRecording prepared{pass, scope.queue};
                prepared.publication = m_program->Pass(pass).type == GraphPassType::Present;
                prepared.work = m_program->FindPassWork(pass);
                prepared.accesses = m_program->FindSynchronization(pass);
                if (const auto *raster = m_program->FindRasterPass(pass))
                    prepared.raster = &raster->description;
                if (resolve) {
#if INFERNUX_FRAME_PROFILE
                    const auto start = std::chrono::steady_clock::now();
#endif
                    phase(GraphBatchPhase::Barrier, pass,
                          [&] { m_program->RecordBarriers(encoder, pass, scope, resolve); });
#if INFERNUX_FRAME_PROFILE
                    prepared.barrierMs =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
#endif
                }
                record(prepared);
            },
            [&](uint32_t index) {
                phase(GraphBatchPhase::Releases, UINT32_MAX,
                      [&] { m_program->RecordReleases(encoder, index, rhi::QueueRole::Count, resolve); });
            });
    };
    if (observePhase)
        return recordBatch([&](GraphBatchPhase phase, uint32_t pass, const auto &recordPhase) {
            observePhase(phase, pass, true);
            recordPhase();
            observePhase(phase, pass, false);
        });
    return recordBatch([](GraphBatchPhase, uint32_t, const auto &recordPhase) { recordPhase(); });
}

const char *RhiRenderGraph::PassName(uint32_t pass) const noexcept
{
    return m_program->Pass(pass).name.c_str();
}

void RhiRenderGraph::RecordPassWork(uint32_t head, const rhi::CommandEncoder &encoder, const char *name, void *adapter,
                                    rhi::TransferCommandEncoder transfer,
                                    const rhi::ComputePassContext::DispatchObserver &observe,
                                    const rhi::GraphicsCommandEncoder &graphics) const
{
    m_program->RecordPassWork(head, encoder, name, adapter, transfer, observe, graphics);
}

void RhiRenderGraph::RecordOnQueue(const rhi::CommandEncoder &encoder, rhi::QueueRole queue,
                                   const GraphPassRecorder &record, const ResolveGraphQueueBinding &resolve) const
{
    if (queue == rhi::QueueRole::Count)
        throw std::invalid_argument("Serial graph recording needs the encoder queue");
    for (const auto &batch : SubmissionPlan().batches)
        RecordCompiledBatch(batch.index, encoder, record, resolve, queue);
}

RenderViewAccess RhiRenderGraph::GetResourceAccess() const
{
    auto &s = *m_impl;
    if (!s.pipelinesReady) {
        s.pipelinesReady = PrepareGraphWorkPipelines(*s.graph, s.liveWork);
        if (s.requiresDepthResolve && !s.depthResolver.IsValid()) {
            auto program = s.depthPrograms.TryAcquire(
                s.device, [] { return LoadBuiltinSceneProgram(BuiltinSceneProgram::DepthResolve); });
            if (program)
                s.depthResolver.Initialize(std::move(program));
            else
                s.pipelinesReady = false;
        }
        for (const auto &pass : s.passes)
            for (const auto &command : pass.fullscreen)
                if (command.pipeline) {
                    command.pipeline->WaitUntilReady();
                    s.pipelinesReady &= command.pipeline->TryPublish();
                }
    }
    RenderViewAccess access;
    access.viewId = s.view.id;
    std::vector<const GraphBufferDesc *> resolvedLiveInputs;
    resolvedLiveInputs.reserve(s.liveBufferInputs.size());
    for (const auto index : s.liveBufferInputs)
        resolvedLiveInputs.push_back(&s.graph->buffers[index]);
    access.admitted = !AppendPendingGraphBufferResults(access, resolvedLiveInputs) && s.pipelinesReady;
    const auto publishesWrite = [&](const rhi::TextureResource *resource) {
        if (!resource)
            return false;
        const auto id = s.program.TextureImports().Find(GraphStorageIdentity(resource->GetTexture()));
        if (!s.program.ResourceAccesses(id).written)
            return false;
        if (std::find(access.writes.begin(), access.writes.end(), resource) == access.writes.end())
            access.writes.push_back(resource);
        return true;
    };
    if (const auto &output = s.viewport.Output()) {
        publishesWrite(output->color.get());
        publishesWrite(output->multisampleColor.get());
        publishesWrite(output->depth.get());
    }
    for (const auto &texture : s.graph->textures) {
        if (texture.role != GraphTextureRole::Persistent)
            continue;
        const auto *resource = s.textures.at(texture.name).get();
        if (publishesWrite(resource))
            continue;
        const auto reads = texture.name == s.graph->outputTexture || texture.name == s.graph->linearOutputTexture ||
                           std::any_of(s.order.begin(), s.order.end(), [&](uint32_t index) {
                               return s.graph->passes[index].ReadsTexture(texture.name);
                           });
        if (reads)
            access.AddTextureRead(resource, texture.requireCurrentWrite);
    }
    for (const auto &read : s.materialReads) {
        const bool live = std::any_of(s.order.begin(), s.order.end(),
                                      [&](uint32_t index) { return s.graph->passes[index].name == read.passName; });
        if (live && !HasLocalGraphTextureProducer(*s.graph, read))
            access.AddTextureRead(read.generation->color.get(), false);
    }
    return access;
}

bool RhiRenderGraph::Apply(std::shared_ptr<const RenderGraphDescription> graph, const rhi::RenderViewContext &view,
                           const ImportTexture &imports, const std::optional<GraphPassDesc> &cameraClear,
                           std::shared_ptr<const rhi::RenderTextureGeneration> output, const glm::vec4 &rect,
                           bool sampleParticleDepth, std::vector<MaterialTextureRead> materialReads,
                           std::shared_ptr<const particle::ParticleViewGraphEmitters> particleEmitters)
{
    auto &s = *m_impl;
    const bool sameAssets =
        !imports || std::all_of(graph->textures.begin(), graph->textures.end(), [&](const auto &texture) {
            if (texture.role != GraphTextureRole::Asset)
                return true;
            const auto current = s.textures.find(texture.name);
            return current != s.textures.end() && current->second == imports(texture);
        });
    const bool samePersistentImports =
        std::all_of(graph->textures.begin(), graph->textures.end(), [&](const auto &texture) {
            if (texture.role != GraphTextureRole::Persistent)
                return true;
            const auto current = s.textures.find(texture.name);
            return current != s.textures.end() && current->second->GetTexture() == ResolveGraphTextureImport(texture);
        });
    const bool sameClear = s.cameraClear.has_value() == cameraClear.has_value() &&
                           (!cameraClear || (s.cameraClear->name == cameraClear->name &&
                                             s.cameraClear->clearColor == cameraClear->clearColor &&
                                             s.cameraClear->clearDepth == cameraClear->clearDepth));
    const bool protectedWrites =
        s.workStorage && std::any_of(s.bufferWrites.begin(), s.bufferWrites.end(), [&](const auto &name) {
            const auto found = s.workStorage->buffers.find(name);
            return found != s.workStorage->buffers.end() && found->second->GetAllocation()->IsReadProtected();
        });
    if (s.graph == graph && s.width == view.width && s.height == view.height && s.view.samples == view.samples &&
        s.view.colorFormat == view.colorFormat && s.view.depthFormat == view.depthFormat &&
        s.view.output == view.output && s.view.color == view.color && s.view.revision == view.revision &&
        s.viewport.Output() == output && s.cameraRect == rect && sameClear && sameAssets && samePersistentImports &&
        s.sampleParticleDepth == sampleParticleDepth && s.materialReads == materialReads &&
        s.particleEmitters == particleEmitters && !protectedWrites) {
        if (cameraClear && s.cameraClearIndex != SIZE_MAX) {
            const std::array<float, 4> color{cameraClear->clearColorR, cameraClear->clearColorG,
                                             cameraClear->clearColorB, cameraClear->clearColorA};
            auto &pass = s.passes[s.cameraClearIndex];
            const auto &raster = s.RasterAttachments(pass);
            if (raster.colors[0].clear != color)
                m_program->UpdateRasterClearColor(pass.rasterPass, color);
            if (raster.depth.clear != cameraClear->clearDepthValue)
                m_program->UpdateRasterClearDepth(pass.rasterPass, cameraClear->clearDepthValue,
                                                  raster.depth.clearStencil);
        }
        return false;
    }
    s.bufferContents.clear();
    if (cameraClear && RequiresGraphBufferProof(*graph)) {
        auto effective = *graph;
        const auto pass = std::find_if(effective.passes.begin(), effective.passes.end(),
                                       [&](const auto &item) { return item.name == cameraClear->name; });
        *pass = *cameraClear;
        if (!ValidateRenderGraphDescription(effective, view, &s.bufferContents))
            throw std::invalid_argument("Invalid render graph publication: " + graph->name);
    } else if (!ValidateRenderGraphDescription(*graph, view, &s.bufferContents)) {
        throw std::invalid_argument("Invalid render graph publication: " + graph->name);
    }
    if (output && FindGraphOutputTextureAlias(*graph, *output)) {
        throw std::invalid_argument(
            "A camera target attachment cannot also be imported as a persistent graph resource");
    }
    if (view.output == rhi::RenderOutputKind::PresentationImage) {
        const auto target = std::find_if(graph->textures.begin(), graph->textures.end(),
                                         [&](const auto &texture) { return texture.name == graph->outputTexture; });
        const auto image = target != graph->textures.end() && imports ? imports(*target) : Texture{};
        if (output || !image || !image->IsValid() || image->GetView() != view.color || !target->IsViewColor() ||
            image->GetFormat() != view.colorFormat ||
            target->EffectiveSamples(static_cast<uint32_t>(view.samples)) != 1)
            throw std::invalid_argument("A presentation graph requires its acquired single-sample color image");
    }
    const bool topologyChanged = !s.graph || (s.graph != graph && !RenderGraphTopologyEquals(*s.graph, *graph));
    // Shader replacement can change implicit view reads, resolved inputs and
    // attachment load operations while the authored pass list stays the same.
    const bool sameFullscreenPrograms =
        s.graph == graph ||
        (!topologyChanged && std::equal(s.graph->passes.begin(), s.graph->passes.end(), graph->passes.begin(),
                                        [](const auto &previous, const auto &current) {
                                            return std::equal(previous.commands.begin(), previous.commands.end(),
                                                              current.commands.begin(),
                                                              [](const auto &lhs, const auto &rhs) {
                                                                  return lhs.fullscreenProgram == rhs.fullscreenProgram;
                                                              });
                                        }));
    const bool canRebindInPlace = sameFullscreenPrograms && s.width == view.width && s.height == view.height &&
                                  s.view.samples == view.samples && s.view.colorFormat == view.colorFormat &&
                                  s.view.depthFormat == view.depthFormat && s.view.output == view.output &&
                                  s.cameraRect == rect && sameClear && sameAssets &&
                                  s.sampleParticleDepth == sampleParticleDepth && s.materialReads == materialReads &&
                                  s.particleEmitters == particleEmitters && !protectedWrites &&
                                  static_cast<bool>(s.viewport.Output()) == static_cast<bool>(output);
    auto nextWork = canRebindInPlace && s.graph == graph ? s.workStorage : s.PrepareWorkBuffers(*graph);
    std::optional<GraphResourceImports> stagedBufferImports;
    std::optional<GraphResourceImports> stagedTextureImports;
    std::vector<Impl::PersistentTextureRebind> persistentUpdates;
    if (canRebindInPlace && s.StageWorkBufferRebind(nextWork, stagedBufferImports) &&
        (samePersistentImports || s.StagePersistentTextureRebind(*graph, persistentUpdates, stagedTextureImports))) {
        if (graph->sourceRevision && graph->sourceRevision != s.graph->sourceRevision)
            s.results.Reset("render graph definition changed");
        if (graph != s.graph)
            ConfigureScreenDirectionalShadow(*graph);
        auto previousGraph = std::move(s.graph);
        const bool outputChanged = s.viewport.Output() != output;
        s.graph = std::move(graph);
        s.materialReads = std::move(materialReads);
        s.view = view;
        s.cameraClear = cameraClear;
        if (outputChanged) {
            s.viewport.Prepare(s.device, "camera/viewport/" + std::to_string(view.id), std::move(output), rect);
            s.cameraTarget = s.viewport.IsPartial() ? s.viewport.Work()->Acquire() : s.viewport.Output();
        }
        if (stagedBufferImports)
            m_program->BufferImports() = std::move(*stagedBufferImports);
        if (stagedTextureImports)
            m_program->TextureImports() = std::move(*stagedTextureImports);
        s.ApplyPersistentTextureRebind(persistentUpdates);
        s.PublishWorkBuffers(std::move(nextWork));
        s.RebindLiveResourcesInPlace(*previousGraph, imports);
        return false;
    }
    const bool resetHistory = s.width != view.width || s.height != view.height || s.viewport.Output() != output ||
                              s.cameraRect != rect || topologyChanged;
    if (topologyChanged || (graph->sourceRevision && graph->sourceRevision != s.graph->sourceRevision))
        s.results.Reset("render graph definition changed");
    s.graph = std::move(graph);
    s.materialReads = std::move(materialReads);
    s.particleEmitters = std::move(particleEmitters);
    s.width = view.width;
    s.height = view.height;
    s.samples = static_cast<uint32_t>(view.samples);
    s.view = view;
    s.cameraClear = cameraClear;
    s.cameraRect = rect;
    s.sampleParticleDepth = sampleParticleDepth;
    s.viewport.Prepare(s.device, "camera/viewport/" + std::to_string(view.id), std::move(output), rect);
    s.cameraTarget = s.viewport.IsPartial() ? s.viewport.Work()->Acquire() : s.viewport.Output();
    s.regionCopier.ClearBindings();
    s.cameraClearIndex = SIZE_MAX;
    s.passes.clear();
    s.textures.clear();
    s.viewAttachments = {};
    s.resolved.clear();
    s.depthResolver.Destroy();
    m_histories->Prepare(s.device, *s.graph, s.width, s.height);
    ConfigureScreenDirectionalShadow(*s.graph);
    PrepareResourceHandoffs(*s.graph);
    if (resetHistory)
        InvalidateHistory();
    for (const auto &description : s.graph->textures) {
        if (description.IsWorldRayPage())
            continue;
        Texture texture = s.CameraAttachment(description);
        if (Impl::IsHistory(description)) {
            const auto &history = s.histories.at(description.temporalKey);
            texture = (description.role == GraphTextureRole::TemporalRead ? history.Read() : history.Write())->color;
        }
        if (!texture && imports)
            texture = imports(description);
        if (!texture && description.role == GraphTextureRole::Persistent) {
            const auto generation = description.AcquireRenderTextureGeneration();
            const auto *attachment = ResolveGraphTextureAttachment(*generation, description.attachment);
            texture = Texture(generation, attachment);
        }
        if (!texture) {
            if (description.role != GraphTextureRole::Transient && description.role != GraphTextureRole::Camera)
                throw std::invalid_argument("Missing imported graph texture: " + description.name);
            if (description.role == GraphTextureRole::Transient)
                continue;
            texture = s.Allocate(description, view);
        }
        if (description.IsViewDepth())
            s.viewAttachments.depth = texture;
        if (description.role == GraphTextureRole::Asset &&
            texture->GetViewDesc().dimension != description.SampledViewDimension()) {
            throw std::invalid_argument("Texture asset '" + description.name +
                                        "' changed dimension after graph creation");
        }
        s.textures.emplace(description.name, std::move(texture));
    }
    s.PublishWorkBuffers(std::move(nextWork));
    s.transientBufferOwners.clear();
    const auto *shadowAtlas = FindViewShadowAtlas(*s.graph);
    s.passes.resize(s.graph->passes.size());
    Impl::FullscreenDeclarations fullscreenDeclarations(s.passes.size());
    s.CompileSchedule(*this, shadowAtlas, m_handoffs, fullscreenDeclarations);
    s.pipelinesReady = s.graph->workBindings.empty();
    if (shadowAtlas) {
        if (const auto texture = s.textures.find(shadowAtlas->name); texture != s.textures.end()) {
            s.viewAttachments.shadowAtlas = texture->second;
            s.viewAttachments.shadowResolution = shadowAtlas->ResolveExtent(s.width, s.height).first;
        }
    }
    s.eventPasses.clear();
    for (const auto index : s.order)
        if (!s.graph->passes[index].events.empty())
            s.eventPasses.push_back(index);
    for (const auto index : s.order)
        if (s.graph->passes[index].type == GraphPassType::Raster)
            s.CompileRaster(index, view, fullscreenDeclarations[index]);
    s.pipelinesReady &= !s.requiresDepthResolve;
    s.PrepareRegionCopies();
    return true;
}

void RhiRenderGraph::UpdateParameters(const std::vector<GraphParameterBlockUpdate> &updates)
{
    auto &s = *m_impl;
    for (const auto &update : updates) {
        for (auto &pass : s.passes) {
            for (auto &command : pass.fullscreen) {
                if (command.parameterBlock != update.id ||
                    (command.parametersUploaded && command.parameterRevision == update.revision))
                    continue;
                for (size_t index = 0; index < command.parameterNames.size(); ++index) {
                    const auto found = std::find_if(update.values.begin(), update.values.end(), [&](const auto &value) {
                        return value.first == command.parameterNames[index];
                    });
                    if (found != update.values.end()) {
                        const auto value = found->second.ConvertTo(command.parameters.values[index].Kind());
                        command.parameters.copies[index].Write(command.parameters.defaults.data(), value.Data());
                    }
                }
                command.parameterRevision = update.revision;
                command.parametersUploaded = true;
            }
        }
    }
}

void RhiRenderGraph::CollectRenderTextureInitializations(rhi::RenderTextureInitializations &pending) const
{
    const auto &s = *m_impl;
    rhi::CollectRenderTextureInitialization(pending, s.viewport.Output());
    m_program->CollectPersistentTextureInitializations(pending);
    for (const auto &read : s.materialReads)
        rhi::CollectRenderTextureInitialization(pending, read.generation);
}

void RhiRenderGraph::Record(const rhi::CommandEncoder &encoder, const FullscreenViewResources &view,
                            const raytracing::RayWorldGeometryBinding &rays,
                            const raytracing::RayWorldMaterialPublication *worldRayMaterials,
                            const RecordRaster &raster, const lighting::ForwardPlusGraphWork *forwardPlus,
                            const SceneMeshVisibilityFrame *meshVisibility,
                            const particle::ParticleViewFrame *particles)
{
    auto &s = *m_impl;
    if (s.particleEmitters && !particles)
        throw std::logic_error("Particle graph passes require the current view's particle constants");
    Impl::FrameBuffers frameBuffers{};
    frameBuffers[static_cast<size_t>(GraphFrameBuffer::ViewLights)] = view.canonicalLights;
    frameBuffers[static_cast<size_t>(GraphFrameBuffer::WorldSurfaces)] = view.worldSurfaces;
    const auto bindBuffer = [&](GraphFrameBuffer source, const rhi::BufferResource &buffer) {
        frameBuffers[static_cast<size_t>(source)] = {0, rhi::BindingType::StorageBuffer, buffer.GetBuffer(), 0,
                                                     buffer.GetByteSize()};
    };
    if (rays.buffer) {
        bindBuffer(GraphFrameBuffer::WorldRayGeometry, *rays.buffer);
        bindBuffer(GraphFrameBuffer::WorldRayMeshes, *rays.meshes);
    }
    if (worldRayMaterials)
        bindBuffer(GraphFrameBuffer::WorldRayLitMaterials, *worldRayMaterials->materials);

    GraphFrameTransitions layouts(s.device, encoder);
    Impl::LightGridBindings gridBuffers{};
    if (forwardPlus && forwardPlus->grid)
        gridBuffers = forwardPlus->grid->GraphBindings(forwardPlus->frameIndex, view.canonicalLights.byteSize);
    const auto finalOutput = Output();
    const bool presents = s.view.output == rhi::RenderOutputKind::PresentationImage;
    if (presents) {
        // The acquire semaphore orders the first layout transition, even when old pixels are discarded.
        const rhi::TextureBarrier acquire{finalOutput->GetTexture(), rhi::TextureAspect::Color,
                                          rhi::TextureLayout::Undefined, rhi::TextureLayout::ColorAttachment,
                                          rhi::PipelineStage::ColorOutput};
        encoder.TransitionTextures(&acquire, 1);
        layouts.Seed(finalOutput, rhi::TextureLayout::ColorAttachment);
    }
    if (const auto &out = s.viewport.Output()) {
        layouts.Seed(out->color, Impl::PersistentAttachmentHandoffLayout(*out->color, rhi::SampleCount::One, false));
        if (out->multisampleColor)
            layouts.Seed(out->multisampleColor, Impl::PersistentAttachmentHandoffLayout(
                                                    *out->multisampleColor, out->description.samples, false));
        if (out->depth)
            layouts.Seed(out->depth, Impl::PersistentAttachmentHandoffLayout(*out->depth, out->description.samples,
                                                                             out->description.sampledDepth));
    }
    if (s.viewport.IsPartial() && s.cameraTarget) {
        layouts.Seed(s.cameraTarget->color, rhi::TextureLayout::Undefined);
        if (s.cameraTarget->multisampleColor)
            layouts.Seed(s.cameraTarget->multisampleColor, rhi::TextureLayout::Undefined);
        if (s.cameraTarget->depth)
            layouts.Seed(s.cameraTarget->depth, rhi::TextureLayout::Undefined);
    }
    if (worldRayMaterials) {
        for (const auto &page : worldRayMaterials->pages)
            if (page && page->IsValid())
                layouts.Seed(page->GetTexture(), rhi::TextureLayout::ShaderReadOnly);
    }
    for (const auto &description : s.graph->textures) {
        if (description.IsWorldRayPage())
            continue;
        const auto found = s.textures.find(description.name);
        if (found == s.textures.end() || !found->second)
            continue;
        if (description.role == GraphTextureRole::Asset) {
            layouts.Seed(found->second, rhi::TextureLayout::ShaderReadOnly);
        } else if (description.role == GraphTextureRole::Transient) {
            layouts.Seed(found->second, rhi::TextureLayout::Undefined);
        }
    }
    for (const auto &handoff : m_handoffs.textures)
        if (!handoff.temporal)
            layouts.Seed(s.textures.at(handoff.name), handoff.layout);
    for (const auto &[resName, resTex] : s.resolved)
        layouts.Seed(resTex, rhi::TextureLayout::Undefined);

    s.fullscreen.ResetPool();
    s.RecordHistoryBindings(encoder, layouts);
    const auto accessBindings = s.BindAccesses(layouts, frameBuffers, gridBuffers, meshVisibility, worldRayMaterials,
                                               particles ? particles->cullingMask : 0);

    Impl::ViewRecording frame{view, frameBuffers, raster, worldRayMaterials, forwardPlus, meshVisibility, particles};
    Impl::ViewGraphRecording recording{encoder, frame, layouts, accessBindings};
    RecordPreparedOnQueue(recording, rhi::QueueRole::Graphics);
}

void RhiRenderGraph::PrepareWorkReads(const GraphWorkViewBuffers &view, const raytracing::RayWorldGeometryBinding &rays,
                                      const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials)
{
    auto &s = *m_impl;
    if (!s.workStorage)
        return;
    const std::array geometry{rays.buffer, rays.meshes};
    if (!s.workReads.layout)
        s.workReads.layout = MakeGraphWorkReadLayout(*s.graph, *s.workStorage, s.liveWork, s.histories);
    if (s.workGeometry != geometry || s.workMaterials != materials)
        (void)s.workReads.ClearSnapshots();
    const auto &layout = *s.workReads.layout;
    GraphWorkViewBuffers buffers;
    if (layout.usesViewLights) {
        buffers.lights = view.lights;
        buffers.lightBytes = view.lightBytes;
    }
    if (layout.usesWorldSurfaces)
        buffers.surfaces = view.surfaces;
    if (auto cached = s.workReads.Select(buffers)) {
        s.workStorage = std::move(cached);
        return;
    }

    auto next = std::make_shared<RenderGraphWorkStorage>(*s.workStorage);
    auto publications = GraphWorkReadPublications(*s.graph, buffers, geometry, materials);
    next->usesTemporalTextures = !layout.histories.empty();
    for (const auto *texture : layout.textures) {
        if (texture->IsTemporalHistory()) {
            PublishGraphWorkHistoryTexture(publications, *texture, s.histories.at(texture->temporalKey));
            continue;
        }
        const auto &owner = s.textures.at(texture->name);
        PublishGraphWorkTexture(publications, texture->name, s.device, owner->GetViewDesc(), owner->GetView(),
                                owner->GetSampler(), owner);
    }
    if (!BindRenderGraphWorkReads(*s.graph, *next, publications, s.liveWork))
        throw std::logic_error("Graph compute requires its acquired graph read publications");
    s.workGeometry = geometry;
    s.workMaterials = materials;
    s.workStorage = std::move(next);
    s.workReads.Store(s.workStorage);
}

std::shared_ptr<void> RhiRenderGraph::RetainWorkStorage() const
{
    return m_impl->workStorage;
}

std::shared_ptr<GraphBufferCapture> RhiRenderGraph::CaptureBuffer(const std::string &name)
{
    if (!m_impl->graph)
        throw std::invalid_argument("The selected view has not prepared a render graph");
    return m_impl->results.CaptureBuffer(*m_impl->graph, m_impl->view.id, name);
}

std::shared_ptr<GraphFramePublication>
RhiRenderGraph::PreparePublication(const GraphEventInterests &interests,
                                   const std::function<std::shared_ptr<GraphEventViewSample>()> &sample)
{
    auto &s = *m_impl;
    if (!s.workStorage && s.eventPasses.empty())
        return {};
    const RenderGraphWorkStorage empty;
    return s.results.Prepare(*s.graph, s.workStorage ? *s.workStorage : empty, s.bufferContents, s.bufferWrites,
                             s.eventPasses, interests, s.view.id, s.historyEpoch, sample);
}

void RhiRenderGraph::AcceptHistory()
{
    ++m_impl->acceptedSampleIndex;
    m_impl->rayHistoryWorld.Accept();
    m_impl->historyReset = false;
    m_histories->Accept();
}

void RhiRenderGraph::UpdateRayHistory(const RenderWorldFrame &world, const raytracing::RayWorldGeometryBinding &rays,
                                      const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials)
{
    raytracing::InvalidateRayHistories(m_impl->histories, m_impl->rayHistoryWorld.Update(world, rays, materials));
}

uint32_t RhiRenderGraph::RayViewFlags() const noexcept
{
    return m_impl->rayHistoryWorld.ViewFlags();
}

uint32_t RhiRenderGraph::AcceptedSampleIndex() const noexcept
{
    return m_impl->acceptedSampleIndex;
}

uint32_t RhiRenderGraph::AcceptedRayGeometry() const noexcept
{
    return m_impl->rayHistoryWorld.AcceptedGeometry();
}

void RhiRenderGraph::InvalidateHistory() noexcept
{
    if (!m_impl->historyReset) {
        ++m_impl->historyEpoch;
        m_impl->historyReset = true;
    }
    for (auto &[key, history] : m_impl->histories)
        history.Invalidate();
}

const RenderGraphDescription &RhiRenderGraph::Description() const noexcept
{
    return *m_impl->graph;
}

const rhi::RenderViewContext &RhiRenderGraph::GetRenderViewContext() const noexcept
{
    return m_impl->view;
}

RhiRenderGraph::Texture RhiRenderGraph::GetTexture(const std::string &name) const
{
    return m_impl->textures.at(name);
}

const RhiRenderGraph::ViewAttachments &RhiRenderGraph::GetViewAttachments() const noexcept
{
    return m_impl->viewAttachments;
}

RhiRenderGraph::Texture RhiRenderGraph::Output() const
{
    const auto found = m_impl->resolved.find(m_impl->graph->outputTexture);
    if (found != m_impl->resolved.end())
        return found->second;
    return GetTexture(m_impl->graph->outputTexture);
}

const std::vector<uint32_t> &RhiRenderGraph::ExecutionOrder() const noexcept
{
    return m_impl->order;
}

const MaterialPassPipelineDescriptor &RhiRenderGraph::GetMaterialPass(uint32_t pass) const
{
    return m_impl->passes.at(pass).material;
}

const rhi::TextureResource *RhiRenderGraph::GetParticleDepth(uint32_t pass) const
{
    return m_impl->passes.at(pass).particleDepth.get();
}

} // namespace infernux
