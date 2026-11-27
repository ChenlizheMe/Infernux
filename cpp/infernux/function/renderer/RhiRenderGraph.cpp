#include "RhiRenderGraph.h"

#include "MaterialPassPipeline.h"
#include "RenderGraphFullscreen.h"
#include "RenderGraphRegionCopy.h"
#include "RenderGraphSchedule.h"
#include "RenderGraphTemporalHistory.h"
#include "RenderGraphTransfer.h"
#include "RenderGraphWork.h"
#include "SceneDepthResolver.h"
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

#include <algorithm>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace infernux
{

struct RhiRenderGraph::Impl
{
    struct Fullscreen
    {
        FullscreenPipelineEntry pipeline;
        FullscreenParameters parameters;
        std::vector<FullscreenResourceInput> inputs;
        struct FrameBufferInput
        {
            uint32_t index;
            const GraphBufferDesc *buffer;
            FullscreenBufferLayout layout;
        };
        std::vector<FrameBufferInput> frameBufferInputs;
        std::vector<std::pair<uint32_t, raytracing::RayTexturePageClass>> worldRayPageInputs;
        struct HistoryInput
        {
            uint32_t index;
            const GraphTextureDesc *texture;
        };
        std::vector<HistoryInput> historyInputs;
        std::vector<std::string> parameterNames;
        std::string parameterBlock;
        uint64_t parameterRevision = 0;
        bool parametersUploaded = false;
    };

    struct Pass
    {
        rhi::RasterPassDescription raster;
        MaterialPassPipelineDescriptor material;
        std::optional<GraphTransferPlan> transfer;
        std::vector<Fullscreen> fullscreen;
        std::vector<std::string> resolvedInputs;
        std::vector<std::string> resolves;
        std::vector<std::pair<int, std::string>> historyColors;
        std::string historyResolve;
        Texture particleDepth;
        std::string sunShadowMask;
    };

    struct Step
    {
        uint32_t pass;
        uint32_t dispatch = UINT32_MAX;
    };

    rhi::Device &device;
    rhi::ComputeHost *computeHost;
    FullscreenRenderer fullscreen;
    RenderGraphRegionCopier regionCopier;
    std::shared_ptr<const RenderGraphDescription> graph;
    std::vector<MaterialTextureRead> materialReads;
    std::unordered_map<std::string, Texture> textures;
    std::unordered_map<std::string, Texture> resolved;
    ViewAttachments viewAttachments;
    std::unordered_map<std::string, GraphTemporalHistory> histories;
    raytracing::RayHistoryWorldState rayHistoryWorld;
    std::shared_ptr<RenderGraphWorkStorage> workStorage;
    GraphWorkSchedule liveWork;
    bool workReadsPrepared = false;
    std::array<std::shared_ptr<const rhi::BufferResource>, 2> workGeometry;
    std::shared_ptr<const raytracing::RayWorldMaterialPublication> workMaterials;
    RenderGraphResults results;
    uint64_t historyEpoch = 0;
    uint32_t acceptedSampleIndex = 0;
    bool historyReset = true;
    std::vector<uint32_t> eventPasses;
    std::vector<const GraphBufferDesc *> liveBufferInputs;
    GraphBufferContents bufferContents;
    std::unordered_set<std::string> bufferWrites;
    std::unordered_map<std::string, std::shared_ptr<rhi::BufferResource>> transientBuffers;
    std::vector<Pass> passes;
    std::vector<uint32_t> order;
    std::vector<Step> execution;
    std::unordered_map<std::string, rhi::RasterPassDescription> colorResolves;
    std::vector<std::string> finalResolves;
    std::shared_ptr<const SceneDepthResolveProgram> depthProgram;
    SceneDepthResolver depthResolver;
    rhi::RenderViewContext view;
    std::optional<GraphPassDesc> cameraClear;
    rhi::CameraViewportTarget viewport;
    std::shared_ptr<const rhi::RenderTextureGeneration> cameraTarget;
    glm::vec4 cameraRect{0, 0, 1, 1};
    bool sampleParticleDepth = false;
    size_t cameraClearIndex = SIZE_MAX;
    uint32_t width = 0, height = 0, samples = 0;

    Impl(rhi::Device &rhi, std::shared_ptr<FullscreenRendererHost> host, rhi::ComputeHost *compute,
         std::shared_ptr<FullscreenPipelineCache> pipelines)
        : device(rhi), computeHost(compute), regionCopier(rhi)
    {
        fullscreen.Initialize(std::move(host), std::move(pipelines));
    }

    Texture Allocate(const GraphTextureDesc &source, const rhi::RenderViewContext &viewContext, bool storage = false)
    {
        rhi::TextureDesc description;
        const auto extent = source.ResolveExtent(width, height);
        description.width = extent.first;
        description.height = extent.second;
        description.format = source.EffectiveFormat(viewContext);
        description.samples = static_cast<rhi::SampleCount>(source.EffectiveSamples(samples));
        description.usage = rhi::TextureUsageFlags::Sampled |
                            (source.IsDepth() ? rhi::TextureUsageFlags::DepthStencilAttachment
                                              : rhi::TextureUsageFlags::ColorAttachment);
        if (storage)
            description.usage = description.usage | rhi::TextureUsageFlags::Storage;
        if (description.samples == rhi::SampleCount::One) {
            description.usage = description.usage | rhi::TextureUsageFlags::TransferSource |
                                rhi::TextureUsageFlags::TransferDestination;
        }
        auto image = device.CreateTexture(description);
        if (!image.IsValid())
            throw std::runtime_error("Graph texture allocation failed: " + source.name);
        rhi::TextureViewDesc imageView;
        imageView.texture = image;
        imageView.format = description.format;
        imageView.aspect = source.IsDepth() ? rhi::TextureAspect::Depth : rhi::TextureAspect::Color;
        rhi::SamplerDesc sampler;
        sampler.addressU = sampler.addressV = sampler.addressW = rhi::AddressMode::ClampToEdge;
        sampler.minFilter = sampler.magFilter = sampler.mipFilter =
            storage || source.IsDepth() || rhi::IsIntegerFormat(description.format) ? rhi::FilterMode::Nearest
                                                                                    : rhi::FilterMode::Linear;
        return std::make_shared<rhi::TextureResource>(
            device, image, device.CreateTextureView(imageView), device.CreateSampler(sampler),
            rhi::GetPixelFormatLayout(description.format).RowBytes(description.width) * description.height *
                static_cast<uint32_t>(description.samples),
            description.format, imageView);
    }

    Texture SampledTexture(const std::string &name, bool rawSamples, const rhi::RenderViewContext &viewContext)
    {
        const auto &source = TextureDescription(name);
        if (!source.NeedsSampleResolve(samples, rawSamples, source.EffectiveFormat(viewContext)))
            return textures.at(name);
        auto &texture = resolved[name];
        if (!texture) {
            auto single = source;
            single.samples = 1;
            if (source.IsDepth()) {
                single.role = GraphTextureRole::Transient;
                single.format = rhi::PixelFormat::R32SFloat;
                if (!depthProgram) {
                    depthProgram = SceneDepthResolver::CreateProgram(
                        device, LoadBuiltinSceneProgram(BuiltinSceneProgram::DepthResolve));
                }
                if (!depthResolver.IsValid())
                    depthResolver.Initialize(depthProgram);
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

    static bool IsHistory(const GraphTextureDesc &texture) noexcept
    {
        return texture.role == GraphTextureRole::TemporalRead || texture.role == GraphTextureRole::TemporalWrite;
    }

    void RecordHistoryBindings(const rhi::CommandEncoder &encoder)
    {
        if (histories.empty())
            return;
        for (const auto &[key, history] : histories) {
            auto read = history.Read();
            textures.at(history.readName) = read->color;
            textures.at(history.writeName) = history.Write()->color;
            if (history.valid)
                continue;
            rhi::RasterPassDescription init{};
            init.width = history.width;
            init.height = history.height;
            init.colorCount = 1;
            init.colors[0].view = read->color->GetView();
            init.colors[0].format = read->color->GetFormat();
            init.colors[0].load = rhi::AttachmentLoad::Clear;
            encoder.RasterPass(init, "InitTemporalHistory", [](const rhi::GraphicsCommandEncoder &) {});
        }
        for (const auto index : order) {
            auto &pass = passes[index];
            if (pass.historyColors.empty() && pass.historyResolve.empty())
                continue;
            for (const auto &[slot, name] : pass.historyColors)
                pass.raster.colors[slot].view = textures.at(name)->GetView();
            if (!pass.historyResolve.empty())
                pass.raster.colors[0].resolve = textures.at(pass.historyResolve)->GetView();
        }
    }

    rhi::BufferHandle GetBuffer(const std::string &name) const
    {
        const auto owner = workStorage->buffers.find(name);
        return owner != workStorage->buffers.end() ? owner->second->GetBuffer()
                                                   : transientBuffers.at(name)->GetBuffer();
    }

    void PrepareBuffers()
    {
        workReadsPrepared = false;
        workGeometry = {};
        workMaterials.reset();
        if (graph->workBindings.empty() && std::all_of(graph->buffers.begin(), graph->buffers.end(),
                        [](const auto &buffer) { return buffer.HasFrameBuffer(); })) {
            workStorage.reset();
            transientBuffers.clear();
            bufferWrites.clear();
            return;
        }
        if (!computeHost)
            throw std::logic_error("A graph with buffers requires the renderer's compute host");
        const RenderGraphWorkStorage empty;
        auto next = PrepareRenderGraphWork(*computeHost, *graph, workStorage ? *workStorage : empty);
        if (!next)
            throw std::runtime_error("Could not allocate graph work storage");
        workStorage = std::make_shared<RenderGraphWorkStorage>(std::move(*next));
        workStorage->Publish();
        bufferWrites = FindGraphBufferWrites(*graph);
        transientBuffers.clear();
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

    void CompileSchedule(const GraphTextureDesc *shadowAtlas)
    {
        RenderGraphIdentitySource identity;
        std::unordered_map<std::string, uint32_t> resources;
        std::vector<GraphResourceHandle> versions;
        const auto newResource = [&]() {
            const auto id = static_cast<uint32_t>(versions.size());
            versions.push_back({identity.Current(), id, 0});
            return id;
        };
        std::unordered_map<rhi::TextureHandle, uint32_t, rhi::HandleHash<rhi::TextureTag>> imageIds;
        std::unordered_map<rhi::BufferHandle, uint32_t, rhi::HandleHash<rhi::BufferTag>> bufferIds;
        std::unordered_set<uint32_t> exports;
        std::unordered_map<std::string_view, const GraphBufferDesc *> inputs;
        const auto resourceId = [&](auto &ids, auto handle) {
            const auto existing = ids.find(handle);
            if (existing != ids.end())
                return existing->second;
            return ids.emplace(handle, newResource()).first->second;
        };
        for (const auto &texture : graph->textures) {
            const auto imported = textures.find(texture.name);
            const auto id = imported == textures.end() ? newResource()
                                                       : resourceId(imageIds, imported->second->GetTexture());
            resources.emplace(texture.name, id);
            if (texture.role == GraphTextureRole::Persistent || texture.role == GraphTextureRole::TemporalWrite ||
                texture.IsViewAttachment())
                exports.insert(id);
        }
        for (const auto &buffer : graph->buffers) {
            const auto id = buffer.HasFrameBuffer() || IsTransientBuffer(buffer)
                                ? newResource()
                                : resourceId(bufferIds, GetBuffer(buffer.name));
            resources.emplace(buffer.name, id);
            if (buffer.exportLayout)
                exports.insert(id);
            const auto &storage = ResolveGraphBufferStorage(*graph, buffer);
            if (storage.input)
                inputs.emplace(buffer.name, &storage);
        }

        std::vector<GraphSchedulePass> declarations;
        std::vector<Step> steps;
        std::unordered_map<std::string_view, std::vector<uint32_t>> materialDependencies;
        for (const auto &read : materialReads) {
            const auto resource = imageIds.find(read.generation->color->GetTexture());
            if (resource != imageIds.end())
                materialDependencies[read.passName].push_back(resource->second);
        }
        std::vector<std::vector<const GraphBufferDesc *>> inputReads;
        liveBufferInputs.clear();
        const auto addInput = [&](const std::string &name, auto &reads) {
            if (const auto found = inputs.find(name); found != inputs.end())
                reads.push_back(found->second);
        };
        for (const auto &buffer : graph->buffers)
            if (buffer.exportLayout)
                addInput(buffer.name, liveBufferInputs);
        auto sunMasks = ResolveGraphSunShadowMasks(*graph);
        const auto declare = [&](uint32_t index, uint32_t dispatchIndex, const GraphWorkDispatchUse *dispatch) {
            const auto &source = EffectivePass(index);
            const auto *command = source.PrimaryCommand();
            steps.push_back({index, dispatchIndex});
            auto &pass = declarations.emplace_back();
            auto &stepInputs = inputReads.emplace_back();
            pass.sideEffect = source.sideEffect;
            auto &transfer = passes[index].transfer;
            if (command && source.type == GraphPassType::Copy)
                transfer = PrepareGraphTransfer(*graph, *command, view);
            const std::string_view discard =
                transfer && transfer->overwritesDestination ? command->destinationResource : std::string_view{};
            std::unordered_map<uint32_t, bool> writes;
            const auto read = [&](const std::string &name) {
                pass.reads.push_back({versions[resources.at(name)]});
                addInput(name, stepInputs);
            };
            const auto write = [&](const std::string &name, bool retain) {
                const auto id = resources.at(name);
                auto [entry, inserted] = writes.try_emplace(id, retain);
                entry->second |= retain;
            };
            if (dispatch) {
                for (const auto &texture : dispatch->textures) {
                    if (texture.Reads())
                        read(texture.resource);
                    if (texture.storageWrite)
                        write(texture.resource, true);
                }
                for (const auto &use : dispatch->buffers) {
                    if (use.Reads())
                        read(use.resource);
                    if (use.Has(GraphWorkBufferAccess::StorageWrite))
                        write(use.resource, true);
                }
            } else {
                auto &sunMask = passes[index].sunShadowMask;
                sunMask = std::move(sunMasks[index]);
                for (const auto &name : source.readTextures)
                    read(name);
                if (const auto accesses = materialDependencies.find(source.name);
                    accesses != materialDependencies.end()) {
                    for (const auto id : accesses->second)
                        pass.reads.push_back({versions[id]});
                }
                if (!sunMask.empty() && !source.ReadsTexture(sunMask))
                    read(sunMask);
                const auto area = ResolveGraphPassExtent(*graph, source, width, height);
                const auto retainAttachment = [&](const std::string &name, bool replacesContents) {
                    return !GraphOverwritesAttachment(replacesContents, area,
                                                      TextureDescription(name).ResolveExtent(width, height));
                };
                for (const auto &[slot, name] : source.writeColors)
                    write(name, retainAttachment(name, source.clearColor || GraphFullscreenReplacesColor(command)));
                if (!source.writeDepth.empty())
                    write(source.writeDepth, retainAttachment(source.writeDepth, source.clearDepth));
                if (!source.resolveColor.empty())
                    write(source.resolveColor, retainAttachment(source.resolveColor, true));
                for (const auto &access : source.bufferAccesses) {
                    if (access.type == GraphBufferAccessType::StorageWrite ||
                        access.type == GraphBufferAccessType::TransferWrite)
                        write(access.resource, access.resource != discard);
                    else
                        read(access.resource);
                }
                if (command) {
                    if (shadowAtlas && ReadsViewShadow(*command))
                        read(shadowAtlas->name);
                    for (const auto &[name, resource] : command->inputBindings)
                        read(resource);
                    if (!command->sourceResource.empty())
                        read(command->sourceResource);
                    if (!command->destinationResource.empty())
                        write(command->destinationResource, command->destinationResource != discard);
                }
            }
            for (const auto &[id, retain] : writes) {
                auto &version = versions[id];
                pass.reads.push_back({version, retain});
                ++version.version;
                pass.writes.push_back(version);
                pass.externalWrite |= exports.count(id) != 0;
            }
        };
        for (uint32_t index = 0; index < graph->passes.size(); ++index) {
            const auto &source = EffectivePass(index);
            const auto *command = source.PrimaryCommand();
            if (command && command->type == GraphCommandType::ComputeWork) {
                const auto &dispatches = *workStorage->passUses.at(source.name);
                for (uint32_t dispatch = 0; dispatch < dispatches.size(); ++dispatch)
                    declare(index, dispatch, &dispatches[dispatch]);
            } else {
                declare(index, UINT32_MAX, nullptr);
            }
        }
        auto schedule = CompileRenderGraphSchedule(declarations, versions[resources.at(graph->outputTexture)]);
        if (!schedule.unresolved.empty())
            throw std::invalid_argument("Render graph contains a dependency cycle: " + graph->name);
        execution.clear();
        execution.reserve(schedule.order.size());
        liveWork.assign(graph->passes.size(), {});
        for (const auto index : schedule.order) {
            const auto step = steps[index];
            execution.push_back(step);
            if (step.dispatch != UINT32_MAX)
                liveWork[step.pass].push_back(step.dispatch);
        }
        order.clear();
        std::vector<bool> seen(graph->passes.size());
        for (auto step = execution.rbegin(); step != execution.rend(); ++step) {
            if (!seen[step->pass]) {
                seen[step->pass] = true;
                order.push_back(step->pass);
            }
        }
        std::reverse(order.begin(), order.end());
        const auto lifetimes = FindRenderGraphLifetimes(declarations, schedule.order, versions.size());
        AllocateFrameImages(resources, lifetimes, shadowAtlas);
        AllocateFrameBuffers(resources, lifetimes);
        for (const auto index : schedule.order)
            for (const auto *input : inputReads[index])
                if (std::find(liveBufferInputs.begin(), liveBufferInputs.end(), input) == liveBufferInputs.end())
                    liveBufferInputs.push_back(input);
    }

    void AllocateFrameImages(const std::unordered_map<std::string, uint32_t> &ids,
                             const std::vector<GraphResourceLifetime> &lifetimes, const GraphTextureDesc *shadowAtlas)
    {
        const auto &descriptions = graph->textures;
        std::unordered_set<std::string_view> storageTextures;
        for (const auto &step : execution) {
            if (step.dispatch == UINT32_MAX)
                continue;
            const auto &use = workStorage->passUses.at(graph->passes[step.pass].name)->at(step.dispatch);
            for (const auto &texture : use.textures)
                if (texture.storageRead || texture.storageWrite)
                    storageTextures.insert(texture.resource);
        }
        std::vector<GraphTransientAllocation> candidates;
        for (uint32_t index = 0; index < descriptions.size(); ++index) {
            const auto &texture = descriptions[index];
            const auto &lifetime = lifetimes[ids.at(texture.name)];
            if (textures.count(texture.name) || texture.role != GraphTextureRole::Transient || &texture == shadowAtlas ||
                texture.name == graph->outputTexture || lifetime.first == UINT32_MAX || lifetime.firstUseReadsContents)
                continue;
            const auto passIndex = execution[lifetime.first].pass;
            const auto &pass = EffectivePass(passIndex);
            if (pass.type != GraphPassType::Raster)
                continue;
            const auto extent = texture.ResolveExtent(width, height);
            const bool clearsColor = pass.clearColor || GraphFullscreenReplacesColor(pass.PrimaryCommand());
            const bool clearsAttachment =
                (pass.clearDepth && pass.writeDepth == texture.name) ||
                (clearsColor && std::any_of(pass.writeColors.begin(), pass.writeColors.end(),
                                            [&](const auto &color) { return color.second == texture.name; }));
            const auto area = ResolveGraphPassExtent(*graph, pass, width, height);
            const bool fullyOverwritten = GraphOverwritesAttachment(clearsAttachment, area, extent);
            if (fullyOverwritten) {
                candidates.push_back({index,
                                      lifetime.first,
                                      lifetime.last,
                                      {static_cast<uint32_t>(texture.EffectiveFormat(view)), extent.first,
                                       extent.second, texture.EffectiveSamples(samples),
                                       static_cast<uint32_t>(texture.IsDepth()) |
                                           (static_cast<uint32_t>(storageTextures.count(texture.name)) << 1)}});
                if (GraphCanDiscardAttachmentStore(lifetime.first, lifetime.last, lifetime.first, fullyOverwritten,
                                                   true)) {
                    auto &raster = passes[passIndex].raster;
                    if (pass.writeDepth == texture.name)
                        raster.depth.store = rhi::AttachmentStore::Discard;
                    for (const auto &[slot, color] : pass.writeColors)
                        if (color == texture.name)
                            raster.colors[slot].store = rhi::AttachmentStore::Discard;
                }
            }
        }
        const auto owners = PlanRenderGraphTransientAllocations(std::move(candidates), descriptions.size());
        for (uint32_t index = 0; index < descriptions.size(); ++index) {
            const auto &texture = descriptions[index];
            const bool used =
                lifetimes[ids.at(texture.name)].first != UINT32_MAX || texture.name == graph->outputTexture;
            if (used && owners[index] == index && !texture.IsWorldRayPage() && !textures.count(texture.name))
                textures.emplace(texture.name, Allocate(texture, view, storageTextures.count(texture.name) != 0));
        }
        for (uint32_t index = 0; index < descriptions.size(); ++index)
            if (owners[index] != index)
                textures.emplace(descriptions[index].name, textures.at(descriptions[owners[index]].name));
    }

    void AllocateFrameBuffers(const std::unordered_map<std::string, uint32_t> &ids,
                              const std::vector<GraphResourceLifetime> &lifetimes)
    {
        const auto &buffers = graph->buffers;
        std::vector<uint32_t> live;
        std::vector<GraphTransientAllocation> candidates;
        for (uint32_t index = 0; index < buffers.size(); ++index) {
            const auto &buffer = buffers[index];
            const auto &lifetime = lifetimes[ids.at(buffer.name)];
            if (!IsTransientBuffer(buffer) || lifetime.first == UINT32_MAX)
                continue;
            live.push_back(index);
            const auto first = execution[lifetime.first].pass;
            const auto &transfer = passes[first].transfer;
            if (!lifetime.firstUseReadsContents && !buffer.exportLayout && transfer &&
                transfer->overwritesDestination &&
                EffectivePass(first).PrimaryCommand()->destinationResource == buffer.name) {
                candidates.push_back({index, lifetime.first, lifetime.last, {buffer.byteSize, buffer.usage, 0, 0, 0}});
            }
        }

        const auto owners = PlanRenderGraphTransientAllocations(std::move(candidates), buffers.size());
        for (const auto index : live) {
            if (owners[index] != index)
                continue;
            const auto &buffer = buffers[index];
            const auto handle =
                device.CreateBuffer({buffer.byteSize, static_cast<rhi::BufferUsageFlags>(buffer.usage)});
            if (!handle.IsValid())
                throw std::runtime_error("Could not allocate graph buffer: " + buffer.name);
            transientBuffers.emplace(buffer.name,
                                     std::make_shared<rhi::BufferResource>(device, handle, buffer.byteSize));
        }
        for (const auto index : live)
            if (owners[index] != index)
                transientBuffers.emplace(buffers[index].name, transientBuffers.at(buffers[owners[index]].name));
    }

    void CompileRaster(size_t index, const rhi::RenderViewContext &viewContext)
    {
        const auto &source = EffectivePass(index);
        if (cameraClear && cameraClear->name == source.name)
            cameraClearIndex = index;
        auto &pass = passes[index];
        const auto extent = ResolveGraphPassExtent(*graph, source, width, height);
        pass.raster.width = extent.first;
        pass.raster.height = extent.second;
        const bool clearsColor = source.clearColor || GraphFullscreenReplacesColor(source.PrimaryCommand());
        for (const auto &[slot, name] : source.writeColors) {
            const auto &texture = textures.at(name);
            auto &attachment = pass.raster.colors[slot];
            attachment.view = texture->GetView();
            attachment.format = texture->GetFormat();
            attachment.load = clearsColor ? rhi::AttachmentLoad::Clear : rhi::AttachmentLoad::Load;
            if (source.clearColor)
                attachment.clear = {source.clearColorR, source.clearColorG, source.clearColorB, source.clearColorA};
            pass.raster.colorCount = std::max(pass.raster.colorCount, static_cast<uint32_t>(slot + 1));
            if (IsHistory(TextureDescription(name)))
                pass.historyColors.emplace_back(slot, name);
        }
        if (!source.resolveColor.empty()) {
            pass.raster.colors[0].resolve = textures.at(source.resolveColor)->GetView();
            if (IsHistory(TextureDescription(source.resolveColor)))
                pass.historyResolve = source.resolveColor;
        }
        const auto *readOnlyDepth = ResolveGraphReadOnlyDepth(*graph, source);
        const auto &depth = readOnlyDepth ? readOnlyDepth->name : source.writeDepth;
        pass.raster.depth.readOnly = readOnlyDepth != nullptr;
        if (!depth.empty()) {
            const auto &texture = textures.at(depth);
            auto &attachment = pass.raster.depth;
            attachment.view = texture->GetView();
            attachment.format = texture->GetFormat();
            attachment.load = source.clearDepth ? rhi::AttachmentLoad::Clear : rhi::AttachmentLoad::Load;
            attachment.clear = source.clearDepthValue;
        }
        const auto &materialPass = pass.material = ResolveMaterialPass(*graph, source, viewContext);
        const auto *draw = source.PrimaryCommand();
        if (sampleParticleDepth && readOnlyDepth && draw && draw->type == GraphCommandType::DrawRenderers &&
            (draw->shaderTarget == ShaderCompileTarget::Forward || IsForwardPlusMaterialPass(draw->shaderTarget))) {
            pass.particleDepth = SampledTexture(depth, false, viewContext);
            if (resolved.count(depth))
                pass.resolvedInputs.push_back(depth);
        }
        pass.fullscreen.resize(source.commands.size());
        for (size_t commandIndex = 0; commandIndex < source.commands.size(); ++commandIndex) {
            const auto &command = source.commands[commandIndex];
            if (command.type != GraphCommandType::FullscreenQuad)
                continue;
            auto &prepared = pass.fullscreen[commandIndex];
            auto program =
                command.fullscreenProgram ? command.fullscreenProgram : fullscreen.AcquireProgram(command.shaderName);
            if (!program)
                throw std::invalid_argument("Fullscreen asset is unavailable: " + command.shaderName);
            prepared.parameters = FullscreenRenderer::PrepareParameters(*program, command.parameters);
            const auto inputs = PrepareGraphFullscreenInputs(*graph, source, command, *program, prepared.parameters);
            prepared.pipeline = fullscreen.EnsurePipeline(
                GraphFullscreenPipelineKey(source, command, materialPass, std::move(program)));
            prepared.parameterBlock = command.parameterBlock;
            for (const auto &[name, value] : command.parameters)
                prepared.parameterNames.push_back(name);
            prepared.inputs.reserve(inputs.size());
            for (const auto &sourceInput : inputs) {
                if (const auto *buffer = sourceInput.buffer) {
                    FullscreenResourceInput input;
                    if (buffer->HasFrameBuffer()) {
                        prepared.frameBufferInputs.push_back(
                            {static_cast<uint32_t>(prepared.inputs.size()), buffer, sourceInput.bufferLayout});
                    } else {
                        const auto range =
                            sourceInput.bufferLayout.BindRange(*buffer, buffer->byteSize, device.GetCapabilities());
                        input.buffer = GetBuffer(buffer->name);
                        input.byteOffset = range.offset;
                        input.byteSize = range.size;
                        input.dataByteOffset = range.dataOffset;
                    }
                    prepared.inputs.push_back(input);
                    continue;
                }
                const auto &textureDesc = *sourceInput.texture;
                const auto &resourceName = textureDesc.name;
                const auto format = textureDesc.IsWorldRayPage() ? textureDesc.EffectiveFormat(viewContext)
                                                                 : textures.at(resourceName)->GetFormat();
                const auto &reflected = *sourceInput.resource;
                textureDesc.ValidateSampledInput(reflected.binding, format, reflected.name);
                if (textureDesc.IsWorldRayPage()) {
                    const auto pageClass = textureDesc.role == GraphTextureRole::WorldRayColorPages
                                               ? raytracing::RayTexturePageClass::Color
                                               : raytracing::RayTexturePageClass::Data;
                    prepared.worldRayPageInputs.emplace_back(static_cast<uint32_t>(prepared.inputs.size()), pageClass);
                    prepared.inputs.emplace_back();
                    continue;
                }
                const bool rawSamples = reflected.binding.multisampled;
                const auto texture = SampledTexture(resourceName, rawSamples, viewContext);
                if (IsHistory(textureDesc))
                    prepared.historyInputs.push_back({static_cast<uint32_t>(prepared.inputs.size()), &textureDesc});
                if (!rawSamples && resolved.count(resourceName))
                    pass.resolvedInputs.push_back(resourceName);
                FullscreenResourceInput input;
                input.view = texture->GetView();
                input.format = texture->GetFormat();
                input.depthRead = rhi::IsDepthFormat(input.format);
                input.sampler = texture->GetSampler();
                prepared.inputs.push_back(input);
            }
        }
    }

    void CompileResolves()
    {
        std::unordered_map<std::string, bool> dirty;
        for (const auto &entry : resolved) {
            const auto &name = entry.first;
            const auto &target = entry.second;
            dirty[name] = true;
            const auto &source = textures.at(name);
            if (rhi::IsDepthFormat(source->GetFormat()))
                continue;
            const auto description = std::find_if(graph->textures.begin(), graph->textures.end(),
                                                  [&](const auto &item) { return item.name == name; });
            const auto [w, h] = description->ResolveExtent(width, height);
            rhi::RasterPassDescription pass{};
            pass.width = w;
            pass.height = h;
            pass.colorCount = 1;
            pass.colors[0].view = source->GetView();
            pass.colors[0].format = source->GetFormat();
            pass.colors[0].resolve = target->GetView();
            pass.colors[0].load = rhi::AttachmentLoad::Load;
            colorResolves[name] = pass;
        }
        for (const auto index : order) {
            auto &pass = passes[index];
            for (const auto &name : pass.resolvedInputs) {
                if (dirty[name]) {
                    pass.resolves.push_back(name);
                    dirty[name] = false;
                }
            }
            const auto &source = graph->passes[index];
            for (const auto &[slot, name] : source.writeColors)
                dirty[name] = true;
            if (!source.writeDepth.empty())
                dirty[source.writeDepth] = true;
        }
        if (resolved.count(graph->outputTexture) && dirty[graph->outputTexture])
            finalResolves.push_back(graph->outputTexture);
        if (cameraTarget) {
            for (const auto &texture : graph->textures) {
                if (texture.IsViewColor() && resolved.count(texture.name) && dirty[texture.name] &&
                    texture.name != graph->outputTexture) {
                    finalResolves.push_back(texture.name);
                }
            }
        }
    }

    void RecordResolves(const rhi::CommandEncoder &encoder, const std::vector<std::string> &names)
    {
        for (const auto &name : names) {
            const auto color = colorResolves.find(name);
            if (color != colorResolves.end()) {
                encoder.RasterPass(color->second, "ResolveColor", [](const rhi::GraphicsCommandEncoder &) {});
            } else {
                const auto description = std::find_if(graph->textures.begin(), graph->textures.end(),
                                                      [&](const auto &item) { return item.name == name; });
                const auto [w, h] = description->ResolveExtent(width, height);
                encoder.ComputePass("ResolveDepth", [&](const rhi::ComputeCommandEncoder &commands) {
                    depthResolver.Record(commands, textures.at(name)->GetView(), resolved.at(name)->GetView(), w, h,
                                         description->EffectiveSamples(samples));
                });
            }
        }
    }

    void PrepareRegionCopies(const Texture &finalColor)
    {
        for (const auto index : order) {
            const auto &transfer = passes[index].transfer;
            if (transfer && transfer->type == GraphCommandType::CopyTexture) {
                const auto &command = *graph->passes[index].PrimaryCommand();
                regionCopier.PrepareRegionCopy(textures.at(command.sourceResource),
                                               textures.at(command.destinationResource), transfer->textureSamples);
            }
        }
        regionCopier.PrepareViewportCopies(viewport, cameraTarget, finalColor);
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

RhiRenderGraph::RhiRenderGraph(rhi::Device &device, std::shared_ptr<FullscreenRendererHost> host,
                               rhi::ComputeHost *computeHost, std::shared_ptr<FullscreenPipelineCache> pipelines)
    : m_impl(std::make_unique<Impl>(device, std::move(host), computeHost, std::move(pipelines)))
{
}

RhiRenderGraph::~RhiRenderGraph()
{
    m_impl->results.Cancel("render view was destroyed");
}

RenderViewAccess RhiRenderGraph::GetResourceAccess() const
{
    const auto &s = *m_impl;
    RenderViewAccess access;
    access.viewId = s.view.id;
    access.admitted = !AppendPendingGraphBufferResults(access, s.liveBufferInputs);
    if (const auto &output = s.viewport.Output()) {
        access.writes.push_back(output->color.get());
        if (output->multisampleColor)
            access.writes.push_back(output->multisampleColor.get());
        if (output->depth && std::any_of(s.order.begin(), s.order.end(), [&](uint32_t index) {
                const auto &name = s.graph->passes[index].writeDepth;
                return !name.empty() && s.TextureDescription(name).IsViewDepth();
            }))
            access.writes.push_back(output->depth.get());
    }
    for (const auto &texture : s.graph->textures) {
        if (texture.role != GraphTextureRole::Persistent)
            continue;
        const auto *resource = s.textures.at(texture.name).get();
        const auto writes = std::any_of(s.order.begin(), s.order.end(), [&](uint32_t index) {
            return s.graph->passes[index].WritesTexture(texture.name);
        });
        if (writes) {
            access.writes.push_back(resource);
            continue;
        }
        const auto reads =
            texture.name == s.graph->outputTexture || texture.name == s.graph->linearOutputTexture ||
            std::any_of(s.order.begin(), s.order.end(),
                        [&](uint32_t index) { return s.graph->passes[index].ReadsTexture(texture.name); });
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
                           bool sampleParticleDepth, std::vector<MaterialTextureRead> materialReads)
{
    auto &s = *m_impl;
    const bool sameAssets =
        !imports || std::all_of(graph->textures.begin(), graph->textures.end(), [&](const auto &texture) {
            if (texture.role != GraphTextureRole::Asset)
                return true;
            const auto current = s.textures.find(texture.name);
            return current != s.textures.end() && current->second == imports(texture);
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
        s.view.revision == view.revision && s.viewport.Output() == output && s.cameraRect == rect && sameClear &&
        sameAssets && s.sampleParticleDepth == sampleParticleDepth && s.materialReads == materialReads &&
        !protectedWrites) {
        if (cameraClear && s.cameraClearIndex != SIZE_MAX) {
            const std::array<float, 4> color{cameraClear->clearColorR, cameraClear->clearColorG,
                                             cameraClear->clearColorB, cameraClear->clearColorA};
            auto &pass = s.passes[s.cameraClearIndex];
            if (pass.raster.colors[0].clear != color || pass.raster.depth.clear != cameraClear->clearDepthValue) {
                for (uint32_t slot = 0; slot < pass.raster.colorCount; ++slot)
                    pass.raster.colors[slot].clear = color;
                pass.raster.depth.clear = cameraClear->clearDepthValue;
            }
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
    const bool topologyChanged = !s.graph || (s.graph != graph && !RenderGraphTopologyEquals(*s.graph, *graph));
    const bool resetHistory = s.width != view.width || s.height != view.height || s.viewport.Output() != output ||
                              s.cameraRect != rect || topologyChanged;
    if (topologyChanged || (graph->sourceRevision && graph->sourceRevision != s.graph->sourceRevision))
        s.results.Reset("render graph definition changed");
    s.graph = std::move(graph);
    s.materialReads = std::move(materialReads);
    s.width = view.width;
    s.height = view.height;
    s.samples = static_cast<uint32_t>(view.samples);
    s.view = view;
    s.cameraClear = cameraClear;
    s.cameraRect = rect;
    s.sampleParticleDepth = sampleParticleDepth;
    if (output && FindGraphOutputTextureAlias(*s.graph, *output)) {
        throw std::invalid_argument(
            "A camera target attachment cannot also be imported as a persistent graph resource");
    }
    s.viewport.Prepare(s.device, "camera/viewport/" + std::to_string(view.id), std::move(output), rect);
    s.cameraTarget = s.viewport.IsPartial() ? s.viewport.Work()->Acquire() : s.viewport.Output();
    s.regionCopier.ClearBindings();
    s.cameraClearIndex = SIZE_MAX;
    s.passes.clear();
    s.textures.clear();
    s.viewAttachments = {};
    s.resolved.clear();
    s.colorResolves.clear();
    s.finalResolves.clear();
    s.depthResolver.Destroy();
    PrepareGraphTemporalHistory(s.histories, s.device, *s.graph, s.width, s.height);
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
        if (!texture && description.renderTextureGeneration) {
            const auto *attachment =
                ResolveGraphTextureAttachment(*description.renderTextureGeneration, description.attachment);
            texture = Texture(description.renderTextureGeneration, attachment);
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
    s.PrepareBuffers();
    const auto *shadowAtlas = FindViewShadowAtlas(*s.graph);
    s.passes.resize(s.graph->passes.size());
    s.CompileSchedule(shadowAtlas);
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
            s.CompileRaster(index, view);
    (void)s.SampledTexture(s.graph->outputTexture, false, view);
    if (s.cameraTarget) {
        for (const auto &texture : s.graph->textures)
            if (texture.IsViewColor())
                (void)s.SampledTexture(texture.name, false, view);
    }
    s.CompileResolves();
    s.PrepareRegionCopies(Output());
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

void RhiRenderGraph::Record(const rhi::CommandEncoder &encoder, const FullscreenViewResources &view,
                            const raytracing::RayWorldGeometryBinding &rays,
                            const raytracing::RayWorldMaterialPublication *worldRayMaterials,
                            const RecordRaster &raster)
{
    auto &s = *m_impl;
    std::array<rhi::BufferBinding, static_cast<size_t>(GraphFrameBuffer::Count)> frameBuffers{};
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
    s.fullscreen.ResetPool();
    s.regionCopier.RestoreViewport(encoder, s.viewport, s.cameraTarget, s.cameraClear, s.width, s.height);
    s.RecordHistoryBindings(encoder);
    for (size_t next = 0; next < s.execution.size();) {
        const auto step = s.execution[next++];
        const auto &source = s.graph->passes[step.pass];
        if (step.dispatch != UINT32_MAX) {
            const size_t firstExtra = next;
            while (next < s.execution.size() && s.execution[next].pass == step.pass)
                ++next;
            encoder.ComputePass(source.name.c_str(), [&](const rhi::ComputeCommandEncoder &commands) {
                const auto &work = *s.workStorage->passInstances.at(source.name).current;
                const auto record = [&](uint32_t dispatch) {
                    if (!work.GetDispatch(dispatch).RecordOne(commands))
                        throw std::runtime_error("Prepared graph work could not record: " + source.name);
                };
                record(step.dispatch);
                for (size_t cursor = firstExtra; cursor < next; ++cursor)
                    record(s.execution[cursor].dispatch);
            });
            continue;
        }
        auto &prepared = s.passes[step.pass];
        s.RecordResolves(encoder, prepared.resolves);
        if (source.type == GraphPassType::Raster) {
            const auto *sunMask =
                prepared.sunShadowMask.empty() ? nullptr : s.textures.at(prepared.sunShadowMask).get();
            auto passView = view;
            FullscreenViewBindings passBindings;
            if (sunMask && view.perView) {
                passBindings = *view.perView;
                passBindings.textures[kSunShadowMaskViewBinding] = SunShadowMaskBinding(sunMask->GetView());
                passView.perView = &passBindings;
            }
            encoder.RasterPass(prepared.raster, source.name.c_str(), [&](rhi::GraphicsCommandEncoder commands) {
                for (size_t commandIndex = 0; commandIndex < source.commands.size(); ++commandIndex) {
                    const auto &command = source.commands[commandIndex];
                    if (command.type == GraphCommandType::FullscreenQuad) {
                        auto &program = prepared.fullscreen[commandIndex];
                        for (const auto &sourceBuffer : program.frameBufferInputs) {
                            auto &input = program.inputs[sourceBuffer.index];
                            const auto &binding = frameBuffers[static_cast<size_t>(sourceBuffer.buffer->frameBuffer)];
                            if (!binding.buffer.IsValid())
                                throw std::logic_error("A fullscreen view frame buffer is unavailable");
                            const auto range = sourceBuffer.layout.BindRange(*sourceBuffer.buffer, binding.byteSize,
                                                                             s.device.GetCapabilities());
                            input.buffer = binding.buffer;
                            input.byteOffset = binding.offset + range.offset;
                            input.byteSize = range.size;
                            input.dataByteOffset = range.dataOffset;
                        }
                        for (const auto &[inputIndex, pageClass] : program.worldRayPageInputs) {
                            if (!worldRayMaterials)
                                throw std::logic_error("A world ray Lit view requires its acquired texture pages");
                            const auto &texture = worldRayMaterials->pages[static_cast<size_t>(pageClass)];
                            auto &input = program.inputs[inputIndex];
                            input.view = texture->GetView();
                            input.format = texture->GetFormat();
                            input.sampler = texture->GetSampler();
                        }
                        for (const auto &binding : program.historyInputs) {
                            auto &input = program.inputs[binding.index];
                            const auto &texture = s.textures.at(binding.texture->name);
                            input.view = texture->GetView();
                            input.sampler = texture->GetSampler();
                            input.historyValid = binding.texture->role == GraphTextureRole::TemporalRead &&
                                                 s.histories.at(binding.texture->temporalKey).valid;
                        }
                        s.fullscreen.DrawProgram(commands, program.pipeline, program.inputs.data(), program.parameters,
                                                 nullptr, passView);
                    } else {
                        raster(commands, command, prepared.raster, prepared.material, prepared.particleDepth.get(),
                               sunMask);
                    }
                }
            });
        } else if (const auto *command = source.PrimaryCommand()) {
            if (prepared.transfer) {
                const auto &transfer = *prepared.transfer;
                if (transfer.type == GraphCommandType::CopyTexture) {
                    s.regionCopier.CopyRegion(encoder, s.textures.at(command->sourceResource),
                                              s.textures.at(command->destinationResource),
                                              std::get<rhi::TextureCopyRegion>(transfer.region),
                                              transfer.textureSamples);
                } else {
                    const auto resource = [&](const std::string &name, bool texture) -> GraphTransferResource {
                        if (texture)
                            return s.textures.at(name)->GetTexture();
                        return s.GetBuffer(name);
                    };
                    encoder.Transfer([&](const rhi::TransferCommandEncoder &commands) {
                        if (!transfer.Record(commands, resource(command->sourceResource, transfer.ReadsTexture()),
                                             resource(command->destinationResource, transfer.WritesTexture())))
                            throw std::runtime_error("Graph texture-buffer copy failed: " + source.name);
                    });
                }
            }
        }
    }
    s.RecordResolves(encoder, s.finalResolves);
    s.regionCopier.PublishOutput(encoder, s.viewport, s.cameraTarget, Output(), s.width, s.height);
}

void RhiRenderGraph::PrepareWorkReads(const raytracing::RayWorldGeometryBinding &rays,
                                      const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials)
{
    auto &s = *m_impl;
    if (!s.workStorage)
        return;
    const std::array geometry{rays.buffer, rays.meshes};
    if (s.workReadsPrepared && !s.workStorage->usesTemporalTextures && s.workGeometry == geometry &&
        s.workMaterials == materials)
        return;
    auto next = std::make_shared<RenderGraphWorkStorage>(*s.workStorage);
    auto publications = WorldRayGraphReadPublications(*s.graph, geometry, materials);
    const auto used = CollectGraphWorkTextures(*s.graph, *next, s.liveWork);
    next->usesTemporalTextures = false;
    for (const auto &texture : s.graph->textures) {
        if (!used.count(texture.name) || texture.IsWorldRayPage())
            continue;
        if (texture.IsTemporalHistory()) {
            PublishGraphWorkHistoryTexture(publications, texture, s.histories.at(texture.temporalKey));
            next->usesTemporalTextures = true;
            continue;
        }
        const auto &owner = s.textures.at(texture.name);
        rhi::TextureDesc allocation;
        const bool described = s.device.GetTextureDesc(owner->GetTexture(), allocation);
        const bool storage = described && rhi::HasTextureUsage(allocation.usage, rhi::TextureUsageFlags::Storage);
        const auto extent = described ? std::array{allocation.width, allocation.height,
                                                   texture.isVolume ? allocation.depthOrLayers : 1u}
                                      : std::array<uint32_t, 3>{};
        publications.textures.emplace(texture.name, rhi::ComputeGraphReads::Texture{
                                                        owner->GetView(), owner->GetSampler(), owner, owner->GetFormat(),
                                                        static_cast<rhi::SampleCount>(texture.EffectiveSamples(s.samples)),
                                                        storage, extent});
    }
    if (!BindRenderGraphWorkReads(*s.graph, *next, publications, s.liveWork))
        throw std::logic_error("Graph compute requires its acquired graph read publications");
    s.workGeometry = geometry;
    s.workMaterials = materials;
    s.workStorage = std::move(next);
    s.workReadsPrepared = true;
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
    for (auto &[key, history] : m_impl->histories)
        history.Accept();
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

} // namespace infernux
