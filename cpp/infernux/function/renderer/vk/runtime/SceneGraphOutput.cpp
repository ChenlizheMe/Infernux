#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderGraphRegionCopy.h"
#include "RenderGraphSampleResolve.h"
#include "RenderViewUniforms.h"
#include "SceneRenderGraphBackend.h"
#include "SceneRenderTarget.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VulkanRhiDevice.h"
#include <algorithm>
#include <core/error/InxError.h>

namespace infernux
{

vk::ResourceHandle SceneRenderGraph::BackendState::AppendGizmoPass(const char *name, vk::ResourceHandle colorTarget,
                                                                   vk::ResourceHandle depthTarget, int queueMin,
                                                                   int queueMax, const char *sortMode)
{
    const auto pipeline = owner.GetEditorOverlayMaterialPass();
    const auto width = owner.m_width;
    const auto height = owner.m_height;
    const vk::ResourceHandle rendererListHandle = visibleRendererList;
    InxVkCoreModular *core = this->vkCore;
    vk::ResourceHandle writtenColor;
    graphBindings->AddPass(name, [=, &writtenColor](vk::PassBuilder &builder) {
        writtenColor = builder.WriteColor(colorTarget, 0);
        if (depthTarget.IsValid()) {
            builder.ReadDepth(depthTarget);
        }
        if (rendererListHandle.IsValid()) {
            builder.ReadRendererList(rendererListHandle);
            builder.SkipCallbackWhenRendererListsEmpty();
        }
        builder.SetRenderArea(width, height);
        return [=](vk::RenderContext &ctx) {
            if (rendererListHandle.IsValid()) {
                const RendererList *rendererList = ctx.GetRendererList(rendererListHandle);
                const auto *drawCalls = rendererList ? &rendererList->DrawCalls() : nullptr;
                if (!core->UsesDrawCalls(drawCalls))
                    core->SetDrawCalls(drawCalls);
            }
#if INFERNUX_FRAME_PROFILE
            const auto region = core->BeginGpuProfileRegion(ctx.GetCommandBuffer(), name);
#endif
            core->DrawSceneFiltered(ctx.GetCommandBuffer(), width, height, owner.GetEditorOverlayBindGroup(),
                                    GetViewGlobalsBinding(), owner.m_drawView, RenderDrawSet::EditorOverlay, queueMin,
                                    queueMax, sortMode, "", "", &pipeline);
#if INFERNUX_FRAME_PROFILE
            core->EndGpuProfileRegion(ctx.GetCommandBuffer(), region);
#endif
        };
    });
    return writtenColor.IsValid() ? writtenColor : colorTarget;
}

vk::ResourceHandle SceneRenderGraph::BackendState::AppendEditorOverlayDepth(vk::ResourceHandle sceneDepth,
                                                                            uint32_t width, uint32_t height)
{
    if (!owner.m_pythonGraphDesc.temporalJitter || !sceneDepth.IsValid())
        return sceneDepth;

    // The resolved image and editor primitives use pixel centres. Replay the
    // camera's depth-writing mesh passes there so thin lines on a surface see
    // the same occluder on every jitter phase.
    const auto &textures = owner.m_pythonGraphDesc.textures;
    const auto cameraDepth =
        std::find_if(textures.begin(), textures.end(), [](const auto &texture) { return texture.IsViewDepth(); });
    if (cameraDepth == textures.end())
        return sceneDepth;
    std::vector<const GraphPassDesc *> sources;
    float clearDepth = 0.0f;
    const auto &passes = owner.m_pythonGraphDesc.passes;
    for (auto it = passes.rbegin(); it != passes.rend(); ++it) {
        if (it->writeDepth != cameraDepth->name)
            continue;
        if (const auto *draw = it->PrimaryCommand()) {
            if (draw->type == GraphCommandType::DrawRenderers) {
                sources.push_back(&*it);
            } else if (draw->type != GraphCommandType::DrawWorldUI &&
                       !(draw->type == GraphCommandType::FullscreenQuad && !draw->depthWrite)) {
                // World UI tests the attached depth without writing it. Keep
                // custom depth producers authoritative when replay is impossible.
                return sceneDepth;
            }
        }
        if (it->clearDepth) {
            clearDepth = it->clearDepthValue;
            break;
        }
    }
    if (sources.empty())
        return sceneDepth;

    auto pipeline = owner.GetEditorOverlayMaterialPass();
    pipeline.target = ShaderCompileTarget::Depth;
    pipeline.colorFormats.clear();
    pipeline.depthReadOnly = false;
    vk::ResourceHandle depth;
    graphBindings->AddPass("__EditorOverlayDepth", [&](vk::PassBuilder &builder) {
        depth = builder.WriteDepth(builder.CreateDepthStencil("__EditorOverlayDepth", width, height,
                                                              rhi::ToVkFormat(pipeline.depthFormat),
                                                              static_cast<VkSampleCountFlagBits>(pipeline.samples)));
        builder.SetClearDepth(clearDepth, 0);
        builder.ReadRendererList(visibleRendererList);
        builder.SetRenderArea(width, height);
        std::vector<GraphCommandDesc> commands;
        for (auto it = sources.rbegin(); it != sources.rend(); ++it) {
            const auto *pass = *it;
            commands.push_back(*pass->PrimaryCommand());
            DeclareMaterialBufferReads(builder, pass->name);
            const auto inputs = owner.m_drawTextureInputs.find(pass->name);
            if (inputs != owner.m_drawTextureInputs.end()) {
                for (const auto &generation : inputs->second) {
                    const auto source = graphBindings->ImportRenderTexture(
                        "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
                    builder.Read(generation->multisampleColor ? source.resolve : source.color,
                                 rhi::RenderTextureSampleStages);
                }
            }
        }
        return [this, commands = std::move(commands), pipeline, width, height](vk::RenderContext &ctx) {
            const auto *list = ctx.GetRendererList(visibleRendererList);
            const auto *draws = list ? &list->DrawCalls() : nullptr;
            if (!vkCore->UsesDrawCalls(draws))
                vkCore->SetDrawCalls(draws);
            for (const auto &draw : commands) {
                vkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), width, height, owner.GetEditorOverlayBindGroup(),
                                          GetViewGlobalsBinding(), owner.m_drawView, RenderDrawSet::Scene,
                                          draw.queueMin, draw.queueMax, draw.sortMode, draw.overrideMaterial,
                                          draw.passTag, &pipeline, draw.materialFilter, draw.rendererSelection.get(), 0,
                                          true, nullptr, draw.overrideMaterialValue);
            }
        };
    });
    return depth;
}

vk::ResourceHandle SceneRenderGraph::BackendState::AppendEditorOutline(vk::ResourceHandle displayTarget)
{
    if (!owner.m_outlinePassesEnabled || !owner.m_outlineRenderer || !displayTarget.IsValid() ||
        !visibleRendererList.IsValid() || !owner.m_sceneTarget || !owner.m_sceneTarget->IsReady()) {
        return displayTarget;
    }

    const uint32_t width = owner.m_width;
    const uint32_t height = owner.m_height;
    const vk::ResourceHandle rendererList = visibleRendererList;
    vk::ResourceHandle mask;
    vk::ResourceHandle writtenMask;
    graphBindings->AddPass(
        "__EditorOutlineMask", [this, width, height, rendererList, &mask, &writtenMask](vk::PassBuilder &builder) {
            DeclareMaterialBufferReads(builder, "__EditorOutlineMask");
            const auto &outlineAttachments = owner.m_sceneTarget->GetOutlineAttachments();
            if (outlineAttachments && outlineAttachments->color) {
                auto &rhiDevice = vkCore->GetDeviceContext().GetRhiDevice();
                mask = builder.ImportTexture(
                    "__EditorOutlineMaskTexture", rhiDevice.Resolve(outlineAttachments->color->GetTexture()),
                    rhiDevice.Resolve(outlineAttachments->color->GetView()), VK_FORMAT_R8G8B8A8_UNORM, width, height);
            }
            if (mask.IsValid()) {
                graphBindings->SetResourceInitialState(mask, rhi::TextureLayout::ShaderReadOnly,
                                                       rhi::Access::ShaderRead, rhi::PipelineStage::FragmentShader);
                writtenMask = builder.WriteColor(mask, 0);
                builder.SetClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            }
            builder.ReadRendererList(rendererList);
            builder.SetRenderArea(width, height);
            return [this, rendererList](vk::RenderContext &context) {
                if (!owner.m_outlineRenderer)
                    return;
                const RendererList *list = context.GetRendererList(rendererList);
                if (list)
                    owner.m_outlineRenderer->RecordMaskDraws(rhi::CommandRecordingHandle{context.GetCommandBuffer()},
                                                             list->DrawCalls(), owner.GetEditorOverlayBindGroup(),
                                                             GetViewGlobalsBinding().buffer);
            };
        });

    if (!writtenMask.IsValid())
        return displayTarget;

    vk::ResourceHandle composited;
    graphBindings->AddPass("__EditorOutlineComposite",
                           [this, width, height, displayTarget, writtenMask, &composited](vk::PassBuilder &builder) {
                               builder.Read(writtenMask, rhi::PipelineStage::FragmentShader);
                               composited = builder.WriteColor(displayTarget, 0);
                               builder.SetRenderArea(width, height);
                               return [this](vk::RenderContext &context) {
                                   if (owner.m_outlineRenderer)
                                       owner.m_outlineRenderer->RecordCompositeDraw(
                                           rhi::CommandRecordingHandle{context.GetCommandBuffer()},
                                           ViewWritesDisplayRgb(owner.m_renderView, owner.OutputDisplayEncoded()));
                               };
                           });
    return composited.IsValid() ? composited : displayTarget;
}

GraphResolvedSample
SceneRenderGraph::BackendState::AddSampleResolve(const std::string &name, GraphResolveEncoding encoding,
                                                 vk::ResourceHandle source, vk::ResourceHandle target,
                                                 std::pair<uint32_t, uint32_t> extent, uint32_t samples)
{
    // vkCmdResolveImage needs the graphics queue even though its accesses are transfer operations.
    auto *bindings = graphBindings.get();
    auto &program = viewGraph.PreparedProgram();
    const bool depth = encoding == GraphResolveEncoding::DepthCompute;
    const auto pass = depth ? bindings->AddComputePass(name, {}) : bindings->AddTransferPass(name, {});
    program.Declarations()[pass.id].queue = static_cast<uint8_t>(rhi::QueueRole::Graphics);
    return DeclareGraphSampleResolve(
        program, pass.id, encoding, {source, UINT32_MAX, extent}, {target, UINT32_MAX, extent}, samples,
        owner.m_sceneDepthResolver, [bindings, depth](GraphResourceHandle image, bool) {
            return depth ? GraphSampleResolveImage{{}, bindings->ResolveRhiTextureView(image)}
                         : GraphSampleResolveImage{bindings->ResolveRhiTexture(image), {}};
        });
}

void SceneRenderGraph::BackendState::FinalizeGraphOutput(
    const std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles)
{
    const auto &versions = viewGraph.PreparedProgram().ResourceVersions();
    importedColorTarget = versions.Latest(importedColorTarget);
    importedResolveTarget = versions.Latest(importedResolveTarget);
    importedDepthTarget = versions.Latest(importedDepthTarget);
    vk::ResourceHandle graphOutput;
    if (owner.m_hasPythonGraph && !owner.m_pythonGraphDesc.outputTexture.empty()) {
        auto texIt =
            std::find_if(owner.m_pythonGraphDesc.textures.begin(), owner.m_pythonGraphDesc.textures.end(),
                         [&](const GraphTextureDesc &t) { return t.name == owner.m_pythonGraphDesc.outputTexture; });
        if (texIt != owner.m_pythonGraphDesc.textures.end()) {
            if (!texIt->IsViewColor() && !texIt->IsDepth()) {
                auto rtIt = customRTHandles.find(owner.m_pythonGraphDesc.outputTexture);
                if (rtIt != customRTHandles.end())
                    graphOutput = versions.Latest(rtIt->second);
            }
        }
    }

    vk::ResourceHandle displayTarget = importedColorTarget;
    vk::ResourceHandle msaaSource = importedColorTarget;
    vk::ResourceHandle exportDepth = importedDepthTarget;
    if (owner.m_backbufferDirtySinceResolve && owner.m_sceneTarget->IsMsaaEnabled() && msaaSource.IsValid() &&
        importedResolveTarget.IsValid()) {
        const uint32_t width =
            owner.m_viewportColorPublished ? owner.m_viewport.Output()->description.width : owner.m_width;
        const uint32_t height =
            owner.m_viewportColorPublished ? owner.m_viewport.Output()->description.height : owner.m_height;
        const auto resolve =
            AddSampleResolve("__SceneFinalMsaaResolve", GraphResolveEncoding::ColorTransfer, msaaSource,
                             importedResolveTarget, {width, height}, static_cast<uint32_t>(owner.m_renderView.samples));
        importedResolveTarget = displayTarget = resolve.output.resource;
    } else if (!owner.m_backbufferDirtySinceResolve && owner.m_sceneTarget->IsMsaaEnabled() &&
               importedResolveTarget.IsValid()) {
        displayTarget = importedResolveTarget;
    }

    if (!graphOutput.IsValid())
        graphOutput = displayTarget;

    if (owner.m_viewportGeneration && !owner.m_viewportColorPublished) {
        const auto publish = PlanGraphViewportCopies(owner.m_viewport, GraphViewportCopyDirection::Publish);
        displayTarget = CopyViewportRegion("__ViewportPublishColor", graphOutput, viewportOutputColor,
                                           rhi::TextureAspect::Color, false);
        graphOutput = displayTarget;
        if (publish.multisampleColor)
            msaaSource = CopyViewportRegion("__ViewportPublishMsaa", msaaSource, viewportOutputRaster,
                                            rhi::TextureAspect::Color, false);
        if (publish.depth && exportDepth.IsValid())
            exportDepth = CopyViewportRegion("__ViewportPublishDepth", exportDepth, viewportOutputDepth,
                                             rhi::TextureAspect::Depth, false);
    }

    if (displayTarget.IsValid()) {
        const bool preserveMsaaAttachment = owner.m_sceneTarget->IsMsaaEnabled() && msaaSource.IsValid();
        const auto viewportWork = owner.m_viewportGeneration
                                      ? graphBindings->ImportRenderTexture("ViewportWork", owner.m_viewportGeneration)
                                      : vk::VulkanGraphBindings::RenderTextureResources{};
        const bool sampledViewportDepth = owner.m_viewportGeneration &&
                                          owner.m_viewportGeneration->description.sampledDepth &&
                                          owner.m_viewportGeneration->description.samples == rhi::SampleCount::One;
        using Layout = rhi::TextureLayout;
        const auto id = graphBindings->AddPresentPass("__SceneOutputExport", {}).id;
        auto &pass = viewGraph.PreparedProgram().Declarations()[id];
        const auto publish = [&](vk::ResourceHandle texture, Layout layout,
                                 rhi::PipelineStage stages = rhi::RenderTextureSampleStages) {
            DeclareGraphTextureHandoff(pass, versions.Latest(texture), layout, stages);
        };
        publish(displayTarget, Layout::ShaderReadOnly,
                owner.m_outputTexture ? rhi::RenderTextureSampleStages : rhi::PipelineStage::FragmentShader);
        if (graphOutput != displayTarget)
            publish(graphOutput, Layout::ShaderReadOnly, rhi::PipelineStage::FragmentShader);
        if (preserveMsaaAttachment)
            publish(msaaSource, Layout::ColorAttachment);
        if (exportDepth.IsValid()) {
            const auto &exported =
                owner.m_outputGeneration ? owner.m_outputGeneration : owner.m_sceneTarget->GetAttachments();
            const bool sampled = exported && exported->description.sampledDepth &&
                                 exported->description.samples == rhi::SampleCount::One;
            publish(exportDepth, sampled ? Layout::DepthStencilReadOnly : Layout::DepthStencilAttachment);
        }
        // The camera-local target is also imported by the next frame.
        if (viewportWork.resolve.IsValid()) {
            publish(viewportWork.color, Layout::ColorAttachment);
            publish(viewportWork.resolve, Layout::ShaderReadOnly);
        } else {
            publish(viewportWork.color, Layout::ShaderReadOnly);
        }
        publish(viewportWork.depth,
                sampledViewportDepth ? Layout::DepthStencilReadOnly : Layout::DepthStencilAttachment);
        pass.sideEffect = true;
    }

    if (graphOutput.IsValid())
        graphBindings->SetOutput(graphOutput);
}

} // namespace infernux
