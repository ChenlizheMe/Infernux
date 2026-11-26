#include "InxVkCoreModular.h"
#include "MsaaPolicy.h"
#include "OutlineRenderer.h"
#include "RenderViewUniforms.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "vk/RhiVulkanTypes.h"
#include "vk/VulkanRhiDevice.h"
#include <algorithm>
#include <core/error/InxError.h>

namespace infernux
{

vk::ResourceHandle SceneRenderGraph::AppendGizmoPass(const char *name, vk::ResourceHandle colorTarget,
                                                     vk::ResourceHandle depthTarget, int queueMin, int queueMax,
                                                     const char *sortMode)
{
    const auto pipeline = GetEditorOverlayMaterialPass();
    const auto width = m_width;
    const auto height = m_height;
    const vk::ResourceHandle rendererListHandle = m_visibleRendererList;
    InxVkCoreModular *vkCore = m_vkCore;
    vk::ResourceHandle writtenColor;
    m_renderGraph->AddPass(name, [=, &writtenColor](vk::PassBuilder &builder) {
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
                if (!vkCore->UsesDrawCalls(drawCalls))
                    vkCore->SetDrawCalls(drawCalls);
            }
#if INFERNUX_FRAME_PROFILE
            const auto region = vkCore->BeginGpuProfileRegion(ctx.GetCommandBuffer(), name);
#endif
            vkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), width, height, GetEditorOverlayBindGroup(),
                                      GetViewGlobalsBinding(), m_drawView, RenderDrawSet::EditorOverlay, queueMin,
                                      queueMax, sortMode, "", "", &pipeline);
#if INFERNUX_FRAME_PROFILE
            vkCore->EndGpuProfileRegion(ctx.GetCommandBuffer(), region);
#endif
        };
    });
    return writtenColor.IsValid() ? writtenColor : colorTarget;
}

vk::ResourceHandle SceneRenderGraph::AppendEditorOverlayDepth(vk::ResourceHandle sceneDepth, uint32_t width,
                                                              uint32_t height)
{
    if (!m_pythonGraphDesc.temporalJitter || !sceneDepth.IsValid())
        return sceneDepth;

    // The resolved image and editor primitives use pixel centres. Replay the
    // camera's depth-writing mesh passes there so thin lines on a surface see
    // the same occluder on every jitter phase.
    const auto &textures = m_pythonGraphDesc.textures;
    const auto cameraDepth =
        std::find_if(textures.begin(), textures.end(), [](const auto &texture) { return texture.IsViewDepth(); });
    if (cameraDepth == textures.end())
        return sceneDepth;
    std::vector<const GraphPassDesc *> sources;
    float clearDepth = 0.0f;
    const auto &passes = m_pythonGraphDesc.passes;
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

    auto pipeline = GetEditorOverlayMaterialPass();
    pipeline.target = ShaderCompileTarget::Depth;
    pipeline.colorFormats.clear();
    pipeline.depthReadOnly = false;
    vk::ResourceHandle depth;
    m_renderGraph->AddPass("__EditorOverlayDepth", [&](vk::PassBuilder &builder) {
        depth = builder.WriteDepth(builder.CreateDepthStencil("__EditorOverlayDepth", width, height,
                                                              rhi::ToVkFormat(pipeline.depthFormat),
                                                              static_cast<VkSampleCountFlagBits>(pipeline.samples)));
        builder.SetClearDepth(clearDepth, 0);
        builder.ReadRendererList(m_visibleRendererList);
        builder.SetRenderArea(width, height);
        std::vector<GraphCommandDesc> commands;
        for (auto it = sources.rbegin(); it != sources.rend(); ++it) {
            const auto *pass = *it;
            commands.push_back(*pass->PrimaryCommand());
            DeclareMaterialBufferReads(builder, pass->name);
            const auto inputs = m_drawTextureInputs.find(pass->name);
            if (inputs != m_drawTextureInputs.end()) {
                for (const auto &generation : inputs->second) {
                    const auto source = m_renderGraph->ImportRenderTexture(
                        "__DrawTexture/" + generation->sampledColor->GetSourceId(), generation);
                    builder.Read(generation->multisampleColor ? source.resolve : source.color,
                                 rhi::RenderTextureSampleStages);
                }
            }
        }
        return [this, commands = std::move(commands), pipeline, width, height](vk::RenderContext &ctx) {
            const auto *list = ctx.GetRendererList(m_visibleRendererList);
            const auto *draws = list ? &list->DrawCalls() : nullptr;
            if (!m_vkCore->UsesDrawCalls(draws))
                m_vkCore->SetDrawCalls(draws);
            for (const auto &draw : commands) {
                m_vkCore->DrawSceneFiltered(ctx.GetCommandBuffer(), width, height, GetEditorOverlayBindGroup(),
                                            GetViewGlobalsBinding(), m_drawView, RenderDrawSet::Scene, draw.queueMin,
                                            draw.queueMax, draw.sortMode, draw.overrideMaterial, draw.passTag,
                                            &pipeline, draw.materialFilter, draw.rendererSelection.get(), 0, true,
                                            nullptr, draw.overrideMaterialValue);
            }
        };
    });
    return depth;
}

vk::ResourceHandle SceneRenderGraph::AppendEditorOutline(vk::ResourceHandle displayTarget)
{
    if (!m_outlinePassesEnabled || !m_outlineRenderer || !displayTarget.IsValid() || !m_visibleRendererList.IsValid() ||
        !m_sceneTarget || !m_sceneTarget->IsReady()) {
        return displayTarget;
    }

    const uint32_t width = m_width;
    const uint32_t height = m_height;
    const vk::ResourceHandle rendererList = m_visibleRendererList;
    vk::ResourceHandle mask;
    vk::ResourceHandle writtenMask;
    m_renderGraph->AddPass("__EditorOutlineMask", [this, width, height, rendererList, &mask,
                                                   &writtenMask](vk::PassBuilder &builder) {
        DeclareMaterialBufferReads(builder, "__EditorOutlineMask");
        mask = builder.ImportTexture("__EditorOutlineMaskTexture", m_sceneTarget->GetOutlineMaskImage(),
                                     m_sceneTarget->GetOutlineMaskImageView(), VK_FORMAT_R8G8B8A8_UNORM, width, height);
        if (mask.IsValid()) {
            m_renderGraph->SetResourceInitialState(mask, rhi::TextureLayout::ShaderReadOnly, rhi::Access::ShaderRead,
                                                   rhi::PipelineStage::FragmentShader);
            writtenMask = builder.WriteColor(mask, 0);
            builder.SetClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        }
        builder.ReadRendererList(rendererList);
        builder.SetDepthTest(false);
        builder.SetRenderArea(width, height);
        return [this, rendererList](vk::RenderContext &context) {
            if (!m_outlineRenderer)
                return;
            const RendererList *list = context.GetRendererList(rendererList);
            if (list)
                m_outlineRenderer->RecordMaskDraws(
                    context.GetCommandBuffer(), list->DrawCalls(), GetEditorOverlayBindGroup(),
                    m_vkCore->GetDeviceContext().GetRhiDevice().Resolve(GetViewGlobalsBinding().buffer));
        };
    });

    if (!writtenMask.IsValid())
        return displayTarget;

    vk::ResourceHandle composited;
    m_renderGraph->AddPass("__EditorOutlineComposite", [this, width, height, displayTarget, writtenMask,
                                                        &composited](vk::PassBuilder &builder) {
        builder.Read(writtenMask, rhi::PipelineStage::FragmentShader);
        composited = builder.WriteColor(displayTarget, 0);
        builder.SetDepthTest(false);
        builder.SetRenderArea(width, height);
        return [this](vk::RenderContext &context) {
            if (m_outlineRenderer)
                m_outlineRenderer->RecordCompositeDraw(context.GetCommandBuffer(),
                                                       ViewWritesDisplayRgb(m_renderView, OutputDisplayEncoded()));
        };
    });
    return composited.IsValid() ? composited : displayTarget;
}

void SceneRenderGraph::FinalizeGraphOutput(const std::unordered_map<std::string, vk::ResourceHandle> &customRTHandles)
{
    vk::ResourceHandle graphOutput;
    if (m_hasPythonGraph && !m_pythonGraphDesc.outputTexture.empty()) {
        auto texIt = std::find_if(m_pythonGraphDesc.textures.begin(), m_pythonGraphDesc.textures.end(),
                                  [&](const GraphTextureDesc &t) { return t.name == m_pythonGraphDesc.outputTexture; });
        if (texIt != m_pythonGraphDesc.textures.end()) {
            if (!texIt->IsViewColor() && !texIt->IsDepth()) {
                auto rtIt = customRTHandles.find(m_pythonGraphDesc.outputTexture);
                if (rtIt != customRTHandles.end())
                    graphOutput = rtIt->second;
            }
        }
    }

    vk::ResourceHandle displayTarget = m_importedColorTarget;
    vk::ResourceHandle msaaSource = m_importedColorTarget;
    vk::ResourceHandle exportDepth = m_importedDepthTarget;
    if (m_backbufferDirtySinceResolve && m_sceneTarget->IsMsaaEnabled() && msaaSource.IsValid() &&
        m_importedResolveTarget.IsValid()) {
        const auto resolveDestination = m_importedResolveTarget;
        const uint32_t width = m_viewportColorPublished ? m_viewport.Output()->description.width : m_width;
        const uint32_t height = m_viewportColorPublished ? m_viewport.Output()->description.height : m_height;
        vk::ResourceHandle resolvedVersion;
        m_renderGraph->AddTransferPass("__SceneFinalMsaaResolve", [=, &resolvedVersion](vk::PassBuilder &builder) {
            // Vulkan image resolve requires a graphics-capable command pool,
            // while its resource accesses remain transfer operations.
            builder.SetQueueRole(rhi::QueueRole::Graphics);
            builder.TransferRead(msaaSource);
            resolvedVersion = builder.TransferWrite(resolveDestination);
            builder.SetRenderArea(width, height);
            return [=](vk::RenderContext &context) {
                context.GetTransferCommandEncoder().ResolveTexture(
                    context.GetTextureHandle(msaaSource), context.GetTextureHandle(resolvedVersion),
                    {rhi::TextureAspect::Color, 0, 0, 0, 0, width, height, 1});
            };
        });
        if (resolvedVersion.IsValid()) {
            m_importedResolveTarget = resolvedVersion;
            displayTarget = resolvedVersion;
        }
    } else if (!m_backbufferDirtySinceResolve && m_sceneTarget->IsMsaaEnabled() && m_importedResolveTarget.IsValid()) {
        displayTarget = m_importedResolveTarget;
    }

    if (!graphOutput.IsValid())
        graphOutput = displayTarget;

    if (m_viewportGeneration && !m_viewportColorPublished) {
        displayTarget = CopyViewportRegion("__ViewportPublishColor", graphOutput, m_viewportOutputColor,
                                           rhi::TextureAspect::Color, false);
        graphOutput = displayTarget;
        if (m_sceneTarget->IsMsaaEnabled())
            msaaSource = CopyViewportRegion("__ViewportPublishMsaa", msaaSource, m_viewportOutputRaster,
                                            rhi::TextureAspect::Color, false);
        if (exportDepth.IsValid())
            exportDepth = CopyViewportRegion("__ViewportPublishDepth", exportDepth, m_viewportOutputDepth,
                                             rhi::TextureAspect::Depth, false);
    }

    if (displayTarget.IsValid()) {
        const bool preserveMsaaAttachment = m_sceneTarget->IsMsaaEnabled() && msaaSource.IsValid();
        const auto viewportWork = m_viewportGeneration
                                      ? m_renderGraph->ImportRenderTexture("ViewportWork", m_viewportGeneration)
                                      : vk::RenderGraph::RenderTextureResources{};
        const bool sampledViewportDepth = m_viewportGeneration && m_viewportGeneration->description.sampledDepth &&
                                          m_viewportGeneration->description.samples == rhi::SampleCount::One;
        m_renderGraph->AddPresentPass("__SceneOutputExport", [=](vk::PassBuilder &builder) {
            // Scene/Game targets are sampled by ImGui, capture and later view
            // consumers. The graph, not an out-of-band Vulkan barrier, owns
            // their published layout.
            builder.Read(displayTarget,
                         m_outputTexture ? rhi::RenderTextureSampleStages : rhi::PipelineStage::FragmentShader);
            if (graphOutput.IsValid() && graphOutput != displayTarget)
                builder.Read(graphOutput, rhi::PipelineStage::FragmentShader);
            if (preserveMsaaAttachment)
                builder.PrepareColorAttachment(msaaSource);
            if (exportDepth.IsValid()) {
                const auto exported = m_outputGeneration ? m_outputGeneration : m_sceneTarget->GetAttachments();
                if (exported && exported->description.sampledDepth &&
                    exported->description.samples == rhi::SampleCount::One)
                    builder.ReadSampledDepth(exportDepth, rhi::RenderTextureSampleStages);
                else
                    builder.PrepareDepthStencilAttachment(exportDepth);
            }
            // The camera-local allocation is persistent too. Compositing its
            // rectangle reads it as transfer source; return every attachment
            // to the same handoff contract used by its next graph import.
            if (viewportWork.color.IsValid()) {
                if (viewportWork.resolve.IsValid()) {
                    builder.PrepareColorAttachment(viewportWork.color);
                    builder.Read(viewportWork.resolve, rhi::RenderTextureSampleStages);
                } else {
                    builder.Read(viewportWork.color, rhi::RenderTextureSampleStages);
                }
                if (viewportWork.depth.IsValid()) {
                    if (sampledViewportDepth)
                        builder.ReadSampledDepth(viewportWork.depth, rhi::RenderTextureSampleStages);
                    else
                        builder.PrepareDepthStencilAttachment(viewportWork.depth);
                }
            }
            builder.SetSideEffect();
            return [](vk::RenderContext &) {};
        });
    }

    if (graphOutput.IsValid())
        m_renderGraph->SetOutput(graphOutput);
}

} // namespace infernux
