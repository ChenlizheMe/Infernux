#pragma once

#include "ScriptableRenderContext.h"

#include <function/scene/SceneRenderBridge.h>

namespace infernux
{

/// Capture all runtime camera view plans for a published `RenderWorld` using
/// the shared `ScriptableRenderContext` and UI preparation contract.
///
/// The implementation lives in the header so neutral Player runtimes can use
/// the same capture contract without a backend-specific linker dependency.
[[nodiscard]] inline bool CaptureRenderWorldViews(RenderWorldPublication &publication,
                                                  const RenderWorldPublication *previous,
                                                  RenderPipelineCallback &pipeline,
                                                  const RenderViewCaptureServices &services)
{
    for (const auto &view : publication.world->Views()) {
        if (view.editorView || publication.plans.count(view.cameraId))
            continue;
        auto selected = publication.viewParticipation.find(view.cameraId);
        if (selected == publication.viewParticipation.end()) {
            const bool visible = previous && previous->viewParticipation.count(view.cameraId)
                                     ? previous->viewParticipation.at(view.cameraId)
                                     : pipeline.ShouldRenderView(view);
            selected = publication.viewParticipation.emplace(view.cameraId, visible).first;
        }
        if (!selected->second || (view.renderToTexture && !view.outputGeneration)) {
            ScriptableRenderContext context(publication.world, view, services, true);
            context.SkipView();
            publication.plans.emplace(view.cameraId, context.CapturePlan());
        }
    }
    if (!publication.PrepareWorldUI(pipeline, previous))
        return false;
    if (publication.world->IsPausedAuthorPresentation()) {
        for (const auto &view : publication.world->Views()) {
            if (view.editorView || publication.plans.count(view.cameraId))
                continue;
            ScriptableRenderContext context(publication.world, view, services, true);
            if (!publication.PrepareViewUI(pipeline, context))
                return false;
        }
    }
    for (const auto &view : publication.world->Views()) {
        if (view.editorView || publication.plans.count(view.cameraId))
            continue;
        ScriptableRenderContext context(publication.world, view, services, true);
        if (publication.worldUI)
            context.SetWorldUISnapshot(publication.worldUI);
        if (auto prepared = publication.preparedUI.find(view.cameraId); prepared != publication.preparedUI.end())
            context.SetScreenUISnapshot(prepared->second);
        pipeline.Render(context, context.GetView());
        const auto plan = context.CapturePlan();
        if (plan->state == RenderViewPlanState::Pending) {
            if (plan->ui)
                publication.preparedUI.insert_or_assign(view.cameraId, plan->ui);
            return false;
        }
        if (plan->state == RenderViewPlanState::Submitted && !plan->HasCompletedScreenUI())
            return false;
        publication.plans.emplace(view.cameraId, plan);
    }
    return true;
}

} // namespace infernux
