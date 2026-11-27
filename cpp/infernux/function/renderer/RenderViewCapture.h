#pragma once

#include "ScriptableRenderContext.h"

namespace infernux
{

struct RenderWorldPublication;

/// Capture all runtime camera view plans for a published `RenderWorld` using
/// the shared `ScriptableRenderContext` and UI preparation contract.
[[nodiscard]] bool CaptureRenderWorldViews(RenderWorldPublication &publication,
                                           const RenderWorldPublication *previous, RenderPipelineCallback &pipeline,
                                           const RenderViewCaptureServices &services);

} // namespace infernux
