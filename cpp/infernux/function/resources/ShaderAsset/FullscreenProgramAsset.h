#pragma once

#include <function/renderer/FullscreenRenderer.h>

namespace infernux
{
[[nodiscard]] std::string ResolveFullscreenShaderGuid(const std::string &name);

/// Resolve one author asset by GUID, source path or shader ID and retain its
/// selected target with the immutable asset publication that owns it.
[[nodiscard]] std::shared_ptr<const FullscreenProgram> LoadFullscreenProgram(const std::string &name,
                                                                             ShaderCodeTarget targetKind);
[[nodiscard]] std::vector<std::pair<uint32_t, FullscreenPipelineKey>>
ReadFullscreenPipelineRecipes(const std::string &document);
} // namespace infernux
