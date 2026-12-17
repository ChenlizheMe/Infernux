#pragma once

#include "SerializedResourceReferences.h"
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace infernux
{

void PreflightSceneResourceDependencies(const nlohmann::json &document);
[[nodiscard]] std::vector<std::pair<std::string, std::string>>
CollectSceneResourceDependencies(const nlohmann::json &document);
[[nodiscard]] std::vector<std::pair<std::string, std::string>>
ValidateDirectSceneResourceReferences(const std::vector<DirectSceneResourceReference> &directReferences);

} // namespace infernux
