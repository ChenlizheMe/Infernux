#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

// Index one published model revision. Missing IDs are ordinary unresolved
// references. A malformed manifest is a failed model publication.
class ModelMeshIdentityIndex
{
  public:
    using Path = std::vector<std::string>;

    explicit ModelMeshIdentityIndex(const nlohmann::json &manifest)
    {
        if (!manifest.is_array())
            throw std::invalid_argument("Model mesh identity manifest must be an array");
        m_paths.reserve(manifest.size());
        for (const auto &entry : manifest) {
            const auto identity = entry.at("subresource_id").get<std::string>();
            if (identity.empty())
                throw std::invalid_argument("Model mesh identity must not be empty");
            if (!entry.contains("path") || !entry["path"].is_array() || entry["path"].empty())
                throw std::invalid_argument("Model mesh identity has no node path");
            const auto [path, inserted] = m_paths.emplace(identity, entry["path"].get<Path>());
            if (!inserted)
                throw std::invalid_argument("Model mesh identity is ambiguous");
            const auto [id, uniquePath] = m_identities.try_emplace(path->second, identity);
            if (!uniquePath)
                id->second.clear();
        }
    }

    [[nodiscard]] const Path *FindPath(const std::string &identity) const
    {
        const auto found = m_paths.find(identity);
        return found != m_paths.end() ? &found->second : nullptr;
    }

    [[nodiscard]] std::string FindIdentity(const Path &path) const
    {
        const auto found = m_identities.find(path);
        return found != m_identities.end() ? found->second : std::string{};
    }

  private:
    std::unordered_map<std::string, Path> m_paths;
    std::map<Path, std::string> m_identities;
};

} // namespace infernux
