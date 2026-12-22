#pragma once

#include "ShaderProgramDiskCache.h"
#include "SlangCompiler.h"
#include <function/renderer/shader/ShaderProgramCode.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <memory>
#include <tuple>

namespace infernux
{
struct ShaderAuthorProgramRecord
{
    // In-memory paths remain usable by tools. Only the private persisted author
    // payload replaces known source paths with verified shader-input identities.
    std::string schema;
    std::shared_ptr<const ShaderCompilation> compilation;
    std::vector<std::string> dependencies;
};

ShaderCodeTarget RuntimeShaderAuthorTarget() noexcept;
struct FrozenShaderAuthorProgram
{
    std::string selection;
    std::vector<ShaderCacheInput> inputs;
    ShaderAuthorSource generated;
    ShaderAuthorProgramRecord record;
    ShaderCodeTarget target = RuntimeShaderAuthorTarget();

    /// Worker compilation uses the frozen sources and requires no catalog access.
    bool Compile();
    bool Store(const std::string &directory) const;
};

FrozenShaderAuthorProgram FreezeShaderAuthorProgram(const AssetDatabase &database, const ShaderSourceModule &source,
                                                    const ShaderSourceModule &vertex = {},
                                                    ShaderCodeTarget target = RuntimeShaderAuthorTarget(),
                                                    const std::string &buildCache = {});

struct ShaderAuthorObservations
{
    std::vector<std::pair<std::string, std::optional<uint64_t>>> files;
    std::vector<std::tuple<std::string, std::string, std::optional<std::string>>> ids;
    std::optional<ShaderAuthorSurfaceSources> surfaces;

    void AddInputs(const std::vector<ShaderCacheInput> &inputs);
    void Append(const ShaderAuthorObservations &other);
};

/// One owner validation pass shares reads across materials with the same imports.
class ShaderAuthorObservationValidator
{
  public:
    explicit ShaderAuthorObservationValidator(const AssetDatabase &database);
    explicit ShaderAuthorObservationValidator(AssetDatabase::ShaderCatalog catalog);
    bool IsCurrent(const ShaderAuthorObservations &observed);

  private:
    AssetDatabase::ShaderCatalog m_catalog;
    ShaderAuthorSurfaceReader m_surfaces;
    std::unordered_map<std::string, std::optional<uint64_t>> m_files;
};

FrozenShaderAuthorProgram FreezeShaderAuthorProgram(const AssetDatabase::ShaderCatalog &catalog,
                                                    const ShaderSourceModule &source, const ShaderSourceModule &vertex,
                                                    ShaderAuthorObservations &observed);

std::string ShaderAuthorProgramSelection(std::string_view authorGuid, std::string_view vertexGuid,
                                         ShaderCodeTarget target);
/// Project-owned opaque Surface identities and paths, in stable asset order.
ShaderAuthorSurfaceReader ShaderProjectSurfaceReader(const AssetDatabase &database);
std::optional<ShaderAuthorProgramRecord> FindShaderAuthorProgram(const AssetDatabase &database,
                                                                 std::string_view selection,
                                                                 const ShaderAuthorSurfaceReader &surfaces,
                                                                 const std::vector<ShaderCacheInput> &loadedInputs = {},
                                                                 std::vector<ShaderCacheInput> *matchedInputs = nullptr,
                                                                 const std::string &buildCache = {});
bool StoreShaderAuthorProgram(const std::string &cacheDirectory, std::string_view selection,
                              const std::vector<ShaderCacheInput> &inputs, const ShaderAuthorProgramRecord &record);
} // namespace infernux
