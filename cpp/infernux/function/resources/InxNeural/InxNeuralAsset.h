#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

struct NeuralTensorSpec
{
    std::string name;
    std::string entryPath;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t byteSize = 0;
    bool requiresGrad = false;
    bool isBuffer = false;
    double quantScale = 1.0;
    int64_t quantZeroPoint = 0;
    int64_t quantGroupSize = 0;
};

/// Read-only host weight storage that runtime worlds can share.
struct SharedNeuralBlob
{
    std::vector<uint8_t> ownedBytes;
    const uint8_t *mappedPtr = nullptr;
    size_t byteSize = 0;
    std::shared_ptr<const void> mappedOwner;

    [[nodiscard]] const uint8_t *Data() const noexcept
    {
        return mappedPtr != nullptr ? mappedPtr : ownedBytes.data();
    }
};

class InxNeuralAsset
{
  public:
    InxNeuralAsset(std::string assetKey, std::string formatVersion, std::string metadataJson,
                   std::vector<NeuralTensorSpec> tensors);
    ~InxNeuralAsset() = default;

    [[nodiscard]] const std::string &GetAssetKey() const noexcept
    {
        return m_assetKey;
    }
    [[nodiscard]] const std::string &GetFormatVersion() const noexcept
    {
        return m_formatVersion;
    }
    [[nodiscard]] const std::string &GetMetadataJson() const noexcept
    {
        return m_metadataJson;
    }
    [[nodiscard]] const std::vector<NeuralTensorSpec> &GetTensors() const noexcept
    {
        return m_tensors;
    }

    void AttachBlob(const std::string &tensorName, std::shared_ptr<const SharedNeuralBlob> blob);
    [[nodiscard]] std::shared_ptr<const SharedNeuralBlob> GetBlob(const std::string &tensorName) const;
    [[nodiscard]] size_t GetResidentBytes() const noexcept;
    [[nodiscard]] size_t GetBlobCount() const noexcept;

  private:
    std::string m_assetKey;
    std::string m_formatVersion;
    std::string m_metadataJson;
    std::vector<NeuralTensorSpec> m_tensors;
    mutable std::shared_mutex m_mutex;
    std::unordered_map<std::string, std::shared_ptr<const SharedNeuralBlob>> m_blobs;
};

/// Process-wide deduplicated neural weight bank keyed by AssetGuid128 or VFS/content key.
/// Bind the same read-only weight storage in multiple runtime worlds.
class NeuralWeightRegistry
{
  public:
    static NeuralWeightRegistry &Instance();

    std::shared_ptr<InxNeuralAsset> LoadOrGetFromVfs(const std::string &assetKey, const std::string &vfsArchiveOrDir,
                                                     bool preferMmap = true);
    std::shared_ptr<InxNeuralAsset> RegisterAsset(std::shared_ptr<InxNeuralAsset> asset);
    [[nodiscard]] std::shared_ptr<InxNeuralAsset> Find(const std::string &assetKey) const;
    bool Evict(const std::string &assetKey);
    void Clear();
    [[nodiscard]] size_t TotalResidentBytes() const;
    [[nodiscard]] size_t CachedAssetCount() const;

  private:
    mutable std::shared_mutex m_mutex;
    std::unordered_map<std::string, std::shared_ptr<InxNeuralAsset>> m_assets;
    std::unordered_map<std::string, std::string> m_sources;
};

} // namespace infernux
