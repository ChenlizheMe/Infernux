#include "InxNeuralAsset.h"

#include <nlohmann/json.hpp>
#include <platform/filesystem/InxPath.h>
#include <platform/filesystem/VfsMount.h>

#include <stdexcept>
#include <filesystem>
#include <limits>
#include <unordered_set>

namespace infernux
{

InxNeuralAsset::InxNeuralAsset(std::string assetKey, std::string formatVersion, std::string metadataJson,
                               std::vector<NeuralTensorSpec> tensors)
    : m_assetKey(std::move(assetKey)), m_formatVersion(std::move(formatVersion)),
      m_metadataJson(std::move(metadataJson)), m_tensors(std::move(tensors))
{
}

void InxNeuralAsset::AttachBlob(const std::string &tensorName, std::shared_ptr<const SharedNeuralBlob> blob)
{
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    m_blobs[tensorName] = std::move(blob);
}

std::shared_ptr<const SharedNeuralBlob> InxNeuralAsset::GetBlob(const std::string &tensorName) const
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    const auto it = m_blobs.find(tensorName);
    return it != m_blobs.end() ? it->second : nullptr;
}

size_t InxNeuralAsset::GetResidentBytes() const noexcept
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    size_t total = 0;
    for (const auto &[_, blob] : m_blobs) {
        if (blob)
            total += blob->byteSize;
    }
    return total;
}

size_t InxNeuralAsset::GetBlobCount() const noexcept
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    return m_blobs.size();
}

NeuralWeightRegistry &NeuralWeightRegistry::Instance()
{
    static NeuralWeightRegistry *instance = new NeuralWeightRegistry();
    return *instance;
}

std::shared_ptr<InxNeuralAsset> NeuralWeightRegistry::LoadOrGetFromVfs(const std::string &assetKey,
                                                                       const std::string &archiveFilePath,
                                                                       bool preferMmap)
{
    const auto archivePath = std::filesystem::weakly_canonical(ToFsPath(archiveFilePath));
    FileInput input(archivePath);
    const auto revision = input.InspectRevision();
    const auto source = FromFsPath(archivePath) + ":" + std::to_string(revision.data.size) + ":" +
                        std::to_string(revision.data.modified.first) + ":" +
                        std::to_string(revision.data.modified.second) + ":" +
                        std::to_string(revision.identity.first) + ":" + std::to_string(revision.identity.second) + ":" +
                        std::to_string(revision.changed.first) + ":" + std::to_string(revision.changed.second);
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        const auto existing = m_assets.find(assetKey);
        const auto existingSource = m_sources.find(assetKey);
        if (existing != m_assets.end() && existing->second && existingSource != m_sources.end() &&
            existingSource->second == source)
            return existing->second;
    }

    auto mount = std::make_shared<vfs::InxPackVfsMount>("neural-" + assetKey, "", ToFsPath(archiveFilePath), 0, preferMmap);
    const auto &manifest = mount->GetManifest();
    if (!manifest.textHeader || manifest.textHeader->empty())
        throw std::runtime_error("InxNeuralAsset requires an INM JSON text header: " + archiveFilePath);

    const nlohmann::json header = nlohmann::json::parse(*manifest.textHeader);
    const std::string version = header.value("format", std::string("inm2"));
    const std::string kind = header.value("kind", std::string{});
    if (!((version == "inm3" && (kind == "neural_asset_v3" || kind == "checkpoint_v3")) ||
          (version == "inm2" && (kind == "model" || kind == "checkpoint") &&
           header.value("dtype", std::string{}) == "float32-le")))
        throw std::runtime_error("Unsupported INM neural asset format or capabilities");

    std::vector<NeuralTensorSpec> specs;
    if (header.contains("tensors") && header["tensors"].is_array()) {
        for (const auto &row : header["tensors"]) {
            NeuralTensorSpec spec;
            spec.name = row.value("name", std::string{});
            spec.entryPath = row.value("entry", std::string{});
            spec.dtype = row.value("dtype", std::string("float32"));
            if (row.contains("shape") && row["shape"].is_array()) {
                for (const auto &dim : row["shape"])
                    spec.shape.push_back(dim.get<int64_t>());
            }
            spec.byteSize = row.value("bytes", uint64_t{0});
            spec.requiresGrad = row.value("requires_grad", false);
            spec.isBuffer = row.value("is_buffer", false);
            if (row.contains("quant") && row["quant"].is_object() && !row["quant"].is_null()) {
                const auto &q = row["quant"];
                spec.quantScale = q.value("scale", 1.0);
                spec.quantZeroPoint = q.value("zero_point", int64_t{0});
                spec.quantGroupSize = q.value("group_size", int64_t{0});
            }
            specs.push_back(std::move(spec));
        }
    } else if (header.contains("definition") && header["definition"].contains("parameters")) {
        const auto &params = header["definition"]["parameters"];
        for (size_t idx = 0; idx < params.size(); ++idx) {
            const auto &row = params[idx];
            NeuralTensorSpec spec;
            spec.name = row.value("name", std::to_string(idx));
            spec.entryPath = "parameters/" + std::to_string(idx) + ".f32";
            spec.dtype = "float32";
            uint64_t elems = 1;
            if (row.contains("shape") && row["shape"].is_array()) {
                for (const auto &dim : row["shape"]) {
                    const int64_t d = dim.get<int64_t>();
                    if (d < 0 || (d && elems > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)))
                        throw std::runtime_error("Invalid INM parameter dimensions");
                    spec.shape.push_back(d);
                    elems *= static_cast<uint64_t>(d);
                }
            }
            if (elems > std::numeric_limits<uint64_t>::max() / 4)
                throw std::runtime_error("INM parameter byte size overflow");
            spec.byteSize = elems * 4ULL;
            spec.requiresGrad = row.value("requires_grad", true);
            specs.push_back(std::move(spec));
        }
        if (header.contains("buffers")) {
            size_t idx = 0;
            for (const auto &row : header.at("buffers")) {
                NeuralTensorSpec spec;
                spec.name = row.at("name").get<std::string>();
                spec.entryPath = "buffers/" + std::to_string(idx++) + ".f32";
                spec.dtype = row.at("dtype").get<std::string>();
                uint64_t elems = 1;
                for (const auto &dim : row.at("shape")) {
                    const int64_t d = dim.get<int64_t>();
                    if (d < 0 || (d && elems > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)))
                        throw std::runtime_error("Invalid INM buffer dimensions");
                    spec.shape.push_back(d);
                    elems *= static_cast<uint64_t>(d);
                }
                if (elems > std::numeric_limits<uint64_t>::max() / 4)
                    throw std::runtime_error("INM buffer byte size overflow");
                spec.byteSize = elems * 4;
                spec.isBuffer = true;
                specs.push_back(std::move(spec));
            }
        }
    } else {
        throw std::runtime_error("INM neural asset has no tensor table");
    }

    std::unordered_set<std::string> names, entries;
    for (const auto &spec : specs) {
        const auto entry = mount->Stat(spec.entryPath);
        if (spec.name.empty() || !names.insert(spec.name).second || !entries.insert(spec.entryPath).second ||
            !entry || entry->rawBytes != spec.byteSize || spec.byteSize > std::numeric_limits<size_t>::max())
            throw std::runtime_error("Invalid INM tensor name, entry or byte size");
        for (const auto dim : spec.shape)
            if (dim < 0)
                throw std::runtime_error("Invalid INM tensor dimensions");
    }
    auto asset = std::make_shared<InxNeuralAsset>(assetKey, version, *manifest.textHeader, specs);
    for (const auto &spec : specs) {
        auto blob = std::make_shared<SharedNeuralBlob>();
        blob->byteSize = static_cast<size_t>(spec.byteSize);
        if (preferMmap) {
            if (auto mapped = mount->TryMapSlice(spec.entryPath, 0, blob->byteSize)) {
                blob->mappedPtr = mapped->data;
                blob->mappedOwner = mapped->lifetimeOwner;
                asset->AttachBlob(spec.name, std::move(blob));
                continue;
            }
        }
        blob->ownedBytes.resize(blob->byteSize);
        if (blob->byteSize > 0)
            if (mount->ReadRange(spec.entryPath, 0, blob->ownedBytes.data(), blob->byteSize) != blob->byteSize)
                throw std::runtime_error("Incomplete INM tensor read");
        asset->AttachBlob(spec.name, std::move(blob));
    }

    std::unique_lock<std::shared_mutex> lock(m_mutex);
    // A replaced file publishes a new bank. Existing worlds retain the old
    // shared_ptr and its mapping until they release that generation.
    if (const auto it = m_sources.find(assetKey); it != m_sources.end() && it->second == source)
        return m_assets.at(assetKey);
    m_assets[assetKey] = asset;
    m_sources[assetKey] = source;
    return asset;
}

std::shared_ptr<InxNeuralAsset> NeuralWeightRegistry::RegisterAsset(std::shared_ptr<InxNeuralAsset> asset)
{
    if (!asset)
        throw std::invalid_argument("Cannot register null InxNeuralAsset");
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    m_assets[asset->GetAssetKey()] = asset;
    m_sources.erase(asset->GetAssetKey());
    return asset;
}

std::shared_ptr<InxNeuralAsset> NeuralWeightRegistry::Find(const std::string &assetKey) const
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    const auto it = m_assets.find(assetKey);
    return it != m_assets.end() ? it->second : nullptr;
}

bool NeuralWeightRegistry::Evict(const std::string &assetKey)
{
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    m_sources.erase(assetKey);
    return m_assets.erase(assetKey) > 0;
}

void NeuralWeightRegistry::Clear()
{
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    m_assets.clear();
    m_sources.clear();
}

size_t NeuralWeightRegistry::TotalResidentBytes() const
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    size_t total = 0;
    for (const auto &[_, asset] : m_assets) {
        if (asset)
            total += asset->GetResidentBytes();
    }
    return total;
}

size_t NeuralWeightRegistry::CachedAssetCount() const
{
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    return m_assets.size();
}

} // namespace infernux
