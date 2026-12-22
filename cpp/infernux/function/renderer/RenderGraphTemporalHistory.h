#pragma once

#include "RenderGraphDescription.h"
#include "RenderGraphWork.h"
#include "rhi/RhiCommand.h"
#include "rhi/RhiRasterPass.h"
#include "rhi/RhiRenderTexture.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <optional>

namespace infernux
{

struct GraphTemporalHistory
{
    std::array<std::shared_ptr<rhi::RenderTexture>, 2> targets{};
    std::string readName;
    std::string writeName;
    rhi::PixelFormat format = rhi::PixelFormat::Undefined;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t residentBytes = 0;
    uint32_t readIndex = 0;
    bool valid = false;
    bool storage = false;
    rhi::PipelineStage sampleStages = rhi::RenderTextureSampleStages;
    bool dependsOnRayWorld = false;
    bool respondsToLighting = false;

    [[nodiscard]] auto Read() const
    {
        return targets[readIndex]->Acquire();
    }
    [[nodiscard]] auto Write() const
    {
        return targets[readIndex ^ 1u]->Acquire();
    }
    void Invalidate() noexcept
    {
        readIndex = 0;
        valid = false;
    }
    void Accept() noexcept
    {
        readIndex ^= 1u;
        valid = true;
    }

    void RecordClear(const rhi::CommandEncoder &encoder, const rhi::RenderTextureGeneration &image) const
    {
        rhi::RasterPassDescription clear;
        clear.width = width;
        clear.height = height;
        clear.colorCount = 1;
        clear.colors[0].view = image.color->GetView();
        clear.colors[0].format = format;
        clear.colors[0].load = rhi::AttachmentLoad::Clear;
        encoder.RasterPass(clear, "__HistoryInit", [](const rhi::GraphicsCommandEncoder &) {});
    }
};

/// Texture ownership and logical read/write rotation belong to the view graph.
/// Recording adapters supply version bindings and layout transitions.
class GraphTemporalHistories
{
  public:
    [[nodiscard]] auto &Entries() noexcept
    {
        return m_entries;
    }
    [[nodiscard]] const auto &Entries() const noexcept
    {
        return m_entries;
    }

    void Prepare(rhi::Device &device, const RenderGraphDescription &graph, uint32_t width, uint32_t height,
                 std::string_view omittedHistory = {});
    void Accept() noexcept
    {
        for (auto &entry : m_entries)
            entry.second.Accept();
    }

    [[nodiscard]] bool NeedsClear() const noexcept
    {
        return std::any_of(m_entries.begin(), m_entries.end(), [](const auto &entry) { return !entry.second.valid; });
    }

  private:
    std::unordered_map<std::string, GraphTemporalHistory> m_entries;
};

/// View-local Work inputs, frozen with the live schedule.
struct GraphWorkReadLayout
{
    std::vector<const GraphTextureDesc *> textures;
    std::vector<const GraphTemporalHistory *> histories;
    bool usesViewLights = false;
    bool usesWorldSurfaces = false;
};

template <class Histories>
GraphWorkReadLayout MakeGraphWorkReadLayout(const RenderGraphDescription &graph, const RenderGraphWorkStorage &storage,
                                            const GraphWorkSchedule &live, const Histories &histories)
{
    GraphWorkReadLayout layout;
    const auto used = CollectGraphWorkResources(graph, storage, live);
    for (const auto &buffer : graph.buffers) {
        if (!used.count(buffer.name))
            continue;
        layout.usesViewLights |= buffer.frameBuffer == GraphFrameBuffer::ViewLights;
        layout.usesWorldSurfaces |= buffer.frameBuffer == GraphFrameBuffer::WorldSurfaces;
    }
    for (const auto &texture : graph.textures) {
        if (!used.count(texture.name) || texture.IsWorldRayPage())
            continue;
        layout.textures.push_back(&texture);
        if (texture.IsTemporalHistory()) {
            const GraphTemporalHistory *history = &histories.at(texture.temporalKey);
            if (std::find(layout.histories.begin(), layout.histories.end(), history) == layout.histories.end())
                layout.histories.push_back(history);
        }
    }
    return layout;
}

/// Immutable preparations keyed by the history sides and live view buffers.
/// Callers clear the slots when the graph or other captured publications change.
template <class Snapshot> class GraphWorkReadCache
{
  public:
    std::optional<GraphWorkReadLayout> layout;

    [[nodiscard]] Snapshot Select(const GraphWorkViewBuffers &view = {})
    {
        m_view = view;
        m_indices.resize(layout->histories.size());
        std::transform(layout->histories.begin(), layout->histories.end(), m_indices.begin(),
                       [](const auto *history) { return history->readIndex; });
        for (auto entry = m_entries.begin(); entry != End(); ++entry) {
            if (!entry->snapshot || entry->indices != m_indices || !(entry->view == m_view))
                continue;
            if (entry != m_entries.begin())
                std::iter_swap(entry, m_entries.begin());
            return m_entries[0].snapshot;
        }
        return {};
    }

    Snapshot Store(Snapshot snapshot)
    {
        auto end = End();
        auto evicted = std::move(std::prev(end)->snapshot);
        std::move_backward(m_entries.begin(), std::prev(end), end);
        m_entries[0] = {std::move(snapshot), m_indices, m_view};
        return evicted;
    }

    std::array<Snapshot, 4> ClearSnapshots()
    {
        std::array<Snapshot, 4> retired;
        for (size_t i = 0; i < retired.size(); ++i)
            retired[i] = std::move(m_entries[i].snapshot);
        m_entries = {};
        m_view = {};
        return retired;
    }

    [[nodiscard]] bool HasSnapshots() const noexcept
    {
        return static_cast<bool>(m_entries[0].snapshot);
    }

  private:
    struct Entry
    {
        Snapshot snapshot;
        std::vector<uint32_t> indices;
        GraphWorkViewBuffers view;
    };
    // Two temporal sides for each of the two frame slots when lights are live.
    auto End() noexcept
    {
        return m_entries.begin() + (layout->usesViewLights ? 4 : 2);
    }

    std::array<Entry, 4> m_entries{};
    std::vector<uint32_t> m_indices;
    GraphWorkViewBuffers m_view;
};

/// Both devices retain the logical pair across graph rebuilds. The encoder
/// binds the selected generation and initializes invalid history to zero.
inline void GraphTemporalHistories::Prepare(rhi::Device &device, const RenderGraphDescription &graph, uint32_t width,
                                            uint32_t height, std::string_view omittedHistory)
{
    struct Pair
    {
        const GraphTextureDesc *read = nullptr;
        const GraphTextureDesc *write = nullptr;
    };
    std::unordered_map<std::string, Pair> requested;
    for (const auto &texture : graph.textures) {
        if (texture.temporalKey == omittedHistory)
            continue;
        if (texture.role == GraphTextureRole::TemporalRead)
            requested[texture.temporalKey].read = &texture;
        else if (texture.role == GraphTextureRole::TemporalWrite)
            requested[texture.temporalKey].write = &texture;
    }
    for (auto it = m_entries.begin(); it != m_entries.end();)
        it = requested.count(it->first) ? std::next(it) : m_entries.erase(it);
    if (requested.empty())
        return;
    const auto storageTextures = CollectGraphWorkStorageTextures(graph);
    for (const auto &[key, pair] : requested) {
        const auto &desc = *pair.read;
        const auto [targetWidth, targetHeight] = desc.ResolveExtent(width, height);
        const bool storage = storageTextures.count(desc.name) || storageTextures.count(pair.write->name);
        auto &history = m_entries[key];
        if (!history.targets[0] || history.width != targetWidth || history.height != targetHeight ||
            history.format != desc.format || history.storage != storage) {
            rhi::RenderTextureDesc allocation;
            allocation.width = targetWidth;
            allocation.height = targetHeight;
            allocation.colorFormat = desc.format;
            allocation.storage = storage;
            // Float32 histories can be loaded even on devices without float32 texture filtering.
            if (!device.GetCapabilities().CheckFormat(desc.format, rhi::FormatFeature::FilterLinear).IsSupported())
                allocation.filter = rhi::FilterMode::Nearest;
            std::array<std::shared_ptr<rhi::RenderTexture>, 2> targets;
            for (uint32_t index = 0; index < targets.size(); ++index)
                targets[index] = std::make_shared<rhi::RenderTexture>(
                    device, "History/" + key + "/" + std::to_string(index), allocation);
            history.residentBytes =
                targets[0]->Acquire()->GetResidentBytes() + targets[1]->Acquire()->GetResidentBytes();
            history.targets = std::move(targets);
            history.width = targetWidth;
            history.height = targetHeight;
            history.format = desc.format;
            history.storage = storage;
            history.Invalidate();
        }
        const bool compute =
            !graph.workBindings.empty() && std::any_of(graph.passes.begin(), graph.passes.end(), [&](const auto &pass) {
                return pass.type == GraphPassType::Compute &&
                       (pass.ReadsTexture(pair.read->name) || pass.ReadsTexture(pair.write->name) ||
                        pass.WritesTexture(pair.write->name));
            });
        history.sampleStages = compute ? rhi::RenderTextureSampleStages | rhi::PipelineStage::ComputeShader
                                       : rhi::RenderTextureSampleStages;
        if (history.dependsOnRayWorld != desc.dependsOnRayWorld ||
            history.respondsToLighting != desc.respondsToLighting) {
            history.dependsOnRayWorld = desc.dependsOnRayWorld;
            history.respondsToLighting = desc.respondsToLighting;
            history.Invalidate();
        }
        history.readName = pair.read->name;
        history.writeName = pair.write->name;
    }
}

} // namespace infernux
