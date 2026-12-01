#pragma once

#include "RenderIdentity.h"
#include "RendererParameterBlock.h"
#include "rhi/RhiComputeBuffer.h"
#include <function/resources/InxMaterial/InxMaterial.h>
#include <limits>
#include <stdexcept>

namespace infernux
{

/// Author-owned selection for a graph material pass. Entries retain identities,
/// not geometry: the pass consumes the camera's current RenderWorld publication.
/// Mutations belong to the owner-thread update phase, before native recording.
class RendererSelection
{
  public:
    explicit RendererSelection(std::shared_ptr<InxMaterial> material) : m_material(std::move(material))
    {
        if (!m_material)
            throw std::invalid_argument("RendererSelection requires a material");
    }

    void Set(const RenderProxyHandle &renderer, int submesh = -1, const DrawParameterBlock *parameters = nullptr)
    {
        const auto key = Key(renderer, submesh);
        auto captured = parameters ? parameters->Capture(*m_material) : nullptr;
        m_entries.insert_or_assign(key, std::move(captured));
        ++m_revision;
    }

    bool Remove(const RenderProxyHandle &renderer, int submesh = -1)
    {
        const bool removed = m_entries.erase(Key(renderer, submesh)) != 0;
        if (removed)
            ++m_revision;
        return removed;
    }

    void Clear()
    {
        if (!m_entries.empty()) {
            m_entries.clear();
            ++m_revision;
        }
    }

    /// A non-null pointer means selected, even when its parameter block is null.
    /// An exact submesh entry takes precedence over the all-submeshes entry.
    [[nodiscard]] const std::shared_ptr<const RendererParameterBlock> *Find(RenderDrawIdentity draw) const noexcept
    {
        auto found = m_entries.find(draw);
        if (found == m_entries.end()) {
            draw.primitiveIndex = std::numeric_limits<uint32_t>::max();
            found = m_entries.find(draw);
        }
        return found == m_entries.end() ? nullptr : &found->second;
    }

    [[nodiscard]] std::shared_ptr<RendererSelection> CaptureRenderPublication() const
    {
        auto material = m_material->CaptureRenderPublication();
        if (auto previous = m_publication.lock(); previous && previous->m_revision == m_revision &&
                                                  previous->Material() == material && BufferAllocationsMatch(*previous))
            return previous;

        auto result = std::make_shared<RendererSelection>(std::move(material));
        result->m_revision = m_revision;
        result->m_entries = m_entries;
        for (auto &[identity, block] : result->m_entries) {
            if (!block || block->buffers.empty())
                continue;
            auto captured = std::make_shared<RendererParameterBlock>(*block);
            for (auto &[name, buffer] : captured->buffers)
                if (buffer && !buffer->GetAllocation()->IsGraphWritable())
                    buffer = buffer->Freeze();
            block = std::move(captured);
        }
        m_publication = result;
        return result;
    }

    [[nodiscard]] const std::shared_ptr<InxMaterial> &Material() const noexcept
    {
        return m_material;
    }
    [[nodiscard]] size_t Size() const noexcept
    {
        return m_entries.size();
    }
    [[nodiscard]] uint64_t Revision() const noexcept
    {
        return m_revision;
    }

  private:
    bool BufferAllocationsMatch(const RendererSelection &publication) const
    {
        for (const auto &[identity, block] : m_entries) {
            if (!block || block->buffers.empty())
                continue;
            const auto &published = publication.m_entries.at(identity);
            for (const auto &[name, buffer] : block->buffers)
                if (buffer && published->buffers.at(name)->GetAllocation() != buffer->GetAllocation())
                    return false;
        }
        return true;
    }

    static RenderDrawIdentity Key(const RenderProxyHandle &renderer, int submesh)
    {
        if (!renderer.IsValid() || !renderer.IsSceneBacked())
            throw std::invalid_argument("RendererSelection requires a live scene renderer");
        if (submesh < -1)
            throw std::invalid_argument("submesh must be -1 (all) or a non-negative index");
        return renderer.MakeDrawIdentity(static_cast<uint32_t>(submesh));
    }

    const std::shared_ptr<InxMaterial> m_material;
    std::unordered_map<RenderDrawIdentity, std::shared_ptr<const RendererParameterBlock>, RenderDrawIdentityHash>
        m_entries;
    uint64_t m_revision = 0;
    mutable std::weak_ptr<RendererSelection> m_publication;
};

} // namespace infernux
