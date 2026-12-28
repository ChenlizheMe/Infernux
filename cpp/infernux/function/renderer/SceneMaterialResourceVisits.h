#pragma once

#include "InxRenderStruct.h"

#include <unordered_map>

namespace infernux
{

/// One resource scan of a view. Only the source-material path can share reads
/// across renderers. Overrides and selections still visit the submitted list.
class SceneMaterialResourceVisits
{
  public:
    SceneMaterialResourceVisits() = default;
    SceneMaterialResourceVisits(const SceneMaterialResourceVisits &) = delete;
    SceneMaterialResourceVisits &operator=(const SceneMaterialResourceVisits &) = delete;

    struct Entry
    {
        bool prepared = false;
        bool shadowChecked = false;

        // A culled instance must not hide a later visible one. A renderer
        // buffer is a separate binding and never consumes the shared slot.
        [[nodiscard]] bool IncludeDirect(const DrawCall &draw) noexcept
        {
            if (!draw.frustumVisible)
                return false;
            if (draw.parameterBlock && !draw.parameterBlock->buffers.empty())
                return true;
            const auto bit = 1u << static_cast<unsigned>(DrawSetForDomain(draw.identity.domain));
            if (visibleSets & bit)
                return false;
            visibleSets |= bit;
            return true;
        }

      private:
        unsigned visibleSets = 0;
    };

    [[nodiscard]] Entry &For(const InxMaterial &material)
    {
        if (m_lastMaterial != &material) {
            m_lastEntry = &m_entries[&material];
            m_lastMaterial = &material;
        }
        return *m_lastEntry;
    }

  private:
    std::unordered_map<const InxMaterial *, Entry> m_entries;
    const InxMaterial *m_lastMaterial = nullptr;
    Entry *m_lastEntry = nullptr;
};

} // namespace infernux
