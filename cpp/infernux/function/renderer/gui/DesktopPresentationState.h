#pragma once

#include <algorithm>
#include <cstdint>

namespace infernux
{

/// Cached desktop pixels need another presentation only after their inputs
/// change. A receipt acknowledges the inputs recorded for that image, never
/// newer UI or texture changes that arrived while presentation was pending.
class DesktopPresentationState
{
  public:
    void Invalidate() noexcept
    {
        ++m_revision;
    }

    [[nodiscard]] uint64_t Revision() const noexcept
    {
        return m_revision;
    }

    [[nodiscard]] bool NeedsPresentation() const noexcept
    {
        return m_presentedRevision != m_revision;
    }

    void Acknowledge(uint64_t revision) noexcept
    {
        m_presentedRevision = std::max(m_presentedRevision, revision);
    }

  private:
    uint64_t m_revision = 1; // The initial window image is always required.
    uint64_t m_presentedRevision = 0;
};

} // namespace infernux
