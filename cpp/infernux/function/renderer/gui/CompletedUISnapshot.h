#pragma once

#include <memory>
#include <utility>

namespace infernux
{
class RenderWorldFrame;
/// The World which produced UI commands. Each backend owns the command and device storage.
class CompletedUISnapshot
{
  public:
    virtual ~CompletedUISnapshot() = default;
    [[nodiscard]] const std::shared_ptr<const RenderWorldFrame> &World() const noexcept
    {
        return m_world;
    }

  protected:
    explicit CompletedUISnapshot(std::shared_ptr<const RenderWorldFrame> world) : m_world(std::move(world))
    {
    }

  private:
    std::shared_ptr<const RenderWorldFrame> m_world;
};
using CompletedUIFrame = std::shared_ptr<const CompletedUISnapshot>;
} // namespace infernux
