#pragma once

#include "RayGeometry.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace infernux::raytracing
{

/// Append one static hierarchy to a private page over one or more work windows.
class RayWideBvhBuild
{
  public:
    RayWideBvhBuild(const RayMesh &mesh, uint32_t triangleBase, RayMeshPage &page);
    [[nodiscard]] bool Advance(uint32_t &budget);
    [[nodiscard]] uint32_t Root() const noexcept
    {
        return m_root;
    }

  private:
    void Encode(uint32_t source, uint32_t target);

    const RayMesh &m_mesh;
    RayMeshPage &m_page;
    uint32_t m_triangleBase;
    uint32_t m_root;
    std::vector<std::pair<uint32_t, uint32_t>> m_pending;
};

} // namespace infernux::raytracing
