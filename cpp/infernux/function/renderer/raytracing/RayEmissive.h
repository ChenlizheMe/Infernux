#pragma once

#include "RayGeometry.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace infernux::raytracing
{

struct RayEmissiveSource
{
    uint32_t surfaceId;
    uint32_t triangleStart;
    uint32_t triangleCount;
    float power;
};

// O(instances + emissive triangles), entirely on the existing budgeted build.
// A surface owns one contiguous BLAS slice, giving reciprocal lookup O(1).
class RayEmissiveBuild
{
  public:
    RayEmissiveBuild(const std::vector<RayEmissiveSource> &sources, const std::vector<float> &areas,
                     RayInstancePage &page, size_t surfaceCount, bool unboundedSpatialShare = false)
        : m_sources(sources), m_areas(areas), m_page(page), m_unbounded(unboundedSpatialShare), m_done(sources.empty())
    {
        if (!m_done) {
            page.emissiveRanges.resize(surfaceCount);
            page.emissiveBounds.resize(2);
            size_t count = 0;
            for (const auto &source : sources)
                count += source.triangleCount;
            page.emissiveTriangles.reserve(count);
        }
    }

    bool Advance(uint32_t budget)
    {
        while (budget && !m_done) {
            if (m_instance < m_page.instances.size()) {
                m_page.emissiveRanges[m_page.instances[m_instance].surfaceId][3] = static_cast<uint32_t>(m_instance);
                ++m_instance;
            } else if (m_source < m_sources.size()) {
                const auto &source = m_sources[m_source];
                auto &range = m_page.emissiveRanges[source.surfaceId];
                if (!m_triangle) {
                    range[0] = static_cast<uint32_t>(m_page.emissiveTriangles.size());
                    range[1] = source.triangleCount;
                    range[2] = source.triangleStart;
                    m_currentAreaScale = 1.0;
                    const uint32_t instanceIndex = range[3];
                    if (!m_unbounded && m_page.topology && instanceIndex < m_page.instances.size() &&
                        instanceIndex < m_page.topology->primitiveOrder.size()) {
                        const uint32_t sourceIndex = m_page.topology->primitiveOrder[instanceIndex];
                        if (sourceIndex < m_page.sourceBounds.size())
                            m_spatialBounds.Include(m_page.sourceBounds[sourceIndex]);
                        else
                            m_unbounded = true;
                        const auto &inst = m_page.instances[instanceIndex];
                        const glm::vec3 c0(inst.objectToWorldX[0], inst.objectToWorldY[0], inst.objectToWorldZ[0]);
                        const glm::vec3 c1(inst.objectToWorldX[1], inst.objectToWorldY[1], inst.objectToWorldZ[1]);
                        const glm::vec3 c2(inst.objectToWorldX[2], inst.objectToWorldY[2], inst.objectToWorldZ[2]);
                        const glm::vec3 n0 = glm::cross(c1, c2);
                        const glm::vec3 n1 = glm::cross(c2, c0);
                        const glm::vec3 n2 = glm::cross(c0, c1);
                        m_currentAreaScale =
                            std::sqrt(double(glm::dot(n0, n0)) + double(glm::dot(n1, n1)) + double(glm::dot(n2, n2)));
                    } else {
                        m_unbounded = true;
                    }
                }
                const auto triangle = source.triangleStart + static_cast<uint32_t>(m_triangle);
                const double localFlux = double(source.power) * m_areas[triangle];
                m_total += localFlux;
                m_worldTotal += localFlux * m_currentAreaScale;
                m_page.emissiveTriangles.push_back({range[3], triangle, source.surfaceId, 0u});
                if (++m_triangle == source.triangleCount) {
                    ++m_source;
                    m_triangle = 0;
                }
            } else if (m_normalize < m_page.emissiveTriangles.size()) {
                auto &record = m_page.emissiveTriangles[m_normalize];
                const auto &source = m_sources[m_normalizeSource];
                m_prefix += double(source.power) * m_areas[record[1]];
                const auto count = m_page.emissiveTriangles.size();
                const float cdf = m_total > 0.0 ? static_cast<float>(m_prefix / m_total)
                                                : static_cast<float>(double(m_normalize + 1) / count);
                record[3] = Bits(cdf);
                ++m_normalize;
                if (++m_normalizeTriangle == source.triangleCount) {
                    ++m_normalizeSource;
                    m_normalizeTriangle = 0;
                }
            } else {
                const bool finiteBounds = !m_unbounded && std::isfinite(m_worldTotal) &&
                                          m_spatialBounds.minimum.x <= m_spatialBounds.maximum.x &&
                                          m_spatialBounds.minimum.y <= m_spatialBounds.maximum.y &&
                                          m_spatialBounds.minimum.z <= m_spatialBounds.maximum.z;
                if (finiteBounds) {
                    const float fluxScale = static_cast<float>(
                        std::min(m_worldTotal, double((std::numeric_limits<float>::max)())));
                    m_page.emissiveBounds[0] = {Bits(m_spatialBounds.minimum.x), Bits(m_spatialBounds.minimum.y),
                                                Bits(m_spatialBounds.minimum.z), Bits(fluxScale)};
                    m_page.emissiveBounds[1] = {Bits(m_spatialBounds.maximum.x), Bits(m_spatialBounds.maximum.y),
                                                Bits(m_spatialBounds.maximum.z), 0u};
                } else {
                    m_page.emissiveBounds[0] = {0u, 0u, 0u, Bits(std::numeric_limits<float>::infinity())};
                    m_page.emissiveBounds[1] = {0u, 0u, 0u, 0u};
                }
                m_done = true;
            }
            --budget;
        }
        return m_done;
    }

  private:
    static uint32_t Bits(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }
    const std::vector<RayEmissiveSource> &m_sources;
    const std::vector<float> &m_areas;
    RayInstancePage &m_page;
    spatial::Bounds m_spatialBounds;
    size_t m_instance = 0, m_source = 0, m_triangle = 0, m_normalize = 0;
    size_t m_normalizeSource = 0, m_normalizeTriangle = 0;
    double m_total = 0.0, m_worldTotal = 0.0, m_currentAreaScale = 1.0, m_prefix = 0.0;
    bool m_unbounded = false;
    bool m_done;
};

} // namespace infernux::raytracing
