#include "RayWideBvh.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infernux::raytracing
{
namespace
{
using spatial::Bounds;
using spatial::BvhNode;
using spatial::kBvhLeafBit;

constexpr uint32_t WideArity = 8;
constexpr uint32_t SlotTriangles = 3;
static_assert(spatial::kBvhLeafCapacity <= WideArity / 2);
static_assert(spatial::kBvhLeafCapacity <= SlotTriangles * (WideArity / 2));

struct Unit
{
    bool inner = false;
    uint32_t node = 0;
    uint32_t firstTriangle = 0;
    uint32_t triangleCount = 0;
    Bounds bounds;
};

bool IsLeaf(const BvhNode &node) noexcept
{
    return (node.second & kBvhLeafBit) != 0;
}

uint32_t LeafCount(const BvhNode &node) noexcept
{
    return node.second & ~kBvhLeafBit;
}

uint32_t SlotsOf(const BvhNode &node, bool splitLeaves) noexcept
{
    if (!IsLeaf(node))
        return 1u;
    return splitLeaves ? (LeafCount(node) + SlotTriangles - 1u) / SlotTriangles : 1u;
}

Bounds NodeBounds(const BvhNode &node) noexcept
{
    return {{node.minimum[0], node.minimum[1], node.minimum[2]}, {node.maximum[0], node.maximum[1], node.maximum[2]}};
}

glm::vec3 Position(const RayMesh &mesh, uint32_t vertex)
{
    const auto &p = mesh.positions[vertex];
    return {p.x, p.y, p.z};
}

Bounds TriangleBounds(const RayMesh &mesh, uint32_t first, uint32_t count)
{
    Bounds bounds;
    for (uint32_t i = first; i < first + count; ++i) {
        const auto &triangle = mesh.triangles[i];
        for (const auto vertex : {triangle.a, triangle.b, triangle.c}) {
            const auto p = Position(mesh, vertex);
            bounds.Include({p, p});
        }
    }
    return bounds;
}

/// Greedily open the largest inner child until eight slots are in use.
template <typename LeafBoundsFn>
size_t CollapseHierarchy(const std::vector<BvhNode> &nodes, uint32_t index, std::array<Unit, WideArity> &units,
                         bool splitLeaves, LeafBoundsFn &&leafBounds)
{
    std::array<uint32_t, WideArity> children;
    size_t childCount = 1;
    const auto &node = nodes[index];
    if (IsLeaf(node)) {
        children[0] = index;
    } else {
        children[0] = node.first;
        children[1] = node.second;
        childCount = 2;
        for (;;) {
            uint32_t slots = 0;
            for (size_t i = 0; i < childCount; ++i)
                slots += SlotsOf(nodes[children[i]], splitLeaves);
            int best = -1;
            double bestArea = -1.0;
            for (size_t i = 0; i < childCount; ++i) {
                const auto &candidate = nodes[children[i]];
                if (IsLeaf(candidate))
                    continue;
                const auto opened = slots - 1 + SlotsOf(nodes[candidate.first], splitLeaves) +
                                    SlotsOf(nodes[candidate.second], splitLeaves);
                const auto area = NodeBounds(candidate).Area();
                if (opened <= WideArity && area > bestArea) {
                    best = static_cast<int>(i);
                    bestArea = area;
                }
            }
            if (best < 0)
                break;
            const auto &opened = nodes[children[best]];
            children[best] = opened.first;
            children[childCount++] = opened.second;
        }
    }

    size_t unitCount = 0;
    for (size_t i = 0; i < childCount; ++i) {
        const auto child = children[i];
        const auto &entry = nodes[child];
        if (!IsLeaf(entry)) {
            units[unitCount++] = {true, child, 0, 0, NodeBounds(entry)};
            continue;
        }
        const uint32_t leafTotal = LeafCount(entry);
        if (!splitLeaves) {
            units[unitCount++] = {false, child, entry.first, leafTotal, NodeBounds(entry)};
            continue;
        }
        for (uint32_t first = entry.first; first < entry.first + leafTotal; first += SlotTriangles) {
            const auto count = std::min(SlotTriangles, entry.first + leafTotal - first);
            units[unitCount++] = {false, child, first, count, leafBounds(first, count)};
        }
    }
    return unitCount;
}

size_t Collapse(const RayMesh &mesh, uint32_t index, std::array<Unit, WideArity> &units)
{
    return CollapseHierarchy(mesh.nodes, index, units, true,
                             [&](uint32_t first, uint32_t count) { return TriangleBounds(mesh, first, count); });
}

/// Order slots so that slot ``o`` holds the child met first by rays in octant ``o``.
std::array<int, WideArity> AssignSlots(const std::array<Unit, WideArity> &units, size_t count, const Bounds &parent)
{
    std::array<int, WideArity> slots;
    slots.fill(-1);
    const auto center = parent.Center();
    std::array<bool, WideArity> taken{};
    for (size_t round = 0; round < count; ++round) {
        double best = std::numeric_limits<double>::infinity();
        int bestUnit = -1, bestSlot = -1;
        for (size_t u = 0; u < count; ++u) {
            if (taken[u])
                continue;
            const auto offset = units[u].bounds.Center() - center;
            for (int s = 0; s < static_cast<int>(WideArity); ++s) {
                if (slots[s] >= 0)
                    continue;
                const glm::vec3 direction((s & 4) ? -1.0f : 1.0f, (s & 2) ? -1.0f : 1.0f, (s & 1) ? -1.0f : 1.0f);
                const double cost = glm::dot(offset, direction);
                if (cost < best) {
                    best = cost;
                    bestUnit = static_cast<int>(u);
                    bestSlot = s;
                }
            }
        }
        slots[bestSlot] = bestUnit;
        taken[bestUnit] = true;
    }
    return slots;
}

uint32_t AsUint(float value) noexcept
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

uint32_t PackBytes(const std::array<uint8_t, WideArity> &bytes, uint32_t half) noexcept
{
    return bytes[4 * half] | (bytes[4 * half + 1] << 8) | (bytes[4 * half + 2] << 16) |
           (uint32_t(bytes[4 * half + 3]) << 24);
}

} // namespace

RayWideBvhBuild::RayWideBvhBuild(const RayMesh &mesh, uint32_t triangleBase, RayMeshPage &page)
    : m_mesh(mesh), m_page(page), m_triangleBase(triangleBase), m_root(static_cast<uint32_t>(page.wideNodes.size()))
{
    // A collapse cannot produce more wide nodes than the original binary tree.
    if (mesh.nodes.size() > kMaxWideNodeIndex - page.wideNodes.size())
        throw std::length_error("Wide ray geometry exceeds its instance index range");
    page.wideNodes.emplace_back();
    m_pending.emplace_back(0u, m_root);
}

bool RayWideBvhBuild::Advance(uint32_t &budget)
{
    while (budget && !m_pending.empty()) {
        const auto [source, target] = m_pending.back();
        m_pending.pop_back();
        Encode(source, target);
        // Charge one node by its maximum triangle work, including a partial final grant.
        budget -= std::min(budget, WideArity * SlotTriangles);
    }
    return m_pending.empty();
}

void RayWideBvhBuild::Encode(uint32_t source, uint32_t target)
{
    auto &nodes = m_page.wideNodes;
    auto &triangles = m_page.wideTriangles;
    std::array<Unit, WideArity> units;
    const auto count = Collapse(m_mesh, source, units);
    Bounds parent;
    for (size_t i = 0; i < count; ++i)
        parent.Include(units[i].bounds);
    const auto slots = AssignSlots(units, count, parent);

    // Exponents make 255 quanta cover the parent extent on every axis.
    const glm::vec3 origin = parent.minimum;
    std::array<int, 3> exponent{};
    glm::vec3 scale;
    for (unsigned axis = 0; axis < 3; ++axis) {
        const double extent = double(parent.maximum[axis]) - double(parent.minimum[axis]);
        int e = extent > 0.0 ? static_cast<int>(std::ceil(std::log2(extent / 255.0))) : -126;
        e = std::clamp(e, -126, 127);
        while (e < 127 && std::ldexp(255.0, e) < extent)
            ++e;
        exponent[axis] = e;
        scale[axis] = static_cast<float>(std::ldexp(1.0, e));
    }

    std::array<uint8_t, WideArity> meta{}, loX{}, loY{}, loZ{}, hiX{}, hiY{}, hiZ{};
    uint32_t innerMask = 0;
    const auto childBase = static_cast<uint32_t>(nodes.size());
    const auto wideTriangleBase = static_cast<uint32_t>(triangles.size());
    uint32_t innerCount = 0, triangleOffset = 0;
    for (uint32_t slot = 0; slot < WideArity; ++slot) {
        if (slots[slot] < 0)
            continue;
        const auto &unit = units[slots[slot]];
        std::array<uint8_t *, 3> lo{&loX[slot], &loY[slot], &loZ[slot]};
        std::array<uint8_t *, 3> hi{&hiX[slot], &hiY[slot], &hiZ[slot]};
        for (unsigned axis = 0; axis < 3; ++axis) {
            // Round outward, then re-check in binary32 as the shader decodes it.
            auto qlo = static_cast<int>(std::floor((double(unit.bounds.minimum[axis]) - origin[axis]) / scale[axis]));
            auto qhi = static_cast<int>(std::ceil((double(unit.bounds.maximum[axis]) - origin[axis]) / scale[axis]));
            qlo = std::clamp(qlo, 0, 255);
            qhi = std::clamp(qhi, 0, 255);
            while (qlo > 0 && origin[axis] + float(qlo) * scale[axis] > unit.bounds.minimum[axis])
                --qlo;
            while (qhi < 255 && origin[axis] + float(qhi) * scale[axis] < unit.bounds.maximum[axis])
                ++qhi;
            *lo[axis] = static_cast<uint8_t>(qlo);
            *hi[axis] = static_cast<uint8_t>(qhi);
        }
        if (unit.inner) {
            innerMask |= 1u << slot;
            meta[slot] = static_cast<uint8_t>((1u << 5) | (24u + slot));
            ++innerCount;
        } else {
            const uint32_t unary = (1u << unit.triangleCount) - 1u;
            meta[slot] = static_cast<uint8_t>((unary << 5) | triangleOffset);
            for (uint32_t i = 0; i < unit.triangleCount; ++i) {
                const auto index = unit.firstTriangle + i;
                const auto &triangle = m_mesh.triangles[index];
                const auto a = Position(m_mesh, triangle.a), b = Position(m_mesh, triangle.b),
                           c = Position(m_mesh, triangle.c);
                triangles.push_back({{RayGeometryWord{AsUint(a.x), AsUint(a.y), AsUint(a.z), m_triangleBase + index},
                                      RayGeometryWord{AsUint(b.x), AsUint(b.y), AsUint(b.z), triangle.primitive},
                                      RayGeometryWord{AsUint(c.x), AsUint(c.y), AsUint(c.z), 0u}}});
            }
            triangleOffset += unit.triangleCount;
        }
    }
    // Keep each sibling group consecutive, then lay out its descendant groups depth first.
    nodes.resize(nodes.size() + innerCount);
    uint32_t rank = innerCount;
    for (uint32_t slot = WideArity; slot > 0;) {
        --slot;
        if (slots[slot] >= 0 && units[slots[slot]].inner)
            m_pending.emplace_back(units[slots[slot]].node, childBase + --rank);
    }

    RayWideNode encoded;
    encoded.words[0] = {AsUint(origin.x), AsUint(origin.y), AsUint(origin.z),
                        uint32_t(exponent[0] + 127) | (uint32_t(exponent[1] + 127) << 8) |
                            (uint32_t(exponent[2] + 127) << 16) | (innerMask << 24)};
    encoded.words[1] = {childBase, wideTriangleBase, PackBytes(meta, 0), PackBytes(meta, 1)};
    encoded.words[2] = {PackBytes(loX, 0), PackBytes(loX, 1), PackBytes(loY, 0), PackBytes(loY, 1)};
    encoded.words[3] = {PackBytes(loZ, 0), PackBytes(loZ, 1), PackBytes(hiX, 0), PackBytes(hiX, 1)};
    encoded.words[4] = {PackBytes(hiY, 0), PackBytes(hiY, 1), PackBytes(hiZ, 0), PackBytes(hiZ, 1)};
    nodes[target] = encoded;
}

} // namespace infernux::raytracing
