#pragma once

#include "../FoundationApi.h"
#include <glm/glm.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace infernux::spatial
{

inline constexpr uint32_t kBvhLeafBit = 1u << 31u;
inline constexpr uint32_t kBvhLeafCapacity = 4;
inline constexpr uint32_t kBvhMaximumDepth = 32;

struct Bounds
{
    glm::vec3 minimum{std::numeric_limits<float>::infinity()};
    glm::vec3 maximum{-std::numeric_limits<float>::infinity()};

    INFERNUX_FOUNDATION_API void Include(const Bounds &other) noexcept;
    [[nodiscard]] INFERNUX_FOUNDATION_API glm::vec3 Center() const noexcept;
    [[nodiscard]] INFERNUX_FOUNDATION_API double Area() const noexcept;
};

/// Two GPU-aligned words. Leaves refer to consecutive entries in primitiveOrder.
struct alignas(16) BvhNode
{
    std::array<float, 3> minimum;
    uint32_t first;
    std::array<float, 3> maximum;
    uint32_t second;
};

static_assert(sizeof(BvhNode) == 32);
static_assert(offsetof(BvhNode, first) == 12 && offsetof(BvhNode, second) == 28);

/// Relocate a tree into a node page and its reordered primitives into a primitive page.
[[nodiscard]] inline BvhNode RelocateBvhNode(BvhNode node, uint32_t nodeBase, uint32_t primitiveBase) noexcept
{
    if ((node.second & kBvhLeafBit) != 0) {
        node.first += primitiveBase;
    } else {
        node.first += nodeBase;
        node.second += nodeBase;
    }
    return node;
}

struct Bvh
{
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> primitiveOrder;
};

using BvhLink = std::array<uint32_t, 2>;

struct BvhTopology
{
    std::vector<BvhLink> links;
    std::vector<uint32_t> primitiveOrder;
    double buildCost = 0.0;
};

/// Accumulate a surface-area estimate while visiting the tree.
INFERNUX_FOUNDATION_API double BvhNodeCost(const BvhNode &node) noexcept;
INFERNUX_FOUNDATION_API double NormalizeBvhCost(double cost, const std::vector<BvhNode> &nodes) noexcept;

/// Consume one parent-before-children node. Refit leaves first, then the
/// internal levels from deepest to shallowest.
INFERNUX_FOUNDATION_API void CollectBvhRefitNode(const BvhNode &node, uint32_t index, std::vector<uint32_t> &depths,
                                                 std::vector<uint32_t> &leaves,
                                                 std::vector<std::vector<uint32_t>> &levels);

/// Refit an immutable topology in reverse node order. Each visit touches at
/// most one leaf's primitives or two already refitted child nodes.
class BvhRefit
{
  public:
    INFERNUX_FOUNDATION_API BvhRefit(const BvhTopology &topology, const std::vector<Bounds> &primitiveBounds);
    [[nodiscard]] INFERNUX_FOUNDATION_API bool Advance(uint32_t nodeBudget);
    [[nodiscard]] INFERNUX_FOUNDATION_API double Cost() const noexcept;
    [[nodiscard]] INFERNUX_FOUNDATION_API std::vector<BvhNode> Take();

  private:
    const BvhTopology &m_topology;
    const std::vector<Bounds> &m_bounds;
    std::vector<BvhNode> m_nodes;
    size_t m_remaining;
    size_t m_flip = 0;
    double m_cost = 0.0;
};

/// Builds the same depth-first hierarchy over several bounded continuations.
/// primitiveBounds must remain alive and unchanged until the build finishes.
class BvhBuild
{
  public:
    explicit INFERNUX_FOUNDATION_API BvhBuild(const std::vector<Bounds> &primitiveBounds,
                                              uint32_t leafCapacity = kBvhLeafCapacity);
    INFERNUX_FOUNDATION_API ~BvhBuild();
    INFERNUX_FOUNDATION_API BvhBuild(BvhBuild &&) noexcept;
    INFERNUX_FOUNDATION_API BvhBuild &operator=(BvhBuild &&) noexcept;

    /// Performs up to primitiveBudget visits and reports whether the tree is complete.
    [[nodiscard]] INFERNUX_FOUNDATION_API bool Advance(uint32_t primitiveBudget);
    [[nodiscard]] INFERNUX_FOUNDATION_API Bvh Take();

  private:
    struct State;
    std::unique_ptr<State> m_state;
};

/// Nodes are stored in depth-first order with each parent before its children.
[[nodiscard]] INFERNUX_FOUNDATION_API Bvh BuildBvh(const std::vector<Bounds> &primitiveBounds);
/// Update bounds for the same primitives, retaining all addresses and their ordering.
INFERNUX_FOUNDATION_API void RefitBvh(Bvh &tree, const std::vector<Bounds> &primitiveBounds);

} // namespace infernux::spatial
