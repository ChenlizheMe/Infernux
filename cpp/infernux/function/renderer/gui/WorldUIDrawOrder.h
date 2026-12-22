#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace infernux
{

struct WorldUIElementPlacement
{
    glm::vec3 anchor;
    uint32_t layerMask;
    bool alwaysOnTop;
};

struct OrderedWorldUIElement
{
    size_t index;
    float viewDepth;
    bool alwaysOnTop;
};

// Engine camera space is left-handed, so larger positive Z is farther away.
// Equal-depth elements retain their authored order in either projection.
template <typename Element, typename ResolvePlacement>
[[nodiscard]] std::vector<OrderedWorldUIElement> OrderWorldUIElements(const std::vector<Element> &elements,
                                                                      const glm::mat4 &view, uint32_t mask,
                                                                      ResolvePlacement placementOf)
{
    std::vector<OrderedWorldUIElement> order;
    order.reserve(elements.size());
    for (size_t index = 0; index < elements.size(); ++index) {
        const WorldUIElementPlacement placement = placementOf(elements[index]);
        if ((placement.layerMask & mask) != 0)
            order.push_back({index, (view * glm::vec4(placement.anchor, 1.0f)).z, placement.alwaysOnTop});
    }
    std::stable_sort(order.begin(), order.end(), [](const auto &left, const auto &right) {
        if (left.alwaysOnTop != right.alwaysOnTop)
            return !left.alwaysOnTop;
        return left.viewDepth > right.viewDepth;
    });
    return order;
}

} // namespace infernux
