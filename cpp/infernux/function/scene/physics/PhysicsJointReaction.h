#pragma once

#include <cstdint>
#include <glm/vec3.hpp>

namespace infernux
{

struct PhysicsJointReactionSettings
{
    float breakForce = 0.0f;
    float breakTorque = 0.0f;
    bool reportReaction = false;

    [[nodiscard]] bool Observed() const noexcept
    {
        return reportReaction || breakForce > 0.0f || breakTorque > 0.0f;
    }
};

/// Peak signed reactions on the Joint owner at its anchor, in N and N·m.
struct PhysicsJointReaction
{
    uint64_t jointId = 0;
    glm::vec3 force{0.0f};
    glm::vec3 torque{0.0f};
    uint32_t forceSubstep = 0;
    uint32_t torqueSubstep = 0;
    uint32_t breakSubstep = UINT32_MAX;
};

} // namespace infernux
