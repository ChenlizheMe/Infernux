#pragma once

#include "core/FoundationApi.h"

/**
 * @file EngineConfig.h
 * @brief Centralized runtime engine configuration.
 *
 * All engine constants that were previously hardcoded across multiple files
 * are consolidated here. Values can be modified at runtime from C++ or Python
 * before the corresponding subsystem initializes.
 *
 * Python binding: `_Infernux.EngineConfig` (see BindingInfernux.cpp)
 */

#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>

namespace infernux
{

struct EngineConfig
{
    // ========================================================================
    // Rendering — Render Queue Ranges
    // ========================================================================

    /// User-space render queue range (materials created by user scripts).
    int32_t userQueueMin = 0;
    int32_t userQueueMax = 9999;

    /// Opaque queue range used by the built-in forward/deferred pipelines.
    int32_t opaqueQueueMin = 0;
    int32_t opaqueQueueMax = 2500;

    /// Transparent queue range used by the built-in forward/deferred pipelines.
    int32_t transparentQueueMin = 2501;
    int32_t transparentQueueMax = 5000;

    /// Shadow-caster queue range used by the built-in forward/deferred pipelines.
    int32_t shadowCasterQueueMin = 0;
    int32_t shadowCasterQueueMax = 2999;

    /// Component gizmos queue range (script-side, depth-tested).
    int32_t componentGizmoQueueMin = 10000;
    int32_t componentGizmoQueueMax = 20000;

    /// Editor gizmos queue range (grid, etc.).
    int32_t editorGizmoQueueMin = 20001;
    int32_t editorGizmoQueueMax = 25000;

    /// Editor tools queue range (translate/rotate/scale handles).
    int32_t editorToolsQueueMin = 32501;
    int32_t editorToolsQueueMax = 32700;

    /// Skybox render queue.
    int32_t skyboxQueue = 32767;

    // ========================================================================
    // Rendering — Swapchain
    // ========================================================================

    /// Per-frame resource capacity shared by presentation and scene rendering.
    static constexpr uint32_t kFrameSlotCapacity = 2;
    /// Active frames in flight, from 1 through kFrameSlotCapacity.
    uint32_t maxFramesInFlight = kFrameSlotCapacity;

    // ========================================================================
    // Physics — Jolt Configuration
    // ========================================================================

    /// Jolt temp allocator size in bytes.
    size_t physicsTempAllocatorSize = 256 * 1024 * 1024; // 256 MB

    /// Maximum number of physics jobs in the Jolt job system.
    uint32_t physicsMaxJobs = 4096;

    /// Maximum number of physics barriers.
    uint32_t physicsMaxBarriers = 16;

    /// Optional CPU body limit. Zero uses the backend's index limit and grows storage on demand.
    uint32_t physicsMaxBodies = 0;

    /// Maximum body pairs for contact tracking.
    uint32_t physicsMaxBodyPairs = 65536;

    /// Maximum contact constraints.
    uint32_t physicsMaxContactConstraints = 65536;

    /// Number of collision substeps per fixed physics step.
    /// Unity-compatible default: one simulation step per 0.02-second tick.
    /// Fast bodies should opt into continuous collision detection instead of
    /// charging every body for a second global substep.
    int physicsCollisionSteps = 1;

    /// Backend-native Jolt solver defaults. These are not numerically
    /// interchangeable with PhysX/Unity iteration counts: one Jolt velocity
    /// step does not provide a usable friction solve for stacked contacts.
    int physicsVelocitySteps = 10;
    int physicsPositionSteps = 4;
    float physicsPenetrationSlop = 0.002f;
    float physicsSpeculativeContactDistance = 0.02f;
    float physicsLinearCastMaxPenetration = 0.1f;
    float physicsBaumgarte = 0.2f;
    float physicsMaxPenetrationDistance = 0.05f;
    float physicsMaxDepenetrationVelocity = 10.0f;
    float physicsLinearCastThreshold = 0.5f;
    bool physicsDeterministic = true;

    /// Relative normal speed below which restitution is suppressed (m/s).
    float physicsMinVelocityForRestitution = 2.0f;

    /// Minimum quiet time before a dynamic body may enter sleep (seconds).
    float physicsTimeBeforeSleep = 0.5f;

    /// Maximum tracked point velocity for sleep eligibility (m/s).
    // Jolt bounds point movement over the sleep window, not kinetic energy.
    // Keep that tolerance at millimetre scale so a pendulum's turning point
    // cannot be mistaken for rest several visible degrees from equilibrium.
    float physicsPointVelocitySleepThreshold = 0.005f;

    /// Default gravity vector.
    glm::vec3 physicsGravity{0.0f, -9.81f, 0.0f};

    /// Maximum concurrent physics jobs in the shared JobSystem (0 = auto).
    uint32_t physicsMaxConcurrency = 0;

    // ========================================================================
    // Physics — Default Collider Properties
    // ========================================================================

    /// Default dynamic friction for new colliders [0..1].
    float defaultColliderFriction = 0.6f;

    /// Default bounciness (restitution) for new colliders [0..1].
    float defaultColliderBounciness = 0.0f;

    // ========================================================================
    // Physics — Default Rigidbody Properties
    // ========================================================================

    float defaultRigidbodyMass = 1.0f;
    float defaultRigidbodyDrag = 0.0f;
    float defaultRigidbodyAngularDrag = 0.05f;
    float defaultMaxAngularVelocity = 50.0f; // rad/s (Unity 6.7 defaultMaxAngularSpeed)
    float defaultMaxLinearVelocity = 500.0f; // m/s

    // ========================================================================
    // Physics — Layers
    // ========================================================================

    /// Default layer mask for queries (all layers except layer 2 by convention).
    uint32_t defaultQueryLayerMask = 0xFFFFFFFFu & ~(1u << 2);

    // ========================================================================
    // Singleton access
    // ========================================================================

    INFERNUX_FOUNDATION_API static EngineConfig &Get();

  private:
    EngineConfig() = default;
};

} // namespace infernux
