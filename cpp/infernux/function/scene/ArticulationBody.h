// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// ArticulationBody component: generalized-coordinate articulated link on top of
// the shared PhysicsActor / Rigidbody authoring pipeline.

#pragma once

#include "Rigidbody.h"

namespace infernux
{

enum class ArticulationJointType : int
{
    Fixed = 0,
    Revolute = 1,
    Prismatic = 2,
    Spherical = 3,
};

class ArticulationBody : public Rigidbody
{
  public:
    ArticulationBody() = default;
    ~ArticulationBody() override = default;

    [[nodiscard]] static ComponentTypeConstraints GetTypeConstraints()
    {
        ComponentTypeConstraints constraints;
        constraints.satisfiedTypes = {"PhysicsBody", "native:PhysicsBody"};
        constraints.incompatibleTypes = {"PhysicsBody"};
        return constraints;
    }

    [[nodiscard]] const char *GetTypeName() const override
    {
        return "ArticulationBody";
    }

    [[nodiscard]] bool IsArticulationBody() const noexcept override
    {
        return true;
    }

    [[nodiscard]] ArticulationJointType GetJointType() const noexcept
    {
        return m_jointType;
    }
    void SetJointType(ArticulationJointType type);

    [[nodiscard]] bool IsImmovable() const noexcept
    {
        return m_immovable;
    }
    void SetImmovable(bool immovable);

    [[nodiscard]] const glm::vec3 &GetAnchorPosition() const noexcept
    {
        return m_anchorPosition;
    }
    void SetAnchorPosition(const glm::vec3 &anchor);

    [[nodiscard]] const glm::vec3 &GetJointAxis() const noexcept
    {
        return m_jointAxis;
    }
    void SetJointAxis(const glm::vec3 &axis);

    [[nodiscard]] float GetStiffness() const noexcept
    {
        return m_stiffness;
    }
    void SetStiffness(float stiffness);

    [[nodiscard]] float GetDamping() const noexcept
    {
        return m_damping;
    }
    void SetDamping(float damping);

    [[nodiscard]] float GetTargetPosition() const noexcept
    {
        return m_targetPosition;
    }
    void SetTargetPosition(float target);

    [[nodiscard]] float GetArmature() const noexcept
    {
        return m_armature;
    }
    void SetArmature(float armature);

    [[nodiscard]] bool GetUseLimits() const noexcept
    {
        return m_useLimits;
    }
    void SetUseLimits(bool enabled);

    [[nodiscard]] float GetLowerLimit() const noexcept
    {
        return m_lowerLimit;
    }
    void SetLowerLimit(float lower);

    [[nodiscard]] float GetUpperLimit() const noexcept
    {
        return m_upperLimit;
    }
    void SetUpperLimit(float upper);

    [[nodiscard]] ArticulationBody *FindParentArticulationBody() const;
    [[nodiscard]] bool IsArticulationRoot() const
    {
        return FindParentArticulationBody() == nullptr;
    }
    [[nodiscard]] uint32_t GetDofCount() const noexcept;

    [[nodiscard]] nlohmann::json SerializeDocument() const override;
    static void ValidateSerializedDocument(const nlohmann::json &document);
    bool DeserializeDocument(const nlohmann::json &document) override;
    [[nodiscard]] std::unique_ptr<Component> Clone() const override;

  private:
    void NotifyArticulationTopologyChanged();
    void NotifyArticulationDriveChanged();

    ArticulationJointType m_jointType = ArticulationJointType::Revolute;
    bool m_immovable = false;
    glm::vec3 m_anchorPosition{0.0f};
    glm::vec3 m_jointAxis{1.0f, 0.0f, 0.0f};
    float m_stiffness = 0.0f;
    float m_damping = 0.0f;
    float m_targetPosition = 0.0f;
    float m_armature = 0.0f;
    bool m_useLimits = false;
    float m_lowerLimit = -45.0f;
    float m_upperLimit = 45.0f;
};

} // namespace infernux
