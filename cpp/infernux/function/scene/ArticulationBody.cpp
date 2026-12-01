// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "ArticulationBody.h"

#include "ComponentDocumentValidation.h"
#include "ComponentFactory.h"
#include "GameObject.h"
#include "RuntimeWorld.h"
#include "physics/PhysicsDomain.h"
#include "physics/PhysicsWorld.h"

#include <cmath>
#include <stdexcept>

namespace infernux
{
namespace
{
bool IsFiniteVec3(const glm::vec3 &v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

SemanticTypeDescriptor DescribeArticulationBody()
{
    SemanticTypeDescriptor type;
    type.typeGuid = "native:infernux.ArticulationBody";
    type.readableId = "infernux.component.articulation_body";
    type.owner = "engine:native";
    type.origin = "native";
    type.displayName = "Articulation Body";
    type.runtimeProfiles = {"editor", "player", "headless"};
    const auto add = [&](const char *name, const char *kind, nlohmann::json initial) -> nlohmann::json & {
        type.fields.push_back({std::string("ArticulationBody.") + name,
                               std::string("FieldType.") + kind,
                               false,
                               {{"field_id", name},
                                {"serialized_name", name},
                                {"serialized", true},
                                {"hidden", false},
                                {"nullable", false},
                                {"storage_kind", "native_property"},
                                {"display_name_key", std::string("articulation_body.") + name},
                                {"tooltip", std::string("articulation_body.tooltip.") + name},
                                {"default", std::move(initial)}}});
        return type.fields.back().attributes;
    };
    add("mass", "FLOAT", 1.0)["range"] = {1e-7, 1e9};
    add("use_gravity", "BOOL", true);
    auto &jt = add("joint_type", "ENUM", {{"$type", "enum"}, {"enum_type", "ArticulationJointType"},
                                          {"name", "Revolute"}});
    nlohmann::json members = nlohmann::json::array();
    for (const auto *name : {"Fixed", "Revolute", "Prismatic", "Spherical"})
        members.push_back({{"name", name}, {"value", members.size()}});
    jt["enum"] = {{"type_id", "native:infernux.ArticulationJointType"},
                  {"members", std::move(members)},
                  {"labels", {"Fixed", "Revolute", "Prismatic", "Spherical"}}};
    add("immovable", "BOOL", false);
    add("anchor_position", "VEC3", {0.0, 0.0, 0.0});
    add("joint_axis", "VEC3", {1.0, 0.0, 0.0});
    add("stiffness", "FLOAT", 0.0);
    add("damping", "FLOAT", 0.0);
    add("target_position", "FLOAT", 0.0);
    add("armature", "FLOAT", 0.0);
    add("use_limits", "BOOL", false);
    add("lower_limit", "FLOAT", -45.0);
    add("upper_limit", "FLOAT", 45.0);
    return type;
}

const bool registeredArticulationBody = ComponentFactory::Register(
    "ArticulationBody", [] { return std::make_unique<ArticulationBody>(); },
    ArticulationBody::ValidateSerializedDocument, ArticulationBody::GetTypeConstraints(), DescribeArticulationBody);
} // namespace

ArticulationBody *ArticulationBody::FindParentArticulationBody() const
{
    const GameObject *owner = GetGameObject();
    if (!owner)
        return nullptr;
    for (GameObject *parent = owner->GetParent(); parent != nullptr; parent = parent->GetParent()) {
        if (!parent->IsActiveInHierarchy())
            continue;
        if (auto *art = parent->GetComponent<ArticulationBody>(); art && art->IsEnabled())
            return art;
    }
    return nullptr;
}

uint32_t ArticulationBody::GetDofCount() const noexcept
{
    if (IsArticulationRoot())
        return m_immovable ? 0u : 6u;
    switch (m_jointType) {
    case ArticulationJointType::Fixed:
        return 0u;
    case ArticulationJointType::Revolute:
    case ArticulationJointType::Prismatic:
        return 1u;
    case ArticulationJointType::Spherical:
        return 3u;
    }
    return 0u;
}

void ArticulationBody::NotifyArticulationTopologyChanged()
{
    InvalidatePhysicsResults();
    PhysicsWorld::Instance().StageArticulationEdit(*this, true);
}

void ArticulationBody::NotifyArticulationDriveChanged()
{
    InvalidatePhysicsResults();
    PhysicsWorld::Instance().StageArticulationEdit(*this, false);
}

void ArticulationBody::SetJointType(ArticulationJointType type)
{
    const int raw = static_cast<int>(type);
    if (raw < 0 || raw > 3)
        throw std::invalid_argument("articulation joint type is out of range");
    if (m_jointType == type)
        return;
    m_jointType = type;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetImmovable(bool immovable)
{
    if (m_immovable == immovable)
        return;
    m_immovable = immovable;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetAnchorPosition(const glm::vec3 &anchor)
{
    if (!IsFiniteVec3(anchor))
        throw std::invalid_argument("articulation anchor_position must be finite");
    if (m_anchorPosition == anchor)
        return;
    m_anchorPosition = anchor;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetJointAxis(const glm::vec3 &axis)
{
    if (!IsFiniteVec3(axis) || glm::dot(axis, axis) <= 1e-12f)
        throw std::invalid_argument("articulation joint_axis must be finite and non-zero");
    const glm::vec3 norm = glm::normalize(axis);
    if (m_jointAxis == norm)
        return;
    m_jointAxis = norm;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetStiffness(float stiffness)
{
    if (!std::isfinite(stiffness) || stiffness < 0.0f)
        throw std::invalid_argument("articulation stiffness must be finite and non-negative");
    if (m_stiffness == stiffness)
        return;
    m_stiffness = stiffness;
    NotifyArticulationDriveChanged();
}

void ArticulationBody::SetDamping(float damping)
{
    if (!std::isfinite(damping) || damping < 0.0f)
        throw std::invalid_argument("articulation damping must be finite and non-negative");
    if (m_damping == damping)
        return;
    m_damping = damping;
    NotifyArticulationDriveChanged();
}

void ArticulationBody::SetTargetPosition(float target)
{
    if (!std::isfinite(target))
        throw std::invalid_argument("articulation target_position must be finite");
    if (m_targetPosition == target)
        return;
    m_targetPosition = target;
    NotifyArticulationDriveChanged();
}

void ArticulationBody::SetArmature(float armature)
{
    if (!std::isfinite(armature) || armature < 0.0f)
        throw std::invalid_argument("articulation armature must be finite and non-negative");
    if (m_armature == armature)
        return;
    m_armature = armature;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetUseLimits(bool enabled)
{
    if (m_useLimits == enabled)
        return;
    m_useLimits = enabled;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetLowerLimit(float lower)
{
    if (!std::isfinite(lower) || lower > m_upperLimit)
        throw std::invalid_argument("articulation lower_limit must be finite and not exceed upper_limit");
    if (m_lowerLimit == lower)
        return;
    m_lowerLimit = lower;
    NotifyArticulationTopologyChanged();
}

void ArticulationBody::SetUpperLimit(float upper)
{
    if (!std::isfinite(upper) || upper < m_lowerLimit)
        throw std::invalid_argument("articulation upper_limit must be finite and not precede lower_limit");
    if (m_upperLimit == upper)
        return;
    m_upperLimit = upper;
    NotifyArticulationTopologyChanged();
}

nlohmann::json ArticulationBody::SerializeDocument() const
{
    nlohmann::json doc = Rigidbody::SerializeDocument();
    doc["joint_type"] = static_cast<int>(m_jointType);
    doc["immovable"] = m_immovable;
    doc["anchor_position"] = {m_anchorPosition.x, m_anchorPosition.y, m_anchorPosition.z};
    doc["joint_axis"] = {m_jointAxis.x, m_jointAxis.y, m_jointAxis.z};
    doc["stiffness"] = m_stiffness;
    doc["damping"] = m_damping;
    doc["target_position"] = m_targetPosition;
    doc["armature"] = m_armature;
    doc["use_limits"] = m_useLimits;
    doc["lower_limit"] = m_lowerLimit;
    doc["upper_limit"] = m_upperLimit;
    return doc;
}

nlohmann::json MakeBaseRigidbodyDocument(const nlohmann::json &document)
{
    nlohmann::json baseDoc = document;
    baseDoc["type"] = "Rigidbody";
    for (const char *extraKey : {"joint_type", "immovable", "anchor_position", "joint_axis", "stiffness", "damping",
                                 "target_position", "armature", "use_limits", "lower_limit", "upper_limit"}) {
        baseDoc.erase(extraKey);
    }
    return baseDoc;
}

void ArticulationBody::ValidateSerializedDocument(const nlohmann::json &document)
{
    if (!document.is_object())
        throw std::invalid_argument("ArticulationBody document must be an object");
    if (!document.contains("type") || !document["type"].is_string() ||
        document["type"].get<std::string>() != "ArticulationBody") {
        throw std::invalid_argument("ArticulationBody.type does not match");
    }
    if (document.contains("joint_type")) {
        if (!document["joint_type"].is_number_integer())
            throw std::invalid_argument("ArticulationBody.joint_type must be an integer");
        const int v = document["joint_type"].get<int>();
        if (v < 0 || v > 3)
            throw std::invalid_argument("ArticulationBody.joint_type must be in [0, 3]");
    }
    Rigidbody::ValidateSerializedDocument(MakeBaseRigidbodyDocument(document));
}

bool ArticulationBody::DeserializeDocument(const nlohmann::json &document)
{
    try {
        ValidateSerializedDocument(document);
        if (!Rigidbody::DeserializeDocument(document))
            return false;
        if (document.contains("joint_type"))
            m_jointType = static_cast<ArticulationJointType>(document["joint_type"].get<int>());
        if (document.contains("immovable"))
            m_immovable = document["immovable"].get<bool>();
        if (document.contains("anchor_position") && document["anchor_position"].is_array() &&
            document["anchor_position"].size() == 3) {
            m_anchorPosition = {document["anchor_position"][0].get<float>(),
                                document["anchor_position"][1].get<float>(),
                                document["anchor_position"][2].get<float>()};
        }
        if (document.contains("joint_axis") && document["joint_axis"].is_array() &&
            document["joint_axis"].size() == 3) {
            const glm::vec3 axis{document["joint_axis"][0].get<float>(), document["joint_axis"][1].get<float>(),
                                 document["joint_axis"][2].get<float>()};
            if (IsFiniteVec3(axis) && glm::dot(axis, axis) > 1e-12f)
                m_jointAxis = glm::normalize(axis);
        }
        if (document.contains("stiffness"))
            m_stiffness = document["stiffness"].get<float>();
        if (document.contains("damping"))
            m_damping = document["damping"].get<float>();
        if (document.contains("target_position"))
            m_targetPosition = document["target_position"].get<float>();
        if (document.contains("armature"))
            m_armature = document["armature"].get<float>();
        if (document.contains("use_limits"))
            m_useLimits = document["use_limits"].get<bool>();
        if (document.contains("lower_limit"))
            m_lowerLimit = document["lower_limit"].get<float>();
        if (document.contains("upper_limit"))
            m_upperLimit = document["upper_limit"].get<float>();
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

std::unique_ptr<Component> ArticulationBody::Clone() const
{
    auto clone = std::make_unique<ArticulationBody>();
    CopyRigidbodyAuthoringTo(*clone);
    clone->m_jointType = m_jointType;
    clone->m_immovable = m_immovable;
    clone->m_anchorPosition = m_anchorPosition;
    clone->m_jointAxis = m_jointAxis;
    clone->m_stiffness = m_stiffness;
    clone->m_damping = m_damping;
    clone->m_targetPosition = m_targetPosition;
    clone->m_armature = m_armature;
    clone->m_useLimits = m_useLimits;
    clone->m_lowerLimit = m_lowerLimit;
    clone->m_upperLimit = m_upperLimit;
    return clone;
}

} // namespace infernux
