#include "HeightfieldCollider.h"
#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include "ComponentDocumentValidation.h"
#include "ComponentFactory.h"
#include "Rigidbody.h"
#include <cmath>
#include <core/log/InxLog.h>
#include <stdexcept>

namespace infernux
{
namespace
{
void ValidateSize(const glm::vec3 &size)
{
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(size[i]) || size[i] < 0.001f)
            throw std::invalid_argument("HeightfieldCollider.size must be finite and at least 0.001 on every axis");
}
void ValidateHeights(const std::vector<float> &heights, uint32_t count)
{
    if (count < 4 || count > 32768 || count % 2 || heights.size() != uint64_t{count} * count)
        throw std::invalid_argument(
            "HeightfieldCollider requires an even square grid with 4 to 32768 samples per side");
    for (float value : heights)
        if (!std::isfinite(value) || value < 0.0f || value > 1.0f)
            throw std::invalid_argument("HeightfieldCollider heights must be finite normalized values in [0, 1]");
}
SemanticTypeDescriptor DescribeHeightfieldCollider()
{
    auto type = Collider::DescribeSemanticType("HeightfieldCollider", "infernux.component.heightfield-collider",
                                               "Heightfield Collider");
    Collider::AddSemanticField(type, "size", "VEC3", {1.0, 1.0, 1.0}, "heightfield_collider.size",
                               "Full X/Z footprint and Y elevation scale")["minimum"] = 0.001;
    Collider::AddSemanticField(type, "sample_count", "INT", 4, "heightfield_collider.sample_count",
                               "Samples along each side; set_heights replaces the complete grid");
    type.fields.back().readOnly = true;
    type.fields.back().attributes["document_type"] = "FieldType.UINT";
    auto &heights = Collider::AddSemanticField(type, "heights", "LIST", std::vector<float>(16, 0.0f),
                                               "heightfield_collider.heights", "Normalized row-major Z/X elevations");
    heights["element_type"] = "FieldType.FLOAT";
    heights["setter_owns_document_shape"] = true;
    return type;
}
const bool registeredHeightfieldCollider = ComponentFactory::Register(
    "HeightfieldCollider", [] { return std::make_unique<HeightfieldCollider>(); },
    HeightfieldCollider::ValidateSerializedDocument, HeightfieldCollider::GetTypeConstraints(),
    DescribeHeightfieldCollider);
} // namespace

void HeightfieldCollider::SetSize(const glm::vec3 &size)
{
    ValidateSize(size);
    m_size = size;
    m_cachedShape = nullptr;
    DataMut().deserialized = true;
    RebuildShape();
}
void HeightfieldCollider::SetHeights(const std::vector<float> &heights, uint32_t sampleCount)
{
    ValidateHeights(heights, sampleCount);
    auto staged = heights;
    m_heights.swap(staged);
    m_sampleCount = sampleCount;
    m_cachedShape = nullptr;
    DataMut().deserialized = true;
    RebuildShape();
}
void HeightfieldCollider::SetHeightSamples(const std::vector<float> &heights)
{
    const auto side = static_cast<uint32_t>(std::sqrt(static_cast<double>(heights.size())));
    SetHeights(heights, side);
}
JPH::RefConst<JPH::Shape> HeightfieldCollider::CreateJoltShape() const
{
    const auto *body = PhysicsECSStore::FindAttachedRigidbody(GetGameObject());
    if (body && body->IsEnabled())
        throw std::invalid_argument("HeightfieldCollider requires a static actor without an enabled Rigidbody");
    const auto scale = GetWorldScale();
    const auto center = GetCenterInRigidSpace();
    if (m_cachedShape && scale == m_cachedScale && center == m_cachedCenter)
        return m_cachedShape;
    const auto size = m_size * scale;
    if (size.x == 0.0f || size.y == 0.0f || size.z == 0.0f)
        return new JPH::EmptyShape();
    const auto step = size / static_cast<float>(m_sampleCount - 1);
    JPH::HeightFieldShapeSettings settings(m_heights.data(),
                                           JPH::Vec3(center.x - size.x * 0.5f, center.y, center.z - size.z * 0.5f),
                                           JPH::Vec3(step.x, size.y, step.z), m_sampleCount);
    settings.mBitsPerSample = 16;
    const auto result = settings.Create();
    if (result.HasError())
        throw std::invalid_argument(std::string("HeightfieldCollider: ") + result.GetError().c_str());
    m_cachedShape = result.Get();
    m_cachedScale = scale;
    m_cachedCenter = center;
    return m_cachedShape;
}
nlohmann::json HeightfieldCollider::SerializeDocument() const
{
    auto document = Collider::SerializeDocument();
    document["size"] = {m_size.x, m_size.y, m_size.z};
    document["sample_count"] = m_sampleCount;
    document["heights"] = m_heights;
    return document;
}
void HeightfieldCollider::ValidateSerializedDocument(const nlohmann::json &document)
{
    using namespace component_document_validation;
    ValidateComponentDocument(document, "HeightfieldCollider",
                              {"is_trigger", "center", "physic_material_guid", "size", "sample_count", "heights"});
    RequireBoolean(document, "is_trigger", "HeightfieldCollider");
    RequireFiniteVector(document, "center", 3, "HeightfieldCollider");
    RequireString(document, "physic_material_guid", "HeightfieldCollider");
    RequireFiniteVector(document, "size", 3, "HeightfieldCollider");
    const auto &size = document.at("size");
    ValidateSize({size[0].get<float>(), size[1].get<float>(), size[2].get<float>()});
    const auto count = RequireUnsignedInteger(document, "sample_count", "HeightfieldCollider");
    if (count > UINT32_MAX || !document.at("heights").is_array())
        throw std::invalid_argument("HeightfieldCollider grid description is invalid");
    for (const auto &sample : document.at("heights"))
        if (!sample.is_number())
            throw std::invalid_argument("HeightfieldCollider heights must be numbers");
    ValidateHeights(document.at("heights").get<std::vector<float>>(), static_cast<uint32_t>(count));
}
bool HeightfieldCollider::DeserializeDocument(const nlohmann::json &document)
{
    try {
        ValidateSerializedDocument(document);
        auto heights = document.at("heights").get<std::vector<float>>();
        const auto &size = document.at("size");
        const glm::vec3 stagedSize(size[0].get<float>(), size[1].get<float>(), size[2].get<float>());
        if (!Collider::DeserializeDocument(document))
            return false;
        m_size = stagedSize;
        m_sampleCount = document.at("sample_count").get<uint32_t>();
        m_heights = std::move(heights);
        m_cachedShape = nullptr;
        RebuildShape();
        return true;
    } catch (const std::exception &error) {
        INXLOG_ERROR("HeightfieldCollider::Deserialize failed: ", error.what());
        return false;
    }
}
std::unique_ptr<Component> HeightfieldCollider::Clone() const
{
    auto clone = std::make_unique<HeightfieldCollider>();
    CloneBaseColliderData(*clone);
    clone->m_size = m_size;
    clone->m_sampleCount = m_sampleCount;
    clone->m_heights = m_heights;
    return clone;
}
} // namespace infernux
