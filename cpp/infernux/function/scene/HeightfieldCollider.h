#pragma once

#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include "Collider.h"

namespace infernux
{
/// Static square terrain. Samples are normalized elevations in row-major Z/X order.
class HeightfieldCollider final : public Collider
{
  public:
    [[nodiscard]] static ComponentTypeConstraints GetTypeConstraints()
    {
        auto constraints = Collider::GetTypeConstraints();
        constraints.incompatibleTypes = {"Rigidbody"};
        return constraints;
    }
    [[nodiscard]] const char *GetTypeName() const override
    {
        return "HeightfieldCollider";
    }
    [[nodiscard]] glm::vec3 GetSize() const
    {
        return m_size;
    }
    void SetSize(const glm::vec3 &size);
    [[nodiscard]] uint32_t GetSampleCount() const
    {
        return m_sampleCount;
    }
    [[nodiscard]] const std::vector<float> &GetHeights() const
    {
        return m_heights;
    }
    void SetHeights(const std::vector<float> &heights, uint32_t sampleCount);
    void SetHeightSamples(const std::vector<float> &heights);
    [[nodiscard]] JPH::RefConst<JPH::Shape> CreateJoltShape() const override;
    [[nodiscard]] nlohmann::json SerializeDocument() const override;
    static void ValidateSerializedDocument(const nlohmann::json &document);
    bool DeserializeDocument(const nlohmann::json &document) override;
    [[nodiscard]] std::unique_ptr<Component> Clone() const override;

  private:
    glm::vec3 m_size{1.0f};
    uint32_t m_sampleCount = 4;
    std::vector<float> m_heights = std::vector<float>(16, 0.0f);
    mutable JPH::RefConst<JPH::Shape> m_cachedShape;
    mutable glm::vec3 m_cachedScale{0.0f}, m_cachedCenter{0.0f};
};
} // namespace infernux
