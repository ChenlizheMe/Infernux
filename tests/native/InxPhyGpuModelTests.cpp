// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include <function/scene/physics/inxphygpu/InxPhyGpuModel.h>

#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace
{
using namespace infernux::physics::inxphygpu;

template <class T> void CheckRows(const std::vector<T> &a, const std::vector<T> &b, const char *name)
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (a.size() != b.size() || (!a.empty() && std::memcmp(a.data(), b.data(), sizeof(T) * a.size()) != 0))
        throw std::runtime_error(name);
}

void Compare(const InxPhyGpuModel &a, const InxPhyGpuModel &b)
{
    if (a.dimensions.state != b.dimensions.state || a.dimensions.layout != b.dimensions.layout ||
        a.massFactors.layout != b.massFactors.layout ||
        a.massFactors.sparseBlockCount != b.massFactors.sparseBlockCount)
        throw std::runtime_error("layout");
#define CHECK(field) CheckRows(a.field, b.field, #field)
    CHECK(bodies);
    CHECK(bodyRows);
    CHECK(geometries);
    CHECK(branches);
    CHECK(dofs);
    CHECK(joints);
    CHECK(massAdjacency);
    CHECK(massFactors.smallBlocks);
    CHECK(massFactors.tiledBlocks);
    CHECK(massFactors.tileElements);
    CHECK(massFactors.sparseTopology);
    CHECK(initial.positions);
    CHECK(initial.velocities);
    CHECK(initial.kinematicMotion);
    CHECK(initial.kinematicPoses);
    CHECK(initial.staticPoses);
#undef CHECK
}

void Exercise(uint32_t count, uint32_t variant)
{
    std::vector<ModelBodyDefinition> authored(count);
    std::vector<ModelGeometryDefinition> geometries;
    size_t dynamicCount = 0, drivenCount = 0;
    for (uint32_t i = 0; i < count; ++i) {
        auto &b = authored[i];
        b.pose.position = {static_cast<float>(i), -0.0f, 7.5f, 0};
        b.pose.rotation = {0.0f, 0.0f, 1.0f, -0.0f};
        b.inertiaPose.position[0] = float(i + 1) * 0.17f;
        const auto mode = variant < 3 ? variant : ((i * 17 + variant) % 5);
        if (mode == 0) {
            b.editableStatic = true;
        } else if (mode == 1) {
            b.kinematic = true;
            ++drivenCount;
        } else {
            b.mass = 3.1415f * (i + 1);
            b.gravityCompensation = -0.1f;
            b.principalInertia = {1.0f, 2.0f, 3.0f};
            b.joints.push_back({ModelJointType::Free});
            ++dynamicCount;
        }
        for (uint32_t j = 0; j < (i + variant) % 4; ++j)
            geometries.push_back({i, j, 1u << j, 0x7fu, b.pose});
    }

    // The general builder is the reference for device row order and numerical state.
    const auto baseline = BuildInxPhyGpuModel(authored, geometries);
    InxPhyGpuRigidModelBuilder builder(count, dynamicCount, drivenCount, geometries.size());
    size_t next = 0;
    for (uint32_t i = 0; i < count; ++i) {
        auto &b = authored[i];
        const bool freeJoint = !b.joints.empty();
        b.joints.clear();
        builder.AddBody(b, freeJoint);
        while (next < geometries.size() && geometries[next].body == i)
            builder.AddGeometry(geometries[next++]);
    }
    Compare(baseline, builder.Finish());
}

} // namespace

int main()
{
    for (uint32_t count : {0u, 1u, 2u, 7u, 8u, 11u, 12u, 13u, 63u, 127u, 128u, 129u, 255u, 256u, 257u, 1023u})
        for (uint32_t variant = 0; variant < 8; ++variant)
            Exercise(count, variant);
    return 0;
}
