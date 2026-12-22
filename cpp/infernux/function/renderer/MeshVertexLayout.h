#pragma once

#include "InxRenderStruct.h"
#include "rhi/RhiDescriptors.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

namespace infernux
{

/// The engine mesh stream has one layout on every device. Shader compilation
/// selects the locations it reads; backend adapters only translate formats.
inline constexpr uint32_t MeshVisibleInstanceLocation = 8;
inline constexpr uint32_t MeshVisibleInstanceBuffer = 1;
inline constexpr std::array<rhi::VertexAttribute, 9> MeshVertexAttributes{{
    {0, 0, rhi::VertexFormat::Float32x3, offsetof(Vertex, pos)},
    {1, 0, rhi::VertexFormat::Float32x3, offsetof(Vertex, normal)},
    {2, 0, rhi::VertexFormat::Float32x4, offsetof(Vertex, tangent)},
    {3, 0, rhi::VertexFormat::Float32x3, offsetof(Vertex, color)},
    {4, 0, rhi::VertexFormat::Float32x2, offsetof(Vertex, texCoord)},
    {5, 0, rhi::VertexFormat::Uint32x4, offsetof(Vertex, boneIndices)},
    {6, 0, rhi::VertexFormat::Float32x4, offsetof(Vertex, boneWeights)},
    {7, 0, rhi::VertexFormat::Float32x2, offsetof(Vertex, texCoord1)},
    {MeshVisibleInstanceLocation, MeshVisibleInstanceBuffer, rhi::VertexFormat::Uint32, 0},
}};

template <class Inputs> rhi::VertexInputLayout MeshVertexLayout(const Inputs &inputs)
{
    rhi::VertexInputLayout layout;
    for (const auto &input : inputs) {
        if (input.location >= MeshVertexAttributes.size())
            throw std::invalid_argument("Mesh vertex input is outside the engine vertex stream: " + input.name);
        const auto &attribute = MeshVertexAttributes[input.location];
        layout.attributes[layout.attributeCount++] = attribute;
        layout.bufferCount = std::max(layout.bufferCount, attribute.bufferSlot + 1);
    }
    if (layout.bufferCount)
        layout.buffers[0] = {sizeof(Vertex), rhi::VertexStepMode::Vertex};
    if (layout.bufferCount == 2)
        layout.buffers[MeshVisibleInstanceBuffer] = {sizeof(uint32_t), rhi::VertexStepMode::Instance};
    return layout;
}

} // namespace infernux
