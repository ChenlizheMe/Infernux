#pragma once

#include <function/renderer/InxRenderStruct.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernux
{

/// Draw-local location in one of the two RHI index streams. Keeping the format
/// in the range makes a mesh format change select a different buffer instead of
/// reusing bytes published under the previous interpretation.
struct PackedMeshIndexRange
{
    MeshIndexFormat format = MeshIndexFormat::UInt32;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    int32_t baseVertex = 0;
};

struct PackedMeshIndexStreams
{
    std::vector<uint16_t> uint16Indices;
    std::vector<uint32_t> uint32Indices;
};

/// Validate and append one draw to the format-specific GPU index stream.
///
/// Indices retain their canonical vertex addresses so CPU uploads and resident
/// compute streams use the same topology without a vertex remap. Every UInt16
/// range is padded to a 4-byte multiple so both Vulkan inline buffer updates
/// and WebGPU queue buffer writes remain aligned at every range boundary.
PackedMeshIndexRange PackMeshIndexRange(PackedMeshIndexStreams &streams, MeshIndexFormat requestedFormat,
                                        size_t vertexBase, size_t vertexCount,
                                        const std::vector<uint32_t> &authoritativeIndices, size_t indexStart,
                                        size_t indexCount);

} // namespace infernux
