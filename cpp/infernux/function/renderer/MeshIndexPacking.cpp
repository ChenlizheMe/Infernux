#include "MeshIndexPacking.h"

#include <limits>
#include <stdexcept>

namespace infernux
{
namespace
{
template <typename Index> void RequireAppendCapacity(const std::vector<Index> &target, size_t count, size_t padding = 0)
{
    constexpr size_t maxDrawIndex = std::numeric_limits<uint32_t>::max();
    if (target.size() > maxDrawIndex || count > maxDrawIndex - target.size() ||
        padding > maxDrawIndex - target.size() - count)
        throw std::overflow_error("Mesh index stream exceeds the DrawIndexed uint32 range");
}
} // namespace

PackedMeshIndexRange PackMeshIndexRange(PackedMeshIndexStreams &streams, MeshIndexFormat requestedFormat,
                                        size_t vertexBase, size_t vertexCount,
                                        const std::vector<uint32_t> &authoritativeIndices, size_t indexStart,
                                        size_t indexCount)
{
    if (vertexBase > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::overflow_error("Mesh vertex rebase exceeds the DrawIndexed int32 range");
    if (indexStart > authoritativeIndices.size() || indexCount > authoritativeIndices.size() - indexStart)
        throw std::invalid_argument("Mesh draw index range exceeds the authoritative CPU index stream");
    if (indexCount > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
        throw std::overflow_error("Mesh draw index count exceeds the DrawIndexed uint32 range");

    const MeshIndexFormat format = ResolveMeshIndexFormat(requestedFormat, vertexCount, authoritativeIndices);
    PackedMeshIndexRange range;
    range.format = format;
    range.indexCount = static_cast<uint32_t>(indexCount);
    range.baseVertex = static_cast<int32_t>(vertexBase);
    if (vertexCount != 0 && vertexCount - 1 > std::numeric_limits<uint32_t>::max() - vertexBase)
        throw std::overflow_error("Mesh rebased vertex index exceeds the uint32 GPU range");

    // ResolveMeshIndexFormat validates every authoritative index before this
    // point, including the UInt16 narrowing contract. Reserve before append so
    // allocation failure leaves the selected stream unchanged.
    if (format == MeshIndexFormat::UInt16) {
        // Both Vulkan vkCmdUpdateBuffer and WebGPU WriteBuffer require 4-byte
        // upload multiples. Pad every UInt16 range to an even element count so
        // both the whole stream and every subsequent range offset stay aligned.
        const size_t padding = indexCount % 2U;
        RequireAppendCapacity(streams.uint16Indices, indexCount, padding);
        range.firstIndex = static_cast<uint32_t>(streams.uint16Indices.size());
        streams.uint16Indices.reserve(streams.uint16Indices.size() + indexCount + padding);
        for (size_t offset = 0; offset < indexCount; ++offset)
            streams.uint16Indices.push_back(static_cast<uint16_t>(authoritativeIndices[indexStart + offset]));
        if (padding != 0)
            streams.uint16Indices.push_back(0);
    } else if (format == MeshIndexFormat::UInt32) {
        RequireAppendCapacity(streams.uint32Indices, indexCount);
        range.firstIndex = static_cast<uint32_t>(streams.uint32Indices.size());
        streams.uint32Indices.reserve(streams.uint32Indices.size() + indexCount);
        streams.uint32Indices.insert(streams.uint32Indices.end(), authoritativeIndices.begin() + indexStart,
                                     authoritativeIndices.begin() + indexStart + indexCount);
    } else {
        throw std::invalid_argument("Mesh draw resolved to an unsupported index format");
    }
    return range;
}

} // namespace infernux
