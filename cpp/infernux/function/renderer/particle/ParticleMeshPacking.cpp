#include "ParticleMeshPacking.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include <glm/glm.hpp>

namespace infernux::particle
{
namespace
{

uint32_t FloatBits(float value) noexcept
{
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void SetMeshError(std::string *error, std::string message)
{
    if (error)
        *error = std::move(message);
}

std::shared_ptr<rhi::BufferResource> CreateUploadedStorageBuffer(rhi::Device &device, const void *data, uint64_t bytes)
{
    rhi::BufferDesc desc;
    desc.byteSize = bytes;
    desc.usage = rhi::BufferUsageFlags::Storage;
    desc.memory = rhi::BufferMemory::Upload;
    desc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    desc.initialData = data;
    desc.initialDataBytes = bytes;
    const auto handle = device.CreateBuffer(desc);
    if (!handle.IsValid())
        return {};
    return std::make_shared<rhi::BufferResource>(device, handle, bytes);
}

} // namespace

bool PackParticleMeshGeometry(const MeshGeometry &geometry, const InxSkinnedMesh *skinned,
                              PackedParticleMeshPayload &out, std::string *error)
{
    out = {};
    const auto &sourceVertices = geometry.vertices;
    const auto &sourceIndices = geometry.indices;
    if (sourceVertices.empty() || sourceIndices.empty() || sourceIndices.size() % 3 != 0 ||
        sourceIndices.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        std::any_of(sourceIndices.begin(), sourceIndices.end(),
                    [&](uint32_t index) { return index >= sourceVertices.size(); })) {
        SetMeshError(error, "GPU particle Mesh output requires valid indexed geometry");
        return false;
    }

    out.vertices.reserve(sourceVertices.size());
    for (const auto &source : sourceVertices) {
        PackedParticleMeshVertex vertex;
        vertex.position = {source.pos.x, source.pos.y, source.pos.z, 1.0f};
        vertex.normal = {source.normal.x, source.normal.y, source.normal.z, 0.0f};
        vertex.tangent = {source.tangent.x, source.tangent.y, source.tangent.z, source.tangent.w};
        vertex.color = {source.color.x, source.color.y, source.color.z, 1.0f};
        vertex.uv = {source.texCoord.x, source.texCoord.y, 0.0f, 0.0f};
        out.vertices.push_back(vertex);
    }

    if (skinned) {
        if (skinned->influences.size() != sourceVertices.size()) {
            SetMeshError(error, "GPU particle Skinned Mesh influence count does not match its vertices");
            return false;
        }
        out.skinInfluences.reserve(skinned->influences.size());
        for (const auto &source : skinned->influences) {
            PackedParticleSkinInfluence influence;
            influence.bones = source.boneIndex;
            influence.weights = source.weight;
            out.skinInfluences.push_back(influence);
        }
    }

    out.samplingPrimitives.reserve(sourceIndices.size() + sourceIndices.size() / 3);
    double cumulativeArea = 0.0;
    for (size_t index = 0; index < sourceIndices.size(); index += 3) {
        const uint32_t first = sourceIndices[index];
        const uint32_t second = sourceIndices[index + 1];
        const uint32_t third = sourceIndices[index + 2];
        const glm::vec3 edgeA = sourceVertices[second].pos - sourceVertices[first].pos;
        const glm::vec3 edgeB = sourceVertices[third].pos - sourceVertices[first].pos;
        const double area = static_cast<double>(glm::length(glm::cross(edgeA, edgeB))) * 0.5;
        if (!std::isfinite(area) || area <= 1.0e-12)
            continue;
        cumulativeArea += area;
        out.samplingPrimitives.push_back({first, second, third, FloatBits(static_cast<float>(cumulativeArea))});
    }
    const size_t samplingTriangleCount = out.samplingPrimitives.size();
    if (samplingTriangleCount == 0 || !std::isfinite(cumulativeArea) || cumulativeArea <= 0.0) {
        SetMeshError(error, "GPU particle Mesh sampling requires non-degenerate triangles");
        return false;
    }
    const float inverseArea = static_cast<float>(1.0 / cumulativeArea);
    for (size_t index = 0; index < samplingTriangleCount; ++index) {
        float cumulative = 0.0f;
        std::memcpy(&cumulative, &out.samplingPrimitives[index].cdfOrPadding, sizeof(cumulative));
        out.samplingPrimitives[index].cdfOrPadding = FloatBits(cumulative * inverseArea);
    }
    out.samplingPrimitives[samplingTriangleCount - 1].cdfOrPadding = FloatBits(1.0f);

    std::vector<std::pair<uint32_t, uint32_t>> uniqueEdges;
    uniqueEdges.reserve(sourceIndices.size());
    for (size_t index = 0; index < sourceIndices.size(); index += 3) {
        const std::array<uint32_t, 3> triangle = {sourceIndices[index], sourceIndices[index + 1],
                                                  sourceIndices[index + 2]};
        for (size_t edge = 0; edge < triangle.size(); ++edge) {
            const uint32_t first = triangle[edge];
            const uint32_t second = triangle[(edge + 1) % triangle.size()];
            if (first != second)
                uniqueEdges.emplace_back(std::min(first, second), std::max(first, second));
        }
    }
    std::sort(uniqueEdges.begin(), uniqueEdges.end());
    uniqueEdges.erase(std::unique(uniqueEdges.begin(), uniqueEdges.end()), uniqueEdges.end());
    double cumulativeLength = 0.0;
    for (const auto &[first, second] : uniqueEdges) {
        const double length = static_cast<double>(glm::length(sourceVertices[second].pos - sourceVertices[first].pos));
        if (!std::isfinite(length) || length <= 1.0e-12)
            continue;
        cumulativeLength += length;
        out.samplingPrimitives.push_back({first, second, FloatBits(static_cast<float>(cumulativeLength)), 0u});
    }
    const size_t samplingEdgeCount = out.samplingPrimitives.size() - samplingTriangleCount;
    if (samplingEdgeCount == 0 || !std::isfinite(cumulativeLength) || cumulativeLength <= 0.0) {
        SetMeshError(error, "GPU particle Mesh edge sampling requires non-degenerate edges");
        return false;
    }
    const float inverseLength = static_cast<float>(1.0 / cumulativeLength);
    for (size_t index = samplingTriangleCount; index < out.samplingPrimitives.size(); ++index) {
        float cumulative = 0.0f;
        std::memcpy(&cumulative, &out.samplingPrimitives[index].thirdOrCdf, sizeof(cumulative));
        out.samplingPrimitives[index].thirdOrCdf = FloatBits(cumulative * inverseLength);
    }
    out.samplingPrimitives.back().thirdOrCdf = FloatBits(1.0f);

    out.indices = sourceIndices;
    out.samplingTriangleCount = static_cast<uint32_t>(samplingTriangleCount);
    out.samplingEdgeCount = static_cast<uint32_t>(samplingEdgeCount);
    return true;
}

std::shared_ptr<GpuParticleMeshBuffers> UploadParticleMeshBuffers(rhi::Device &device, const InxMesh &mesh,
                                                                  std::string *error)
{
    const auto geometry = mesh.GetGeometrySnapshot();
    if (!geometry) {
        SetMeshError(error, "GPU particle Mesh geometry is unavailable");
        return {};
    }
    const auto skinned = mesh.GetSkinnedData();
    PackedParticleMeshPayload packed;
    if (!PackParticleMeshGeometry(*geometry, skinned.get(), packed, error))
        return {};

    auto result = std::make_shared<GpuParticleMeshBuffers>();
    result->vertices = CreateUploadedStorageBuffer(device, packed.vertices.data(),
                                                   packed.vertices.size() * sizeof(PackedParticleMeshVertex));
    result->indices =
        CreateUploadedStorageBuffer(device, packed.indices.data(), packed.indices.size() * sizeof(uint32_t));
    result->samplingTriangles =
        CreateUploadedStorageBuffer(device, packed.samplingPrimitives.data(),
                                    packed.samplingPrimitives.size() * sizeof(PackedParticleMeshPrimitive));
    if (!packed.skinInfluences.empty()) {
        result->skinInfluences = CreateUploadedStorageBuffer(
            device, packed.skinInfluences.data(), packed.skinInfluences.size() * sizeof(PackedParticleSkinInfluence));
        if (!result->skinInfluences || !result->skinInfluences->IsValid()) {
            SetMeshError(error, "GPU particle Skinned Mesh influence buffer upload failed");
            return {};
        }
    }
    result->vertexCount = static_cast<uint32_t>(packed.vertices.size());
    result->indexCount = static_cast<uint32_t>(packed.indices.size());
    result->samplingTriangleCount = packed.samplingTriangleCount;
    result->samplingEdgeCount = packed.samplingEdgeCount;
    if (!result->IsValid()) {
        SetMeshError(error, "GPU particle Mesh buffer upload failed");
        return {};
    }
    return result;
}

} // namespace infernux::particle
