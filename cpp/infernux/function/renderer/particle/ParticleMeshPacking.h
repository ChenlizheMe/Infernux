#pragma once

#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxSkinnedMesh/InxSkinnedMesh.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernux::particle
{

struct alignas(16) PackedParticleMeshVertex
{
    std::array<float, 4> position{};
    std::array<float, 4> normal{};
    std::array<float, 4> tangent{};
    std::array<float, 4> color{};
    std::array<float, 4> uv{};
};

struct alignas(16) PackedParticleMeshPrimitive
{
    uint32_t first = 0;
    uint32_t second = 0;
    uint32_t thirdOrCdf = 0;
    uint32_t cdfOrPadding = 0;
};

struct alignas(16) PackedParticleSkinInfluence
{
    std::array<uint32_t, 4> bones{};
    std::array<float, 4> weights{};
};

struct PackedParticleMeshPayload
{
    std::vector<PackedParticleMeshVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<PackedParticleMeshPrimitive> samplingPrimitives;
    std::vector<PackedParticleSkinInfluence> skinInfluences;
    uint32_t samplingTriangleCount = 0;
    uint32_t samplingEdgeCount = 0;
};

struct GpuParticleMeshBuffers
{
    std::shared_ptr<rhi::BufferResource> vertices;
    std::shared_ptr<rhi::BufferResource> indices;
    std::shared_ptr<rhi::BufferResource> samplingTriangles;
    std::shared_ptr<rhi::BufferResource> skinInfluences;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    uint32_t samplingTriangleCount = 0;
    uint32_t samplingEdgeCount = 0;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return vertices && vertices->IsValid() && indices && indices->IsValid() && samplingTriangles &&
               samplingTriangles->IsValid() && vertexCount > 0 && indexCount > 0 && samplingTriangleCount > 0 &&
               samplingEdgeCount > 0;
    }
};

/// Build area-weighted triangle CDFs, length-weighted edge CDFs, and optional
/// skin influences for GPU particle Mesh outputs and Mesh Data interfaces.
[[nodiscard]] bool PackParticleMeshGeometry(const MeshGeometry &geometry, const InxSkinnedMesh *skinned,
                                            PackedParticleMeshPayload &out, std::string *error = nullptr);

/// Upload packed particle mesh buffers directly through `rhi::Device`.
[[nodiscard]] std::shared_ptr<GpuParticleMeshBuffers>
UploadParticleMeshBuffers(rhi::Device &device, const InxMesh &mesh, std::string *error = nullptr);

} // namespace infernux::particle
