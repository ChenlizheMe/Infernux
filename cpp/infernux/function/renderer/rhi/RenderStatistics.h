#pragma once

#include <cstdint>

namespace infernux::rhi
{
struct RenderStatistics
{
    uint64_t drawCalls = 0;
    uint64_t indirectDrawCalls = 0;
    uint64_t savedMeshDrawCalls = 0;
    uint64_t meshTriangles = 0;
    uint64_t shadowMeshTriangles = 0;
    uint64_t meshIndices = 0;
    uint64_t cpuMeshCandidates = 0;
    uint64_t cpuMeshVisible = 0;
    uint64_t gpuMeshCandidates = 0;
    uint64_t gpuMeshVisible = 0;
    uint64_t sceneMeshUploadBytes = 0;
    uint64_t graphBufferCopyBytes = 0;
    uint32_t graphicsPasses = 0;
    uint32_t computePasses = 0;
    uint32_t cameras = 0;
    uint32_t graphicsPipelineBinds = 0;
    uint32_t shadowDrawCalls = 0;
    double commandRecordingMs = 0.0;
    bool meshCountsComplete = true;
};
} // namespace infernux::rhi
