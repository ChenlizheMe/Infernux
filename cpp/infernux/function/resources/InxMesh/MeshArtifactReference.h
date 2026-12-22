#pragma once

#include <platform/filesystem/FileRevision.h>

#include <cstdint>
#include <string>

namespace infernux
{

/// Identity of the primary artifact used to publish a mesh runtime version.
struct MeshArtifactReference
{
    std::string path;
    std::string sourceHash;
    FileRevision revision;
    uint32_t mergedVertexCount = 0;
    uint32_t nodeLocalVertexCount = 0;
};

} // namespace infernux
