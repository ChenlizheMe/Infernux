#include "InxMesh.h"
#include "ModelMeshIdentity.h"

#include <function/resources/InxResource/InxResourceMeta.h>
#include <function/resources/InxSkinnedMesh/InxSkinnedMesh.h>

#include <core/log/InxLog.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace infernux
{

namespace
{
std::atomic<uint64_t> g_nextMeshStorageIdentity{1};
}

void InxMesh::SetImportMetadata(std::shared_ptr<const InxResourceMeta> metadata)
{
    std::shared_ptr<const ModelMeshIdentityIndex> identities;
    if (metadata && metadata->HasKey("model_meshes")) {
        identities = std::make_shared<const ModelMeshIdentityIndex>(
            nlohmann::json::parse(metadata->GetDataAs<std::string>("model_meshes")));
    }
    m_importMetadata = std::move(metadata);
    m_modelMeshIdentities = std::move(identities);
}

const std::vector<std::string> *InxMesh::FindModelMeshPath(const std::string &identity) const
{
    return m_modelMeshIdentities ? m_modelMeshIdentities->FindPath(identity) : nullptr;
}

std::string InxMesh::FindModelMeshIdentity(const std::vector<std::string> &path) const
{
    return m_modelMeshIdentities ? m_modelMeshIdentities->FindIdentity(path) : std::string{};
}

void InxMesh::RequireCpuReadable(std::string_view operation) const
{
    if (!m_cpuReadable)
        throw std::runtime_error(std::string(operation) +
                                 " requires Model Importer Read/Write to be enabled; GPU readback is not implicit");
    if (!HasCpuGeometry())
        throw std::runtime_error(std::string(operation) + " cannot access released mesh CPU geometry");
}

size_t InxMesh::ReleaseCpuGeometry()
{
    if (m_cpuReadable || !HasCpuGeometry())
        return 0;
    const size_t before = GetRuntimeMemoryBytes();
    const auto stripStreams = [](const std::shared_ptr<const MeshGeometry> &source) {
        if (!source)
            return std::shared_ptr<const MeshGeometry>{};
        auto metadata = std::make_shared<MeshGeometry>();
        metadata->storageIdentity = source->storageIdentity;
        metadata->subMeshes = source->subMeshes;
        metadata->boundsMin = source->boundsMin;
        metadata->boundsMax = source->boundsMax;
        metadata->vertexCount = source->vertexCount;
        metadata->indexCount = source->indexCount;
        metadata->morphTargets.reserve(source->morphTargets.size());
        for (const auto &target : source->morphTargets)
            metadata->morphTargets.push_back({target.name, target.defaultWeight, {}, {}, {}});
        return std::shared_ptr<const MeshGeometry>(std::move(metadata));
    };
    m_geometry = stripStreams(m_geometry);
    m_modelSourceGeometry = stripStreams(m_modelSourceGeometry);
    const size_t after = GetRuntimeMemoryBytes();
    return before > after ? before - after : 0;
}

std::vector<std::string> InxMesh::GetModelNodePath(size_t index) const
{
    std::vector<std::string> path;
    for (int32_t node = static_cast<int32_t>(index); node >= 0; node = m_modelNodes.at(node).parentIndex)
        path.push_back(m_modelNodes.at(node).name);
    std::reverse(path.begin(), path.end());
    return path;
}

int32_t InxMesh::RequireModelNode(const std::vector<std::string> &path) const
{
    int32_t found = -1;
    for (size_t i = 0; i < m_modelNodes.size(); ++i) {
        if (m_modelNodes[i].nodeGroup < 0 || GetModelNodePath(i) != path)
            continue;
        if (found >= 0)
            throw std::invalid_argument("Ambiguous model mesh node path");
        found = static_cast<int32_t>(i);
    }
    if (found < 0 || !m_modelSourceGeometry)
        throw std::invalid_argument("Model mesh node no longer exists; choose an existing mesh");
    return found;
}

std::shared_ptr<InxMesh> InxMesh::CreateModelNodeCopy(const std::vector<std::string> &path) const
{
    // This is an internal authoring/preview extraction path, not the public
    // Read/Write scripting surface. It may consume import staging while that
    // staging is resident, but it must never slice streams after Player has
    // released them.
    if (!HasCpuGeometry())
        throw std::runtime_error("Mesh.create_model_node_copy cannot access released mesh CPU geometry");
    const auto &node = m_modelNodes[RequireModelNode(path)];
    const auto &source = *m_modelSourceGeometry;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<SubMesh> subMeshes;
    std::vector<MeshMorphTarget> morphTargets;
    morphTargets.reserve(source.morphTargets.size());
    for (const auto &sourceTarget : source.morphTargets) {
        MeshMorphTarget target;
        target.name = sourceTarget.name;
        target.defaultWeight = sourceTarget.defaultWeight;
        morphTargets.push_back(std::move(target));
    }
    for (const auto &sub : source.subMeshes) {
        if (sub.nodeGroup != static_cast<uint32_t>(node.nodeGroup))
            continue;
        auto copy = sub;
        copy.vertexStart = static_cast<uint32_t>(vertices.size());
        copy.indexStart = static_cast<uint32_t>(indices.size());
        copy.nodeGroup = 0;
        vertices.insert(vertices.end(), source.vertices.begin() + sub.vertexStart,
                        source.vertices.begin() + sub.vertexStart + sub.vertexCount);
        for (size_t targetIndex = 0; targetIndex < source.morphTargets.size(); ++targetIndex) {
            const auto &sourceTarget = source.morphTargets[targetIndex];
            auto &target = morphTargets[targetIndex];
            target.positionDeltas.insert(target.positionDeltas.end(),
                                         sourceTarget.positionDeltas.begin() + sub.vertexStart,
                                         sourceTarget.positionDeltas.begin() + sub.vertexStart + sub.vertexCount);
            if (!sourceTarget.normalDeltas.empty())
                target.normalDeltas.insert(target.normalDeltas.end(),
                                           sourceTarget.normalDeltas.begin() + sub.vertexStart,
                                           sourceTarget.normalDeltas.begin() + sub.vertexStart + sub.vertexCount);
            if (!sourceTarget.tangentDeltas.empty())
                target.tangentDeltas.insert(target.tangentDeltas.end(),
                                            sourceTarget.tangentDeltas.begin() + sub.vertexStart,
                                            sourceTarget.tangentDeltas.begin() + sub.vertexStart + sub.vertexCount);
        }
        for (uint32_t i = 0; i < sub.indexCount; ++i)
            indices.push_back(source.indices[sub.indexStart + i] - sub.vertexStart + copy.vertexStart);
        subMeshes.push_back(std::move(copy));
    }
    auto result = std::make_shared<InxMesh>();
    result->SetName(node.name);
    result->SetData(std::move(vertices), std::move(indices), std::move(subMeshes), std::move(morphTargets));
    result->SetIndexFormat(m_indexFormat);
    result->SetCompression(m_compression);
    result->SetMaterialSlotNames(m_materialSlotNames);
    result->SetMaterialSlotData(m_materialSlotData);
    return result;
}

size_t MeshGeometry::GetRuntimeMemoryBytes() const noexcept
{
    size_t bytes = sizeof(*this) + vertices.capacity() * sizeof(Vertex) + indices.capacity() * sizeof(uint32_t) +
                   subMeshes.capacity() * sizeof(SubMesh) + morphTargets.capacity() * sizeof(MeshMorphTarget);
    for (const auto &subMesh : subMeshes)
        bytes += subMesh.name.capacity();
    for (const auto &target : morphTargets)
        bytes += target.name.capacity() + target.positionDeltas.capacity() * sizeof(glm::vec3) +
                 target.normalDeltas.capacity() * sizeof(glm::vec3) +
                 target.tangentDeltas.capacity() * sizeof(glm::vec3);
    return bytes;
}

size_t InxMesh::GetObjectMemoryBytes() const noexcept
{
    size_t bytes = sizeof(*this) + m_name.capacity() + m_guid.capacity() + m_filePath.capacity();
    bytes += m_materialSlotNames.capacity() * sizeof(std::string);
    for (const auto &name : m_materialSlotNames)
        bytes += name.capacity();
    bytes += m_materialSlotData.capacity() * sizeof(MaterialSlotData);
    for (const auto &material : m_materialSlotData) {
        bytes += material.sourceId.capacity() + material.materialGuid.capacity();
        for (const auto &guid : material.textureGuids)
            bytes += guid.capacity();
    }
    bytes += m_nodeNames.capacity() * sizeof(std::string);
    for (const auto &name : m_nodeNames)
        bytes += name.capacity();
    bytes += m_modelNodes.capacity() * sizeof(ImportedModelNode);
    for (const auto &node : m_modelNodes)
        bytes += node.name.capacity();
    return bytes;
}

size_t InxMesh::GetRuntimeMemoryBytes() const noexcept
{
    size_t bytes = GetObjectMemoryBytes() + m_geometry->GetRuntimeMemoryBytes();
    if (m_modelSourceGeometry && m_modelSourceGeometry != m_geometry)
        bytes += m_modelSourceGeometry->GetRuntimeMemoryBytes();
    if (m_skinnedData)
        bytes += m_skinnedData->GetRuntimeMemoryBytes();
    return bytes;
}

void InxMesh::SetModelNodes(std::vector<ImportedModelNode> nodes)
{
    if (m_modelSourceGeometry) {
        SetModelData(m_modelSourceGeometry->vertices, m_modelSourceGeometry->indices, m_modelSourceGeometry->subMeshes,
                     std::move(nodes), m_modelSourceGeometry->morphTargets);
        return;
    }
    std::vector<bool> assignedGroups(m_nodeNames.size(), false);
    for (size_t index = 0; index < nodes.size(); ++index) {
        const auto &node = nodes[index];
        if (node.parentIndex < -1 || (node.parentIndex >= 0 && static_cast<size_t>(node.parentIndex) >= index))
            throw std::invalid_argument("Model nodes require parent-before-child order");
        if (node.nodeGroup < -1 || (node.nodeGroup >= 0 && static_cast<size_t>(node.nodeGroup) >= m_nodeNames.size()))
            throw std::invalid_argument("Model node refers to an invalid geometry group");
        if (node.nodeGroup >= 0) {
            if (assignedGroups[node.nodeGroup])
                throw std::invalid_argument("Model geometry group belongs to more than one node");
            assignedGroups[node.nodeGroup] = true;
        }
        for (glm::length_t column = 0; column < 4; ++column)
            for (glm::length_t row = 0; row < 4; ++row)
                if (!std::isfinite(node.localTransform[column][row]))
                    throw std::invalid_argument("Model node transform must be finite");
        if (node.localTransform[0][3] != 0.0f || node.localTransform[1][3] != 0.0f ||
            node.localTransform[2][3] != 0.0f || node.localTransform[3][3] != 1.0f)
            throw std::invalid_argument("Model node transform must be affine");
    }
    m_modelNodes = std::move(nodes);
}

void InxMesh::SetSkinnedData(std::shared_ptr<const InxSkinnedMesh> skinnedData)
{
    if (skinnedData && !skinnedData->IsAssetPayloadValid())
        throw std::invalid_argument("InxMesh cannot attach invalid skinned data");
    m_skinnedData = std::move(skinnedData);
    ++m_generation;
}

void InxMesh::SetModelData(std::vector<Vertex> vertices, std::vector<uint32_t> indices, std::vector<SubMesh> subMeshes,
                           std::vector<ImportedModelNode> nodes, std::vector<MeshMorphTarget> morphTargets)
{
    // Validate and derive away from the published generation. Neither source
    // geometry nor its model-space view may be partially replaced on failure.
    InxMesh candidate;
    candidate.SetNodeNames(m_nodeNames);
    candidate.SetModelNodes(std::move(nodes));
    candidate.SetData(std::move(vertices), std::move(indices), std::move(subMeshes), std::move(morphTargets));
    const auto source = candidate.GetGeometrySnapshot();
    auto bakedVertices = source->vertices;
    auto bakedSubMeshes = source->subMeshes;
    auto bakedMorphTargets = source->morphTargets;
    std::vector<glm::mat4> world(candidate.m_modelNodes.size());
    std::vector<int32_t> groupNodes(m_nodeNames.size(), -1);
    for (size_t index = 0; index < candidate.m_modelNodes.size(); ++index) {
        const auto &node = candidate.m_modelNodes[index];
        world[index] = node.parentIndex < 0 ? node.localTransform : world[node.parentIndex] * node.localTransform;
        if (node.nodeGroup >= 0)
            groupNodes[node.nodeGroup] = static_cast<int32_t>(index);
    }
    const auto normalized = [](const glm::vec3 &value) {
        const float squared = glm::dot(value, value);
        return squared > 0.0f ? value / std::sqrt(squared) : glm::vec3(0.0f);
    };
    std::vector<int32_t> vertexGroups(source->vertices.size(), -1);
    for (auto &sub : bakedSubMeshes) {
        if (sub.nodeGroup >= groupNodes.size() || groupNodes[sub.nodeGroup] < 0 ||
            sub.vertexStart > bakedVertices.size() || sub.vertexCount > bakedVertices.size() - sub.vertexStart ||
            sub.indexStart > source->indices.size() || sub.indexCount > source->indices.size() - sub.indexStart)
            throw std::invalid_argument("Model source geometry has an invalid node or submesh range");
        const auto &matrix = world[groupNodes[sub.nodeGroup]];
        const glm::mat3 linear(matrix);
        const float orientation = glm::determinant(linear) < 0.0f ? -1.0f : 1.0f;
        // Cofactors transform normals even at singular authored scales. A
        // fully collapsed surface has a zero normal, not NaNs from inverse().
        const glm::mat3 normals(glm::cross(linear[1], linear[2]) * orientation,
                                glm::cross(linear[2], linear[0]) * orientation,
                                glm::cross(linear[0], linear[1]) * orientation);
        sub.boundsMin = sub.vertexCount ? glm::vec3(std::numeric_limits<float>::max()) : glm::vec3(0.0f);
        sub.boundsMax = sub.vertexCount ? glm::vec3(std::numeric_limits<float>::lowest()) : glm::vec3(0.0f);
        for (size_t offset = 0; offset < sub.vertexCount; ++offset) {
            const size_t index = sub.vertexStart + offset;
            if (vertexGroups[index] >= 0 && vertexGroups[index] != static_cast<int32_t>(sub.nodeGroup))
                throw std::invalid_argument("Model source vertices cannot belong to different node spaces");
            vertexGroups[index] = static_cast<int32_t>(sub.nodeGroup);
            const auto &original = source->vertices[index];
            auto &vertex = bakedVertices[index];
            vertex.pos = glm::vec3(matrix * glm::vec4(original.pos, 1.0f));
            vertex.normal = normalized(normals * original.normal);
            vertex.tangent =
                glm::vec4(normalized(linear * glm::vec3(original.tangent)), original.tangent.w * orientation);
            sub.boundsMin = glm::min(sub.boundsMin, vertex.pos);
            sub.boundsMax = glm::max(sub.boundsMax, vertex.pos);
            for (auto &target : bakedMorphTargets) {
                const glm::vec3 sourcePositionDelta = target.positionDeltas[index];
                target.positionDeltas[index] = linear * sourcePositionDelta;
                if (!target.normalDeltas.empty()) {
                    const glm::vec3 sourceNormal = original.normal;
                    const glm::vec3 targetNormal = sourceNormal + target.normalDeltas[index];
                    target.normalDeltas[index] = normalized(normals * targetNormal) - vertex.normal;
                }
                if (!target.tangentDeltas.empty()) {
                    const glm::vec3 sourceTangent = glm::vec3(original.tangent);
                    const glm::vec3 targetTangent = sourceTangent + target.tangentDeltas[index];
                    target.tangentDeltas[index] = normalized(linear * targetTangent) - glm::vec3(vertex.tangent);
                }
            }
        }
        for (size_t offset = 0; offset < sub.indexCount; ++offset) {
            const uint32_t vertex = source->indices[sub.indexStart + offset];
            if (vertex < sub.vertexStart || vertex - sub.vertexStart >= sub.vertexCount)
                throw std::invalid_argument("Model source index crosses its local vertex range");
        }
    }
    if (std::find(vertexGroups.begin(), vertexGroups.end(), -1) != vertexGroups.end())
        throw std::invalid_argument("Model source vertices must belong to a node space");
    candidate.SetData(std::move(bakedVertices), source->indices, std::move(bakedSubMeshes),
                      std::move(bakedMorphTargets));
    m_geometry = candidate.m_geometry;
    m_modelSourceGeometry = source;
    m_modelNodes = std::move(candidate.m_modelNodes);
    m_primaryArtifactRevision.reset();
    ++m_generation;
}

void InxMesh::ReplaceImportedContent(InxMesh replacement) noexcept
{
    replacement.m_guid = std::move(m_guid);
    replacement.m_generation = m_generation + 1;
    *this = std::move(replacement);
}

void InxMesh::SetData(std::vector<Vertex> vertices, std::vector<uint32_t> indices, std::vector<SubMesh> subMeshes,
                      std::vector<MeshMorphTarget> morphTargets)
{
    std::unordered_set<std::string_view> morphNames;
    morphNames.reserve(morphTargets.size());
    const auto finite = [](const glm::vec3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    for (const auto &target : morphTargets) {
        if (target.name.empty() || !morphNames.insert(target.name).second || !std::isfinite(target.defaultWeight) ||
            target.positionDeltas.size() != vertices.size() ||
            (!target.normalDeltas.empty() && target.normalDeltas.size() != vertices.size()) ||
            (!target.tangentDeltas.empty() && target.tangentDeltas.size() != vertices.size()) ||
            !std::all_of(target.positionDeltas.begin(), target.positionDeltas.end(), finite) ||
            !std::all_of(target.normalDeltas.begin(), target.normalDeltas.end(), finite) ||
            !std::all_of(target.tangentDeltas.begin(), target.tangentDeltas.end(), finite))
            throw std::invalid_argument("Mesh morph targets require unique names and finite vertex-aligned deltas");
    }
    auto geometry = std::make_shared<MeshGeometry>();
    geometry->storageIdentity = g_nextMeshStorageIdentity.fetch_add(1, std::memory_order_relaxed);
    geometry->vertices = std::move(vertices);
    geometry->indices = std::move(indices);
    geometry->subMeshes = std::move(subMeshes);
    geometry->morphTargets = std::move(morphTargets);
    geometry->vertexCount = static_cast<uint32_t>(geometry->vertices.size());
    geometry->indexCount = static_cast<uint32_t>(geometry->indices.size());
    if (!geometry->vertices.empty()) {
        constexpr float INF = std::numeric_limits<float>::max();
        geometry->boundsMin = glm::vec3(INF);
        geometry->boundsMax = glm::vec3(-INF);
        for (const auto &vertex : geometry->vertices) {
            geometry->boundsMin = glm::min(geometry->boundsMin, vertex.pos);
            geometry->boundsMax = glm::max(geometry->boundsMax, vertex.pos);
        }
    }
    m_geometry = std::move(geometry);
    m_modelSourceGeometry.reset();
    m_primaryArtifactRevision.reset();
    ++m_generation;
}

void InxMesh::UpdateVertexRange(size_t first, const std::vector<Vertex> &replacement)
{
    RequireCpuReadable("Mesh.update_vertices");
    if (first > m_geometry->vertices.size() || replacement.size() > m_geometry->vertices.size() - first)
        throw std::invalid_argument("Mesh vertex update exceeds the existing vertex range");
    if (replacement.empty())
        return;

    auto vertices = m_geometry->vertices;
    std::copy(replacement.begin(), replacement.end(), vertices.begin() + first);
    ReplaceVerticesPreservingTopology(std::move(vertices));
}

void InxMesh::ReplaceVerticesPreservingTopology(std::vector<Vertex> vertices)
{
    RequireCpuReadable("Mesh.update_vertices");
    if (vertices.size() != m_geometry->vertices.size())
        throw std::invalid_argument("Mesh vertex replacement must match the existing vertex count");
    if (vertices.empty())
        return;

    auto subMeshes = m_geometry->subMeshes;
    const Vertex *vtx = vertices.data();
    const size_t totalVertices = vertices.size();
    for (auto &subMesh : subMeshes) {
        subMesh.boundsMin = glm::vec3(0.0f);
        subMesh.boundsMax = glm::vec3(0.0f);
        if (subMesh.vertexCount == 0)
            continue;
        if (subMesh.vertexStart > totalVertices || subMesh.vertexCount > totalVertices - subMesh.vertexStart)
            throw std::out_of_range("SubMesh vertex range exceeds mesh vertex stream");
        glm::vec3 bMin(std::numeric_limits<float>::max());
        glm::vec3 bMax(-std::numeric_limits<float>::max());
        const size_t start = static_cast<size_t>(subMesh.vertexStart);
        const size_t count = static_cast<size_t>(subMesh.vertexCount);
        for (size_t offset = 0; offset < count; ++offset) {
            const auto &position = vtx[start + offset].pos;
            bMin = glm::min(bMin, position);
            bMax = glm::max(bMax, position);
        }
        subMesh.boundsMin = bMin;
        subMesh.boundsMax = bMax;
    }
    SetData(std::move(vertices), m_geometry->indices, std::move(subMeshes), m_geometry->morphTargets);
}

} // namespace infernux
