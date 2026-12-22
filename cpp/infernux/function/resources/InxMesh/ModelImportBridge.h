#pragma once

#include <assimp/material.h>
#include <assimp/scene.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernux
{

struct InxModelImporterHandle;
struct InxSpatialSortHandle;

struct InxModelImportApi
{
    uint32_t abiVersion = 1;

    InxModelImporterHandle *(*createImporter)() = nullptr;
    void (*destroyImporter)(InxModelImporterHandle *importer) = nullptr;
    const aiScene *(*readFile)(InxModelImporterHandle *importer, const char *utf8Path, unsigned int flags) = nullptr;
    const aiScene *(*applyPostProcessing)(InxModelImporterHandle *importer, unsigned int flags) = nullptr;
    const char *(*getErrorString)(const InxModelImporterHandle *importer) = nullptr;

    InxSpatialSortHandle *(*createSpatialSort)(const aiVector3D *positions, unsigned int numPositions) = nullptr;
    void (*destroySpatialSort)(InxSpatialSortHandle *spatial) = nullptr;
    void (*querySpatialSort)(InxSpatialSortHandle *spatial, const aiVector3D *query, ai_real radius, bool exactOnly,
                             unsigned int *outIndices, unsigned int capacity, unsigned int *outCount) = nullptr;

    unsigned int (*getMaterialTextureCount)(const aiMaterial *mat, aiTextureType type) = nullptr;
    aiReturn (*getMaterialTexture)(const aiMaterial *mat, aiTextureType type, unsigned int index, aiString *path,
                                   aiTextureMapping *mapping, unsigned int *uvIndex, ai_real *blend, aiTextureOp *op,
                                   aiTextureMapMode *mapMode) = nullptr;
    aiReturn (*getMaterialString)(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                                  aiString *out) = nullptr;
    aiReturn (*getMaterialColor)(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                                 aiColor4D *out) = nullptr;
    aiReturn (*getMaterialFloat)(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                                 float *out) = nullptr;
    aiReturn (*getMaterialInt)(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                               int *out) = nullptr;
    aiReturn (*getMaterialUVTransform)(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                                       aiUVTransform *out) = nullptr;
    const char *(*textureTypeToString)(aiTextureType type) = nullptr;
    const aiTexture *(*getEmbeddedTexture)(const aiScene *scene, const char *filename) = nullptr;
};

using InxGetModelImportApiFn = const InxModelImportApi *(*)();

/// Lazily loads InfernuxModelImport on first authoring model import call.
/// Cooked runtime asset loads never invoke this entry point.
const InxModelImportApi &GetModelImportApi();

class ScopedModelImporter
{
  public:
    ScopedModelImporter() : m_api(&GetModelImportApi()), m_handle(m_api->createImporter())
    {
    }
    ~ScopedModelImporter()
    {
        if (m_handle && m_api)
            m_api->destroyImporter(m_handle);
    }
    ScopedModelImporter(const ScopedModelImporter &) = delete;
    ScopedModelImporter &operator=(const ScopedModelImporter &) = delete;

    const aiScene *ReadFile(const std::string &path, unsigned int flags)
    {
        return m_api->readFile(m_handle, path.c_str(), flags);
    }
    const aiScene *ApplyPostProcessing(unsigned int flags)
    {
        return m_api->applyPostProcessing(m_handle, flags);
    }
    const char *GetErrorString() const
    {
        const char *err = m_api->getErrorString(m_handle);
        return err ? err : "";
    }
    const InxModelImportApi &Api() const noexcept
    {
        return *m_api;
    }

  private:
    const InxModelImportApi *m_api = nullptr;
    InxModelImporterHandle *m_handle = nullptr;
};

class ScopedSpatialSort
{
  public:
    ScopedSpatialSort(const aiVector3D *positions, unsigned int numPositions)
        : m_api(&GetModelImportApi()), m_handle(m_api->createSpatialSort(positions, numPositions))
    {
    }
    ~ScopedSpatialSort()
    {
        if (m_handle && m_api)
            m_api->destroySpatialSort(m_handle);
    }
    ScopedSpatialSort(const ScopedSpatialSort &) = delete;
    ScopedSpatialSort &operator=(const ScopedSpatialSort &) = delete;

    void Query(const aiVector3D &query, ai_real radius, bool exactOnly, std::vector<unsigned int> &outNeighbors)
    {
        if (outNeighbors.capacity() < 16)
            outNeighbors.reserve(16);
        outNeighbors.resize(outNeighbors.capacity());
        unsigned int count = 0;
        m_api->querySpatialSort(m_handle, &query, radius, exactOnly, outNeighbors.data(),
                                static_cast<unsigned int>(outNeighbors.size()), &count);
        if (count > outNeighbors.size()) {
            outNeighbors.resize(count);
            m_api->querySpatialSort(m_handle, &query, radius, exactOnly, outNeighbors.data(), count, &count);
        }
        outNeighbors.resize(count);
    }

  private:
    const InxModelImportApi *m_api = nullptr;
    InxSpatialSortHandle *m_handle = nullptr;
};

} // namespace infernux
