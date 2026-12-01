#include "ModelImportBridge.h"
#include "ModelSourceIO.h"

#include <assimp/Importer.hpp>
#include <assimp/SpatialSort.h>
#include <assimp/material.h>
#include <assimp/scene.h>

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define INX_MODEL_IMPORT_EXPORT extern "C" __declspec(dllexport)
#else
#define INX_MODEL_IMPORT_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace infernux
{

struct InxModelImporterHandle
{
    Assimp::Importer importer;
};

struct InxSpatialSortHandle
{
    Assimp::SpatialSort spatial;
    std::vector<unsigned int> scratch;

    InxSpatialSortHandle(const aiVector3D *positions, unsigned int numPositions)
        : spatial(positions, numPositions, sizeof(aiVector3D))
    {
    }
};

namespace
{

InxModelImporterHandle *CreateImporterImpl()
{
    return new InxModelImporterHandle();
}

void DestroyImporterImpl(InxModelImporterHandle *handle)
{
    delete handle;
}

const aiScene *ReadFileImpl(InxModelImporterHandle *handle, const char *utf8Path, unsigned int flags)
{
    if (!handle || !utf8Path)
        return nullptr;
    return ReadModelSource(handle->importer, std::string(utf8Path), flags);
}

const aiScene *ApplyPostProcessingImpl(InxModelImporterHandle *handle, unsigned int flags)
{
    if (!handle)
        return nullptr;
    return handle->importer.ApplyPostProcessing(flags);
}

const char *GetErrorStringImpl(const InxModelImporterHandle *handle)
{
    if (!handle)
        return "null model importer handle";
    return handle->importer.GetErrorString();
}

InxSpatialSortHandle *CreateSpatialSortImpl(const aiVector3D *positions, unsigned int numPositions)
{
    return new InxSpatialSortHandle(positions, numPositions);
}

void DestroySpatialSortImpl(InxSpatialSortHandle *handle)
{
    delete handle;
}

void QuerySpatialSortImpl(InxSpatialSortHandle *handle, const aiVector3D *query, ai_real radius, bool exactOnly,
                          unsigned int *outIndices, unsigned int capacity, unsigned int *outCount)
{
    if (!outCount)
        return;
    *outCount = 0;
    if (!handle || !query)
        return;
    handle->scratch.clear();
    if (exactOnly)
        handle->spatial.FindIdenticalPositions(*query, handle->scratch);
    else
        handle->spatial.FindPositions(*query, radius, handle->scratch);
    const unsigned int count = static_cast<unsigned int>(handle->scratch.size());
    *outCount = count;
    if (outIndices && count > 0 && count <= capacity)
        std::memcpy(outIndices, handle->scratch.data(), static_cast<size_t>(count) * sizeof(unsigned int));
}

unsigned int GetMaterialTextureCountImpl(const aiMaterial *mat, aiTextureType type)
{
    return mat ? mat->GetTextureCount(type) : 0u;
}

aiReturn GetMaterialTextureImpl(const aiMaterial *mat, aiTextureType type, unsigned int index, aiString *path,
                                aiTextureMapping *mapping, unsigned int *uvIndex, ai_real *blend, aiTextureOp *op,
                                aiTextureMapMode *mapMode)
{
    if (!mat || !path)
        return AI_FAILURE;
    return mat->GetTexture(type, index, path, mapping, uvIndex, blend, op, mapMode);
}

aiReturn GetMaterialStringImpl(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                               aiString *out)
{
    if (!mat || !key || !out)
        return AI_FAILURE;
    return mat->Get(key, type, index, *out);
}

aiReturn GetMaterialColorImpl(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                              aiColor4D *out)
{
    if (!mat || !key || !out)
        return AI_FAILURE;
    return mat->Get(key, type, index, *out);
}

aiReturn GetMaterialFloatImpl(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                              float *out)
{
    if (!mat || !key || !out)
        return AI_FAILURE;
    return mat->Get(key, type, index, *out);
}

aiReturn GetMaterialIntImpl(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index, int *out)
{
    if (!mat || !key || !out)
        return AI_FAILURE;
    return mat->Get(key, type, index, *out);
}

aiReturn GetMaterialUVTransformImpl(const aiMaterial *mat, const char *key, unsigned int type, unsigned int index,
                                    aiUVTransform *out)
{
    if (!mat || !key || !out)
        return AI_FAILURE;
    return mat->Get(key, type, index, *out);
}

const char *TextureTypeToStringImpl(aiTextureType type)
{
    return aiTextureTypeToString(type);
}

const aiTexture *GetEmbeddedTextureImpl(const aiScene *scene, const char *filename)
{
    if (!scene || !filename)
        return nullptr;
    return scene->GetEmbeddedTexture(filename);
}

const InxModelImportApi kModelImportApi{
    1u,
    &CreateImporterImpl,
    &DestroyImporterImpl,
    &ReadFileImpl,
    &ApplyPostProcessingImpl,
    &GetErrorStringImpl,
    &CreateSpatialSortImpl,
    &DestroySpatialSortImpl,
    &QuerySpatialSortImpl,
    &GetMaterialTextureCountImpl,
    &GetMaterialTextureImpl,
    &GetMaterialStringImpl,
    &GetMaterialColorImpl,
    &GetMaterialFloatImpl,
    &GetMaterialIntImpl,
    &GetMaterialUVTransformImpl,
    &TextureTypeToStringImpl,
    &GetEmbeddedTextureImpl,
};

} // namespace
} // namespace infernux

INX_MODEL_IMPORT_EXPORT const infernux::InxModelImportApi *InxGetModelImportApi()
{
    return &infernux::kModelImportApi;
}
