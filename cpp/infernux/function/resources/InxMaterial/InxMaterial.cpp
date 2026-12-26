#include "InxMaterial.h"
#include "MaterialDocumentValidation.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/log/InxLog.h>
#include <core/types/ShaderProgramArtifact.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <function/renderer/MaterialBufferBinding.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetDependencyGraph.h>
#include <function/resources/AssetFormatRegistry.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxResource/InxResourceMeta.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>
#include <function/scene/MeshRenderer.h>
#include <functional>
#include <nlohmann/json.hpp>
#include <platform/filesystem/AssetDocument.h>
#include <platform/filesystem/DocumentStore.h>
#include <platform/filesystem/InxPath.h>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

using json = nlohmann::json;

namespace infernux
{

namespace
{

// One out-of-line publication shared by AssetRuntime and renderer DLLs.
// Inline counters in the header would create independent Windows DLL copies.
std::atomic<uint64_t> g_materialRoutingRevision{1};

bool IsBuiltinTextureToken(const std::string &value)
{
    return value == "white" || value == "black" || value == "normal";
}

std::optional<MaterialPropertyType> ShaderMaterialPropertyType(const ShaderProgramPropertyBinding &binding)
{
    if (binding.IsTexture() || binding.type == "Texture2D")
        return MaterialPropertyType::Texture2D;
    return MaterialPropertyTypeFromName(binding.type);
}

bool MaterialValueMatchesType(const MaterialProperty &property, MaterialPropertyType type)
{
    return MaterialPropertyTypesCompatible(type, property.type) &&
           MaterialPropertyValueMatchesType(type, property.value);
}

MaterialPropertyValue ShaderPropertyFallback(MaterialPropertyType type)
{
    switch (type) {
    case MaterialPropertyType::Float:
        return 0.0f;
    case MaterialPropertyType::Float2:
        return glm::vec2(0.0f);
    case MaterialPropertyType::Float3:
        return glm::vec3(0.0f);
    case MaterialPropertyType::Float4:
        return glm::vec4(0.0f);
    case MaterialPropertyType::Color:
        return glm::vec4(1.0f);
    case MaterialPropertyType::Int:
        return 0;
    case MaterialPropertyType::Bool:
        return false;
    case MaterialPropertyType::UInt:
        return uint32_t{0};
    case MaterialPropertyType::Mat3:
        return glm::mat3(1.0f);
    case MaterialPropertyType::Mat4:
        return glm::mat4(1.0f);
    case MaterialPropertyType::Texture2D:
        return std::string{};
    case MaterialPropertyType::FloatArray:
        return std::vector<float>{};
    case MaterialPropertyType::Float4Array:
        return std::vector<glm::vec4>{};
    }
    return 0.0f;
}

MaterialPropertyValue ParseShaderPropertyDefault(const ShaderProgramPropertyBinding &binding, MaterialPropertyType type)
{
    if (type == MaterialPropertyType::Texture2D || binding.defaultValue.empty())
        return ShaderPropertyFallback(type);

    const auto value = json::parse(binding.defaultValue, nullptr, false);
    if (value.is_discarded())
        return ShaderPropertyFallback(type);

    try {
        if (type == MaterialPropertyType::Float && value.is_number())
            return value.get<float>();
        if (type == MaterialPropertyType::Int && value.is_number_integer())
            return value.get<int>();
        if (type == MaterialPropertyType::Bool && value.is_boolean())
            return value.get<bool>();
        if (type == MaterialPropertyType::UInt && value.is_number_integer())
            return value.get<uint32_t>();

        const auto readVector = [&value](float *destination, size_t count) {
            if (!value.is_array() || value.size() != count)
                return false;
            for (size_t index = 0; index < count; ++index) {
                if (!value[index].is_number())
                    return false;
                destination[index] = value[index].get<float>();
            }
            return true;
        };
        if (type == MaterialPropertyType::Float2) {
            glm::vec2 result{};
            if (readVector(&result[0], 2))
                return result;
        } else if (type == MaterialPropertyType::Float3) {
            glm::vec3 result{};
            if (readVector(&result[0], 3))
                return result;
        } else if (type == MaterialPropertyType::Float4 || type == MaterialPropertyType::Color) {
            glm::vec4 result{};
            if (readVector(&result[0], 4))
                return result;
        } else if (type == MaterialPropertyType::Mat3) {
            std::array<float, 9> values;
            if (readVector(values.data(), values.size())) {
                glm::mat3 result;
                for (glm::length_t column = 0; column < 3; ++column)
                    for (glm::length_t row = 0; row < 3; ++row)
                        result[column][row] = values[column * 3 + row];
                return result;
            }
        } else if (type == MaterialPropertyType::Mat4) {
            glm::mat4 result{0.0f};
            if (readVector(&result[0][0], 16))
                return result;
        } else if (type == MaterialPropertyType::FloatArray && value.is_array()) {
            std::vector<float> result;
            result.reserve(value.size());
            for (const auto &element : value) {
                if (!element.is_number())
                    return ShaderPropertyFallback(type);
                result.push_back(element.get<float>());
            }
            return result;
        } else if (type == MaterialPropertyType::Float4Array && value.is_array()) {
            std::vector<glm::vec4> result;
            result.reserve(value.size());
            for (const auto &element : value) {
                if (!element.is_array() || element.size() != 4)
                    return ShaderPropertyFallback(type);
                glm::vec4 vector{};
                for (size_t component = 0; component < 4; ++component) {
                    if (!element[component].is_number())
                        return ShaderPropertyFallback(type);
                    vector[component] = element[component].get<float>();
                }
                result.push_back(vector);
            }
            return result;
        }
    } catch (const json::exception &) {
    }
    return ShaderPropertyFallback(type);
}

std::string RestoreTextureGuidReference(const std::string &textureGuid)
{
    if (textureGuid.empty() || IsBuiltinTextureToken(textureGuid))
        return textureGuid;

    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    if (database == nullptr)
        return textureGuid;

    const auto metadata = database->GetMetaByGuid(textureGuid);
    if (!metadata)
        return textureGuid;
    if (metadata->GetResourceType() != ResourceType::Texture &&
        metadata->GetResourceType() != ResourceType::RenderTexture)
        throw std::invalid_argument("asset GUID is not a Texture or RenderTexture: " + textureGuid);
    return textureGuid;
}

json SerializeShaderReference(const ShaderAssetReference &reference)
{
    return {
        {"guid", reference.guid},
        {"shader_id", reference.shaderId},
    };
}

ShaderAssetReference DeserializeShaderReference(const json &document)
{
    return ShaderAssetReference{
        document["guid"].get<std::string>(),
        document["shader_id"].get<std::string>(),
        {},
    };
}

std::string ResolveEngineTextureGuid(const std::string &textureRef)
{
    if (IsBuiltinTextureToken(textureRef))
        return textureRef;
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    if (database == nullptr)
        throw std::logic_error("engine texture bootstrap requires an initialized AssetDatabase");

    const auto guid = database->GetPackagedResourceGuid(textureRef);
    if (!guid.empty())
        return guid;
    throw std::invalid_argument("engine texture cannot be resolved: " + textureRef);
}

std::shared_ptr<InxMaterial> CreateTexturedComponentGizmoIconMaterial(const std::string &name,
                                                                      const std::string &textureRef)
{
    auto material = std::make_shared<InxMaterial>(name);
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/editor/gizmo_icon");

    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.topology = MaterialPrimitiveTopology::TriangleList;
    state.depthTestEnable = true;
    state.depthWriteEnable = false;
    state.depthCompareOp = MaterialCompareOp::LessOrEqual;
    state.blendEnable = true;
    state.srcColorBlendFactor = MaterialBlendFactor::SourceAlpha;
    state.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    state.colorBlendOp = MaterialBlendOp::Add;
    state.srcAlphaBlendFactor = MaterialBlendFactor::One;
    state.dstAlphaBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    state.alphaBlendOp = MaterialBlendOp::Add;
    // Authored icon alpha includes translucent interiors, not just edge
    // coverage. A mask cutoff destroys those areas (e.g. the light bulb).
    state.alphaClipEnabled = false;
    state.alphaClipThreshold = 0.0f;
    state.renderQueue = 24950;
    material->SetRenderState(state);
    material->PrepareShaderDefaults();
    material->SyncAlphaClipProperty();

    material->SetColor("base_color", glm::vec4(1.0f));
    material->SetTextureGuid("albedo_map", ResolveEngineTextureGuid(textureRef));
    MaterialTextureSampler iconSampler;
    iconSampler.minFilter = MaterialSamplerFilter::Linear;
    iconSampler.magFilter = MaterialSamplerFilter::Linear;
    // Preserve smooth within-mip filtering, but never blend two downsampled
    // alpha masks together. The shader's small negative LOD bias selects the
    // next finer authored mip and nearest-mip selection keeps thin icon
    // strokes crisp at their 40-60 px Scene-view size.
    iconSampler.mipFilter = MaterialSamplerFilter::Nearest;
    iconSampler.addressU = MaterialSamplerAddress::Clamp;
    iconSampler.addressV = MaterialSamplerAddress::Clamp;
    material->SetTextureSampler("albedo_map", iconSampler);
    material->SetBuiltin(true);

    return material;
}

MaterialCompareOp ParseDepthCompareOpString(const std::string &value, MaterialCompareOp fallback)
{
    if (value == "on" || value == "true" || value == "less")
        return MaterialCompareOp::Less;
    if (value == "equal")
        return MaterialCompareOp::Equal;
    if (value == "less_equal")
        return MaterialCompareOp::LessOrEqual;
    if (value == "always")
        return MaterialCompareOp::Always;
    if (value == "never")
        return MaterialCompareOp::Never;
    if (value == "greater")
        return MaterialCompareOp::Greater;
    if (value == "not_equal")
        return MaterialCompareOp::NotEqual;
    if (value == "greater_equal")
        return MaterialCompareOp::GreaterOrEqual;
    return fallback;
}

bool ApplyDepthTestMeta(RenderState &renderState, const std::string &depthTest, bool canEditDepthTest,
                        bool canEditDepthCompare)
{
    if (depthTest.empty() || !canEditDepthTest) {
        return false;
    }

    bool changed = false;
    if (depthTest == "off" || depthTest == "false") {
        if (renderState.depthTestEnable) {
            renderState.depthTestEnable = false;
            changed = true;
        }
        return changed;
    }

    if (!renderState.depthTestEnable) {
        renderState.depthTestEnable = true;
        changed = true;
    }
    if (!canEditDepthCompare) {
        return changed;
    }

    MaterialCompareOp newOp = ParseDepthCompareOpString(depthTest, renderState.depthCompareOp);
    if (newOp != renderState.depthCompareOp) {
        renderState.depthCompareOp = newOp;
        changed = true;
    }
    return changed;
}

bool ApplyBlendMeta(RenderState &renderState, const std::string &blend, bool canEditBlendEnable, bool canEditBlendMode)
{
    if (blend.empty() || !canEditBlendEnable) {
        return false;
    }

    if (blend == "off" || blend == "false") {
        if (!renderState.blendEnable) {
            return false;
        }
        renderState.blendEnable = false;
        return true;
    }

    if (!canEditBlendMode) {
        return false;
    }

    if (blend == "alpha") {
        renderState.blendEnable = true;
        renderState.srcColorBlendFactor = MaterialBlendFactor::SourceAlpha;
        renderState.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
        renderState.colorBlendOp = MaterialBlendOp::Add;
        renderState.srcAlphaBlendFactor = MaterialBlendFactor::One;
        renderState.dstAlphaBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
        renderState.alphaBlendOp = MaterialBlendOp::Add;
        return true;
    }
    if (blend == "premultiply" || blend == "premultiplied" || blend == "premultiplied_alpha") {
        renderState.blendEnable = true;
        renderState.srcColorBlendFactor = MaterialBlendFactor::One;
        renderState.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
        renderState.colorBlendOp = MaterialBlendOp::Add;
        renderState.srcAlphaBlendFactor = MaterialBlendFactor::One;
        renderState.dstAlphaBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
        renderState.alphaBlendOp = MaterialBlendOp::Add;
        return true;
    }
    if (blend == "additive") {
        renderState.blendEnable = true;
        renderState.srcColorBlendFactor = MaterialBlendFactor::One;
        renderState.dstColorBlendFactor = MaterialBlendFactor::One;
        renderState.colorBlendOp = MaterialBlendOp::Add;
        renderState.srcAlphaBlendFactor = MaterialBlendFactor::One;
        renderState.dstAlphaBlendFactor = MaterialBlendFactor::One;
        renderState.alphaBlendOp = MaterialBlendOp::Add;
        return true;
    }

    return false;
}

MaterialStencilOp ParseStencilOpString(const std::string &value)
{
    if (value == "keep")
        return MaterialStencilOp::Keep;
    if (value == "zero")
        return MaterialStencilOp::Zero;
    if (value == "replace")
        return MaterialStencilOp::Replace;
    if (value == "incr" || value == "increment_clamp")
        return MaterialStencilOp::IncrementAndClamp;
    if (value == "decr" || value == "decrement_clamp")
        return MaterialStencilOp::DecrementAndClamp;
    if (value == "invert")
        return MaterialStencilOp::Invert;
    if (value == "incr_wrap" || value == "increment_wrap")
        return MaterialStencilOp::IncrementAndWrap;
    if (value == "decr_wrap" || value == "decrement_wrap")
        return MaterialStencilOp::DecrementAndWrap;
    return MaterialStencilOp::Keep;
}

std::vector<std::string> SplitTrimmed(const std::string &text, char separator)
{
    std::vector<std::string> parts;
    std::istringstream stream(text);
    std::string token;
    while (std::getline(stream, token, separator)) {
        size_t start = token.find_first_not_of(" \t");
        size_t end = token.find_last_not_of(" \t");
        if (start != std::string::npos && end != std::string::npos) {
            parts.push_back(token.substr(start, end - start + 1));
        }
    }
    return parts;
}

bool ApplyStencilMeta(RenderState &renderState, const std::string &stencil)
{
    if (stencil.empty()) {
        return false;
    }

    std::vector<std::string> parts = SplitTrimmed(stencil, ',');
    if (parts.size() < 2) {
        return false;
    }

    MaterialStencilOpState opState{};
    opState.compareOp = ParseDepthCompareOpString(parts[0], MaterialCompareOp::Always);
    const auto reference = std::from_chars(parts[1].data(), parts[1].data() + parts[1].size(), opState.reference);
    if (reference.ec != std::errc{} || reference.ptr != parts[1].data() + parts[1].size())
        throw std::invalid_argument("Shader stencil reference must be an unsigned integer: " + parts[1]);
    opState.passOp = (parts.size() > 2) ? ParseStencilOpString(parts[2]) : MaterialStencilOp::Keep;
    opState.failOp = (parts.size() > 3) ? ParseStencilOpString(parts[3]) : MaterialStencilOp::Keep;
    opState.depthFailOp = (parts.size() > 4) ? ParseStencilOpString(parts[4]) : MaterialStencilOp::Keep;
    opState.compareMask = 0xFF;
    opState.writeMask = 0xFF;

    renderState.stencilTestEnable = true;
    renderState.stencilFront = opState;
    renderState.stencilBack = opState;
    return true;
}

} // namespace

uint64_t InxMaterial::GetRoutingPublicationRevision() noexcept
{
    return g_materialRoutingRevision.load(std::memory_order_relaxed);
}

void InxMaterial::NotifyRoutingChanged() noexcept
{
    g_materialRoutingRevision.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// RenderState Implementation
// ============================================================================

bool RenderState::operator==(const RenderState &other) const
{
    return cullMode == other.cullMode && frontFace == other.frontFace && polygonMode == other.polygonMode &&
           lineWidth == other.lineWidth && depthBiasEnable == other.depthBiasEnable &&
           depthBiasConstantFactor == other.depthBiasConstantFactor &&
           depthBiasSlopeFactor == other.depthBiasSlopeFactor && depthBiasClamp == other.depthBiasClamp &&
           topology == other.topology && depthTestEnable == other.depthTestEnable &&
           depthWriteEnable == other.depthWriteEnable && depthCompareOp == other.depthCompareOp &&
           stencilTestEnable == other.stencilTestEnable && stencilFront == other.stencilFront &&
           stencilBack == other.stencilBack && blendEnable == other.blendEnable &&
           srcColorBlendFactor == other.srcColorBlendFactor && dstColorBlendFactor == other.dstColorBlendFactor &&
           srcAlphaBlendFactor == other.srcAlphaBlendFactor && dstAlphaBlendFactor == other.dstAlphaBlendFactor &&
           colorBlendOp == other.colorBlendOp && alphaBlendOp == other.alphaBlendOp &&
           alphaClipEnabled == other.alphaClipEnabled && alphaClipThreshold == other.alphaClipThreshold &&
           renderQueue == other.renderQueue;
}

size_t RenderState::Hash() const
{
    size_t hash = 0;
    auto hashCombine = [&hash](size_t value) { hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2); };

    hashCombine(static_cast<size_t>(cullMode));
    hashCombine(static_cast<size_t>(frontFace));
    hashCombine(static_cast<size_t>(polygonMode));
    hashCombine(std::hash<float>{}(lineWidth));
    hashCombine(static_cast<size_t>(depthBiasEnable));
    if (depthBiasEnable) {
        hashCombine(std::hash<float>{}(depthBiasConstantFactor));
        hashCombine(std::hash<float>{}(depthBiasSlopeFactor));
        hashCombine(std::hash<float>{}(depthBiasClamp));
    }
    hashCombine(static_cast<size_t>(topology));
    hashCombine(static_cast<size_t>(depthTestEnable));
    hashCombine(static_cast<size_t>(depthWriteEnable));
    hashCombine(static_cast<size_t>(depthCompareOp));
    hashCombine(static_cast<size_t>(stencilTestEnable));
    if (stencilTestEnable) {
        hashCombine(static_cast<size_t>(stencilFront.failOp));
        hashCombine(static_cast<size_t>(stencilFront.passOp));
        hashCombine(static_cast<size_t>(stencilFront.depthFailOp));
        hashCombine(static_cast<size_t>(stencilFront.compareOp));
        hashCombine(static_cast<size_t>(stencilFront.compareMask));
        hashCombine(static_cast<size_t>(stencilFront.writeMask));
        hashCombine(static_cast<size_t>(stencilFront.reference));
        hashCombine(static_cast<size_t>(stencilBack.failOp));
        hashCombine(static_cast<size_t>(stencilBack.passOp));
        hashCombine(static_cast<size_t>(stencilBack.depthFailOp));
        hashCombine(static_cast<size_t>(stencilBack.compareOp));
        hashCombine(static_cast<size_t>(stencilBack.compareMask));
        hashCombine(static_cast<size_t>(stencilBack.writeMask));
        hashCombine(static_cast<size_t>(stencilBack.reference));
    }
    hashCombine(static_cast<size_t>(blendEnable));
    hashCombine(static_cast<size_t>(srcColorBlendFactor));
    hashCombine(static_cast<size_t>(dstColorBlendFactor));
    hashCombine(static_cast<size_t>(srcAlphaBlendFactor));
    hashCombine(static_cast<size_t>(dstAlphaBlendFactor));
    hashCombine(static_cast<size_t>(colorBlendOp));
    hashCombine(static_cast<size_t>(alphaBlendOp));
    hashCombine(static_cast<size_t>(alphaClipEnabled));
    if (alphaClipEnabled)
        hashCombine(std::hash<float>{}(alphaClipThreshold));
    hashCombine(static_cast<size_t>(renderQueue));

    return hash;
}

// ============================================================================
// InxMaterial Implementation
// ============================================================================

uint64_t InxMaterial::AllocateRuntimeId() noexcept
{
    static std::atomic<uint64_t> nextId{1};
    return nextId.fetch_add(1, std::memory_order_relaxed);
}

size_t InxMaterial::GetRuntimeMemoryBytes() const noexcept
{
    size_t bytes = sizeof(*this) + m_name.capacity() + m_guid.capacity() + m_filePath.capacity() +
                   m_vertexShader.guid.capacity() + m_vertexShader.shaderId.capacity() +
                   m_vertexShader.pathHint.capacity() + m_fragmentShader.guid.capacity() +
                   m_fragmentShader.shaderId.capacity() + m_fragmentShader.pathHint.capacity() + m_passTag.capacity();
    bytes += m_properties.bucket_count() * sizeof(void *);
    bytes += m_properties.size() * sizeof(std::pair<const std::string, MaterialProperty>);
    for (const auto &[key, property] : m_properties) {
        bytes += key.capacity() + property.name.capacity() + property.textureDefault.capacity();
        if (const auto *text = std::get_if<std::string>(&property.value))
            bytes += text->capacity();
    }
    bytes += m_shaderPropertyOrder.capacity() * sizeof(std::string);
    for (const auto &name : m_shaderPropertyOrder)
        bytes += name.capacity();
    bytes += m_textureSamplers.size() * (sizeof(MaterialTextureSampler) + sizeof(std::string));
    for (const auto &[name, sampler] : m_textureSamplers) {
        (void)sampler;
        bytes += name.capacity();
    }
    return bytes;
}

namespace
{
struct RuntimeMaterialTable
{
    std::mutex mutex;
    std::unordered_map<std::string, std::weak_ptr<InxMaterial>> entries;
};

RuntimeMaterialTable &GetRuntimeMaterialTable()
{
    static RuntimeMaterialTable *table = new RuntimeMaterialTable();
    return *table;
}
} // namespace

void InxMaterial::RegisterRuntimeMaterial(const std::shared_ptr<InxMaterial> &material)
{
    if (!material || !material->m_guid.empty())
        return;
    if (material->m_version == 0)
        ++material->m_version;
    auto &table = GetRuntimeMaterialTable();
    std::lock_guard<std::mutex> lock(table.mutex);
    table.entries[material->m_runtimeKey] = material;
}

std::shared_ptr<InxMaterial> InxMaterial::FindRuntimeMaterial(const std::string &runtimeKey)
{
    if (runtimeKey.empty())
        return nullptr;
    auto &table = GetRuntimeMaterialTable();
    std::lock_guard<std::mutex> lock(table.mutex);
    const auto it = table.entries.find(runtimeKey);
    if (it == table.entries.end())
        return nullptr;
    auto locked = it->second.lock();
    if (!locked)
        table.entries.erase(it);
    return locked;
}

InxMaterial::InxMaterial(const std::string &name) : m_name(name)
{
}

InxMaterial::~InxMaterial()
{
    if (m_guid.empty()) {
        auto &table = GetRuntimeMaterialTable();
        std::lock_guard<std::mutex> lock(table.mutex);
        table.entries.erase(m_runtimeKey);
    }
    if (m_dependencyGraph) {
        m_dependencyGraph->ClearRuntimeDependenciesOf(GetTextureDependencyOwner());
        if (m_guid.empty())
            m_dependencyGraph->ClearRuntimeDependenciesOf(GetMaterialKey());
    }
}

void InxMaterial::BindDependencyGraph(std::shared_ptr<AssetDependencyGraph> graph)
{
    if (m_dependencyGraph == graph)
        return;
    if (m_dependencyGraph && m_dependencyGraph != graph)
        throw std::logic_error("A published material belongs to a different asset database");
    m_dependencyGraph = std::move(graph);
    PublishDependencies();
}

void InxMaterial::PublishDependencies()
{
    const auto graph = m_dependencyGraph ? m_dependencyGraph : AssetDependencyGraph::Current();
    if (!graph)
        return;
    std::unordered_set<std::string> dependencies;
    for (const auto &[name, property] : m_properties) {
        if (property.type != MaterialPropertyType::Texture2D)
            continue;
        const auto &guid = std::get<std::string>(property.value);
        if (!guid.empty() && !IsBuiltinTextureToken(guid))
            dependencies.insert(guid);
    }
    for (const auto *reference : {&m_vertexShader, &m_fragmentShader})
        if (!reference->guid.empty())
            dependencies.insert(reference->guid);
    if (!m_guid.empty())
        graph->SetAssetDependencies(m_guid, dependencies);
    else {
        graph->ClearRuntimeDependenciesOf(GetMaterialKey());
        for (const auto &guid : dependencies)
            graph->AddRuntimeDependency(GetMaterialKey(), guid);
    }
}

InxMaterial::InxMaterial(const std::string &name, const std::string &shaderName)
    : m_name(name), m_fragmentShader(ResolveShaderReference({"", shaderName, ""}, "fragment"))
{
    m_vertexShader = {"", m_fragmentShader.guid.empty() ? shaderName : infernux::kStandardVertexShaderId, ""};
}

InxMaterial::InxMaterial(const InxMaterial &other)
    : m_name(other.m_name), m_guid(other.m_guid), m_filePath(other.m_filePath), m_builtin(other.m_builtin),
      m_vertexShader(other.m_vertexShader), m_fragmentShader(other.m_fragmentShader), m_passTag(other.m_passTag),
      m_renderState(other.m_renderState), m_renderStateOverrides(other.m_renderStateOverrides),
      m_properties(other.m_properties), m_textureSamplers(other.m_textureSamplers), m_buffers(other.m_buffers),
      m_shaderPropertyOrder(other.m_shaderPropertyOrder), m_pipelineDirty(true), m_propertiesDirty(true), m_version(0),
      m_isDeleted(other.m_isDeleted)
{
    m_selectedShaderArtifact = other.m_selectedShaderArtifact;
    // GPU-transient state must never be copied across logical material instances.
}

void InxMaterial::ResetRenderStateAuthorship()
{
    if (m_renderStateOverrides == 0)
        return;
    InvalidateShaderSelection();
    m_renderStateOverrides = 0;
    m_pipelineDirty = true;
    ++m_version;
    ++m_resourceVersion;
    NotifyRoutingChanged();
}

InxMaterial &InxMaterial::operator=(const InxMaterial &other)
{
    if (this == &other) {
        return *this;
    }

    InvalidateShaderSelection();
    m_cachedRenderPublication.reset();
    m_name = other.m_name;
    m_guid = other.m_guid;
    m_filePath = other.m_filePath;
    m_builtin = other.m_builtin;
    m_vertexShader = other.m_vertexShader;
    m_fragmentShader = other.m_fragmentShader;
    m_passTag = other.m_passTag;
    m_renderState = other.m_renderState;
    m_renderStateOverrides = other.m_renderStateOverrides;
    m_properties = other.m_properties;
    m_textureSamplers = other.m_textureSamplers;
    m_buffers = other.m_buffers;
    m_renderTextures.clear();
    m_runtimeTextureOverrides.clear();
    m_textureAssetsPending = true;
    m_shaderPropertyOrder = other.m_shaderPropertyOrder;

    m_pipelineDirty = true;
    m_propertiesDirty = true;
    m_version = 0;
    m_derivedVersion = 0;
    ++m_resourceVersion;
    m_isDeleted = other.m_isDeleted;

    NotifyRoutingChanged();
    return *this;
}

void InxMaterial::AdvanceAuthorVersion()
{
    ++m_version;
    NotifyPresentationContentChanged();
}

void InxMaterial::NotifyPresentationContentChanged()
{
    if (m_isRenderPublication)
        return;
    if (!m_dependencyGraph) {
        if (const auto graph = AssetDependencyGraph::Current())
            BindDependencyGraph(graph);
    } else {
        PublishDependencies();
    }
    if (m_dependencyGraph)
        m_dependencyGraph->PublishContentChange(GetMaterialKey());
}

void InxMaterial::SetPropertyValue(const std::string &name, MaterialPropertyType type, MaterialPropertyValue value)
{
    const auto existing = m_properties.find(name);
    const bool replacesTexture =
        existing != m_properties.end() && existing->second.type == MaterialPropertyType::Texture2D;
    if (existing != m_properties.end()) {
        if (!MaterialPropertyTypesCompatible(existing->second.type, type))
            throw std::invalid_argument("material property '" + name + "' has a different declared type");
        if (existing->second.type == MaterialPropertyType::FloatArray && type == MaterialPropertyType::FloatArray &&
            std::get<std::vector<float>>(existing->second.value).size() != std::get<std::vector<float>>(value).size())
            throw std::invalid_argument("material property '" + name + "' does not match the reflected array length");
        // Color and Float4 share a value shape; the declaration owns color
        // conversion and Inspector semantics, never the setter used today.
        type = existing->second.type;
        if (existing->second.type == MaterialPropertyType::Float4Array && type == MaterialPropertyType::Float4Array &&
            std::get<std::vector<glm::vec4>>(existing->second.value).size() !=
                std::get<std::vector<glm::vec4>>(value).size())
            throw std::invalid_argument("material property '" + name + "' does not match the reflected array length");
    }
    if (existing != m_properties.end() && type != MaterialPropertyType::Texture2D && existing->second.value == value &&
        !existing->second.inheritsShaderDefault &&
        (!m_rendererMaterialOverrides || m_rendererMaterialOverrides->properties.count(name)))
        return;
    const bool erasedRenderTexture = m_renderTextures.erase(name) != 0;
    if (erasedRenderTexture || replacesTexture)
        m_textureAssetsPending = true;
    if (m_rendererMaterialOverrides)
        m_rendererMaterialOverrides->properties.insert(name);
    m_runtimeTextureOverrides.erase(name);
    const bool hdr = existing != m_properties.end() && existing->second.hdr;
    const auto range = existing != m_properties.end() ? existing->second.range : std::nullopt;
    const std::string textureDefault = existing != m_properties.end() && type == MaterialPropertyType::Texture2D
                                           ? existing->second.textureDefault
                                           : std::string{};
    m_properties[name] = MaterialProperty{name, type, std::move(value), hdr, range, textureDefault};
    m_propertiesDirty = true;
    if (erasedRenderTexture || replacesTexture || type == MaterialPropertyType::Texture2D)
        ++m_resourceVersion;
    if (replacesTexture)
        PublishDependencies();
    AdvanceAuthorVersion();
}

const MaterialProperty &InxMaterial::RequireProperty(const std::string &name, MaterialPropertyType type) const
{
    const auto found = m_properties.find(name);
    if (found == m_properties.end())
        throw std::out_of_range("material has no property '" + name + "'");
    const auto &property = found->second;
    if (!MaterialPropertyTypesCompatible(property.type, type))
        throw std::invalid_argument("material property '" + name + "' has a different declared type");
    return property;
}

float InxMaterial::GetFloat(const std::string &name) const
{
    return std::get<float>(RequireProperty(name, MaterialPropertyType::Float).value);
}

int InxMaterial::GetInt(const std::string &name) const
{
    return std::get<int>(RequireProperty(name, MaterialPropertyType::Int).value);
}

bool InxMaterial::GetBool(const std::string &name) const
{
    return std::get<bool>(RequireProperty(name, MaterialPropertyType::Bool).value);
}

uint32_t InxMaterial::GetUInt(const std::string &name) const
{
    return std::get<uint32_t>(RequireProperty(name, MaterialPropertyType::UInt).value);
}

glm::vec2 InxMaterial::GetVector2(const std::string &name) const
{
    return std::get<glm::vec2>(RequireProperty(name, MaterialPropertyType::Float2).value);
}

glm::vec3 InxMaterial::GetVector3(const std::string &name) const
{
    return std::get<glm::vec3>(RequireProperty(name, MaterialPropertyType::Float3).value);
}

glm::vec4 InxMaterial::GetVector4(const std::string &name) const
{
    return std::get<glm::vec4>(RequireProperty(name, MaterialPropertyType::Float4).value);
}

glm::vec4 InxMaterial::GetColor(const std::string &name) const
{
    return std::get<glm::vec4>(RequireProperty(name, MaterialPropertyType::Color).value);
}

glm::mat4 InxMaterial::GetMatrix(const std::string &name) const
{
    return std::get<glm::mat4>(RequireProperty(name, MaterialPropertyType::Mat4).value);
}

glm::mat3 InxMaterial::GetMatrix3(const std::string &name) const
{
    return std::get<glm::mat3>(RequireProperty(name, MaterialPropertyType::Mat3).value);
}

const std::string &InxMaterial::GetTextureGuid(const std::string &name) const
{
    return std::get<std::string>(RequireProperty(name, MaterialPropertyType::Texture2D).value);
}

void InxMaterial::SetFloat(const std::string &name, float value)
{
    SetPropertyValue(name, MaterialPropertyType::Float, value);
}

void InxMaterial::SetVector2(const std::string &name, const glm::vec2 &value)
{
    SetPropertyValue(name, MaterialPropertyType::Float2, value);
}

void InxMaterial::SetVector3(const std::string &name, const glm::vec3 &value)
{
    SetPropertyValue(name, MaterialPropertyType::Float3, value);
}

void InxMaterial::SetVector4(const std::string &name, const glm::vec4 &value)
{
    SetPropertyValue(name, MaterialPropertyType::Float4, value);
}

void InxMaterial::SetColor(const std::string &name, const glm::vec4 &color)
{
    SetPropertyValue(name, MaterialPropertyType::Color, color);
}

void InxMaterial::SetParameter(const std::string &name, MaterialPropertyValue value)
{
    const auto *property = GetProperty(name);
    if (!property)
        throw std::out_of_range("material has no property '" + name + "'");
    if (!MaterialPropertyValueMatchesType(property->type, value))
        throw std::invalid_argument("material property '" + name + "' has a different declared type");
    SetPropertyValue(name, property->type, std::move(value));
}

void InxMaterial::SetInt(const std::string &name, int value)
{
    SetPropertyValue(name, MaterialPropertyType::Int, value);
}

void InxMaterial::SetBool(const std::string &name, bool value)
{
    SetPropertyValue(name, MaterialPropertyType::Bool, value);
}

void InxMaterial::SetUInt(const std::string &name, uint32_t value)
{
    SetPropertyValue(name, MaterialPropertyType::UInt, value);
}

void InxMaterial::SetMatrix(const std::string &name, const glm::mat4 &matrix)
{
    SetPropertyValue(name, MaterialPropertyType::Mat4, matrix);
}

void InxMaterial::SetMatrix(const std::string &name, const glm::mat3 &matrix)
{
    SetPropertyValue(name, MaterialPropertyType::Mat3, matrix);
}

std::string InxMaterial::RequireTextureGuid(const std::string &textureGuid, bool allowRenderTexture)
{
    if (textureGuid.empty())
        return {};
    if (IsBuiltinTextureToken(textureGuid))
        return textureGuid;
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    if (database == nullptr)
        throw std::logic_error("texture GUID validation requires an initialized AssetDatabase");
    const auto metadata = database->GetMetaByGuid(textureGuid);
    if (!metadata)
        throw std::invalid_argument("texture GUID does not exist: " + textureGuid);
    if (metadata->GetResourceType() != ResourceType::Texture &&
        !(allowRenderTexture && metadata->GetResourceType() == ResourceType::RenderTexture))
        throw std::invalid_argument("asset GUID is not a Texture or RenderTexture: " + textureGuid);
    return textureGuid;
}

void InxMaterial::SetRenderTexture(const std::string &name, std::shared_ptr<rhi::RenderTexture> texture)
{
    if (!texture)
        throw std::invalid_argument("Material RenderTexture binding requires a resource");
    const auto property = m_properties.find(name);
    if (property != m_properties.end() && property->second.type != MaterialPropertyType::Texture2D)
        throw std::invalid_argument("Material property is not a texture: " + name);
    if (GetRenderTexture(name) == texture && HasRuntimeTextureOverride(name))
        return;
    // Introduce the shader property if necessary, never a fake asset GUID.
    if (property == m_properties.end()) {
        m_properties.emplace(name, MaterialProperty{name, MaterialPropertyType::Texture2D, std::string{}});
        if (m_rendererMaterialOverrides)
            m_rendererMaterialOverrides->properties.insert(name);
    }
    m_renderTextures[name] = std::move(texture);
    m_runtimeTextureOverrides.insert(name);
    m_textureAssetsPending = true;
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
}

std::shared_ptr<rhi::RenderTexture> InxMaterial::GetRenderTexture(const std::string &name) const
{
    const auto found = m_renderTextures.find(name);
    return found == m_renderTextures.end() ? nullptr : found->second;
}

void InxMaterial::SetBuffer(const std::string &name, std::shared_ptr<rhi::ComputeBuffer> buffer)
{
    if (name.empty())
        throw std::invalid_argument("material buffer name cannot be empty");
    if (!buffer) {
        if (m_buffers.erase(name) != 0) {
            m_propertiesDirty = true;
            ++m_resourceVersion;
            AdvanceAuthorVersion();
        }
        return;
    }
    ValidateMaterialBufferBinding(*this, name, *buffer);
    m_buffers[name] = std::move(buffer);
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
}

std::shared_ptr<rhi::ComputeBuffer> InxMaterial::GetBuffer(const std::string &name) const
{
    const auto found = m_buffers.find(name);
    return found == m_buffers.end() ? nullptr : found->second;
}

void InxMaterial::PublishTextureAssets(std::unordered_map<std::string, std::shared_ptr<rhi::RenderTexture>> textures)
{
    for (const auto &name : m_runtimeTextureOverrides)
        textures[name] = m_renderTextures.at(name);
    const bool changed = (textures != m_renderTextures);
    if (changed) {
        m_renderTextures = std::move(textures);
        MarkPropertiesDirty();
        ++m_version;
        ++m_derivedVersion;
        ++m_resourceVersion;
    }
    m_textureAssetsPending = false;
    if (changed)
        NotifyPresentationContentChanged();
}

std::unordered_set<std::string> InxMaterial::ResolveRenderTextureAssets(
    const std::function<std::shared_ptr<rhi::RenderTexture>(const std::string &)> &load)
{
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    std::unordered_map<std::string, std::shared_ptr<rhi::RenderTexture>> textures;
    std::unordered_set<std::string> dependencies;
    for (const auto &[name, property] : GetAllProperties()) {
        if (property.type != MaterialPropertyType::Texture2D || HasRuntimeTextureOverride(name))
            continue;
        const auto &guid = std::get<std::string>(property.value);
        if (guid.empty() || IsBuiltinTextureToken(guid))
            continue;
        dependencies.insert(guid);
        const auto metadata = database ? database->GetMetaByGuid(guid) : nullptr;
        if (metadata && metadata->GetResourceType() == ResourceType::RenderTexture)
            textures.emplace(name, load(guid));
    }
    PublishTextureAssets(std::move(textures));
    return dependencies;
}

void InxMaterial::InvalidateTextureAssets(const std::string &guid, bool deleted)
{
    if (m_isRenderPublication)
        return;
    ++m_textureAssetRevision;
    // Modified assets publish into their existing graphics owner. Keep that
    // lease until resolution publishes the complete new binding set.
    if (deleted) {
        for (const auto &[name, property] : m_properties) {
            if (property.type == MaterialPropertyType::Texture2D && std::get<std::string>(property.value) == guid &&
                !HasRuntimeTextureOverride(name))
                m_renderTextures.erase(name);
        }
    }
    m_textureAssetsPending = true;
    MarkPropertiesDirty();
    ++m_version;
    ++m_derivedVersion;
    ++m_resourceVersion;
}

void InxMaterial::SetTextureGuid(const std::string &name, const std::string &textureGuid)
{
    const std::string validatedGuid = RequireTextureGuid(textureGuid, true);
    if (m_rendererMaterialOverrides)
        m_rendererMaterialOverrides->properties.insert(name);
    const auto previous = m_properties.find(name);
    if (previous != m_properties.end() && previous->second.type == MaterialPropertyType::Texture2D &&
        std::get<std::string>(previous->second.value) == validatedGuid && !HasRuntimeTextureOverride(name))
        return;
    const bool hadRuntimeTexture = m_renderTextures.erase(name) != 0;
    m_runtimeTextureOverrides.erase(name);
    m_textureAssetsPending = true;

    auto it = m_properties.find(name);
    bool hdr = false;
    std::optional<std::array<double, 2>> range;
    if (it != m_properties.end() && it->second.type == MaterialPropertyType::Texture2D) {
        hdr = it->second.hdr;
        range = it->second.range;
        const auto *existing = std::get_if<std::string>(&it->second.value);
        if (existing) {
            if (*existing == validatedGuid && !hadRuntimeTexture)
                return;
        }
    }

    const std::string textureDefault = it != m_properties.end() ? it->second.textureDefault : std::string{};
    m_properties[name] =
        MaterialProperty{name, MaterialPropertyType::Texture2D, validatedGuid, hdr, range, textureDefault};
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();

    PublishDependencies();
}

void InxMaterial::ClearTexture(const std::string &name)
{
    m_runtimeTextureOverrides.erase(name);
    m_textureAssetsPending = true;
    if (m_renderTextures.erase(name)) {
        m_propertiesDirty = true;
        ++m_resourceVersion;
        AdvanceAuthorVersion();
    }
    auto it = m_properties.find(name);
    if (it != m_properties.end() && it->second.type == MaterialPropertyType::Texture2D) {
        if (m_rendererMaterialOverrides)
            m_rendererMaterialOverrides->properties.insert(name);
        const auto *oldGuid = std::get_if<std::string>(&it->second.value);
        // Early-out: already cleared.
        if (oldGuid && oldGuid->empty())
            return;
        it->second.value = std::string{};
        m_propertiesDirty = true;
        ++m_resourceVersion;
        AdvanceAuthorVersion();
        PublishDependencies();
    }
}

bool InxMaterial::RemoveProperty(const std::string &name)
{
    m_renderTextures.erase(name);
    m_runtimeTextureOverrides.erase(name);
    m_textureSamplers.erase(name);
    m_textureAssetsPending = true;
    auto it = m_properties.find(name);
    if (it == m_properties.end())
        return false;

    if (m_rendererMaterialOverrides) {
        m_rendererMaterialOverrides->properties.insert(name);
        m_rendererMaterialOverrides->samplers.insert(name);
    }
    InvalidateShaderSelection();
    m_properties.erase(it);
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
    PublishDependencies();
    return true;
}

bool InxMaterial::HasProperty(const std::string &name) const
{
    return m_properties.find(name) != m_properties.end();
}

const MaterialProperty *InxMaterial::GetProperty(const std::string &name) const
{
    auto it = m_properties.find(name);
    if (it != m_properties.end()) {
        return &it->second;
    }
    return nullptr;
}

std::string_view InxMaterial::GetTextureDefault(const std::string &name) const
{
    const auto *property = GetProperty(name);
    if (property && property->type == MaterialPropertyType::Texture2D) {
        const auto *value = std::get_if<std::string>(&property->value);
        if (value && IsBuiltinTextureToken(*value))
            return *value;
        if (!property->textureDefault.empty())
            return property->textureDefault;
    }
    // A raw sampler without a ShaderInfo property has the neutral white default.
    return "white";
}

bool InxMaterial::SynchronizeShaderPropertyDefaults(const ShaderProgramArtifact &artifact)
{
    if (m_isRenderPublication)
        return false;
    if (m_selectedShaderArtifact && m_selectedShaderArtifact->key != artifact.key)
        InvalidateShaderSelection();
    bool changed = false;
    std::vector<std::string> propertyOrder;
    propertyOrder.reserve(artifact.properties.size());

    for (const auto &binding : artifact.properties) {
        const auto expectedType = ShaderMaterialPropertyType(binding);
        if (!expectedType || binding.name.empty())
            continue;

        propertyOrder.push_back(binding.name);
        auto existing = m_properties.find(binding.name);
        if (existing == m_properties.end() || !MaterialValueMatchesType(existing->second, *expectedType)) {
            m_properties[binding.name] = MaterialProperty{
                binding.name,  *expectedType,          ParseShaderPropertyDefault(binding, *expectedType), binding.hdr,
                binding.range, binding.textureDefault, *expectedType != MaterialPropertyType::Texture2D};
            changed = true;
            continue;
        }

        if (existing->second.inheritsShaderDefault) {
            auto value = ParseShaderPropertyDefault(binding, *expectedType);
            if (existing->second.value != value) {
                existing->second.value = std::move(value);
                changed = true;
            }
        }

        // Color is a Float4 with editor semantics, not a different value
        // shape. Adopt the shader's semantic type without erasing the tint.
        if (existing->second.type != *expectedType) {
            existing->second.type = *expectedType;
            changed = true;
        }

        if (existing->second.hdr != binding.hdr) {
            existing->second.hdr = binding.hdr;
            changed = true;
        }
        if (existing->second.range != binding.range) {
            existing->second.range = binding.range;
            changed = true;
        }
        if (existing->second.textureDefault != binding.textureDefault) {
            existing->second.textureDefault = binding.textureDefault;
            changed = true;
        }
    }

    for (auto property = m_properties.begin(); property != m_properties.end();) {
        if (property->second.inheritsShaderDefault &&
            std::find(propertyOrder.begin(), propertyOrder.end(), property->first) == propertyOrder.end()) {
            property = m_properties.erase(property);
            changed = true;
        } else {
            ++property;
        }
    }

    if (m_shaderPropertyOrder != propertyOrder) {
        m_shaderPropertyOrder = std::move(propertyOrder);
        changed = true;
    }
    if (changed) {
        m_propertiesDirty = true;
        ++m_version;
        ++m_derivedVersion;
        ++m_resourceVersion;
    }
    return changed;
}

size_t InxMaterial::GetPipelineHash() const
{
    size_t hash = 0;
    auto hashCombine = [&hash](size_t value) { hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2); };

    // Path hints are recovery metadata and do not create distinct pipelines.
    const auto hashShader = [](const ShaderAssetReference &shader) {
        return std::hash<std::string>{}(shader.guid.empty() ? shader.shaderId : shader.guid);
    };
    hashCombine(hashShader(m_vertexShader));
    hashCombine(hashShader(m_fragmentShader));

    // Hash render state
    hashCombine(m_renderState.Hash());

    return hash;
}

void InxMaterial::ApplyShaderRenderMeta(const std::string &cullMode, const std::string &depthWrite,
                                        const std::string &depthTest, const std::string &blend, int queue,
                                        const std::string &passTag, const std::string &stencil,
                                        const std::string &alphaClip)
{
    if (m_isRenderPublication)
        return;
    float threshold = 0.0f;
    const bool alphaEnabled = !alphaClip.empty() && alphaClip != "off" && !HasOverride(RenderStateOverride::AlphaClip);
    if (alphaEnabled) {
        const auto parsed = std::from_chars(alphaClip.data(), alphaClip.data() + alphaClip.size(), threshold);
        if (parsed.ec != std::errc{} || parsed.ptr != alphaClip.data() + alphaClip.size() || !std::isfinite(threshold))
            throw std::invalid_argument("Shader alpha clip threshold must be a finite number: " + alphaClip);
    }
    RenderState stencilState = m_renderState;
    const bool hasStencil = ApplyStencilMeta(stencilState, stencil);
    const uint64_t previousVersion = m_version;
    const RenderState previousState = m_renderState;
    const std::string previousPassTag = m_passTag;
    bool changed = false;

    // Shader metadata describes the complete default state, not a patch over
    // the previously selected shader. Restore omitted fields before applying
    // annotations so switching away from a transparent/particle shader cannot
    // leak its culling, depth, blend, queue, stencil, or pass-tag state into a
    // regular mesh shader. Explicit per-material overrides remain authoritative.
    if (!m_builtin) {
        const RenderState defaults;
        const auto assign = [&changed](auto &target, const auto &value) {
            if (target != value) {
                target = value;
                changed = true;
            }
        };

        if (!HasOverride(RenderStateOverride::CullMode))
            assign(m_renderState.cullMode, defaults.cullMode);
        if (!HasOverride(RenderStateOverride::DepthWrite))
            assign(m_renderState.depthWriteEnable, defaults.depthWriteEnable);
        if (!HasOverride(RenderStateOverride::DepthTest))
            assign(m_renderState.depthTestEnable, defaults.depthTestEnable);
        if (!HasOverride(RenderStateOverride::DepthCompareOp))
            assign(m_renderState.depthCompareOp, defaults.depthCompareOp);
        if (!HasOverride(RenderStateOverride::BlendEnable))
            assign(m_renderState.blendEnable, defaults.blendEnable);
        if (!HasOverride(RenderStateOverride::BlendMode)) {
            assign(m_renderState.srcColorBlendFactor, defaults.srcColorBlendFactor);
            assign(m_renderState.dstColorBlendFactor, defaults.dstColorBlendFactor);
            assign(m_renderState.colorBlendOp, defaults.colorBlendOp);
            assign(m_renderState.srcAlphaBlendFactor, defaults.srcAlphaBlendFactor);
            assign(m_renderState.dstAlphaBlendFactor, defaults.dstAlphaBlendFactor);
            assign(m_renderState.alphaBlendOp, defaults.alphaBlendOp);
        }
        if (!HasOverride(RenderStateOverride::RenderQueue))
            assign(m_renderState.renderQueue, defaults.renderQueue);

        assign(m_renderState.stencilTestEnable, defaults.stencilTestEnable);
        if (m_renderState.stencilFront != defaults.stencilFront) {
            m_renderState.stencilFront = defaults.stencilFront;
            changed = true;
        }
        if (m_renderState.stencilBack != defaults.stencilBack) {
            m_renderState.stencilBack = defaults.stencilBack;
            changed = true;
        }
        if (m_passTag != passTag) {
            m_passTag = passTag;
            changed = true;
        }
    }

    // Cull: none / front / back. Skip when the material overrides CullMode.
    if (!cullMode.empty() && !HasOverride(RenderStateOverride::CullMode)) {
        MaterialCullMode newCull = m_renderState.cullMode;
        if (cullMode == "none" || cullMode == "off")
            newCull = MaterialCullMode::None;
        else if (cullMode == "front")
            newCull = MaterialCullMode::Front;
        else if (cullMode == "back")
            newCull = MaterialCullMode::Back;
        if (newCull != m_renderState.cullMode) {
            m_renderState.cullMode = newCull;
            changed = true;
        }
    }

    // DepthWrite: on / off. Skip when the material overrides DepthWrite.
    if (!depthWrite.empty() && !HasOverride(RenderStateOverride::DepthWrite)) {
        bool newDW = m_renderState.depthWriteEnable;
        if (depthWrite == "on" || depthWrite == "true")
            newDW = true;
        else if (depthWrite == "off" || depthWrite == "false")
            newDW = false;
        if (newDW != m_renderState.depthWriteEnable) {
            m_renderState.depthWriteEnable = newDW;
            changed = true;
        }
    }

    // DepthTest: on / off / less / less_equal / always / never.
    // Skip if user has overridden DepthTest or DepthCompareOp
    changed |= ApplyDepthTestMeta(m_renderState, depthTest, !HasOverride(RenderStateOverride::DepthTest),
                                  !HasOverride(RenderStateOverride::DepthCompareOp));

    // Blend: off / alpha / additive. Skip when the material overrides blending.
    changed |= ApplyBlendMeta(m_renderState, blend, !HasOverride(RenderStateOverride::BlendEnable),
                              !HasOverride(RenderStateOverride::BlendMode));

    // Queue: integer render queue, skipped when overridden or built in.
    if (!m_builtin && !HasOverride(RenderStateOverride::RenderQueue) && queue >= 0 &&
        queue != m_renderState.renderQueue) {
        m_renderState.renderQueue = queue;
        changed = true;
    }

    // Stencil: compare_op, ref, pass_op, fail_op, depth_fail_op.
    if (hasStencil) {
        m_renderState.stencilTestEnable = stencilState.stencilTestEnable;
        m_renderState.stencilFront = stencilState.stencilFront;
        m_renderState.stencilBack = stencilState.stencilBack;
        changed = true;
    }

    // AlphaClip threshold. Skip when the material overrides alpha clipping.
    if (alphaEnabled) {
        if (!m_renderState.alphaClipEnabled) {
            m_renderState.alphaClipEnabled = true;
            changed = true;
        }
        if (m_renderState.alphaClipThreshold != threshold) {
            m_renderState.alphaClipThreshold = threshold;
            changed = true;
        }
        SyncAlphaClipProperty();
    } else if ((alphaClip.empty() || alphaClip == "off") && !HasOverride(RenderStateOverride::AlphaClip)) {
        if (m_renderState.alphaClipEnabled) {
            m_renderState.alphaClipEnabled = false;
            changed = true;
            SyncAlphaClipProperty();
        }
    }

    // Default restoration is an intermediate calculation, not a publication.
    // Reapplying the same shader contract must leave pipelines and versions
    // stable, even when normalized defaults differ from RenderState{}.
    changed = !(previousState == m_renderState) || previousPassTag != m_passTag;
    if (changed) {
        InvalidateShaderSelection();
        m_pipelineDirty = true;
        ++m_version;
        ++m_resourceVersion;
        NotifyRoutingChanged();
    }
    m_derivedVersion += m_version - previousVersion;
}

void InxMaterial::SyncAlphaClipProperty()
{
    float value = m_renderState.alphaClipEnabled ? m_renderState.alphaClipThreshold : 0.0f;
    SetFloat("_alpha_clip_threshold", value);
}

nlohmann::json InxMaterial::SerializeDocument() const
{
    json j;
    j["name"] = m_name;
    j["builtin"] = m_builtin;

    // GUID is authoritative and shader_id identifies built-in programs.
    // Editor paths are resolved from GUIDs after loading and never persist.
    j["shaders"]["vertex"] = SerializeShaderReference(m_vertexShader);
    j["shaders"]["fragment"] = SerializeShaderReference(m_fragmentShader);

    // Render state
    json rs;
    rs["cullMode"] = static_cast<int>(m_renderState.cullMode);
    rs["frontFace"] = static_cast<int>(m_renderState.frontFace);
    rs["polygonMode"] = static_cast<int>(m_renderState.polygonMode);
    rs["lineWidth"] = m_renderState.lineWidth;
    rs["depthBiasEnable"] = m_renderState.depthBiasEnable;
    rs["depthBiasConstantFactor"] = m_renderState.depthBiasConstantFactor;
    rs["depthBiasSlopeFactor"] = m_renderState.depthBiasSlopeFactor;
    rs["depthBiasClamp"] = m_renderState.depthBiasClamp;
    rs["topology"] = static_cast<int>(m_renderState.topology);
    rs["depthTestEnable"] = m_renderState.depthTestEnable;
    rs["depthWriteEnable"] = m_renderState.depthWriteEnable;
    rs["depthCompareOp"] = static_cast<int>(m_renderState.depthCompareOp);
    rs["blendEnable"] = m_renderState.blendEnable;
    rs["srcColorBlendFactor"] = static_cast<int>(m_renderState.srcColorBlendFactor);
    rs["dstColorBlendFactor"] = static_cast<int>(m_renderState.dstColorBlendFactor);
    rs["colorBlendOp"] = static_cast<int>(m_renderState.colorBlendOp);
    rs["srcAlphaBlendFactor"] = static_cast<int>(m_renderState.srcAlphaBlendFactor);
    rs["dstAlphaBlendFactor"] = static_cast<int>(m_renderState.dstAlphaBlendFactor);
    rs["alphaBlendOp"] = static_cast<int>(m_renderState.alphaBlendOp);
    rs["alphaClipEnabled"] = m_renderState.alphaClipEnabled;
    rs["alphaClipThreshold"] = m_renderState.alphaClipThreshold;
    rs["renderQueue"] = m_renderState.renderQueue;
    rs["stencilTestEnable"] = m_renderState.stencilTestEnable;
    if (m_renderState.stencilTestEnable) {
        auto stencilOpToJson = [](const MaterialStencilOpState &op) {
            json s;
            s["failOp"] = static_cast<int>(op.failOp);
            s["passOp"] = static_cast<int>(op.passOp);
            s["depthFailOp"] = static_cast<int>(op.depthFailOp);
            s["compareOp"] = static_cast<int>(op.compareOp);
            s["compareMask"] = op.compareMask;
            s["writeMask"] = op.writeMask;
            s["reference"] = op.reference;
            return s;
        };
        rs["stencilFront"] = stencilOpToJson(m_renderState.stencilFront);
        rs["stencilBack"] = stencilOpToJson(m_renderState.stencilBack);
    }
    j["renderState"] = rs;

    // Pass tag for draw call filtering
    if (!m_passTag.empty()) {
        j["passTag"] = m_passTag;
    }

    // Render state override bitmask (which fields user has manually set)
    if (m_renderStateOverrides != 0) {
        j["renderStateOverrides"] = m_renderStateOverrides;
    }

    // Properties
    json props = json::object();
    for (const auto &[propName, prop] : m_properties) {
        // Preserve sparse authored documents so defaults continue to follow the shader.
        if (propName == "_alpha_clip_threshold" || prop.inheritsShaderDefault)
            continue;
        json propJson;
        propJson["type"] = static_cast<int>(prop.type);
        if (prop.hdr)
            propJson["hdr"] = true;
        if (prop.range) {
            if (prop.type == MaterialPropertyType::Int)
                propJson["range"] = {static_cast<int64_t>((*prop.range)[0]), static_cast<int64_t>((*prop.range)[1])};
            else
                propJson["range"] = {(*prop.range)[0], (*prop.range)[1]};
        }

        switch (prop.type) {
        case MaterialPropertyType::Float:
            propJson["value"] = std::get<float>(prop.value);
            break;
        case MaterialPropertyType::Float2: {
            auto v = std::get<glm::vec2>(prop.value);
            propJson["value"] = {v.x, v.y};
            break;
        }
        case MaterialPropertyType::Float3: {
            auto v = std::get<glm::vec3>(prop.value);
            propJson["value"] = {v.x, v.y, v.z};
            break;
        }
        case MaterialPropertyType::Float4:
        case MaterialPropertyType::Color: {
            auto v = std::get<glm::vec4>(prop.value);
            propJson["value"] = {v.x, v.y, v.z, v.w};
            break;
        }
        case MaterialPropertyType::Int:
            propJson["value"] = std::get<int>(prop.value);
            break;
        case MaterialPropertyType::Bool:
            propJson["value"] = std::get<bool>(prop.value);
            break;
        case MaterialPropertyType::UInt:
            propJson["value"] = std::get<uint32_t>(prop.value);
            break;
        case MaterialPropertyType::Mat3: {
            const auto &matrix = std::get<glm::mat3>(prop.value);
            propJson["value"] = json::array();
            for (glm::length_t column = 0; column < 3; ++column)
                for (glm::length_t row = 0; row < 3; ++row)
                    propJson["value"].push_back(matrix[column][row]);
            break;
        }
        case MaterialPropertyType::Mat4: {
            auto m = std::get<glm::mat4>(prop.value);
            json matArr = json::array();
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 4; k++) {
                    matArr.push_back(m[i][k]);
                }
            }
            propJson["value"] = matArr;
            break;
        }
        case MaterialPropertyType::Texture2D:
            propJson["guid"] = std::get<std::string>(prop.value);
            break;
        case MaterialPropertyType::FloatArray:
            propJson["value"] = std::get<std::vector<float>>(prop.value);
            break;
        case MaterialPropertyType::Float4Array: {
            propJson["value"] = json::array();
            for (const auto &value : std::get<std::vector<glm::vec4>>(prop.value))
                propJson["value"].push_back({value.x, value.y, value.z, value.w});
            break;
        }
        }
        props[propName] = propJson;
    }
    j["properties"] = props;

    if (!m_textureSamplers.empty()) {
        auto samplers = json::object();
        for (const auto &[name, sampler] : m_textureSamplers) {
            samplers[name] = {
                {"minFilter", static_cast<uint32_t>(sampler.minFilter)},
                {"magFilter", static_cast<uint32_t>(sampler.magFilter)},
                {"mipFilter", static_cast<uint32_t>(sampler.mipFilter)},
                {"addressU", static_cast<uint32_t>(sampler.addressU)},
                {"addressV", static_cast<uint32_t>(sampler.addressV)},
                {"addressW", static_cast<uint32_t>(sampler.addressW)},
            };
        }
        j["textureSamplers"] = std::move(samplers);
    }

    // Derived shader defaults are absent from a sparse authored document.
    // Its order describes only the properties actually written with it.
    auto authoredOrder = json::array();
    for (const auto &name : m_shaderPropertyOrder)
        if (props.contains(name))
            authoredOrder.push_back(name);
    if (!authoredOrder.empty())
        j["_shader_property_order"] = std::move(authoredOrder);

    return j;
}

nlohmann::json InxMaterial::SerializeAuthoringDocument() const
{
    if (m_previewOverlays.empty())
        return SerializeDocument();
    InxMaterial baseSnapshot;
    const auto &base = m_previewOverlays.front();
    baseSnapshot.m_name = base.name;
    baseSnapshot.m_builtin = m_builtin;
    baseSnapshot.m_vertexShader = base.vertexShader;
    baseSnapshot.m_fragmentShader = base.fragmentShader;
    baseSnapshot.m_passTag = base.passTag;
    baseSnapshot.m_renderState = base.renderState;
    baseSnapshot.m_renderStateOverrides = base.renderStateOverrides;
    baseSnapshot.m_properties = base.properties;
    baseSnapshot.m_textureSamplers = base.textureSamplers;
    baseSnapshot.m_shaderPropertyOrder = base.shaderPropertyOrder;
    return baseSnapshot.SerializeDocument();
}

void InxMaterial::BeginPreviewOverlay()
{
    if (m_isRenderPublication)
        return;
    PreviewOverlayFrame frame;
    frame.name = m_name;
    frame.vertexShader = m_vertexShader;
    frame.fragmentShader = m_fragmentShader;
    frame.passTag = m_passTag;
    frame.renderState = m_renderState;
    frame.renderStateOverrides = m_renderStateOverrides;
    frame.properties = m_properties;
    frame.textureSamplers = m_textureSamplers;
    frame.shaderPropertyOrder = m_shaderPropertyOrder;
    frame.version = m_version;
    frame.derivedVersion = m_derivedVersion;
    frame.resourceVersion = m_resourceVersion;
    m_previewOverlays.push_back(std::move(frame));
}

void InxMaterial::EndPreviewOverlay(bool commit)
{
    if (m_previewOverlays.empty())
        return;
    PreviewOverlayFrame frame = std::move(m_previewOverlays.back());
    m_previewOverlays.pop_back();
    if (commit)
        return;

    const bool shaderSwitched = !ReferencesSameShader(m_vertexShader, frame.vertexShader) ||
                                !ReferencesSameShader(m_fragmentShader, frame.fragmentShader);
    if (shaderSwitched)
        InvalidateShaderSelection();
    m_name = std::move(frame.name);
    m_vertexShader = std::move(frame.vertexShader);
    m_fragmentShader = std::move(frame.fragmentShader);
    m_passTag = std::move(frame.passTag);
    m_renderState = frame.renderState;
    m_renderStateOverrides = frame.renderStateOverrides;
    m_properties = std::move(frame.properties);
    m_textureSamplers = std::move(frame.textureSamplers);
    m_shaderPropertyOrder = std::move(frame.shaderPropertyOrder);
    m_textureAssetsPending = true;
    for (auto it = m_renderTextures.begin(); it != m_renderTextures.end();) {
        const auto property = m_properties.find(it->first);
        if (!HasRuntimeTextureOverride(it->first) || property == m_properties.end() ||
            property->second.type != MaterialPropertyType::Texture2D) {
            m_runtimeTextureOverrides.erase(it->first);
            it = m_renderTextures.erase(it);
        } else {
            ++it;
        }
    }
    m_pipelineDirty = true;
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
    NotifyRoutingChanged();
    TrackRuntimeShaderReferences();
    PublishDependencies();
}

void InxMaterial::ClearPreviewOverlays(bool commit)
{
    while (!m_previewOverlays.empty())
        EndPreviewOverlay(commit);
}

std::string InxMaterial::Serialize() const
{
    return SerializeDocument().dump(2);
}

bool InxMaterial::SaveToFile() const
{
    if (IsCookedAssetDocument(m_filePath))
        return false;
    if (m_isDeleted) {
        INXLOG_WARN("InxMaterial::SaveToFile: material '", m_name, "' is deleted, refusing to write");
        return false;
    }
    if (m_filePath.empty()) {
        INXLOG_WARN("InxMaterial::SaveToFile: No file path set for material '", m_name, "'");
        return false;
    }
    try {
        const std::string jsonStr = SerializeAuthoringDocument().dump(2) + '\n';
        DocumentStore::Instance().WriteAndWait(m_filePath, jsonStr);
        INXLOG_DEBUG("InxMaterial::SaveToFile: Saved material '", m_name, "' to '", m_filePath, "'");
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("InxMaterial::SaveToFile: Exception - ", e.what());
        return false;
    }
}

bool InxMaterial::SaveToFile(const std::string &path)
{
    if (IsCookedAssetDocument(path))
        return false;
    if (m_isDeleted) {
        INXLOG_WARN("InxMaterial::SaveToFile: material '", m_name, "' is deleted, refusing to write");
        return false;
    }
    try {
        const std::string jsonStr = SerializeAuthoringDocument().dump(2) + '\n';
        DocumentStore::Instance().WriteAndWait(path, jsonStr);

        // Update stored file path
        const_cast<InxMaterial *>(this)->m_filePath = path;

        INXLOG_DEBUG("InxMaterial::SaveToFile: Saved material '", m_name, "' to '", path, "'");
        return true;
    } catch (const std::exception &e) {
        INXLOG_ERROR("InxMaterial::SaveToFile: Exception - ", e.what());
        return false;
    }
}

bool InxMaterial::Deserialize(const std::string &jsonStr)
{
    try {
        return DeserializeDocument(json::parse(jsonStr));
    } catch (const std::exception &e) {
        INXLOG_ERROR("Failed to parse material document: ", e.what());
        return false;
    }
}

ShaderAssetReference InxMaterial::ResolveShaderReference(ShaderAssetReference reference, const char *stage)
{
    if (!reference.guid.empty() || !reference.pathHint.empty())
        return reference;
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    if (auto *database = AssetRegistry::Instance().GetAssetDatabase()) {
        const auto path = database->FindShaderPathById(reference.shaderId, stage);
        if (asset_formats::FindShaderSourceKind(path))
            reference = {database->GetGuidFromCatalogPath(path), reference.shaderId, path};
    }
#endif
    return reference;
}

void InxMaterial::SetShader(const std::string &name)
{
    auto fragment = ResolveShaderReference({"", name, ""}, "fragment");
    ShaderAssetReference vertex{"", fragment.guid.empty() ? name : infernux::kStandardVertexShaderId, ""};
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    if (!fragment.guid.empty()) {
        const auto metadata = AssetRegistry::Instance().GetAssetDatabase()->GetMetaByGuid(fragment.guid);
        if (metadata->GetDataAs<std::string>("shader_domain") != "mesh")
            vertex = {};
    }
#endif
    if (m_vertexShader == vertex && m_fragmentShader == fragment)
        return;
    const bool switched =
        !ReferencesSameShader(m_vertexShader, vertex) || !ReferencesSameShader(m_fragmentShader, fragment);
    InvalidateShaderSelection();
    m_vertexShader = vertex;
    m_fragmentShader = std::move(fragment);
    TrackRuntimeShaderReferences();
    if (switched)
        ResetRenderStateAuthorship();
    m_pipelineDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
    NotifyRoutingChanged();
    PublishDependencies();
}

void InxMaterial::SetFragShader(const std::string &name)
{
    SetFragShaderReference({"", name, ""});
}

void InxMaterial::ReportShaderProgramError(const std::string &message)
{
    if (!m_shaderProgramDiagnostic)
        m_shaderProgramDiagnostic = std::make_shared<OwnedDiagnostic>(
            InxLog::GetInstance().CreateOwnedDiagnostic("material.shader-program", m_runtimeKey));
    const auto &source = m_fragmentShader.pathHint.empty() ? m_filePath : m_fragmentShader.pathHint;
    m_shaderProgramDiagnostic->Set(LOG_ERROR, "Material '" + m_name + "': " + message, source);
}

void InxMaterial::PrepareShaderDefaults()
{
    if (m_isRenderPublication)
        return;
    auto &registry = AssetRegistry::Instance();
    const auto &fragment = GetFragShaderReference();
    if (!fragment.guid.empty() &&
        asset_formats::FindShaderSourceKind(registry.GetAssetDatabase()->GetPathFromGuid(fragment.guid))) {
        const auto shader = registry.LoadAsset<ShaderAsset>(fragment.guid, ResourceType::Shader);
        if (!shader)
            return;
        const auto vertex = m_vertexShader.guid.empty()
                                ? nullptr
                                : registry.LoadAsset<ShaderAsset>(m_vertexShader.guid, ResourceType::Shader);
        const auto prepared =
            ShaderLoader::PrepareMaterialProgram(shader, vertex, GetShaderStages(), registry.GetAssetDatabase());
        if (prepared->program) {
            SynchronizeShaderPropertyDefaults(*prepared->program);
            const auto &meta = shader->renderMeta;
            ApplyShaderRenderMeta(meta.cullMode, meta.depthWrite, meta.depthTest, meta.blend, meta.queue, meta.passTag,
                                  meta.stencil, meta.alphaClip);
        }
    }
}

void InxMaterial::TrackRuntimeShaderReferences()
{
#if !defined(INFERNUX_RUNTIME_MINIMAL_HOST)
    // Asset materials are already owned by the asset registry. This weak
    // enrollment covers runtime instances without extending their lifetime.
    if (m_guid.empty() && (!m_vertexShader.guid.empty() || !m_fragmentShader.guid.empty())) {
        auto &registry = AssetRegistry::Instance();
        // Parsing/cloning a document outside an engine has no runtime owner.
        if (registry.IsInitialized()) {
            if (auto material = weak_from_this().lock())
                registry.RegisterRuntimeMaterial(material);
        }
    }
#endif
}

bool InxMaterial::DeserializeDocument(const nlohmann::json &document)
{
    InxMaterial staged(*this);
    try {
        staged.ApplyDocument(document);
    } catch (const std::exception &error) {
        INXLOG_ERROR_INTERNAL("Invalid material document: ", error.what());
        return false;
    }
    if (m_rendererMaterialOverrides) {
        auto &overrides = *m_rendererMaterialOverrides;
        for (const auto &[name, property] : m_properties) {
            const auto *next = staged.GetProperty(name);
            if (next ? property.inheritsShaderDefault || next->type != property.type || next->value != property.value
                     : !property.inheritsShaderDefault)
                overrides.properties.insert(name);
        }
        for (const auto &entry : staged.m_properties) {
            if (!HasProperty(entry.first))
                overrides.properties.insert(entry.first);
        }
        for (const auto &[name, sampler] : m_textureSamplers) {
            const auto *next = staged.GetTextureSampler(name);
            if (!next || !(*next == sampler))
                overrides.samplers.insert(name);
        }
        for (const auto &entry : staged.m_textureSamplers) {
            if (!GetTextureSampler(entry.first))
                overrides.samplers.insert(entry.first);
        }
    }
    PublishDocument(std::move(staged));
    return true;
}

void InxMaterial::PublishDocument(InxMaterial &&staged, bool keepRuntimeBuffers)
{
    const auto expired = std::remove_if(m_rendererMaterialInstances.begin(), m_rendererMaterialInstances.end(),
                                        [&](const std::weak_ptr<InxMaterial> &entry) {
                                            auto instance = entry.lock();
                                            if (!instance)
                                                return true;
                                            instance->RebaseRendererInstance(*this, staged);
                                            return false;
                                        });
    m_rendererMaterialInstances.erase(expired, m_rendererMaterialInstances.end());
    if (!keepRuntimeBuffers || !ReferencesSameShader(m_vertexShader, staged.m_vertexShader) ||
        !ReferencesSameShader(m_fragmentShader, staged.m_fragmentShader))
        m_buffers.clear();
    InvalidateShaderSelection();
    m_name = std::move(staged.m_name);
    m_builtin = staged.m_builtin;
    m_vertexShader = std::move(staged.m_vertexShader);
    m_fragmentShader = std::move(staged.m_fragmentShader);
    m_passTag = std::move(staged.m_passTag);
    m_renderState = staged.m_renderState;
    m_renderStateOverrides = staged.m_renderStateOverrides;
    m_properties = std::move(staged.m_properties);
    m_textureSamplers = std::move(staged.m_textureSamplers);
    m_shaderPropertyOrder = std::move(staged.m_shaderPropertyOrder);
    // Resolve authored texture GUIDs again after publication. Explicit runtime
    // overrides survive only while their slot remains a texture property.
    m_textureAssetsPending = true;
    for (auto it = m_renderTextures.begin(); it != m_renderTextures.end();) {
        const auto property = m_properties.find(it->first);
        if (!HasRuntimeTextureOverride(it->first) || property == m_properties.end() ||
            property->second.type != MaterialPropertyType::Texture2D) {
            m_runtimeTextureOverrides.erase(it->first);
            it = m_renderTextures.erase(it);
        } else
            ++it;
    }
    m_pipelineDirty = true;
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
    NotifyRoutingChanged();
    TrackRuntimeShaderReferences();
    PublishDependencies();
}

void InxMaterial::ApplyDocument(const nlohmann::json &document)
{
    InvalidateShaderSelection();
    material_document_validation::ValidateMaterialDocument(document);
    const json &j = document;
    m_name = j["name"].get<std::string>();
    m_builtin = j["builtin"].get<bool>();

    const auto &shaders = j["shaders"];
    m_vertexShader = ResolveShaderReference(DeserializeShaderReference(shaders["vertex"]), "vertex");
    m_fragmentShader = ResolveShaderReference(DeserializeShaderReference(shaders["fragment"]), "fragment");

    const auto &rs = j["renderState"];
    m_renderState.cullMode = static_cast<MaterialCullMode>(rs["cullMode"].get<int>());
    m_renderState.frontFace = static_cast<MaterialFrontFace>(rs["frontFace"].get<int>());
    m_renderState.polygonMode = static_cast<MaterialPolygonMode>(rs["polygonMode"].get<int>());
    m_renderState.lineWidth = rs["lineWidth"].get<float>();
    m_renderState.depthBiasEnable = rs["depthBiasEnable"].get<bool>();
    m_renderState.depthBiasConstantFactor = rs["depthBiasConstantFactor"].get<float>();
    m_renderState.depthBiasSlopeFactor = rs["depthBiasSlopeFactor"].get<float>();
    m_renderState.depthBiasClamp = rs["depthBiasClamp"].get<float>();
    m_renderState.topology = static_cast<MaterialPrimitiveTopology>(rs["topology"].get<int>());
    m_renderState.depthTestEnable = rs["depthTestEnable"].get<bool>();
    m_renderState.depthWriteEnable = rs["depthWriteEnable"].get<bool>();
    m_renderState.depthCompareOp = static_cast<MaterialCompareOp>(rs["depthCompareOp"].get<int>());
    m_renderState.blendEnable = rs["blendEnable"].get<bool>();
    m_renderState.srcColorBlendFactor = static_cast<MaterialBlendFactor>(rs["srcColorBlendFactor"].get<int>());
    m_renderState.dstColorBlendFactor = static_cast<MaterialBlendFactor>(rs["dstColorBlendFactor"].get<int>());
    m_renderState.colorBlendOp = static_cast<MaterialBlendOp>(rs["colorBlendOp"].get<int>());
    m_renderState.srcAlphaBlendFactor = static_cast<MaterialBlendFactor>(rs["srcAlphaBlendFactor"].get<int>());
    m_renderState.dstAlphaBlendFactor = static_cast<MaterialBlendFactor>(rs["dstAlphaBlendFactor"].get<int>());
    m_renderState.alphaBlendOp = static_cast<MaterialBlendOp>(rs["alphaBlendOp"].get<int>());
    m_renderState.alphaClipEnabled = rs["alphaClipEnabled"].get<bool>();
    m_renderState.alphaClipThreshold = rs["alphaClipThreshold"].get<float>();
    m_renderState.renderQueue = rs["renderQueue"].get<int32_t>();
    m_renderState.stencilTestEnable = rs["stencilTestEnable"].get<bool>();
    m_renderState.stencilFront = {};
    m_renderState.stencilBack = {};
    if (m_renderState.stencilTestEnable) {
        const auto jsonToStencilOp = [](const json &state) {
            MaterialStencilOpState result{};
            result.failOp = static_cast<MaterialStencilOp>(state["failOp"].get<int>());
            result.passOp = static_cast<MaterialStencilOp>(state["passOp"].get<int>());
            result.depthFailOp = static_cast<MaterialStencilOp>(state["depthFailOp"].get<int>());
            result.compareOp = static_cast<MaterialCompareOp>(state["compareOp"].get<int>());
            result.compareMask = state["compareMask"].get<uint32_t>();
            result.writeMask = state["writeMask"].get<uint32_t>();
            result.reference = state["reference"].get<uint32_t>();
            return result;
        };
        m_renderState.stencilFront = jsonToStencilOp(rs["stencilFront"]);
        m_renderState.stencilBack = jsonToStencilOp(rs["stencilBack"]);
    }

    m_passTag = j.value("passTag", std::string());
    m_renderStateOverrides = j.value("renderStateOverrides", uint32_t{0});
    m_shaderPropertyOrder = j.value("_shader_property_order", std::vector<std::string>{});

    m_properties.clear();
    for (const auto &[propName, propJson] : j["properties"].items()) {
        const int typeValue = propJson["type"].get<int>();
        MaterialProperty prop;
        prop.name = propName;
        prop.type = static_cast<MaterialPropertyType>(typeValue);
        prop.hdr = propJson.value("hdr", false);
        if (propJson.contains("range")) {
            const auto &range = propJson["range"];
            prop.range = std::array<double, 2>{range[0].get<double>(), range[1].get<double>()};
        }

        switch (prop.type) {
        case MaterialPropertyType::Float:
            prop.value = propJson["value"].get<float>();
            break;
        case MaterialPropertyType::Float2: {
            const auto &value = propJson["value"];
            prop.value = glm::vec2(value[0].get<float>(), value[1].get<float>());
            break;
        }
        case MaterialPropertyType::Float3: {
            const auto &value = propJson["value"];
            prop.value = glm::vec3(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
            break;
        }
        case MaterialPropertyType::Float4:
        case MaterialPropertyType::Color: {
            const auto &value = propJson["value"];
            prop.value =
                glm::vec4(value[0].get<float>(), value[1].get<float>(), value[2].get<float>(), value[3].get<float>());
            break;
        }
        case MaterialPropertyType::Int:
            prop.value = propJson["value"].get<int>();
            break;
        case MaterialPropertyType::Bool:
            prop.value = propJson["value"].get<bool>();
            break;
        case MaterialPropertyType::UInt:
            prop.value = propJson["value"].get<uint32_t>();
            break;
        case MaterialPropertyType::Mat3: {
            glm::mat3 matrix;
            const auto &value = propJson["value"];
            for (glm::length_t column = 0; column < 3; ++column)
                for (glm::length_t row = 0; row < 3; ++row)
                    matrix[column][row] = value[column * 3 + row].get<float>();
            prop.value = matrix;
            break;
        }
        case MaterialPropertyType::Mat4: {
            glm::mat4 m;
            const auto &value = propJson["value"];
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 4; k++) {
                    m[i][k] = value[i * 4 + k].get<float>();
                }
            }
            prop.value = m;
            break;
        }
        case MaterialPropertyType::Texture2D:
            // A durable material reference survives deletion of its target.
            // Keep the GUID so Undo/reimport can reconnect it and the
            // Inspector can present a recoverable Missing Texture field.
            // Interactive assignment remains strict in SetTextureGuid().
            prop.value = RestoreTextureGuidReference(propJson["guid"].get<std::string>());
            break;
        case MaterialPropertyType::FloatArray:
            prop.value = propJson["value"].get<std::vector<float>>();
            break;
        case MaterialPropertyType::Float4Array: {
            std::vector<glm::vec4> values;
            for (const auto &value : propJson["value"])
                values.emplace_back(value[0].get<float>(), value[1].get<float>(), value[2].get<float>(),
                                    value[3].get<float>());
            prop.value = std::move(values);
            break;
        }
        }
        m_properties[propName] = std::move(prop);
    }

    m_textureSamplers.clear();
    if (j.contains("textureSamplers")) {
        for (const auto &[name, value] : j["textureSamplers"].items()) {
            MaterialTextureSampler sampler;
            sampler.minFilter = static_cast<MaterialSamplerFilter>(value.at("minFilter").get<uint32_t>());
            sampler.magFilter = static_cast<MaterialSamplerFilter>(value.at("magFilter").get<uint32_t>());
            sampler.mipFilter = static_cast<MaterialSamplerFilter>(value.at("mipFilter").get<uint32_t>());
            sampler.addressU = static_cast<MaterialSamplerAddress>(value.at("addressU").get<uint32_t>());
            sampler.addressV = static_cast<MaterialSamplerAddress>(value.at("addressV").get<uint32_t>());
            sampler.addressW = static_cast<MaterialSamplerAddress>(value.at("addressW").get<uint32_t>());
            m_textureSamplers.emplace(name, sampler);
        }
    }

    SyncAlphaClipProperty();
}

std::shared_ptr<InxMaterial> InxMaterial::CreateDefaultLit()
{
    auto material = std::make_shared<InxMaterial>("DefaultLit");

    // Use the shared standard vertex shader with the lit fragment shader.
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/lit");

    // Default lit opaque render state
    RenderState state;
    state.cullMode = MaterialCullMode::Back;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = true;
    state.blendEnable = false;
    state.renderQueue = 2000; // Opaque queue
    material->SetRenderState(state);

    material->PrepareShaderDefaults();

    // Mark as built-in (shader cannot be changed by user)
    material->SetBuiltin(true);

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateDefaultUnlit()
{
    auto material = std::make_shared<InxMaterial>("DefaultUnlit");

    // Use the shared standard vertex shader with the unlit fragment shader.
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/unlit");

    // Default unlit opaque render state
    RenderState state;
    state.cullMode = MaterialCullMode::Back;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = true;
    state.blendEnable = false;
    state.renderQueue = 2000; // Opaque queue
    material->SetRenderState(state);

    material->PrepareShaderDefaults();

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateDefaultLineMaterial()
{
    auto material = std::make_shared<InxMaterial>("DefaultLineMaterial");
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/unlit");

    // A camera-facing ribbon is not a closed surface: both windings must be
    // visible. Line colour alpha is carried per vertex, so the default also
    // needs the conventional transparent blend state instead of DefaultLit's
    // opaque depth-writing state.
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = false;
    state.blendEnable = true;
    state.srcColorBlendFactor = MaterialBlendFactor::SourceAlpha;
    state.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    state.colorBlendOp = MaterialBlendOp::Add;
    state.srcAlphaBlendFactor = MaterialBlendFactor::One;
    state.dstAlphaBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    state.alphaBlendOp = MaterialBlendOp::Add;
    state.renderQueue = 3000;
    // SetRenderState claims authorship of every field, so the "Unlit" surface
    // shader's annotation defaults (Cull Back, Queue 2000) can never replace
    // this state. Back-face culling in particular would delete every section
    // of a trail that folds back on itself (reversed winding) and flicker the
    // live tip as its winding flips frame to frame.
    material->SetRenderState(state);
    material->PrepareShaderDefaults();
    material->SetBuiltin(true);
    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateParticleSpriteMaterial()
{
    auto material = std::make_shared<InxMaterial>("ParticleSpriteMaterial");
    material->SetVertShaderReference({});
    material->SetFragShader("infernux/particle/unlit");
    material->PrepareShaderDefaults();
    material->SetBuiltin(true);
    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateParticleSixWaySmokeMaterial()
{
    auto material = std::make_shared<InxMaterial>("ParticleSixWaySmokeMaterial");
    material->SetVertShaderReference({});
    material->SetFragShader("infernux/particle/six_way_smoke");
    material->PrepareShaderDefaults();
    material->SetBuiltin(true);
    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateGizmoMaterial()
{
    auto material = std::make_shared<InxMaterial>("GizmoMaterial");

    // Use gizmo shader (simple unlit with vertex color)
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/editor/gizmo");

    // Gizmo render state: no culling (double-sided), depth test, depth write
    RenderState state;
    state.cullMode = MaterialCullMode::None; // Double-sided for grid visibility
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = true;
    state.blendEnable = false;
    state.renderQueue = 20100; // Editor gizmo layer (20001-25000)
    material->SetRenderState(state);
    material->PrepareShaderDefaults();

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateGridMaterial()
{
    auto material = std::make_shared<InxMaterial>("GridMaterial");

    material->SetVertShader("infernux/editor/grid_vertex");
    material->SetFragShader("infernux/editor/grid");

    // Grid render state: double-sided, alpha-blended, depth test but no depth write
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = false; // Transparent — don't write depth
    state.depthCompareOp = MaterialCompareOp::LessOrEqual;
    // Keep only a tiny constant bias. Slope-scaled bias explodes at grazing
    // angles when the editor camera is close to the XZ plane, which produces
    // driver-dependent stair-step artifacts on older AMD GPUs.
    state.depthBiasEnable = false;
    state.depthBiasConstantFactor = 0.0f;
    state.depthBiasSlopeFactor = 0.0f;
    state.depthBiasClamp = 0.0f;
    state.blendEnable = true;
    state.srcColorBlendFactor = MaterialBlendFactor::SourceAlpha;
    state.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    state.colorBlendOp = MaterialBlendOp::Add;
    // Alpha channel: preserve destination alpha (1.0 from opaques/skybox) so
    // the scene texture stays fully opaque when displayed in ImGui viewport.
    state.srcAlphaBlendFactor = MaterialBlendFactor::Zero;
    state.dstAlphaBlendFactor = MaterialBlendFactor::One;
    state.alphaBlendOp = MaterialBlendOp::Add;
    state.renderQueue = 20001; // Editor gizmo layer (20001-25000), renders after all user passes
    material->SetRenderState(state);

    material->PrepareShaderDefaults();

    material->SetBuiltin(true);

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateEditorToolsMaterial()
{
    auto material = std::make_shared<InxMaterial>("EditorToolsMaterial");

    // Same gizmo shader: simple unlit with vertex color
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/editor/gizmo");

    // Editor tools render state: always on top (no depth test), double-sided
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = false;  // Render on top of everything
    state.depthWriteEnable = false; // Don't affect depth buffer
    state.blendEnable = false;
    state.renderQueue = 25001; // Editor tools layer (25001-30000)
    material->SetRenderState(state);
    material->PrepareShaderDefaults();

    material->SetBuiltin(true);

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateComponentGizmosMaterial()
{
    auto material = std::make_shared<InxMaterial>("ComponentGizmosMaterial");

    // Same gizmo shader: simple unlit with vertex color
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/editor/gizmo");

    // Component gizmos: depth-tested (occluded by scene geometry), double-sided, LINE topology
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.topology = MaterialPrimitiveTopology::LineList;
    state.depthTestEnable = true;
    state.depthWriteEnable = false; // Don't affect depth buffer
    state.blendEnable = false;
    state.renderQueue = 10000; // Component gizmos layer (10000-20000)
    material->SetRenderState(state);
    material->PrepareShaderDefaults();

    material->SetBuiltin(true);

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateComponentGizmoIconMaterial()
{
    return CreateTexturedComponentGizmoIconMaterial("ComponentGizmoIconMaterial", "white");
}

std::shared_ptr<InxMaterial> InxMaterial::CreateComponentGizmoCameraIconMaterial()
{
    return CreateTexturedComponentGizmoIconMaterial("ComponentGizmoCameraIconMaterial", "icons/gizmo_camera.png");
}

std::shared_ptr<InxMaterial> InxMaterial::CreateComponentGizmoLightIconMaterial()
{
    // Scene gizmos use their own neutral silhouette.  The component icon is
    // intentionally coloured for Inspector chrome and must never leak into
    // the world-space billboard material.
    return CreateTexturedComponentGizmoIconMaterial("ComponentGizmoLightIconMaterial", "icons/gizmo_light.png");
}

void InxMaterial::SetTextureSampler(const std::string &name, const MaterialTextureSampler &sampler)
{
    const auto property = m_properties.find(name);
    if (property == m_properties.end() || property->second.type != MaterialPropertyType::Texture2D)
        throw std::invalid_argument("texture sampler requires an existing Texture2D property: " + name);
    if (m_rendererMaterialOverrides)
        m_rendererMaterialOverrides->samplers.insert(name);
    if (!sampler.HasOverrides()) {
        ClearTextureSampler(name);
        return;
    }
    const auto current = m_textureSamplers.find(name);
    if (current != m_textureSamplers.end() && current->second == sampler)
        return;
    m_textureSamplers[name] = sampler;
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
}

const MaterialTextureSampler *InxMaterial::GetTextureSampler(const std::string &name) const noexcept
{
    const auto found = m_textureSamplers.find(name);
    return found == m_textureSamplers.end() ? nullptr : &found->second;
}

void InxMaterial::ClearTextureSampler(const std::string &name)
{
    if (m_rendererMaterialOverrides)
        m_rendererMaterialOverrides->samplers.insert(name);
    if (m_textureSamplers.erase(name) == 0)
        return;
    m_propertiesDirty = true;
    ++m_resourceVersion;
    AdvanceAuthorVersion();
}

void InxMaterial::SetFloatArray(const std::string &name, const std::vector<float> &values)
{
    SetPropertyValue(name, MaterialPropertyType::FloatArray, values);
}

void InxMaterial::SetVector4Array(const std::string &name, const std::vector<glm::vec4> &values)
{
    SetPropertyValue(name, MaterialPropertyType::Float4Array, values);
}

std::shared_ptr<InxMaterial> InxMaterial::CreateComponentGizmoParticleIconMaterial()
{
    return CreateTexturedComponentGizmoIconMaterial("ComponentGizmoParticleIconMaterial", "icons/gizmo_particle.png");
}

std::shared_ptr<InxMaterial> InxMaterial::CreateSkyboxProceduralMaterial()
{
    auto material = std::make_shared<InxMaterial>("SkyboxProcedural");

    material->SetVertShader("infernux/skybox/vertex");
    material->SetFragShader("infernux/skybox/procedural");

    // Skybox render state:
    // - Cull back faces (the outside of the cube). In the LH coordinate system,
    //   CW winding is front-facing. From inside the cube the camera sees indices
    //   wound CW → front faces. Back-face culling removes the outside faces.
    // - No depth write (skybox should always be behind everything)
    // - Logical depth test <= maps to reversed-Z >= at the pipeline boundary (sky z=0)
    // - renderQueue = EngineConfig::skyboxQueue (last; after opaque+transparent
    //   and outside the shadow-caster range so it never casts shadows)
    RenderState state;
    state.cullMode = MaterialCullMode::Back;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = false;
    state.depthCompareOp = MaterialCompareOp::LessOrEqual;
    state.blendEnable = false;
    state.renderQueue = EngineConfig::Get().skyboxQueue; // After all opaque/transparent, outside shadow caster range
    material->SetRenderState(state);

    material->PrepareShaderDefaults();

    material->SetBuiltin(true);

    return material;
}

std::shared_ptr<InxMaterial> InxMaterial::CreateErrorMaterial()
{
    auto material = std::make_shared<InxMaterial>("ErrorMaterial");

    // The normal surface program supplies the same checker in visible,
    // picking, depth, shadow and deferred passes.
    material->SetVertShader(infernux::kStandardVertexShaderId);
    material->SetFragShader("infernux/internal/error");

    // Double-sided so the error pattern is visible from all angles
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.frontFace = MaterialFrontFace::Clockwise;
    state.depthTestEnable = true;
    state.depthWriteEnable = true;
    state.blendEnable = false;
    state.renderQueue = 2000; // Opaque queue
    material->SetRenderState(state);

    material->PrepareShaderDefaults();
    material->SetBuiltin(true);

    return material;
}

// ============================================================================
// Clone — Unity-style Object.Instantiate for materials
// ============================================================================

std::shared_ptr<InxMaterial> InxMaterial::Clone() const
{
    static std::atomic<uint64_t> s_cloneCounter{0};
    auto clone = std::make_shared<InxMaterial>();

    // Deep copy identity (clear GUID & file path — runtime-only instance)
    // The constructor allocates an independent runtime identity for descriptor
    // sets / UBOs; display names and source paths do not define that identity.
    clone->m_name = m_name + " (Instance_" + std::to_string(s_cloneCounter.fetch_add(1)) + ")";
    // clone->m_guid intentionally left empty — no asset identity
    // clone->m_filePath intentionally left empty — not saved to disk
    clone->m_builtin = false; // Clones are never builtin

    // Deep copy shader identity
    clone->m_vertexShader = m_vertexShader;
    clone->m_fragmentShader = m_fragmentShader;
    clone->m_selectedShaderArtifact = m_selectedShaderArtifact;
    clone->m_passTag = m_passTag;

    // Deep copy render state & overrides
    clone->m_renderState = m_renderState;
    clone->m_renderStateOverrides = m_renderStateOverrides;

    // Deep copy all properties (floats, vecs, colors, texture GUIDs, etc.)
    // Texture references are GUIDs (strings) — shared by value, same as Unity.
    clone->m_properties = m_properties;
    clone->m_shaderPropertyOrder = m_shaderPropertyOrder;
    clone->m_textureSamplers = m_textureSamplers;
    clone->m_renderTextures = m_renderTextures;
    clone->m_buffers = m_buffers;
    clone->m_runtimeTextureOverrides = m_runtimeTextureOverrides;
    clone->m_textureAssetsPending = m_textureAssetsPending;
    clone->m_textureAssetRevision = m_textureAssetRevision;

    // The renderer recreates GPU resources on demand for the copy.
    // m_passPipelines[] are already default-initialized (VK_NULL_HANDLE).
    // m_uboBuffer etc. are already default-initialized (VK_NULL_HANDLE).
    clone->m_pipelineDirty = true;
    clone->m_propertiesDirty = true;
    clone->m_version = 0;
    clone->m_isDeleted = false;

    clone->TrackRuntimeShaderReferences();
    return clone;
}

std::shared_ptr<InxMaterial> InxMaterial::CaptureRenderPublication() const
{
    if (m_isRenderPublication)
        return std::const_pointer_cast<InxMaterial>(shared_from_this());
    if (m_rejectedRenderPublication)
        return m_rejectedRenderPublication;
    auto cached = m_cachedRenderPublication.lock();
    bool unchanged = cached && m_cachedRenderPublicationVersion == m_version &&
                     cached->m_selectedShaderArtifact == m_selectedShaderArtifact &&
                     cached->m_isDeleted == m_isDeleted && cached->m_buffers.size() == m_buffers.size() &&
                     cached->m_renderTextureGenerations.size() == m_renderTextures.size();
    for (const auto &[name, buffer] : m_buffers) {
        if (!unchanged)
            break;
        const auto found = cached->m_buffers.find(name);
        unchanged = found != cached->m_buffers.end() && bool(found->second) == bool(buffer) &&
                    (!buffer || found->second->GetAllocation() == buffer->GetAllocation());
    }
    for (const auto &[name, texture] : m_renderTextures) {
        if (!unchanged)
            break;
        const auto found = cached->m_renderTextureGenerations.find(name);
        unchanged = found != cached->m_renderTextureGenerations.end() &&
                    found->second == (texture ? texture->Acquire() : nullptr);
    }
    if (unchanged)
        return cached;

    // Do not use Clone(): runtime authoring clones enroll in asset-authoring
    // rebases. A render publication must never be re-enrolled as an author.
    auto next = std::make_shared<InxMaterial>();
    next->m_name = m_name;
    next->m_builtin = m_builtin;
    next->m_vertexShader = m_vertexShader;
    next->m_fragmentShader = m_fragmentShader;
    next->m_selectedShaderArtifact = m_selectedShaderArtifact;
    next->m_passTag = m_passTag;
    next->m_renderState = m_renderState;
    next->m_renderStateOverrides = kAllRenderStateOverrides;
    next->m_properties = m_properties;
    next->m_textureSamplers = m_textureSamplers;
    next->m_shaderPropertyOrder = m_shaderPropertyOrder;
    next->m_renderTextures = m_renderTextures;
    next->m_runtimeTextureOverrides = m_runtimeTextureOverrides;
    next->m_textureAssetsPending = false;
    next->m_textureAssetRevision = m_textureAssetRevision;
    next->m_resourceVersion = m_resourceVersion;
    next->m_isDeleted = m_isDeleted;
    next->m_isRenderPublication = true;
    // Existing ComputeBuffer reader protection gives World buffers actual
    // COW content retention. Render-owned graph buffers are intentionally
    // live endpoints: their producer executes on the renderer's clock.
    for (const auto &[name, buffer] : m_buffers)
        next->m_buffers.emplace(name,
                                !buffer || buffer->GetAllocation()->IsGraphWritable() ? buffer : buffer->Freeze());
    for (const auto &[name, texture] : m_renderTextures)
        next->m_renderTextureGenerations.emplace(name, texture ? texture->Acquire() : nullptr);
    m_cachedRenderPublicationVersion = m_version;
    m_cachedRenderPublication = next;
    return next;
}

std::shared_ptr<const rhi::RenderTextureGeneration>
InxMaterial::GetRenderTextureGeneration(const std::string &name) const
{
    if (m_isRenderPublication) {
        const auto found = m_renderTextureGenerations.find(name);
        return found == m_renderTextureGenerations.end() ? nullptr : found->second;
    }
    const auto texture = GetRenderTexture(name);
    return texture ? texture->Acquire() : nullptr;
}
std::shared_ptr<InxMaterial> InxMaterial::CloneRendererInstance() const
{
    auto instance = Clone();
    instance->m_rendererMaterialOverrides = std::make_unique<RendererMaterialOverrides>();
    instance->m_rendererMaterialOverrides->source = weak_from_this().lock();
    const auto expired = std::remove_if(m_rendererMaterialInstances.begin(), m_rendererMaterialInstances.end(),
                                        [](const auto &entry) { return entry.expired(); });
    m_rendererMaterialInstances.erase(expired, m_rendererMaterialInstances.end());
    m_rendererMaterialInstances.push_back(instance);
    return instance;
}

void InxMaterial::RebaseRendererInstance(const InxMaterial &previous, const InxMaterial &next)
{
    // A local shader switch makes this instance independent of the source's
    // property contract.
    if (!ReferencesSameShader(m_vertexShader, previous.m_vertexShader) ||
        !ReferencesSameShader(m_fragmentShader, previous.m_fragmentShader))
        return;

    InxMaterial rebased(*this);
    rebased.m_vertexShader = next.m_vertexShader;
    rebased.m_fragmentShader = next.m_fragmentShader;
    if (m_passTag == previous.m_passTag)
        rebased.m_passTag = next.m_passTag;
    if (m_renderState == previous.m_renderState && m_renderStateOverrides == previous.m_renderStateOverrides) {
        rebased.m_renderState = next.m_renderState;
        rebased.m_renderStateOverrides = next.m_renderStateOverrides;
    }

    rebased.m_properties = next.m_properties;
    rebased.m_shaderPropertyOrder = next.m_shaderPropertyOrder;
    auto &overrides = m_rendererMaterialOverrides->properties;
    for (auto property = overrides.begin(); property != overrides.end();) {
        const auto &name = *property;
        const auto *local = GetProperty(name);
        auto inherited = rebased.m_properties.find(name);
        if (!local) {
            rebased.m_properties.erase(name);
        } else if (inherited == rebased.m_properties.end()) {
            rebased.m_properties.emplace(name, *local);
        } else if (MaterialPropertyOverrideCompatible(inherited->second, *local)) {
            inherited->second.value = local->value;
            inherited->second.inheritsShaderDefault = false;
        } else {
            property = overrides.erase(property);
            continue;
        }
        ++property;
    }

    rebased.m_textureSamplers = next.m_textureSamplers;
    for (const auto &name : m_rendererMaterialOverrides->samplers) {
        const auto *property = rebased.GetProperty(name);
        const auto *sampler = GetTextureSampler(name);
        if (property && property->type == MaterialPropertyType::Texture2D && sampler)
            rebased.m_textureSamplers[name] = *sampler;
        else
            rebased.m_textureSamplers.erase(name);
    }
    for (auto sampler = rebased.m_textureSamplers.begin(); sampler != rebased.m_textureSamplers.end();) {
        const auto *property = rebased.GetProperty(sampler->first);
        if (!property || property->type != MaterialPropertyType::Texture2D)
            sampler = rebased.m_textureSamplers.erase(sampler);
        else
            ++sampler;
    }
    PublishDocument(std::move(rebased), true);
}

} // namespace infernux
