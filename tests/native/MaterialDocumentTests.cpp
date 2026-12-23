#include <core/types/ShaderProgramArtifact.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxMaterial/MaterialLoader.h>
#include <function/resources/PhysicMaterial/PhysicMaterial.h>
#include <function/resources/PhysicMaterial/PhysicMaterialLoader.h>
#include <platform/filesystem/AssetDocument.h>
#include <platform/filesystem/InxPath.h>

#include <array>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <memory_resource>
#include <string>
#include <utility>

namespace
{

using infernux::InxMaterial;
using infernux::MaterialBlendFactor;
using infernux::MaterialCompareOp;
using infernux::MaterialCullMode;
using infernux::MaterialSamplerAddress;
using infernux::MaterialSamplerFilter;
using infernux::MaterialTextureSampler;
using infernux::RenderStateOverride;
using infernux::ShaderAssetReference;
using infernux::ShaderProgramArtifact;
using infernux::ShaderProgramPropertyBinding;
using infernux::ShaderProgramStageMask;

void VerifyCookedDocumentsLoadAndRemainImmutable()
{
    const auto root =
        std::filesystem::temp_directory_path() /
        ("infernux-cooked-material-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    const auto write = [&](const char *name, const nlohmann::json &document) {
        const auto path = root / name;
        const auto bytes = infernux::EncodeAssetDocument(document);
        std::ofstream file(path, std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        assert(file.good());
        return infernux::FromFsPath(path);
    };
    InxMaterial authored("Authored", "Unlit");
    authored.SetFloat("roughness", 0.375f);
    const std::string textureGuid(32, 'a');
    authored.SetTextureGuid("albedo_map", "white");
    auto document = authored.SerializeDocument();
    document["properties"]["albedo_map"]["guid"] = textureGuid;
    const auto path = write("Surface.inxdoc", document);
    infernux::MaterialLoader loader;
    const auto loaded = loader.Load(path, "material-guid", nullptr).Get<InxMaterial>();
    assert(loaded && loaded->GetGuid() == "material-guid");
    assert(std::get<float>(loaded->GetProperty("roughness")->value) == 0.375f);
    assert(loader.ScanDependencies(path, nullptr).count(textureGuid) == 1);
    loaded->SetFloat("roughness", 0.75f);
    assert(!loaded->SaveToFile());
    assert(!loaded->SaveToFile(path));
    assert(infernux::ReadAssetDocument(path) == document);
    assert(loader.Reload(loaded, path, "material-guid", nullptr));
    assert(std::get<float>(loaded->GetProperty("roughness")->value) == 0.375f);

    infernux::PhysicMaterial physics;
    physics.SetFriction(0.25f);
    const auto physicsDocument = physics.SerializeDocument();
    const auto physicsPath = write("Physics.inxdoc", physicsDocument);
    infernux::PhysicMaterialLoader physicsLoader;
    const auto loadedPhysics = physicsLoader.Load(physicsPath, "physics-guid", nullptr).Get<infernux::PhysicMaterial>();
    assert(loadedPhysics && loadedPhysics->GetFriction() == 0.25f);
    loadedPhysics->SetFriction(0.5f);
    bool rejected = false;
    try {
        loadedPhysics->SaveToFile();
    } catch (const std::logic_error &) {
        rejected = true;
    }
    assert(rejected && infernux::ReadAssetDocument(physicsPath) == physicsDocument);
    std::filesystem::remove(infernux::ToFsPath(path));
    std::filesystem::remove(infernux::ToFsPath(physicsPath));
    std::filesystem::remove(root);
}

void VerifyEveryAuthoredDepthAndStencilComparison()
{
    const std::array<std::pair<const char *, MaterialCompareOp>, 8> comparisons{{
        {"never", MaterialCompareOp::Never},
        {"less", MaterialCompareOp::Less},
        {"equal", MaterialCompareOp::Equal},
        {"less_equal", MaterialCompareOp::LessOrEqual},
        {"greater", MaterialCompareOp::Greater},
        {"not_equal", MaterialCompareOp::NotEqual},
        {"greater_equal", MaterialCompareOp::GreaterOrEqual},
        {"always", MaterialCompareOp::Always},
    }};
    for (const auto &[name, expected] : comparisons) {
        InxMaterial depth("Depth Comparison", "Unlit");
        depth.ApplyShaderRenderMeta("", "", name, "", 2000, "");
        assert(depth.GetRenderState().depthTestEnable);
        assert(depth.GetRenderState().depthCompareOp == expected);

        InxMaterial stencil("Stencil Comparison", "Unlit");
        stencil.ApplyShaderRenderMeta("", "", "", "", 2000, "", std::string(name) + ",1,replace,keep,keep");
        const auto &state = stencil.GetRenderState();
        assert(state.stencilTestEnable);
        assert(state.stencilFront.compareOp == expected);
        assert(state.stencilBack.compareOp == expected);
        assert(state.stencilFront.reference == 1 && state.stencilBack.reference == 1);
        InxMaterial restored;
        assert(restored.DeserializeDocument(stencil.SerializeDocument()));
        assert(restored.GetRenderState().stencilFront == state.stencilFront);
        assert(restored.GetRenderState().stencilBack == state.stencilBack);
    }
}

void VerifyRetiredFieldsAreIgnored()
{
    InxMaterial material("Current", "Lit");
    auto document = material.SerializeDocument();
    document["material_version"] = 4;
    document["shaders"]["vertex"]["path_hint"] = "Assets/Shaders/Stale.vert";
    document["shaders"]["vertex"]["unexpected"] = true;

    assert(material.DeserializeDocument(document));
    const auto current = material.SerializeDocument();
    assert(!current.contains("material_version"));
    assert(!current["shaders"]["vertex"].contains("path_hint"));
    assert(!current["shaders"]["vertex"].contains("unexpected"));
}

void VerifyGizmoIconPreservesAuthoredAlpha()
{
    // Every built-in icon uses this same material factory; only its texture
    // differs. Transparent interiors must blend, not become binary holes.
    const auto material = InxMaterial::CreateComponentGizmoIconMaterial();
    const auto &state = material->GetRenderState();
    assert(state.blendEnable);
    assert(state.srcColorBlendFactor == MaterialBlendFactor::SourceAlpha);
    assert(state.dstColorBlendFactor == MaterialBlendFactor::OneMinusSourceAlpha);
    assert(!state.alphaClipEnabled);
    assert(state.alphaClipThreshold == 0.0f);
    assert(state.depthTestEnable && !state.depthWriteEnable);
    const auto *sampler = material->GetTextureSampler("albedo_map");
    assert(sampler != nullptr);
    assert(sampler->minFilter == MaterialSamplerFilter::Linear);
    assert(sampler->magFilter == MaterialSamplerFilter::Linear);
    assert(sampler->mipFilter == MaterialSamplerFilter::Nearest);
    // Shader defaults cannot turn the explicitly authored blend into a mask.
    material->ApplyShaderRenderMeta("", "", "", "", 2000, "", "", "0.5");
    assert(!material->GetRenderState().alphaClipEnabled);
}

void VerifyStableReferencesAndClone()
{
    InxMaterial material("Stable", "Unlit");
    const ShaderAssetReference vertex{"vertex-guid", "Standard", "Assets/Shaders/Standard.vert"};
    const ShaderAssetReference fragment{"fragment-guid", "Unlit", "Assets/Shaders/Unlit.frag"};
    material.SetVertShaderReference(vertex);
    material.SetFragShaderReference(fragment);

    const auto document = material.SerializeDocument();
    assert(!document["shaders"]["vertex"].contains("path_hint"));
    assert(!document["shaders"]["fragment"].contains("path_hint"));
    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    const ShaderAssetReference persistedVertex{"vertex-guid", "Standard", ""};
    const ShaderAssetReference persistedFragment{"fragment-guid", "Unlit", ""};
    assert(restored.GetVertShaderReference() == persistedVertex);
    assert(restored.GetFragShaderReference() == persistedFragment);
    assert(restored.GetVertShaderReference().pathHint.empty());
    assert(restored.GetFragShaderReference().pathHint.empty());
    assert(restored.GetShaderId() == "vertex-guid|fragment-guid");

    const std::shared_ptr<InxMaterial> clone = restored.Clone();
    assert(clone);
    assert(clone->GetVertShaderReference() == persistedVertex);
    assert(clone->GetFragShaderReference() == persistedFragment);
}

void VerifyTransactionalFailure()
{
    InxMaterial material("Stable", "Unlit");
    material.SetVertShaderReference({"vertex-guid", "Standard", "Assets/Shaders/Standard.vert"});
    material.SetFragShaderReference({"fragment-guid", "Unlit", "Assets/Shaders/Unlit.frag"});
    const auto before = material.SerializeDocument();

    auto invalid = before;
    invalid["name"] = "PartialMutation";
    invalid["shaders"]["fragment"] = {
        {"guid", ""},
        {"shader_id", ""},
        {"path_hint", "Assets/Shaders/Missing.frag"},
    };
    assert(!material.DeserializeDocument(invalid));
    assert(material.SerializeDocument() == before);
}

void VerifyMaterialIdentityIsNotSourceProvenance()
{
    InxMaterial first("Embedded", "Lit");
    InxMaterial second("Embedded", "Lit");
    const auto firstKey = first.GetMaterialKey();
    const auto secondKey = second.GetMaterialKey();
    assert(firstKey != secondKey);
    first.SetFilePath("Assets/Models/shared.obj::submat:0");
    second.SetFilePath(first.GetFilePath());
    assert(first.GetMaterialKey() == firstKey);
    assert(second.GetMaterialKey() == secondKey);
    first.SetName("Renamed");
    first.SetFilePath("Assets/Models/moved.obj::submat:0");
    assert(first.GetMaterialKey() == firstKey);
    const InxMaterial copied(first);
    assert(copied.GetMaterialKey() != firstKey);

    first.SetGuid("shared-material-guid");
    second.SetGuid("shared-material-guid");
    assert(first.GetMaterialKey() == "shared-material-guid");
    assert(first.GetMaterialKey() == second.GetMaterialKey());
    const auto clone = first.Clone();
    clone->SetFilePath(first.GetFilePath());
    clone->SetName(first.GetName());
    assert(clone->GetMaterialKey() != first.GetMaterialKey());
    assert(clone->GetMaterialKey() != copied.GetMaterialKey());
}

void VerifyRenderStateVersioning()
{
    InxMaterial material("LiveState", "Unlit");
    const uint64_t initialVersion = material.GetVersion();
    material.SetRenderQueue(3042);
    assert(material.GetVersion() == initialVersion + 1);
    material.SetRenderQueue(3042);
    assert(material.GetVersion() == initialVersion + 1);

    auto state = material.GetRenderState();
    state.blendEnable = !state.blendEnable;
    material.SetRenderState(state);
    assert(material.GetVersion() == initialVersion + 2);

    InxMaterial authoredQueue("AuthoredQueue", "Unlit");
    authoredQueue.SetRenderQueue(3042);
    authoredQueue.ApplyShaderRenderMeta("back", "off", "less_equal", "alpha", 3000, "transparent");
    assert(authoredQueue.GetRenderQueue() == 3042);
    assert(!authoredQueue.GetRenderState().depthWriteEnable);
    assert(authoredQueue.GetRenderState().srcAlphaBlendFactor == infernux::MaterialBlendFactor::One);
    assert(authoredQueue.GetRenderState().dstAlphaBlendFactor == infernux::MaterialBlendFactor::OneMinusSourceAlpha);
    const auto publishedVersion = authoredQueue.GetVersion();
    const auto authoredVersion = authoredQueue.GetAuthoredVersion();
    authoredQueue.ClearPipelineDirty();
    authoredQueue.ApplyShaderRenderMeta("back", "off", "less_equal", "alpha", 3000, "transparent");
    assert(!authoredQueue.IsPipelineDirty());
    assert(authoredQueue.GetVersion() == publishedVersion);
    assert(authoredQueue.GetAuthoredVersion() == authoredVersion);

    // Explicitly authoring the current value must also protect it from reload.
    InxMaterial unchangedQueue("UnchangedQueue", "Unlit");
    unchangedQueue.SetRenderQueue(2000);
    unchangedQueue.ApplyShaderRenderMeta("back", "off", "less_equal", "alpha", 3000, "transparent");
    assert(unchangedQueue.GetRenderQueue() == 2000);
    material.SetRenderState(state);
    assert(material.GetVersion() == initialVersion + 2);
}

void VerifyShaderReferenceVersioning()
{
    InxMaterial material("LiveShader", "Unlit");
    const uint64_t initialVersion = material.GetVersion();
    material.SetVertShader("Standard");
    assert(material.GetVersion() == initialVersion + 1);
    material.SetVertShader("Standard");
    assert(material.GetVersion() == initialVersion + 1);

    const ShaderAssetReference reference{"vertex-guid", "Standard", "Assets/Shaders/Standard.vert"};
    material.SetVertShaderReference(reference);
    assert(material.GetVersion() == initialVersion + 2);
    material.SetVertShaderReference(reference);
    assert(material.GetVersion() == initialVersion + 2);

    material.SetShader("Unlit");
    assert(material.GetVersion() == initialVersion + 3);
    assert((material.GetVertShaderReference() == ShaderAssetReference{"", "Unlit", ""}));
    assert((material.GetFragShaderReference() == ShaderAssetReference{"", "Unlit", ""}));
}

void VerifyPropertyRemoval()
{
    InxMaterial material("PropertyRemoval", "Unlit");
    material.SetFloat("blend_enable", 1.0f);
    const uint64_t populatedVersion = material.GetVersion();
    assert(material.HasProperty("blend_enable"));

    assert(material.RemoveProperty("blend_enable"));
    assert(!material.HasProperty("blend_enable"));
    assert(material.GetVersion() == populatedVersion + 1);
    assert(!material.RemoveProperty("blend_enable"));
    assert(material.GetVersion() == populatedVersion + 1);
}

void VerifyShaderDefaultsReplacePreviousShaderState()
{
    // Shader annotations only supply defaults for fields the material has not
    // authored. SetRenderState is explicit authoring of every field, so
    // annotation defaults must not touch the state while the shader stays.
    InxMaterial material("ShaderDefaults", "Particle Unlit");
    auto particleState = material.GetRenderState();
    particleState.cullMode = MaterialCullMode::None;
    particleState.depthWriteEnable = false;
    particleState.blendEnable = true;
    particleState.renderQueue = 3000;
    material.SetRenderState(particleState);
    assert(material.HasOverride(RenderStateOverride::CullMode));
    assert(material.HasOverride(RenderStateOverride::RenderQueue));

    material.ApplyShaderRenderMeta("back", "true", "", "off", 2000, "", "", "");
    const auto &authored = material.GetRenderState();
    assert(authored.cullMode == MaterialCullMode::None);
    assert(!authored.depthWriteEnable);
    assert(authored.blendEnable);
    assert(authored.renderQueue == 3000);

    // Switching to a different shader hands authorship back to the new
    // shader's annotation defaults.
    material.SetShader("Lit");
    assert(material.GetRenderStateOverrides() == 0);
    material.ApplyShaderRenderMeta("", "", "", "", 2000, "", "", "");
    const auto &litState = material.GetRenderState();
    assert(litState.cullMode == MaterialCullMode::Back);
    assert(litState.depthWriteEnable);
    assert(!litState.blendEnable);
    assert(litState.renderQueue == 2000);
    assert(!litState.stencilTestEnable);
    assert(material.GetPassTag().empty());

    material.ApplyShaderRenderMeta("none", "false", "", "alpha", 3000, "particle", "", "");
    const auto &nextParticleState = material.GetRenderState();
    assert(nextParticleState.cullMode == MaterialCullMode::None);
    assert(!nextParticleState.depthWriteEnable);
    assert(nextParticleState.blendEnable);
    assert(nextParticleState.renderQueue == 3000);
    assert(material.GetPassTag() == "particle");

    material.ApplyShaderRenderMeta("none", "false", "", "premultiplied", 3000, "particle", "", "");
    const auto &premultipliedState = material.GetRenderState();
    assert(premultipliedState.blendEnable);
    assert(premultipliedState.srcColorBlendFactor == MaterialBlendFactor::One);
    assert(premultipliedState.dstColorBlendFactor == MaterialBlendFactor::OneMinusSourceAlpha);

    // Resolving the same shader to a concrete asset reference is not a
    // switch: authored fields keep their override bits.
    material.SetRenderState(material.GetRenderState());
    assert(material.GetRenderStateOverrides() != 0);
    material.SetFragShaderReference(ShaderAssetReference{"frag-guid", "Lit", "Assets/Shaders/Lit.frag"});
    assert(material.GetRenderStateOverrides() != 0);

    // Moving the file (new pathHint) or migrating a renamed shader id under
    // the same GUID references the same asset: authorship survives.
    material.SetFragShaderReference(ShaderAssetReference{"frag-guid", "Lit", "Assets/Moved/Lit.frag"});
    assert(material.GetRenderStateOverrides() != 0);
    material.SetFragShaderReference(ShaderAssetReference{"frag-guid", "Lit Renamed", "Assets/Moved/LitRenamed.frag"});
    assert(material.GetRenderStateOverrides() != 0);

    // A different GUID is a real switch even when the display id matches.
    material.SetFragShaderReference(ShaderAssetReference{"other-guid", "Lit Renamed", "Assets/Other.frag"});
    assert(material.GetRenderStateOverrides() == 0);
}

void VerifyMaterialOverridesSurviveShaderDefaults()
{
    InxMaterial material("ShaderOverrides", "Lit");
    auto state = material.GetRenderState();
    state.cullMode = MaterialCullMode::Front;
    state.depthWriteEnable = false;
    state.blendEnable = true;
    state.renderQueue = 3456;
    material.SetRenderState(state);
    material.MarkOverride(RenderStateOverride::CullMode);
    material.MarkOverride(RenderStateOverride::DepthWrite);
    material.MarkOverride(RenderStateOverride::BlendEnable);
    material.MarkOverride(RenderStateOverride::RenderQueue);

    material.ApplyShaderRenderMeta("back", "true", "", "off", 2000, "", "", "");
    const auto &preserved = material.GetRenderState();
    assert(preserved.cullMode == MaterialCullMode::Front);
    assert(!preserved.depthWriteEnable);
    assert(preserved.blendEnable);
    assert(preserved.renderQueue == 3456);
}

void VerifyBuiltinSixWaySmokeMaterial()
{
    const auto material = InxMaterial::CreateParticleSixWaySmokeMaterial();
    assert(material);
    assert(material->IsBuiltin());
    // Particle geometry stages are injected by the particle renderer. The
    // factory authors only the surface, leaving shader-owned defaults derived.
    assert(!material->GetVertShaderReference().IsAssigned());
    assert(material->GetFragShaderName() == "infernux/particle/six_way_smoke");
    assert(material->GetRenderStateOverrides() == 0);
    const auto document = material->SerializeDocument();
    assert(document.at("builtin").get<bool>());
    assert(document.at("properties").empty());
    auto clone = material->Clone();
    assert(!clone->GetVertShaderReference().IsAssigned());
    assert(clone->GetFragShaderReference() == material->GetFragShaderReference());
    assert(!clone->IsBuiltin());
    assert(clone->GetRenderStateOverrides() == 0);
    assert(clone->SerializeDocument().at("properties") == document.at("properties"));
}

void VerifyBackendNeutralRenderStateSchema()
{
    static_assert(static_cast<uint32_t>(MaterialCullMode::None) == 0);
    static_assert(static_cast<uint32_t>(MaterialCullMode::Front) == 1);
    static_assert(static_cast<uint32_t>(MaterialCullMode::Back) == 2);
    static_assert(static_cast<uint32_t>(MaterialCompareOp::Always) == 7);
    static_assert(static_cast<uint32_t>(MaterialBlendFactor::One) == 1);
    static_assert(static_cast<uint32_t>(MaterialBlendFactor::OneMinusSourceAlpha) == 7);

    InxMaterial material("PortableSchema", "Lit");
    auto state = material.GetRenderState();
    state.cullMode = MaterialCullMode::Front;
    state.depthCompareOp = MaterialCompareOp::GreaterOrEqual;
    state.srcColorBlendFactor = MaterialBlendFactor::One;
    state.dstColorBlendFactor = MaterialBlendFactor::OneMinusSourceAlpha;
    material.SetRenderState(state);

    const auto document = material.SerializeDocument();
    const auto &renderState = document.at("renderState");
    assert(renderState.at("cullMode") == 1);
    assert(renderState.at("depthCompareOp") == 6);
    assert(renderState.at("srcColorBlendFactor") == 1);
    assert(renderState.at("dstColorBlendFactor") == 7);

    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    assert(restored.GetRenderState() == state);
}

void VerifySparseMaterialUsesLinkedShaderDefaults()
{
    InxMaterial material("Sparse", "Lit");
    material.SetColor("base_color", glm::vec4(0.25f, 0.5f, 0.75f, 1.0f));

    ShaderProgramArtifact artifact;
    ShaderProgramPropertyBinding baseColor;
    baseColor.name = "base_color";
    baseColor.type = "Color";
    baseColor.defaultValue = "[1.0,1.0,1.0,1.0]";
    baseColor.stages = ShaderProgramStageMask::Fragment;
    baseColor.bufferOffset = 0;
    baseColor.byteSize = 16;
    baseColor.byteAlignment = 16;
    artifact.properties.push_back(baseColor);

    ShaderProgramPropertyBinding smoothness;
    smoothness.name = "smoothness";
    smoothness.type = "Float";
    smoothness.defaultValue = "0.5";
    smoothness.stages = ShaderProgramStageMask::Fragment;
    smoothness.bufferOffset = 16;
    smoothness.byteSize = 4;
    smoothness.byteAlignment = 4;
    artifact.properties.push_back(smoothness);

    const uint64_t authoredVersion = material.GetAuthoredVersion();
    assert(material.SynchronizeShaderPropertyDefaults(artifact));
    assert(material.GetAuthoredVersion() == authoredVersion);
    assert(std::get<glm::vec4>(material.GetProperty("base_color")->value) == glm::vec4(0.25f, 0.5f, 0.75f, 1.0f));
    assert(std::get<float>(material.GetProperty("smoothness")->value) == 0.5f);
    const uint64_t synchronizedVersion = material.GetVersion();
    assert(!material.SynchronizeShaderPropertyDefaults(artifact));
    assert(material.GetVersion() == synchronizedVersion);
    const auto sparse = material.SerializeDocument();
    assert(sparse["_shader_property_order"] == nlohmann::json::array({"base_color"}));
    InxMaterial restored;
    assert(restored.DeserializeDocument(sparse));
    assert(restored.SynchronizeShaderPropertyDefaults(artifact));
    assert(restored.GetFloat("smoothness") == 0.5f);
    material.ApplyShaderRenderMeta("", "", "", "", 2000, "", "", "0.3");
    assert(material.GetAuthoredVersion() == authoredVersion);
    material.InvalidateTextureAssets("unused", false);
    assert(material.GetAuthoredVersion() == authoredVersion);
    material.SetColor("base_color", glm::vec4(1.0f));
    assert(material.GetAuthoredVersion() > authoredVersion);
}

void VerifyTextureDefaultsAreDerivedSchema()
{
    ShaderProgramArtifact artifact;
    ShaderProgramPropertyBinding property;
    property.name = "normalNamedButWhite";
    property.type = "Texture2D";
    property.textureDefault = "white";
    artifact.properties.push_back(property);
    InxMaterial material("TextureDefaults", "Lit");
    const uint64_t authoredVersion = material.GetAuthoredVersion();
    assert(material.SynchronizeShaderPropertyDefaults(artifact));
    assert(material.GetAuthoredVersion() == authoredVersion);
    assert(material.GetTextureDefault(property.name) == "white");
    assert(material.SerializeDocument()["properties"][property.name]["guid"] == "");
    assert(!material.SerializeDocument()["properties"][property.name].contains("textureDefault"));
    artifact.properties[0].textureDefault = "normal";
    assert(material.SynchronizeShaderPropertyDefaults(artifact));
    assert(material.GetTextureDefault(property.name) == "normal");
    assert(material.GetAuthoredVersion() == authoredVersion);
    assert(material.Clone()->GetTextureDefault(property.name) == "normal");
    material.SetTextureGuid(property.name, "white");
    assert(material.GetTextureDefault(property.name) == "white");
    material.SetTextureGuid(property.name, "");
    assert(material.GetTextureDefault(property.name) == "normal");
    const uint64_t version = material.GetVersion();
    assert(!material.SynchronizeShaderPropertyDefaults(artifact));
    assert(material.GetVersion() == version);
}

void VerifyColorVectorShaderTransitionsPreserveAuthoredValues()
{
    InxMaterial material("AuthoredTint", "Unlit");
    const glm::vec4 tint(1.0f, 0.55f, 0.12f, 1.0f);
    material.SetVector4("base_color", tint);
    ShaderProgramArtifact artifact;
    ShaderProgramPropertyBinding binding;
    binding.name = "base_color";
    binding.type = "Color";
    binding.defaultValue = "[1,1,1,1]";
    artifact.properties.push_back(binding);

    // Color and Float4 share their numeric representation. Shader semantic
    // changes must not discard an authored tint on first pipeline creation.
    for (const auto *type : {"Color", "Float4", "Color"}) {
        artifact.properties[0].type = type;
        const auto version = material.GetVersion();
        assert(material.SynchronizeShaderPropertyDefaults(artifact));
        assert(material.GetVersion() > version);
        const auto expected = std::string(type) == "Color" ? infernux::MaterialPropertyType::Color
                                                           : infernux::MaterialPropertyType::Float4;
        assert(material.GetProperty("base_color")->type == expected);
        assert(std::get<glm::vec4>(material.GetProperty("base_color")->value) == tint);
        assert(material.SerializeDocument()["properties"]["base_color"]["type"] == static_cast<int>(expected));
        const auto synchronized = material.GetVersion();
        assert(!material.SynchronizeShaderPropertyDefaults(artifact));
        assert(material.GetVersion() == synchronized);
    }
    // Public updates cannot turn this color into a scalar or change its
    // color-space semantics by choosing a different vector setter.
    const auto version = material.GetVersion();
    bool rejected = false;
    try {
        material.SetFloat("base_color", 0.25f);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected && material.GetVersion() == version);
    material.SetVector4("base_color", tint);
    assert(material.GetProperty("base_color")->type == infernux::MaterialPropertyType::Color);
    assert(material.GetColor("base_color") == tint);
}

void VerifyTextureSamplerBindingRoundTrip()
{
    InxMaterial material("SamplerBinding", "Lit");
    material.SetTextureGuid("albedo_map", "white");
    MaterialTextureSampler sampler;
    sampler.minFilter = MaterialSamplerFilter::Nearest;
    sampler.magFilter = MaterialSamplerFilter::Linear;
    sampler.mipFilter = MaterialSamplerFilter::Nearest;
    sampler.addressU = MaterialSamplerAddress::Clamp;
    sampler.addressV = MaterialSamplerAddress::Mirror;
    sampler.addressW = MaterialSamplerAddress::Repeat;
    material.SetTextureSampler("albedo_map", sampler);
    assert(material.GetTextureSampler("albedo_map") && *material.GetTextureSampler("albedo_map") == sampler);

    const auto document = material.SerializeDocument();
    assert(document.at("textureSamplers").at("albedo_map").at("addressV") ==
           static_cast<uint32_t>(MaterialSamplerAddress::Mirror));
    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    assert(restored.GetTextureSampler("albedo_map") && *restored.GetTextureSampler("albedo_map") == sampler);
    assert(restored.Clone()->GetTextureSampler("albedo_map") &&
           *restored.Clone()->GetTextureSampler("albedo_map") == sampler);

    const auto before = restored.SerializeDocument();
    auto invalid = before;
    invalid["textureSamplers"]["albedo_map"]["minFilter"] = 99;
    assert(!restored.DeserializeDocument(invalid));
    assert(restored.SerializeDocument() == before);
    invalid = before;
    invalid["textureSamplers"]["missing"] = invalid["textureSamplers"]["albedo_map"];
    assert(!restored.DeserializeDocument(invalid));
    assert(restored.SerializeDocument() == before);

    assert(restored.RemoveProperty("albedo_map"));
    assert(restored.GetTextureSampler("albedo_map") == nullptr);
    assert(!restored.SerializeDocument().contains("textureSamplers"));
}

void VerifyTypedSliderRangeRoundTrip()
{
    InxMaterial material("SliderRanges", "infernux/lit");
    ShaderProgramArtifact artifact;
    artifact.materialLayoutSignature = 0x52414e4745;
    ShaderProgramPropertyBinding channel;
    channel.name = "channel";
    channel.type = "Int";
    channel.defaultValue = "0";
    channel.range = std::array<double, 2>{0, 1};
    channel.stages = ShaderProgramStageMask::Fragment;
    channel.byteSize = 4;
    ShaderProgramPropertyBinding smoothness = channel;
    smoothness.name = "smoothness";
    smoothness.type = "Float";
    smoothness.defaultValue = "0.5";
    smoothness.bufferOffset = 4;
    artifact.properties = {channel, smoothness};
    assert(material.SynchronizeShaderPropertyDefaults(artifact));
    material.SetInt("channel", 1);
    material.SetFloat("smoothness", 0.25f);
    const auto document = material.SerializeDocument();
    const auto &integerRange = document.at("properties").at("channel").at("range");
    const auto &floatRange = document.at("properties").at("smoothness").at("range");
    assert(integerRange[0].is_number_integer() && integerRange[1].is_number_integer());
    assert(floatRange[0].is_number_float() && floatRange[1].is_number_float());
    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    assert(restored.GetInt("channel") == 1 && restored.GetFloat("smoothness") == 0.25f);
    assert(restored.SerializeDocument() == document);
}

void VerifyReflectedArrayRoundTripAndLengthAuthority()
{
    InxMaterial material("ArrayContract", "Unlit");
    material.SetFloatArray("curve", {0.0f, 0.5f, 1.0f});
    material.SetVector4Array("palette", {{1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}});

    const auto document = material.SerializeDocument();
    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    assert(std::get<std::vector<float>>(restored.GetProperty("curve")->value) ==
           std::vector<float>({0.0f, 0.5f, 1.0f}));
    const auto &palette = std::get<std::vector<glm::vec4>>(restored.GetProperty("palette")->value);
    assert(palette.size() == 2 && palette[1] == glm::vec4(0.0f, 1.0f, 0.0f, 1.0f));

    bool rejected = false;
    try {
        restored.SetFloatArray("curve", {1.0f, 2.0f});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
}

void VerifyLineWidthParticipatesInPipelineState()
{
    infernux::RenderState original;
    original.lineWidth = 1.25f;
    for (const float width : {0.5f, 1.0f, 2.0f, 4.0f}) {
        auto changed = original;
        changed.lineWidth = width;
        assert(!(original == changed));
        assert(original.Hash() != changed.Hash());
        assert(changed.Hash() == infernux::RenderState(changed).Hash());
    }
}

void VerifyDocumentRepublishesTextureReadiness()
{
    InxMaterial material("TexturePublication", "Unlit");
    material.SetTextureGuid("albedo_map", "white");
    material.PublishTextureAssets({});
    assert(!material.NeedsTextureAssetResolution());
    auto document = material.SerializeDocument();
    document["properties"]["albedo_map"]["guid"] = "black";
    assert(material.DeserializeDocument(document));
    assert(material.NeedsTextureAssetResolution());
    material.PublishTextureAssets({});
    const auto version = material.GetVersion();
    document["renderState"]["lineWidth"] = 0;
    assert(!material.DeserializeDocument(document));
    assert(!material.NeedsTextureAssetResolution());
    assert(material.GetVersion() == version);
    assert(std::get<std::string>(material.GetProperty("albedo_map")->value) == "black");
}

void VerifyBoolUnsignedAndMatrix3Documents()
{
    InxMaterial material("Typed shader values", "Unlit");
    const glm::mat3 basis(glm::vec3(1, 2, 3), glm::vec3(4, 5, 6), glm::vec3(7, 8, 9));
    material.SetBool("enabled", true);
    material.SetUInt("mask", 0xfedcba98u);
    material.SetMatrix("basis", basis);
    auto document = material.SerializeDocument();
    document["properties"]["mask"]["range"] = {0u, 0xffffffffu};
    InxMaterial restored;
    assert(restored.DeserializeDocument(document));
    assert(restored.GetBool("enabled"));
    assert(restored.GetUInt("mask") == 0xfedcba98u);
    assert(restored.GetMatrix3("basis") == basis);
    assert(restored.Clone()->GetMatrix3("basis") == basis);
    assert(restored.SerializeDocument() == document);
    const auto version = restored.GetVersion();
    for (const nlohmann::json invalid : {-1ll, 0x100000000ll}) {
        auto bad = document;
        bad["properties"]["mask"]["value"] = invalid;
        assert(!restored.DeserializeDocument(bad));
        assert(restored.GetVersion() == version && restored.SerializeDocument() == document);
    }
    auto bad = document;
    bad["properties"]["enabled"]["value"] = 1;
    assert(!restored.DeserializeDocument(bad));
    assert(restored.SerializeDocument() == document);
    restored.SetParameter("enabled", false);
    restored.SetParameter("mask", uint32_t{7});
    restored.SetParameter("basis", basis * 2.0f);
    assert(!restored.GetBool("enabled") && restored.GetUInt("mask") == 7);
    assert(restored.GetMatrix3("basis") == basis * 2.0f);
}

void VerifyRuntimeMaterialStorageRetiresWithoutShaderReload()
{
    // Expired weak pointers still pin the allocation containing a make_shared material.
    // Count the allocation itself, since a destructor count cannot detect that retention.
    struct MaterialStorage final : std::pmr::memory_resource
    {
        size_t outstanding = 0;
        void *do_allocate(size_t bytes, size_t alignment) override
        {
            auto *block = std::pmr::new_delete_resource()->allocate(bytes, alignment);
            ++outstanding;
            return block;
        }
        void do_deallocate(void *block, size_t bytes, size_t alignment) override
        {
            --outstanding;
            std::pmr::new_delete_resource()->deallocate(block, bytes, alignment);
        }
        bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override
        {
            return this == &other;
        }
    } storage;

    auto &registry = infernux::AssetRegistry::Instance();
    registry.Initialize(std::make_unique<infernux::AssetDatabase>());
    auto persistent = std::make_shared<InxMaterial>("Persistent");
    registry.RegisterRuntimeMaterial(persistent);
    registry.RegisterRuntimeMaterial(persistent);
    for (int i = 0; i < 1024; ++i) {
        auto transient = std::allocate_shared<InxMaterial>(std::pmr::polymorphic_allocator<InxMaterial>(&storage));
        registry.RegisterRuntimeMaterial(transient);
    }
    // Enumerating materials for a shader reload also prunes the registry.
    // Check steady-state churn before that operation can hide a leak.
    assert(storage.outstanding < 128);
    const auto materials = registry.GetAllMaterials();
    assert(materials.size() == 1 && materials.front() == persistent);
    assert(storage.outstanding == 0);
    registry.Shutdown();
}

} // namespace

int main()
{
    VerifyCookedDocumentsLoadAndRemainImmutable();
    VerifyLineWidthParticipatesInPipelineState();
    VerifyDocumentRepublishesTextureReadiness();
    VerifyEveryAuthoredDepthAndStencilComparison();
    VerifyGizmoIconPreservesAuthoredAlpha();
    VerifyRetiredFieldsAreIgnored();
    VerifyStableReferencesAndClone();
    VerifyMaterialIdentityIsNotSourceProvenance();
    VerifyTransactionalFailure();
    VerifyRenderStateVersioning();
    VerifyShaderReferenceVersioning();
    VerifyPropertyRemoval();
    VerifyTextureSamplerBindingRoundTrip();
    VerifyTypedSliderRangeRoundTrip();
    VerifyShaderDefaultsReplacePreviousShaderState();
    VerifyMaterialOverridesSurviveShaderDefaults();
    VerifyBuiltinSixWaySmokeMaterial();
    VerifyBackendNeutralRenderStateSchema();
    VerifySparseMaterialUsesLinkedShaderDefaults();
    VerifyTextureDefaultsAreDerivedSchema();
    VerifyColorVectorShaderTransitionsPreserveAuthoredValues();
    VerifyReflectedArrayRoundTripAndLengthAuthority();
    VerifyBoolUnsignedAndMatrix3Documents();
    VerifyRuntimeMaterialStorageRetiresWithoutShaderReload();
    std::cout << "Material document tests passed\n";
    return 0;
}
