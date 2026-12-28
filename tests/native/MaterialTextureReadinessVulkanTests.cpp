#include <SDL3/SDL.h>
#include <function/renderer/rhi/RhiTexture.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/renderer/vk/runtime/MaterialDescriptor.h>
#include <function/renderer/vk/runtime/shader/ShaderProgram.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>
#include <function/scene/SpriteRenderer.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <unordered_map>

using namespace infernux;

static constexpr const char *Source = R"(
struct SampledImage { Texture2D<float4> image; SamplerState sampler; };
[[vk::binding(3, 0)]] SampledImage inx_author_resource_albedo_map;
[[vk::binding(11, 0)]] SampledImage inx_author_resource_detailTex;
[shader("vertex")]
float4 vertex_main(uint id : SV_VulkanVertexID) : SV_Position
{
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0, 1);
}
[shader("fragment")]
float4 fragment_main() : SV_Target0
{
    return inx_author_resource_albedo_map.image.Sample(inx_author_resource_albedo_map.sampler, float2(0.5)) *
           inx_author_resource_detailTex.image.Sample(inx_author_resource_detailTex.sampler, float2(0.5));
})";

int main()
{
    assert(SDL_Init(SDL_INIT_VIDEO));
    auto *window = SDL_CreateWindow("Material texture readiness", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    assert(window);
    vk::VkDeviceContext context;
    vk::DeviceConfig config;
    config.enableValidationLayers = true;
    assert(context.Initialize(window, config));
    auto &device = context.GetRhiDevice();

    ShaderProgram program;
    ShaderProgramVariantKey key;
    key.program.stages = {"Tests/texture_readiness.vert.py", "Tests/texture_readiness.frag.py"};
    key.program.revision = 1;
    key.target = ShaderCompileTarget::Forward;
    ShaderAuthorSource author;
    author.source = {"texture_readiness", "<texture readiness>", Source};
    author.schema = R"({"domain":"mesh","inputs":[],"parameters":[
        {"name":"detailTex","kind":"texture_2d"}, {"name":"albedo_map","kind":"texture_2d"}]})";
    const auto compilation =
        SlangCompiler::Get().CompileAuthorProgram(author, {ShaderCodeTarget::SpirV, ShaderCodeTarget::Wgsl});
    for (const auto &code : compilation.targets) {
        assert(code.resources.size() == 4);
        for (const auto &resource : code.resources) {
            const auto imageBinding = resource.name == "albedo_map" ? 3u : 11u;
            assert(resource.name == "albedo_map" || resource.name == "detailTex");
            assert(resource.binding.binding ==
                   imageBinding + (resource.binding.type == rhi::BindingType::Sampler ? 1u : 0u));
        }
    }
    const auto &target = compilation.targets.front();
    const auto &vertex = target.entries[0];
    const auto &fragment = target.entries[1];
    assert(program.Create(context.GetDevice(), vertex.code, fragment.code, key,
                          {ShaderProgramDomain::Mesh, vertex.name, fragment.name, target, target}));
    std::unordered_map<std::string, uint32_t> slots;
    for (const auto &binding : program.GetDescriptorBindings())
        if (binding.set == 0 && binding.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
            slots.emplace(binding.name, binding.binding);
    assert(slots.size() == 2 && slots.find("albedo_map") != slots.end() && slots.find("detailTex") != slots.end());
    const auto checkPairs = [&](const MaterialDescriptorSet &descriptor) {
        for (const auto &binding : program.GetDescriptorBindings()) {
            if (binding.type != VK_DESCRIPTOR_TYPE_SAMPLER)
                continue;
            const auto &image = descriptor.textureBindings.at(slots.at(binding.name));
            const auto &sampler = descriptor.textureBindings.at(binding.binding);
            assert(image.gpuView == sampler.gpuView && image.gpuSlot == sampler.gpuSlot);
            assert(image.imageView == sampler.imageView && image.sampler == sampler.sampler);
        }
    };

    rhi::TextureDesc textureDesc;
    textureDesc.format = rhi::PixelFormat::RGBA8UNorm;
    textureDesc.usage = rhi::TextureUsageFlags::Sampled;
    std::array<rhi::TextureHandle, 4> textures;
    std::array<rhi::TextureViewHandle, 4> views;
    for (size_t i = 0; i < textures.size(); ++i) {
        textures[i] = device.CreateTexture(textureDesc);
        rhi::TextureViewDesc viewDesc;
        viewDesc.texture = textures[i];
        viewDesc.format = textureDesc.format;
        views[i] = device.CreateTextureView(viewDesc);
        assert(textures[i].IsValid() && views[i].IsValid());
    }
    const auto sampler = device.CreateSampler({});
    assert(sampler.IsValid());
    const auto publication = [&](size_t index) {
        return std::make_shared<rhi::TextureGpuView>("test-texture-" + std::to_string(index), 1, textures[index],
                                                     views[index], sampler, 4, std::make_shared<int>(1),
                                                     rhi::PixelFormat::RGBA8UNorm);
    };
    std::array<std::shared_ptr<const rhi::TextureGpuView>, 4> gpuViews = {publication(0), publication(1),
                                                                          publication(2), publication(3)};

    vk::VkDescriptorManager descriptorAllocator(context.GetDevice(), context.GetDeviceId());
    GpuRetirementQueue retirement;
    rhi::SubmissionSerial serial = 1;
    retirement.BindSerialSource([&] { return serial; });
    descriptorAllocator.UseSubmissionSerials([&] { return serial; });
    MaterialDescriptorManager descriptors;
    descriptors.SetRetirementQueue(&retirement);
    descriptors.Initialize(context.GetVmaAllocator(), context.GetDevice(), context.GetPhysicalDevice(),
                           &descriptorAllocator);
    descriptors.SetDefaultTexture(device.Resolve(views[0]), device.Resolve(sampler), gpuViews[0]);
    descriptors.SetDefaultNormalTexture(device.Resolve(views[1]), device.Resolve(sampler), gpuViews[1]);
    descriptors.SetDefaultBlackTexture(device.Resolve(views[3]), device.Resolve(sampler), gpuViews[3]);
    descriptors.SetTextureResolver([](const std::string &, const std::string &, const MaterialTextureSampler *) {
        return TextureResolveResult{};
    });

    // Texture defaults come from the declaration, regardless of the property name.
    // A project texture GUID remains empty until an asset is explicitly assigned.
    ShaderProgramArtifact defaults;
    ShaderProgramPropertyBinding declaredNormal;
    declaredNormal.name = "albedo_map";
    declaredNormal.type = "Texture2D";
    declaredNormal.textureDefault = "normal";
    defaults.properties.push_back(declaredNormal);
    ShaderProgramPropertyBinding declaredWhite;
    declaredWhite.name = "detailTex";
    declaredWhite.type = "Texture2D";
    declaredWhite.textureDefault = "white";
    defaults.properties.push_back(declaredWhite);
    InxMaterial defaultMaterial("declared-texture-defaults", "infernux/editor/gizmo_icon");
    defaultMaterial.SynchronizeShaderPropertyDefaults(defaults);
    assert(defaultMaterial.SerializeDocument()["properties"]["albedo_map"]["guid"] == "");
    auto *defaultDescriptor = descriptors.GetOrCreateDescriptorSet(defaultMaterial, program);
    assert(defaultDescriptor && defaultDescriptor->isValid);
    assert(descriptors.UpdateMaterialProperties(defaultMaterial, program));
    const bool declaredDefaultCorrect =
        defaultDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[1];
    assert(defaultDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[0]);
    checkPairs(*defaultDescriptor);
    const uint64_t defaultAuthoredVersion = defaultMaterial.GetAuthoredVersion();
    defaults.properties[0].textureDefault = "white";
    defaults.properties[1].textureDefault = "Black";
    assert(defaultMaterial.SynchronizeShaderPropertyDefaults(defaults));
    assert(defaultMaterial.GetAuthoredVersion() == defaultAuthoredVersion);
    assert(descriptors.UpdateMaterialProperties(defaultMaterial, program));
    assert(defaultDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[0]);
    assert(defaultDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[3]);
    auto defaultClone = defaultMaterial.Clone();
    auto *cloneDescriptor = descriptors.GetOrCreateDescriptorSet(*defaultClone, program);
    assert(cloneDescriptor && cloneDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[3]);

    // Explicit built-ins win over the shader default, both at first publication
    // and after editing the same material. Renderer overrides remain local.
    const std::array<std::pair<const char *, size_t>, 3> builtins = {
        std::pair{"white", size_t{0}}, {"black", 3}, {"normal", 1}};
    for (const auto &[initialToken, initialView] : builtins) {
        InxMaterial tokens(std::string("builtin-") + initialToken, "infernux/editor/gizmo_icon");
        tokens.SynchronizeShaderPropertyDefaults(defaults);
        tokens.SetTextureGuid("albedo_map", initialToken);
        auto *created = descriptors.GetOrCreateDescriptorSet(tokens, program);
        assert(created && created->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[initialView]);
        for (const auto &[token, view] : builtins) {
            tokens.SetTextureGuid("albedo_map", token);
            assert(descriptors.UpdateMaterialProperties(tokens, program));
            auto *updated = descriptors.GetOrCreateDescriptorSet(tokens, program);
            assert(updated && updated->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[view]);
            auto overrides = std::make_shared<RendererParameterBlock>();
            overrides->properties["detailTex"] =
                MaterialProperty{"detailTex", MaterialPropertyType::Texture2D, std::string{token}};
            auto *overridden = descriptors.GetOrCreateRendererDescriptorSet(tokens, program, overrides);
            assert(overridden && overridden->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[view]);
            assert(updated->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[3]);
        }
    }

    std::unordered_map<std::string, TextureResolveStatus> statuses = {{"icon-guid", TextureResolveStatus::Pending},
                                                                      {"detail-guid", TextureResolveStatus::Ready},
                                                                      {"draw-guid", TextureResolveStatus::Pending}};
    auto drawTextureSlot = std::make_shared<rhi::TextureGpuViewSlot>("draw-guid");
    assert(drawTextureSlot->TryPublish(gpuViews[2]));
    descriptors.SetTextureResolver([&](const std::string &guid, const std::string &, const MaterialTextureSampler *) {
        TextureResolveResult result;
        result.status = statuses.at(guid);
        if (result.status == TextureResolveStatus::Ready) {
            if (guid == "draw-guid") {
                result.binding.gpuSlot = drawTextureSlot;
                result.binding.gpuView = drawTextureSlot->Acquire();
                result.binding.imageView = device.Resolve(result.binding.gpuView->GetView());
                result.binding.sampler = device.Resolve(sampler);
                return result;
            }
            const size_t index = guid == "icon-guid" ? 1 : 2;
            result.binding.imageView = device.Resolve(views[index]);
            result.binding.sampler = device.Resolve(sampler);
            result.binding.gpuView = gpuViews[index];
        }
        return result;
    });

    auto assignedDocument = defaultMaterial.SerializeDocument();
    assignedDocument["properties"]["detailTex"]["guid"] = "detail-guid";
    assert(defaultMaterial.DeserializeDocument(assignedDocument));
    defaultMaterial.SynchronizeShaderPropertyDefaults(defaults);
    assert(descriptors.UpdateMaterialProperties(defaultMaterial, program));
    assert(defaultDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[2]);
    defaultMaterial.SetTextureGuid("detailTex", "");
    assert(descriptors.UpdateMaterialProperties(defaultMaterial, program));
    assert(defaultDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[3]);
    assert(defaultMaterial.SerializeDocument()["properties"]["detailTex"]["guid"] == "");
    auto parameters = std::make_shared<RendererParameterBlock>();
    parameters->properties["detailTex"] = MaterialProperty{"detailTex", MaterialPropertyType::Texture2D, std::string{}};
    parameters->properties["albedo_map"] =
        MaterialProperty{"albedo_map", MaterialPropertyType::Texture2D, std::string{"normal"}};
    auto *rendererDescriptor = descriptors.GetOrCreateRendererDescriptorSet(defaultMaterial, program, parameters);
    assert(rendererDescriptor && rendererDescriptor->textureBindings.at(slots.at("detailTex")).gpuView == gpuViews[3]);
    assert(rendererDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[1]);
    assert(defaultDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[0]);

    {
        // One captured block remains immutable while its texture upload and
        // later GPU publications advance. An explicit draw cannot use a
        // default texture while its authored GUID is unresolved.
        InxMaterial selectedMaterial("selected-texture-publication", "infernux/editor/gizmo_icon");
        selectedMaterial.SynchronizeShaderPropertyDefaults(defaults);
        auto selectedParameters = std::make_shared<RendererParameterBlock>();
        selectedParameters->properties["albedo_map"] =
            MaterialProperty{"albedo_map", MaterialPropertyType::Texture2D, std::string{"draw-guid"}};
        assert(!descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, selectedParameters));
        statuses["draw-guid"] = TextureResolveStatus::Ready;
        auto *ready = descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, selectedParameters);
        assert(ready && ready->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[2]);
        assert(descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, selectedParameters) == ready);
        const auto previousDescriptor = ready->descriptorSet;
        const auto previousLeaseId = ready->descriptorLease.id;
        assert(descriptors.FindLiveDescriptorSet(previousDescriptor) == ready);
        assert(!ready->NeedsTextureRefresh());
        assert(drawTextureSlot->TryPublish(gpuViews[3]));
        assert(ready->NeedsTextureRefresh());
        auto *replaced = descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, selectedParameters);
        assert(replaced && replaced->descriptorSet != previousDescriptor);
        assert(previousLeaseId != 0 && replaced->descriptorLease.id != 0);
        assert(previousLeaseId != replaced->descriptorLease.id);
        assert(!descriptors.FindLiveDescriptorSet(previousDescriptor));
        assert(!replaced->NeedsTextureRefresh());
        assert(replaced->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[3]);
        assert(ready->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[2]);
        checkPairs(*ready);
        checkPairs(*replaced);
        auto missingParameters = std::make_shared<RendererParameterBlock>(*selectedParameters);
        statuses["draw-guid"] = TextureResolveStatus::Failed;
        assert(!descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, missingParameters));
        statuses["draw-guid"] = TextureResolveStatus::Ready;
        auto *restored = descriptors.GetOrCreateRendererDescriptorSet(selectedMaterial, program, missingParameters);
        assert(restored && restored->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[3]);
    }

    {
        // Sprite-derived values exist before material/shader linking. Each
        // sprite publishes its own descriptor without authoring the material.
        auto shared = std::make_shared<InxMaterial>("shared-sprites", "infernux/editor/gizmo_icon");
        const auto authored = shared->SerializeDocument();
        SpriteRenderer left;
        SpriteRenderer right;
        left.SetMaterial(0, shared);
        right.SetMaterial(0, shared);
        left.SetSpriteGuid("normal");
        right.SetSpriteGuid("black");
        left.PublishSpriteTexture();
        right.PublishSpriteTexture();
        left.SetColor({1.0f, 0.0f, 0.0f, 1.0f});
        left.PublishSpriteColor();
        left.PublishSpriteUV({0.0f, 1.0f, 0.5f, -1.0f}, {1.0f, 0.5f, 0.0f, 0.0f});
        const auto stable = left.GetParameterBlock();
        left.PublishSpriteColor();
        left.PublishSpriteUV({0.0f, 1.0f, 0.5f, -1.0f}, {1.0f, 0.5f, 0.0f, 0.0f});
        assert(left.GetParameterBlock() == stable);
        bool rejected = false;
        try {
            left.PublishSpriteUV({0.5f, 1.0f, 0.5f, -1.0f},
                                 {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected && left.GetParameterBlock() == stable);
        assert(shared->SerializeDocument() == authored);
        shared->SynchronizeShaderPropertyDefaults(defaults);
        const auto linkedDocument = shared->SerializeDocument();
        auto *leftDescriptor = descriptors.GetOrCreateRendererDescriptorSet(*shared, program, stable);
        auto *rightDescriptor =
            descriptors.GetOrCreateRendererDescriptorSet(*shared, program, right.GetParameterBlock());
        auto *sharedDescriptor = descriptors.GetOrCreateDescriptorSet(*shared, program);
        assert(leftDescriptor && rightDescriptor && sharedDescriptor);
        assert(leftDescriptor != rightDescriptor);
        assert(leftDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[1]);
        assert(rightDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[3]);
        assert(sharedDescriptor->textureBindings.at(slots.at("albedo_map")).gpuView == gpuViews[0]);
        assert(shared->SerializeDocument() == linkedDocument);
        assert(!left.SerializeDocument().contains("parameterOverrides"));
    }

    InxMaterial material("texture-readiness", "infernux/editor/gizmo_icon");
    material.SetFloat("gain", 1.0f);
    auto document = material.SerializeDocument();
    document["properties"]["albedo_map"] = {{"type", static_cast<int>(MaterialPropertyType::Texture2D)},
                                            {"guid", "icon-guid"}};
    document["properties"]["detailTex"] = {{"type", static_cast<int>(MaterialPropertyType::Texture2D)},
                                           {"guid", "detail-guid"}};
    assert(material.DeserializeDocument(document));
    const auto materialKey = material.GetMaterialKey();
    auto *descriptor = descriptors.GetOrCreateDescriptorSet(material, program);
    assert(descriptor && descriptor->isValid);
    const auto iconSlot = slots.at("albedo_map");
    const auto detailSlot = slots.at("detailTex");
    const auto check = [&](bool unresolved, bool pending, size_t iconView, size_t detailView) {
        assert(descriptors.HasUnresolvedExplicitTextureProperties(materialKey) == unresolved);
        assert(descriptors.HasPendingTextureProperties(materialKey) == pending);
        assert(descriptors.FindLiveDescriptorSet(descriptor->descriptorSet) == descriptor);
        assert(descriptor->NeedsTextureRefresh() == pending);
        assert(descriptor->textureBindings.at(iconSlot).gpuView == gpuViews[iconView]);
        assert(descriptor->textureBindings.at(detailSlot).gpuView == gpuViews[detailView]);
        assert(descriptor->textureBindings.at(iconSlot).resolvedExplicitTexture == (iconView != 0));
        assert(descriptor->textureBindings.at(detailSlot).resolvedExplicitTexture == (detailView != 0));
        checkPairs(*descriptor);
    };

    // The dedicated icon draw must wait while its first explicit texture is missing.
    check(true, true, 0, 2);
    statuses["icon-guid"] = TextureResolveStatus::Failed;
    InxMaterial failedMaterial("failed-texture-readiness", "infernux/editor/gizmo_icon");
    document["name"] = failedMaterial.GetName();
    assert(failedMaterial.DeserializeDocument(document));
    auto *failedDescriptor = descriptors.GetOrCreateDescriptorSet(failedMaterial, program);
    assert(failedDescriptor && failedDescriptor->isValid);
    assert(descriptors.HasUnresolvedExplicitTextureProperties(failedMaterial.GetMaterialKey()));
    assert(!descriptors.HasPendingTextureProperties(failedMaterial.GetMaterialKey()));
    assert(failedDescriptor->textureBindings.at(iconSlot).gpuView == gpuViews[0]);
    assert(failedDescriptor->textureBindings.at(detailSlot).gpuView == gpuViews[2]);

    statuses["detail-guid"] = TextureResolveStatus::Pending;
    assert(descriptors.UpdateMaterialProperties(material, program));
    check(true, true, 0, 2); // A bad icon cannot demote the other good texture.

    statuses["icon-guid"] = TextureResolveStatus::Ready;
    statuses["detail-guid"] = TextureResolveStatus::Ready;
    assert(descriptors.UpdateMaterialProperties(material, program));
    check(false, false, 1, 2);

    statuses["icon-guid"] = TextureResolveStatus::Pending;
    statuses["detail-guid"] = TextureResolveStatus::Failed;
    assert(descriptors.UpdateMaterialProperties(material, program));
    check(false, true, 1, 2); // Hot replacement retains both published GPU views.

    descriptors.Shutdown();
    retirement.Collect((std::numeric_limits<rhi::SubmissionSerial>::max)());
    descriptorAllocator.Destroy();
    program.Destroy();
    for (const auto view : views)
        device.Release(view);
    for (const auto texture : textures)
        device.Release(texture);
    device.Release(sampler);
    context.Destroy();
    SDL_DestroyWindow(window);
    SDL_Quit();
    if (!declaredDefaultCorrect) {
        std::cerr << "Texture2D albedo_map = normal did not bind the declared normal texture\n";
        return 1;
    }
    std::cout << "Material texture readiness regression passed\n";
    return 0;
}
