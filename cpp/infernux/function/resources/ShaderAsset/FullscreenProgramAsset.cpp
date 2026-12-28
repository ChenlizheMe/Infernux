#include "FullscreenProgramAsset.h"

#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetFormatRegistry.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>

#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>

namespace infernux
{
namespace
{
bool CoversEverySample(const ShaderTargetCode &target)
{
    if (target.target != ShaderCodeTarget::SpirV)
        return false;
    const auto entry = std::find_if(target.entries.begin(), target.entries.end(),
                                    [](const auto &item) { return item.stage == rhi::ShaderStage::Fragment; });
    if (entry == target.entries.end())
        return false;

    const auto readWord = [&](size_t index) {
        uint32_t value;
        std::memcpy(&value, entry->code.data() + index * sizeof(value), sizeof(value));
        return value;
    };
    constexpr size_t headerWords = 5;
    const auto words = entry->code.size() / sizeof(uint32_t);
    if (words <= headerWords || readWord(0) != 0x07230203u)
        return false;
    for (size_t cursor = headerWords; cursor < words;) {
        const auto instruction = readWord(cursor);
        const auto count = instruction >> 16;
        if (!count || count > words - cursor)
            return false;
        switch (instruction & 0xffffu) {
        case 252:  // OpKill
        case 4416: // OpTerminateInvocation
        case 5380: // OpDemoteToHelperInvocation
            return false;
        case 71: // OpDecorate, including decorations applied via a group
            if (count >= 4 && readWord(cursor + 2) == 11 && readWord(cursor + 3) == 20) // BuiltIn SampleMask
                return false;
            break;
        case 72: // OpMemberDecorate
            if (count >= 5 && readWord(cursor + 3) == 11 && readWord(cursor + 4) == 20)
                return false;
            break;
        }
        cursor += count;
    }
    return true;
}
} // namespace

std::string ResolveFullscreenShaderGuid(const std::string &name)
{
    auto *database = AssetRegistry::Instance().GetAssetDatabase();
    auto path = database->GetPathFromGuid(name);
    std::string guid = path.empty() ? std::string{} : name;
    if (path.empty()) {
        if (asset_formats::FindShaderSourceKind(name)) {
            path = name;
            guid = database->GetGuidFromPath(path);
        } else {
            guid = database->FindShaderGuidById(name, "fragment");
            path = database->GetPathFromGuid(guid);
        }
    }
    return asset_formats::FindShaderSourceKind(path) ? guid : std::string{};
}

std::shared_ptr<const FullscreenProgram> LoadFullscreenProgram(const std::string &name, ShaderCodeTarget targetKind)
{
    auto guid = ResolveFullscreenShaderGuid(name);
    if (guid.empty())
        return {};
    auto &registry = AssetRegistry::Instance();
    const auto asset = registry.LoadAsset<ShaderAsset>(guid, ResourceType::Shader);
    const auto path = asset ? asset->filePath : registry.GetAssetDatabase()->GetPathFromGuid(guid);
    if (!asset || !asset->program) {
        if (const auto error = registry.GetAssetDatabase()->GetImportError(guid); !error.empty())
            throw ShaderProgramSelectionError("Fullscreen shader failed to load: " + path + "\n" + error);
        throw ShaderProgramSelectionError("Fullscreen author program is unavailable: " + path);
    }
    const auto target = std::find_if(asset->program->targets.begin(), asset->program->targets.end(),
                                     [targetKind](const auto &code) { return code.target == targetKind; });
    if (target == asset->program->targets.end())
        throw ShaderProgramSelectionError("Fullscreen shader asset has no requested target: " + path);
    auto result = std::make_shared<FullscreenProgram>();
    result->assetGuid = std::move(guid);
    result->shaderId = asset->shaderId;
    result->code = std::shared_ptr<const ShaderTargetCode>(asset->program, &*target);
    result->SetSchema(asset->authoringSchema);
    // The fullscreen author domain uses the engine's fixed oversized triangle.
    result->coversEverySample = asset->programDomain == ShaderProgramDomain::Fullscreen && CoversEverySample(*target);
    return result;
}

std::vector<std::pair<uint32_t, FullscreenPipelineKey>> ReadFullscreenPipelineRecipes(const std::string &document)
{
    std::vector<std::pair<uint32_t, FullscreenPipelineKey>> result;
    for (const auto &recipe : nlohmann::json::parse(document)) {
        FullscreenPipelineKey key;
        key.shaderName = recipe.at("shader").get<std::string>();
        const auto colors = recipe.at("colors").get<std::vector<rhi::PixelFormat>>();
        if (colors.empty() || colors.size() > key.colorFormats.size())
            throw std::runtime_error("Invalid startup graphics pipeline: " + key.shaderName);
        key.colorCount = static_cast<uint32_t>(colors.size());
        std::copy(colors.begin(), colors.end(), key.colorFormats.begin());
        key.samples = recipe.at("samples").get<rhi::SampleCount>();
        key.depthFormat = recipe.at("depth").get<rhi::PixelFormat>();
        key.depth = {recipe.at("depth_test").get<bool>(), recipe.at("depth_write").get<bool>(),
                     recipe.at("compare").get<rhi::CompareFunction>()};
        key.alphaBlend = recipe.at("blend").get<bool>();
        key.colorWriteMask = recipe.at("write_mask").get<uint8_t>();
        key.useDynamicRendering = true;
        result.emplace_back(recipe.at("id").get<uint32_t>(), std::move(key));
    }
    return result;
}
} // namespace infernux
