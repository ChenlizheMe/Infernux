#include "SceneAssetSavePreparation.h"
#include "MeshRenderer.h"
#include "RuntimeWorld.h"
#include "Scene.h"

#include <filesystem>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <platform/filesystem/InxPath.h>
#include <unordered_map>

namespace infernux
{
void PrepareSceneAssetReferencesForSave(const Scene &scene)
{
    if (scene.IsPlaying())
        return;
    auto &registry = AssetRegistry::Instance();
    auto *database = registry.GetAssetDatabase();
    if (!database)
        return;
    const WorldExecutionScope scope(scene.GetRuntimeWorld());
    std::unordered_map<const InxMaterial *, std::shared_ptr<InxMaterial>> resolved;
    for (auto *object : scene.GetAllObjects()) {
        for (const auto &component : object->GetAllComponents()) {
            auto *renderer = dynamic_cast<MeshRenderer *>(component.get());
            if (!renderer)
                continue;
            const auto slots = renderer->GetMaterialRefs();
            for (uint32_t slot = 0; slot < slots.size(); ++slot) {
                if (slots[slot].HasGuid())
                    continue;
                const auto material = slots[slot].Get();
                if (!material || material->GetFilePath().empty())
                    continue;
                const auto [found, inserted] = resolved.emplace(material.get(), nullptr);
                if (inserted) {
                    const auto &path = material->GetFilePath();
                    // Model-local extracted values and unsaved instances are
                    // authored inline; only a real .mat source owns a GUID.
                    if (!std::filesystem::is_regular_file(ToFsPath(path)))
                        continue;
                    auto guid = database->GetGuidFromPath(path);
                    if (guid.empty()) {
                        if (database->IsRefreshPending())
                            database->CompletePendingRefresh();
                        guid = database->GetGuidFromPath(path);
                        if (guid.empty()) {
                            const auto imported = database->ImportAsset(path);
                            if (!imported.succeeded)
                                throw std::runtime_error("Scene material import failed: " + path + ": " +
                                                         imported.error);
                            guid = imported.guid;
                        }
                    }
                    const auto metadata = database->GetMetaByGuid(guid);
                    if (metadata->GetResourceType() != ResourceType::Material)
                        continue;
                    auto published = registry.LoadAsset<InxMaterial>(guid, ResourceType::Material);
                    // Preserve an independently edited value until its source
                    // is saved. Replacing it by a different file would lose edits.
                    if (published) {
                        auto sourceValue = published->SerializeDocument();
                        auto currentValue = material->SerializeDocument();
                        for (const auto *field : {"name", "builtin", "_shader_property_order"}) {
                            sourceValue.erase(field);
                            currentValue.erase(field);
                        }
                        if (sourceValue == currentValue)
                            found->second = std::move(published);
                    }
                }
                if (found->second)
                    renderer->SetMaterial(slot, found->second);
            }
        }
    }
}
} // namespace infernux
