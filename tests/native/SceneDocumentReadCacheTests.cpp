#include <core/types/Guid.h>
#include <function/scene/SceneDocumentReadCache.h>
#include <platform/filesystem/AssetDocument.h>
#include <platform/filesystem/InxPath.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace infernux;

namespace
{
void Require(bool value, const char *message)
{
    if (!value)
        throw std::runtime_error(message);
}

void Write(const std::filesystem::path &path, const std::string &bytes)
{
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    Require(bool(stream), "cannot write test file");
}
} // namespace

int main()
{
    const auto root = std::filesystem::temp_directory_path() / ("infernux-scene-cache-" + GenerateGuid());
    std::filesystem::create_directories(root);
    try {
        const auto path = root / "scene.scene";
        const auto cachePath = path;
        SceneDocumentReadCache::Clear();
        const nlohmann::json original = {{"name", "Original"}};
        const std::vector<std::string> meshArtifactKeys{std::string(32, 'b'), std::string(32, 'a')};
        Write(path, original.dump());
        auto snapshot = ReadTextFileSnapshot(FromFsPath(path));
        {
            FileInput input(path);
            SceneDocumentReadCache cache(FromFsPath(cachePath), input, "{}");
            Require(!cache.Load(), "fresh scene unexpectedly hit cache");
            cache.Prepare(original, snapshot.state, meshArtifactKeys);
            cache.Publish();
            const auto hit = cache.Load();
            Require(hit && hit->document == original && hit->fileState == snapshot.state,
                    "cached projection lost source file state");
            Require(hit->meshArtifactKeys == meshArtifactKeys, "cached mesh artifact keys lost their traversal order");
            auto consumer = cache.Load();
            consumer->document["name"] = "Consumer-owned edit";
            consumer->meshArtifactKeys.clear();
            const auto unchanged = cache.Load();
            Require(unchanged && unchanged->document == original && unchanged->meshArtifactKeys == meshArtifactKeys,
                    "consumer mutation escaped into the shared cache");
            SceneDocumentReadCache changedImport(FromFsPath(cachePath), input, "{ }");
            Require(!changedImport.Load(), "changed imported mesh metadata reused old projection");
        }

        // Keep size and mtime. The opened-file change revision must distinguish this write.
        const auto modified = std::filesystem::last_write_time(path);
        const nlohmann::json edited = {{"name", "Modified"}};
        Require(edited.dump().size() == original.dump().size(), "fixture sizes differ");
        Write(path, edited.dump());
        std::filesystem::last_write_time(path, modified);
        {
            FileInput input(path);
            SceneDocumentReadCache cache(FromFsPath(cachePath), input, "{}");
            Require(!cache.Load(), "same-size same-mtime source edit reused old projection");
            snapshot = ReadTextFileSnapshot(FromFsPath(path));
            cache.Prepare(edited, snapshot.state, {});
            cache.Publish();
            const auto changed = cache.Load();
            Require(changed && changed->document == edited, "edited source was not cached");
        }

        std::string error;
        Require(bool(WriteTextFileAtomically(FromFsPath(path), edited.dump(), error)), "atomic source replace failed");
        std::filesystem::last_write_time(path, modified);
        {
            FileInput input(path);
            SceneDocumentReadCache cache(FromFsPath(cachePath), input, "{}");
            Require(!cache.Load(), "atomic replacement reused the old open-file identity");
            snapshot = ReadTextFileSnapshot(FromFsPath(path));
            cache.Prepare(edited, snapshot.state, {});
            cache.Publish();
            SceneDocumentReadCache second("second", input, "{}");
            second.Prepare(edited, snapshot.state, {});
            second.Publish();
            Require(cache.Load().has_value(), "second entry evicted the recent scene");
            SceneDocumentReadCache third("third", input, "{}");
            third.Prepare(edited, snapshot.state, {});
            third.Publish();
            Require(!second.Load() && cache.Load() && third.Load(), "two-entry LRU retention was not enforced");

            SceneDocumentReadCache stale("stale", input, "{}");
            stale.Prepare(edited, snapshot.state, {});
            SceneDocumentReadCache::Clear();
            stale.Publish();
            SceneDocumentReadCache afterClear("stale", input, "{}");
            Require(!afterClear.Load(), "an old engine producer republished after cache clear");

            // Bound the retained DOM before making a cache-owned copy.
            nlohmann::json oversized = {{"blob", std::string(64ull * 1024 * 1024, 'x')}};
            afterClear.Prepare(oversized, snapshot.state, {});
            afterClear.Publish();
            Require(!afterClear.Load(), "oversized parsed document entered the cache");
        }

        const auto large = root / "large.scene";
        {
            std::ofstream sparse(large, std::ios::binary);
            sparse.seekp(64ull * 1024 * 1024);
            sparse.put(' ');
        }
        {
            FileInput input(large);
            SceneDocumentReadCache cache(FromFsPath(root / "large.inxscene"), input, "{}");
            cache.Prepare(original, snapshot.state, {});
            cache.Publish();
            Require(!cache.Load(), "oversized source entered the document cache");
        }

        // Mount generation is part of the opened entry's revision. Cache no host files.
        const auto packed = EncodeAssetDocument(original);
        const auto archive = root / "first.inxpack";
        const inxpack::MemorySource memory{reinterpret_cast<const uint8_t *>(packed.data()), packed.size()};
        (void)inxpack::Write(archive, {{"main.inxdoc", memory}});
        auto &registry = vfs::VfsRegistry::Instance();
        const auto mount = registry.MountInxPack("scene-cache-test", archive);
        {
            FileInput input(ToFsPath("scene-cache-test/main.inxdoc"));
            Require(input.IsVirtual(), "archive entry did not use VFS");
            SceneDocumentReadCache cache(FromFsPath(root / "virtual.inxscene"), input, "{}");
            Require(!cache.Load(), "new Player source unexpectedly hit cache");
            cache.Prepare(original, ReadTextFileSnapshot("scene-cache-test/main.inxdoc").state, {});
            cache.Publish();
            Require(cache.Load() && cache.Load()->document == original, "cooked VFS projection was not reusable");
            Require(!std::filesystem::exists(root / "virtual.inxscene"), "Player source wrote into host Library");
            Require(ReadAssetDocument("scene-cache-test/main.inxdoc") == original, "cooked VFS document changed");
        }
        Require(registry.Unmount(mount), "cannot unmount test archive");
        const auto remount = registry.MountInxPack("scene-cache-test", archive);
        {
            FileInput input(ToFsPath("scene-cache-test/main.inxdoc"));
            SceneDocumentReadCache cache(FromFsPath(root / "virtual.inxscene"), input, "{}");
            Require(!cache.Load(), "new VFS mount reused the previous mount's projection");
        }
        Require(registry.Unmount(remount), "cannot unmount replacement test archive");
        SceneDocumentReadCache::Clear();
        std::filesystem::remove_all(root);
        std::cout << "SCENE_DOCUMENT_READ_CACHE_OK\n";
    } catch (const std::exception &error) {
        vfs::VfsRegistry::Instance().Clear();
        std::filesystem::remove_all(root);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
