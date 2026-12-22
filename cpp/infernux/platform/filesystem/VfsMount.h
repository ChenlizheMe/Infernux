#pragma once

#include "InxPack.h"
#include "core/FoundationApi.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux::vfs
{

struct VfsEntryStat
{
    std::string virtualPath;
    std::string mountId;
    uint64_t rawBytes = 0;
    uint64_t storedBytes = 0;
    uint64_t archiveFileOffset = 0;
    uint32_t alignment = 1;
    bool compressed = false;
    bool memoryMapped = false;
};

struct VfsMappedSlice
{
    const uint8_t *data = nullptr;
    size_t bytes = 0;
    std::shared_ptr<const void> lifetimeOwner;

    [[nodiscard]] bool Valid() const noexcept
    {
        return data != nullptr || bytes == 0;
    }
};

/// An opened entry retains the exact mount generation across unmount/replacement.
struct INFERNUX_FOUNDATION_API VfsOpenedFile
{
    std::shared_ptr<const class IVfsMount> mount;
    std::string relativePath;
    VfsEntryStat stat;
    uint64_t generation = 0;

    size_t ReadRange(uint64_t offset, uint8_t *destination, size_t length) const;
};

class INFERNUX_FOUNDATION_API IVfsMount
{
  public:
    virtual ~IVfsMount() = default;

    [[nodiscard]] virtual const std::string &GetMountId() const noexcept = 0;
    [[nodiscard]] virtual const std::string &GetMountPoint() const noexcept = 0;
    [[nodiscard]] virtual int GetPriority() const noexcept = 0;

    [[nodiscard]] virtual bool Contains(const std::string &relativePath) const = 0;
    [[nodiscard]] virtual std::optional<VfsEntryStat> Stat(const std::string &relativePath) const = 0;
    [[nodiscard]] virtual std::vector<std::string> ListEntries(const std::string &prefix = {}) const = 0;

    /// Read [offset, offset + length) of virtual entry into caller-supplied buffer without full extraction.
    virtual size_t ReadRange(const std::string &relativePath, uint64_t offset, uint8_t *destination,
                             size_t length) const = 0;

    /// Return a zero-copy read-only mapped slice if backed by an uncompressed mmap'd archive, else std::nullopt.
    [[nodiscard]] virtual std::optional<VfsMappedSlice> TryMapSlice(const std::string &relativePath, uint64_t offset,
                                                                    size_t length) const
    {
        (void)relativePath;
        (void)offset;
        (void)length;
        return std::nullopt;
    }
};

class INFERNUX_FOUNDATION_API LooseFileVfsMount final : public IVfsMount
{
  public:
    LooseFileVfsMount(std::string mountId, std::string mountPoint, std::filesystem::path hostRoot, int priority = 0);
    ~LooseFileVfsMount() override = default;

    [[nodiscard]] const std::string &GetMountId() const noexcept override
    {
        return m_mountId;
    }
    [[nodiscard]] const std::string &GetMountPoint() const noexcept override
    {
        return m_mountPoint;
    }
    [[nodiscard]] int GetPriority() const noexcept override
    {
        return m_priority;
    }

    [[nodiscard]] bool Contains(const std::string &relativePath) const override;
    [[nodiscard]] std::optional<VfsEntryStat> Stat(const std::string &relativePath) const override;
    [[nodiscard]] std::vector<std::string> ListEntries(const std::string &prefix = {}) const override;
    size_t ReadRange(const std::string &relativePath, uint64_t offset, uint8_t *destination,
                     size_t length) const override;

  private:
    [[nodiscard]] std::optional<std::filesystem::path> ResolveSafeHostPath(const std::string &relativePath) const;

    std::string m_mountId;
    std::string m_mountPoint;
    std::filesystem::path m_hostRoot;
    int m_priority = 0;
};

class INFERNUX_FOUNDATION_API InxPackVfsMount final : public IVfsMount,
                                                      public std::enable_shared_from_this<InxPackVfsMount>
{
  public:
    InxPackVfsMount(std::string mountId, std::string mountPoint, const std::filesystem::path &archivePath,
                    int priority = 0, bool enableMemoryMap = true);
    ~InxPackVfsMount() override;

    [[nodiscard]] const std::string &GetMountId() const noexcept override
    {
        return m_mountId;
    }
    [[nodiscard]] const std::string &GetMountPoint() const noexcept override
    {
        return m_mountPoint;
    }
    [[nodiscard]] int GetPriority() const noexcept override
    {
        return m_priority;
    }

    [[nodiscard]] const inxpack::Manifest &GetManifest() const noexcept
    {
        return m_manifest;
    }
    [[nodiscard]] uint64_t GetAbsolutePayloadOffset() const noexcept
    {
        return m_absolutePayloadOffset;
    }
    [[nodiscard]] bool IsMemoryMapped() const noexcept;
    void Materialize(const std::string &relativePath, const std::filesystem::path &destination) const;

    [[nodiscard]] bool Contains(const std::string &relativePath) const override;
    [[nodiscard]] std::optional<VfsEntryStat> Stat(const std::string &relativePath) const override;
    [[nodiscard]] std::vector<std::string> ListEntries(const std::string &prefix = {}) const override;
    size_t ReadRange(const std::string &relativePath, uint64_t offset, uint8_t *destination,
                     size_t length) const override;
    [[nodiscard]] std::optional<VfsMappedSlice> TryMapSlice(const std::string &relativePath, uint64_t offset,
                                                            size_t length) const override;

  private:
    size_t ReadCompressedRange(const inxpack::Entry &entry, uint64_t offset, size_t length,
                               const std::function<void(const uint8_t *, size_t)> &consume) const;
    struct Impl;
    std::string m_mountId;
    std::string m_mountPoint;
    std::filesystem::path m_archivePath;
    int m_priority = 0;
    inxpack::Manifest m_manifest;
    uint64_t m_absolutePayloadOffset = 0;
    std::unordered_map<std::string, size_t> m_entryIndex;
    std::shared_ptr<Impl> m_impl;
};

class INFERNUX_FOUNDATION_API VfsRegistry
{
  public:
    VfsRegistry() = default;
    ~VfsRegistry() = default;

    static VfsRegistry &Instance();

    std::string MountLooseDirectory(const std::string &mountPoint, const std::filesystem::path &hostRoot,
                                    int priority = 0, std::string mountId = {});
    std::string MountInxPack(const std::string &mountPoint, const std::filesystem::path &archivePath, int priority = 0,
                             bool enableMemoryMap = true, std::string mountId = {});
    bool Unmount(const std::string &mountId);
    void Clear();

    [[nodiscard]] bool Exists(const std::string &virtualPath) const;
    [[nodiscard]] std::optional<VfsEntryStat> Stat(const std::string &virtualPath) const;
    [[nodiscard]] std::optional<VfsOpenedFile> Open(const std::string &virtualPath) const;
    [[nodiscard]] std::vector<std::string> ListEntries(const std::string &virtualPrefix = {}) const;

    size_t ReadRange(const std::string &virtualPath, uint64_t offset, uint8_t *destination, size_t length) const;
    [[nodiscard]] std::vector<uint8_t> ReadAll(const std::string &virtualPath) const;
    void Materialize(const std::string &virtualPath, const std::filesystem::path &destination) const;
    [[nodiscard]] std::optional<VfsMappedSlice> TryMapSlice(const std::string &virtualPath, uint64_t offset,
                                                            size_t length) const;

  private:
    struct MountRecord
    {
        std::shared_ptr<IVfsMount> mount;
        uint64_t mountSerial = 0;
    };

    [[nodiscard]] static std::string NormalizeMountPoint(const std::string &mountPoint);
    [[nodiscard]] static std::string NormalizeVirtualPath(const std::string &virtualPath);
    [[nodiscard]] static bool MatchMountPrefix(const std::string &normalizedVirtual, const std::string &mountPoint,
                                               std::string &outRelative);

    mutable std::shared_mutex m_mutex;
    std::vector<MountRecord> m_mounts;
    uint64_t m_nextSerial = 1;
};

} // namespace infernux::vfs
