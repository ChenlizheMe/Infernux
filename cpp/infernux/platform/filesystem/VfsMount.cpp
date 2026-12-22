#include "VfsMount.h"
#include "AtomicFile.h"
#include "InxPath.h"
#include "NativeFilePath.h"

#define ZSTD_STATIC_LINKING_ONLY
#include "InxPackBlocks.h"
#include <zstd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace infernux::vfs
{

namespace
{

std::string NormalizeRelativeVfsPath(const std::string &raw, bool allowHostRoot = false)
{
    std::string clean = NormalizePortablePath(raw);
    while (!clean.empty() && clean.front() == '/')
        clean.erase(clean.begin());
    while (!clean.empty() && clean.back() == '/')
        clean.pop_back();
    if (clean.empty())
        return {};
    // Registry mount points may use an absolute host pathname as a logical
    // namespace. Archive entry names still forbid drives and schemes.
    const bool hostDrive = allowHostRoot && clean.size() >= 3 && clean[1] == ':' && clean[2] == '/' &&
                           ((clean[0] >= 'A' && clean[0] <= 'Z') || (clean[0] >= 'a' && clean[0] <= 'z'));
    if (clean.find(':', hostDrive ? 2 : 0) != std::string::npos)
        throw std::invalid_argument("VFS relative path must not contain a drive or scheme: " + raw);
    size_t start = 0;
    while (start <= clean.size()) {
        const size_t slash = clean.find('/', start);
        const std::string_view part =
            std::string_view(clean).substr(start, slash == std::string::npos ? std::string::npos : slash - start);
        if (part.empty() || part == "." || part == "..")
            throw std::invalid_argument("VFS path contains invalid traversal segment: " + raw);
        if (slash == std::string::npos)
            break;
        start = slash + 1;
    }
    return clean;
}

void ReadOsFileRange(
#ifdef _WIN32
    HANDLE handle,
#else
    int fd,
#endif
    uint64_t fileOffset, uint8_t *dst, size_t length, const std::string &contextPath)
{
    size_t totalRead = 0;
    while (totalRead < length) {
        const uint64_t curOffset = fileOffset + totalRead;
        const size_t chunk = length - totalRead;
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(curOffset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>((curOffset >> 32) & 0xFFFFFFFFULL);
        const DWORD toRead = static_cast<DWORD>(std::min<size_t>(chunk, 64u * 1024u * 1024u));
        DWORD got = 0;
        if (!::ReadFile(handle, dst + totalRead, toRead, &got, &ov)) {
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "VFS ReadRange failed on " + contextPath);
        }
        if (got == 0)
            throw std::runtime_error("VFS ReadRange hit unexpected EOF on " + contextPath);
        totalRead += got;
#else
        const ssize_t got = ::pread(fd, dst + totalRead, chunk, static_cast<off_t>(curOffset));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            throw std::system_error(errno, std::generic_category(), "VFS ReadRange failed on " + contextPath);
        }
        if (got == 0)
            throw std::runtime_error("VFS ReadRange hit unexpected EOF on " + contextPath);
        totalRead += static_cast<size_t>(got);
#endif
    }
}

} // namespace

// =============================================================================
// LooseFileVfsMount
// =============================================================================

LooseFileVfsMount::LooseFileVfsMount(std::string mountId, std::string mountPoint, std::filesystem::path hostRoot,
                                     int priority)
    : m_mountId(std::move(mountId)), m_mountPoint(std::move(mountPoint)),
      m_hostRoot(std::filesystem::weakly_canonical(std::filesystem::absolute(hostRoot))), m_priority(priority)
{
    if (!std::filesystem::is_directory(m_hostRoot))
        throw std::invalid_argument("LooseFileVfsMount root does not exist or is not a directory: " +
                                    FromFsPath(m_hostRoot));
}

std::optional<std::filesystem::path> LooseFileVfsMount::ResolveSafeHostPath(const std::string &relativePath) const
{
    const std::string rel = NormalizeRelativeVfsPath(relativePath);
    if (rel.empty())
        return std::nullopt;
    std::filesystem::path candidate = m_hostRoot;
    size_t start = 0;
    while (start <= rel.size()) {
        const size_t slash = rel.find('/', start);
        const std::string seg = rel.substr(start, slash == std::string::npos ? std::string::npos : slash - start);
        candidate /= ToFsPath(seg);
        std::error_code ec;
        if (std::filesystem::is_symlink(candidate, ec))
            return std::nullopt;
        if (slash == std::string::npos)
            break;
        start = slash + 1;
    }
    return candidate;
}

bool LooseFileVfsMount::Contains(const std::string &relativePath) const
{
    const auto resolved = ResolveSafeHostPath(relativePath);
    if (!resolved)
        return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(*resolved, ec);
}

std::optional<VfsEntryStat> LooseFileVfsMount::Stat(const std::string &relativePath) const
{
    const auto resolved = ResolveSafeHostPath(relativePath);
    if (!resolved)
        return std::nullopt;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(*resolved, ec))
        return std::nullopt;
    const uint64_t sz = std::filesystem::file_size(*resolved, ec);
    if (ec)
        return std::nullopt;
    VfsEntryStat stat;
    stat.virtualPath = m_mountPoint.empty() ? NormalizeRelativeVfsPath(relativePath)
                                            : (m_mountPoint + "/" + NormalizeRelativeVfsPath(relativePath));
    stat.mountId = m_mountId;
    stat.rawBytes = sz;
    stat.storedBytes = sz;
    stat.archiveFileOffset = 0;
    stat.alignment = 4096u;
    stat.compressed = false;
    stat.memoryMapped = false;
    return stat;
}

std::vector<std::string> LooseFileVfsMount::ListEntries(const std::string &prefix) const
{
    const std::string normPrefix = prefix.empty() ? std::string{} : NormalizeRelativeVfsPath(prefix);
    std::vector<std::string> results;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(m_hostRoot, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_symlink(ec) || !it->is_regular_file(ec))
            continue;
        auto relPath = std::filesystem::relative(it->path(), m_hostRoot, ec);
        if (ec)
            continue;
        std::string portable = NormalizePortablePath(FromFsPath(relPath));
        if (!normPrefix.empty() && portable.compare(0, normPrefix.size(), normPrefix) != 0)
            continue;
        results.push_back(std::move(portable));
    }
    std::sort(results.begin(), results.end());
    return results;
}

size_t LooseFileVfsMount::ReadRange(const std::string &relativePath, uint64_t offset, uint8_t *destination,
                                    size_t length) const
{
    const auto resolved = ResolveSafeHostPath(relativePath);
    if (!resolved)
        throw std::runtime_error("VFS loose file not found: " + relativePath);
#ifdef _WIN32
    HANDLE handle = ::CreateFileW(NativeFilePath(*resolved).c_str(), GENERIC_READ,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                "VFS cannot open loose file: " + FromFsPath(*resolved));
    LARGE_INTEGER fileSz{};
    if (!::GetFileSizeEx(handle, &fileSz)) {
        ::CloseHandle(handle);
        throw std::runtime_error("VFS cannot stat loose file: " + FromFsPath(*resolved));
    }
    const uint64_t totalSize = static_cast<uint64_t>(fileSz.QuadPart);
    if (offset > totalSize) {
        ::CloseHandle(handle);
        throw std::out_of_range("VFS ReadRange offset exceeds file size");
    }
    const size_t toRead = static_cast<size_t>(std::min<uint64_t>(length, totalSize - offset));
    try {
        if (toRead > 0)
            ReadOsFileRange(handle, offset, destination, toRead, FromFsPath(*resolved));
    } catch (...) {
        ::CloseHandle(handle);
        throw;
    }
    ::CloseHandle(handle);
    return toRead;
#else
    const int fd = ::open(resolved->c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "VFS cannot open loose file: " + FromFsPath(*resolved));
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::system_error(errno, std::generic_category(), "VFS cannot stat loose file");
    }
    const uint64_t totalSize = static_cast<uint64_t>(st.st_size);
    if (offset > totalSize) {
        ::close(fd);
        throw std::out_of_range("VFS ReadRange offset exceeds file size");
    }
    const size_t toRead = static_cast<size_t>(std::min<uint64_t>(length, totalSize - offset));
    try {
        if (toRead > 0)
            ReadOsFileRange(fd, offset, destination, toRead, FromFsPath(*resolved));
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return toRead;
#endif
}

// =============================================================================
// InxPackVfsMount (Zero-Extraction Ranged IO + Read-Only Memory Map)
// =============================================================================

struct InxPackVfsMount::Impl
{
    std::unique_ptr<FileInput> input;
#ifdef _WIN32
    HANDLE mappingHandle = nullptr;
#endif
    const uint8_t *mappedBase = nullptr;
    uint64_t fileBytes = 0;

    void Read(uint64_t offset, uint8_t *destination, size_t bytes, const std::string &path) const
    {
        if (input->IsVirtual()) {
            input->ReadAt(offset, destination, bytes);
            return;
        }
        ReadOsFileRange(
#ifdef _WIN32
            input->NativeHandle(),
#else
            input->Descriptor(),
#endif
            offset, destination, bytes, path);
    }

    ~Impl()
    {
#ifdef _WIN32
        if (mappedBase != nullptr)
            ::UnmapViewOfFile(mappedBase);
        if (mappingHandle != nullptr)
            ::CloseHandle(mappingHandle);
#else
        if (mappedBase != nullptr)
            ::munmap(const_cast<uint8_t *>(mappedBase), static_cast<size_t>(fileBytes));
#endif
    }
};

InxPackVfsMount::InxPackVfsMount(std::string mountId, std::string mountPoint, const std::filesystem::path &archivePath,
                                 int priority, bool enableMemoryMap)
    : m_mountId(std::move(mountId)), m_mountPoint(std::move(mountPoint)), m_archivePath(archivePath),
      m_priority(priority), m_impl(std::make_shared<Impl>())
{
    // Parse and read the same open archive even if its name is replaced.
    m_impl->input = std::make_unique<FileInput>(archivePath, FileInput::Sharing::Snapshot);
    m_impl->fileBytes = m_impl->input->Size();
    auto layout = inxpack::InspectArchiveLayout(*m_impl->input, archivePath);
    m_manifest = std::move(layout.manifest);
    m_absolutePayloadOffset = layout.absolutePayloadOffset;

    m_entryIndex.reserve(m_manifest.entries.size());
    for (size_t i = 0; i < m_manifest.entries.size(); ++i) {
        m_entryIndex.emplace(m_manifest.entries[i].path, i);
    }

    if (m_impl->input->IsVirtual() || !enableMemoryMap || m_impl->fileBytes > std::numeric_limits<size_t>::max())
        return;

#ifdef _WIN32
    m_impl->mappingHandle = ::CreateFileMappingW(m_impl->input->NativeHandle(), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m_impl->mappingHandle != nullptr)
        m_impl->mappedBase =
            static_cast<const uint8_t *>(::MapViewOfFile(m_impl->mappingHandle, FILE_MAP_READ, 0, 0, 0));
#else
    void *view =
        ::mmap(nullptr, static_cast<size_t>(m_impl->fileBytes), PROT_READ, MAP_PRIVATE, m_impl->input->Descriptor(), 0);
    if (view != MAP_FAILED)
        m_impl->mappedBase = static_cast<const uint8_t *>(view);
#endif
}

InxPackVfsMount::~InxPackVfsMount() = default;

bool InxPackVfsMount::IsMemoryMapped() const noexcept
{
    return m_impl && m_impl->mappedBase != nullptr;
}

bool InxPackVfsMount::Contains(const std::string &relativePath) const
{
    const std::string rel = NormalizeRelativeVfsPath(relativePath);
    return m_entryIndex.find(rel) != m_entryIndex.end();
}

std::optional<VfsEntryStat> InxPackVfsMount::Stat(const std::string &relativePath) const
{
    const std::string rel = NormalizeRelativeVfsPath(relativePath);
    const auto it = m_entryIndex.find(rel);
    if (it == m_entryIndex.end())
        return std::nullopt;
    const auto &entry = m_manifest.entries[it->second];
    VfsEntryStat stat;
    stat.virtualPath = m_mountPoint.empty() ? entry.path : (m_mountPoint + "/" + entry.path);
    stat.mountId = m_mountId;
    stat.rawBytes = entry.rawBytes;
    stat.storedBytes = entry.storedBytes;
    stat.archiveFileOffset = m_absolutePayloadOffset + entry.offset;
    stat.alignment = entry.alignment;
    stat.compressed = (entry.codec != inxpack::Codec::Store);
    stat.memoryMapped = (!stat.compressed && IsMemoryMapped());
    return stat;
}

std::vector<std::string> InxPackVfsMount::ListEntries(const std::string &prefix) const
{
    const std::string normPrefix = prefix.empty() ? std::string{} : NormalizeRelativeVfsPath(prefix);
    std::vector<std::string> out;
    out.reserve(m_manifest.entries.size());
    for (const auto &entry : m_manifest.entries) {
        if (!normPrefix.empty() && entry.path.compare(0, normPrefix.size(), normPrefix) != 0)
            continue;
        out.push_back(entry.path);
    }
    return out;
}

std::optional<VfsMappedSlice> InxPackVfsMount::TryMapSlice(const std::string &relativePath, uint64_t offset,
                                                           size_t length) const
{
    if (!IsMemoryMapped())
        return std::nullopt;
    const std::string rel = NormalizeRelativeVfsPath(relativePath);
    const auto it = m_entryIndex.find(rel);
    if (it == m_entryIndex.end())
        return std::nullopt;
    const auto &entry = m_manifest.entries[it->second];
    if (entry.codec != inxpack::Codec::Store)
        return std::nullopt;
    if (offset > entry.rawBytes)
        throw std::out_of_range("InxPackVfsMount TryMapSlice offset exceeds entry rawBytes");
    const size_t clamped = static_cast<size_t>(std::min<uint64_t>(length, entry.rawBytes - offset));
    const uint64_t absOffset = m_absolutePayloadOffset + entry.offset + offset;
    VfsMappedSlice slice;
    slice.data = m_impl->mappedBase + absOffset;
    slice.bytes = clamped;
    slice.lifetimeOwner = m_impl;
    return slice;
}

size_t InxPackVfsMount::ReadRange(const std::string &relativePath, uint64_t offset, uint8_t *destination,
                                  size_t length) const
{
    const std::string rel = NormalizeRelativeVfsPath(relativePath);
    const auto it = m_entryIndex.find(rel);
    if (it == m_entryIndex.end())
        throw std::runtime_error("VFS entry not found in InxPack: " + relativePath);
    const auto &entry = m_manifest.entries[it->second];
    if (offset > entry.rawBytes)
        throw std::out_of_range("VFS ReadRange offset exceeds entry rawBytes: " + relativePath);
    const size_t toRead = static_cast<size_t>(std::min<uint64_t>(length, entry.rawBytes - offset));
    if (toRead == 0)
        return 0;

    const uint64_t entryAbsStart = m_absolutePayloadOffset + entry.offset;
    if (entry.codec == inxpack::Codec::Store) {
        if (IsMemoryMapped()) {
            std::memcpy(destination, m_impl->mappedBase + entryAbsStart + offset, toRead);
            return toRead;
        }
        m_impl->Read(entryAbsStart + offset, destination, toRead, FromFsPath(m_archivePath));
        return toRead;
    }

    return ReadCompressedRange(entry, offset, toRead, [&destination](const uint8_t *data, size_t count) {
        std::memcpy(destination, data, count);
        destination += count;
    });
}

size_t InxPackVfsMount::ReadCompressedRange(const inxpack::Entry &entry, uint64_t offset, size_t length,
                                            const std::function<void(const uint8_t *, size_t)> &consume) const
{
    constexpr size_t kChunk = 64u * 1024u;
    const uint64_t entryAbsStart = m_absolutePayloadOffset + entry.offset;
    const auto archiveName = FromFsPath(m_archivePath);
    if (inxpack::blocks::Indexed(entry.codec)) {
        // A stream often reads a small header and many adjacent audio packets.
        // Keep at most one decoded block per reader thread, without pinning its mount.
        struct BlockCache
        {
            std::weak_ptr<Impl> owner;
            const inxpack::Entry *source = nullptr;
            size_t block = SIZE_MAX;
            std::vector<uint64_t> offsets;
            std::vector<uint8_t> encoded, decoded, scratch;
        };
        // A virtual input may read through another pack on the same thread.
        // Its parent must not reuse (and resize) the child's destination.
        static thread_local BlockCache physical;
        BlockCache nested;
        auto &cache = m_impl->input->IsVirtual() ? nested : physical;
        if (cache.owner.lock() != m_impl || cache.source != &entry) {
            cache.owner.reset();
            cache.block = SIZE_MAX;
            const auto tableBytes = inxpack::blocks::IndexSize(entry.rawBytes);
            cache.offsets.resize(tableBytes / sizeof(uint64_t));
            const auto table = entryAbsStart + entry.storedBytes - tableBytes;
            auto *data = reinterpret_cast<uint8_t *>(cache.offsets.data());
            if (IsMemoryMapped())
                std::memcpy(data, m_impl->mappedBase + table, tableBytes);
            else
                m_impl->Read(table, data, tableBytes, archiveName);
            inxpack::blocks::ValidateIndex(entry, cache.offsets);
            cache.source = &entry;
            cache.owner = m_impl;
        }
        size_t copied = 0;
        while (copied < length) {
            const auto block = static_cast<size_t>(offset / inxpack::blocks::Bytes);
            if (cache.block != block) {
                cache.block = SIZE_MAX;
                const auto start = entryAbsStart + cache.offsets[block];
                const auto size = static_cast<size_t>(cache.offsets[block + 1] - cache.offsets[block]);
                const uint8_t *data = nullptr;
                if (IsMemoryMapped()) {
                    data = m_impl->mappedBase + start;
                } else {
                    cache.encoded.resize(size);
                    m_impl->Read(start, cache.encoded.data(), size, archiveName);
                    data = cache.encoded.data();
                }
                inxpack::blocks::Decode(entry, data, size, inxpack::blocks::RawSize(entry, block), cache.decoded,
                                        cache.scratch);
                cache.block = block;
            }
            const auto within = static_cast<size_t>(offset % inxpack::blocks::Bytes);
            const auto count = std::min(length - copied, cache.decoded.size() - within);
            consume(cache.decoded.data() + within, count);
            copied += count;
            offset += count;
        }
        return copied;
    }
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
    if (!dctx)
        throw std::runtime_error("InxPackVfsMount failed to allocate ZSTD_DCtx");

    std::vector<uint8_t> inBuf;
    std::vector<uint8_t> scratchOut(ZSTD_DStreamOutSize());
    uint64_t compRead = 0;
    uint64_t rawDecoded = 0;
    const uint64_t targetEnd = offset + length;
    const bool readToEnd = targetEnd == entry.rawBytes;
    size_t dstWritten = 0;
    bool complete = false;

    while ((dstWritten < length || readToEnd) && compRead < entry.storedBytes) {
        const size_t pull = static_cast<size_t>(std::min<uint64_t>(kChunk, entry.storedBytes - compRead));
        const uint8_t *srcPtr = nullptr;
        if (IsMemoryMapped()) {
            srcPtr = m_impl->mappedBase + entryAbsStart + compRead;
        } else {
            inBuf.resize(pull);
            m_impl->Read(entryAbsStart + compRead, inBuf.data(), pull, archiveName);
            srcPtr = inBuf.data();
        }
        compRead += pull;

        ZSTD_inBuffer zin{srcPtr, pull, 0};
        size_t decoded = 0;
        do {
            ZSTD_outBuffer zout{scratchOut.data(), scratchOut.size(), 0};
            const auto previousInput = zin.pos;
            const size_t ret = ZSTD_decompressStream(dctx.get(), &zout, &zin);
            if (ZSTD_isError(ret)) {
                throw std::runtime_error(std::string("InxPackVfsMount Zstd decode failed: ") + ZSTD_getErrorName(ret));
            }
            decoded = zout.pos;
            if (decoded > entry.rawBytes - rawDecoded)
                throw std::runtime_error("InxPackVfsMount decoded size exceeds entry: " + entry.path);
            if (decoded > 0) {
                const uint64_t chunkStart = rawDecoded;
                const uint64_t chunkEnd = rawDecoded + zout.pos;
                rawDecoded = chunkEnd;
                if (chunkEnd > offset && chunkStart < targetEnd) {
                    const uint64_t copyBegin = std::max<uint64_t>(offset, chunkStart);
                    const uint64_t copyEnd = std::min<uint64_t>(targetEnd, chunkEnd);
                    const size_t n = static_cast<size_t>(copyEnd - copyBegin);
                    consume(scratchOut.data() + (copyBegin - chunkStart), n);
                    dstWritten += n;
                }
            }
            // Partial reads may finish before the frame's tail. Reading through
            // raw EOF (also ReadAll/Materialize) must consume every encoded byte
            // and finish the final frame, as the normal InxPack reader does.
            complete = ret == 0 && compRead == entry.storedBytes && zin.pos == zin.size;
            if (complete)
                break;
            if (zin.pos == previousInput && !decoded)
                throw std::runtime_error("InxPackVfsMount compressed stream made no progress: " + entry.path);
        } while ((dstWritten < length || readToEnd) &&
                 (zin.pos < zin.size || (compRead == entry.storedBytes && decoded == scratchOut.size())));
        if (complete)
            break;
    }
    if (dstWritten != length || (readToEnd && (!complete || rawDecoded != entry.rawBytes)))
        throw std::runtime_error("InxPackVfsMount truncated compressed stream for " + entry.path);
    return dstWritten;
}

void InxPackVfsMount::Materialize(const std::string &relativePath, const std::filesystem::path &destination) const
{
    const auto it = m_entryIndex.find(NormalizeRelativeVfsPath(relativePath));
    if (it == m_entryIndex.end())
        throw std::runtime_error("VFS entry not found in InxPack: " + relativePath);
    const auto &entry = m_manifest.entries[it->second];
    if (entry.rawBytes > std::numeric_limits<size_t>::max())
        throw std::overflow_error("VFS entry exceeds the addressable size: " + entry.path);

    AtomicWriteOptions options;
    options.mode = FileWriteMode::Create;
    AtomicFileWriter writer(FromFsPath(destination), options);
    const auto append = [&writer](const uint8_t *data, size_t count) {
        writer.Append(std::string_view(reinterpret_cast<const char *>(data), count));
    };
    if (entry.codec != inxpack::Codec::Store) {
        ReadCompressedRange(entry, 0, static_cast<size_t>(entry.rawBytes), append);
    } else {
        constexpr size_t blockBytes = 1024u * 1024u;
        const auto archiveName = FromFsPath(m_archivePath);
        const auto payload = m_absolutePayloadOffset + entry.offset;
        std::vector<uint8_t> scratch;
        if (!IsMemoryMapped())
            scratch.resize(static_cast<size_t>(std::min<uint64_t>(blockBytes, entry.rawBytes)));
        for (uint64_t offset = 0; offset < entry.rawBytes;) {
            const auto bytes = static_cast<size_t>(std::min<uint64_t>(blockBytes, entry.rawBytes - offset));
            const auto at = payload + offset;
            if (IsMemoryMapped()) {
                append(m_impl->mappedBase + at, bytes);
            } else {
                m_impl->Read(at, scratch.data(), bytes, archiveName);
                append(scratch.data(), bytes);
            }
            offset += bytes;
        }
    }
    (void)writer.Publish();
}

// =============================================================================
// VfsRegistry
// =============================================================================

VfsRegistry &VfsRegistry::Instance()
{
    static VfsRegistry *instance = new VfsRegistry();
    return *instance;
}

std::string VfsRegistry::NormalizeMountPoint(const std::string &mountPoint)
{
    if (mountPoint.empty() || mountPoint == "/")
        return {};
    return NormalizeRelativeVfsPath(mountPoint, true);
}

std::string VfsRegistry::NormalizeVirtualPath(const std::string &virtualPath)
{
    return NormalizeRelativeVfsPath(virtualPath, true);
}

bool VfsRegistry::MatchMountPrefix(const std::string &normalizedVirtual, const std::string &mountPoint,
                                   std::string &outRelative)
{
    if (mountPoint.empty()) {
        outRelative = normalizedVirtual;
        return !outRelative.empty();
    }
    if (normalizedVirtual.size() <= mountPoint.size())
        return false;
    if (normalizedVirtual.compare(0, mountPoint.size(), mountPoint) != 0 || normalizedVirtual[mountPoint.size()] != '/')
        return false;
    outRelative = normalizedVirtual.substr(mountPoint.size() + 1);
    return !outRelative.empty();
}

std::string VfsRegistry::MountLooseDirectory(const std::string &mountPoint, const std::filesystem::path &hostRoot,
                                             int priority, std::string mountId)
{
    const std::string normMount = NormalizeMountPoint(mountPoint);
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    const uint64_t serial = m_nextSerial++;
    if (mountId.empty())
        mountId = "loose-" + std::to_string(serial);
    auto mount = std::make_shared<LooseFileVfsMount>(mountId, normMount, hostRoot, priority);
    m_mounts.erase(std::remove_if(m_mounts.begin(), m_mounts.end(),
                                  [&](const MountRecord &r) { return r.mount->GetMountId() == mountId; }),
                   m_mounts.end());
    m_mounts.push_back({std::move(mount), serial});
    std::sort(m_mounts.begin(), m_mounts.end(), [](const MountRecord &a, const MountRecord &b) {
        if (a.mount->GetPriority() != b.mount->GetPriority())
            return a.mount->GetPriority() > b.mount->GetPriority();
        return a.mountSerial > b.mountSerial;
    });
    return mountId;
}

std::string VfsRegistry::MountInxPack(const std::string &mountPoint, const std::filesystem::path &archivePath,
                                      int priority, bool enableMemoryMap, std::string mountId)
{
    const std::string normMount = NormalizeMountPoint(mountPoint);
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    const uint64_t serial = m_nextSerial++;
    if (mountId.empty())
        mountId = "inxpack-" + std::to_string(serial);
    // Parsing may open a FileInput, which also consults this registry.
    lock.unlock();
    auto mount = std::make_shared<InxPackVfsMount>(mountId, normMount, archivePath, priority, enableMemoryMap);
    lock.lock();
    // A slower earlier parse must not replace a newer mount with the same id.
    if (std::any_of(m_mounts.begin(), m_mounts.end(), [&](const MountRecord &record) {
            return record.mount->GetMountId() == mountId && record.mountSerial > serial;
        }))
        return mountId;
    m_mounts.erase(std::remove_if(m_mounts.begin(), m_mounts.end(),
                                  [&](const MountRecord &r) { return r.mount->GetMountId() == mountId; }),
                   m_mounts.end());
    m_mounts.push_back({std::move(mount), serial});
    std::sort(m_mounts.begin(), m_mounts.end(), [](const MountRecord &a, const MountRecord &b) {
        if (a.mount->GetPriority() != b.mount->GetPriority())
            return a.mount->GetPriority() > b.mount->GetPriority();
        return a.mountSerial > b.mountSerial;
    });
    return mountId;
}

bool VfsRegistry::Unmount(const std::string &mountId)
{
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    const auto before = m_mounts.size();
    m_mounts.erase(std::remove_if(m_mounts.begin(), m_mounts.end(),
                                  [&](const MountRecord &r) { return r.mount->GetMountId() == mountId; }),
                   m_mounts.end());
    return m_mounts.size() != before;
}

void VfsRegistry::Clear()
{
    std::unique_lock<std::shared_mutex> lock(m_mutex);
    m_mounts.clear();
}

bool VfsRegistry::Exists(const std::string &virtualPath) const
{
    const std::string norm = NormalizeVirtualPath(virtualPath);
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    std::string rel;
    for (const auto &rec : m_mounts) {
        if (MatchMountPrefix(norm, rec.mount->GetMountPoint(), rel) && rec.mount->Contains(rel))
            return true;
    }
    return false;
}

std::optional<VfsEntryStat> VfsRegistry::Stat(const std::string &virtualPath) const
{
    const std::string norm = NormalizeVirtualPath(virtualPath);
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    std::string rel;
    for (const auto &rec : m_mounts) {
        if (MatchMountPrefix(norm, rec.mount->GetMountPoint(), rel)) {
            if (auto st = rec.mount->Stat(rel))
                return st;
        }
    }
    return std::nullopt;
}

size_t VfsOpenedFile::ReadRange(uint64_t offset, uint8_t *destination, size_t length) const
{
    return mount->ReadRange(relativePath, offset, destination, length);
}

std::optional<VfsOpenedFile> VfsRegistry::Open(const std::string &virtualPath) const
{
    const auto normalized = NormalizeVirtualPath(virtualPath);
    std::shared_lock lock(m_mutex);
    std::string relative;
    for (const auto &record : m_mounts) {
        if (MatchMountPrefix(normalized, record.mount->GetMountPoint(), relative)) {
            if (auto stat = record.mount->Stat(relative))
                return VfsOpenedFile{record.mount, relative, std::move(*stat), record.mountSerial};
        }
    }
    return std::nullopt;
}

std::vector<std::string> VfsRegistry::ListEntries(const std::string &virtualPrefix) const
{
    const std::string normPrefix = virtualPrefix.empty() ? std::string{} : NormalizeVirtualPath(virtualPrefix);
    std::shared_lock<std::shared_mutex> lock(m_mutex);
    std::set<std::string> unique;
    for (const auto &rec : m_mounts) {
        const auto &mp = rec.mount->GetMountPoint();
        for (const auto &rel : rec.mount->ListEntries()) {
            const std::string full = mp.empty() ? rel : (mp + "/" + rel);
            if (normPrefix.empty() || full.compare(0, normPrefix.size(), normPrefix) == 0)
                unique.insert(full);
        }
    }
    return std::vector<std::string>(unique.begin(), unique.end());
}

size_t VfsRegistry::ReadRange(const std::string &virtualPath, uint64_t offset, uint8_t *destination,
                              size_t length) const
{
    const std::string norm = NormalizeVirtualPath(virtualPath);
    std::shared_ptr<IVfsMount> targetMount;
    std::string targetRel;
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        std::string rel;
        for (const auto &rec : m_mounts) {
            if (MatchMountPrefix(norm, rec.mount->GetMountPoint(), rel) && rec.mount->Contains(rel)) {
                targetMount = rec.mount;
                targetRel = rel;
                break;
            }
        }
    }
    if (!targetMount)
        throw std::runtime_error("VFS path not found across mounted filesystems: " + virtualPath);
    return targetMount->ReadRange(targetRel, offset, destination, length);
}

std::vector<uint8_t> VfsRegistry::ReadAll(const std::string &virtualPath) const
{
    const auto file = Open(virtualPath);
    if (!file)
        throw std::runtime_error("VFS path not found: " + virtualPath);
    if (file->stat.rawBytes > std::numeric_limits<size_t>::max())
        throw std::overflow_error("VFS file exceeds the addressable size: " + virtualPath);
    std::vector<uint8_t> buf(static_cast<size_t>(file->stat.rawBytes));
    if (!buf.empty() && file->ReadRange(0, buf.data(), buf.size()) != buf.size())
        throw std::runtime_error("VFS file ended before the requested range: " + virtualPath);
    return buf;
}

void VfsRegistry::Materialize(const std::string &virtualPath, const std::filesystem::path &destination) const
{
    const auto file = Open(virtualPath);
    if (!file)
        throw std::runtime_error("VFS path not found: " + virtualPath);
    const auto archive = std::dynamic_pointer_cast<const InxPackVfsMount>(file->mount);
    if (!archive)
        throw std::runtime_error("VFS materialization requires an InxPack entry: " + virtualPath);
    archive->Materialize(file->relativePath, destination);
}

std::optional<VfsMappedSlice> VfsRegistry::TryMapSlice(const std::string &virtualPath, uint64_t offset,
                                                       size_t length) const
{
    const std::string norm = NormalizeVirtualPath(virtualPath);
    std::shared_ptr<IVfsMount> targetMount;
    std::string targetRel;
    {
        std::shared_lock<std::shared_mutex> lock(m_mutex);
        std::string rel;
        for (const auto &rec : m_mounts) {
            if (MatchMountPrefix(norm, rec.mount->GetMountPoint(), rel) && rec.mount->Contains(rel)) {
                targetMount = rec.mount;
                targetRel = rel;
                break;
            }
        }
    }
    if (!targetMount)
        return std::nullopt;
    return targetMount->TryMapSlice(targetRel, offset, length);
}

} // namespace infernux::vfs
