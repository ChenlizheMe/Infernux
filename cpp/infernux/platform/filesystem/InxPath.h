#pragma once

#include "FileRevision.h"
#include "NativeFilePath.h"
#include "VfsMount.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <core/config/InxPlatform.h>
#ifndef INX_PLATFORM_WINDOWS
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace infernux
{
inline std::string FromFsPath(const std::filesystem::path &p);
#ifdef INX_PLATFORM_WINDOWS
inline std::pair<uint64_t, uint64_t> FileIdentity(HANDLE handle)
{
    BY_HANDLE_FILE_INFORMATION info{};
    if (!::GetFileInformationByHandle(handle, &info))
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                "Cannot identify file input");
    return {info.dwVolumeSerialNumber, (uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow};
}
#endif
} // namespace infernux
namespace infernux
{

/**
 * @brief Normalize a portable logical path by using forward slashes.
 */
inline std::string NormalizePortablePath(const std::string &path)
{
    std::string result = path;
    std::replace(result.begin(), result.end(), '\\', '/');
    return result;
}

/**
 * @brief Convert a UTF-8 string to a native filesystem path.
 *
 * Windows filesystem APIs receive a wide-character path.
 */
inline std::filesystem::path ToFsPath(const std::string &utf8Path)
{
#ifdef INX_PLATFORM_WINDOWS
    // Try strict UTF-8 conversion first; only fall
    // back to ACP if a legacy OS callback supplied non-UTF-8 narrow bytes.
    if (utf8Path.empty())
        return {};
    UINT codePage = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    int wlen = MultiByteToWideChar(codePage, flags, utf8Path.data(), static_cast<int>(utf8Path.size()), nullptr, 0);
    if (wlen <= 0) {
        codePage = CP_ACP;
        flags = 0;
        wlen = MultiByteToWideChar(codePage, flags, utf8Path.data(), static_cast<int>(utf8Path.size()), nullptr, 0);
    }
    if (wlen <= 0) {
        codePage = CP_UTF8;
        flags = 0;
        wlen = MultiByteToWideChar(codePage, flags, utf8Path.data(), static_cast<int>(utf8Path.size()), nullptr, 0);
    }
    if (wlen <= 0)
        return {};
    std::wstring wstr(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(codePage, flags, utf8Path.data(), static_cast<int>(utf8Path.size()), wstr.data(), wlen);
    return std::filesystem::path(std::move(wstr));
#else
    // On Linux / macOS the native encoding is UTF-8 already.
    return std::filesystem::path(utf8Path);
#endif
}

/**
 * @brief Encode a native filesystem path as UTF-8.
 *
 * On Windows, convert directly from the wide-character representation.
 */
inline std::string FromFsPath(const std::filesystem::path &p)
{
#ifdef INX_PLATFORM_WINDOWS
    std::wstring ws = p.generic_wstring();
    if (ws.empty())
        return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0)
        return {};
    std::string result(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), result.data(), len, nullptr, nullptr);
    return result;
#else
    return p.generic_string();
#endif
}

/**
 * @brief Return an absolute, lexically-normal UTF-8 path without consulting disk.
 *
 * Use this for paths that may
 * no longer exist. It deliberately does not
 * resolve symlinks or Windows 8.3 aliases, so its result never changes
 * merely
 * because a file was created or deleted.
 */
inline std::string NormalizeFilesystemPathLexically(const std::string &path)
{
    if (path.empty())
        return {};

    std::error_code error;
    std::filesystem::path normalized = ToFsPath(path);
    if (normalized.is_relative()) {
        auto absolute = std::filesystem::absolute(normalized, error);
        if (!error)
            normalized = std::move(absolute);
    }
    return FromFsPath(normalized.lexically_normal());
}

/**
 * @brief Resolve an existing path to its stable display/storage spelling.
 *
 * Resolves aliases in the existing prefix and keeps the remaining path
 * lexical. Windows uses the normalized long names of the existing entries.
 */
inline std::string ResolveFilesystemPath(const std::string &path)
{
    std::string lexical = NormalizeFilesystemPathLexically(path);
    if (lexical.empty())
        return {};

    std::error_code error;
    const auto canonical = std::filesystem::weakly_canonical(ToFsPath(lexical), error);
    return error ? lexical : FromFsPath(canonical.lexically_normal());
}

inline std::string PortablePathFilename(const std::string &path)
{
    return FromFsPath(ToFsPath(NormalizePortablePath(path)).filename());
}

inline std::string PortablePathStem(const std::string &path)
{
    return FromFsPath(ToFsPath(NormalizePortablePath(path)).stem());
}

inline bool TryNormalizePortableRelativePath(const std::string &path, std::string &normalized, bool allowRoot = false)
{
    normalized.clear();
    if (path.empty())
        return false;

    const auto portable = NormalizePortablePath(path);
    // Portable asset paths must reject Windows roots on every build host.
    const bool drive = portable.size() >= 2 && portable[1] == ':' &&
                       ((portable[0] >= 'A' && portable[0] <= 'Z') || (portable[0] >= 'a' && portable[0] <= 'z'));
    if (portable.front() == '/' || drive)
        return false;
    const auto relative = ToFsPath(portable).lexically_normal();
    if (relative.empty() || relative.is_absolute())
        return false;
    if (relative == ".") {
        if (!allowRoot)
            return false;
        normalized = ".";
        return true;
    }
    if (*relative.begin() == "..")
        return false;
    normalized = NormalizePortablePath(FromFsPath(relative));
    return true;
}

inline std::string FoldCaseOrdinalUpper(const std::string &utf8Text)
{
    if (utf8Text.empty())
        return {};
#ifdef INX_PLATFORM_WINDOWS
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8Text.data(), static_cast<int>(utf8Text.size()), nullptr, 0);
    if (wlen <= 0)
        return utf8Text;
    std::wstring wide(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8Text.data(), static_cast<int>(utf8Text.size()), wide.data(), wlen);

    // Use Win32 invariant/ordinal uppercase mapping (matching NTFS $UpCase and
    // CompareStringOrdinal(..., TRUE)) so Turkish 'I'/'ı', German 'ß', and CJK
    // paths fold deterministically across all locales and across C++/Python.
    int mappedLen = LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, wide.data(), static_cast<int>(wide.size()),
                                  nullptr, 0, nullptr, nullptr, 0);
    std::wstring folded;
    if (mappedLen > 0) {
        folded.resize(static_cast<size_t>(mappedLen));
        LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_UPPERCASE, wide.data(), static_cast<int>(wide.size()), folded.data(),
                      mappedLen, nullptr, nullptr, 0);
    } else {
        folded = std::move(wide);
        CharUpperBuffW(folded.data(), static_cast<DWORD>(folded.size()));
    }
    int u8len =
        WideCharToMultiByte(CP_UTF8, 0, folded.data(), static_cast<int>(folded.size()), nullptr, 0, nullptr, nullptr);
    if (u8len <= 0)
        return utf8Text;
    std::string out(static_cast<size_t>(u8len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, folded.data(), static_cast<int>(folded.size()), out.data(), u8len, nullptr,
                        nullptr);
    return out;
#else
    return utf8Text;
#endif
}

inline std::string FoldFilesystemPathCase(std::string path)
{
#ifdef INX_PLATFORM_WINDOWS
    const std::string portable = FromFsPath(ToFsPath(path));
    return FoldCaseOrdinalUpper(portable);
#else
    return path;
#endif
}

inline std::string FilesystemPathKey(const std::string &path)
{
    return FoldFilesystemPathCase(ResolveFilesystemPath(path));
}

/**
 * @brief Return a stable key for a filesystem-backed asset or virtual subresource.
 *
 * Project assets may append an engine-owned ``::kind:id`` suffix to a real
 * filesystem path. Only the backing path participates in filesystem
 * normalization; the virtual identity remains exact and case-sensitive.
 */
inline std::string AssetPathKey(const std::string &path)
{
    const auto virtualSuffix = path.find("::");
    if (virtualSuffix == std::string::npos)
        return FilesystemPathKey(path);
    return FilesystemPathKey(path.substr(0, virtualSuffix)) + path.substr(virtualSuffix);
}

inline std::string LexicalFilesystemPathKey(const std::string &path)
{
    return FoldFilesystemPathCase(NormalizeFilesystemPathLexically(path));
}

inline bool FilesystemPathsEquivalent(const std::string &left, const std::string &right)
{
    if (left.empty() || right.empty())
        return false;
    std::error_code error;
    if (std::filesystem::exists(ToFsPath(left), error) && !error && std::filesystem::exists(ToFsPath(right), error) &&
        !error) {
        const bool equivalent = std::filesystem::equivalent(ToFsPath(left), ToFsPath(right), error);
        if (!error)
            return equivalent;
    }
    return FilesystemPathKey(left) == FilesystemPathKey(right);
}

/// Pure containment on already normalized keys, with a component boundary.
inline bool IsFilesystemPathKeyWithin(const std::string &path, const std::string &root, bool allowRoot = true)
{
    if (path.empty() || root.empty())
        return false;
    if (path == root)
        return allowRoot;
    return path.size() > root.size() && path.compare(0, root.size(), root) == 0 &&
           (root.back() == '/' || path[root.size()] == '/');
}

inline bool IsFilesystemPathWithin(const std::string &path, const std::string &root, bool allowRoot = true)
{
    if (path.empty() || root.empty())
        return false;

    return IsFilesystemPathKeyWithin(FilesystemPathKey(path), FilesystemPathKey(root), allowRoot);
}

inline bool TryMakeRelativeFilesystemPath(const std::string &path, const std::string &root, std::string &relative,
                                          bool allowRoot = false)
{
    relative.clear();
    if (path.empty() || root.empty())
        return false;

    const auto candidate = ToFsPath(ResolveFilesystemPath(path));
    const auto parent = ToFsPath(ResolveFilesystemPath(root));
    auto candidatePart = candidate.begin();
    for (auto rootPart = parent.begin(); rootPart != parent.end(); ++rootPart, ++candidatePart) {
        if (candidatePart == candidate.end() ||
            FoldFilesystemPathCase(FromFsPath(*candidatePart)) != FoldFilesystemPathCase(FromFsPath(*rootPart)))
            return false;
    }
    if (candidatePart == candidate.end()) {
        if (!allowRoot)
            return false;
        relative = ".";
        return true;
    }
    // The prefix comparison follows host case rules; constructing the suffix
    // preserves the asset's spelling even when the root uses another case.
    std::filesystem::path result;
    for (; candidatePart != candidate.end(); ++candidatePart)
        result /= *candidatePart;
    return TryNormalizePortableRelativePath(FromFsPath(result), relative, allowRoot);
}

#ifdef INX_PLATFORM_LINUX
inline std::filesystem::path NativeDescriptorPath(int descriptor)
{
    return std::filesystem::path("/proc/self/fd") / std::to_string(descriptor);
}
#endif

/// One seekable input snapshot. Readers permit atomic pathname publication;
/// callers choose bounded blocks rather than requiring a whole-file copy.
class FileInput
{
  public:
    enum class Sharing
    {
        ReadWrite,
        Snapshot
    };

    using State = FileRevision::State;
    using Revision = FileRevision;

    explicit FileInput(const std::filesystem::path &path, Sharing sharing = Sharing::ReadWrite)
    {
        // Only archives participate here: loose mounts continue using the OS
        // snapshot semantics below. An opened archive entry pins its mount.
        try {
            auto entry = vfs::VfsRegistry::Instance().Open(FromFsPath(path.lexically_normal()));
            if (entry && std::dynamic_pointer_cast<const vfs::InxPackVfsMount>(entry->mount)) {
                virtualFile_ = std::move(entry);
                return;
            }
        } catch (const std::invalid_argument &) {
            // Ordinary host filenames may contain characters forbidden in VFS.
        }
#ifdef INX_PLATFORM_WINDOWS
        shareAccess_ = FILE_SHARE_READ | FILE_SHARE_DELETE;
        if (sharing == Sharing::ReadWrite)
            shareAccess_ |= FILE_SHARE_WRITE;
        handle_ = ::CreateFileW(NativeFilePath(path).c_str(), GENERIC_READ, shareAccess_, nullptr, OPEN_EXISTING,
                                FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "Cannot open file input");
#else
        (void)sharing;
        descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor_ < 0)
            throw std::system_error(errno, std::generic_category(), "Cannot open file input: " + FromFsPath(path));
#endif
    }
#ifdef INX_PLATFORM_WINDOWS
    HANDLE NativeHandle() const noexcept
    {
        return handle_;
    }
#else
    int Descriptor() const noexcept
    {
        return descriptor_;
    }
#endif
    ~FileInput()
    {
        Close();
    }
    FileInput(const FileInput &) = delete;
    FileInput &operator=(const FileInput &) = delete;

    void Close() noexcept
    {
        std::lock_guard lock(mutex_);
        virtualFile_.reset();
#ifdef INX_PLATFORM_WINDOWS
        if (handle_ != INVALID_HANDLE_VALUE)
            ::CloseHandle(std::exchange(handle_, INVALID_HANDLE_VALUE));
#else
        if (descriptor_ >= 0)
            ::close(std::exchange(descriptor_, -1));
#endif
    }

    uint64_t Size()
    {
        return Inspect().size;
    }

    State Inspect()
    {
        std::lock_guard lock(mutex_);
        if (virtualFile_)
            return {virtualFile_->stat.rawBytes, {0, 0}};
#ifdef INX_PLATFORM_WINDOWS
        BY_HANDLE_FILE_INFORMATION info{};
        if (!::GetFileInformationByHandle(handle_, &info))
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "Cannot inspect file input");
        return {(uint64_t{info.nFileSizeHigh} << 32) | info.nFileSizeLow,
                {info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime}};
#else
        struct stat info{};
        if (::fstat(descriptor_, &info) != 0)
            throw std::system_error(errno, std::generic_category(), "Cannot inspect file input");
#ifdef __APPLE__
        const auto &modified = info.st_mtimespec;
#else
        const auto &modified = info.st_mtim;
#endif
        return {static_cast<uint64_t>(info.st_size), {modified.tv_sec, modified.tv_nsec}};
#endif
    }

    /// Identity of the open object, including in-place changes that restore mtime.
    Revision InspectRevision()
    {
        std::lock_guard lock(mutex_);
        if (virtualFile_)
            return {{virtualFile_->stat.rawBytes, {0, 0}},
                    {virtualFile_->generation, virtualFile_->stat.archiveFileOffset},
                    {0, 0}};
#ifdef INX_PLATFORM_WINDOWS
        BY_HANDLE_FILE_INFORMATION info{};
        FILE_BASIC_INFO basic{};
        if (!::GetFileInformationByHandle(handle_, &info) ||
            !::GetFileInformationByHandleEx(handle_, FileBasicInfo, &basic, sizeof(basic)))
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "Cannot inspect file revision");
        return {{(uint64_t{info.nFileSizeHigh} << 32) | info.nFileSizeLow,
                 {info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime}},
                {info.dwVolumeSerialNumber, (uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow},
                {basic.ChangeTime.QuadPart, 0}};
#else
        struct stat info{};
        if (::fstat(descriptor_, &info) != 0)
            throw std::system_error(errno, std::generic_category(), "Cannot inspect file revision");
#ifdef __APPLE__
        const auto &modified = info.st_mtimespec;
        const auto &changed = info.st_ctimespec;
#else
        const auto &modified = info.st_mtim;
        const auto &changed = info.st_ctim;
#endif
        return {{static_cast<uint64_t>(info.st_size), {modified.tv_sec, modified.tv_nsec}},
                {static_cast<uint64_t>(info.st_dev), static_cast<uint64_t>(info.st_ino)},
                {changed.tv_sec, changed.tv_nsec}};
#endif
    }

    void Seek(uint64_t offset)
    {
        std::lock_guard lock(mutex_);
        position_ = offset;
    }

#ifdef INX_PLATFORM_WINDOWS
    std::pair<uint64_t, uint64_t> Identity()
    {
        std::lock_guard lock(mutex_);
        if (virtualFile_)
            return {virtualFile_->generation, virtualFile_->stat.archiveFileOffset};
        return FileIdentity(handle_);
    }

    HANDLE OpenOverlapped()
    {
        std::lock_guard lock(mutex_);
        if (virtualFile_)
            throw std::logic_error("Archive entries use ranged VFS reads, not an OS file handle");
        const auto handle =
            ::ReOpenFile(handle_, GENERIC_READ, shareAccess_, FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN);
        if (handle == INVALID_HANDLE_VALUE)
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "Cannot open asynchronous file input");
        return handle;
    }
#endif

    void Read(void *destination, size_t bytes)
    {
        std::lock_guard lock(mutex_);
        ReadExact(position_, destination, bytes);
        position_ += bytes;
    }

    /// Independent ranges share the same file revision, without moving the
    /// sequential cursor. Decode/consumer work happens outside this IO lock.
    void ReadAt(uint64_t offset, void *destination, size_t bytes)
    {
        std::lock_guard lock(mutex_);
        ReadExact(offset, destination, bytes);
    }

    [[nodiscard]] bool IsVirtual() const noexcept
    {
        return virtualFile_.has_value();
    }

  private:
    void ReadExact(uint64_t offset, void *destination, size_t bytes)
    {
        if (virtualFile_) {
            if (offset > virtualFile_->stat.rawBytes || bytes > virtualFile_->stat.rawBytes - offset)
                throw std::runtime_error("File input ended before the requested range");
            if (bytes && virtualFile_->ReadRange(offset, static_cast<uint8_t *>(destination), bytes) != bytes)
                throw std::runtime_error("File input ended before the requested range");
            return;
        }
        auto *data = static_cast<unsigned char *>(destination);
        while (bytes) {
            const auto count = (std::min)(bytes, size_t{1} << 30);
#ifdef INX_PLATFORM_WINDOWS
            OVERLAPPED range{};
            range.Offset = static_cast<DWORD>(offset);
            range.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD received = 0;
            // A synchronous handle can read at an explicit offset in one call.
            if (!::ReadFile(handle_, data, static_cast<DWORD>(count), &received, &range)) {
                const auto error = ::GetLastError();
                if (error != ERROR_HANDLE_EOF)
                    throw std::system_error(static_cast<int>(error), std::system_category(), "Cannot read file input");
            }
#else
            const auto received = ::pread(descriptor_, data, count, static_cast<off_t>(offset));
            if (received < 0) {
                if (errno == EINTR)
                    continue;
                throw std::system_error(errno, std::generic_category(), "Cannot read file input");
            }
#endif
            if (!received)
                throw std::runtime_error("File input ended before the requested range");
            data += received;
            bytes -= received;
            offset += received;
        }
    }

    std::mutex mutex_;
    std::optional<vfs::VfsOpenedFile> virtualFile_;
    uint64_t position_ = 0;
#ifdef INX_PLATFORM_WINDOWS
    DWORD shareAccess_;
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

/// Runtime file availability includes mounted immutable content entries.
inline bool InputFileExists(const std::filesystem::path &path)
{
    try {
        if (vfs::VfsRegistry::Instance().Exists(FromFsPath(path.lexically_normal())))
            return true;
    } catch (const std::invalid_argument &) {
    }
    std::error_code error;
    return std::filesystem::is_regular_file(path, error);
}

/**
 * @brief Read a file into a byte vector, supporting Unicode paths on Windows.
 */
inline bool ReadFileBytes(const std::filesystem::path &path, std::vector<unsigned char> &out)
{
    try {
        FileInput file(path);
        const uint64_t sz = file.Size();
        out.resize(static_cast<size_t>(sz));
        if (sz > 0)
            file.Read(out.data(), out.size());
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

inline bool ReadFileBytes(const std::string &filePath, std::vector<unsigned char> &out)
{
    return ReadFileBytes(ToFsPath(filePath), out);
}

inline bool ReadFileText(const std::filesystem::path &path, std::string &out)
{
    try {
        FileInput file(path);
        const uint64_t sz = file.Size();
        out.resize(static_cast<size_t>(sz));
        if (sz > 0)
            file.Read(out.data(), out.size());
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

inline bool ReadFileText(const std::string &filePath, std::string &out)
{
    return ReadFileText(ToFsPath(filePath), out);
}

inline bool ReadFilePrefix(const std::filesystem::path &path, void *destination, size_t maxBytes, size_t &bytesRead,
                           uint64_t *outTotalSize = nullptr)
{
    bytesRead = 0;
    try {
        FileInput file(path);
        const uint64_t sz = file.Size();
        if (outTotalSize != nullptr)
            *outTotalSize = sz;
        const size_t toRead = (std::min)(maxBytes, static_cast<size_t>(sz));
        if (toRead > 0)
            file.Read(destination, toRead);
        bytesRead = toRead;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

inline std::ifstream OpenInputFile(const std::string &filePath, std::ios_base::openmode mode = std::ios::in)
{
    return std::ifstream(ToFsPath(filePath), mode);
}

inline std::ofstream OpenOutputFile(const std::string &filePath, std::ios_base::openmode mode = std::ios::out)
{
    return std::ofstream(ToFsPath(filePath), mode);
}

inline std::string JoinPath(std::initializer_list<const char *> parts)
{
    std::filesystem::path path;
    for (const auto &part : parts) {
        path /= ToFsPath(part);
    }
    return FromFsPath(path);
}

inline std::string JoinPath(std::initializer_list<std::string> parts)
{
    std::filesystem::path path;
    for (const auto &part : parts) {
        path /= ToFsPath(part);
    }
    return FromFsPath(path);
}
} // namespace infernux
