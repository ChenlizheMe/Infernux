#include "ModelImportBridge.h"

#include <platform/filesystem/InxPath.h>

#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace infernux
{
namespace
{

#if defined(_WIN32)
constexpr const wchar_t *kModelImportLibraryNameW = L"InfernuxModelImport.dll";
#elif defined(__APPLE__)
constexpr const char *kModelImportLibraryName = "libInfernuxModelImport.dylib";
#else
constexpr const char *kModelImportLibraryName = "libInfernuxModelImport.so";
#endif

const InxModelImportApi *LoadModelImportApiOnce(std::string &outError)
{
#if defined(_WIN32)
    std::vector<std::filesystem::path> candidates;
    HMODULE selfModule = nullptr;
    if (::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             reinterpret_cast<LPCWSTR>(&GetModelImportApi), &selfModule) &&
        selfModule != nullptr) {
        std::wstring buffer(1024, L'\0');
        DWORD len = ::GetModuleFileNameW(selfModule, buffer.data(), static_cast<DWORD>(buffer.size()));
        while (len == buffer.size() && buffer.size() < 32768) {
            buffer.resize(buffer.size() * 2, L'\0');
            len = ::GetModuleFileNameW(selfModule, buffer.data(), static_cast<DWORD>(buffer.size()));
        }
        if (len > 0) {
            buffer.resize(len);
            candidates.push_back(std::filesystem::path(buffer).parent_path() / kModelImportLibraryNameW);
        }
    }
    if (const wchar_t *envDir = ::_wgetenv(L"INFERNUX_NATIVE_MODULE_DIR"); envDir && *envDir) {
        candidates.push_back(std::filesystem::path(envDir) / kModelImportLibraryNameW);
    }

    HMODULE module = nullptr;
    for (const auto &candidate : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(candidate, ec))
            continue;
        module = ::LoadLibraryExW(candidate.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (module != nullptr)
            break;
    }
    if (module == nullptr)
        module = ::LoadLibraryW(kModelImportLibraryNameW);
    if (module == nullptr) {
        outError = "InfernuxModelImport.dll is unavailable in this runtime layout (cooked Player builds exclude "
                   "authoring model importers)";
        return nullptr;
    }

    auto *entry = reinterpret_cast<InxGetModelImportApiFn>(::GetProcAddress(module, "InxGetModelImportApi"));
    if (!entry) {
        outError = "InfernuxModelImport.dll does not export InxGetModelImportApi";
        return nullptr;
    }
    const InxModelImportApi *api = entry();
    if (!api || api->abiVersion != 1u) {
        outError = "InfernuxModelImport.dll ABI version mismatch";
        return nullptr;
    }
    return api;
#else
    std::vector<std::filesystem::path> candidates;
    Dl_info info{};
    if (::dladdr(reinterpret_cast<const void *>(&GetModelImportApi), &info) != 0 && info.dli_fname) {
        candidates.push_back(ToFsPath(info.dli_fname).parent_path() / kModelImportLibraryName);
    }
    if (const char *envDir = std::getenv("INFERNUX_NATIVE_MODULE_DIR"); envDir && *envDir) {
        candidates.push_back(ToFsPath(envDir) / kModelImportLibraryName);
    }

    void *module = nullptr;
    for (const auto &candidate : candidates) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(candidate, ec))
            continue;
        module = ::dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (module != nullptr)
            break;
    }
    if (module == nullptr)
        module = ::dlopen(kModelImportLibraryName, RTLD_NOW | RTLD_LOCAL);
    if (module == nullptr) {
        const char *dlErr = ::dlerror();
        outError = std::string("InfernuxModelImport library is unavailable: ") + (dlErr ? dlErr : "not found");
        return nullptr;
    }

    auto *entry = reinterpret_cast<InxGetModelImportApiFn>(::dlsym(module, "InxGetModelImportApi"));
    if (!entry) {
        outError = "InfernuxModelImport does not export InxGetModelImportApi";
        return nullptr;
    }
    const InxModelImportApi *api = entry();
    if (!api || api->abiVersion != 1u) {
        outError = "InfernuxModelImport ABI version mismatch";
        return nullptr;
    }
    return api;
#endif
}

} // namespace

const InxModelImportApi &GetModelImportApi()
{
    static std::mutex s_mutex;
    static const InxModelImportApi *s_api = nullptr;
    std::lock_guard<std::mutex> lock(s_mutex);
    if (s_api)
        return *s_api;
    std::string error;
    s_api = LoadModelImportApiOnce(error);
    if (!s_api)
        throw std::runtime_error(error);
    return *s_api;
}

} // namespace infernux
