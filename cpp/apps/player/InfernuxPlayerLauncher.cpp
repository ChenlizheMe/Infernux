#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "PlayerHost.h"
#include <iostream>
#include <platform/filesystem/NativeFilePath.h>

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int)
{
    std::vector<wchar_t> executableBuffer(32768, L'\0');
    const DWORD length =
        GetModuleFileNameW(nullptr, executableBuffer.data(), static_cast<DWORD>(executableBuffer.size()));
    if (length == 0 || length >= executableBuffer.size())
        return 2;
    const auto layout =
        infernux::playerhost::ResolveLayout(std::filesystem::path(std::wstring(executableBuffer.data(), length)));
    // Resolve the engine beside this game's data, independent of the working
    // directory and PATH. The embedded interpreter lives until process exit.
    const auto library = layout.runtimeRoot / L"InfernuxPlayer.dll";
    const HMODULE player = LoadLibraryExW(infernux::NativeFilePath(library).c_str(), nullptr,
                                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    using Entry = int(WINAPI *)(const wchar_t *);
    const auto run = player ? reinterpret_cast<Entry>(GetProcAddress(player, "InfernuxPlayerMain")) : nullptr;
    if (!run) {
        const auto error = GetLastError();
        const auto message =
            L"Cannot start " + library.wstring() + L" (Windows error " + std::to_wstring(error) + L").";
        if (GetEnvironmentVariableW(L"_INFERNUX_PLAYER_CONTROL_FILE", nullptr, 0))
            std::wcerr << message << std::endl;
        else
            MessageBoxW(nullptr, message.c_str(), L"Infernux Player", MB_OK | MB_ICONERROR);
        return 2;
    }
    return run(layout.hostExecutable.c_str());
}

#else

#include "PlayerHost.h"

#include <codecvt>
#include <locale>

int main(int argc, char **argv)
{
    std::error_code error;
    const auto executable = std::filesystem::read_symlink("/proc/self/exe", error);
    if (error || executable.empty())
        return 2;

    std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
    std::vector<std::wstring> gameArguments;
    gameArguments.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0);
    try {
        for (int index = 1; index < argc; ++index)
            gameArguments.push_back(converter.from_bytes(argv[index]));
    } catch (const std::range_error &) {
        return 2;
    }

    const auto layout = infernux::playerhost::ResolveLayout(executable);
    infernux::playerhost::PlayerHost host;
    return host.Run(layout, gameArguments);
}

#endif
