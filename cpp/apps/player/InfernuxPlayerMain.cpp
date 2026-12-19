// The launcher and runtime have separate C++ runtimes. Only the path crosses
// the DLL boundary. All interpreter state is owned by the Player DLL.
#include "PlayerHost.h"

// clang-format off
#include <windows.h>
#include <shellapi.h>
// clang-format on

extern "C" __declspec(dllexport) int WINAPI InfernuxPlayerMain(const wchar_t *executable)
{
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv)
        return 2;
    std::vector<std::wstring> gameArguments;
    for (int index = 1; index < argc; ++index)
        gameArguments.emplace_back(argv[index]);
    LocalFree(argv);

    const auto layout = infernux::playerhost::ResolveLayout(executable);
    infernux::playerhost::PlayerHost host;
    return host.Run(layout, gameArguments);
}
