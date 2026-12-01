#pragma once

#include "ProjectPanel.h"

#include "Infernux.h"

#include <core/threading/JobSystem.h>
#include <function/editor/EditorThemeRegistry.h>
#include <function/renderer/gui/InxGUISemantics.h>
#include <function/renderer/gui/InxResourcePreviewer.h>
#include <function/renderer/gui/InxTextLayout.h>
#include <function/resources/AssetFormatRegistry.h>
#include <platform/filesystem/InxPath.h>

#include <algorithm>
#include <any>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMesh/InxMesh.h>
#include <function/resources/InxMesh/ModelMeshReference.h>
#include <functional>
#include <imgui_internal.h>
#include <nlohmann/json.hpp>
#include <string_view>
#include <unordered_set>

#ifdef INX_PLATFORM_WINDOWS
#include <ShlObj.h> // CF_HDROP, DragQueryFileW
#include <shellapi.h>
#include <strsafe.h>
#endif

namespace fs = std::filesystem;

namespace
{
constexpr const char *kSubMatToken = "::submat:";
constexpr const char *kSubBoneToken = "::subbone:";
constexpr const char *kSubAnimToken = "::subanim:";

static std::string TrimCopy(std::string s)
{
    auto notSpace = [](unsigned char ch) { return !std::isspace(ch); };
    while (!s.empty() && !notSpace(static_cast<unsigned char>(s.front())))
        s.erase(s.begin());
    while (!s.empty() && !notSpace(static_cast<unsigned char>(s.back())))
        s.pop_back();
    return s;
}

/// "Armature | Action" or "骨架|骨架Action" from importers → display stem only.
static std::string StripPipeDisplaySuffix(const std::string &s)
{
    auto pos = s.find(" | ");
    if (pos == std::string::npos)
        pos = s.find('|');
    if (pos == std::string::npos)
        return s;
    return TrimCopy(s.substr(0, pos));
}

static std::vector<std::string> SplitCommaList(const std::string &csv)
{
    std::vector<std::string> out;
    std::string cur;
    for (char ch : csv) {
        if (ch == ',') {
            auto t = TrimCopy(cur);
            if (!t.empty())
                out.push_back(std::move(t));
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    auto t = TrimCopy(cur);
    if (!t.empty())
        out.push_back(std::move(t));
    return out;
}

static std::string MakeSubAssetVirtualPath(const std::string &basePath, const char *token, int index)
{
    return basePath + token + std::to_string(index);
}

static bool IsVirtualSubAssetPath(const std::string &path)
{
    return path.find(kSubMatToken) != std::string::npos || path.find(kSubBoneToken) != std::string::npos ||
           path.find(kSubAnimToken) != std::string::npos || path.find(infernux::ModelMeshToken) != std::string::npos ||
           path.find("::subtex:") != std::string::npos;
}

static std::string ResolveRealAssetPath(const std::string &path)
{
    if (path.empty())
        return path;
    for (const char *tok : {kSubMatToken, kSubBoneToken, kSubAnimToken, infernux::ModelMeshToken, "::subtex:"}) {
        auto pos = path.find(tok);
        if (pos != std::string::npos)
            return path.substr(0, pos);
    }
    return path;
}

static std::string AssetSelectionPathKey(const std::string &path)
{
    return infernux::AssetPathKey(path);
}

static std::string MakeAssetOpenCommandArgument(const std::string &kind, const std::string &path)
{
    return kind + "\t" + path;
}

static std::string MakePrefabSaveAsCommandArgument(uint64_t objectId, const std::string &directory)
{
    return std::to_string(objectId) + "\t" + directory;
}

static std::string MakeAssetRenameCommandArgument(const std::string &sourcePath, const std::string &newName)
{
    return sourcePath + "\t" + newName;
}

static std::string MakeAssetImportCommandArgument(const std::vector<std::string> &paths, const std::string &destination)
{
    return nlohmann::json{{"paths", paths}, {"destination", destination}}.dump();
}

static std::string MakeAssetTransferCommandArgument(const std::vector<std::string> &paths,
                                                    const std::string &destination)
{
    return nlohmann::json{{"paths", paths}, {"destination", destination}}.dump();
}

static std::string MakeTreeExpandedCommandArgument(const std::string &itemId, bool expanded)
{
    return itemId + "\t" + (expanded ? "1" : "0");
}

#ifdef INX_PLATFORM_WINDOWS
static std::string Utf8FromWidePath(const std::wstring &wpath)
{
    return infernux::FromFsPath(fs::path(wpath));
}
#endif

static std::string SelectionPathForInspector(const std::string &path)
{
    if (path.empty())
        return path;
    // Embedded material slots use the material inspector (Python + virtual path).
    if (path.find(kSubMatToken) != std::string::npos)
        return path;
    // Embedded animation takes use the 3D clip inspector (Python + virtual path).
    if (path.find(kSubAnimToken) != std::string::npos)
        return path;
    if (path.find(infernux::ModelMeshToken) != std::string::npos)
        return path;
    if (path.find("::subtex:") != std::string::npos)
        return path;
    return ResolveRealAssetPath(path);
}

/// True if the mouse is over the docked/floating Inspector window (screen space).
/// Prevents Project panel from clearing file selection when clicking empty Inspector space.
} // namespace

// ImGui key constants
static constexpr int kKeyLeftCtrl = ImGuiKey_LeftCtrl;
static constexpr int kKeyRightCtrl = ImGuiKey_RightCtrl;
static constexpr int kKeyLeftShift = ImGuiKey_LeftShift;
static constexpr int kKeyRightShift = ImGuiKey_RightShift;
static constexpr int kKeyEnter = ImGuiKey_Enter;


namespace infernux
{
namespace
{
// All editor colors resolve through the runtime theme registry (active theme),
// so a theme switch re-skins the Project panel live.
inline ImVec4 ThemeColor(const char *name)
{
    return EditorThemeRegistry::Color(name);
}
inline ImU32 ThemeU32(const char *name)
{
    return ImGui::ColorConvertFloat4ToU32(EditorThemeRegistry::Color(name));
}

inline ImU32 ProjectSelectionOutlineColor()
{
    ImVec4 accent = ThemeColor("ROLE_ACCENT");
    accent.w = 0.60f;
    return ImGui::ColorConvertFloat4ToU32(accent);
}

inline ImU32 ProjectExpandStripBg(bool hovered)
{
    return hovered ? ThemeU32("PROJECT_EXPAND_STRIP_HOVER") : ThemeU32("PROJECT_EXPAND_STRIP_BG");
}

inline ImU32 ProjectSubAssetCellBg()
{
    return ThemeU32("PROJECT_SUBASSET_CELL_BG");
}

// Accent-tinted highlight used for eased hover / selection backgrounds.
inline ImVec4 ProjectAccentColor()
{
    return ThemeColor("ROLE_ACCENT");
}
inline ImVec4 ProjectHoverColor()
{
    return ThemeColor("ROLE_BG_HOVER");
}

constexpr float kProjectSelectionOutlineThickness = 1.0f;
/// Full-height click strip on the right of the model icon (image drawn with aspect preserved).
constexpr float kModelExpandStripW = 12.0f;
/// Pixel size of `model_expand_*.png` in repo (square); used only for correct scaling in the strip.
constexpr float kModelExpandIconSrcPx = 32.0f;

} // namespace

} // namespace infernux
