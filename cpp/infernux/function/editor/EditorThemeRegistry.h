#pragma once

/**
 * @file EditorThemeRegistry.h
 * @brief Theme colors and metrics shared by native and Python panels.
 *
 * EditorThemeTable.inl supplies the defaults. A theme switch replaces the
 * active maps and advances their generation. The Python binding also applies
 * the resulting palette to ImGui.
 */

#include <functional>
#include <imgui.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernux
{

class EditorThemeRegistry
{
  public:
    struct Definition
    {
        std::string name;
        std::unordered_map<std::string, ImVec4> colors;
        std::unordered_map<std::string, ImVec2> vec2s;
        std::unordered_map<std::string, float> floats;
    };
    // Active-theme accessors (used by C++ panels and the Python mirror).
    static const std::unordered_map<std::string, ImVec4> &Colors();
    static const std::unordered_map<std::string, ImVec2> &Vec2s();
    static const std::unordered_map<std::string, float> &Floats();

    /// Look up a required active-theme token. Missing tokens are programming
    /// errors and throw instead of allowing each consumer to invent a value.
    static const ImVec4 &Color(const std::string &name);
    static const ImVec2 &Vec2(const std::string &name);
    static float Float(const std::string &name);

    // ── Theme switching ────────────────────────────────────────────────
    static std::vector<std::string> ThemeNames();
    static const std::string &ActiveTheme();
    /// Switch the active theme. No-op (returns false) for unknown names.
    static bool SetActiveTheme(const std::string &name);
    /// Advances when the active theme changes.
    static unsigned long Generation();
    static void Register(const std::string &name, const std::string &owner,
                         const std::unordered_map<std::string, ImVec4> &colors,
                         const std::unordered_map<std::string, ImVec2> &vec2s,
                         const std::unordered_map<std::string, float> &floats);
    static void RemoveOwner(const std::string &owner);
    /// Validate and replace one owner's complete current contributions in one publication.
    static void ReplaceOwner(const std::string &owner, const std::vector<Definition> &themes,
                             const std::string &preferred = "");
    /// The binding installs a non-owning callback to refresh the Python mirror.
    static void SetChangeCallback(std::function<void()> callback);
    static void SetDisplayScale(float scale);

    /// Register (or replace) a theme derived from an existing one. Token
    /// overrides must name tokens that exist in the base theme. When the
    /// overrides contain ROLE_ACCENT, the accent-driven tokens are re-derived
    /// first so a theme plugin can recolor the editor with a single value.
    /// Throws std::invalid_argument for an unknown base or token.
    static void RegisterTheme(const std::string &name, const std::unordered_map<std::string, ImVec4> &colors,
                              const std::unordered_map<std::string, ImVec2> &vec2s,
                              const std::unordered_map<std::string, float> &floats,
                              const std::string &base = "infernux");

    /// Push the active theme's palette into ImGui's global style colors.
    /// Apply the active palette to ImGui. Call on
    /// startup and once per theme switch.
    static void ApplyImGuiColors();
    static void ConfigureImGuiDimensions(ImGuiStyle &style, float scale = 1.0f);
};

} // namespace infernux
