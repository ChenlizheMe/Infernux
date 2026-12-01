#include "InxGUIContext.h"
#include "EditorMenuItem.h"
#include "EditorWindowBounds.h"
#include "ImageFillDraw.h"
#include "InxGUISemantics.h"
#include "InxTextGeometry.h"
#include "InxTextLayout.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <function/editor/EditorTheme.h>
#include <function/editor/EditorThemeDrawing.h>
#include <function/editor/EditorThemeRegistry.h>
#include <imgui_internal.h>
#include <limits>
#include <misc/cpp/imgui_stdlib.h>
#include <stdexcept>
#include <type_traits>

namespace infernux
{


namespace
{
ImTextureID ToImTextureID(uint64_t textureId)
{
    if constexpr (std::is_pointer_v<ImTextureID>) {
        return (ImTextureID)(static_cast<uintptr_t>(textureId));
    }
    return static_cast<ImTextureID>(textureId);
}

std::string WindowSemanticId(const std::string &name)
{
    const size_t separator = name.rfind("###");
    if (separator == std::string::npos || separator + 3 >= name.size())
        return name;
    return name.substr(separator + 3);
}
} // namespace

bool InxGUIContext::ListBox(const std::string &label, int *currentItem, const std::vector<std::string> &items,
                            int heightInItems)
{
    std::vector<const char *> cstrs;
    cstrs.reserve(items.size());
    for (const auto &s : items)
        cstrs.push_back(s.c_str());
    const bool changed =
        ImGui::ListBox(label.c_str(), currentItem, cstrs.data(), static_cast<int>(cstrs.size()), heightInItems);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("list_box", label);
    return changed;
}

/* progress & indicators */
void InxGUIContext::ProgressBar(float fraction, float width, float height, const std::string &overlay)
{
    ImGui::ProgressBar(fraction, ImVec2(width, height), overlay.c_str());
}

void InxGUIContext::EditorActivityProgressBar(float fraction, float height, const std::string &overlay)
{
    const float dpi = GetDpiScale();
    const float clamped = std::clamp(fraction, 0.0f, 1.0f);
    ImGui::ProgressBar(clamped, ImVec2(-1.0f, height * dpi), overlay.c_str());
    const ImVec2 progressLo = ImGui::GetItemRectMin();
    const ImVec2 progressHi = ImGui::GetItemRectMax();
    const float filledWidth = (progressHi.x - progressLo.x) * clamped;
    if (filledWidth <= 0.5f)
        return;
    auto *draw = ImGui::GetWindowDrawList();
    ImVec4 stripe = EditorThemeRegistry::Color("ROLE_TEXT");
    stripe.w = 0.12f;
    draw->PushClipRect(progressLo, ImVec2(progressLo.x + filledWidth, progressHi.y), true);
    const double elapsedMs = ImGui::GetTime() * 1000.0;
    const float phase = std::fmod(static_cast<float>(elapsedMs * 0.025), 16.0f) * dpi;
    const float span = progressHi.y - progressLo.y;
    for (float x = progressLo.x - span + phase; x < progressHi.x; x += 16.0f * dpi)
        draw->AddLine(ImVec2(x, progressHi.y), ImVec2(x + span, progressLo.y), ImGui::GetColorU32(stripe), 4.0f * dpi);
    draw->PopClipRect();
}

void InxGUIContext::EditorActivityStatusRow(const std::string &status)
{
    const float dpi = GetDpiScale();
    const float fontSize = ImGui::GetFontSize();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float rowHeight = std::max(fontSize, 16.0f * dpi);
    ImGui::Dummy(ImVec2(14.0f * dpi, rowHeight));
    const double elapsedMs = ImGui::GetTime() * 1000.0;
    ImVec4 accent = EditorThemeRegistry::Color("ROLE_ACCENT");
    const float s = std::sin(static_cast<float>(elapsedMs * 0.003));
    accent.w = 0.45f + 0.55f * (s * s);
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(origin.x + 4.0f * dpi, origin.y + rowHeight * 0.5f),
                                                3.0f * dpi, ImGui::ColorConvertFloat4ToU32(accent));
    ImGui::SameLine(0.0f, 4.0f * dpi);
    ImGui::PushStyleColor(ImGuiCol_Text, EditorThemeRegistry::Color("TEXT_DISABLED"));
    ImGui::TextWrapped("%s", status.c_str());
    ImGui::PopStyleColor();
}

/* layout helpers */
void InxGUIContext::BeginGroup(const std::string &name)
{
    ImGui::BeginGroup();
    if (!name.empty())
        ImGui::TextUnformatted(name.c_str());
}

void InxGUIContext::EndGroup()
{
    ImGui::EndGroup();
}

void InxGUIContext::FieldLabel(const std::string &text, float columnWidth)
{
    const float width = std::min(columnWidth, std::max(0.0f, ImGui::GetContentRegionAvail().x - 48.0f * GetDpiScale()));
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::AlignTextToFramePadding();
    ImGui::Dummy(ImVec2(width, ImGui::GetFrameHeight()));
    const ImRect clip(origin, ImVec2(origin.x + width, origin.y + ImGui::GetFrameHeight()));
    ImGui::RenderTextClipped(clip.Min, clip.Max, text.c_str(), nullptr, nullptr, ImVec2(0, 0.5f), &clip);
    if (ImGui::IsItemHovered() && ImGui::CalcTextSize(text.c_str()).x > width)
        ImGui::SetTooltip("%s", text.c_str());
    ImGui::SameLine(0, 0);
    ImGui::SetNextItemWidth(-FLT_MIN);
}

void InxGUIContext::BeginFramedGroup(float paddingX, float paddingY, float rounding,
                                     const std::array<float, 4> &background, const std::array<float, 4> &border)
{
    if (m_framedGroupDepth == m_framedGroups.size())
        m_framedGroups.emplace_back();
    auto &group = m_framedGroups[m_framedGroupDepth++];
    group.drawList = ImGui::GetWindowDrawList();
    group.paddingX = paddingX * GetDpiScale();
    group.paddingY = paddingY * GetDpiScale();
    group.origin = ImGui::GetCursorScreenPos();
    group.width = ImGui::GetContentRegionAvail().x;
    auto *window = ImGui::GetCurrentWindow();
    group.workMaxX = window->WorkRect.Max.x;
    group.contentMaxX = window->ContentRegionRect.Max.x;
    group.rounding = rounding;
    group.background = ImGui::GetColorU32(ImVec4(background[0], background[1], background[2], background[3]));
    group.border = ImGui::GetColorU32(ImVec4(border[0], border[1], border[2], border[3]));
    group.splitter.Split(group.drawList, 2);
    group.splitter.SetCurrentChannel(group.drawList, 1);
    ImGui::BeginGroup();
    if (group.paddingX != 0.0f)
        ImGui::Indent(group.paddingX);
    window->WorkRect.Max.x -= group.paddingX;
    window->ContentRegionRect.Max.x -= group.paddingX;
    ImGui::PushItemWidth(-FLT_MIN);
    ImGui::Dummy(ImVec2(0, group.paddingY));
}

void InxGUIContext::EndFramedGroup()
{
    auto &group = m_framedGroups[--m_framedGroupDepth];
    ImGui::Dummy(ImVec2(0, group.paddingY));
    ImGui::PopItemWidth();
    auto *window = ImGui::GetCurrentWindow();
    window->WorkRect.Max.x = group.workMaxX;
    window->ContentRegionRect.Max.x = group.contentMaxX;
    if (group.paddingX != 0.0f)
        ImGui::Unindent(group.paddingX);
    ImGui::EndGroup();
    const float bottom = ImGui::GetItemRectMax().y;
    const ImVec2 maximum(group.origin.x + group.width, bottom);
    group.splitter.SetCurrentChannel(group.drawList, 0);
    group.drawList->AddRectFilled(group.origin, maximum, group.background, group.rounding);
    group.drawList->AddRect(group.origin, maximum, group.border, group.rounding);
    group.splitter.Merge(group.drawList);
}

void InxGUIContext::SameLine(float offsetFromStartX, float spacing)
{
    ImGui::SameLine(offsetFromStartX, spacing);
}

void InxGUIContext::AlignTextToFramePadding()
{
    ImGui::AlignTextToFramePadding();
}

void InxGUIContext::SetScrollHereY(float centerYRatio)
{
    ImGui::SetScrollHereY(centerYRatio);
}

float InxGUIContext::GetScrollY()
{
    return ImGui::GetScrollY();
}

float InxGUIContext::GetScrollMaxY()
{
    return ImGui::GetScrollMaxY();
}

void InxGUIContext::SetScrollX(float scrollX)
{
    ImGui::SetScrollX(scrollX);
}

void InxGUIContext::SetScrollY(float scrollY)
{
    ImGui::SetScrollY(scrollY);
}

void InxGUIContext::CloseCurrentPopup()
{
    ImGui::CloseCurrentPopup();
}

void InxGUIContext::Separator()
{
    ImGui::Separator();
}

void InxGUIContext::Spacing()
{
    ImGui::Spacing();
}

void InxGUIContext::Dummy(float width, float height)
{
    ImGui::Dummy(ImVec2(width, height));
}

void InxGUIContext::NewLine()
{
    ImGui::NewLine();
}

/* tree & collapsing */
bool InxGUIContext::TreeNode(const std::string &label)
{
    const bool open = ImGui::TreeNode(label.c_str());
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("tree_node", label);
    return open;
}

bool InxGUIContext::TreeNodeEx(const std::string &label, int flags)
{
    const bool open = ImGui::TreeNodeEx(label.c_str(), static_cast<ImGuiTreeNodeFlags>(flags));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("tree_node", label);
    return open;
}

void InxGUIContext::TreePop()
{
    ImGui::TreePop();
}

void InxGUIContext::SetNextItemOpen(bool is_open, int cond)
{
    ImGui::SetNextItemOpen(is_open, cond);
}

void InxGUIContext::SetNextItemAllowOverlap()
{
    ImGui::SetNextItemAllowOverlap();
}

bool InxGUIContext::CollapsingHeader(const std::string &label)
{
    const bool open = ImGui::CollapsingHeader(label.c_str());
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("collapsing_header", label);
    return open;
}

bool InxGUIContext::RenderCompactSectionHeader(
    const std::string &label, uint64_t iconId, bool defaultOpen, int openCondition, bool allowOverlap, float framePadX,
    float framePadY, float itemSpacingX, float itemSpacingY, float borderSize, bool zeroIndent, float fontScale,
    float rightMargin, float iconSize, const std::array<float, 4> &headerColor, const std::array<float, 4> &hoverColor,
    const std::array<float, 4> &activeColor, bool useTextColor, const std::array<float, 4> &textColor)
{
    if (defaultOpen)
        ImGui::SetNextItemOpen(true, openCondition);
    if (allowOverlap)
        ImGui::SetNextItemAllowOverlap();

    auto asColor = [](const std::array<float, 4> &color) { return ImVec4(color[0], color[1], color[2], color[3]); };
    ImGui::PushStyleColor(ImGuiCol_Header, asColor(headerColor));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, asColor(hoverColor));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, asColor(activeColor));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(framePadX, framePadY));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(itemSpacingX, itemSpacingY));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, borderSize);
    if (zeroIndent)
        ImGui::PushStyleVar(ImGuiStyleVar_IndentSpacing, 0.0f);
    ImGui::SetWindowFontScale(fontScale);
    if (useTextColor)
        ImGui::PushStyleColor(ImGuiCol_Text, asColor(textColor));

    const float maxX =
        ImGui::GetWindowPos().x + ImGui::GetCursorPos().x + ImGui::GetContentRegionAvail().x - rightMargin;
    ImGui::GetWindowDrawList()->PushClipRect(ImVec2(0.0f, 0.0f), ImVec2(maxX, 1e7f), true);
    const bool open = iconId != 0 ? ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_CollapsingHeader, "%s", "")
                                  : ImGui::CollapsingHeader(label.c_str());
    if (iconId != 0) {
        const ImVec2 lo = ImGui::GetItemRectMin();
        const ImVec2 hi = ImGui::GetItemRectMax();
        const float x = lo.x + ImGui::GetTreeNodeToLabelSpacing();
        const float y = lo.y + (hi.y - lo.y - iconSize) * 0.5f;
        ImGui::GetWindowDrawList()->AddImage(ImTextureRef(static_cast<ImTextureID>(iconId)), ImVec2(x, y),
                                             ImVec2(x + iconSize, y + iconSize));
        const char *end = ImGui::FindRenderedTextEnd(label.c_str());
        ImGui::RenderTextClipped(ImVec2(x + iconSize + 6.0f * GetDpiScale(), lo.y), hi, label.c_str(), end, nullptr,
                                 ImVec2(0.0f, 0.5f));
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("collapsing_header", label);
    ImGui::GetWindowDrawList()->PopClipRect();

    if (useTextColor)
        ImGui::PopStyleColor();
    ImGui::SetWindowFontScale(1.0f);
    ImGui::PopStyleColor(3);
    ImGui::PopStyleVar(zeroIndent ? 4 : 3);
    return open;
}

bool InxGUIContext::IsItemClicked(int mouseButton)
{
    return ImGui::IsItemClicked(static_cast<ImGuiMouseButton>(mouseButton));
}

/* tab bars */
bool InxGUIContext::BeginTabBar(const std::string &id)
{
    return ImGui::BeginTabBar(id.c_str());
}

void InxGUIContext::EndTabBar()
{
    ImGui::EndTabBar();
}

bool InxGUIContext::BeginTabItem(const std::string &label, bool *open, bool selected)
{
    const bool visible = ImGui::BeginTabItem(label.c_str(), open, selected ? ImGuiTabItemFlags_SetSelected : 0);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("tab", label, open == nullptr || *open);
    return visible;
}

void InxGUIContext::EndTabItem()
{
    ImGui::EndTabItem();
}


/* images */
void InxGUIContext::Image(void *textureId, float width, float height, float uv0_x, float uv0_y, float uv1_x,
                          float uv1_y)
{
    if (!textureId)
        return;
    ImGui::Image(reinterpret_cast<ImTextureID>(textureId), ImVec2(width, height), ImVec2(uv0_x, uv0_y),
                 ImVec2(uv1_x, uv1_y));
}

bool InxGUIContext::ImageButton(const std::string &id, void *textureId, float width, float height, float uv0_x,
                                float uv0_y, float uv1_x, float uv1_y)
{
    if (!textureId)
        return false;
    const bool clicked = ImGui::ImageButton(id.c_str(), reinterpret_cast<ImTextureID>(textureId), ImVec2(width, height),
                                            ImVec2(uv0_x, uv0_y), ImVec2(uv1_x, uv1_y));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("image_button", id, true, id);
    return clicked;
}

/* tables */
bool InxGUIContext::BeginTable(const std::string &id, int columns, int flags, float innerWidth)
{
    return ImGui::BeginTable(id.c_str(), columns, flags, ImVec2(innerWidth, 0));
}

void InxGUIContext::EndTable()
{
    ImGui::EndTable();
}

void InxGUIContext::TableSetupColumn(const std::string &label, int flags, float initWidthOrWeight, int userID)
{
    ImGui::TableSetupColumn(label.c_str(), flags, initWidthOrWeight, userID);
}

void InxGUIContext::TableHeadersRow()
{
    ImGui::TableHeadersRow();
}

void InxGUIContext::TableNextRow()
{
    ImGui::TableNextRow();
}

void InxGUIContext::TableSetColumnIndex(int columnIndex)
{
    ImGui::TableSetColumnIndex(columnIndex);
}

bool InxGUIContext::TableNextColumn()
{
    return ImGui::TableNextColumn();
}

/* misc helpers */
bool InxGUIContext::CheckboxFlags(const std::string &label, unsigned int *flags, unsigned int flagValue)
{
    const bool changed = ImGui::CheckboxFlags(label.c_str(), flags, flagValue);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("checkbox", label, true, "", (*flags & flagValue) == flagValue);
    return changed;
}

void InxGUIContext::SetNextItemWidth(float width)
{
    ImGui::SetNextItemWidth(width);
}

void InxGUIContext::SetNextWindowSize(float width, float height, int cond)
{
    ImGui::SetNextWindowSize(ImVec2(width, height), static_cast<ImGuiCond>(cond));
}

void InxGUIContext::SetNextWindowPos(float x, float y, int cond, float pivot_x, float pivot_y)
{
    ImGui::SetNextWindowPos(ImVec2(x, y), static_cast<ImGuiCond>(cond), ImVec2(pivot_x, pivot_y));
}

void InxGUIContext::SetNextWindowFocus()
{
    ImGui::SetNextWindowFocus();
}

void InxGUIContext::SetWindowFocus()
{
    ImGui::SetWindowFocus();
}

bool InxGUIContext::BeginWindow(const std::string &name, bool *open, int flags)
{
    ConstrainNextFloatingWindowToMainViewport(name.c_str(), flags);
    const bool visible = ImGui::Begin(name.c_str(), open, flags);
    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    if (captureSemantics)
        RecordSemanticWindow("window", name, WindowSemanticId(name));
    if (captureSemantics && open != nullptr)
        InxGUISemantics::RecordCurrentWindowCloseButton(WindowSemanticId(name) + ".close");
    return visible;
}

bool InxGUIContext::IsCurrentWindowContentPresented()
{
    ImGuiContext *context = ImGui::GetCurrentContext();
    ImGuiWindow *window = context ? ImGui::GetCurrentWindowRead() : nullptr;
    if (window == nullptr)
        return false;

    ImGuiWindow *root = window->RootWindow != nullptr ? window->RootWindow : window;
    if (root->Hidden || root->Collapsed)
        return false;

#ifdef IMGUI_HAS_DOCK
    if (const ImGuiDockNode *dockNode = root->DockNode; dockNode != nullptr) {
        if (!root->DockNodeIsVisible || !root->DockTabIsVisible)
            return false;
        if (dockNode->VisibleWindow != nullptr)
            return dockNode->VisibleWindow == root;
    }
#endif

    return true;
}

void InxGUIContext::EndWindow()
{
    ImGui::End();
}

/* layout query */
float InxGUIContext::GetContentRegionAvailWidth()
{
    return ImGui::GetContentRegionAvail().x;
}

float InxGUIContext::GetContentRegionAvailHeight()
{
    return ImGui::GetContentRegionAvail().y;
}

float InxGUIContext::GetCursorPosX()
{
    return ImGui::GetCursorPosX();
}

float InxGUIContext::GetCursorPosY()
{
    return ImGui::GetCursorPosY();
}

bool InxGUIContext::IsVirtualizedRegionVisible(float height)
{
    if (height <= 0.0f)
        return true;

    // Visibility must be local to this region. Expanding every virtualized
    // Inspector body while any item is held or any popup is open changes the
    // child window's content height between mouse-down and mouse-up. At the
    // bottom of the Inspector that moves both the scroll position and the
    // item under the cursor. The active body and its popup are already inside
    // the visible clip rect when interaction begins, so they remain rendered
    // without a global interaction bypass.
    const float width = (std::max)(ImGui::GetContentRegionAvail().x, 1.0f);
    return ImGui::IsRectVisible(ImVec2(width, height));
}

void InxGUIContext::SetCursorPosX(float x)
{
    ImGui::SetCursorPosX(x);
}

void InxGUIContext::SetCursorPosY(float y)
{
    ImGui::SetCursorPosY(y);
}

void InxGUIContext::SetCursorScreenPos(float x, float y)
{
    ImGui::SetCursorScreenPos(ImVec2(x, y));
}

float InxGUIContext::GetWindowPosX()
{
    return ImGui::GetWindowPos().x;
}

float InxGUIContext::GetWindowPosY()
{
    return ImGui::GetWindowPos().y;
}

float InxGUIContext::CalcTextWidth(const std::string &text)
{
    return ImGui::CalcTextSize(text.c_str()).x;
}

float InxGUIContext::GetWindowWidth()
{
    return ImGui::GetWindowWidth();
}

float InxGUIContext::GetItemRectMinX()
{
    return ImGui::GetItemRectMin().x;
}

float InxGUIContext::GetItemRectMinY()
{
    return ImGui::GetItemRectMin().y;
}

float InxGUIContext::GetItemRectMaxX()
{
    return ImGui::GetItemRectMax().x;
}

float InxGUIContext::GetItemRectMaxY()
{
    return ImGui::GetItemRectMax().y;
}

std::array<float, 4> InxGUIContext::GetItemVisibleRect()
{
    ImRect rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
    rect.ClipWithFull(ImGui::GetCurrentWindow()->ClipRect);
    return {rect.Min.x, rect.Min.y, rect.GetWidth(), rect.GetHeight()};
}

void InxGUIContext::RecordSemanticItem(const std::string &kind, const std::string &label, bool enabled,
                                       const std::string &semanticId, std::optional<bool> boolValue,
                                       std::optional<double> numericValue, std::optional<std::string> stringValue)
{
    InxGUISemantics::RecordLastItem(kind, label, enabled, semanticId, boolValue, numericValue, stringValue);
}

void InxGUIContext::RecordSemanticRect(const std::string &kind, const std::string &label, float x, float y, float width,
                                       float height, bool enabled, const std::string &semanticId)
{
    InxGUISemantics::RecordRect(kind, label, x, y, width, height, enabled, semanticId);
}

void InxGUIContext::RecordSemanticWindow(const std::string &kind, const std::string &label,
                                         const std::string &semanticId)
{
    InxGUISemantics::RecordCurrentWindow(kind, label, semanticId);
}

/* invisible button (for splitter) */
bool InxGUIContext::InvisibleButton(const std::string &id, float width, float height)
{
    const bool clicked = ImGui::InvisibleButton(id.c_str(), ImVec2(width, height));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("invisible_button", id, true, id);
    return clicked;
}

bool InxGUIContext::IsItemActive()
{
    return ImGui::IsItemActive();
}

bool InxGUIContext::IsItemEdited()
{
    return ImGui::IsItemEdited();
}

bool InxGUIContext::IsAnyItemActive()
{
    return ImGui::IsAnyItemActive();
}

bool InxGUIContext::IsItemHovered()
{
    return ImGui::IsItemHovered();
}


bool InxGUIContext::IsItemFocused()
{
    return ImGui::IsItemFocused();
}

/* focus & activation */
void InxGUIContext::SetKeyboardFocusHere(int offset)
{
    ImGui::SetKeyboardFocusHere(offset);
}

bool InxGUIContext::IsItemDeactivated()
{
    return ImGui::IsItemDeactivated();
}

bool InxGUIContext::IsItemDeactivatedAfterEdit()
{
    return ImGui::IsItemDeactivatedAfterEdit();
}

float InxGUIContext::GetMouseDragDeltaY(int button)
{
    // Use 0.0f threshold for immediate response (no lock threshold)
    return ImGui::GetMouseDragDelta(button, 0.0f).y;
}

void InxGUIContext::ResetMouseDragDelta(int button)
{
    ImGui::ResetMouseDragDelta(button);
}

/* ID stack */
void InxGUIContext::PushID(int id)
{
    ImGui::PushID(id);
}

void InxGUIContext::PushID(const std::string &id)
{
    ImGui::PushID(id.c_str());
}

void InxGUIContext::PopID()
{
    ImGui::PopID();
}

void InxGUIContext::PushStyleColor(int idx, float r, float g, float b, float a)
{
    ImGui::PushStyleColor(static_cast<ImGuiCol_>(idx), ImVec4(r, g, b, a));
}

void InxGUIContext::PopStyleColor(int count)
{
    ImGui::PopStyleColor(count);
}

void InxGUIContext::PushStyleVarFloat(int idx, float val)
{
    ImGui::PushStyleVar(static_cast<ImGuiStyleVar_>(idx), val);
}

void InxGUIContext::PushStyleVarVec2(int idx, float x, float y)
{
    ImGui::PushStyleVar(static_cast<ImGuiStyleVar_>(idx), ImVec2(x, y));
}

void InxGUIContext::PopStyleVar(int count)
{
    ImGui::PopStyleVar(count);
}

void InxGUIContext::BeginDisabled(bool disabled)
{
    ImGui::BeginDisabled(disabled);
}

void InxGUIContext::EndDisabled()
{
    ImGui::EndDisabled();
}

/* Drag and Drop */
namespace
{
// ImGui copies opaque bytes. A small explicit tag preserves the value kind
// across native/Python panels without guessing from its length or source.
enum class DragValueKind : unsigned char
{
    Unknown = 0,
    UInt64 = 1,
    String = 2
};
constexpr size_t DragValueHeaderSize = 4;

DragValueKind GetDragValueKind(const ImGuiPayload *payload)
{
    if (!payload || !payload->Data || payload->DataSize < static_cast<int>(DragValueHeaderSize))
        return DragValueKind::Unknown;
    const auto *bytes = static_cast<const unsigned char *>(payload->Data);
    if (bytes[0] != 'I' || bytes[1] != 'N' || bytes[2] != 'X')
        return DragValueKind::Unknown;
    const auto kind = static_cast<DragValueKind>(bytes[3]);
    if (kind == DragValueKind::String)
        return kind;
    if (kind == DragValueKind::UInt64 && payload->DataSize == DragValueHeaderSize + sizeof(uint64_t))
        return kind;
    return DragValueKind::Unknown;
}

const char *DragValueData(const ImGuiPayload *payload)
{
    return static_cast<const char *>(payload->Data) + DragValueHeaderSize;
}

void ReadDragString(const ImGuiPayload *payload, std::string *value)
{
    value->assign(DragValueData(payload), payload->DataSize - DragValueHeaderSize);
}
} // namespace

bool InxGUIContext::BeginDragDropSource(int flags)
{
    return ImGui::BeginDragDropSource(static_cast<ImGuiDragDropFlags>(flags));
}

bool InxGUIContext::SetDragDropPayload(const std::string &type, uint64_t data)
{
    std::array<unsigned char, DragValueHeaderSize + sizeof(data)> bytes = {
        'I', 'N', 'X', static_cast<unsigned char>(DragValueKind::UInt64)};
    std::memcpy(bytes.data() + DragValueHeaderSize, &data, sizeof(data));
    return ImGui::SetDragDropPayload(type.c_str(), bytes.data(), bytes.size());
}

bool InxGUIContext::SetDragDropPayload(const std::string &type, const std::string &data)
{
    std::string bytes{'I', 'N', 'X', static_cast<char>(DragValueKind::String)};
    bytes.append(data);
    return ImGui::SetDragDropPayload(type.c_str(), bytes.data(), bytes.size());
}

void InxGUIContext::EndDragDropSource()
{
    ImGui::EndDragDropSource();
}

bool InxGUIContext::BeginDragDropTarget()
{
    return ImGui::BeginDragDropTarget();
}

bool InxGUIContext::BeginDragDropTargetRect(float minX, float minY, float maxX, float maxY, const std::string &targetId)
{
    ImGuiContext *context = ImGui::GetCurrentContext();
    if (context == nullptr || !context->DragDropActive)
        return false;
    const ImRect bounds(ImVec2(minX, minY), ImVec2(maxX, maxY));
    return ImGui::BeginDragDropTargetCustom(bounds, ImGui::GetID(targetId.c_str()));
}

bool InxGUIContext::AcceptDragDropPayload(const std::string &type, uint64_t *outData)
{
    const ImGuiPayload *preview = ImGui::GetDragDropPayload();
    if (GetDragValueKind(preview) != DragValueKind::UInt64 || !preview->IsDataType(type.c_str()))
        return false;
    const ImGuiPayload *payload = ImGui::AcceptDragDropPayload(type.c_str());
    if (payload) {
        std::memcpy(outData, DragValueData(payload), sizeof(*outData));
        return true;
    }
    return false;
}

bool InxGUIContext::AcceptDragDropPayload(const std::string &type, std::string *outData, int flags)
{
    const ImGuiPayload *preview = ImGui::GetDragDropPayload();
    if (GetDragValueKind(preview) != DragValueKind::String || !preview->IsDataType(type.c_str()))
        return false;
    const ImGuiPayload *payload = ImGui::AcceptDragDropPayload(type.c_str(), flags);
    if (payload) {
        ReadDragString(payload, outData);
        return true;
    }
    return false;
}

bool InxGUIContext::AcceptAnyDragDropPayload(std::string *outType, uint64_t *outU64, std::string *outStr,
                                             bool *outIsU64)
{
    const ImGuiPayload *preview = ImGui::GetDragDropPayload();
    const DragValueKind kind = GetDragValueKind(preview);
    if (kind == DragValueKind::Unknown)
        return false;
    const ImGuiPayload *acc = ImGui::AcceptDragDropPayload(preview->DataType);
    if (!acc)
        return false;
    outType->assign(preview->DataType);
    if (kind == DragValueKind::UInt64) {
        *outIsU64 = true;
        std::memcpy(outU64, DragValueData(acc), sizeof(*outU64));
        return true;
    }
    *outIsU64 = false;
    ReadDragString(acc, outStr);
    return true;
}

void InxGUIContext::EndDragDropTarget()
{
    ImGui::EndDragDropTarget();
}

void InxGUIContext::SetMouseCursor(int cursorType)
{
    ImGui::SetMouseCursor(static_cast<ImGuiMouseCursor>(cursorType));
}

// ========================================================================
// Scene View Input API implementation
// ========================================================================

bool InxGUIContext::IsMouseButtonDown(int button)
{
    return ImGui::IsMouseDown(button);
}

bool InxGUIContext::IsMouseButtonClicked(int button)
{
    return ImGui::IsMouseClicked(button);
}

bool InxGUIContext::IsMouseDoubleClicked(int button)
{
    return ImGui::IsMouseDoubleClicked(button);
}

bool InxGUIContext::IsMouseDragging(int button, float lockThreshold)
{
    return ImGui::IsMouseDragging(button, lockThreshold);
}

float InxGUIContext::GetMouseDragDeltaX(int button)
{
    // Use 0.0f threshold for immediate response (no lock threshold)
    return ImGui::GetMouseDragDelta(button, 0.0f).x;
}

float InxGUIContext::GetMousePosX()
{
    return ImGui::GetMousePos().x;
}

float InxGUIContext::GetMousePosY()
{
    return ImGui::GetMousePos().y;
}

float InxGUIContext::GetMouseWheelDelta()
{
    return ImGui::GetIO().MouseWheel;
}

bool InxGUIContext::IsKeyDown(int keyCode)
{
    return ImGui::IsKeyDown(static_cast<ImGuiKey>(keyCode));
}

bool InxGUIContext::IsKeyPressed(int keyCode)
{
    return ImGui::IsKeyPressed(static_cast<ImGuiKey>(keyCode));
}

bool InxGUIContext::IsKeyReleased(int keyCode)
{
    return ImGui::IsKeyReleased(static_cast<ImGuiKey>(keyCode));
}

bool InxGUIContext::IsWindowFocused(int flags)
{
    return ImGui::IsWindowFocused(flags);
}

bool InxGUIContext::IsWindowHovered(int flags)
{
    return ImGui::IsWindowHovered(flags);
}

bool InxGUIContext::WantTextInput()
{
    return ImGui::GetIO().WantTextInput;
}

void InxGUIContext::CaptureMouseFromApp(bool capture)
{
    ImGui::GetIO().WantCaptureMouse = capture;
}

void InxGUIContext::CaptureKeyboardFromApp(bool capture)
{
    ImGui::GetIO().WantCaptureKeyboard = capture;
}

void InxGUIContext::WarpMouseGlobal(float x, float y)
{
    SDL_Window *window = SDL_GetKeyboardFocus();
    if (window && !SDL_GetWindowRelativeMouseMode(window) && !SDL_GetWindowMouseGrab(window))
        SDL_WarpMouseGlobal(x, y);
}

float InxGUIContext::GetGlobalMousePosX()
{
    float gx = 0, gy = 0;
    SDL_GetGlobalMouseState(&gx, &gy);
    return gx;
}

float InxGUIContext::GetGlobalMousePosY()
{
    float gx = 0, gy = 0;
    SDL_GetGlobalMouseState(&gx, &gy);
    return gy;
}

void InxGUIContext::GetMainViewportBounds(float *x, float *y, float *w, float *h)
{
    ImGuiViewport *vp = ImGui::GetMainViewport();
    *x = vp->Pos.x;
    *y = vp->Pos.y;
    *w = vp->Size.x;
    *h = vp->Size.y;
}

void InxGUIContext::SetClipboardText(const std::string &text)
{
    ImGui::SetClipboardText(text.c_str());
}

std::string InxGUIContext::GetClipboardText()
{
    const char *t = ImGui::GetClipboardText();
    return t ? std::string(t) : std::string();
}

std::string InxGUIContext::InputTextMultiline(const std::string &label, const std::string &text, size_t bufferSize,
                                              float width, float height, int flags)
{
    if (!CanRenderWidgets())
        return text;

    const size_t capacity = std::max<size_t>(bufferSize, 1);
    std::vector<char> buffer(capacity, 0);
    const size_t copyLength = std::min(text.size(), capacity - 1);
    std::copy_n(text.begin(), copyLength, buffer.begin());
    ImGui::InputTextMultiline(label.c_str(), buffer.data(), buffer.size(), ImVec2(width, height), flags);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_area", label, true, label, std::nullopt, std::nullopt, std::string(buffer.data()));
    return std::string(buffer.data());
}

void InxGUIContext::GetDisplayBounds(float *x, float *y, float *w, float *h)
{
    int count = 0;
    SDL_DisplayID *displays = SDL_GetDisplays(&count);
    if (displays && count > 0) {
        SDL_Rect bounds{};
        if (SDL_GetDisplayBounds(displays[0], &bounds)) {
            *x = static_cast<float>(bounds.x);
            *y = static_cast<float>(bounds.y);
            *w = static_cast<float>(bounds.w);
            *h = static_cast<float>(bounds.h);
            SDL_free(displays);
            return;
        }
        SDL_free(displays);
    }
    // Fallback
    *x = 0;
    *y = 0;
    *w = 1920;
    *h = 1080;
}

// ==========================================================================
// Infinite drag — warp cursor to opposite screen edge when it hits a
// boundary, giving a Unity-style infinite-drag feel for DragFloat etc.
// SDL relative mouse mode conflicts with ImGui.
// ==========================================================================

void InxGUIContext::HandleDragCapture()
{
    if (!ImGui::IsItemActive() || !ImGui::IsMouseDragging(ImGuiMouseButton_Left))
        return;
    SDL_Window *window = SDL_GetKeyboardFocus();
    if (!window || SDL_GetWindowRelativeMouseMode(window) || SDL_GetWindowMouseGrab(window))
        return;
    float mx = 0.0f, my = 0.0f;
    if (!(SDL_GetGlobalMouseState(&mx, &my) & SDL_BUTTON_LMASK))
        return;

    const SDL_Point point{static_cast<int>(mx), static_cast<int>(my)};
    SDL_Rect bounds{};
    if (!SDL_GetDisplayBounds(SDL_GetDisplayForPoint(&point), &bounds))
        return;

    constexpr float margin = 2.0f;
    const float left = static_cast<float>(bounds.x) + margin;
    const float right = static_cast<float>(bounds.x + bounds.w) - margin;
    const float top = static_cast<float>(bounds.y) + margin;
    const float bottom = static_cast<float>(bounds.y + bounds.h) - margin;
    const float newMx = mx <= left ? right - margin : mx >= right ? left + margin : mx;
    const float newMy = my <= top ? bottom - margin : my >= bottom ? top + margin : my;
    if ((newMx != mx || newMy != my) && SDL_WarpMouseGlobal(newMx, newMy)) {
        // Backends report the warp jump on the next frame or one frame later.
        m_ignoreMouseDeltaUntilFrame = ImGui::GetFrameCount() + 2;
    }
}

void InxGUIContext::CompensateWarp()
{
    ImGuiIO &io = ImGui::GetIO();

    if (ImGui::GetFrameCount() <= m_ignoreMouseDeltaUntilFrame) {
        // Drop delta right after warp (teleport artifact).
        io.MouseDelta = ImVec2(0.0f, 0.0f);
        return;
    }

    // Safety net (same idea as Scene panel): ignore implausibly large deltas
    // during drag, which are almost always edge-wrap teleport artifacts.
    constexpr float kWarpJumpThreshold = 400.0f;
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
        (std::fabs(io.MouseDelta.x) > kWarpJumpThreshold || std::fabs(io.MouseDelta.y) > kWarpJumpThreshold)) {
        io.MouseDelta = ImVec2(0.0f, 0.0f);
    }
}

void InxGUIContext::SetWindowFontScale(float scale)
{
    ImGui::SetWindowFontScale(scale);
}

void InxGUIContext::DrawRect(float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                             float thickness, float rounding)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList) {
        ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->AddRect(ImVec2(minX, minY), ImVec2(maxX, maxY), col, rounding, 0, thickness);
    }
}

void InxGUIContext::DrawFilledRect(float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                                   float rounding)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList) {
        ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->AddRectFilled(ImVec2(minX, minY), ImVec2(maxX, maxY), col, rounding);
    }
}

void InxGUIContext::DrawFilledRectRotated(float minX, float minY, float maxX, float maxY, float r, float g, float b,
                                          float a, float rotation, bool mirrorH, bool mirrorV, float rounding)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList)
        return;
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    const int vtxStart = drawList->VtxBuffer.Size;
    drawList->AddRectFilled(ImVec2(minX, minY), ImVec2(maxX, maxY), col, rounding);

    rotation = std::fmod(rotation, 360.0f);
    if (rotation < 0.0f)
        rotation += 360.0f;
    if ((std::fabs(rotation) < 0.001f) && !mirrorH && !mirrorV)
        return;

    const float radians = rotation * 3.14159265358979f / 180.0f;
    const float cosA = std::cos(radians);
    const float sinA = std::sin(radians);
    const ImVec2 pivot((minX + maxX) * 0.5f, (minY + maxY) * 0.5f);
    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        ImVec2 local(drawList->VtxBuffer[i].pos.x - pivot.x, drawList->VtxBuffer[i].pos.y - pivot.y);
        if (mirrorH)
            local.x = -local.x;
        if (mirrorV)
            local.y = -local.y;
        const float rx = local.x * cosA - local.y * sinA;
        const float ry = local.x * sinA + local.y * cosA;
        drawList->VtxBuffer[i].pos = ImVec2(pivot.x + rx, pivot.y + ry);
    }
}

void InxGUIContext::DrawLine(float x1, float y1, float x2, float y2, float r, float g, float b, float a,
                             float thickness)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList) {
        ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->AddLine(ImVec2(x1, y1), ImVec2(x2, y2), col, thickness);
    }
}

void InxGUIContext::DrawCircle(float centerX, float centerY, float radius, float r, float g, float b, float a,
                               float thickness, int segments)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList) {
        ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->AddCircle(ImVec2(centerX, centerY), radius, col, segments, thickness);
    }
}

void InxGUIContext::DrawFilledCircle(float centerX, float centerY, float radius, float r, float g, float b, float a,
                                     int segments)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList) {
        ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->AddCircleFilled(ImVec2(centerX, centerY), radius, col, segments);
    }
}

void InxGUIContext::DrawImageRect(uint64_t textureId, float minX, float minY, float maxX, float maxY, float uv0_x,
                                  float uv0_y, float uv1_x, float uv1_y, float tintR, float tintG, float tintB,
                                  float tintA, float rotation, bool mirrorH, bool mirrorV, float rounding)
{
    if (textureId == 0)
        return;
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList)
        return;
    ImU32 tint = ImGui::ColorConvertFloat4ToU32(ImVec4(tintR, tintG, tintB, tintA));
    const int vtxStart = drawList->VtxBuffer.Size;
    if (rounding > 0.5f)
        drawList->AddImageRounded(ToImTextureID(textureId), ImVec2(minX, minY), ImVec2(maxX, maxY),
                                  ImVec2(uv0_x, uv0_y), ImVec2(uv1_x, uv1_y), tint, rounding);
    else
        drawList->AddImage(ToImTextureID(textureId), ImVec2(minX, minY), ImVec2(maxX, maxY), ImVec2(uv0_x, uv0_y),
                           ImVec2(uv1_x, uv1_y), tint);

    rotation = std::fmod(rotation, 360.0f);
    if (rotation < 0.0f)
        rotation += 360.0f;
    if ((std::fabs(rotation) < 0.001f) && !mirrorH && !mirrorV)
        return;

    const float radians = rotation * 3.14159265358979f / 180.0f;
    const float cosA = std::cos(radians);
    const float sinA = std::sin(radians);
    const ImVec2 pivot((minX + maxX) * 0.5f, (minY + maxY) * 0.5f);
    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        ImVec2 local(drawList->VtxBuffer[i].pos.x - pivot.x, drawList->VtxBuffer[i].pos.y - pivot.y);
        if (mirrorH)
            local.x = -local.x;
        if (mirrorV)
            local.y = -local.y;
        const float rx = local.x * cosA - local.y * sinA;
        const float ry = local.x * sinA + local.y * cosA;
        drawList->VtxBuffer[i].pos = ImVec2(pivot.x + rx, pivot.y + ry);
    }
}

void InxGUIContext::DrawFilledImage(uint64_t textureId, float minX, float minY, float maxX, float maxY, float u0,
                                    float v0, float u1, float v1, float r, float g, float b, float a, float amount,
                                    int method, int origin, bool clockwise, float rotation, bool mirrorH, bool mirrorV)
{
    if (auto *draw = ImGui::GetWindowDrawList())
        AppendFilledImage(*draw, ToImTextureID(textureId), minX, minY, maxX, maxY, u0, v0, u1, v1,
                          ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a)), amount, method, origin, clockwise,
                          rotation, mirrorH, mirrorV);
}

void InxGUIContext::DrawText(float x, float y, const std::string &text, float r, float g, float b, float a,
                             float fontSize)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList)
        return;
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    textlayout::TextLayoutParams params{text, "", fontSize, 0.0f, 1.0f, 0.0f};
    params.fontOverride = ImGui::GetFont();
    const textlayout::TextLayoutResult layout = textlayout::LayoutText(params);
    if (!layout.lines.empty()) {
        drawList->PushTextureID(ImGui::GetIO().Fonts->TexRef);
        textlayout::RenderLine(drawList, layout, layout.lines.front(), x, y, col);
        drawList->PopTextureID();
    }
}

void InxGUIContext::DrawTextAligned(float minX, float minY, float maxX, float maxY, const std::string &text, float r,
                                    float g, float b, float a, float alignX, float alignY, float fontSize, bool clip)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList)
        return;

    textlayout::TextLayoutParams params{text, "", fontSize, 0.0f, 1.0f, 0.0f};
    params.fontOverride = ImGui::GetFont();
    const textlayout::TextLayoutResult layout = textlayout::LayoutText(params);

    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));

    if (clip)
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);

    drawList->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    textlayout::RenderTextBox(drawList, minX, minY, maxX, maxY, layout, col, alignX, alignY);
    drawList->PopTextureID();

    if (clip)
        drawList->PopClipRect();
}

void InxGUIContext::DrawTextRotated90Aligned(float minX, float minY, float maxX, float maxY, const std::string &text,
                                             float r, float g, float b, float a, float alignX, float alignY,
                                             float fontSize, bool clockwise, bool clip)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList || text.empty())
        return;

    textlayout::TextLayoutParams params{text, "", fontSize, 0.0f, 1.0f, 0.0f};
    params.fontOverride = ImGui::GetFont();
    const textlayout::TextLayoutResult layout = textlayout::LayoutText(params);
    const ImVec2 textSize(layout.totalWidth, layout.totalHeight);

    float rotatedW = textSize.y;
    float rotatedH = textSize.x;
    float targetX = minX + (maxX - minX - rotatedW) * alignX;
    float targetY = minY + (maxY - minY - rotatedH) * alignY;

    const int vtxStart = drawList->VtxBuffer.Size;
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));

    if (clip)
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);

    drawList->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    textlayout::RenderTextBox(drawList, minX, minY, minX + layout.totalWidth, minY + layout.totalHeight, layout, col,
                              0.0f, 0.0f);
    drawList->PopTextureID();

    if (clip)
        drawList->PopClipRect();

    if (drawList->VtxBuffer.Size <= vtxStart)
        return;

    ImVec2 boundsMin(FLT_MAX, FLT_MAX);
    ImVec2 boundsMax(-FLT_MAX, -FLT_MAX);
    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        const ImVec2 &p = drawList->VtxBuffer[i].pos;
        boundsMin.x = std::min(boundsMin.x, p.x);
        boundsMin.y = std::min(boundsMin.y, p.y);
        boundsMax.x = std::max(boundsMax.x, p.x);
        boundsMax.y = std::max(boundsMax.y, p.y);
    }

    ImVec2 rotatedMin(FLT_MAX, FLT_MAX);
    ImVec2 rotatedMax(-FLT_MAX, -FLT_MAX);
    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        ImVec2 local(drawList->VtxBuffer[i].pos.x - boundsMin.x, drawList->VtxBuffer[i].pos.y - boundsMin.y);
        ImVec2 rotated = clockwise ? ImVec2(local.y, textSize.x - local.x) : ImVec2(textSize.y - local.y, local.x);
        drawList->VtxBuffer[i].pos = rotated;
        rotatedMin.x = std::min(rotatedMin.x, rotated.x);
        rotatedMin.y = std::min(rotatedMin.y, rotated.y);
        rotatedMax.x = std::max(rotatedMax.x, rotated.x);
        rotatedMax.y = std::max(rotatedMax.y, rotated.y);
    }

    ImVec2 delta(targetX - rotatedMin.x, targetY - rotatedMin.y);
    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        drawList->VtxBuffer[i].pos.x += delta.x;
        drawList->VtxBuffer[i].pos.y += delta.y;
    }
}

void InxGUIContext::DrawTextExAligned(float minX, float minY, float maxX, float maxY, const std::string &text, float r,
                                      float g, float b, float a, float alignX, float alignY, float fontSize,
                                      float wrapWidth, float rotation, bool mirrorH, bool mirrorV, bool clip,
                                      const std::string &fontPath, float lineHeight, float letterSpacing,
                                      const std::vector<std::string> &fallbackFontPaths)
{
    // Normalise rotation to [0, 360)
    rotation = std::fmod(rotation, 360.0f);
    if (rotation < 0.0f)
        rotation += 360.0f;

    // General path: layout the text inside the element box first, then transform
    // the generated vertices around the box center. This keeps editor and game
    // rendering aligned with the component's bounding box semantics.
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (!drawList || text.empty())
        return;

    const textlayout::TextLayoutResult layout =
        textlayout::LayoutText({text, fontPath, fontSize, wrapWidth, lineHeight, letterSpacing, fallbackFontPaths});
    const ImVec2 textSize(layout.totalWidth, layout.totalHeight);

    if (std::fabs(rotation) < 0.001f && !mirrorH && !mirrorV) {
        if (clip)
            drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);
        const ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
        drawList->PushTextureID(ImGui::GetIO().Fonts->TexRef);
        textlayout::RenderTextBox(drawList, minX, minY, maxX, maxY, layout, col, alignX, alignY);
        drawList->PopTextureID();
        if (clip)
            drawList->PopClipRect();
        return;
    }

    const ImVec2 pivot((minX + maxX) * 0.5f, (minY + maxY) * 0.5f);

    if (clip)
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);

    const int vtxStart = drawList->VtxBuffer.Size;
    ImU32 col = ImGui::ColorConvertFloat4ToU32(ImVec4(r, g, b, a));
    drawList->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    textlayout::RenderTextBox(drawList, minX, minY, maxX, maxY, layout, col, alignX, alignY);
    drawList->PopTextureID();

    if (clip)
        drawList->PopClipRect();

    if (drawList->VtxBuffer.Size <= vtxStart)
        return;

    // Compute sin/cos for arbitrary angle
    float radians = rotation * 3.14159265358979f / 180.0f;
    float cosA = std::cos(radians);
    float sinA = std::sin(radians);

    for (int i = vtxStart; i < drawList->VtxBuffer.Size; ++i) {
        ImVec2 local(drawList->VtxBuffer[i].pos.x - pivot.x, drawList->VtxBuffer[i].pos.y - pivot.y);
        if (mirrorH)
            local.x = -local.x;
        if (mirrorV)
            local.y = -local.y;
        float rx = local.x * cosA - local.y * sinA;
        float ry = local.x * sinA + local.y * cosA;
        drawList->VtxBuffer[i].pos = ImVec2(pivot.x + rx, pivot.y + ry);
    }
}

void InxGUIContext::DrawTextGeometry(float minX, float minY, float maxX, float maxY, textlayout::TextGeometry &geometry,
                                     float r, float g, float b, float a, float alignX, float alignY, float scale,
                                     float rotation, bool mirrorH, bool mirrorV, bool clip, float opacity,
                                     const std::array<float, 4> &materialColor)
{
    geometry.Prepare(scale);
    ImDrawList *draw = ImGui::GetWindowDrawList();
    const int firstVertex = draw->VtxBuffer.Size;
    draw->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    geometry.Render(*draw, minX, minY, maxX, maxY, {r, g, b, a}, alignX, alignY, scale, rotation, mirrorH, mirrorV,
                    false, clip, nullptr, 0, opacity);
    draw->PopTextureID();
    if (materialColor != std::array<float, 4>{1.f, 1.f, 1.f, 1.f}) {
        for (int index = firstVertex; index < draw->VtxBuffer.Size; ++index) {
            auto &vertex = draw->VtxBuffer[index];
            auto color = ImGui::ColorConvertU32ToFloat4(vertex.col);
            color.x *= materialColor[0];
            color.y *= materialColor[1];
            color.z *= materialColor[2];
            color.w *= materialColor[3];
            vertex.col = ImGui::ColorConvertFloat4ToU32(color);
        }
    }
}

std::pair<float, float> InxGUIContext::CalcTextSizeA(const std::string &text, float fontSize,
                                                     const std::string &fontPath, float lineHeight, float letterSpacing,
                                                     const std::vector<std::string> &fallbackFontPaths)
{
    const textlayout::TextLayoutResult layout =
        textlayout::LayoutText({text, fontPath, fontSize, 0.0f, lineHeight, letterSpacing, fallbackFontPaths});
    return {layout.totalWidth, layout.totalHeight};
}

std::pair<float, float> InxGUIContext::CalcTextSizeWrappedA(const std::string &text, float fontSize, float wrapWidth,
                                                            const std::string &fontPath, float lineHeight,
                                                            float letterSpacing,
                                                            const std::vector<std::string> &fallbackFontPaths)
{
    const textlayout::TextLayoutResult layout =
        textlayout::LayoutText({text, fontPath, fontSize, wrapWidth, lineHeight, letterSpacing, fallbackFontPaths});
    return {layout.totalWidth, layout.totalHeight};
}

void InxGUIContext::PushDrawListClipRect(float minX, float minY, float maxX, float maxY, bool intersectWithCurrent)
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList)
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), intersectWithCurrent);
}

void InxGUIContext::PopDrawListClipRect()
{
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    if (drawList)
        drawList->PopClipRect();
}

//  Batch property renderer


} // namespace infernux
