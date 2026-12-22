#include "InxGUIContext.h"
#include "EditorMenuItem.h"
#include "EditorWindowBounds.h"
#include "ImageFillDraw.h"
#include "InxGUISemantics.h"
#include "InxTextGeometry.h"
#include "InxTextLayout.h"
#include "NumericExpression.h"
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

float InxGUIContext::s_dpiScale = 1.0f;
ImFont *InxGUIContext::s_monoFont = nullptr;

int InxGUIContext::DrawVertexCursor() const
{
    return ImGui::GetWindowDrawList()->VtxBuffer.Size;
}

void InxGUIContext::ScaleDrawVertices(int first, float pivotX, float pivotY, float rotation, float scaleX, float scaleY)
{
    auto *draw = ImGui::GetWindowDrawList();
    if (first < 0 || first > draw->VtxBuffer.Size || !std::isfinite(scaleX) || !std::isfinite(scaleY))
        throw std::invalid_argument("Invalid UI-editor vertex scale range");
    const float angle = rotation * 0.017453292519943295f;
    const float cs = std::cos(angle), sn = std::sin(angle);
    for (int index = first; index < draw->VtxBuffer.Size; ++index) {
        auto &p = draw->VtxBuffer[index].pos;
        const float dx = p.x - pivotX, dy = p.y - pivotY;
        const float x = (dx * cs + dy * sn) * scaleX;
        const float y = (-dx * sn + dy * cs) * scaleY;
        p = ImVec2(pivotX + x * cs - y * sn, pivotY + x * sn + y * cs);
    }
}

float InxGUIContext::GetDpiScale() const
{
    return s_dpiScale;
}

float InxGUIContext::InspectorLabelWidth() const
{
    return ImGui::GetCursorPosX() +
           (std::max)(EditorThemeRegistry::Float("INSPECTOR_MIN_LABEL_WIDTH") * GetDpiScale(),
                      ImGui::GetContentRegionAvail().x * EditorThemeRegistry::Float("INSPECTOR_LABEL_FRACTION"));
}

void InxGUIContext::InspectorFieldLabel(const std::string &text, float valueColumn)
{
    if (valueColumn <= 0.0f)
        valueColumn = InspectorLabelWidth();
    FieldLabel(text, (std::max)(1.0f, valueColumn - ImGui::GetCursorPosX()));
    // SameLine's explicit offset includes GroupOffset. Inspector columns are
    // window-local coordinates, including inside nested serialized groups.
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorPosX(valueColumn);
    ImGui::SetNextItemWidth(-1.0f);
}

float InxGUIContext::TextLineHeightWithSpacing() const
{
    return ImGui::GetTextLineHeightWithSpacing();
}

void InxGUIContext::InspectorFieldInfo(const std::string &text, float valueColumn)
{
    const float dpi = GetDpiScale();
    ImGui::SetCursorPosX(valueColumn > 0.0f ? valueColumn : InspectorLabelWidth());
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(9.0f * dpi, ImGui::GetTextLineHeight()));
    const auto icon = EditorIcon("glyphs/info");
    if (icon)
        ImGui::GetWindowDrawList()->AddImage((ImTextureID)(intptr_t)icon, ImVec2(origin.x, origin.y + 2.0f * dpi),
                                             ImVec2(origin.x + 9.0f * dpi, origin.y + 11.0f * dpi), ImVec2(0, 0),
                                             ImVec2(1, 1), ImGui::GetColorU32(ImGuiCol_TextDisabled));
    ImGui::SameLine(0.0f, 4.0f * dpi);
    ImGui::PushStyleColor(ImGuiCol_Text, EditorThemeRegistry::Color("TEXT_DISABLED"));
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}

void InxGUIContext::ReadonlyField(const std::string &id, const std::string &text)
{
    const float dpi = GetDpiScale();
    const float height = ImGui::GetFrameHeight();
    const float width = (std::max)(1.0f, ImGui::GetContentRegionAvail().x - 20.0f * dpi);
    ImGui::InvisibleButton(id.c_str(), ImVec2(width, height));
    const ImVec2 lo = ImGui::GetItemRectMin();
    const ImVec2 hi = ImGui::GetItemRectMax();
    const ImU32 color = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    auto *draw = ImGui::GetWindowDrawList();
    for (float x = lo.x; x < hi.x; x += 5.0f * dpi) {
        const float end = (std::min)(x + 3.0f * dpi, hi.x);
        draw->AddLine(ImVec2(x, lo.y), ImVec2(end, lo.y), color, dpi);
        draw->AddLine(ImVec2(x, hi.y - dpi), ImVec2(end, hi.y - dpi), color, dpi);
    }
    for (float y = lo.y; y < hi.y; y += 5.0f * dpi) {
        const float end = (std::min)(y + 3.0f * dpi, hi.y);
        draw->AddLine(ImVec2(lo.x, y), ImVec2(lo.x, end), color, dpi);
        draw->AddLine(ImVec2(hi.x - dpi, y), ImVec2(hi.x - dpi, end), color, dpi);
    }
    PushMonoFont();
    draw->PushClipRect(lo, hi, true);
    draw->AddText(ImVec2(lo.x + 6.0f * dpi, lo.y + (height - ImGui::GetTextLineHeight()) * 0.5f), color, text.c_str());
    draw->PopClipRect();
    PopFont();
    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        ImGui::SetClipboardText(text.c_str());
    const auto lock = EditorIcon("glyphs/lock");
    if (lock)
        draw->AddImage((ImTextureID)(intptr_t)lock, ImVec2(hi.x + 5.0f * dpi, lo.y + 5.0f * dpi),
                       ImVec2(hi.x + 15.0f * dpi, lo.y + 15.0f * dpi), ImVec2(0, 0), ImVec2(1, 1), color);
}

void InxGUIContext::EmptyState(const std::string &id, const std::string &icon, const std::string &title,
                               const std::string &hint, float height, bool interactive)
{
    const float dpi = GetDpiScale();
    const ImVec2 size(ImGui::GetContentRegionAvail().x,
                      height > 0.0f ? height : (std::max)(100.0f * dpi, ImGui::GetContentRegionAvail().y));
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    if (interactive)
        ImGui::InvisibleButton(id.c_str(), size);
    else
        ImGui::Dummy(size);
    const float centerX = origin.x + size.x * 0.5f;
    const float centerY = origin.y + size.y * 0.5f;
    auto *draw = ImGui::GetWindowDrawList();
    const ImU32 dim = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const auto texture = EditorIcon(icon);
    if (texture)
        draw->AddImage((ImTextureID)(intptr_t)texture, ImVec2(centerX - 13.0f * dpi, centerY - 48.0f * dpi),
                       ImVec2(centerX + 13.0f * dpi, centerY - 22.0f * dpi), ImVec2(0, 0), ImVec2(1, 1), dim);
    const ImVec2 titleSize = ImGui::CalcTextSize(title.c_str());
    draw->AddText(ImVec2(centerX - titleSize.x * 0.5f, centerY - 10.0f * dpi), ImGui::GetColorU32(ImGuiCol_Text),
                  title.c_str());
    const ImVec2 hintSize = ImGui::CalcTextSize(hint.c_str());
    draw->PushClipRect(origin, ImVec2(origin.x + size.x, origin.y + size.y), true);
    draw->AddText(ImVec2(centerX - hintSize.x * 0.5f, centerY + 14.0f * dpi), dim, hint.c_str());
    draw->PopClipRect();
}

void InxGUIContext::DrawGradientRect(float x0, float y0, float x1, float y1, const std::array<float, 4> &left,
                                     const std::array<float, 4> &right)
{
    const auto l = ImGui::ColorConvertFloat4ToU32(ImVec4(left[0], left[1], left[2], left[3]));
    const auto r = ImGui::ColorConvertFloat4ToU32(ImVec4(right[0], right[1], right[2], right[3]));
    ImGui::GetWindowDrawList()->AddRectFilledMultiColor(ImVec2(x0, y0), ImVec2(x1, y1), l, r, r, l);
}

void InxGUIContext::DrawTriangleFilled(const std::array<float, 2> &a, const std::array<float, 2> &b,
                                       const std::array<float, 2> &c, const std::array<float, 4> &color)
{
    ImGui::GetWindowDrawList()->AddTriangleFilled(
        ImVec2(a[0], a[1]), ImVec2(b[0], b[1]), ImVec2(c[0], c[1]),
        ImGui::ColorConvertFloat4ToU32(ImVec4(color[0], color[1], color[2], color[3])));
}

void InxGUIContext::DrawPolyline(const std::vector<std::array<float, 2>> &points, const std::array<float, 4> &color,
                                 float thickness, bool closed)
{
    std::vector<ImVec2> vertices;
    vertices.reserve(points.size());
    for (const auto &point : points)
        vertices.emplace_back(point[0], point[1]);
    ImGui::GetWindowDrawList()->AddPolyline(
        vertices.data(), static_cast<int>(vertices.size()),
        ImGui::ColorConvertFloat4ToU32(ImVec4(color[0], color[1], color[2], color[3])),
        closed ? ImDrawFlags_Closed : ImDrawFlags_None, thickness);
}

void InxGUIContext::PushUIFont(float fontSize)
{
    ImGui::PushFont(ImGui::GetIO().FontDefault, fontSize * GetDpiScale());
}

void InxGUIContext::PushMonoFont()
{
    if (s_monoFont == nullptr)
        throw std::logic_error(
            "InxGUIContext::PushMonoFont(): mono font is not loaded; set_gui_fonts() must succeed first");
    // Size 0 keeps the current size, so window font scales still apply.
    ImGui::PushFont(s_monoFont, 0.0f);
}

void InxGUIContext::PopFont()
{
    ImGui::PopFont();
}

uint64_t InxGUIContext::EditorIcon(const std::string &name) const
{
    return resolveEditorIcon(name);
}

bool InxGUIContext::IconButton(const std::string &id, const std::string &icon, const std::string &tooltip, float width,
                               float height)
{
    ImGui::PushID(id.c_str());
    const bool clicked = ImGui::Button("##icon", ImVec2(width, height));
    const ImVec2 lo = ImGui::GetItemRectMin();
    const ImVec2 hi = ImGui::GetItemRectMax();
    const float size = (std::min)(16.0f * GetDpiScale(), (std::min)(hi.x - lo.x, hi.y - lo.y) - 6.0f * GetDpiScale());
    const auto texture = EditorIcon(icon);
    if (texture && size > 0.0f) {
        const ImVec2 a((lo.x + hi.x - size) * 0.5f, (lo.y + hi.y - size) * 0.5f);
        ImGui::GetWindowDrawList()->AddImage((ImTextureID)(intptr_t)texture, a, ImVec2(a.x + size, a.y + size),
                                             ImVec2(0, 0), ImVec2(1, 1), ImGui::GetColorU32(ImGuiCol_Text));
    }
    if (!tooltip.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", tooltip.c_str());
    ImGui::PopID();
    return clicked;
}

bool InxGUIContext::CanRenderWidgets() const
{
    ImGuiContext *context = ImGui::GetCurrentContext();
    if (context == nullptr || !context->WithinFrameScope || context->CurrentWindowStack.Size <= 0)
        return false;
    ImGuiWindow *stackWindow = context->CurrentWindowStack.back().Window;
    return stackWindow != nullptr && context->CurrentWindow == stackWindow;
}

void InxGUIContext::BeginFrameInteractionState()
{
    m_popupOwnedPointerAtFrameStart = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
}

bool InxGUIContext::IsPointerActivationBlockedByPopup() const
{
    return m_popupOwnedPointerAtFrameStart || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
}

namespace
{
ImTextureID ToImTextureID(uint64_t textureId)
{
    if constexpr (std::is_pointer_v<ImTextureID>) {
        return (ImTextureID)(static_cast<uintptr_t>(textureId));
    }
    return static_cast<ImTextureID>(textureId);
}

ImGuiPopupFlags ContextPopupFlagsForMouseButton(int mouseButton)
{
    switch (mouseButton) {
    case 0:
        return ImGuiPopupFlags_MouseButtonLeft;
    case 1:
        return ImGuiPopupFlags_MouseButtonRight;
    case 2:
        return ImGuiPopupFlags_MouseButtonMiddle;
    default:
        return ImGuiPopupFlags_MouseButtonRight;
    }
}

// Numeric values render in the `mono` face. A widget whose label is visible
// draws that label itself, so only hidden-label widgets switch faces; labels
// drawn beside the value (field label column) stay in `ui`.
class MonoValueFontScope
{
  public:
    explicit MonoValueFontScope(const char *label = "") : m_active(ImGui::FindRenderedTextEnd(label) == label)
    {
        if (!m_active)
            return;
        if (InxGUIContext::s_monoFont == nullptr)
            throw std::logic_error("Numeric field rendered before the mono GUI font was installed");
        ImGui::PushFont(InxGUIContext::s_monoFont, 0.0f);
    }
    ~MonoValueFontScope()
    {
        if (m_active)
            ImGui::PopFont();
    }
    MonoValueFontScope(const MonoValueFontScope &) = delete;
    MonoValueFontScope &operator=(const MonoValueFontScope &) = delete;

  private:
    bool m_active;
};

std::string WindowSemanticId(const std::string &name)
{
    const size_t separator = name.rfind("###");
    if (separator == std::string::npos || separator + 3 >= name.size())
        return name;
    return name.substr(separator + 3);
}

template <typename T> bool ApplyNumericInput(std::string_view text, T &value)
{
    if constexpr (std::is_integral_v<T>) {
        // Preserve the full integer range for literal input, including 64-bit fields.
        T literal;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, literal);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            value = literal;
            return true;
        }
    }
    const auto expression = NumericExpression::Parse(text);
    return expression && expression->Apply(value);
}

// Keep native drag/activation behavior. While the temporary text editor owns the
// field, defer author writes until confirmation so "10+4" never publishes "10".
bool DrawNumericDrag(const char *label, ImGuiDataType type, void *data, float speed, const void *min, const void *max,
                     const char *format, ImGuiSliderFlags flags)
{
    ImGuiContext &g = *GImGui;
    const ImGuiID id = ImGui::GetCurrentWindow()->GetID(label);
    const bool active = ImGui::TempInputIsActive(id);
    // Clicking a field earlier in the draw order may have transferred focus already.
    const bool pending = g.InputTextDeactivatedState.ID == id && g.DeactivatedItemData.ID == id &&
                         g.DeactivatedItemData.ElapseFrame >= g.FrameCount && g.DeactivatedItemData.HasBeenEditedBefore;
    if (!active && !pending)
        return ImGui::DragScalar(label, type, data, speed, min, max, format, flags);

    char text[256] = {};
    const char *original = active ? g.InputTextState.TextToRevertTo.Data : "";
    ImStrncpy(text, original, IM_COUNTOF(text));
    const bool enter = ImGui::InputText(label, text, IM_COUNTOF(text),
                                        ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue);
    g.LastItemData.StatusFlags &= ~ImGuiItemStatusFlags_Edited;
    if ((!enter && !ImGui::IsItemDeactivatedAfterEdit()) || !text[0] || std::strcmp(text, original) == 0)
        return false;

    auto apply = [&](auto *number) {
        auto next = *number;
        if (!ApplyNumericInput(text, next))
            return false;
        if (flags & ImGuiSliderFlags_ClampOnInput)
            ImGui::DataTypeClamp(type, &next, min, max);
        if (next == *number)
            return false;
        *number = next;
        ImGui::MarkItemEdited(id);
        return true;
    };
    switch (type) {
    case ImGuiDataType_Float:
        return apply(static_cast<float *>(data));
    case ImGuiDataType_S32:
        return apply(static_cast<int *>(data));
    case ImGuiDataType_S64:
        return apply(static_cast<int64_t *>(data));
    default:
        IM_ASSERT(false);
        return false;
    }
}

bool DrawLiveDragFloat(const char *label, float *value, float speed, float min = 0.0f, float max = 0.0f,
                       const char *format = "%.3f", ImGuiSliderFlags flags = ImGuiSliderFlags_None)
{
    return DrawNumericDrag(label, ImGuiDataType_Float, value, speed, &min, &max, format, flags);
}

bool DrawInspectorSliderScalar(const char *id, ImGuiDataType dataType, void *data, const void *minimum,
                               const void *maximum, float dpi)
{
    ImGuiWindow *window = ImGui::GetCurrentWindow();
    if (window->SkipItems)
        return false;

    ImGuiContext &g = *GImGui;
    const ImGuiID widgetId = window->GetID(id);
    const float width = ImGui::CalcItemWidth();
    const float height = ImGui::GetFrameHeight();
    const ImVec2 cursor = window->DC.CursorPos;
    const ImRect frame(cursor, ImVec2(cursor.x + width, cursor.y + height));

    ImGui::ItemSize(frame, g.Style.FramePadding.y);
    if (!ImGui::ItemAdd(frame, widgetId, &frame, ImGuiItemFlags_Inputable))
        return false;

    const char *format = ImGui::DataTypeGetInfo(dataType)->PrintFmt;
    const bool hovered = ImGui::ItemHoverable(frame, widgetId, g.LastItemData.ItemFlags);
    const bool clicked = hovered && ImGui::IsMouseClicked(0, ImGuiInputFlags_None, widgetId);
    const bool navActivated = g.NavActivateId == widgetId;

    if (clicked) {
        ImGui::SetKeyOwner(ImGuiKey_MouseLeft, widgetId);
        std::memcpy(&g.ActiveIdValueOnActivation, data, ImGui::DataTypeGetInfo(dataType)->Size);
    }
    if (clicked || navActivated) {
        ImGui::SetActiveID(widgetId, window);
        ImGui::SetFocusID(widgetId, window);
        ImGui::FocusWindow(window);
        g.ActiveIdUsingNavDirMask |= (1 << ImGuiDir_Left) | (1 << ImGuiDir_Right);
    }

    ImRect grab;
    const bool changed =
        ImGui::SliderBehavior(frame, widgetId, dataType, data, minimum, maximum, format, ImGuiSliderFlags_None, &grab);
    if (changed)
        ImGui::MarkItemEdited(widgetId);

    // 3 px hairline track, accent fill up to the grab, warm-white 8x14 grab.
    ImDrawList *drawList = window->DrawList;
    const bool active = g.ActiveId == widgetId;
    const float centerY = std::floor((frame.Min.y + frame.Max.y) * 0.5f);
    const float halfTrack = EditorThemeRegistry::Float("INSPECTOR_SLIDER_TRACK_HEIGHT") * dpi * 0.5f;
    const float linePad = EditorThemeRegistry::Float("INSPECTOR_SLIDER_LINE_PAD") * dpi;
    const float trackLeft = frame.Min.x + linePad;
    const float trackRight = frame.Max.x - linePad;
    const ImVec4 border = ImGui::GetStyleColorVec4(ImGuiCol_Border);
    const ImVec4 text = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    const float trackLift = hovered || active ? 0.20f : 0.10f;
    const ImVec4 trackColor(border.x + (text.x - border.x) * trackLift, border.y + (text.y - border.y) * trackLift,
                            border.z + (text.z - border.z) * trackLift, 1.0f);
    drawList->AddRectFilled(ImVec2(trackLeft, centerY - halfTrack), ImVec2(trackRight, centerY + halfTrack),
                            ImGui::GetColorU32(trackColor));

    if (grab.Max.x > grab.Min.x) {
        const float grabX = std::clamp(std::floor((grab.Min.x + grab.Max.x) * 0.5f), trackLeft, trackRight);
        drawList->AddRectFilled(ImVec2(trackLeft, centerY - halfTrack), ImVec2(grabX, centerY + halfTrack),
                                ImGui::GetColorU32(EditorThemeRegistry::Color("ROLE_ACCENT")));
        const float halfGrabW = EditorThemeRegistry::Float("INSPECTOR_SLIDER_GRAB_W") * dpi * 0.5f;
        const float halfGrabH =
            std::min(EditorThemeRegistry::Float("INSPECTOR_SLIDER_GRAB_H") * dpi, frame.GetHeight()) * 0.5f;
        drawList->AddRectFilled(ImVec2(grabX - halfGrabW, centerY - halfGrabH),
                                ImVec2(grabX + halfGrabW, centerY + halfGrabH),
                                ImGui::GetColorU32(active ? ImGuiCol_SliderGrabActive : ImGuiCol_SliderGrab));
    }

    if (g.NavId == widgetId)
        ImGui::RenderNavCursor(frame, widgetId);

    return changed;
}

} // namespace

void InxGUIContext::DrawRangedScalar(const char *baseId, ImGuiDataType type, void *value, const void *min,
                                     const void *max, float speed, const char *format)
{
    const float dpi = GetDpiScale();
    const ImGuiStyle &style = ImGui::GetStyle();
    const float spacing = style.ItemInnerSpacing.x;
    const float totalW = ImGui::CalcItemWidth();
    const float inputW = EditorThemeRegistry::Float("INSPECTOR_RANGED_INPUT_WIDTH") * dpi;
    const float sliderW = std::max(24.0f * dpi, totalW - inputW - spacing);

    ImGui::BeginGroup();
    ImGui::PushID(baseId);
    ImGui::SetNextItemWidth(sliderW);
    DrawInspectorSliderScalar("##slider", type, value, min, max, dpi);
    ImGui::SameLine(0.0f, spacing);
    ImGui::SetNextItemWidth(inputW);
    const auto inputId = ImGui::GetID("##input");
    if (ImGui::GetActiveID() == inputId)
        CompensateWarp();
    {
        MonoValueFontScope mono;
        if (type == ImGuiDataType_Float)
            DrawLiveDragFloat("##input", static_cast<float *>(value), speed, *static_cast<const float *>(min),
                              *static_cast<const float *>(max), format ? format : "%.3f", ImGuiSliderFlags_AlwaysClamp);
        else
            DrawNumericDrag("##input", type, value, speed, min, max, format, ImGuiSliderFlags_AlwaysClamp);
    }
    if (!ImGui::TempInputIsActive(inputId))
        HandleDragCapture();
    ImGui::DataTypeClamp(type, value, min, max);
    ImGui::PopID();
    ImGui::EndGroup();
}

/* basic text & labels */
void InxGUIContext::Label(const std::string &text)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text.c_str());
}

void InxGUIContext::TextWrapped(const std::string &text)
{
    ImGui::TextWrapped("%s", text.c_str());
}

/* buttons / clickables */
bool InxGUIContext::Button(const std::string &label, std::function<void()> onClick, float width, float height)
{
    bool clicked = ImGui::Button(label.c_str(), ImVec2(width, height));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("button", label);
    if (clicked && onClick)
        onClick();
    return clicked;
}

bool InxGUIContext::RadioButton(const std::string &label, bool active)
{
    const bool clicked = ImGui::RadioButton(label.c_str(), active);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("radio_button", label);
    return clicked;
}

static bool DrawEditorSelectable(const std::string &label, bool selected, int flags, float width, float height,
                                 float dpi)
{
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float rowWidth = width > 0 ? width : ImGui::GetContentRegionAvail().x;
    const float rowHeight = height > 0
                                ? height
                                : std::max(ImGui::GetFontSize(), EditorThemeRegistry::Float("EDITOR_ROW_HEIGHT") * dpi -
                                                                     ImGui::GetStyle().ItemSpacing.y);
    ImGui::PushStyleColor(ImGuiCol_Header, EditorThemeRegistry::Color("ROW_SELECTED"));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, EditorThemeRegistry::Color("ROLE_BG_HOVER"));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, EditorThemeRegistry::Color("ROW_SELECTED"));
    // Preserve the caller's native id while separating its hit area from the
    // padded caption. This also keeps hidden-label custom rows unchanged.
    ImGui::PushOverrideID(ImGui::GetID(label.c_str()));
    const bool clicked = ImGui::Selectable("", selected, flags, ImVec2(rowWidth, rowHeight));
    ImGui::PopID();
    const ImVec2 minimum = ImGui::GetItemRectMin(), maximum = ImGui::GetItemRectMax();
    if (selected)
        ImGui::GetWindowDrawList()->AddRectFilled(minimum, ImVec2(minimum.x + 2 * dpi, maximum.y),
                                                  ImGui::GetColorU32(EditorThemeRegistry::Color("ROLE_ACCENT")));
    const ImVec2 captionMin(origin.x + 8 * dpi, origin.y);
    const ImVec2 captionMax(std::max(captionMin.x, origin.x + rowWidth - 8 * dpi), origin.y + rowHeight);
    const ImRect clip(captionMin, captionMax);
    ImGui::RenderTextClipped(captionMin, captionMax, label.c_str(), ImGui::FindRenderedTextEnd(label.c_str()), nullptr,
                             ImVec2(0, 0.5f), &clip);
    ImGui::PopStyleColor(3);
    return clicked;
}

bool InxGUIContext::Selectable(const std::string &label, bool selected, int flags, float width, float height)
{
    const bool clicked = DrawEditorSelectable(label, selected, flags, width, height, GetDpiScale());
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("selectable", label);
    return clicked;
}

bool InxGUIContext::SelectableRow(const std::string &label, bool selected, const std::string &status,
                                  const std::array<float, 4> &statusColor, float height, float paddingX)
{
    if (ImGui::GetCurrentWindow()->SkipItems)
        return false;
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float rowHeight = std::max(height, ImGui::GetTextLineHeight());
    const float inset = std::clamp(paddingX, 0.0f, width * 0.5f);
    // Selectable owns the full-row input/background. Draw both captions inside
    // that row using the same font, inset and vertical alignment.
    const size_t idStart = label.find("###");
    const std::string widgetId = idStart == std::string::npos ? "##" + label : label.substr(idStart);
    const bool clicked = DrawEditorSelectable(widgetId, selected, 0, width, rowHeight, GetDpiScale());
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("selectable", label);

    const ImVec2 statusSize = ImGui::CalcTextSize(status.c_str());
    const float right = origin.x + width - inset;
    const float statusLeft = std::max(origin.x + inset, right - statusSize.x);
    const ImRect nameClip(ImVec2(origin.x + inset, origin.y),
                          ImVec2(std::max(origin.x + inset, statusLeft - inset), origin.y + rowHeight));
    ImGui::RenderTextClipped(nameClip.Min, nameClip.Max, label.c_str(), ImGui::FindRenderedTextEnd(label.c_str()),
                             nullptr, ImVec2(0.0f, 0.5f), &nameClip);
    const ImRect statusClip(ImVec2(statusLeft, origin.y), ImVec2(right, origin.y + rowHeight));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(statusColor[0], statusColor[1], statusColor[2], statusColor[3]));
    ImGui::RenderTextClipped(statusClip.Min, statusClip.Max, status.c_str(), nullptr, &statusSize, ImVec2(1.0f, 0.5f),
                             &statusClip);
    ImGui::PopStyleColor();
    return clicked;
}

int InxGUIContext::SelectableListClipped(size_t itemCount, const std::function<std::string(size_t)> &labelAt)
{
    if (!labelAt || itemCount == 0)
        return -1;
    if (itemCount > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("SelectableListClipped item count exceeds ImGuiListClipper range");

    int selectedIndex = -1;
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(itemCount));
    while (clipper.Step()) {
        for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
            ImGui::PushID(index);
            const std::string label = labelAt(static_cast<size_t>(index));
            const bool clicked = ImGui::Selectable(label.c_str(), false);
            if (InxGUISemantics::IsCaptureEnabled())
                RecordSemanticItem("selectable", label);
            ImGui::PopID();
            if (clicked && selectedIndex < 0)
                selectedIndex = index;
        }
    }
    return selectedIndex;
}

/* value editors */
bool InxGUIContext::Checkbox(const std::string &label, bool *value)
{
    // Unified compact checkbox (75% square, ambient-size label) everywhere,
    // matching CheckboxInspector. Semantics are recorded here.
    const bool changed = CheckboxInspector(label, value);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("checkbox", label, true, "", *value);
    return changed;
}

namespace
{

bool DrawInspectorCheckboxSquare(const std::string &label, bool *value, std::string *outVisible, float dpi,
                                 bool framedRow = false)
{
    // Split "Visible##id" so only the square is drawn — label text stays at
    // the ambient font size.
    std::string visible;
    std::string id;
    const size_t hashPos = label.find("##");
    if (hashPos != std::string::npos) {
        visible = label.substr(0, hashPos);
        id = label.substr(hashPos);
    } else {
        visible = label;
        id = "##inx_cb_" + label;
    }
    if (id.empty() || id == "##")
        id = "##inx_cb";

    ImGuiWindow *window = ImGui::GetCurrentWindow();
    if (window->SkipItems)
        return false;

    // One fixed square size everywhere. The square and its optional label are
    // submitted as one item so ImGui advances the row exactly once.
    const float boxSize = EditorThemeRegistry::Float("INSPECTOR_CHECKBOX_BOX_PX") * dpi;
    const float textHeight = ImGui::GetTextLineHeight();
    const float rowHeight = (std::max)(boxSize, framedRow ? ImGui::GetFrameHeight() : textHeight);
    const float labelWidth = visible.empty() ? 0.0f : ImGui::CalcTextSize(visible.c_str()).x;
    const float labelSpacing = visible.empty() ? 0.0f : ImGui::GetStyle().ItemInnerSpacing.x;
    const float itemWidth = boxSize + labelSpacing + labelWidth;

    const bool clicked = ImGui::InvisibleButton(id.c_str(), ImVec2(itemWidth, rowHeight));
    const bool hovered = ImGui::IsItemHovered();

    const ImVec2 itemMin = ImGui::GetItemRectMin();
    const float boxOffsetY = (rowHeight - boxSize) * 0.5f;
    const ImVec2 boxMin(itemMin.x, itemMin.y + boxOffsetY);
    const ImVec2 boxMax(itemMin.x + boxSize, itemMin.y + boxOffsetY + boxSize);
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    const bool mixed = (GImGui->LastItemData.ItemFlags & ImGuiItemFlags_MixedValue) != 0;
    const ImU32 accent = ImGui::GetColorU32(EditorThemeRegistry::Color("ROLE_ACCENT"));
    const ImU32 bgColor =
        *value && !mixed ? accent : ImGui::GetColorU32(hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg);
    const ImU32 borderColor = hovered || mixed || *value ? accent : ImGui::GetColorU32(ImGuiCol_TextDisabled);
    drawList->AddRectFilled(boxMin, boxMax, bgColor, 0.0f);
    drawList->AddRect(boxMin, boxMax, borderColor, 0.0f, 0, 1.0f * dpi);

    if (mixed) {
        const float y = (boxMin.y + boxMax.y) * 0.5f;
        drawList->AddLine(ImVec2(boxMin.x + 3.0f * dpi, y), ImVec2(boxMax.x - 3.0f * dpi, y), accent, 2.0f * dpi);
    } else if (*value) {
        const ImU32 checkColor = ImGui::GetColorU32(ImGuiCol_Text);
        const float s = boxSize;
        const ImVec2 check[3] = {
            {boxMin.x + s * 0.18f, boxMin.y + s * 0.52f},
            {boxMin.x + s * 0.42f, boxMin.y + s * 0.76f},
            {boxMin.x + s * 0.84f, boxMin.y + s * 0.26f},
        };
        drawList->AddPolyline(check, 3, checkColor, ImDrawFlags_None, 2.0f * dpi);
    }

    if (clicked)
        *value = !*value;

    if (!visible.empty()) {
        const ImVec2 textPos(boxMax.x + labelSpacing, itemMin.y + (rowHeight - textHeight) * 0.5f);
        drawList->AddText(textPos, ImGui::GetColorU32(ImGuiCol_Text), visible.c_str());
    }

    if (outVisible)
        *outVisible = std::move(visible);
    return clicked;
}

} // namespace

bool InxGUIContext::CheckboxInspector(const std::string &label, bool *value)
{
    // Semantics are recorded by callers (they own the semantic id).
    return DrawInspectorCheckboxSquare(label, value, nullptr, GetDpiScale());
}

bool InxGUIContext::CheckboxField(const std::string &label, bool *value)
{
    // Inspector values share the input frame's height. Menus and component
    // header overlays keep their compact checkbox footprint.
    const bool changed = DrawInspectorCheckboxSquare(label, value, nullptr, GetDpiScale(), true);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("checkbox", label, true, "", *value);
    return changed;
}

void InxGUIContext::IntSlider(const std::string &label, int *value, int min, int max)
{
    DrawRangedScalar(label.c_str(), ImGuiDataType_S32, value, &min, &max, 0.0f);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("int_slider", label, true, "", std::nullopt, static_cast<double>(*value));
}

void InxGUIContext::FloatSlider(const std::string &label, float *value, float min, float max, const char *format)
{
    DrawRangedScalar(label.c_str(), ImGuiDataType_Float, value, &min, &max, 0.0f, format);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("float_slider", label, true, "", std::nullopt, static_cast<double>(*value));
}

bool InxGUIContext::DragFloat(const std::string &label, float *value, float speed, float min, float max,
                              const char *fmt, float power, const std::string &semanticId)
{
    CompensateWarp();
    (void)power;
    const ImGuiSliderFlags flags = min < max ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;
    bool changed = false;
    {
        MonoValueFontScope mono(label.c_str());
        changed = DrawLiveDragFloat(label.c_str(), value, speed, min, max, fmt, flags);
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("drag_float", label, true, semanticId, std::nullopt, static_cast<double>(*value));
    HandleDragCapture();
    return changed;
}

bool InxGUIContext::DragInt(const std::string &label, int *value, float speed, int min, int max, const char *fmt)
{
    CompensateWarp();
    const ImGuiSliderFlags flags = min < max ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;
    bool changed = false;
    {
        MonoValueFontScope mono(label.c_str());
        changed = DrawNumericDrag(label.c_str(), ImGuiDataType_S32, value, speed, &min, &max, fmt, flags);
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("drag_int", label, true, "", std::nullopt, static_cast<double>(*value));
    HandleDragCapture();
    return changed;
}

void InxGUIContext::TextInput(const std::string &label, char *buffer, size_t bufferSize)
{
    ImGui::InputText(label.c_str(), buffer, bufferSize);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_input", label, true, "", std::nullopt, std::nullopt, std::string(buffer));
}

void InxGUIContext::TextArea(const std::string &label, char *buffer, size_t bufferSize)
{
    ImGui::InputTextMultiline(label.c_str(), buffer, bufferSize, ImVec2(-FLT_MIN, 100.0f * GetDpiScale()));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_area", label, true, "", std::nullopt, std::nullopt, std::string(buffer));
}

bool InxGUIContext::TextInput(const std::string &label, std::string &value)
{
    const bool changed = ImGui::InputText(label.c_str(), &value);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_input", label, true, "", std::nullopt, std::nullopt, value);
    return changed;
}

bool InxGUIContext::TextArea(const std::string &label, std::string &value)
{
    const bool changed = ImGui::InputTextMultiline(label.c_str(), &value, ImVec2(-FLT_MIN, 100.0f * GetDpiScale()));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_area", label, true, "", std::nullopt, std::nullopt, value);
    return changed;
}

bool InxGUIContext::InputTextWithHint(const std::string &label, const std::string &hint, std::string &value, int flags)
{
    const bool changed = ImGui::InputTextWithHint(label.c_str(), hint.c_str(), &value, flags);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_input", label.empty() || label.rfind("##", 0) == 0 ? hint : label, true, label,
                           std::nullopt, std::nullopt, value);
    return changed;
}

bool InxGUIContext::InputTextWithHint(const std::string &label, const std::string &hint, char *buffer,
                                      size_t bufferSize, int flags)
{
    const bool changed = ImGui::InputTextWithHint(label.c_str(), hint.c_str(), buffer, bufferSize, flags);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("text_input", label.empty() || label.rfind("##", 0) == 0 ? hint : label, true, label,
                           std::nullopt, std::nullopt, std::string(buffer));
    return changed;
}

bool InxGUIContext::InputInt(const std::string &label, int *value, int step, int stepFast, int flags,
                             const std::string &semanticId)
{
    bool changed = false;
    {
        MonoValueFontScope mono(label.c_str());
        changed = ImGui::InputInt(label.c_str(), value, step, stepFast, flags);
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("int_input", label, true, semanticId, std::nullopt, static_cast<double>(*value));
    return changed;
}

bool InxGUIContext::InputUInt(const std::string &label, uint32_t *value, uint32_t step, uint32_t stepFast, int flags,
                              const std::string &semanticId)
{
    bool changed = false;
    {
        MonoValueFontScope mono(label.c_str());
        changed = ImGui::InputScalar(label.c_str(), ImGuiDataType_U32, value, &step, &stepFast, "%u", flags);
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("uint_input", label, true, semanticId, std::nullopt, static_cast<double>(*value));
    return changed;
}

bool InxGUIContext::InputFloat(const std::string &label, float *value, float step, float stepFast, int flags,
                               const std::string &semanticId)
{
    bool changed = false;
    {
        MonoValueFontScope mono(label.c_str());
        changed =
            ImGui::InputFloat(label.c_str(), value, step, stepFast, "%.3f", static_cast<ImGuiInputTextFlags>(flags));
    }
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("float_input", label, true, semanticId, std::nullopt, static_cast<double>(*value));
    return changed;
}
void InxGUIContext::ColorEdit(const std::string &label, float color[4], bool hdr)
{
    const ImGuiColorEditFlags flags = hdr ? ImGuiColorEditFlags_HDR | ImGuiColorEditFlags_Float |
                                                ImGuiColorEditFlags_DisplayRGB | ImGuiColorEditFlags_InputRGB
                                          : ImGuiColorEditFlags_None;
    ImGui::ColorEdit4(label.c_str(), color, flags);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("color_edit", label);
}

bool InxGUIContext::ColorSwatch(const std::string &id, const std::array<float, 4> &color, float width, float height,
                                bool hdr)
{
    const float dpi = GetDpiScale();
    const float w = width > 0 ? width : ImGui::GetContentRegionAvail().x;
    const float h = height > 0 ? height : ImGui::GetFrameHeight();
    const bool clicked = ImGui::InvisibleButton(id.c_str(), ImVec2(w, h));
    const ImVec2 lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
    auto *draw = ImGui::GetWindowDrawList();
    const float peak = std::max(1.0f, std::max(color[0], std::max(color[1], color[2])));
    const ImVec4 base(color[0] / peak, color[1] / peak, color[2] / peak, std::clamp(color[3], 0.0f, 1.0f));
    const float hexWidth = w >= 190 * dpi ? 96 * dpi : 0;
    const float swatchRight = hi.x - hexWidth;
    const float split = lo.x + (swatchRight - lo.x) * 0.62f;
    draw->AddRectFilled(lo, ImVec2(split, hi.y), ImGui::GetColorU32(ImVec4(base.x, base.y, base.z, 1)));
    ImGui::RenderColorRectWithAlphaCheckerboard(draw, ImVec2(split, lo.y), ImVec2(swatchRight, hi.y),
                                                ImGui::GetColorU32(base), 5 * dpi, ImVec2(0, 0), 0);
    PushMonoFont();
    const float size = EditorThemeRegistry::Float("EDITOR_SMALL_FONT_SIZE") * dpi;
    const float textY = (lo.y + hi.y - size) * 0.5f;
    if (hexWidth > 0) {
        draw->AddRectFilled(ImVec2(swatchRight, lo.y), hi, ImGui::GetColorU32(ImGuiCol_FrameBg));
        char text[12];
        snprintf(text, sizeof(text), "#%02X%02X%02X%02X",
                 static_cast<unsigned>(std::round(std::clamp(base.x, 0.0f, 1.0f) * 255)),
                 static_cast<unsigned>(std::round(std::clamp(base.y, 0.0f, 1.0f) * 255)),
                 static_cast<unsigned>(std::round(std::clamp(base.z, 0.0f, 1.0f) * 255)),
                 static_cast<unsigned>(std::round(base.w * 255)));
        const float textWidth = ImGui::GetFont()->CalcTextSizeA(size, FLT_MAX, 0, text).x;
        draw->AddText(ImGui::GetFont(), size, ImVec2(swatchRight + (hexWidth - textWidth) * 0.5f, textY),
                      ImGui::GetColorU32(EditorThemeRegistry::Color("ROLE_TEXT_DIM")), text);
    }
    if (hdr && peak > 1.0f && split - lo.x > 72 * dpi) {
        char label[32];
        snprintf(label, sizeof(label), "HDR ×%.2g", static_cast<double>(peak));
        const float luminance = base.x * 0.2126f + base.y * 0.7152f + base.z * 0.0722f;
        draw->AddText(ImGui::GetFont(), size, ImVec2(lo.x + 6 * dpi, textY),
                      ImGui::GetColorU32(EditorThemeRegistry::Color(luminance > 0.45f ? "ROLE_BG_BASE" : "ROLE_TEXT")),
                      label);
    }
    PopFont();
    const bool focused = ImGui::IsItemActive() || ImGui::IsItemFocused();
    const ImVec4 accent = EditorThemeRegistry::Color("ROLE_ACCENT");
    draw->AddRect(lo, hi, ImGui::GetColorU32(focused ? accent : EditorThemeRegistry::Color("ROLE_BORDER")));
    if (focused)
        draw->AddRect(ImVec2(lo.x - dpi, lo.y - dpi), ImVec2(hi.x + dpi, hi.y + dpi),
                      ImGui::GetColorU32(ImVec4(accent.x, accent.y, accent.z, 0.35f)));
    return clicked;
}

bool InxGUIContext::ColorPicker(const std::string &label, float color[4], int flags)
{
    const bool changed = ImGui::ColorPicker4(label.c_str(), color, static_cast<ImGuiColorEditFlags>(flags));
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("color_picker", label);
    return changed;
}

// Unity-style helper: label on the left, DragFloatN on the right.
static uint32_t CaptureEditLifecycle(bool changed)
{
    uint32_t flags = changed ? InxGUIContext::EditChanged : 0u;
    if (ImGui::IsItemActive())
        flags |= InxGUIContext::EditActive;
    if (ImGui::IsItemActivated())
        flags |= InxGUIContext::EditActivated;
    if (ImGui::IsItemDeactivatedAfterEdit())
        flags |= InxGUIContext::EditDeactivatedAfterEdit;
    if (ImGui::IsItemDeactivated())
        flags |= InxGUIContext::EditDeactivated;
    return flags;
}

static uint32_t LabeledDragFloatN(InxGUIContext &ctx, const char *label, float *value, int components, float speed,
                                  float labelWidth = 0.0f, const std::string &axisSemanticBase = "")
{
    const bool visibleLabel = ImGui::FindRenderedTextEnd(label) != label;
    if (visibleLabel) {
        ctx.InspectorFieldLabel(label, labelWidth);
    }
    float avail = ImGui::GetContentRegionAvail().x;
    ImGui::SetNextItemWidth(avail);
    std::string hiddenLabel = visibleLabel ? std::string("##") + label : std::string(label);
    MonoValueFontScope mono;

    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    uint32_t lifecycle = 0;
    const bool captureAxes = captureSemantics && components >= 2 && components <= 4 && !axisSemanticBase.empty();
    static constexpr const char *kAxisNames[] = {"x", "y", "z", "w"};
    static constexpr const char *kAxisLabels[] = {"X", "Y", "Z", "W"};
    if (components >= 2 && components <= 4) {
        // Observation must not change widget identity while text input is active.
        // Capture each scalar before EndGroup replaces the last item's data.
        ImGui::BeginGroup();
        ImGui::PushID(hiddenLabel.c_str());
        ImGui::PushMultiItemsWidths(components, ImGui::CalcItemWidth());
        for (int axis = 0; axis < components; ++axis) {
            ImGui::PushID(axis);
            if (axis > 0)
                ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
            const bool changed = DrawLiveDragFloat("##axis_value", &value[axis], speed);
            lifecycle |= CaptureEditLifecycle(changed);
            if (captureAxes)
                ctx.RecordSemanticItem("vector_axis", kAxisLabels[axis], true,
                                       axisSemanticBase + "." + kAxisNames[axis], std::nullopt,
                                       static_cast<double>(value[axis]));
            ImGui::PopID();
            ImGui::PopItemWidth();
        }
        ImGui::PopID();
        ImGui::EndGroup();
    } else {
        const bool changed = DrawLiveDragFloat(hiddenLabel.c_str(), value, speed);
        lifecycle = CaptureEditLifecycle(changed);
    }
    if (captureSemantics)
        ctx.RecordSemanticItem("vector", label);
    return lifecycle;
}

void InxGUIContext::Vector2Control(const std::string &label, float value[2], float speed, float labelWidth,
                                   const std::string &axisSemanticBase)
{
    CompensateWarp();
    m_lastEditLifecycleFlags = LabeledDragFloatN(*this, label.c_str(), value, 2, speed, labelWidth, axisSemanticBase);
    HandleDragCapture();
}

void InxGUIContext::Vector3Control(const std::string &label, float value[3], float speed, float labelWidth,
                                   const std::string &axisSemanticBase)
{
    CompensateWarp();
    m_lastEditLifecycleFlags = LabeledDragFloatN(*this, label.c_str(), value, 3, speed, labelWidth, axisSemanticBase);
    HandleDragCapture();
}

void InxGUIContext::Vector4Control(const std::string &label, float value[4], float speed, float labelWidth)
{
    CompensateWarp();
    m_lastEditLifecycleFlags = LabeledDragFloatN(*this, label.c_str(), value, 4, speed, labelWidth);
    HandleDragCapture();
}

/* combo & lists */
bool InxGUIContext::Combo(const std::string &label, int *currentItem, const std::vector<std::string> &items,
                          int popupMaxHeightInItems)
{
    if (currentItem == nullptr)
        return false;
    if (ImGui::GetCurrentWindow()->SkipItems)
        return false;

    ImGuiContext &context = *ImGui::GetCurrentContext();
    if (popupMaxHeightInItems >= 0 &&
        (context.NextWindowData.HasFlags & ImGuiNextWindowDataFlags_HasSizeConstraint) == 0) {
        // Rows inside the popup use the popup content spacing, not the panel's.
        const float rowSpacing = EditorThemeRegistry::Vec2("POPUP_ITEM_SPC").y * s_dpiScale;
        const float windowPadding = EditorThemeRegistry::Vec2("POPUP_WIN_PAD").y * s_dpiScale;
        const float popupMaxHeight = (context.FontSize + rowSpacing) * static_cast<float>(popupMaxHeightInItems) -
                                     rowSpacing + windowPadding * 2.0f;
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(FLT_MAX, std::max(0.0f, popupMaxHeight)));
    }

    const bool hasSelection = *currentItem >= 0 && *currentItem < static_cast<int>(items.size());
    const std::string preview = hasSelection ? items[*currentItem] : std::string{};
    const bool open = BeginCombo(label, preview);

    const size_t hiddenMarker = label.find("##");
    const std::string semanticBase =
        hiddenMarker != std::string::npos && hiddenMarker + 2 < label.size() ? label.substr(hiddenMarker + 2) : label;
    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    if (!open) {
        if (captureSemantics)
            RecordSemanticItem("combo", preview.empty() ? label : preview, true, semanticBase, std::nullopt,
                               std::nullopt, preview);
        return false;
    }

    if (captureSemantics)
        RecordSemanticWindow("combo_popup", preview.empty() ? label : preview, semanticBase);
    bool changed = false;
    for (int index = 0; index < static_cast<int>(items.size()); ++index) {
        ImGui::PushID(index);
        const bool selected = index == *currentItem;
        if (ImGui::Selectable(items[index].c_str(), selected)) {
            *currentItem = index;
            changed = true;
        }
        if (captureSemantics)
            RecordSemanticItem("combo_option", items[index], true, semanticBase + ":option:" + std::to_string(index));
        if (selected)
            ImGui::SetItemDefaultFocus();
        ImGui::PopID();
    }
    EndCombo();

    // EndCombo restores its parent's LastItemData. Capturing it after
    // BeginCombo would capture the popup window header when the menu is open.
    if (changed)
        ImGui::MarkItemEdited(context.LastItemData.ID);
    if (captureSemantics)
        RecordSemanticItem("combo", preview.empty() ? label : preview, true, semanticBase, std::nullopt, std::nullopt,
                           preview);
    return changed;
}

uint64_t InxGUIContext::FlagsCombo(const std::string &label, uint64_t value, const std::vector<std::string> &items,
                                   const std::vector<uint64_t> &masks, const std::string &preview)
{
    if (items.size() != masks.size())
        throw std::invalid_argument("FlagsCombo requires one mask for each label");
    if (ImGui::GetCurrentWindow()->SkipItems)
        return value;
    auto &context = *ImGui::GetCurrentContext();
    const uint64_t previous = value;
    const bool open = BeginCombo(label, preview);
    const auto marker = label.find("##");
    const std::string semanticBase = marker == std::string::npos ? label : label.substr(marker + 2);
    const bool capture = InxGUISemantics::IsCaptureEnabled();
    if (!open) {
        if (capture)
            RecordSemanticItem("combo", preview, true, semanticBase, std::nullopt, std::nullopt, std::to_string(value));
        return value;
    }
    if (capture)
        RecordSemanticWindow("combo_popup", preview, semanticBase);
    for (size_t index = 0; index < items.size(); ++index) {
        ImGui::PushID(static_cast<int>(index));
        const uint64_t mask = masks[index];
        bool checked = mask == 0 ? value == 0 : (value & mask) == mask;
        if (ImGui::Checkbox(items[index].c_str(), &checked))
            value = mask == 0 ? 0 : checked ? value | mask : value & ~mask;
        if (capture)
            RecordSemanticItem("combo_option", items[index], true, semanticBase + ":option:" + std::to_string(index),
                               mask == 0 ? value == 0 : (value & mask) == mask);
        ImGui::PopID();
    }
    EndCombo();
    if (value != previous)
        ImGui::MarkItemEdited(context.LastItemData.ID);
    if (capture)
        RecordSemanticItem("combo", preview, true, semanticBase, std::nullopt, std::nullopt, std::to_string(value));
    return value;
}

namespace
{
// ─── Unity-style popup / menu chrome ─────────────────────────────────────
// Every popup uses DPI-scaled padding and row spacing. One style stack entry
// per popup/menu window keeps nested Begin/End pairs balanced.
struct PopupContentStyle
{
    int styleVars = 0;
    int styleColors = 0;
};
std::vector<PopupContentStyle> s_popupContentStyleStack;

// Floating layers get a 1 px edge lifted above the panel hairline so a popup
// reads as raised over the surface it covers. Begin latches it for the frame.
ImVec4 PopupEdgeColor()
{
    const ImVec4 border = ImGui::GetStyleColorVec4(ImGuiCol_Border);
    const ImVec4 text = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    constexpr float lift = 0.12f;
    return ImVec4(border.x + (text.x - border.x) * lift, border.y + (text.y - border.y) * lift,
                  border.z + (text.z - border.z) * lift, 1.0f);
}

void PushPopupEdgeColor()
{
    ImGui::PushStyleColor(ImGuiCol_Border, PopupEdgeColor());
}

// Every floating layer (popup, menu, combo list, modal) carries the 45°
// top-right chamfer. Drawn right after Begin, under all of the window's items.
void DrawFloatingSurface(const ImVec4 &backdrop)
{
    ImGuiWindow *window = ImGui::GetCurrentWindow();
    ImDrawList *draw = window->DrawList;
    const ImRect rect = window->Rect();
    draw->PushClipRect(rect.Min, rect.Max, false);
    theme_drawing::CutTopRightCorner(draw, rect.Min, rect.Max,
                                     EditorThemeRegistry::Float("CHAMFER_POPUP") * InxGUIContext::s_dpiScale,
                                     ImGui::GetColorU32(backdrop), ImGui::GetColorU32(PopupEdgeColor()));
    draw->PopClipRect();
}

void DrawFloatingSurface()
{
    DrawFloatingSurface(EditorThemeRegistry::Color("WINDOW_BG"));
}

// Pushed *before* Begin so the popup window latches padding and edge colour.
// Pair with PopPopupWindowChrome right after Begin.
// Context / combo / nested menus share MENU_WIN_PAD (dense). Modal dialogs
// push MODAL_WIN_PAD themselves before BeginPopupModal.
void PushPopupWindowChrome()
{
    const float dpi = InxGUIContext::s_dpiScale;
    const ImVec2 winPad = EditorThemeRegistry::Vec2("MENU_WIN_PAD");
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(winPad.x * dpi, winPad.y * dpi));
    PushPopupEdgeColor();
}

void PopPopupWindowChrome()
{
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
}

// Pushed when the popup is open; popped in the matching End call.
// Mission Control menu recipe: dense rows, neutral hover, 16% accent press —
// never the full accent plate (that belongs to selected list rows / play).
// Rows are MENU_ITEM_HEIGHT tall. ImGui sizes a vertical menu row (and a
// popup Selectable) as font height + ItemSpacing.y, so the spacing carries it.
void PushPopupContentStyle()
{
    PopupContentStyle entry;
    const float dpi = InxGUIContext::s_dpiScale;
    const ImVec2 itemSpc = EditorThemeRegistry::Vec2("MENU_ITEM_SPC");
    const ImVec2 framePad = EditorThemeRegistry::Vec2("MENU_FRAME_PAD");
    const float rowSpacing =
        (std::max)(itemSpc.y * dpi, EditorThemeRegistry::Float("MENU_ITEM_HEIGHT") * dpi - ImGui::GetFontSize());
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(itemSpc.x * dpi, rowSpacing));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(framePad.x * dpi, framePad.y * dpi));
    entry.styleVars = 2;

    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, EditorThemeRegistry::Color("ROLE_BG_HOVER"));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, EditorThemeRegistry::Color("ROW_SELECTED"));
    entry.styleColors = 2;

    s_popupContentStyleStack.push_back(entry);
    DrawFloatingSurface();
}

void PopPopupContentStyle()
{
    if (s_popupContentStyleStack.empty())
        return;
    const PopupContentStyle entry = s_popupContentStyleStack.back();
    s_popupContentStyleStack.pop_back();
    ImGui::PopStyleColor(entry.styleColors);
    ImGui::PopStyleVar(entry.styleVars);
}

// Context menus get a Unity-like minimum width so entries and shortcuts
// are not clipped into a narrow strip.
void ApplyContextMenuMinWidth()
{
    const float em = ImGui::GetFontSize();
    ImGui::SetNextWindowSizeConstraints(ImVec2(em * 14.0f, 0.0f), ImVec2(FLT_MAX, FLT_MAX));
}

// One dropdown look for every combo: a flat field frame, the preview clipped
// with an ellipsis, and a vector chevron (chev_d) in a square slot on the
// right. An open dropdown carries the focus ring. Drawn into the current
// (owning) window before any popup begins.
void DrawComboFrame(const ImRect &frame, const char *preview, bool hovered, bool open, float dpi)
{
    const ImGuiStyle &style = ImGui::GetStyle();
    ImDrawList *drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(frame.Min, frame.Max,
                            ImGui::GetColorU32(hovered || open ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg));
    if (open) {
        const ImVec4 accent = EditorThemeRegistry::Color("ROLE_ACCENT");
        const float ring = 1.0f * dpi;
        drawList->AddRect(ImVec2(frame.Min.x - ring, frame.Min.y - ring),
                          ImVec2(frame.Max.x + ring, frame.Max.y + ring),
                          ImGui::GetColorU32(ImVec4(accent.x, accent.y, accent.z, 0.35f)), 0.0f, 0, ring);
        drawList->AddRect(frame.Min, frame.Max, ImGui::GetColorU32(accent), 0.0f, 0, ring);
    } else {
        ImGui::RenderFrameBorder(frame.Min, frame.Max, 0.0f);
    }

    const float slot = frame.GetHeight();
    const ImVec2 textMin(frame.Min.x + style.FramePadding.x, frame.Min.y + style.FramePadding.y);
    const ImVec2 textMax(frame.Max.x - slot, frame.Max.y);
    const char *previewEnd = ImGui::FindRenderedTextEnd(preview);
    if (previewEnd != preview && textMax.x > textMin.x)
        ImGui::RenderTextEllipsis(drawList, textMin, textMax, textMax.x, preview, previewEnd, nullptr);

    const float half = std::round(ImGui::GetFontSize() * 0.3f);
    const ImVec2 center(std::floor(frame.Max.x - slot * 0.5f) + 0.5f,
                        std::floor((frame.Min.y + frame.Max.y) * 0.5f) + 0.5f);
    const ImVec2 chevron[3] = {ImVec2(center.x - half, center.y - half * 0.5f),
                               ImVec2(center.x, center.y + half * 0.5f),
                               ImVec2(center.x + half, center.y - half * 0.5f)};
    const ImU32 chevronColor = hovered || open ? ImGui::GetColorU32(ImGuiCol_Text)
                                               : ImGui::GetColorU32(EditorThemeRegistry::Color("ROLE_TEXT_DIM"));
    drawList->AddPolyline(chevron, 3, chevronColor, ImDrawFlags_None, std::max(1.0f, 1.5f * dpi));
}

} // namespace

/* combo */
bool InxGUIContext::BeginCombo(const std::string &label, const std::string &preview, int flags)
{
    ImGuiContext &g = *GImGui;
    ImGuiWindow *window = ImGui::GetCurrentWindow();
    // Like ImGui::BeginCombo: consume the caller's next-window data now and
    // hand it to the popup only if it opens.
    const ImGuiNextWindowDataFlags nextWindowFlags = g.NextWindowData.HasFlags;
    g.NextWindowData.ClearFlags();
    if (window->SkipItems)
        return false;

    const ImGuiStyle &style = g.Style;
    const ImGuiID id = window->GetID(label.c_str());
    const float frameHeight = ImGui::GetFrameHeight();
    ImGuiComboFlags comboFlags = static_cast<ImGuiComboFlags>(flags);
    const float width = (comboFlags & ImGuiComboFlags_WidthFitPreview)
                            ? ImGui::CalcTextSize(preview.c_str(), nullptr, true).x + style.FramePadding.x + frameHeight
                            : ImGui::CalcItemWidth();
    comboFlags &= ~ImGuiComboFlags_WidthFitPreview;

    const ImVec2 labelSize = ImGui::CalcTextSize(label.c_str(), nullptr, true);
    const ImVec2 cursor = window->DC.CursorPos;
    const ImRect frame(cursor, ImVec2(cursor.x + width, cursor.y + frameHeight));
    const float labelExtra = labelSize.x > 0.0f ? style.ItemInnerSpacing.x + labelSize.x : 0.0f;
    const ImRect total(frame.Min, ImVec2(frame.Max.x + labelExtra, frame.Max.y));
    ImGui::ItemSize(total, style.FramePadding.y);
    if (!ImGui::ItemAdd(total, id, &frame))
        return false;

    bool hovered = false;
    bool held = false;
    const bool pressed = ImGui::ButtonBehavior(frame, id, &hovered, &held);
    const ImGuiID popupId = ImHashStr("##ComboPopup", 0, id);
    bool popupOpen = ImGui::IsPopupOpen(popupId, ImGuiPopupFlags_None);
    if (pressed && !popupOpen) {
        ImGui::OpenPopupEx(popupId, ImGuiPopupFlags_None);
        popupOpen = true;
    }

    ImGui::RenderNavCursor(frame, id);
    DrawComboFrame(frame, preview.c_str(), hovered, popupOpen, GetDpiScale());
    if (labelSize.x > 0.0f)
        ImGui::RenderText(ImVec2(frame.Max.x + style.ItemInnerSpacing.x, frame.Min.y + style.FramePadding.y),
                          label.c_str());

    if (!popupOpen)
        return false;

    g.NextWindowData.HasFlags = nextWindowFlags;
    PushPopupWindowChrome();
    const bool open = ImGui::BeginComboPopup(popupId, frame, comboFlags);
    PopPopupWindowChrome();
    if (open)
        PushPopupContentStyle();
    return open;
}

void InxGUIContext::EndCombo()
{
    PopPopupContentStyle();
    ImGui::EndCombo();
}

/* main menu / menus */
bool InxGUIContext::BeginMainMenuBar()
{
    return ImGui::BeginMainMenuBar();
}

void InxGUIContext::EndMainMenuBar()
{
    ImGui::EndMainMenuBar();
}

bool InxGUIContext::BeginMenu(const std::string &label, bool enabled, const std::string &semanticId)
{
    // Open submenus without the root context menu's padding.
    // ImGui overlaps the parent by one pixel. Extra padding causes the
    // menu edges to collide. Apply row spacing and colors after opening.
    PushPopupEdgeColor();
    const bool open = ImGui::BeginMenu(label.c_str(), enabled);
    ImGui::PopStyleColor();
    if (open)
        PushPopupContentStyle();
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("menu", label, enabled, semanticId, open);
    return open;
}

void InxGUIContext::EndMenu()
{
    PopPopupContentStyle();
    ImGui::EndMenu();
}

bool InxGUIContext::MenuItem(const std::string &label, const std::string &shortcut, bool selected, bool enabled)
{
    const bool clicked =
        EditorMenuItem(label.c_str(), shortcut.empty() ? nullptr : shortcut.c_str(), selected, enabled);
    if (InxGUISemantics::IsCaptureEnabled())
        RecordSemanticItem("menu_item", label, enabled);
    return clicked;
}

/* child & windows */
bool InxGUIContext::BeginChild(const std::string &id, float width, float height, bool border, int flags, bool padding)
{
    // Inside a popup, child scroll regions must not draw their own background
    // (the popup window already provides one). Keep the stack balanced via the
    // matching EndChild.
    const bool inPopup = !s_popupContentStyleStack.empty();
    if (inPopup) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ++m_childBgTransparentCount;
    }
    const ImGuiChildFlags childFlags =
        (border ? ImGuiChildFlags_Borders : 0) | (padding ? ImGuiChildFlags_AlwaysUseWindowPadding : 0);
    return ImGui::BeginChild(id.c_str(), ImVec2(width, height), childFlags, static_cast<ImGuiWindowFlags>(flags));
}

void InxGUIContext::EndChild()
{
    ImGui::EndChild();
    if (m_childBgTransparentCount > 0) {
        --m_childBgTransparentCount;
        ImGui::PopStyleColor();
    }
}

/* popups & tooltips */

void InxGUIContext::OpenPopup(const std::string &id)
{
    ImGui::OpenPopup(id.c_str());
}

bool InxGUIContext::BeginPopup(const std::string &id, bool resizable)
{
    // Panels that build context menus manually (OpenPopup + BeginPopup, e.g.
    // "##HierarchyItemContext") name them accordingly; give those the same
    // minimum width as the BeginPopupContext* variants.
    if (id.find("Context") != std::string::npos || id.find("context") != std::string::npos)
        ApplyContextMenuMinWidth();
    PushPopupWindowChrome();
    const bool open = resizable ? ImGui::BeginPopupEx(ImGui::GetID(id.c_str()),
                                                      ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoSavedSettings)
                                : ImGui::BeginPopup(id.c_str());
    PopPopupWindowChrome();
    if (open) {
        PushPopupContentStyle();
        RecordSemanticWindow("popup", id, id);
    }
    return open;
}

bool InxGUIContext::BeginPopupModal(const std::string &title, int flags)
{
    // Detached editor panels are separate native child windows of the main
    // viewport. A modal merged into the main viewport therefore cannot cover
    // them, regardless of ImGui's internal display order. Give every modal its
    // own short-lived platform viewport parented to the main editor window.
    ImGuiWindowClass modalClass{};
    modalClass.ClassId = ImHashStr("Infernux.GlobalModal");
    modalClass.ParentViewportId = ImGui::GetMainViewport()->ID;
    modalClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge | ImGuiViewportFlags_NoTaskBarIcon |
                                          ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_TopMost;
    ImGui::SetNextWindowClass(&modalClass);

    const float dpi = s_dpiScale;
    const ImVec2 modalPad = EditorThemeRegistry::Vec2("MODAL_WIN_PAD");
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(modalPad.x * dpi, modalPad.y * dpi));
    PushPopupEdgeColor();
    const bool open = ImGui::BeginPopupModal(title.c_str(), nullptr, static_cast<ImGuiWindowFlags>(flags));
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    if (open) {
        // Modals use denser menu hover colours but the wider MODAL item/frame
        // spacing so primary/danger actions breathe.
        PopupContentStyle entry;
        const ImVec2 itemSpc = EditorThemeRegistry::Vec2("MODAL_ITEM_SPC");
        const ImVec2 framePad = EditorThemeRegistry::Vec2("MODAL_FRAME_PAD");
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(itemSpc.x * dpi, itemSpc.y * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(framePad.x * dpi, framePad.y * dpi));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, EditorThemeRegistry::Color("ROLE_BG_HOVER"));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, EditorThemeRegistry::Color("ROW_SELECTED"));
        entry.styleVars = 2;
        entry.styleColors = 2;
        s_popupContentStyleStack.push_back(entry);
        ImGuiWindow *window = ImGui::GetCurrentWindow();
        // The modal sits over the dimmed editor; cut its corner to that tone.
        const ImVec4 dim = ImGui::GetStyleColorVec4(ImGuiCol_ModalWindowDimBg);
        const ImVec4 bg = EditorThemeRegistry::Color("WINDOW_BG");
        DrawFloatingSurface(
            ImVec4(bg.x + (dim.x - bg.x) * dim.w, bg.y + (dim.y - bg.y) * dim.w, bg.z + (dim.z - bg.z) * dim.w, 1.0f));
        // Docking preserves the display order of undocked windows even when
        // they are submitted before this popup. A modal must remain above
        // every floating editor window for its entire lifetime.
        ImGui::BringWindowToDisplayFront(window);
        ImGui::BringWindowToFocusFront(window->RootWindow);

        // Keep the modal as the sole ImGui focus owner for its whole lifetime.
        // A detached panel may otherwise regain focus from the title-bar close
        // interaction on the following frame and cover the confirmation.
        ImGui::FocusWindow(window);

        // A new platform viewport is created after the first ImGui frame. The
        // old Appearing-only check therefore ran too early and never raised the
        // native modal. Remember the request until the viewport actually exists.
        static const ImGuiID nativeRaiseState = ImHashStr("Infernux.GlobalModal.NativeRaiseComplete");
        if (window->Appearing)
            window->StateStorage.SetBool(nativeRaiseState, false);
        ImGuiViewport *viewport = window->Viewport;
        if (viewport != nullptr && viewport->PlatformWindowCreated &&
            !window->StateStorage.GetBool(nativeRaiseState, false)) {
            ImGuiPlatformIO &platformIO = ImGui::GetPlatformIO();
            if (platformIO.Platform_SetWindowFocus != nullptr)
                platformIO.Platform_SetWindowFocus(viewport);
            window->StateStorage.SetBool(nativeRaiseState, true);
        }
        RecordSemanticWindow("modal", title, title);
    }
    return open;
}

bool InxGUIContext::BeginPopupContextItem(const std::string &id, int mouseButton)
{
    ApplyContextMenuMinWidth();
    PushPopupWindowChrome();
    const bool open =
        ImGui::BeginPopupContextItem(id.empty() ? nullptr : id.c_str(), ContextPopupFlagsForMouseButton(mouseButton));
    PopPopupWindowChrome();
    if (open) {
        PushPopupContentStyle();
        RecordSemanticWindow("context_menu", id, id);
    }
    return open;
}

bool InxGUIContext::BeginPopupContextWindow(const std::string &id, int mouseButton, bool noOpenOverItems)
{
    ImGuiPopupFlags flags = ContextPopupFlagsForMouseButton(mouseButton);
    if (noOpenOverItems)
        flags |= ImGuiPopupFlags_NoOpenOverItems;
    ApplyContextMenuMinWidth();
    PushPopupWindowChrome();
    const bool open = ImGui::BeginPopupContextWindow(id.empty() ? nullptr : id.c_str(), flags);
    PopPopupWindowChrome();
    if (open) {
        PushPopupContentStyle();
        RecordSemanticWindow("context_menu", id, id);
    }
    return open;
}

void InxGUIContext::EndPopup()
{
    PopPopupContentStyle();
    ImGui::EndPopup();
}

void InxGUIContext::BeginTooltip()
{
    ImGui::BeginTooltip();
}

void InxGUIContext::EndTooltip()
{
    ImGui::EndTooltip();
}

void InxGUIContext::SetTooltip(const std::string &text)
{
    ImGui::SetTooltip("%s", text.c_str());
}

int InxGUIContext::SearchableCombo(const std::string &id, int currentItem, const std::vector<std::string> &items,
                                   float width, int maxVisibleItems, const std::string &searchHint,
                                   const std::string &emptyText)
{
    if (id.empty())
        throw std::invalid_argument("SearchableCombo id cannot be empty");
    if (maxVisibleItems <= 0)
        throw std::invalid_argument("SearchableCombo maxVisibleItems must be positive");

    auto &state = m_searchableComboStates[id];
    const int safeCurrent = currentItem >= 0 && currentItem < static_cast<int>(items.size()) ? currentItem : -1;
    const std::string display = safeCurrent >= 0 ? items[safeCurrent] : std::string{};
    int result = currentItem;

    ImGui::PushID(id.c_str());
    const float triggerWidth = width > 0.0f ? width : ImGui::CalcItemWidth();
    const bool triggerClicked = ImGui::InvisibleButton("##trigger", ImVec2(triggerWidth, ImGui::GetFrameHeight()));
    const ImRect trigger(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
    DrawComboFrame(trigger, display.c_str(), ImGui::IsItemHovered(), ImGui::IsPopupOpen("##popup"), s_dpiScale);
    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    if (captureSemantics)
        RecordSemanticItem("searchable_combo", display, true, id);
    if (triggerClicked) {
        state.filter.fill('\0');
        state.highlightedItem = safeCurrent;
        state.needsSearchFocus = true;
        state.scrollToHighlight = true;
        state.closeRequested = false;
        ImGui::OpenPopup("##popup");
    }
    if (state.restoreTriggerFocus) {
        ImGui::SetItemDefaultFocus();
        state.restoreTriggerFocus = false;
    }

    const float popupWidth = std::max(width, 220.0f * s_dpiScale);
    const float rowHeight = ImGui::GetTextLineHeightWithSpacing();
    const float listHeight = rowHeight * static_cast<float>(maxVisibleItems) + ImGui::GetStyle().WindowPadding.y * 2.0f;
    ImGui::SetNextWindowSizeConstraints(ImVec2(popupWidth, 0.0f), ImVec2(popupWidth, FLT_MAX));
    ImGui::SetNextWindowPos(ImVec2(trigger.Min.x, trigger.Max.y), ImGuiCond_Appearing);
    PushPopupWindowChrome();
    const bool comboOpen = ImGui::BeginPopup("##popup");
    PopPopupWindowChrome();
    if (comboOpen) {
        PushPopupContentStyle();
        if (captureSemantics)
            RecordSemanticWindow("combo_popup", id, id);
        const std::string transientToken = "searchable_combo:" + id;
        if (!state.wasOpen) {
            state.wasOpen = true;
            if (m_transientBegin) {
                m_transientBegin(transientToken, "popup", 150, [this, id]() {
                    auto it = m_searchableComboStates.find(id);
                    if (it == m_searchableComboStates.end())
                        return false;
                    it->second.closeRequested = true;
                    return true;
                });
            }
        }
        if (state.needsSearchFocus) {
            ImGui::SetKeyboardFocusHere();
            state.needsSearchFocus = false;
        }

        ImGui::SetNextItemWidth(-FLT_MIN);
        const std::string previousFilter(state.filter.data());
        const bool submitted =
            ImGui::InputTextWithHint("##search", searchHint.c_str(), state.filter.data(), state.filter.size(),
                                     ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue);
        if (captureSemantics)
            RecordSemanticItem("text_input", searchHint, true, id + ":search");
        const bool searchFocused = ImGui::IsItemFocused();
        const bool filterChanged = previousFilter != state.filter.data();

        std::string filterLower(state.filter.data());
        std::transform(filterLower.begin(), filterLower.end(), filterLower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::vector<int> filtered;
        filtered.reserve(items.size());
        for (int index = 0; index < static_cast<int>(items.size()); ++index) {
            std::string itemLower = items[index];
            std::transform(itemLower.begin(), itemLower.end(), itemLower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (filterLower.empty() || itemLower.find(filterLower) != std::string::npos)
                filtered.push_back(index);
        }

        auto highlighted = std::find(filtered.begin(), filtered.end(), state.highlightedItem);
        if (filterChanged || highlighted == filtered.end()) {
            auto current = std::find(filtered.begin(), filtered.end(), safeCurrent);
            state.highlightedItem = current != filtered.end() ? *current : (filtered.empty() ? -1 : filtered.front());
            state.scrollToHighlight = true;
            highlighted = std::find(filtered.begin(), filtered.end(), state.highlightedItem);
        }

        if (searchFocused && !filtered.empty()) {
            int position = highlighted == filtered.end() ? 0 : static_cast<int>(highlighted - filtered.begin());
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) {
                position = (position + 1) % static_cast<int>(filtered.size());
                state.highlightedItem = filtered[position];
                state.scrollToHighlight = true;
            } else if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) {
                position = (position + static_cast<int>(filtered.size()) - 1) % static_cast<int>(filtered.size());
                state.highlightedItem = filtered[position];
                state.scrollToHighlight = true;
            }
        }

        bool closePopup = false;
        if (state.closeRequested) {
            closePopup = true;
            state.closeRequested = false;
        } else if (submitted && state.highlightedItem >= 0) {
            result = state.highlightedItem;
            closePopup = true;
        }

        ImGui::Separator();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        if (ImGui::BeginChild("##results", ImVec2(0.0f, listHeight), ImGuiChildFlags_None)) {
            if (filtered.empty()) {
                ImGui::TextDisabled("%s", emptyText.c_str());
            } else {
                for (int index : filtered) {
                    const bool highlightedItem = index == state.highlightedItem;
                    ImGui::PushID(index);
                    const bool selected = ImGui::Selectable((items[index] + "##item").c_str(), highlightedItem);
                    if (captureSemantics)
                        RecordSemanticItem("combo_option", items[index], true, id + ":option:" + std::to_string(index));
                    if (selected) {
                        result = index;
                        closePopup = true;
                    }
                    if (ImGui::IsItemHovered())
                        state.highlightedItem = index;
                    if (highlightedItem && state.scrollToHighlight) {
                        ImGui::SetScrollHereY(0.5f);
                        state.scrollToHighlight = false;
                    }
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleColor(1);

        if (closePopup) {
            ImGui::CloseCurrentPopup();
            state.wasOpen = false;
            state.restoreTriggerFocus = true;
            if (m_transientEnd)
                m_transientEnd(transientToken);
        }
        PopPopupContentStyle();
        ImGui::EndPopup();
    } else if (state.wasOpen) {
        state.wasOpen = false;
        state.closeRequested = false;
        state.restoreTriggerFocus = true;
        if (m_transientEnd)
            m_transientEnd("searchable_combo:" + id);
    }
    ImGui::PopID();
    return result;
}

std::vector<PropertyChange> InxGUIContext::RenderPropertyBatch(const std::vector<PropertyDesc> &descriptors,
                                                               float labelWidth, int *activeIndex,
                                                               int *deactivatedAfterEditIndex)
{
    std::vector<PropertyChange> changes;
    if (activeIndex)
        *activeIndex = -1;
    if (deactivatedAfterEditIndex)
        *deactivatedAfterEditIndex = -1;

    auto doLabel = [&](const std::string &label) {
        if (!label.empty()) {
            InspectorFieldLabel(label, labelWidth);
        } else {
            ImGui::SetNextItemWidth(-1);
        }
    };

    auto drawMixedOverlay = [](bool mixed) {
        if (!mixed || ImGui::IsItemActive())
            return;
        ImDrawList *drawList = ImGui::GetWindowDrawList();
        if (!drawList)
            return;
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        const ImGuiStyle &style = ImGui::GetStyle();
        const ImVec2 textPos(min.x + style.FramePadding.x, min.y + style.FramePadding.y);
        drawList->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_FrameBg), style.FrameRounding);
        drawList->AddText(textPos, ImGui::GetColorU32(ImGuiCol_Text), "—");
    };

    const bool captureSemantics = InxGUISemantics::IsCaptureEnabled();
    const int count = static_cast<int>(descriptors.size());
    for (int i = 0; i < count; ++i) {
        const auto &d = descriptors[i];
        const std::string &semanticId = d.semanticId.empty() ? d.widgetId : d.semanticId;

        // All field paths share space, section, value, then help text order.
        if (d.space > 0)
            ImGui::Dummy(ImVec2(0, d.space * GetDpiScale()));
        if (!d.header.empty()) {
            ImGui::Spacing();
            PushMonoFont();
            ImGui::TextColored(EditorThemeRegistry::Color("TEXT_DISABLED"), "%s", d.header.c_str());
            PopFont();
            ImGui::Separator();
        }

        if (d.readonly) {
            doLabel(d.label);
            ReadonlyField(d.widgetId, d.readonlyText);
            if (captureSemantics)
                RecordSemanticItem("inspector_field", d.label, false, semanticId);
        } else
            switch (d.type) {
            case PropertyDesc::Float: {
                doLabel(d.label);
                float val = d.fVal[0];
                float orig = val;
                if (d.slider && d.hasRange)
                    DrawRangedScalar(d.widgetId.c_str(), ImGuiDataType_Float, &val, &d.rangeMin, &d.rangeMax, d.speed);
                else {
                    CompensateWarp();
                    const ImGuiSliderFlags flags = d.hasRange ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;
                    MonoValueFontScope mono(d.widgetId.c_str());
                    DrawLiveDragFloat(d.widgetId.c_str(), &val, d.speed, d.hasRange ? d.rangeMin : 0.0f,
                                      d.hasRange ? d.rangeMax : 0.0f, "%.3f", flags);
                    HandleDragCapture();
                }
                if (captureSemantics)
                    RecordSemanticItem(d.slider ? "float_slider" : "drag_float", d.label, true, semanticId,
                                       std::nullopt, static_cast<double>(val));
                drawMixedOverlay(d.mixed);
                if (val != orig) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Float;
                    c.fVal[0] = val;
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Int: {
                doLabel(d.label);
                int64_t val = d.iVal;
                const int64_t orig = val;
                if (d.slider && d.hasRange) {
                    DrawRangedScalar(d.widgetId.c_str(), ImGuiDataType_S64, &val, &d.intRangeMin, &d.intRangeMax,
                                     d.speed);
                } else {
                    CompensateWarp();
                    const ImGuiSliderFlags flags = d.hasRange ? ImGuiSliderFlags_AlwaysClamp : ImGuiSliderFlags_None;
                    MonoValueFontScope mono(d.widgetId.c_str());
                    DrawNumericDrag(d.widgetId.c_str(), ImGuiDataType_S64, &val, d.speed,
                                    d.hasRange ? &d.intRangeMin : nullptr, d.hasRange ? &d.intRangeMax : nullptr,
                                    nullptr, flags);
                    HandleDragCapture();
                }
                if (captureSemantics)
                    RecordSemanticItem(d.slider ? "int_slider" : "drag_int", d.label, true, semanticId, std::nullopt,
                                       static_cast<double>(val));
                drawMixedOverlay(d.mixed);
                if (val != orig) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Int;
                    c.iVal = val;
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Bool: {
                bool val = d.bVal;
                bool orig = val;
                if (d.fieldLabel)
                    doLabel(d.label);
                // When the label is drawn separately, only pass an id so the
                // square can scale without shrinking any text.
                std::string cbLabel;
                if (d.fieldLabel) {
                    cbLabel = d.widgetId.find("##") != std::string::npos ? d.widgetId : ("##" + d.widgetId);
                } else if (!d.label.empty()) {
                    cbLabel = d.label + "##" + d.widgetId;
                } else {
                    cbLabel = d.widgetId;
                }
                if (d.mixed)
                    ImGui::PushItemFlag(ImGuiItemFlags_MixedValue, true);
                DrawInspectorCheckboxSquare(cbLabel, &val, nullptr, GetDpiScale(), d.fieldLabel);
                if (captureSemantics)
                    RecordSemanticItem("checkbox", d.label.empty() ? cbLabel : d.label, true, semanticId, val);
                if (d.mixed)
                    ImGui::PopItemFlag();
                if (val != orig) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Bool;
                    c.bVal = val;
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::String: {
                doLabel(d.label);
                std::string value = d.mixed ? std::string("—") : d.sVal;
                const bool edited =
                    d.multiline ? ImGui::InputTextMultiline(d.widgetId.c_str(), &value,
                                                            ImVec2(-1, 4.0f * ImGui::GetTextLineHeightWithSpacing()))
                                : ImGui::InputText(d.widgetId.c_str(), &value);
                if (captureSemantics)
                    RecordSemanticItem(d.multiline ? "text_area" : "text_input", d.label, true, semanticId);
                if (edited && (d.mixed || value != d.sVal)) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::String;
                    c.sVal = std::move(value);
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Vec2: {
                float v[2] = {d.fVal[0], d.fVal[1]};
                float lw = d.label.empty() ? 1.0f : labelWidth;
                ImGui::PushID(d.widgetId.c_str());
                Vector2Control(d.label.empty() ? " " : d.label, v, d.speed, lw);
                ImGui::PopID();
                if (captureSemantics)
                    RecordSemanticItem("vector", d.label, true, semanticId);
                drawMixedOverlay(d.mixed);
                if (v[0] != d.fVal[0] || v[1] != d.fVal[1]) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Vec2;
                    c.fVal[0] = v[0];
                    c.fVal[1] = v[1];
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Vec3: {
                float v[3] = {d.fVal[0], d.fVal[1], d.fVal[2]};
                float lw = d.label.empty() ? 1.0f : labelWidth;
                ImGui::PushID(d.widgetId.c_str());
                Vector3Control(d.label.empty() ? " " : d.label, v, d.speed, lw);
                ImGui::PopID();
                if (captureSemantics)
                    RecordSemanticItem("vector", d.label, true, semanticId);
                drawMixedOverlay(d.mixed);
                if (v[0] != d.fVal[0] || v[1] != d.fVal[1] || v[2] != d.fVal[2]) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Vec3;
                    c.fVal[0] = v[0];
                    c.fVal[1] = v[1];
                    c.fVal[2] = v[2];
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Vec4: {
                float v[4] = {d.fVal[0], d.fVal[1], d.fVal[2], d.fVal[3]};
                float lw = d.label.empty() ? 1.0f : labelWidth;
                ImGui::PushID(d.widgetId.c_str());
                Vector4Control(d.label.empty() ? " " : d.label, v, d.speed, lw);
                ImGui::PopID();
                if (captureSemantics)
                    RecordSemanticItem("vector", d.label, true, semanticId);
                drawMixedOverlay(d.mixed);
                if (v[0] != d.fVal[0] || v[1] != d.fVal[1] || v[2] != d.fVal[2] || v[3] != d.fVal[3]) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Vec4;
                    c.fVal[0] = v[0];
                    c.fVal[1] = v[1];
                    c.fVal[2] = v[2];
                    c.fVal[3] = v[3];
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Enum: {
                doLabel(d.label);
                int idx = static_cast<int>(d.iVal);
                int orig = idx;
                Combo(d.widgetId, &idx, d.enumNames);
                if (captureSemantics)
                    RecordSemanticItem("combo", d.label, true, semanticId);
                drawMixedOverlay(d.mixed);
                if (idx != orig) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Enum;
                    c.iVal = idx;
                    changes.push_back(c);
                }
                break;
            }
            case PropertyDesc::Color: {
                doLabel(d.label);
                float col[4] = {d.fVal[0], d.fVal[1], d.fVal[2], d.fVal[3]};
                if (ImGui::ColorEdit4(d.widgetId.c_str(), col)) {
                    PropertyChange c;
                    c.index = i;
                    c.type = PropertyDesc::Color;
                    c.fVal[0] = col[0];
                    c.fVal[1] = col[1];
                    c.fVal[2] = col[2];
                    c.fVal[3] = col[3];
                    changes.push_back(c);
                }
                if (captureSemantics)
                    RecordSemanticItem("color_edit", d.label, true, semanticId);
                drawMixedOverlay(d.mixed);
                break;
            }
            } // switch

        // Tooltip for the last rendered widget (label hover is not tracked).
        if (!d.tooltip.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s", d.tooltip.c_str());
        if (activeIndex && ImGui::IsItemActive())
            *activeIndex = i;
        if (deactivatedAfterEditIndex && ImGui::IsItemDeactivatedAfterEdit())
            *deactivatedAfterEditIndex = i;
        if (!d.infoText.empty()) {
            InspectorFieldInfo(d.infoText, labelWidth);
        }
    }
    return changes;
}

uint32_t InxGUIContext::RenderObjectFieldChrome(const std::string &fieldId, const std::string &displayText,
                                                const std::string &typeHint, bool selected, bool clickable,
                                                bool hasPicker, uint64_t pickerTextureId, const std::string &semanticId,
                                                float fixedWidth)
{
    const float dpi = GetDpiScale();
    // Unity ObjectField: one shared frame height, left text inset, picker flush
    // to the right. Hover/active fill covers the whole control (body + picker).
    const ImVec4 bodyIdleColor = EditorThemeRegistry::Color("OBJECT_FIELD_BG");
    const ImVec4 bodyHoverColor = EditorThemeRegistry::Color("FRAME_BG_HOVERED");
    const ImVec4 bodyActiveColor = EditorThemeRegistry::Color("FRAME_BG_ACTIVE");
    const ImVec4 borderIdleColor = EditorThemeRegistry::Color("BORDER");
    const ImVec4 borderHoverColor = EditorThemeRegistry::Color("ROLE_BORDER");
    const ImVec4 borderActiveColor = EditorThemeRegistry::Color("ROLE_ACCENT");
    const ImVec4 buttonIdleColor = EditorThemeRegistry::Color("INSPECTOR_INLINE_BTN_IDLE");
    const ImVec4 buttonHoverColor = EditorThemeRegistry::Color("INSPECTOR_INLINE_BTN_HOVER");
    const ImVec4 buttonActiveColor = EditorThemeRegistry::Color("INSPECTOR_INLINE_BTN_ACTIVE");
    const float textInsetX = EditorThemeRegistry::Float("OBJECT_FIELD_TEXT_INSET_X") * dpi;

    if (fieldId.empty())
        throw std::invalid_argument("ObjectField fieldId must not be empty.");
    const std::string resolvedSemanticId = semanticId.empty() ? "object_field." + fieldId : semanticId;

    ImGui::PushID(fieldId.c_str());

    const std::string &fullText = displayText;

    const float availableWidth = ImGui::GetContentRegionAvail().x;
    const float fieldHeight = ImGui::GetFrameHeight();
    const float buttonWidth = hasPicker ? fieldHeight : 0.0f;
    if (hasPicker)
        pickerTextureId = EditorIcon("glyphs/picker");
    // fixedWidth > 0 caps the field (node-graph pin slots); otherwise fill the
    // available region like a normal Inspector row.
    const float totalWidth = fixedWidth > 0.0f ? (std::max)(fixedWidth, buttonWidth + 10.0f * dpi)
                                               : (std::max)(availableWidth, buttonWidth + 10.0f * dpi);
    const float bodyWidth = (std::max)(totalWidth - buttonWidth, 10.0f * dpi);

    const ImVec2 start = ImGui::GetCursorScreenPos();
    ImGui::BeginGroup();
    ImGui::InvisibleButton("##object_field_body", ImVec2(bodyWidth, fieldHeight));
    const bool bodyHovered = ImGui::IsItemHovered();
    const bool bodyPressed = ImGui::IsItemActive();
    uint32_t result = 0;
    // The body always reports navigation intent. `clickable` only describes
    // whether the current reference can resolve to a useful target; it must
    // not create a second hit-test contract for read-only fields.
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left))
        result |= 1u;
    // Bit 4: body double-click — domains may use this to open the reference.
    if (bodyHovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        result |= 4u;
    // Bit 8: keyboard activation mirrors a body double-click.  The Python
    // interaction model decides whether that opens the resource or locates it.
    if (ImGui::IsItemFocused() &&
        (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))
        result |= 8u;
    // Bit 16: focused ObjectField clear. Text editors retain Delete/Backspace
    // because their active input owns WantTextInput instead of this field.
    if (ImGui::IsItemFocused() && !ImGui::GetIO().WantTextInput &&
        (ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false)))
        result |= 16u;
    // Bit 32: shared ObjectField context menu request. Python opens the
    // stable field-id popup after native batch rendering has completed.
    if (ImGui::IsItemClicked(ImGuiMouseButton_Right))
        result |= 32u;

    bool pickerHovered = false;
    bool pickerPressed = false;
    ImVec2 pickerMin{};
    ImVec2 pickerMax{};
    if (hasPicker) {
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0.0f, 0.0f));
        if (ImGui::Button("##picker", ImVec2(buttonWidth, fieldHeight)))
            result |= 2u;
        pickerHovered = ImGui::IsItemHovered();
        pickerPressed = ImGui::IsItemActive();
        if (ImGui::IsItemClicked(ImGuiMouseButton_Right))
            result |= 32u;
        pickerMin = ImGui::GetItemRectMin();
        pickerMax = ImGui::GetItemRectMax();
        if (InxGUISemantics::IsCaptureEnabled())
            RecordSemanticItem("button", "Select " + typeHint, true, resolvedSemanticId + ".picker");
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(3);
    }

    // Only the picker button opens the object selector. Python applies the
    // shared ObjectField contract to the body flags: single-click locates the
    // current reference, while double-click/Enter may open it when a domain
    // supplies an opener.
    if ((result & 2u) != 0 && hasPicker)
        ImGui::OpenPopup("##obj_picker");

    ImGui::EndGroup();
    // Keep the whole ObjectField (body + picker) as the last item so drag-drop
    // targets and semantic outlines cover the Unity-aligned control bounds.
    RecordSemanticItem("object_field", displayText, clickable || hasPicker, resolvedSemanticId);

    const ImVec2 end{start.x + totalWidth, start.y + fieldHeight};
    const bool groupHovered = bodyHovered || pickerHovered || ImGui::IsItemHovered();
    const bool groupPressed =
        bodyPressed || pickerPressed || (groupHovered && ImGui::IsMouseDown(ImGuiMouseButton_Left));
    const ImVec4 &fill =
        selected ? bodyActiveColor : (groupPressed ? bodyActiveColor : (groupHovered ? bodyHoverColor : bodyIdleColor));
    const ImVec4 &drawBorder = groupPressed ? borderActiveColor : (groupHovered ? borderHoverColor : borderIdleColor);

    ImDrawList *drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(start, end, ImGui::ColorConvertFloat4ToU32(fill), 0.0f);
    drawList->AddRect(start, end, ImGui::ColorConvertFloat4ToU32(drawBorder), 0.0f, 0, 1.0f * dpi);
    static const std::unordered_map<std::string, const char *> referenceIcons{
        {"GameObject", "components/component_transform"},
        {"Component", "components/component_script"},
        {"Material", "material"},
        {"Mesh", "model_3d"},
        {"Texture", "texture"},
        {"Texture2D", "texture"},
        {"Shader", "shader_glsl"},
        {"Vert", "shader_vert"},
        {"Frag", "shader_frag"},
        {"Script", "script_py"},
        {"RenderEffect", "render_effect"},
        {"RenderEffectGroup", "render_effect_group"},
        {"AudioClip", "audio"},
        {"Prefab", "prefab"},
        {"RenderTexture", "rendertexture"},
    };
    const auto refIcon = referenceIcons.find(typeHint);
    const auto icon = EditorIcon(refIcon != referenceIcons.end() ? refIcon->second : "file");
    if (icon) {
        const float size = 12.0f * dpi;
        const ImVec2 lo(start.x + 6.0f * dpi, start.y + (fieldHeight - size) * 0.5f);
        drawList->AddImage(ImTextureRef(static_cast<ImTextureID>(icon)), lo, ImVec2(lo.x + size, lo.y + size));
    }

    const ImVec2 textSize = ImGui::CalcTextSize(fullText.c_str());
    PushMonoFont();
    const ImVec2 typeSize = ImGui::CalcTextSize(typeHint.c_str());
    PopFont();
    const bool showType = bodyWidth > 150.0f * dpi && typeSize.x < bodyWidth * 0.4f;
    const float typeWidth = showType ? typeSize.x + 12.0f * dpi : 0.0f;
    const float textMaxWidth = (std::max)(0.0f, bodyWidth - textInsetX - typeWidth - 6.0f * dpi);
    std::string clipped = fullText;
    if (textSize.x > textMaxWidth && textMaxWidth > 0.0f) {
        while (!clipped.empty() && ImGui::CalcTextSize((clipped + "…").c_str()).x > textMaxWidth) {
            size_t utf8End = clipped.size() - 1;
            while (utf8End > 0 && (static_cast<unsigned char>(clipped[utf8End]) & 0xc0) == 0x80)
                --utf8End;
            clipped.resize(utf8End);
        }
        clipped += "…";
    }
    drawList->AddText(ImVec2(start.x + textInsetX, start.y + (fieldHeight - textSize.y) * 0.5f),
                      ImGui::GetColorU32(ImGuiCol_Text), clipped.c_str());
    if (showType) {
        PushMonoFont();
        drawList->AddText(
            ImVec2(start.x + bodyWidth - typeSize.x - 6.0f * dpi, start.y + (fieldHeight - typeSize.y) * 0.5f),
            ImGui::GetColorU32(ImGuiCol_TextDisabled), typeHint.c_str());
        PopFont();
    }

    if (hasPicker) {
        const ImVec4 &pickerFill =
            pickerPressed ? buttonActiveColor : (pickerHovered ? buttonHoverColor : buttonIdleColor);
        drawList->AddRectFilled(pickerMin, pickerMax, ImGui::ColorConvertFloat4ToU32(pickerFill), 0.0f);
        const float drawSize =
            (std::max)(0.0f, (std::min)(10.0f * dpi, (std::min)(pickerMax.x - pickerMin.x - 6.0f * dpi,
                                                                pickerMax.y - pickerMin.y - 4.0f * dpi)));
        const ImVec2 drawMin{pickerMin.x + ((pickerMax.x - pickerMin.x) - drawSize) * 0.5f,
                             pickerMin.y + ((pickerMax.y - pickerMin.y) - drawSize) * 0.5f};
        if (pickerTextureId != 0 && drawSize > 0.0f) {
            drawList->AddImage(ToImTextureID(pickerTextureId), drawMin,
                               ImVec2(drawMin.x + drawSize, drawMin.y + drawSize), ImVec2(0, 0), ImVec2(1, 1),
                               ImGui::GetColorU32(ImGuiCol_Text));
        }
    }

    ImGui::PopID();
    return result;
}

std::vector<ObjectFieldInteraction> InxGUIContext::RenderMeshRendererInspectorFields(
    const std::string &meshFieldId, const std::string &meshLabel, const std::string &meshDisplay,
    const std::vector<std::string> &slotLabels, const std::vector<std::string> &slotDisplays, uint64_t pickerTextureId,
    float labelWidth, const std::string &materialsLabel)
{
    if (slotLabels.size() != slotDisplays.size())
        throw std::invalid_argument("Material slot label/display counts do not match.");

    const auto &colors = EditorThemeRegistry::Colors();
    const auto &floats = EditorThemeRegistry::Floats();
    const auto outlineIt = colors.find("DND_DROP_OUTLINE");
    const ImVec4 dropOutline = outlineIt != colors.end() ? outlineIt->second : ImVec4(1, 1, 1, 0.85f);
    const auto thicknessIt = floats.find("DND_DROP_OUTLINE_THICKNESS");
    const float dropOutlineThickness = thicknessIt != floats.end() ? thicknessIt->second : 1.5f;
    std::vector<ObjectFieldInteraction> interactions;

    auto label = [&](const std::string &text) { InspectorFieldLabel(text, labelWidth); };

    auto renderField = [&](int index, const std::string &fieldId, const std::string &fieldLabel,
                           const std::string &display, const std::string &typeHint,
                           const std::vector<std::string> &acceptTypes) {
        label(fieldLabel);
        ObjectFieldInteraction interaction;
        interaction.index = index;
        interaction.flags = RenderObjectFieldChrome(fieldId, display, typeHint, false, true, true, pickerTextureId);

        ImGui::PushStyleColor(ImGuiCol_DragDropTarget, ImVec4(0, 0, 0, 0));
        if (ImGui::BeginDragDropTarget()) {
            const ImVec2 min = ImGui::GetItemRectMin();
            const ImVec2 max = ImGui::GetItemRectMax();
            ImGui::GetWindowDrawList()->AddRect(min, max, ImGui::ColorConvertFloat4ToU32(dropOutline), 0.0f, 0,
                                                dropOutlineThickness);
            for (const auto &acceptType : acceptTypes) {
                if (AcceptDragDropPayload(acceptType, &interaction.payload)) {
                    interaction.payloadType = acceptType;
                    break;
                }
            }
            ImGui::EndDragDropTarget();
        }
        ImGui::PopStyleColor();

        ImGui::PushID(fieldId.c_str());
        interaction.popupOpen = ImGui::IsPopupOpen("##obj_picker");
        ImGui::PopID();
        if (interaction.flags != 0 || interaction.popupOpen || !interaction.payloadType.empty())
            interactions.push_back(std::move(interaction));
    };

    renderField(-1, meshFieldId, meshLabel, meshDisplay, "Mesh", {"MODEL_GUID", "MODEL_FILE"});
    ImGui::Spacing();
    PushMonoFont();
    ImGui::TextColored(EditorThemeRegistry::Color("TEXT_DISABLED"), "%s", materialsLabel.c_str());
    ImGui::SameLine();
    ImGui::TextColored(EditorThemeRegistry::Color("TEXT_DISABLED"), "%zu", slotLabels.size());
    PopFont();
    ImGui::Separator();
    for (size_t index = 0; index < slotLabels.size(); ++index) {
        renderField(static_cast<int>(index), "mat_" + std::to_string(index), slotLabels[index], slotDisplays[index],
                    "Material", {"MATERIAL_FILE"});
    }
    return interactions;
}

} // namespace infernux
