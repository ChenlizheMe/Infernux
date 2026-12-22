#pragma once

#include <imgui.h>

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

struct SDL_Window;

namespace infernux
{
namespace textlayout
{
class TextGeometry;
}

// ── Property batch rendering ────────────────────────────────────────────
// Python builds a list of PropertyDesc, C++ renders all widgets in one call.

struct PropertyDesc
{
    enum Type : uint8_t
    {
        Float = 0,
        Int = 1,
        Bool = 2,
        String = 3,
        Vec2 = 4,
        Vec3 = 5,
        Vec4 = 6,
        Enum = 7,
        Color = 8
    };
    Type type = Float;
    std::string widgetId;
    std::string label;
    // Stable automation identity. Kept separate from the invisible ImGui
    // widget ID so Inspector renderers can change layout without changing
    // the public semantic contract.
    std::string semanticId;
    float fVal[4] = {0, 0, 0, 0}; // Float or vector x/y/z/w
    int64_t iVal = 0;             // Int (including uint32 masks) or enum index
    bool bVal = false;            // Bool
    std::string sVal;             // String value
    float rangeMin = -1e6f;
    float rangeMax = 1e6f;
    int64_t intRangeMin = 0;
    int64_t intRangeMax = 0;
    bool hasRange = false;
    float speed = 0.1f;
    bool slider = false;
    bool multiline = false;
    bool mixed = false;
    bool readonly = false;
    std::string readonlyText;
    std::string infoText;
    bool fieldLabel = false; // Render Bool as a label + checkbox field.
    std::vector<std::string> enumNames;
    std::string header;  // Section header text above this field (empty = none)
    float space = 0;     // Vertical padding before this field
    std::string tooltip; // Hover tooltip for the field label (empty = none)
};

struct PropertyChange
{
    int index;
    PropertyDesc::Type type;
    float fVal[4] = {0, 0, 0, 0};
    int64_t iVal = 0;
    bool bVal = false;
    std::string sVal;
};

struct ObjectFieldInteraction
{
    int index = -1;
    uint32_t flags = 0;
    bool popupOpen = false;
    std::string payloadType;
    std::string payload;
};

struct PropertyBatchPlan
{
    std::vector<PropertyDesc> descriptors;
};

class InxGUIContext
{
  public:
    enum EditLifecycleFlag : uint32_t
    {
        EditChanged = 1u << 0u,
        EditActive = 1u << 1u,
        EditActivated = 1u << 2u,
        EditDeactivatedAfterEdit = 1u << 3u,
        EditDeactivated = 1u << 4u,
    };

    /* Authored UI units -> SDL window units, maintained by InxGUI. */
    static float s_dpiScale;
    float GetDpiScale() const;
    float InspectorLabelWidth() const;
    void InspectorFieldLabel(const std::string &text, float valueColumn = 0.0f);
    void InspectorFieldInfo(const std::string &text, float valueColumn = 0.0f);
    float TextLineHeightWithSpacing() const;
    void ReadonlyField(const std::string &id, const std::string &text);
    void EmptyState(const std::string &id, const std::string &icon, const std::string &title, const std::string &hint,
                    float height = 0.0f, bool interactive = true);
    void DrawGradientRect(float x0, float y0, float x1, float y1, const std::array<float, 4> &left,
                          const std::array<float, 4> &right);
    void DrawTriangleFilled(const std::array<float, 2> &a, const std::array<float, 2> &b, const std::array<float, 2> &c,
                            const std::array<float, 4> &color);
    void DrawPolyline(const std::vector<std::array<float, 2>> &points, const std::array<float, 4> &color,
                      float thickness = 1.0f, bool closed = false);

    /* Monospace face for numbers, paths and code, maintained by InxGUI. The
       default ImGui font is the `ui` face; pair every push with PopFont(). */
    static ImFont *s_monoFont;
    void PushUIFont(float fontSize);
    void PushMonoFont();
    void PopFont();

    /// All editor surfaces resolve pinned icons through their owning GUI.
    std::function<uint64_t(const std::string &)> resolveEditorIcon;

    /// Chrome surface behind editor windows; installed by the GUI renderer.
    void SetSurfaceRenderer(std::function<void()> render)
    {
        m_surfaceRenderer = std::move(render);
    }
    void DrawWindowSurface()
    {
        if (m_surfaceRenderer)
            m_surfaceRenderer();
    }
    std::function<void()> m_surfaceRenderer;

    uint64_t EditorIcon(const std::string &name) const;
    bool IconButton(const std::string &id, const std::string &icon, const std::string &tooltip, float width,
                    float height);

    /// True only while ImGui is inside a frame with an active window.
    /// Native batch renderers use this to avoid entering widgets from
    /// selection/change callbacks that can run between panel renders.
    [[nodiscard]] bool CanRenderWidgets() const;
    /// Capture popup ownership before panel rendering starts. A popup can
    /// close while consuming a click, so querying only the current popup
    /// stack later in the frame would let that click reach a panel below it.
    void BeginFrameInteractionState();
    [[nodiscard]] bool IsPointerActivationBlockedByPopup() const;
    /* basic text & labels */
    void Label(const std::string &text);
    void FieldLabel(const std::string &text, float columnWidth);
    void TextWrapped(const std::string &text);

    /* buttons / clickables */
    bool Button(const std::string &label, std::function<void()> onClick, float width = 0.0f, float height = 0.0f);
    bool RadioButton(const std::string &label, bool active);
    bool Selectable(const std::string &label, bool selected = false, int flags = 0, float width = 0.0f,
                    float height = 0.0f);
    bool SelectableRow(const std::string &label, bool selected, const std::string &status,
                       const std::array<float, 4> &statusColor, float height, float paddingX);
    int SelectableListClipped(size_t itemCount, const std::function<std::string(size_t)> &labelAt);

    /* value editors */
    bool Checkbox(const std::string &label, bool *value);
    /// Inspector checkbox: square at ``INSPECTOR_CHECKBOX_BOX_SCALE``, label at normal font size.
    bool CheckboxInspector(const std::string &label, bool *value);
    bool CheckboxField(const std::string &label, bool *value);
    void IntSlider(const std::string &label, int *value, int min, int max);
    void FloatSlider(const std::string &label, float *value, float min, float max, const char *format = nullptr);
    bool DragFloat(const std::string &label, float *value, float speed = 1.0f, float min = 0.0f, float max = 0.0f,
                   const char *fmt = "%.3f", float power = 1.0f, const std::string &semanticId = "");
    bool DragInt(const std::string &label, int *value, float speed = 1.0f, int min = 0, int max = 0,
                 const char *fmt = "%d");

    void TextInput(const std::string &label, char *buffer, size_t bufferSize);
    void TextArea(const std::string &label, char *buffer, size_t bufferSize);
    bool TextInput(const std::string &label, std::string &value);
    bool TextArea(const std::string &label, std::string &value);
    bool InputTextWithHint(const std::string &label, const std::string &hint, std::string &value, int flags = 0);
    bool InputTextWithHint(const std::string &label, const std::string &hint, char *buffer, size_t bufferSize,
                           int flags = 0);
    bool InputInt(const std::string &label, int *value, int step = 1, int stepFast = 100, int flags = 0,
                  const std::string &semanticId = "");
    bool InputUInt(const std::string &label, uint32_t *value, uint32_t step = 1, uint32_t stepFast = 100, int flags = 0,
                   const std::string &semanticId = "");
    bool InputFloat(const std::string &label, float *value, float step = 0.0f, float stepFast = 0.0f, int flags = 0,
                    const std::string &semanticId = "");

    void ColorEdit(const std::string &label, float color[4], bool hdr = false);
    bool ColorSwatch(const std::string &id, const std::array<float, 4> &color, float width = 0, float height = 0,
                     bool hdr = false);
    bool ColorPicker(const std::string &label, float color[4], int flags = 0);
    void Vector2Control(const std::string &label, float value[2], float speed = 0.1f, float labelWidth = 0.0f,
                        const std::string &axisSemanticBase = "");
    void Vector3Control(const std::string &label, float value[3], float speed = 0.1f, float labelWidth = 0.0f,
                        const std::string &axisSemanticBase = "");
    void Vector4Control(const std::string &label, float value[4], float speed = 0.1f, float labelWidth = 0.0f);
    [[nodiscard]] uint32_t GetLastEditLifecycleFlags() const
    {
        return m_lastEditLifecycleFlags;
    }

    /* combo & lists */
    /// Editor dropdown: flat field frame + chevron, shared popup chrome. The
    /// popup may hold any content; call EndCombo() only when this returns true.
    /// flags: ImGuiComboFlags (WidthFitPreview sizes the frame to the preview).
    bool BeginCombo(const std::string &label, const std::string &preview, int flags = 0);
    void EndCombo();
    bool Combo(const std::string &label, int *currentItem, const std::vector<std::string> &items,
               int popupMaxHeightInItems = -1);
    uint64_t FlagsCombo(const std::string &label, uint64_t value, const std::vector<std::string> &items,
                        const std::vector<uint64_t> &masks, const std::string &preview);
    int SearchableCombo(const std::string &id, int currentItem, const std::vector<std::string> &items,
                        float width = 0.0f, int maxVisibleItems = 8, const std::string &searchHint = "Filter...",
                        const std::string &emptyText = "No results");

    using TransientBeginHandler =
        std::function<void(const std::string &, const std::string &, int, std::function<bool()>)>;
    using TransientEndHandler = std::function<void(const std::string &)>;
    void SetTransientInteractionBridge(TransientBeginHandler begin, TransientEndHandler end)
    {
        m_transientBegin = std::move(begin);
        m_transientEnd = std::move(end);
    }
    void ClearTransientInteractionBridge()
    {
        m_transientBegin = {};
        m_transientEnd = {};
    }
    bool ListBox(const std::string &label, int *currentItem, const std::vector<std::string> &items,
                 int heightInItems = -1);

    /* progress & indicators */
    void ProgressBar(float fraction, float width = 0.0f, float height = 0.0f, const std::string &overlay = "");
    void EditorActivityProgressBar(float fraction, float height = 22.0f, const std::string &overlay = "");
    void EditorActivityStatusRow(const std::string &status);

    /* layout helpers */
    void BeginGroup(const std::string &name = "");
    void EndGroup();
    void BeginFramedGroup(float paddingX, float paddingY, float rounding, const std::array<float, 4> &background,
                          const std::array<float, 4> &border);
    void EndFramedGroup();

    void SameLine(float offsetFromStartX = 0.0f, float spacing = -1.0f);
    void AlignTextToFramePadding();
    void SetScrollHereY(float centerYRatio = 0.5f);
    float GetScrollY();
    float GetScrollMaxY();
    void SetScrollX(float scrollX);
    void SetScrollY(float scrollY);
    void Separator();
    void Spacing();
    void Dummy(float width, float height);
    void NewLine();

    /* tree & collapsing sections */
    bool TreeNode(const std::string &label);
    bool TreeNodeEx(const std::string &label, int flags);
    void TreePop();
    void SetNextItemOpen(bool is_open, int cond = 0);
    void SetNextItemAllowOverlap();
    bool CollapsingHeader(const std::string &label);
    bool RenderCompactSectionHeader(const std::string &label, uint64_t iconId, bool defaultOpen, int openCondition,
                                    bool allowOverlap, float framePadX, float framePadY, float itemSpacingX,
                                    float itemSpacingY, float borderSize, bool zeroIndent, float fontScale,
                                    float rightMargin, float iconSize, const std::array<float, 4> &headerColor,
                                    const std::array<float, 4> &hoverColor, const std::array<float, 4> &activeColor,
                                    bool useTextColor, const std::array<float, 4> &textColor);
    bool IsItemClicked(int mouseButton = 0);

    /* tab bars */
    bool BeginTabBar(const std::string &id);
    void EndTabBar();
    bool BeginTabItem(const std::string &label, bool *open = nullptr, bool selected = false);
    void EndTabItem();

    /* main-menu / menus */
    bool BeginMainMenuBar();
    void EndMainMenuBar();
    bool BeginMenu(const std::string &label, bool enabled = true, const std::string &semanticId = "");
    void EndMenu();
    bool MenuItem(const std::string &label, const std::string &shortcut = "", bool selected = false,
                  bool enabled = true);

    /* child regions & windows */
    bool BeginChild(const std::string &id, float width = 0.0f, float height = 0.0f, bool border = false, int flags = 0,
                    bool padding = false);
    void EndChild();

    /* pop-ups & tooltips */
    void OpenPopup(const std::string &id);
    bool BeginPopup(const std::string &id, bool resizable = false);
    bool BeginPopupModal(const std::string &title, int flags = 0);
    bool BeginPopupContextItem(const std::string &id = "", int mouseButton = 1);
    bool BeginPopupContextWindow(const std::string &id = "", int mouseButton = 1, bool noOpenOverItems = false);
    void EndPopup();
    void CloseCurrentPopup();
    void BeginTooltip();
    void EndTooltip();
    void SetTooltip(const std::string &text);

    /* images */
    void Image(void *textureId, float width, float height, float uv0_x = 0.0f, float uv0_y = 0.0f, float uv1_x = 1.0f,
               float uv1_y = 1.0f);
    bool ImageButton(const std::string &id, void *textureId, float width, float height, float uv0_x = 0.0f,
                     float uv0_y = 0.0f, float uv1_x = 1.0f, float uv1_y = 1.0f);

    /* tables */
    bool BeginTable(const std::string &id, int columns, int flags = 0, float innerWidth = 0.0f);
    void EndTable();
    void TableSetupColumn(const std::string &label, int flags = 0, float initWidthOrWeight = 0.0f, int userID = 0);
    void TableHeadersRow();
    void TableNextRow();
    void TableSetColumnIndex(int columnIndex);
    bool TableNextColumn();

    /* misc helpers */
    bool CheckboxFlags(const std::string &label, unsigned int *flags, unsigned int flagValue);

    void SetNextItemWidth(float width);
    void SetNextWindowSize(float width, float height, int cond = 0);
    void SetNextWindowPos(float x, float y, int cond = 0, float pivot_x = 0.0f, float pivot_y = 0.0f);
    void SetNextWindowFocus();
    void SetWindowFocus();
    void GetMainViewportBounds(float *x, float *y, float *w, float *h);
    bool BeginWindow(const std::string &name, bool *open = nullptr, int flags = 0);
    void EndWindow();
    /// True when the current root window is actually presented to the user.
    /// Unlike BeginWindow's return value, this remains stable for the selected
    /// tab of a dock node when editor rendering is throttled.
    bool IsCurrentWindowContentPresented();

    /* layout query */
    float CalcTextWidth(const std::string &text);
    float GetContentRegionAvailWidth();
    float GetContentRegionAvailHeight();
    float GetCursorPosX();
    float GetCursorPosY();
    /// Return whether the vertical region at the current cursor intersects
    /// the current window clip rectangle.
    bool IsVirtualizedRegionVisible(float height);
    void SetCursorPosX(float x);
    void SetCursorPosY(float y);
    void SetCursorScreenPos(float x, float y);
    float GetWindowPosX();
    float GetWindowPosY();
    float GetWindowWidth();

    // Item rectangle (last item)
    float GetItemRectMinX();
    float GetItemRectMinY();
    float GetItemRectMaxX();
    float GetItemRectMaxY();
    std::array<float, 4> GetItemVisibleRect();

    // Explicit semantic hooks for raw ImGui widgets that bypass this wrapper.
    // They are inert unless the remote validation capture is enabled.
    void RecordSemanticItem(const std::string &kind, const std::string &label, bool enabled = true,
                            const std::string &semanticId = "", std::optional<bool> boolValue = std::nullopt,
                            std::optional<double> numericValue = std::nullopt,
                            std::optional<std::string> stringValue = std::nullopt);
    void RecordSemanticRect(const std::string &kind, const std::string &label, float x, float y, float width,
                            float height, bool enabled = true, const std::string &semanticId = "");
    void RecordSemanticWindow(const std::string &kind, const std::string &label, const std::string &semanticId = "");

    /* invisible button (for splitter) */
    bool InvisibleButton(const std::string &id, float width, float height);
    bool IsItemActive();
    bool IsItemEdited();
    bool IsAnyItemActive();
    bool IsItemHovered();
    bool IsItemFocused();

    /* focus & activation */
    void SetKeyboardFocusHere(int offset = 0);
    bool IsItemDeactivated();
    bool IsItemDeactivatedAfterEdit();

    float GetMouseDragDeltaY(int button = 0);
    void ResetMouseDragDelta(int button = 0);

    /* ID stack - for unique widget IDs */
    void PushID(int id);
    void PushID(const std::string &id);
    void PopID();

    /* Style API */
    void PushStyleColor(int idx, float r, float g, float b, float a);
    void PopStyleColor(int count = 1);
    void PushStyleVarFloat(int idx, float val);
    void PushStyleVarVec2(int idx, float x, float y);
    void PopStyleVar(int count = 1);
    void BeginDisabled(bool disabled = true);
    void EndDisabled();

    /* Drag and Drop */
    bool BeginDragDropSource(int flags = 0);
    bool SetDragDropPayload(const std::string &type, uint64_t data);
    bool SetDragDropPayload(const std::string &type, const std::string &data);
    void EndDragDropSource();
    bool BeginDragDropTarget();
    bool BeginDragDropTargetRect(float minX, float minY, float maxX, float maxY, const std::string &targetId);
    bool AcceptDragDropPayload(const std::string &type, uint64_t *outData);
    bool AcceptDragDropPayload(const std::string &type, std::string *outData, int flags = 0);
    /// Accept whichever payload is being dragged (uses current ImGui payload ``DataType``).
    bool AcceptAnyDragDropPayload(std::string *outType, uint64_t *outU64, std::string *outStr, bool *outIsU64);
    void EndDragDropTarget();

    /* mouse cursor */
    void SetMouseCursor(int cursorType); // 0=Arrow, 1=TextInput, 2=ResizeAll, 3=ResizeNS, 4=ResizeEW, 5=ResizeNESW,
                                         // 6=ResizeNWSE, 7=Hand, 8=NotAllowed

    // ========================================================================
    // Scene View Input API - for Unity-style editor camera controls
    // ========================================================================

    /* mouse state */
    bool IsMouseButtonDown(int button); // 0=left, 1=right, 2=middle
    bool IsMouseButtonClicked(int button);
    bool IsMouseDoubleClicked(int button = 0);
    bool IsMouseDragging(int button, float lockThreshold = -1.0f);
    float GetMouseDragDeltaX(int button = 0);
    float GetMousePosX();
    float GetMousePosY();
    float GetMouseWheelDelta(); // scroll delta

    /* keyboard state */
    bool IsKeyDown(int keyCode);     // ImGuiKey enum values
    bool IsKeyPressed(int keyCode);  // Just pressed this frame
    bool IsKeyReleased(int keyCode); // Just released this frame

    /* window focus */
    bool IsWindowFocused(int flags = 0); // Is current window focused
    bool IsWindowHovered(int flags = 0); // Is mouse over window
    bool WantTextInput();                // True when a text field is active (shortcuts should be suppressed)

    /* helper: capture mouse input in scene view */
    void CaptureMouseFromApp(bool capture);    // Prevent app from receiving mouse
    void CaptureKeyboardFromApp(bool capture); // Prevent app from receiving keyboard

    /* mouse warp for Unity-style screen-edge wrapping */
    void WarpMouseGlobal(float x, float y);                        // Warp cursor to global screen coords
    float GetGlobalMousePosX();                                    // Global (screen) mouse X
    float GetGlobalMousePosY();                                    // Global (screen) mouse Y
    void GetDisplayBounds(float *x, float *y, float *w, float *h); // Primary display rect

    /* clipboard */
    void SetClipboardText(const std::string &text);
    std::string GetClipboardText();

    /* editable multiline text input */
    std::string InputTextMultiline(const std::string &label, const std::string &text, size_t bufferSize, float width,
                                   float height, int flags);

    /* font scale (affects all subsequent ImGui text in the current window) */
    void SetWindowFontScale(float scale);

    /* draw list primitives (screen-space) */
    void DrawRect(float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                  float thickness = 1.0f, float rounding = 0.0f);
    void DrawFilledRect(float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                        float rounding = 0.0f);
    void DrawFilledRectRotated(float minX, float minY, float maxX, float maxY, float r, float g, float b, float a,
                               float rotation = 0.0f, bool mirrorH = false, bool mirrorV = false,
                               float rounding = 0.0f);
    // Internal UI-editor geometry boundary; existing drawing APIs stay unscaled.
    int DrawVertexCursor() const;
    void ScaleDrawVertices(int first, float pivotX, float pivotY, float rotation, float scaleX, float scaleY);
    void DrawLine(float x1, float y1, float x2, float y2, float r, float g, float b, float a, float thickness = 1.0f);
    void DrawCircle(float centerX, float centerY, float radius, float r, float g, float b, float a,
                    float thickness = 1.0f, int segments = 0);
    void DrawFilledCircle(float centerX, float centerY, float radius, float r, float g, float b, float a,
                          int segments = 0);
    void DrawImageRect(uint64_t textureId, float minX, float minY, float maxX, float maxY, float uv0_x = 0.0f,
                       float uv0_y = 0.0f, float uv1_x = 1.0f, float uv1_y = 1.0f, float tintR = 1.0f,
                       float tintG = 1.0f, float tintB = 1.0f, float tintA = 1.0f, float rotation = 0.0f,
                       bool mirrorH = false, bool mirrorV = false, float rounding = 0.0f);
    void DrawFilledImage(uint64_t textureId, float minX, float minY, float maxX, float maxY, float u0 = 0, float v0 = 0,
                         float u1 = 1, float v1 = 1, float r = 1, float g = 1, float b = 1, float a = 1,
                         float amount = 1, int method = 4, int origin = 0, bool clockwise = true, float rotation = 0,
                         bool mirrorH = false, bool mirrorV = false);
    void DrawText(float x, float y, const std::string &text, float r, float g, float b, float a, float fontSize = 0.0f);
    void DrawTextAligned(float minX, float minY, float maxX, float maxY, const std::string &text, float r, float g,
                         float b, float a, float alignX, float alignY, float fontSize = 0.0f, bool clip = false);
    void DrawTextRotated90Aligned(float minX, float minY, float maxX, float maxY, const std::string &text, float r,
                                  float g, float b, float a, float alignX, float alignY, float fontSize = 0.0f,
                                  bool clockwise = false, bool clip = false);
    void DrawTextExAligned(float minX, float minY, float maxX, float maxY, const std::string &text, float r, float g,
                           float b, float a, float alignX, float alignY, float fontSize = 0.0f, float wrapWidth = 0.0f,
                           float rotation = 0.0f, bool mirrorH = false, bool mirrorV = false, bool clip = false,
                           const std::string &fontPath = "", float lineHeight = 1.0f, float letterSpacing = 0.0f,
                           const std::vector<std::string> &fallbackFontPaths = {});
    void DrawTextGeometry(float minX, float minY, float maxX, float maxY, textlayout::TextGeometry &geometry, float r,
                          float g, float b, float a, float alignX, float alignY, float scale, float rotation,
                          bool mirrorH, bool mirrorV, bool clip, float opacity = 1.0f,
                          const std::array<float, 4> &materialColor = {1.f, 1.f, 1.f, 1.f});
    std::pair<float, float> CalcTextSizeA(const std::string &text, float fontSize = 0.0f,
                                          const std::string &fontPath = "", float lineHeight = 1.0f,
                                          float letterSpacing = 0.0f,
                                          const std::vector<std::string> &fallbackFontPaths = {});
    std::pair<float, float> CalcTextSizeWrappedA(const std::string &text, float fontSize = 0.0f, float wrapWidth = 0.0f,
                                                 const std::string &fontPath = "", float lineHeight = 1.0f,
                                                 float letterSpacing = 0.0f,
                                                 const std::vector<std::string> &fallbackFontPaths = {});

    /* draw list clip rect (for custom clipping of draw primitives) */
    void PushDrawListClipRect(float minX, float minY, float maxX, float maxY, bool intersectWithCurrent = true);
    void PopDrawListClipRect();

    /* batch property rendering — renders all scalar fields in one call */
    std::vector<PropertyChange> RenderPropertyBatch(const std::vector<PropertyDesc> &descriptors, float labelWidth,
                                                    int *activeIndex = nullptr,
                                                    int *deactivatedAfterEditIndex = nullptr);
    uint32_t RenderObjectFieldChrome(const std::string &fieldId, const std::string &displayText,
                                     const std::string &typeHint, bool selected, bool clickable, bool hasPicker,
                                     uint64_t pickerTextureId, const std::string &semanticId = "",
                                     float fixedWidth = 0.0f);
    std::vector<ObjectFieldInteraction>
    RenderMeshRendererInspectorFields(const std::string &meshFieldId, const std::string &meshLabel,
                                      const std::string &meshDisplay, const std::vector<std::string> &slotLabels,
                                      const std::vector<std::string> &slotDisplays, uint64_t pickerTextureId,
                                      float labelWidth, const std::string &materialsLabel = "Materials");

  private:
    struct FramedGroup
    {
        ImDrawListSplitter splitter;
        ImDrawList *drawList = nullptr;
        float paddingX = 0, paddingY = 0, width = 0, rounding = 0;
        ImVec2 origin;
        float workMaxX = 0, contentMaxX = 0;
        ImU32 background = 0, border = 0;
    };
    std::deque<FramedGroup> m_framedGroups;
    size_t m_framedGroupDepth = 0;

    struct SearchableComboState
    {
        std::array<char, 256> filter{};
        int highlightedItem = -1;
        bool needsSearchFocus = false;
        bool scrollToHighlight = false;
        bool wasOpen = false;
        bool restoreTriggerFocus = false;
        bool closeRequested = false;
    };

    // Infinite-drag helper: warps cursor to opposite screen edge when it
    // reaches the boundary, giving a Unity-style infinite-drag feel.
    void DrawRangedScalar(const char *id, ImGuiDataType type, void *value, const void *min, const void *max,
                          float speed, const char *format = nullptr);
    void HandleDragCapture(); // call after every ImGui::DragXXX
    void CompensateWarp();    // call before every ImGui::DragXXX to fix delta

    int m_ignoreMouseDeltaUntilFrame = -1;
    uint32_t m_lastEditLifecycleFlags = 0;
    bool m_popupOwnedPointerAtFrameStart = false;
    int m_childBgTransparentCount = 0; // ChildBg transparency pushed inside popups
    std::unordered_map<std::string, SearchableComboState> m_searchableComboStates;
    TransientBeginHandler m_transientBegin;
    TransientEndHandler m_transientEnd;
};

} // namespace infernux
