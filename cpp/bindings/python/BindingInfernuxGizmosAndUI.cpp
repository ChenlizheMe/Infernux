/**
 * @file BindingInfernuxGizmosAndUI.cpp
 * @brief Python bindings for EditorCamera, InxScreenUIRenderer, scene picking, editor tools, and gizmos.
 */

#include "BindingInfernuxInternal.h"
#include "DisplayText.h"
#include "MatrixPyBridge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <function/renderer/EditorTools.h>
#include <function/renderer/GizmosDrawCallBuffer.h>
#include <function/renderer/gui/InxScreenUIRenderer.h>
#include <function/renderer/gui/InxTextGeometry.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/scene/EditorCameraController.h>
#include <function/scene/PythonNativeLifetime.h>
#include <glm/glm.hpp>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace infernux;
namespace py = pybind11;

namespace infernux::infernux_binding
{

void BindInfernuxEditorAndUITypes(py::module_ &m)
{
    // ---- Editor gizmo handle IDs (exposed so Python can identify gizmo picks) ----
    m.attr("GIZMO_X_AXIS_ID") = EditorTools::X_AXIS_ID;
    m.attr("GIZMO_Y_AXIS_ID") = EditorTools::Y_AXIS_ID;
    m.attr("GIZMO_Z_AXIS_ID") = EditorTools::Z_AXIS_ID;
    m.attr("GIZMO_XY_PLANE_ID") = EditorTools::XY_PLANE_ID;
    m.attr("GIZMO_XZ_PLANE_ID") = EditorTools::XZ_PLANE_ID;
    m.attr("GIZMO_YZ_PLANE_ID") = EditorTools::YZ_PLANE_ID;
    m.attr("GIZMO_CENTER_ID") = EditorTools::CENTER_ID;
    m.attr("GIZMO_RECT_LEFT_ID") = EditorTools::RECT_LEFT_ID;
    m.attr("GIZMO_RECT_RIGHT_ID") = EditorTools::RECT_RIGHT_ID;
    m.attr("GIZMO_RECT_BOTTOM_ID") = EditorTools::RECT_BOTTOM_ID;
    m.attr("GIZMO_RECT_TOP_ID") = EditorTools::RECT_TOP_ID;
    m.attr("GIZMO_RECT_BOTTOM_LEFT_ID") = EditorTools::RECT_BOTTOM_LEFT_ID;
    m.attr("GIZMO_RECT_BOTTOM_RIGHT_ID") = EditorTools::RECT_BOTTOM_RIGHT_ID;
    m.attr("GIZMO_RECT_TOP_LEFT_ID") = EditorTools::RECT_TOP_LEFT_ID;
    m.attr("GIZMO_RECT_TOP_RIGHT_ID") = EditorTools::RECT_TOP_RIGHT_ID;
    m.attr("GIZMO_RECT_CENTER_ID") = EditorTools::RECT_CENTER_ID;

    // ---- EditorCamera (property-based camera access) ----
    py::class_<EditorCameraController>(m, "EditorCamera",
                                       "Editor camera controller with property-based access.\n"
                                       "Access via engine.editor_camera.")
        .def_property(
            "fov",
            [](EditorCameraController &self) -> float {
                auto *cam = self.GetCamera();
                return cam ? cam->GetFieldOfView() : 60.0f;
            },
            [](EditorCameraController &self, float v) {
                auto *cam = self.GetCamera();
                if (cam)
                    cam->SetFieldOfView(v);
            },
            "Vertical field of view in degrees")
        .def_property(
            "orthographic",
            [](EditorCameraController &self) -> bool {
                auto *cam = self.GetCamera();
                return cam && cam->GetProjectionMode() == CameraProjection::Orthographic;
            },
            [](EditorCameraController &self, bool value) {
                auto *cam = self.GetCamera();
                if (cam)
                    cam->SetProjectionMode(value ? CameraProjection::Orthographic : CameraProjection::Perspective);
            },
            "Whether the Scene camera uses orthographic projection")
        .def_property(
            "orthographic_size",
            [](EditorCameraController &self) -> float {
                auto *cam = self.GetCamera();
                return cam ? cam->GetOrthographicSize() : 5.0f;
            },
            [](EditorCameraController &self, float value) {
                auto *cam = self.GetCamera();
                if (cam)
                    cam->SetOrthographicSize(value);
            },
            "Orthographic Scene camera half-height")
        .def_property(
            "near_clip",
            [](EditorCameraController &self) -> float {
                auto *cam = self.GetCamera();
                return cam ? cam->GetNearClip() : 0.01f;
            },
            [](EditorCameraController &self, float v) {
                auto *cam = self.GetCamera();
                if (cam)
                    cam->SetNearClip(v);
            },
            "Near clipping distance")
        .def_property(
            "far_clip",
            [](EditorCameraController &self) -> float {
                auto *cam = self.GetCamera();
                return cam ? cam->GetFarClip() : 1000.0f;
            },
            [](EditorCameraController &self, float v) {
                auto *cam = self.GetCamera();
                if (cam)
                    cam->SetFarClip(v);
            },
            "Far clipping distance")
        .def_property_readonly(
            "position",
            [](EditorCameraController &self) -> glm::vec3 {
                auto *cam = self.GetCamera();
                if (cam && cam->GetGameObject()) {
                    return cam->GetGameObject()->GetTransform()->GetPosition();
                }
                return glm::vec3(0.0f);
            },
            "Camera position as Vector3")
        .def_property_readonly("view_matrix",
                               [](EditorCameraController &self) {
                                   auto *camera = self.GetCamera();
                                   return binding::Matrix4ToPython(camera ? camera->GetViewMatrix() : glm::mat4(1.0f));
                               })
        .def_property_readonly("projection_matrix",
                               [](EditorCameraController &self) {
                                   auto *camera = self.GetCamera();
                                   return binding::Matrix4ToPython(camera ? camera->GetProjectionMatrix()
                                                                          : glm::mat4(1.0f));
                               })
        .def_property_readonly(
            "rotation",
            [](EditorCameraController &self) -> py::tuple { return py::make_tuple(self.GetYaw(), self.GetPitch()); },
            "Camera rotation as (yaw, pitch) tuple")
        .def("reset", &EditorCameraController::Reset, "Reset camera to default position and orientation")
        .def(
            "focus_on",
            [](EditorCameraController &self, float x, float y, float z, float distance) {
                self.FocusOn(glm::vec3(x, y, z), distance);
            },
            py::arg("x"), py::arg("y"), py::arg("z"), py::arg("distance") = 10.0f,
            "Focus camera on a world-space point")
        .def_readwrite("rotation_speed", &EditorCameraController::rotationSpeed, "Mouse rotation sensitivity")
        .def_readwrite("pan_speed", &EditorCameraController::panSpeed, "Middle-mouse pan sensitivity")
        .def_readwrite("zoom_speed", &EditorCameraController::zoomSpeed, "Scroll wheel zoom sensitivity")
        .def_readwrite("move_speed", &EditorCameraController::moveSpeed, "WASD movement speed")
        .def_readwrite("move_speed_boost", &EditorCameraController::moveSpeedBoost, "Shift speed multiplier")
        .def_property_readonly(
            "focus_point", [](EditorCameraController &self) -> glm::vec3 { return self.GetFocusPoint(); },
            "Camera focus/orbit point as Vector3")
        .def_property_readonly(
            "focus_distance", [](EditorCameraController &self) -> float { return self.GetFocusDistance(); },
            "Distance from the camera to the focus/orbit point")
        .def(
            "restore_state",
            [](EditorCameraController &self, float pos_x, float pos_y, float pos_z, float focus_x, float focus_y,
               float focus_z, float focus_dist, float yaw, float pitch) {
                self.RestoreState(glm::vec3(pos_x, pos_y, pos_z), glm::vec3(focus_x, focus_y, focus_z), focus_dist, yaw,
                                  pitch);
            },
            py::arg("pos_x"), py::arg("pos_y"), py::arg("pos_z"), py::arg("focus_x"), py::arg("focus_y"),
            py::arg("focus_z"), py::arg("focus_dist"), py::arg("yaw"), py::arg("pitch"),
            "Restore full camera state (position, focus, orientation)")
        .def(
            "world_to_screen_point",
            [](EditorCameraController &self, float x, float y, float z) -> glm::vec2 {
                auto *camera = self.GetCamera();
                if (!camera)
                    return glm::vec2(0.0f);
                return camera->WorldToScreenPoint(glm::vec3(x, y, z));
            },
            py::arg("x"), py::arg("y"), py::arg("z"),
            "Project world position into current Scene View render target coordinates");

    // ========================================================================
    // Desktop Screen UI submission. Common UI types are registered with RHI.
    // ========================================================================
    py::class_<InxScreenUIRenderer::CommandPacket, std::shared_ptr<InxScreenUIRenderer::CommandPacket>>(
        m, "_UICommandPacket");
    NativeClass<InxScreenUIRenderer>(m, "InxScreenUIRenderer")
        .def("_set_prepared_pose_reads", &InxScreenUIRenderer::SetPreparedPoseReads)
        .def("begin_command_packet", &InxScreenUIRenderer::BeginCommandPacket)
        .def("end_command_packet", &InxScreenUIRenderer::EndCommandPacket)
        .def("abort_command_packet", &InxScreenUIRenderer::AbortCommandPacket)
        .def("append_command_packets", &InxScreenUIRenderer::AppendCommandPackets, py::arg("packets"),
             py::arg("opacities") = std::vector<float>{})
        .def("command_packet_epoch", &InxScreenUIRenderer::GetCommandPacketEpoch)
        .def("set_material_binding",
             static_cast<void (InxScreenUIRenderer::*)(ScreenUIList, const std::string &, uint64_t,
                                                       const std::string &)>(&InxScreenUIRenderer::SetMaterialBinding),
             py::arg("list"), py::arg("material_guid"), py::arg("generation"), py::arg("pipeline_key"),
             "Bind a GUID-backed UI material contract to the next draw command")
        .def("set_material_binding",
             static_cast<void (InxScreenUIRenderer::*)(ScreenUIList, const std::string &, uint64_t, const std::string &,
                                                       const std::array<float, 4> &, bool, float)>(
                 &InxScreenUIRenderer::SetMaterialBinding),
             py::arg("list"), py::arg("material_guid"), py::arg("generation"), py::arg("pipeline_key"),
             py::arg("base_color"), py::arg("alpha_clip_enabled") = false, py::arg("alpha_clip_threshold") = 0.0f,
             "Bind authored UI material values consumed by the fixed UI shader")
        .def("command_bindings", &InxScreenUIRenderer::GetCommandBindings, py::arg("list"),
             py::return_value_policy::reference_internal,
             "Return command-aligned UI material contracts published for the current frame")
        .def("begin_frame", &InxScreenUIRenderer::BeginFrame, py::arg("width"), py::arg("height"),
             "Reset draw lists for a new frame")
        .def("begin_frame_cached", &InxScreenUIRenderer::BeginFrameCached, py::arg("width"), py::arg("height"),
             py::arg("content_revision"), "Reuse draw lists when the UI content revision is unchanged")
        .def("push_clip_rect", &InxScreenUIRenderer::PushClipRect, py::arg("list"), py::arg("min_x"), py::arg("min_y"),
             py::arg("max_x"), py::arg("max_y"), "Intersect subsequent Screen UI commands with a clip rectangle")
        .def("pop_clip_rect", &InxScreenUIRenderer::PopClipRect, py::arg("list"),
             "Restore the preceding Screen UI clip rectangle")
        .def("begin_world_element", &InxScreenUIRenderer::BeginWorldElement, py::arg("local_to_world"),
             py::arg("pivot_x"), py::arg("pivot_y"), py::arg("layer_mask") = 0xffffffffu,
             py::arg("always_on_top") = false, py::arg("billboard") = false, py::arg("constant_screen_size") = false,
             "Begin one independent world UI element with an explicit optional top policy")
        .def("end_world_element", &InxScreenUIRenderer::EndWorldElement, "Finish the current world UI element")
        .def("begin_world_object", &InxScreenUIRenderer::BeginWorldObject, py::arg("object"), py::arg("pivot_x"),
             py::arg("pivot_y"), py::arg("always_on_top") = false, py::arg("billboard") = false,
             py::arg("constant_screen_size") = false, py::arg("ignored_occluder_id") = uint64_t{0},
             "Bind local world UI geometry to a live scene pose without rebuilding it on motion")
        .def("begin_screen_object", &InxScreenUIRenderer::BeginScreenObject, py::arg("object"), py::arg("list"),
             py::arg("pivot_x"), py::arg("pivot_y"), py::arg("scale_x") = 1.0f, py::arg("scale_y") = 1.0f,
             "Bind retained screen UI geometry to a live scene pose")
        .def("end_screen_object", &InxScreenUIRenderer::EndScreenObject, "Finish a retained screen UI object")
        .def_property_readonly("_packet_glyphs_incomplete", &InxScreenUIRenderer::IsRecordingPacketIncomplete)
        .def("add_filled_rect", &InxScreenUIRenderer::AddFilledRect, py::arg("list"), py::arg("min_x"),
             py::arg("min_y"), py::arg("max_x"), py::arg("max_y"), py::arg("r") = 1.0f, py::arg("g") = 1.0f,
             py::arg("b") = 1.0f, py::arg("a") = 1.0f, py::arg("rounding") = 0.0f, py::arg("rotation") = 0.0f,
             py::arg("mirror_h") = false, py::arg("mirror_v") = false,
             "Add a filled rectangle to the specified draw list")
        .def("add_image", &InxScreenUIRenderer::AddImage, py::arg("list"), py::arg("texture_id"), py::arg("min_x"),
             py::arg("min_y"), py::arg("max_x"), py::arg("max_y"), py::arg("uv0_x") = 0.0f, py::arg("uv0_y") = 0.0f,
             py::arg("uv1_x") = 1.0f, py::arg("uv1_y") = 1.0f, py::arg("r") = 1.0f, py::arg("g") = 1.0f,
             py::arg("b") = 1.0f, py::arg("a") = 1.0f, py::arg("rotation") = 0.0f, py::arg("mirror_h") = false,
             py::arg("mirror_v") = false, py::arg("rounding") = 0.0f,
             "Add a textured image quad to the specified draw list with optional rotation, mirroring and rounding")
        .def("add_filled_image", &InxScreenUIRenderer::AddFilledImage, py::arg("list"), py::arg("texture_id"),
             py::arg("min_x"), py::arg("min_y"), py::arg("max_x"), py::arg("max_y"), py::arg("u0") = 0,
             py::arg("v0") = 0, py::arg("u1") = 1, py::arg("v1") = 1, py::arg("r") = 1, py::arg("g") = 1,
             py::arg("b") = 1, py::arg("a") = 1, py::arg("amount") = 1, py::arg("method") = 4, py::arg("origin") = 0,
             py::arg("clockwise") = true, py::arg("rotation") = 0, py::arg("mirror_h") = false,
             py::arg("mirror_v") = false)
        .def(
            "add_text",
            [](InxScreenUIRenderer &self, ScreenUIList list, float minX, float minY, float maxX, float maxY,
               const py::str &text, float r, float g, float b, float a, float alignX, float alignY, float fontSize,
               float wrapWidth, float rotation, bool mirrorH, bool mirrorV, const std::string &fontPath,
               float lineHeight, float letterSpacing, bool clip, const std::vector<std::string> &fallbackFonts) {
                self.AddText(list, minX, minY, maxX, maxY, bindings::TextForDisplay(text), r, g, b, a, alignX, alignY,
                             fontSize, wrapWidth, rotation, mirrorH, mirrorV, fontPath, lineHeight, letterSpacing, clip,
                             fallbackFonts);
            },
            py::arg("list"), py::arg("min_x"), py::arg("min_y"), py::arg("max_x"), py::arg("max_y"), py::arg("text"),
            py::arg("r") = 1.0f, py::arg("g") = 1.0f, py::arg("b") = 1.0f, py::arg("a") = 1.0f,
            py::arg("align_x") = 0.5f, py::arg("align_y") = 0.5f, py::arg("font_size") = 0.0f,
            py::arg("wrap_width") = 0.0f, py::arg("rotation") = 0.0f, py::arg("mirror_h") = false,
            py::arg("mirror_v") = false, py::arg("font_path") = std::string(), py::arg("line_height") = 1.0f,
            py::arg("letter_spacing") = 0.0f, py::arg("clip") = false,
            py::arg("fallback_font_paths") = std::vector<std::string>(),
            "Add text within a bounding box to the specified draw list with optional rotation and mirroring")
        .def("add_text_geometry", &InxScreenUIRenderer::AddTextGeometry, py::arg("list"), py::arg("min_x"),
             py::arg("min_y"), py::arg("max_x"), py::arg("max_y"), py::arg("geometry"), py::arg("r") = 1.0f,
             py::arg("g") = 1.0f, py::arg("b") = 1.0f, py::arg("a") = 1.0f, py::arg("align_x") = 0.0f,
             py::arg("align_y") = 0.0f, py::arg("scale") = 1.0f, py::arg("rotation") = 0.0f,
             py::arg("mirror_h") = false, py::arg("mirror_v") = false, py::arg("clip") = false,
             py::arg("opacity") = 1.0f)
        .def(
            "measure_text",
            [](const InxScreenUIRenderer &renderer, const py::str &text, float font_size, float wrap_width,
               const std::string &font_path, float line_height, float letter_spacing,
               const std::vector<std::string> &fallback_font_paths) -> py::tuple {
                auto [w, h] = renderer.MeasureText(bindings::TextForDisplay(text), font_size, wrap_width, font_path,
                                                   line_height, letter_spacing, fallback_font_paths);
                return py::make_tuple(py::float_(w), py::float_(h));
            },
            py::arg("text"), py::arg("font_size") = 0.0f, py::arg("wrap_width") = 0.0f,
            py::arg("font_path") = std::string(), py::arg("line_height") = 1.0f, py::arg("letter_spacing") = 0.0f,
            py::arg("fallback_font_paths") = std::vector<std::string>(),
            "Measure text size using the active UI font. Returns (width, height).")
        .def("has_commands", &InxScreenUIRenderer::HasCommands, py::arg("list"),
             "Check if the specified draw list has any draw commands")
        .def("last_submitted_draw_count", &InxScreenUIRenderer::GetLastSubmittedDrawCount, py::arg("list"),
             "Return the most recent submitted draw count for the specified list")
        .def("last_submitted_index_count", &InxScreenUIRenderer::GetLastSubmittedIndexCount, py::arg("list"),
             "Return the most recent submitted index count for the specified list")
        .def("set_enabled", &InxScreenUIRenderer::SetEnabled, py::arg("enabled"),
             "Enable or disable rendering (commands still accumulate)")
        .def("is_enabled", &InxScreenUIRenderer::IsEnabled, "Check if rendering is enabled");
}

void BindInfernuxEditorAndUIMethods(py::class_<Infernux> &cls)
{
    cls
        // ========================================================================
        // Editor Camera (property-based object access — preferred API)
        // ========================================================================
        .def_property_readonly("editor_camera", &Infernux::GetEditorCamera, py::return_value_policy::reference,
                               "Get the editor camera controller (EditorCamera object with property access)")
        // ========================================================================
        // Scene Camera Control API - for Scene View with Unity-style controls
        // ========================================================================
        .def("process_scene_view_input", &Infernux::ProcessSceneViewInput, py::arg("delta_time"),
             py::arg("right_mouse_down"), py::arg("middle_mouse_down"), py::arg("mouse_delta_x"),
             py::arg("mouse_delta_y"), py::arg("scroll_delta"), py::arg("key_w"), py::arg("key_a"), py::arg("key_s"),
             py::arg("key_d"), py::arg("key_q"), py::arg("key_e"), py::arg("key_shift"),
             "Process scene view input for editor camera control")
        // ========================================================================
        // Scene Picking API - for editor selection
        // ========================================================================
        .def("pick_scene_object_id", &Infernux::PickSceneObjectId, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Pick a scene object or gizmo arrow by screen-space coordinates and return its ID (0 if none)")
        .def("pick_scene_object_ids", &Infernux::PickSceneObjectIds, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Pick ordered scene object candidate IDs from screen coordinates")
        .def("pick_scene_objects_in_rect", &Infernux::PickSceneObjectsInRect, py::arg("x0"), py::arg("y0"),
             py::arg("x1"), py::arg("y1"), py::arg("viewport_width"), py::arg("viewport_height"),
             py::arg("world_ui_ids") = std::vector<uint64_t>{}, "Pick object centers in a Scene-view rectangle")
        .def("pick_scene_icon_object_ids", &Infernux::PickSceneIconObjectIds, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Pick projected component icon quads and return their owner IDs")
        .def(
            "request_scene_object_pick",
            [](Infernux &self, float x, float y, float viewportWidth, float viewportHeight) {
                auto *renderer = self.GetRenderer();
                return renderer ? renderer->RequestScenePick(x, y, viewportWidth, viewportHeight) : 0;
            },
            py::arg("screen_x"), py::arg("screen_y"), py::arg("viewport_width"), py::arg("viewport_height"),
            "Request an on-demand GPU object-ID pick. Returns an asynchronous request ID.")
        .def(
            "query_scene_object_pick",
            [](Infernux &self, uint64_t requestId) {
                auto *renderer = self.GetRenderer();
                const ScenePickSnapshot snapshot = renderer ? renderer->QueryScenePick(requestId)
                                                            : ScenePickSnapshot{requestId, ScenePickStatus::Unknown, 0,
                                                                                "Graphical renderer is unavailable"};
                const char *status = "unknown";
                switch (snapshot.status) {
                case ScenePickStatus::Pending:
                    status = "pending";
                    break;
                case ScenePickStatus::Completed:
                    status = "completed";
                    break;
                case ScenePickStatus::Failed:
                    status = "failed";
                    break;
                case ScenePickStatus::Cancelled:
                    status = "cancelled";
                    break;
                case ScenePickStatus::Unknown:
                    break;
                }
                py::dict result;
                result["request_id"] = snapshot.requestId;
                result["status"] = status;
                result["object_id"] = snapshot.objectId;
                result["error"] = snapshot.error;
                return result;
            },
            py::arg("request_id"), "Query an asynchronous GPU object-ID pick.")
        .def("pick_gizmo_axis", &Infernux::PickGizmoAxis, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Lightweight gizmo axis proximity test for hover highlighting (no scene raycast)")
        .def("set_editor_tool_highlight", &Infernux::SetEditorToolHighlight, py::arg("axis"),
             "Set the highlighted editor-tool handle. 0=None, 1..16=handle ID.")
        .def("set_editor_tool_mode", &Infernux::SetEditorToolMode, py::arg("mode"),
             "Set the active tool mode. 0=None, 1=Translate, 2=Rotate, 3=Scale, 4=Rect.")
        .def("get_editor_tool_mode", &Infernux::GetEditorToolMode,
             "Get the active tool mode. 0=None, 1=Translate, 2=Rotate, 3=Scale, 4=Rect.")
        .def(
            "get_editor_rect_frame",
            [](Infernux &self) -> py::object {
                auto *renderer = self.GetRenderer();
                auto *tools = renderer ? renderer->GetEditorTools() : nullptr;
                if (!tools)
                    return py::none();
                const auto &frame = tools->GetRectFrame();
                if (!frame.valid)
                    return py::none();
                py::dict result;
                result["center"] = py::make_tuple(frame.center.x, frame.center.y, frame.center.z);
                result["axis_u"] = py::make_tuple(frame.axisU.x, frame.axisU.y, frame.axisU.z);
                result["axis_v"] = py::make_tuple(frame.axisV.x, frame.axisV.y, frame.axisV.z);
                result["half_size"] = py::make_tuple(frame.halfU, frame.halfV);
                result["axis_indices"] = py::make_tuple(frame.axisUIndex, frame.axisVIndex);
                return result;
            },
            "Get the authoritative camera-facing Rect tool frame.")
        .def(
            "set_editor_rect_frame_override",
            [](Infernux &self, uint64_t objectId, const std::array<float, 3> &center, const std::array<float, 3> &axisU,
               const std::array<float, 3> &axisV, const std::array<float, 2> &halfSize,
               const std::array<int, 2> &axisIndices) {
                auto *renderer = self.GetRenderer();
                auto *tools = renderer ? renderer->GetEditorTools() : nullptr;
                if (!tools)
                    return;
                EditorTools::RectFrame frame;
                frame.center = {center[0], center[1], center[2]};
                frame.axisU = glm::normalize(glm::vec3(axisU[0], axisU[1], axisU[2]));
                frame.axisV = glm::normalize(glm::vec3(axisV[0], axisV[1], axisV[2]));
                frame.halfU = std::max(halfSize[0], 0.001f);
                frame.halfV = std::max(halfSize[1], 0.001f);
                frame.axisUIndex = axisIndices[0];
                frame.axisVIndex = axisIndices[1];
                frame.valid = true;
                tools->SetRectFrameOverride(objectId, frame);
            },
            py::arg("object_id"), py::arg("center"), py::arg("axis_u"), py::arg("axis_v"), py::arg("half_size"),
            py::arg("axis_indices") = std::array<int, 2>{0, 1},
            "Set a component-authored world-space Rect tool frame for one object.")
        .def(
            "clear_editor_rect_frame_override",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                auto *tools = renderer ? renderer->GetEditorTools() : nullptr;
                if (tools)
                    tools->ClearRectFrameOverride();
            },
            "Clear the component-authored Rect tool frame.")
        .def("set_editor_tool_local_mode", &Infernux::SetEditorToolLocalMode, py::arg("local"),
             "Enable/disable local coordinate mode for editor tools (gizmo aligns to object rotation)")
        .def("screen_to_world_ray", &Infernux::ScreenToWorldRay, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Build a world-space ray from screen coords. Returns (ox,oy,oz, dx,dy,dz).")
        // ========================================================================
        // Editor Gizmos API - for toggling visual aids in scene view
        // ========================================================================
        .def(
            "set_show_grid",
            [](Infernux &self, bool show) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetShowGrid(show);
            },
            py::arg("show"), "Set visibility of ground grid")
        .def(
            "is_show_grid",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsShowGrid();
            },
            "Get visibility of ground grid")
        .def("set_selection_outline", &Infernux::SetSelectionOutline, py::arg("object_id"),
             "Set selection outline for a game object (Unity-style orange wireframe). Pass 0 to clear.")
        .def("set_selection_outlines", &Infernux::SetSelectionOutlines, py::arg("object_ids"),
             "Set combined selection outline for multiple game objects.")
        .def("get_selected_object_id", &Infernux::GetSelectedObjectId,
             "Get the currently selected object ID (0 if none).")
        .def("clear_selection_outline", &Infernux::ClearSelectionOutline, "Clear selection outline")
        // ========================================================================
        // Component Gizmos API — upload per-component gizmo geometry from Python
        // ========================================================================
        .def(
            "upload_component_gizmos",
            [](Infernux &self, py::buffer vertices, int64_t vertexCount, py::buffer indices, py::buffer descriptors,
               int64_t descriptorCount) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    return;
                GizmosDrawCallBuffer *buf = renderer->GetGizmosDrawCallBuffer();
                if (!buf)
                    return;

                // vertices: flat float buffer, stride 6 (pos3 + color3) per vertex
                constexpr int64_t kVertStride = 6;
                py::buffer_info vInfo = vertices.request();
                const float *vPtr = static_cast<const float *>(vInfo.ptr);

                std::vector<Vertex> verts;
                verts.reserve(static_cast<size_t>(vertexCount));
                for (int64_t i = 0; i < vertexCount; ++i) {
                    const float *b = vPtr + i * kVertStride;
                    Vertex v;
                    v.pos = glm::vec3(b[0], b[1], b[2]);
                    v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                    v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                    v.color = glm::vec3(b[3], b[4], b[5]);
                    v.texCoord = glm::vec2(0.0f);
                    verts.push_back(v);
                }

                // indices: flat uint32 buffer
                py::buffer_info iInfo = indices.request();
                const uint32_t *iPtr = static_cast<const uint32_t *>(iInfo.ptr);
                std::vector<uint32_t> idx(iPtr, iPtr + iInfo.size);

                // descriptors: flat float buffer, stride 18 (indexStart + indexCount + mat4x4)
                constexpr int64_t kDescStride = 18;
                py::buffer_info dInfo = descriptors.request();
                const float *dPtr = static_cast<const float *>(dInfo.ptr);

                std::vector<GizmosDrawCallBuffer::DrawDescriptor> descs;
                descs.reserve(static_cast<size_t>(descriptorCount));
                for (int64_t i = 0; i < descriptorCount; ++i) {
                    const float *b = dPtr + i * kDescStride;
                    GizmosDrawCallBuffer::DrawDescriptor d;
                    d.indexStart = static_cast<uint32_t>(b[0]);
                    d.indexCount = static_cast<uint32_t>(b[1]);
                    for (int j = 0; j < 16; ++j) {
                        d.worldMatrix[j] = b[2 + j];
                    }
                    descs.push_back(d);
                }

                buf->SetData(std::move(verts), std::move(idx), std::move(descs));
            },
            py::arg("vertices"), py::arg("vertex_count"), py::arg("indices"), py::arg("descriptors"),
            py::arg("descriptor_count"),
            "Upload per-component gizmo geometry via buffer protocol (no numpy). "
            "vertices: flat float32 (N*6), indices: flat uint32, descriptors: flat float32 (D*18)")
        .def(
            "clear_component_gizmos",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    return;
                GizmosDrawCallBuffer *buf = renderer->GetGizmosDrawCallBuffer();
                if (buf)
                    buf->Clear();
            },
            "Clear all component gizmo geometry")
        .def(
            "clear_component_cpu_gizmos",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                GizmosDrawCallBuffer *buf = renderer ? renderer->GetGizmosDrawCallBuffer() : nullptr;
                if (buf)
                    buf->ClearCpuData();
            },
            "Clear CPU immediate-mode component gizmos while retaining resident draws")
        .def(
            "upload_component_resident_gizmos",
            [](Infernux &self, const py::sequence &encoded) {
                auto *renderer = self.GetRenderer();
                GizmosDrawCallBuffer *buf = renderer ? renderer->GetGizmosDrawCallBuffer() : nullptr;
                if (!buf)
                    return;
                std::vector<GizmosDrawCallBuffer::ResidentDrawDescriptor> descriptors;
                descriptors.reserve(encoded.size());
                for (const py::handle itemHandle : encoded) {
                    const py::tuple item = py::cast<py::tuple>(itemHandle);
                    if (item.size() != 5)
                        throw std::invalid_argument("Resident Gizmo descriptor must contain five fields");
                    GizmosDrawCallBuffer::ResidentDrawDescriptor descriptor;
                    descriptor.identity = py::cast<uint64_t>(item[0]);
                    descriptor.vertexBuffer = py::cast<std::shared_ptr<rhi::ComputeBuffer>>(item[1]);
                    descriptor.vertexCount = py::cast<uint32_t>(item[2]);
                    if (!buf->HasResidentTopology(descriptor.identity, descriptor.vertexCount)) {
                        const py::buffer indices = py::cast<py::buffer>(item[3]);
                        const py::buffer_info indexInfo = indices.request();
                        if (indexInfo.itemsize != static_cast<py::ssize_t>(sizeof(uint32_t)) || indexInfo.ndim != 1 ||
                            indexInfo.strides[0] != static_cast<py::ssize_t>(sizeof(uint32_t)))
                            throw std::invalid_argument("Resident Gizmo indices must be contiguous uint32");
                        const auto *indexData = static_cast<const uint32_t *>(indexInfo.ptr);
                        descriptor.indices.assign(indexData, indexData + indexInfo.size);
                    }
                    const py::sequence matrix = py::cast<py::sequence>(item[4]);
                    if (matrix.size() != 16)
                        throw std::invalid_argument("Resident Gizmo matrix must contain 16 floats");
                    for (size_t i = 0; i < 16; ++i)
                        descriptor.worldMatrix[i] = py::cast<float>(matrix[i]);
                    descriptors.push_back(std::move(descriptor));
                }
                buf->SetResidentData(std::move(descriptors));
            },
            py::arg("descriptors"), "Publish GPU-resident component Gizmo line draws for the current frame")
        .def(
            "upload_component_gizmo_icons",
            [](Infernux &self, py::buffer positions, py::buffer objectIds, py::buffer iconKinds, int64_t iconCount) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    return;
                GizmosDrawCallBuffer *buf = renderer->GetGizmosDrawCallBuffer();
                if (!buf || iconCount <= 0)
                    return;

                // positions: flat float buffer, stride 6 (pos3 + color3) per icon
                constexpr int64_t kPosStride = 6;
                py::buffer_info posInfo = positions.request();
                const float *posPtr = static_cast<const float *>(posInfo.ptr);

                // objectIds: flat uint32 buffer, stride 2 (lo + hi) per icon
                py::buffer_info idInfo = objectIds.request();
                const uint32_t *idPtr = static_cast<const uint32_t *>(idInfo.ptr);

                py::buffer_info kindInfo = iconKinds.request();
                const uint32_t *kindPtr = static_cast<const uint32_t *>(kindInfo.ptr);

                std::vector<GizmosDrawCallBuffer::IconEntry> entries;
                entries.reserve(static_cast<size_t>(iconCount));
                for (int64_t i = 0; i < iconCount; ++i) {
                    const float *p = posPtr + i * kPosStride;
                    const uint32_t *id = idPtr + i * 2;

                    GizmosDrawCallBuffer::IconEntry entry;
                    entry.position = glm::vec3(p[0], p[1], p[2]);
                    entry.color = glm::vec3(p[3], p[4], p[5]);
                    entry.objectId = (static_cast<uint64_t>(id[1]) << 32) | static_cast<uint64_t>(id[0]);
                    entry.iconKind = kindPtr[i];
                    entries.push_back(entry);
                }

                buf->SetIconData(std::move(entries));
            },
            py::arg("positions"), py::arg("object_ids"), py::arg("icon_kinds"), py::arg("icon_count"),
            "Upload component gizmo icon entries via buffer protocol (no numpy). "
            "positions: flat float32 (N*6: x,y,z,r,g,b), object_ids: flat uint32 (N*2: lo,hi), "
            "icon_kinds: flat uint32 (N)")
        .def(
            "clear_component_gizmo_icons",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    return;
                GizmosDrawCallBuffer *buf = renderer->GetGizmosDrawCallBuffer();
                if (buf)
                    buf->ClearIcons();
            },
            "Clear all component gizmo icon data");
}

void BindInfernuxGizmoGeometryHelpers(py::module_ &m)
{
    // ====================================================================
    // Gizmo geometry generation helpers (pure math, no engine state needed)
    // Returns pre-packed flat float arrays ready for Python Gizmos system.
    // ====================================================================

    m.def(
        "generate_wire_sphere",
        [](float cx, float cy, float cz, float radius, int segments, float cr, float cg, float cb) -> py::tuple {
            // Generate 3 axis-aligned circles: YZ, XZ, XY
            const int totalVerts = segments * 3;
            const int totalIndices = segments * 3 * 2; // 2 indices per line segment

            // Pre-compute trig table
            std::vector<float> cosTab(segments), sinTab(segments);
            const float twoPi = 2.0f * 3.14159265358979323846f;
            for (int i = 0; i < segments; ++i) {
                float angle = twoPi * static_cast<float>(i) / static_cast<float>(segments);
                cosTab[i] = std::cos(angle);
                sinTab[i] = std::sin(angle);
            }

            // Flat vertex buffer: x,y,z,r,g,b per vertex
            std::vector<float> verts(totalVerts * 6);
            std::vector<int32_t> indices(totalIndices);

            int vi = 0; // vertex float index
            int ii = 0; // index index
            for (int axis = 0; axis < 3; ++axis) {
                int base = axis * segments;
                for (int i = 0; i < segments; ++i) {
                    float ca = cosTab[i] * radius;
                    float sa = sinTab[i] * radius;
                    float px, py, pz;
                    if (axis == 0) {
                        px = cx;
                        py = cy + ca;
                        pz = cz + sa;
                    } else if (axis == 1) {
                        px = cx + ca;
                        py = cy;
                        pz = cz + sa;
                    } else {
                        px = cx + ca;
                        py = cy + sa;
                        pz = cz;
                    }
                    verts[vi++] = px;
                    verts[vi++] = py;
                    verts[vi++] = pz;
                    verts[vi++] = cr;
                    verts[vi++] = cg;
                    verts[vi++] = cb;

                    indices[ii++] = base + i;
                    indices[ii++] = base + (i + 1) % segments;
                }
            }

            auto vertArr = py::array_t<float>(verts.size(), verts.data());
            auto idxArr = py::array_t<int32_t>(indices.size(), indices.data());
            return py::make_tuple(vertArr, totalVerts, idxArr);
        },
        py::arg("cx"), py::arg("cy"), py::arg("cz"), py::arg("radius"), py::arg("segments"), py::arg("cr"),
        py::arg("cg"), py::arg("cb"),
        "Generate wire sphere vertices and indices. Returns (vert_flat, vert_count, idx_flat).");

    m.def(
        "generate_wire_arc",
        [](float cx, float cy, float cz, float nx, float ny, float nz, float radius, float startDeg, float arcDeg,
           int segments, float cr, float cg, float cb) -> py::tuple {
            // Normalize normal
            float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len < 1e-8f)
                return py::make_tuple(py::array_t<float>(0), 0, py::array_t<int32_t>(0));
            nx /= len;
            ny /= len;
            nz /= len;

            // Build basis from normal
            float ax, ay, az;
            if (std::fabs(ny) < 0.99f) {
                ax = 0;
                ay = 1;
                az = 0;
            } else {
                ax = 1;
                ay = 0;
                az = 0;
            }

            // u = normalize(cross(normal, arbitrary))
            float ux = ny * az - nz * ay;
            float uy = nz * ax - nx * az;
            float uz = nx * ay - ny * ax;
            float ul = std::sqrt(ux * ux + uy * uy + uz * uz);
            ux /= ul;
            uy /= ul;
            uz /= ul;

            // v = cross(normal, u)
            float vx = ny * uz - nz * uy;
            float vy = nz * ux - nx * uz;
            float vz = nx * uy - ny * ux;

            int numPts = segments + 1;
            std::vector<float> verts(numPts * 6);
            std::vector<int32_t> indices(segments * 2);

            float startRad = startDeg * 3.14159265358979323846f / 180.0f;
            float arcRad = arcDeg * 3.14159265358979323846f / 180.0f;

            int vi = 0, ii = 0;
            for (int i = 0; i <= segments; ++i) {
                float angle = startRad + arcRad * static_cast<float>(i) / static_cast<float>(segments);
                float ca = std::cos(angle), sa = std::sin(angle);
                verts[vi++] = cx + radius * (ca * ux + sa * vx);
                verts[vi++] = cy + radius * (ca * uy + sa * vy);
                verts[vi++] = cz + radius * (ca * uz + sa * vz);
                verts[vi++] = cr;
                verts[vi++] = cg;
                verts[vi++] = cb;
                if (i > 0) {
                    indices[ii++] = i - 1;
                    indices[ii++] = i;
                }
            }

            auto vertArr = py::array_t<float>(verts.size(), verts.data());
            auto idxArr = py::array_t<int32_t>(indices.size(), indices.data());
            return py::make_tuple(vertArr, numPts, idxArr);
        },
        py::arg("cx"), py::arg("cy"), py::arg("cz"), py::arg("nx"), py::arg("ny"), py::arg("nz"), py::arg("radius"),
        py::arg("start_deg"), py::arg("arc_deg"), py::arg("segments"), py::arg("cr"), py::arg("cg"), py::arg("cb"),
        "Generate wire arc vertices and indices. Returns (vert_flat, vert_count, idx_flat).");
}

} // namespace infernux::infernux_binding
