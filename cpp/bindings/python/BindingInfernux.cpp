/**
 * @file BindingInfernux.cpp
 * @brief Core Infernux runtime, renderer, residency, telemetry, and preview Python bindings.
 *
 * GPU particle bindings -> BindingInfernuxParticles.cpp
 * Editor camera, Screen UI & gizmo bindings -> BindingInfernuxGizmosAndUI.cpp
 */

#include "BindingInfernuxInternal.h"
#include "BindingRegistration.h"
#include "DisplayText.h"
#include "Infernux.h"
#include "MatrixPyBridge.h"
#include "PythonCallback.h"
#include "ShaderDiagnosticPyBridge.h"
#include "function/renderer/GameScreenOutput.h"
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/scene/PythonNativeLifetime.h>
// Explicit includes for types now only forward-declared in InxRenderer.h
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <core/config/EngineConfig.h>
#include <core/log/InxLog.h>
#include <cstring>
#include <function/renderer/EditorTools.h>
#include <function/renderer/GizmosDrawCallBuffer.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/renderer/ScriptableRenderContext.h>
#include <function/renderer/gui/InxGUIContext.h>
#include <function/renderer/gui/InxGUIRenderable.h>
#include <function/renderer/gui/InxResourcePreviewer.h>
#include <function/renderer/gui/InxScreenUIRenderer.h>
#include <function/renderer/gui/InxTextGeometry.h>
#include <function/renderer/particle/ParticleGpuSystemManager.h>
#include <function/renderer/particle/ParticleSceneSources.h>
#include <function/renderer/vk/VkResourceManager.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/scene/EditorCameraController.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <glm/glm.hpp>
#include <platform/window/NativeFileDialog.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string_view>
#include <tuple>

using namespace infernux;
namespace py = pybind11;

using infernux::infernux_binding::RequireRenderer;

namespace
{
// A shared_ptr from pybind11 keeps the C++ trampoline alive, but not its
// Python subclass or overrides. Attach that Python owner to the registration's
// shared ownership, including native snapshots taken during rendering. Unlike
// engine-wide keep_alive, replacement/unregistration releases it immediately.
template <typename T> std::shared_ptr<T> RetainPythonRenderable(py::object owner)
{
    auto native = owner.cast<std::shared_ptr<T>>();
    if (!native)
        return native;
    struct RegistrationOwner
    {
        std::shared_ptr<T> native;
        py::object python;

        RegistrationOwner(std::shared_ptr<T> value, py::object object)
            : native(std::move(value)), python(std::move(object))
        {
        }

        ~RegistrationOwner()
        {
            // Engine cleanup and the last render snapshot can retire outside
            // Python. Destroy both holders while the GIL is still acquired.
            py::gil_scoped_acquire acquire;
            native.reset();
            python = py::object();
        }
    };
    auto *pointer = native.get();
    return std::shared_ptr<T>(std::make_shared<RegistrationOwner>(std::move(native), std::move(owner)), pointer);
}

// MSVC's std::filesystem and a few third-party Windows APIs still format
// exception text through the active code page.  pybind11 expects UTF-8 when
// it translates a C++ exception to Python; passing that narrow ``what()``
// string through unchanged turns a useful startup error into a secondary
// UnicodeDecodeError.  Normalize the message at the boundary so the Player
// reports the real startup failure even when the project lives under a
// non-ASCII Windows profile.
std::string ExceptionMessageUtf8(const char *raw)
{
    if (!raw || !*raw)
        return "native renderer initialization failed";
#ifdef INX_PLATFORM_WINDOWS
    const int rawLength = static_cast<int>(std::strlen(raw));
    int wideLength = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, raw, rawLength, nullptr, 0);
    UINT codePage = CP_UTF8;
    if (wideLength <= 0) {
        codePage = CP_ACP;
        wideLength = MultiByteToWideChar(codePage, 0, raw, rawLength, nullptr, 0);
    }
    if (wideLength > 0) {
        std::wstring wide(static_cast<size_t>(wideLength), L'\0');
        MultiByteToWideChar(codePage, 0, raw, rawLength, wide.data(), wideLength);
        const int utf8Length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, nullptr, 0, nullptr, nullptr);
        if (utf8Length > 0) {
            std::string result(static_cast<size_t>(utf8Length), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, result.data(), utf8Length, nullptr, nullptr);
            return result;
        }
    }
#endif
    return std::string(raw);
}

void LogPythonFrameCallbackError(const char *callbackName, const py::error_already_set &error)
{
    // error_already_set has cleared the Python error indicator.
    // Restoring it here would leave PyErr set for later callbacks.
    INXLOG_ERROR("[PythonFrameCallback] {} failed: {}", callbackName, error.what());
}

} // namespace

void infernux::RegisterInfernuxBindings(py::module_ &m)
{
    m.doc() = "Python bindings for Infernux";

    infernux_binding::BindInfernuxParticleTypes(m);
    infernux_binding::BindInfernuxEditorAndUITypes(m);

    py::enum_<LogLevel>(m, "LogLevel")
        .value("Debug", LogLevel::LOG_DEBUG)
        .value("Info", LogLevel::LOG_INFO)
        .value("Warn", LogLevel::LOG_WARN)
        .value("Error", LogLevel::LOG_ERROR)
        .value("Fatal", LogLevel::LOG_FATAL)
        .export_values();

    py::class_<AssetRuntimeRecord>(m, "AssetRuntimeRecord")
        .def_readonly("guid", &AssetRuntimeRecord::guid)
        .def_readonly("resource_type", &AssetRuntimeRecord::type)
        .def_readonly("runtime_type_name", &AssetRuntimeRecord::runtimeTypeName)
        .def_readonly("runtime_version", &AssetRuntimeRecord::runtimeVersion)
        .def_readonly("cpu_resident", &AssetRuntimeRecord::cpuResident)
        .def_readonly("cpu_bytes", &AssetRuntimeRecord::cpuBytes)
        .def_readonly("explicit_cpu_pin_count", &AssetRuntimeRecord::explicitCpuPinCount)
        .def_readonly("external_cpu_reference_count", &AssetRuntimeRecord::externalCpuReferenceCount)
        .def_readonly("cpu_evictable", &AssetRuntimeRecord::cpuEvictable)
        .def_readonly("gpu_resident_bytes", &AssetRuntimeRecord::gpuResidentBytes)
        .def_readonly("gpu_pending_bytes", &AssetRuntimeRecord::gpuPendingBytes)
        .def_readonly("stale_gpu_bytes", &AssetRuntimeRecord::staleGpuBytes)
        .def_readonly("gpu_allocation_count", &AssetRuntimeRecord::gpuAllocationCount)
        .def_readonly("stale_gpu_allocation_count", &AssetRuntimeRecord::staleGpuAllocationCount)
        .def_readonly("gpu_pinned", &AssetRuntimeRecord::gpuPinned)
        .def_readonly("gpu_version_synchronized", &AssetRuntimeRecord::gpuVersionSynchronized);

    py::enum_<RuntimeMode>(m, "RuntimeMode")
        .value("Graphical", RuntimeMode::Graphical)
        .value("Headless", RuntimeMode::Headless)
        .export_values();

    py::enum_<rhi::TextureReadbackStatus>(m, "ImageReadbackStatus")
        .value("Pending", rhi::TextureReadbackStatus::Pending)
        .value("Completed", rhi::TextureReadbackStatus::Completed)
        .value("Failed", rhi::TextureReadbackStatus::Failed)
        .value("Cancelled", rhi::TextureReadbackStatus::Cancelled);

    py::class_<rhi::TextureReadbackTicket, std::shared_ptr<rhi::TextureReadbackTicket>>(m, "ImageReadbackTicket")
        .def_property_readonly("status", &rhi::TextureReadbackTicket::GetStatus)
        .def_property_readonly("done", &rhi::TextureReadbackTicket::IsDone)
        .def_property_readonly("width", &rhi::TextureReadbackTicket::GetWidth)
        .def_property_readonly("height", &rhi::TextureReadbackTicket::GetHeight)
        .def_property_readonly("channel_count", &rhi::TextureReadbackTicket::GetChannelCount)
        .def_property_readonly("element_type", &rhi::TextureReadbackTicket::GetElementType)
        .def_property_readonly("byte_size", &rhi::TextureReadbackTicket::GetByteSize)
        .def_property_readonly("error", &rhi::TextureReadbackTicket::GetError)
        .def("cancel", &rhi::TextureReadbackTicket::Cancel)
        .def("result_bytes",
             [](const rhi::TextureReadbackTicket &ticket) {
                 const auto &data = ticket.GetData();
                 return py::bytes(reinterpret_cast<const char *>(data.data()), data.size());
             })
        .def("result_numpy", [](const std::shared_ptr<rhi::TextureReadbackTicket> &ticket) {
            const auto &data = ticket->GetData();
            const py::ssize_t channels = static_cast<py::ssize_t>(ticket->GetChannelCount());
            const py::ssize_t width = static_cast<py::ssize_t>(ticket->GetWidth());
            const py::ssize_t height = static_cast<py::ssize_t>(ticket->GetHeight());
            const py::ssize_t elementBytes =
                static_cast<py::ssize_t>(ticket->GetByteSize()) / (height * width * channels);
            const std::vector<py::ssize_t> shape{height, width, channels};
            const std::vector<py::ssize_t> strides{width * channels * elementBytes, channels * elementBytes,
                                                   elementBytes};
            py::array result(py::dtype(ticket->GetElementType()), shape, strides, data.data(), py::cast(ticket));
            result.attr("setflags")(false);
            return result;
        });

    py::class_<LinkedShaderProgramLoadTicket, std::shared_ptr<LinkedShaderProgramLoadTicket>>(
        m, "LinkedShaderProgramLoadTicket")
        .def_property_readonly("complete", &LinkedShaderProgramLoadTicket::IsComplete)
        .def_property_readonly("committed", &LinkedShaderProgramLoadTicket::IsCommitted)
        .def_property_readonly("superseded", &LinkedShaderProgramLoadTicket::IsSuperseded)
        .def_property_readonly("produced_on_worker", &LinkedShaderProgramLoadTicket::WasProducedOnWorker)
        .def("cancel", &LinkedShaderProgramLoadTicket::Cancel);
    py::class_<ShaderAuthorReloadTicket, std::shared_ptr<ShaderAuthorReloadTicket>>(m, "_ShaderAuthorReloadTicket")
        .def_property_readonly("superseded", &ShaderAuthorReloadTicket::IsSuperseded)
        .def("cancel", &ShaderAuthorReloadTicket::Cancel);

    // No Python constructor or raw pointer access. The returned lease retains
    // its engine wrapper; explicit Cleanup also checks outstanding leases.
    RegisterComputeBindings(m);

    py::class_<GameScreenSample, std::shared_ptr<GameScreenSample>>(m, "_GameScreenSample")
        .def_readonly("world_id", &GameScreenSample::worldId)
        .def_readonly("output_id", &GameScreenSample::outputId)
        .def_readonly("sequence", &GameScreenSample::sequence)
        .def_readonly("generation", &GameScreenSample::generation)
        .def_readonly("world_frame", &GameScreenSample::completedWorldFrame)
        .def_readonly("paused_author_presentation", &GameScreenSample::pausedAuthorPresentation)
        .def_readonly("presentation_revision", &GameScreenSample::presentationRevision)
        .def_readonly("base_completed_world_frame", &GameScreenSample::baseCompletedWorldFrame)
        .def_readonly("simulation_epoch", &GameScreenSample::simulationEpoch)
        .def_property_readonly("active_scene_id",
                               [](const GameScreenSample &sample) { return sample.source->ActiveSceneId(); })
        .def_property_readonly("active_scene_revision",
                               [](const GameScreenSample &sample) { return sample.source->ActiveSceneRevision(); })
        .def_property_readonly("has_screen_view",
                               [](const GameScreenSample &sample) {
                                   const auto &publication = sample.admission->publication;
                                   return publication && publication->HasScreenViews();
                               })
        .def_property_readonly("fullscreen_shader_guids",
                               [](const GameScreenSample &sample) {
                                   std::vector<std::string> guids;
                                   for (const auto &camera : sample.cameraShaderGuids)
                                       guids.insert(guids.end(), camera->begin(), camera->end());
                                   std::sort(guids.begin(), guids.end());
                                   guids.erase(std::unique(guids.begin(), guids.end()), guids.end());
                                   return guids;
                               })
        .def_readonly("display_encoded", &GameScreenSample::displayEncoded)
        .def_property_readonly("width", [](const GameScreenSample &s) { return s.image->width; })
        .def_property_readonly("height", [](const GameScreenSample &s) { return s.image->height; });
    auto infernuxClass = py::class_<Infernux>(m, "Infernux");
    infernuxClass
        .def(py::init<std::string, RuntimeMode>(), py::arg("dll_path"), py::arg("mode") = RuntimeMode::Graphical)
        .def(
            "init_renderer",
            [](Infernux &engine, int width, int height, const std::string &projectPath,
               const std::string &builtinResourcePath, std::function<void()> prepareSettings) {
                try {
                    py::gil_scoped_release release;
                    engine.InitRenderer(width, height, projectPath, builtinResourcePath, std::move(prepareSettings));
                } catch (const py::error_already_set &) {
                    throw;
                } catch (const std::exception &error) {
                    const std::string message = ExceptionMessageUtf8(error.what());
                    PyErr_SetString(PyExc_RuntimeError, message.c_str());
                    throw py::error_already_set();
                }
            },
            py::arg("width"), py::arg("height"), py::arg("project_path"),
            py::arg("builtin_resource_path") = std::string(), py::arg("prepare_settings") = py::none())
        .def_property_readonly("startup_phase_timings_ms", &Infernux::GetStartupPhaseTimingsMs,
                               py::return_value_policy::reference_internal,
                               "Wall-clock timings for the most recent native graphical startup")
        .def("init_headless", &Infernux::InitHeadless, py::arg("project_path"),
             py::arg("builtin_resource_path") = std::string(), py::arg("prepare_settings") = py::none(),
             py::arg("gpu") = false, py::call_guard<py::gil_scoped_release>(),
             "Initialize scene, physics, assets and workers without a window; explicitly enable GPU compute at startup")
        .def("tick", &Infernux::Tick, py::arg("delta_time"),
             "Advance one deterministic frame: simulation-only in headless mode, a fully simulated and "
             "rendered frame in graphical mode (unavailable while run() drives the loop)")
        .def_property_readonly("exit_requested", &Infernux::IsExitRequested, "Whether shutdown has been requested")
        .def_property_readonly("runtime_mode", &Infernux::GetRuntimeMode)
        .def_property_readonly("has_gpu_compute", &Infernux::HasGpuCompute)
        .def("_acquire_compute_host", &Infernux::AcquireComputeHost, py::keep_alive<0, 1>())
        .def("_create_render_texture", &Infernux::CreateRenderTexture, py::arg("description"))
        .def("_load_render_texture", &Infernux::LoadRenderTexture, py::arg("guid"))
        .def(
            "_camera_output_texture",
            [](Infernux &engine, Camera &camera) { return RequireRenderer(engine).GetCameraOutputTexture(camera); },
            py::arg("camera"))
        .def(
            "_request_camera_render",
            [](Infernux &engine, Camera &camera) { RequireRenderer(engine).RequestCameraRender(camera); },
            py::arg("camera"))
        .def(
            "_prepare_material_texture_assets",
            [](Infernux &engine, const std::shared_ptr<InxMaterial> &material) {
                engine.GetRenderer()->PrepareMaterialTextureAssets(material);
            },
            py::arg("material"))
        .def(
            "_request_game_screen",
            [](Infernux &engine, const std::string &consumer, uint64_t world, uint32_t width, uint32_t height,
               bool nearest, bool required, bool hidden) {
                GameScreenOutputConfig config;
                config.width = width;
                config.height = height;
                config.filter = nearest ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
                const auto kind = required ? GameScreenConsumerKind::Required
                                           : (hidden ? GameScreenConsumerKind::HiddenPresentation
                                                     : GameScreenConsumerKind::Presentation);
                RequireRenderer(engine).RequestGameScreenOutput(consumer, world, config, kind);
            },
            py::arg("consumer"), py::arg("world"), py::arg("width"), py::arg("height"), py::arg("nearest") = false,
            py::arg("required") = false, py::arg("hidden") = false)
        .def("_release_game_screen",
             [](Infernux &engine, const std::string &consumer) {
                 RequireRenderer(engine).ReleaseGameScreenOutput(consumer);
             })
        .def("_acquire_game_screen",
             [](Infernux &engine, uint64_t world) {
                 return std::const_pointer_cast<GameScreenSample>(
                     RequireRenderer(engine).AcquireGameScreenOutput(world));
             })
        .def("_game_screen_image",
             [](Infernux &engine, const std::shared_ptr<GameScreenSample> &sample) {
                 return RequireRenderer(engine).GetGameScreenTextureId(sample);
             })
        .def("_game_screen_live_image",
             [](Infernux &engine, uint64_t world) { return RequireRenderer(engine).GetGameScreenLiveTextureId(world); })
        .def(
            "_game_screen_statistics",
            [](Infernux &engine, uint64_t world) -> py::object {
                auto &renderer = RequireRenderer(engine);
                renderer.SetGameStatisticsWorld(world);
                if (!world)
                    return py::none();
                const auto sample = renderer.AcquireGameScreenOutput(world);
                if (!sample)
                    return py::none();
                py::dict result;
                result["generation"] = sample->generation;
                result["sequence"] = sample->sequence;
                result["simulation_epoch"] = sample->simulationEpoch;
                if (const auto &publication = sample->admission->publication) {
                    if (publication->logicMilliseconds)
                        result["logic_ms"] = *publication->logicMilliseconds;
                    if (publication->gameFrameInterval) {
                        const auto &interval = *publication->gameFrameInterval;
                        result["frame_interval_ms"] = (interval.workSeconds + interval.pacingSeconds) * 1000.0;
                        result["frame_work_ms"] = interval.workSeconds * 1000.0;
                        if (interval.verticalSync && renderer.GetVSyncCount() > 0) {
                            result["vsync_wait_ms"] = interval.pacingSeconds * 1000.0;
                            result["vsync_wait_total_ms"] = interval.vsyncWaitTotalSeconds * 1000.0;
                        }
                    }
                }
                result["width"] = sample->admission->config.width;
                result["height"] = sample->admission->config.height;
                result["samples"] = static_cast<uint32_t>(sample->admission->samples);
                const auto counters = renderer.GetGameScreenStatistics(world);
                if (const auto &stats = counters.totals; stats && counters.generation == sample->generation) {
                    result["counter_sequence"] = counters.sequence;
                    result["draw_calls"] = stats->drawCalls;
                    result["indirect_draws"] = stats->indirectDrawCalls;
                    result["pipeline_binds"] = stats->graphicsPipelineBinds;
                    result["shadow_draws"] = stats->shadowDrawCalls;
                    result["cpu_record_ms"] = stats->commandRecordingMs;
                    result["cpu_mesh_candidates"] = stats->cpuMeshCandidates;
                    result["cpu_mesh_visible"] = stats->cpuMeshVisible;
                    if (stats->meshCountsComplete) {
                        result["saved_draws"] = stats->savedMeshDrawCalls;
                        result["mesh_triangles"] = stats->meshTriangles;
                        result["shadow_mesh_triangles"] = stats->shadowMeshTriangles;
                        result["mesh_indices"] = stats->meshIndices;
                        result["gpu_mesh_candidates"] = stats->gpuMeshCandidates;
                        result["gpu_mesh_culled"] = stats->gpuMeshCandidates - stats->gpuMeshVisible;
                    }
                    result["scene_mesh_upload_bytes"] = stats->sceneMeshUploadBytes;
                    result["graph_buffer_copy_bytes"] = stats->graphBufferCopyBytes;
                    result["graphics_passes"] = stats->graphicsPasses;
                    result["compute_passes"] = stats->computePasses;
                    result["cameras"] = stats->cameras;
                }
                return result;
            },
            py::arg("world"))
        .def("_game_screen_status",
             [](Infernux &engine, uint64_t world) {
                 const auto status = RequireRenderer(engine).GetGameScreenOutputStatus(world);
                 py::dict value;
                 value["world_id"] = world;
                 value["width"] = status.requested.width;
                 value["height"] = status.requested.height;
                 value["generation"] = status.generation;
                 value["gui_recorded_sequence"] = status.guiRecordedSequence;
                 value["gui_recording_count"] = status.guiRecordingCount;
                 value["presented_sequence"] = status.presentedSequence;
                 value["presented_count"] = status.presentedCount;
                 value["presented_ns"] = status.presentedNs;
                 value["pending"] = status.pendingSamples;
                 value["accepted_sequence"] = status.accepted ? status.accepted->sequence : 0;
                 value["accepted_ns"] = status.accepted ? status.accepted->acceptedNs : 0;
                 value["accepted_epoch"] = status.accepted ? status.accepted->retirementEpoch : 0;
                 value["completed_sequence"] = status.completed ? status.completed->sequence : 0;
                 if (status.retainedPresentation)
                     value["retained_presentation"] = std::const_pointer_cast<GameScreenSample>(status.retainedPresentation);
                 value["allocated_slots"] = status.allocatedSlots;
                 value["slot_stalls"] = status.slotStalls;
                 value["consumers"] = status.consumers;
                 value["no_camera"] = status.sourcePublished && !status.hasScreenCamera;
                 value["withheld"] = status.workWithheld;
                 value["error"] = status.error;
                 value["wait_reason"] = status.publicationWaitReason;
                 return value;
             })
        .def(
            "_get_render_texture_ui_texture_id",
            [](Infernux &engine, const std::shared_ptr<rhi::RenderTexture> &texture) {
                return engine.GetRenderer()->GetRenderTextureUITextureId(texture);
            },
            py::arg("texture"))
        .def(
            "_get_render_texture_preview",
            [](Infernux &engine, const std::string &guid) {
                return RequireRenderer(engine).GetImportedRenderTexturePreview(guid);
            },
            py::arg("guid"))
        .def(
            "_get_imported_texture_ui_texture_id",
            [](Infernux &engine, const std::string &name, const std::string &textureGuid, bool waitForPreparation) {
                bool progressed = false;
                bool pending = false;
                uint64_t textureId = 0;
                if (waitForPreparation) {
                    py::gil_scoped_release release;
                    textureId = RequireRenderer(engine).QueryImportedTextureForImGui(
                        name, textureGuid, progressed, pending, true);
                } else {
                    textureId = RequireRenderer(engine).QueryImportedTextureForImGui(
                        name, textureGuid, progressed, pending, false);
                }
                return py::make_tuple(textureId, pending);
            },
            py::arg("name"), py::arg("texture_guid"), py::arg("wait_for_preparation") = false)
        .def("begin_prepare_linked_shader_programs", &Infernux::BeginPrepareLinkedShaderPrograms,
             py::arg("material_guids"), py::arg("material_tickets") = std::vector<std::shared_ptr<AssetLoadTicket>>{},
             py::arg("shader_pairs") = std::vector<std::pair<std::string, std::string>>{},
             py::call_guard<py::gil_scoped_release>(),
             "Prepare programs for materials and explicit (fragment GUID, vertex GUID) pairs on the JobSystem")
        .def("try_commit_linked_shader_programs", &Infernux::TryCommitLinkedShaderPrograms, py::arg("ticket"),
             py::arg("max_programs") = size_t{0}, py::call_guard<py::gil_scoped_release>(),
             "Publish a completed linked-shader preload on the engine owner thread")
        .def_property_readonly("has_renderer", [](const Infernux &self) { return self.GetRenderer() != nullptr; })
        .def("_prepare_startup_graphics", [](Infernux &self, const std::string &document) {
            RequireRenderer(self).PrepareStartupGraphics(document);
        })
        .def("_poll_startup_graphics", [](Infernux &self) {
            return RequireRenderer(self).PollStartupGraphics();
        })
        .def("_vulkan_pipeline_cache", [](Infernux &self) {
            auto host = self.AcquireComputeHost();
            auto &device = static_cast<vk::VulkanRhiDevice &>(host->device);
            return py::make_tuple(device.PipelineCachePath(), py::cpp_function(
                [&device](const std::string &path) { device.MergePipelineCache(path); },
                py::call_guard<py::gil_scoped_release>()),
                py::cpp_function([&device] { return device.IsPipelineCachePersisted(); }));
        })
        .def_property_readonly("game_presentation_ready",
                               [](Infernux &self) {
                                   auto *renderer = self.GetRenderer();
                                   return renderer && renderer->IsGamePresentationReady();
                               })
        .def_property_readonly("pending_mesh_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetPendingMeshUploadCount() : size_t{0};
                               })
        .def_property_readonly("submitted_mesh_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetSubmittedMeshUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("resident_mesh_vertex_buffer_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetResidentMeshVertexBufferCount() : size_t{0};
                               })
        .def_property_readonly("completed_mesh_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetCompletedMeshUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("async_mesh_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetAsyncMeshUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("pending_texture_cpu_load_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetPendingTextureCpuLoadCount() : size_t{0};
                               })
        .def_property_readonly("pending_texture_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetPendingTextureUploadCount() : size_t{0};
                               })
        .def_property_readonly("submitted_texture_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetSubmittedTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("completed_texture_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetCompletedTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("async_texture_gpu_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetAsyncTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("staging_pool_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetStagingPoolBytes() : uint64_t{0};
                               })
        .def_property_readonly("staging_pool_buffer_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetStagingPoolBufferCount() : size_t{0};
                               })
        .def_property_readonly("staging_buffer_allocation_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetStagingAllocationCount() : uint64_t{0};
                               })
        .def_property_readonly("staging_buffer_reuse_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetStagingReuseCount() : uint64_t{0};
                               })
        .def_property_readonly("staging_buffer_discard_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetStagingDiscardCount() : uint64_t{0};
                               })
        .def_property_readonly("pending_imgui_texture_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetPendingImGuiTextureUploadCount() : size_t{0};
                               })
        .def_property_readonly("pending_imgui_texture_upload_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetPendingImGuiTextureUploadBytes() : uint64_t{0};
                               })
        .def_property_readonly("submitted_imgui_texture_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetSubmittedImGuiTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("completed_imgui_texture_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetCompletedImGuiTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("async_imgui_texture_upload_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetAsyncImGuiTextureUploadCount() : uint64_t{0};
                               })
        .def_property_readonly("imgui_texture_resident_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetImGuiTextureResidentBytes() : uint64_t{0};
                               })
        .def_property_readonly("imgui_texture_budget_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetImGuiTextureBudgetBytes() : uint64_t{0};
                               })
        .def_property_readonly("imgui_texture_entry_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetImGuiTextureEntryCount() : size_t{0};
                               })
        .def_property_readonly("imgui_texture_eviction_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetImGuiTextureEvictionCount() : uint64_t{0};
                               })
        .def(
            "set_imgui_texture_budget_bytes",
            [](Infernux &self, uint64_t bytes) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot set the ImGui texture budget without an initialized renderer");
                renderer->SetImGuiTextureBudgetBytes(bytes);
            },
            py::arg("bytes"))
        .def("trim_imgui_texture_budget",
             [](Infernux &self) {
                 auto *renderer = self.GetRenderer();
                 if (!renderer)
                     throw std::logic_error("Cannot trim the ImGui texture budget without an initialized renderer");
                 return renderer->TrimImGuiTextureBudget();
             })
        .def_property_readonly("texture_gpu_resident_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetTextureGpuResidentBytes() : uint64_t{0};
                               })
        .def_property_readonly("texture_gpu_budget_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetTextureGpuBudgetBytes() : uint64_t{0};
                               })
        .def_property_readonly("texture_gpu_cache_entry_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetTextureGpuCacheEntryCount() : size_t{0};
                               })
        .def_property_readonly("retired_texture_gpu_lease_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetRetiredTextureGpuLeaseCount() : size_t{0};
                               })
        .def_property_readonly("texture_gpu_eviction_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetTextureGpuEvictionCount() : uint64_t{0};
                               })
        .def(
            "set_texture_gpu_budget_bytes",
            [](Infernux &self, uint64_t bytes) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot set the GPU texture budget without an initialized renderer");
                renderer->SetTextureGpuBudgetBytes(bytes);
            },
            py::arg("bytes"))
        .def("trim_texture_gpu_budget",
             [](Infernux &self) {
                 auto *renderer = self.GetRenderer();
                 if (!renderer)
                     throw std::logic_error("Cannot trim the GPU texture budget without an initialized renderer");
                 return renderer->TrimTextureGpuBudget();
             })
        .def_property_readonly("mesh_gpu_resident_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetMeshGpuResidentBytes() : uint64_t{0};
                               })
        .def_property_readonly("mesh_gpu_budget_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetMeshGpuBudgetBytes() : uint64_t{0};
                               })
        .def_property_readonly("mesh_gpu_cache_entry_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetMeshGpuCacheEntryCount() : size_t{0};
                               })
        .def_property_readonly("retired_mesh_gpu_lease_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetRetiredMeshGpuLeaseCount() : size_t{0};
                               })
        .def_property_readonly("mesh_gpu_eviction_count",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetMeshGpuEvictionCount() : uint64_t{0};
                               })
        .def(
            "get_object_mesh_index_gpu_info",
            [](const Infernux &self, uint64_t objectId) {
                const auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot inspect a GPU mesh without an initialized renderer");
                py::dict result;
                const auto format = renderer->GetObjectMeshIndexFormat(objectId);
                result["format"] = format == MeshIndexFormat::UInt16 ? "uint16" : "uint32";
                result["bytes"] = renderer->GetObjectMeshIndexBufferBytes(objectId);
                return result;
            },
            py::arg("object_id"),
            "Inspect the actual Vulkan index allocation currently published for one render object")
        .def(
            "set_mesh_gpu_budget_bytes",
            [](Infernux &self, uint64_t bytes) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot set the GPU mesh budget without an initialized renderer");
                renderer->SetMeshGpuBudgetBytes(bytes);
            },
            py::arg("bytes"))
        .def("trim_mesh_gpu_budget",
             [](Infernux &self) {
                 auto *renderer = self.GetRenderer();
                 if (!renderer)
                     throw std::logic_error("Cannot trim the GPU mesh budget without an initialized renderer");
                 return renderer->TrimMeshGpuBudget();
             })
        .def_property_readonly(
            "gpu_residency_snapshot",
            [](const Infernux &self) {
                const GpuResidencySnapshot snapshot = self.GetGpuResidencySnapshot();
                py::dict result;
                result["budget_bytes"] = snapshot.budgetBytes;
                result["runtime_budget_bytes"] = snapshot.runtimeBudgetBytes;
                result["editor_texture_budget_bytes"] = snapshot.editorTextureBudgetBytes;
                result["allocator_allocation_bytes"] = snapshot.allocatorAllocationBytes;
                result["allocator_block_bytes"] = snapshot.allocatorBlockBytes;
                result["allocator_allocation_count"] = snapshot.allocatorAllocationCount;
                result["device_local_allocation_bytes"] = snapshot.deviceLocalAllocationBytes;
                result["device_local_usage_bytes"] = snapshot.deviceLocalUsageBytes;
                result["device_local_budget_bytes"] = snapshot.deviceLocalBudgetBytes;
                result["mesh_bytes"] = snapshot.meshBytes;
                result["texture_bytes"] = snapshot.textureBytes;
                result["imgui_texture_bytes"] = snapshot.imguiTextureBytes;
                result["pending_imgui_texture_bytes"] = snapshot.pendingImguiTextureBytes;
                result["staging_pool_bytes"] = snapshot.stagingPoolBytes;
                result["pending_readback_bytes"] = snapshot.pendingReadbackBytes;
                result["pending_readback_count"] = snapshot.pendingReadbackCount;
                result["pending_gpu_transfer_count"] = snapshot.pendingGpuTransferCount;
                result["empty_world_drain_pending"] = snapshot.emptyWorldDrainPending;
                result["upload_timeline_enabled"] = snapshot.uploadTimelineEnabled;
                result["timeline_upload_publication_count"] = snapshot.timelineUploadPublicationCount;
                result["device_wait_idle_count"] = snapshot.deviceWaitIdleCount;
                result["shader_hot_reload_retirement_count"] = snapshot.shaderHotReloadRetirementCount;
                result["pending_async_graphics_submission_count"] = snapshot.pendingAsyncGraphicsSubmissionCount;
                result["async_graphics_submission_count"] = snapshot.asyncGraphicsSubmissionCount;
                result["render_target_bytes"] = snapshot.renderTargetBytes;
                result["render_graph_bytes"] = snapshot.renderGraphBytes;
                result["transient_pool_bytes"] = snapshot.transientPoolBytes;
                result["material_ubo_bytes"] = snapshot.materialUboBytes;
                result["material_render_data_count"] = snapshot.materialRenderDataCount;
                result["runtime_material_count"] = snapshot.runtimeMaterialCount;
                result["asset_material_count"] = snapshot.assetMaterialCount;
                result["material_descriptor_set_count"] = snapshot.materialDescriptorSetCount;
                result["pending_material_texture_descriptor_set_count"] =
                    snapshot.pendingMaterialTextureDescriptorSetCount;
                result["retired_material_descriptor_set_count"] = snapshot.retiredMaterialDescriptorSetCount;
                result["material_descriptor_pool_count"] = snapshot.materialDescriptorPoolCount;
                result["material_pipeline_count"] = snapshot.materialPipelineCount;
                result["runtime_mesh_entry_count"] = snapshot.runtimeMeshEntryCount;
                result["runtime_mesh_bytes"] = snapshot.runtimeMeshBytes;
                result["scheduled_release_bytes"] = snapshot.scheduledReleaseBytes;
                result["tracked_bytes"] = snapshot.trackedBytes;
                result["unclassified_bytes"] = snapshot.unclassifiedBytes;
                result["effective_allocation_bytes"] = snapshot.effectiveAllocationBytes;
                result["runtime_effective_allocation_bytes"] = snapshot.runtimeEffectiveAllocationBytes;
                result["editor_texture_effective_allocation_bytes"] = snapshot.editorTextureEffectiveAllocationBytes;
                result["over_budget_bytes"] = snapshot.overBudgetBytes;
                result["runtime_over_budget_bytes"] = snapshot.runtimeOverBudgetBytes;
                result["editor_texture_over_budget_bytes"] = snapshot.editorTextureOverBudgetBytes;
                return result;
            })
        .def_property_readonly(
            "submitted_render_frames", &Infernux::GetSubmittedRenderFrameCount,
            "Successful foreground frame submissions; excludes attempts, Deferred and Headless ticks")
        .def_property_readonly("_last_presentation",
                               [](const Infernux &self) {
                                   const auto &receipt = self.GetLastPresentation();
                                   return py::make_tuple(receipt.sequence, receipt.hostOpportunity, receipt.acceptedNs);
                               })
        .def_property_readonly(
            "renderer_frame_snapshot",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                const RendererFrameTelemetrySnapshot snapshot =
                    renderer ? renderer->GetFrameTelemetrySnapshot() : RendererFrameTelemetrySnapshot{};
                py::dict result;
                result["frame"] = snapshot.frame;
                const auto &build = snapshot.shaderBuild;
                result["shader_compile_attempt_count"] = build.compilationAttempts;
                result["graphics_pipeline_create_attempt_count"] = build.graphicsPipelineCreationAttempts;
                result["compute_pipeline_create_attempt_count"] = build.computePipelineCreationAttempts;
                result["shader_build_time_ms"] =
                    py::dict(py::arg("slang_wait") = build.Milliseconds(ShaderBuildPhase::SlangWait),
                             py::arg("slang_module") = build.Milliseconds(ShaderBuildPhase::SlangModule),
                             py::arg("slang_link") = build.Milliseconds(ShaderBuildPhase::SlangLink),
                             py::arg("slang_target") = build.Milliseconds(ShaderBuildPhase::SlangTarget),
                             py::arg("graphics_pipeline") = build.Milliseconds(ShaderBuildPhase::GraphicsPipeline),
                             py::arg("compute_pipeline") = build.Milliseconds(ShaderBuildPhase::ComputePipeline));
                result["scene_view_visible"] = snapshot.sceneViewVisible;
                result["scene_target_ready"] = snapshot.sceneTargetReady;
                result["game_camera_enabled"] = snapshot.gameCameraEnabled;
                result["game_camera_available"] = snapshot.gameCameraAvailable;
                result["game_camera_count"] = snapshot.gameCameraCount;
                result["game_camera_ids"] = snapshot.gameCameraIds;
                result["game_render_view_ids"] = snapshot.gameRenderViewIds;
                result["game_target_ready"] = snapshot.gameTargetReady;
                result["scene_target_width"] = snapshot.sceneTargetWidth;
                result["scene_target_height"] = snapshot.sceneTargetHeight;
                result["game_target_width"] = snapshot.gameTargetWidth;
                result["game_target_height"] = snapshot.gameTargetHeight;
                result["scene_draw_call_count"] = snapshot.sceneDrawCallCount;
                result["scene_shadow_draw_call_count"] = snapshot.sceneShadowDrawCallCount;
                result["game_draw_call_count"] = snapshot.gameDrawCallCount;
                result["game_shadow_draw_call_count"] = snapshot.gameShadowDrawCallCount;
                result["scene_shadow_view_count"] = snapshot.sceneShadowViewCount;
                result["game_shadow_view_count"] = snapshot.gameShadowViewCount;
                result["scene_shadow_assignment_count"] = snapshot.sceneShadowAssignmentCount;
                result["game_shadow_assignment_count"] = snapshot.gameShadowAssignmentCount;
                result["scene_shadow_resource_identity"] = snapshot.sceneShadowResourceIdentity;
                result["game_shadow_resource_identity"] = snapshot.gameShadowResourceIdentity;
                result["light_count"] = snapshot.lightCount;
                result["scene_temporal_discontinuity_revision"] = snapshot.sceneTemporalDiscontinuityRevision;
                result["temporal_history_invalidation_count"] = snapshot.temporalHistoryInvalidationCount;
                result["scene_render_view_id"] = snapshot.sceneRenderViewId;
                result["game_render_view_id"] = snapshot.gameRenderViewId;
                result["scene_temporal_history_count"] = snapshot.sceneTemporalHistoryCount;
                result["game_temporal_history_count"] = snapshot.gameTemporalHistoryCount;
                result["scene_valid_temporal_history_count"] = snapshot.sceneValidTemporalHistoryCount;
                result["game_valid_temporal_history_count"] = snapshot.gameValidTemporalHistoryCount;
                result["scene_temporal_sample_index"] = snapshot.sceneTemporalSampleIndex;
                result["game_temporal_sample_index"] = snapshot.gameTemporalSampleIndex;
                result["gpu_particle_system_count"] = snapshot.gpuParticleSystemCount;
                result["gpu_particle_output_count"] = snapshot.gpuParticleOutputCount;
                result["gpu_particle_capacity"] = snapshot.gpuParticleCapacity;
                result["gpu_particle_last_scheduled_frame"] = snapshot.gpuParticleLastScheduledFrame;
                result["gpu_particle_scheduled_system_count"] = snapshot.gpuParticleScheduledSystemCount;
                result["gpu_particle_simulating_system_count"] = snapshot.gpuParticleSimulatingSystemCount;
                result["gpu_particle_rendering_system_count"] = snapshot.gpuParticleRenderingSystemCount;
                result["gpu_particle_requested_spawn_count"] = snapshot.gpuParticleRequestedSpawnCount;
                result["gpu_particle_continuation_system_count"] = snapshot.gpuParticleContinuationSystemCount;
                result["gpu_particle_continuation_capacity"] = snapshot.gpuParticleContinuationCapacity;
                result["gpu_particle_continuation_program_generation"] =
                    snapshot.gpuParticleContinuationProgramGeneration;
                result["gpu_particle_continuation_prepare_record_calls"] =
                    snapshot.gpuParticleContinuationPrepareRecordCalls;
                result["gpu_particle_continuation_classify_record_calls"] =
                    snapshot.gpuParticleContinuationClassifyRecordCalls;
                result["gpu_particle_continuation_dispatch_record_calls"] =
                    snapshot.gpuParticleContinuationDispatchRecordCalls;
                result["gpu_particle_continuation_reset_pending_count"] =
                    snapshot.gpuParticleContinuationResetPendingCount;
                result["gpu_particle_contact_runtime_system_count"] = snapshot.gpuParticleContactRuntimeSystemCount;
                result["gpu_particle_contact_record_capacity"] = snapshot.gpuParticleContactRecordCapacity;
                result["gpu_particle_contact_work_item_capacity"] = snapshot.gpuParticleContactWorkItemCapacity;
                result["gpu_particle_contact_resident_bytes"] = snapshot.gpuParticleContactResidentBytes;
                result["gpu_particle_contact_prepare_record_calls"] = snapshot.gpuParticleContactPrepareRecordCalls;
                result["gpu_particle_contact_solve_record_calls"] = snapshot.gpuParticleContactSolveRecordCalls;
                result["gpu_particle_collision_scene_revision"] = snapshot.gpuParticleCollisionSceneRevision;
                result["gpu_particle_collision_scene_collider_count"] = snapshot.gpuParticleCollisionSceneColliderCount;
                result["gpu_particle_collision_scene_topology_revision"] =
                    snapshot.gpuParticleCollisionSceneTopologyRevision;
                result["gpu_particle_collision_scene_mesh_vertex_count"] =
                    snapshot.gpuParticleCollisionSceneMeshVertexCount;
                result["gpu_particle_collision_scene_mesh_index_count"] =
                    snapshot.gpuParticleCollisionSceneMeshIndexCount;
                result["gpu_particle_collision_scene_mesh_bvh_node_count"] =
                    snapshot.gpuParticleCollisionSceneMeshBvhNodeCount;
                result["scene_render_graph_name"] = snapshot.sceneRenderGraphName;
                result["game_render_graph_name"] = snapshot.gameRenderGraphName;
                result["scene_render_graph_execution_count"] = snapshot.sceneRenderGraphExecutionCount;
                result["game_render_graph_execution_count"] = snapshot.gameRenderGraphExecutionCount;
                result["view_schedule_build_count"] = snapshot.viewScheduleBuildCount;
                result["scene_render_graph_current_executed"] = snapshot.sceneRenderGraphCurrentExecuted;
                result["game_render_graph_current_executed"] = snapshot.gameRenderGraphCurrentExecuted;
                result["scene_render_graph_pass_names"] = snapshot.sceneRenderGraphPassNames;
                result["game_render_graph_pass_names"] = snapshot.gameRenderGraphPassNames;
                result["scene_render_graph_debug"] = snapshot.sceneRenderGraphDebug;
                result["game_render_graph_debug"] = snapshot.gameRenderGraphDebug;
                result["submission_generation"] = snapshot.submissionGeneration;
                result["submission_compute_queue_independent"] = snapshot.submissionComputeQueueIndependent;
                result["submission_transfer_queue_independent"] = snapshot.submissionTransferQueueIndependent;
                result["submission_async_compute_active"] = snapshot.submissionAsyncComputeActive;
                result["submission_parallel_compute_graphics"] = snapshot.submissionParallelComputeGraphics;
                result["submission_batch_count"] = snapshot.submissionBatchCount;
                result["submission_graphics_batch_count"] = snapshot.submissionGraphicsBatchCount;
                result["submission_compute_batch_count"] = snapshot.submissionComputeBatchCount;
                result["submission_transfer_batch_count"] = snapshot.submissionTransferBatchCount;
                result["submission_cross_queue_dependency_count"] = snapshot.submissionCrossQueueDependencyCount;
                result["submission_unordered_compute_graphics_pair_count"] =
                    snapshot.submissionUnorderedComputeGraphicsPairCount;
                result["submission_resident_compute_write_serial"] = snapshot.submissionResidentComputeWriteSerial;
                result["submission_latest_background_compute_serial"] =
                    snapshot.submissionLatestBackgroundComputeSerial;
                result["submission_resident_compute_wait_pending"] = snapshot.submissionResidentComputeWaitPending;
                result["game_render_ms"] = snapshot.gameRenderMs;
                result["game_only_frame_ms"] = snapshot.gameOnlyFrameMs;
                result["scene_update_ms"] = snapshot.sceneUpdateMs;
                result["gui_build_ms"] = snapshot.guiBuildMs;
                result["prepare_frame_ms"] = snapshot.prepareFrameMs;
                result["gui_frame"] = snapshot.guiFrame;
                result["gui_frame_requested"] = snapshot.guiFrameRequested;
                result["gui_frame_interval_ms"] = snapshot.guiFrameIntervalMs;
                result["gui_frame_until_due_ms"] = snapshot.guiFrameUntilDueMs;
                result["gui_frame_consume_count"] = snapshot.guiFrameConsumeCount;
                result["gui_frame_approved_count"] = snapshot.guiFrameApprovedCount;
                result["gui_frame_forced_count"] = snapshot.guiFrameForcedCount;
                result["gui_frame_request_count"] = snapshot.guiFrameRequestCount;
                result["ui_panel_times_ms"] = snapshot.guiPanelTimesMs;
                result["ui_panel_sub_times_ms"] = snapshot.guiPanelSubTimesMs;
                return result;
            })
        .def(
            "begin_renderer_performance_window",
            [](Infernux &self, size_t sampleCount) -> uint64_t {
                auto *renderer = self.GetRenderer();
                return renderer ? renderer->BeginFramePerformanceWindow(sampleCount) : uint64_t{0};
            },
            py::arg("sample_count") = 240,
            "Reset the bounded native frame performance window without reading renderer diagnostics")
        .def(
            "get_renderer_performance_window",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                const RendererFramePerformanceSnapshot snapshot =
                    renderer ? renderer->GetFramePerformanceWindow() : RendererFramePerformanceSnapshot{};
                const auto encodeStats = [](const UIPerformanceMetricStats &stats) {
                    py::dict result;
                    result["sample_count"] = stats.sampleCount;
                    result["avg_ms"] = stats.meanMs;
                    result["p50_ms"] = stats.medianMs;
                    result["p95_ms"] = stats.p95Ms;
                    result["p99_ms"] = stats.p99Ms;
                    result["max_ms"] = stats.maxMs;
                    return result;
                };
                py::dict timings;
                timings["frame"] = encodeStats(snapshot.frame);
                timings["host_opportunity"] = encodeStats(snapshot.host);
                timings["late_work"] = encodeStats(snapshot.lateWork);
                timings["game_only"] = encodeStats(snapshot.gameOnly);
                timings["render"] = encodeStats(snapshot.render);
                timings["scene"] = encodeStats(snapshot.scene);
                timings["gui"] = encodeStats(snapshot.gui);
                timings["prepare"] = encodeStats(snapshot.prepare);
                timings["input"] = encodeStats(snapshot.input);
                timings["callbacks"] = encodeStats(snapshot.callbacks);
                timings["pre_draw_setup"] = encodeStats(snapshot.preDrawSetup);
                timings["view_schedule"] = encodeStats(snapshot.viewSchedule);
                timings["post_submit"] = encodeStats(snapshot.postSubmit);
                timings["post_draw_callback"] = encodeStats(snapshot.postDrawCallback);
                timings["gpu_wait"] = encodeStats(snapshot.gpuWait);
                timings["draw"] = encodeStats(snapshot.draw);
                constexpr const char *inputPhaseNames[] = {
                    "input_begin",    "input_sdl_poll",  "input_queued_dispatch", "input_imgui",
                    "input_dispatch", "input_synthetic", "input_window_query",    "input_wait"};
                static_assert(std::size(inputPhaseNames) == RendererFramePerformanceSample::InputPhaseCount);
                for (size_t index = 0; index < snapshot.inputPhases.size(); ++index)
                    timings[inputPhaseNames[index]] = encodeStats(snapshot.inputPhases[index]);
                constexpr const char *drawPhaseNames[] = {"acquire",         "record_submit",  "present",
                                                          "command_prepare", "command_record", "queue_submit"};
                for (size_t index = 0; index < snapshot.drawPhases.size(); ++index)
                    timings[drawPhaseNames[index]] = encodeStats(snapshot.drawPhases[index]);
                py::dict result;
                result["first_frame"] = snapshot.firstFrame;
                result["last_frame"] = snapshot.lastFrame;
                result["sample_count"] = snapshot.sampleCount;
                result["dropped_sample_count"] = snapshot.droppedSampleCount;
                result["target_sample_count"] = snapshot.targetSampleCount;
                result["active"] = snapshot.active;
                result["submitted_frames"] = snapshot.submittedFrames;
                result["presented_frames"] = snapshot.presentedFrames;
                result["unavailable_gpu_frames"] = snapshot.unavailableGpuFrames;
                result["timings"] = std::move(timings);
                py::dict inputCounts;
                inputCounts["queued_events"] = snapshot.queuedInputEvents;
                inputCounts["raw_mouse_motions"] = snapshot.rawMouseMotions;
                inputCounts["dispatched_mouse_motions"] = snapshot.dispatchedMouseMotions;
                inputCounts["idle_frames"] = snapshot.idleFrames;
                result["input_counts"] = std::move(inputCounts);
                constexpr const char *sourcePhaseNames[] = {"observe", "refresh", "describe", "advance_host",
                                                            "advance_gpu"};
                py::list workSources;
                for (const auto &source : snapshot.workSources) {
                    py::dict item, phases;
                    item["source_id"] = source.sourceId;
                    for (size_t index = 0; index < source.phases.size(); ++index) {
                        py::dict metric;
                        metric["calls"] = source.phases[index].calls;
                        metric["total_ms"] = source.phases[index].nanoseconds / 1e6;
                        phases[sourcePhaseNames[index]] = std::move(metric);
                    }
                    item["phases"] = std::move(phases);
                    workSources.append(std::move(item));
                }
                result["work_sources"] = std::move(workSources);
                const auto encodeFrame = [&](const RendererFramePerformanceSample &sample) {
                    py::dict frame;
                    frame["frame"] = sample.frame;
                    frame["opportunity"] = sample.opportunity;
                    frame["start_ns"] = sample.startNs;
                    frame["frame_ms"] = sample.frameMs;
                    frame["host_ms"] = sample.hostMs;
                    frame["late_work_ms"] = sample.lateWorkMs;
                    frame["runtime_continuation_ms"] = sample.runtimeContinuationMs;
                    frame["submitted"] = sample.submitted;
                    frame["presented"] = sample.presented;
                    frame["gpu_slot_unavailable"] = sample.gpuSlotUnavailable;
                    frame["game_only_ms"] = sample.gameOnlyMs;
                    frame["render_ms"] = sample.renderMs;
                    frame["scene_ms"] = sample.sceneMs;
                    frame["gui_ms"] = sample.guiMs;
                    frame["prepare_ms"] = sample.prepareMs;
                    frame["input_ms"] = sample.inputMs;
                    for (size_t index = 0; index < sample.inputPhases.size(); ++index)
                        frame[py::str(std::string(inputPhaseNames[index]) + "_ms")] = sample.inputPhases[index];
                    frame["input_event_count"] = sample.inputEventCount;
                    frame["input_raw_mouse_motion_count"] = sample.rawMouseMotionCount;
                    frame["input_mouse_motion_count"] = sample.dispatchedMouseMotionCount;
                    frame["input_idle"] = sample.inputIdle;
                    frame["callbacks_ms"] = sample.callbacksMs;
                    frame["pre_draw_setup_ms"] = sample.preDrawSetupMs;
                    frame["view_schedule_ms"] = sample.viewScheduleMs;
                    frame["post_submit_ms"] = sample.postSubmitMs;
                    frame["post_draw_callback_ms"] = sample.postDrawCallbackMs;
                    frame["gpu_wait_ms"] = sample.gpuWaitMs;
                    frame["draw_ms"] = sample.drawMs;
                    frame["acquire_ms"] = sample.drawPhases[0];
                    frame["record_submit_ms"] = sample.drawPhases[1];
                    frame["present_ms"] = sample.drawPhases[2];
                    frame["command_prepare_ms"] = sample.drawPhases[3];
                    frame["command_record_ms"] = sample.drawPhases[4];
                    frame["queue_submit_ms"] = sample.drawPhases[5];
                    return frame;
                };
                py::list slowestFrames;
                for (const auto &sample : snapshot.slowestFrames)
                    slowestFrames.append(encodeFrame(sample));
                result["slowest_frames"] = std::move(slowestFrames);
                py::list slowestInputFrames;
                for (const auto &sample : snapshot.slowestInputFrames)
                    slowestInputFrames.append(encodeFrame(sample));
                result["slowest_input_frames"] = std::move(slowestInputFrames);
                return result;
            },
            "Read the immutable aggregated native frame performance window")
        .def("_renderer_host_timeline", [](Infernux &self) {
            py::list rows;
            if (const auto *renderer = self.GetRenderer()) {
                for (const auto &s : renderer->GetFramePerformanceHistory()) {
                    rows.append(py::make_tuple(s.opportunity, s.startNs, s.frameMs, s.hostMs, s.lateWorkMs,
                                               s.runtimeContinuationMs, s.viewScheduleMs, s.gpuWaitMs, s.drawMs,
                                               s.sceneMs, s.guiMs, s.submitted, s.gpuSlotUnavailable));
                }
            }
            return rows;
        })
        .def_property_readonly("renderer_ui_performance_snapshot",
                               [](Infernux &self) {
                                   auto *renderer = self.GetRenderer();
                                   const RendererUIPerformanceSnapshot snapshot =
                                       renderer ? renderer->GetUIPerformanceSnapshot()
                                                : RendererUIPerformanceSnapshot{};
                                   const auto encodeStats = [](const UIPerformanceMetricStats &stats) {
                                       py::dict result;
                                       result["sample_count"] = stats.sampleCount;
                                       result["mean_ms"] = stats.meanMs;
                                       result["median_ms"] = stats.medianMs;
                                       result["p95_ms"] = stats.p95Ms;
                                       result["max_ms"] = stats.maxMs;
                                       return result;
                                   };
                                   py::dict panelTimes;
                                   for (const auto &[name, stats] : snapshot.panelTimes)
                                       panelTimes[py::str(name)] = encodeStats(stats);
                                   py::dict panelSubTimes;
                                   for (const auto &[panelName, stages] : snapshot.panelSubTimes) {
                                       py::dict encodedStages;
                                       for (const auto &[stageName, stats] : stages)
                                           encodedStages[py::str(stageName)] = encodeStats(stats);
                                       panelSubTimes[py::str(panelName)] = std::move(encodedStages);
                                   }
                                   py::dict result;
                                   result["first_frame"] = snapshot.firstFrame;
                                   result["last_frame"] = snapshot.lastFrame;
                                   result["sample_count"] = snapshot.sampleCount;
                                   result["gui_build"] = encodeStats(snapshot.guiBuild);
                                   result["panel_times"] = std::move(panelTimes);
                                   result["panel_sub_times"] = std::move(panelSubTimes);
                                   return result;
                               })
        .def_property_readonly("asset_runtime_records", &Infernux::GetAssetRuntimeRecords)
        .def_property_readonly("gpu_residency_budget_bytes",
                               [](const Infernux &self) {
                                   const auto *renderer = self.GetRenderer();
                                   return renderer ? renderer->GetGpuResidencyBudgetBytes() : uint64_t{0};
                               })
        .def(
            "set_gpu_residency_budget_bytes",
            [](Infernux &self, uint64_t bytes) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot set GPU residency budget without an initialized renderer");
                renderer->SetGpuResidencyBudgetBytes(bytes);
            },
            py::arg("bytes"))
        .def("trim_gpu_residency_budget",
             [](Infernux &self) {
                 auto *renderer = self.GetRenderer();
                 if (!renderer)
                     throw std::logic_error("Cannot trim GPU residency without an initialized renderer");
                 return renderer->TrimGpuResidencyBudget();
             })
        .def(
            "set_gui_fonts",
            [](Infernux &self, const std::string &uiFontPath, const std::string &uiCjkFontPath,
               const std::string &monoFontPath, float fontSize) {
                auto *r = self.GetRenderer();
                if (!r)
                    throw std::logic_error("Cannot install GUI fonts without an initialized renderer");
                r->SetGUIFonts(uiFontPath, uiCjkFontPath, monoFontPath, fontSize);
            },
            py::arg("ui_font_path"), py::arg("ui_cjk_font_path"), py::arg("mono_font_path"), py::arg("font_size"))
        .def(
            "invalidate_ui_font_asset",
            [](Infernux &self, const std::string &path) {
                if (auto *renderer = self.GetRenderer())
                    renderer->InvalidateGUIFontAsset(path);
            },
            py::arg("path"))
        .def(
            "get_display_scale",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                if (!r)
                    throw std::logic_error("Cannot query display scale without an initialized renderer");
                return r->GetDisplayScale();
            },
            "Get the OS display scale factor (e.g. 2.0 for 200%% scaling)")
        .def("run",
             [](Infernux &self) {
                 // The native frame loop can run for the lifetime of the Editor.
                 // Release the GIL so loopback MCP and other Python worker threads
                 // can make progress between Python callback boundaries.
                 py::gil_scoped_release release;
                 self.Run();
             })
        .def(
            "set_pre_scene_update_callback",
            [](Infernux &self, py::object callback) {
                if (callback.is_none()) {
                    self.SetPreSceneUpdateCallback(nullptr);
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    self.SetPreSceneUpdateCallback([fn](float deltaTime) {
                        py::gil_scoped_acquire acquire;
                        try {
                            fn->function(deltaTime);
                        } catch (const py::error_already_set &e) {
                            LogPythonFrameCallbackError("pre-scene update", e);
                        }
                    });
                }
            },
            py::arg("callback"), "Set a Python callback invoked before scene Update in graphical and headless modes.")
        .def_property_readonly("frame_work", &Infernux::GetFrameWorkOwner, py::return_value_policy::reference_internal)
        .def("_advance_required_work", &Infernux::AdvanceRequiredWork)
        .def(
            "_set_runtime_frame_callbacks",
            [](Infernux &self, py::object before, py::object after, py::object pausedStepObservation) {
                std::function<void(float)> beforeWork;
                std::function<void()> afterWork;
                std::function<bool()> observePausedStep;
                if (!before.is_none()) {
                    auto callback = std::make_shared<PythonCallback>(std::move(before));
                    beforeWork = [callback](float delta) {
                        py::gil_scoped_acquire acquire;
                        callback->function(delta);
                    };
                }
                if (!after.is_none()) {
                    auto callback = std::make_shared<PythonCallback>(std::move(after));
                    afterWork = [callback] {
                        py::gil_scoped_acquire acquire;
                        callback->function();
                    };
                }
                if (!pausedStepObservation.is_none()) {
                    auto callback = std::make_shared<PythonCallback>(std::move(pausedStepObservation));
                    observePausedStep = [callback] {
                        py::gil_scoped_acquire acquire;
                        return callback->function().cast<bool>();
                    };
                }
                self.SetRuntimeFrameCallbacks(std::move(beforeWork), std::move(afterWork),
                                              std::move(observePausedStep));
            },
            py::arg("before"), py::arg("after"), py::arg("paused_step_observation") = py::none())
        .def(
            "set_end_frame_callback",
            [](Infernux &self, py::object callback) {
                if (callback.is_none()) {
                    self.SetEndFrameCallback(nullptr);
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    self.SetEndFrameCallback([fn](bool foregroundReady) {
                        py::gil_scoped_acquire acquire;
                        fn->function(foregroundReady);
                    });
                }
            },
            py::arg("callback"),
            "Run at the Engine owner boundary after foreground completion in both runtime modes. "
            "False means foreground work was deferred; no renderer is required.")
        .def(
            "_set_editor_view_world_provider",
            [](Infernux &self, py::object callback) {
                auto &renderer = RequireRenderer(self);
                if (callback.is_none()) {
                    renderer.SetEditorViewWorldProvider(nullptr);
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    renderer.SetEditorViewWorldProvider([fn](bool prepare) {
                        py::gil_scoped_acquire acquire;
                        return py::cast<uint64_t>(fn->function(prepare));
                    });
                }
            },
            py::arg("callback"))
        .def(
            "set_pre_gui_callback",
            [](Infernux &self, py::object callback) {
                auto *r = &RequireRenderer(self);
                if (callback.is_none()) {
                    r->SetPreGuiCallback(nullptr);
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    r->SetPreGuiCallback([fn]() {
                        py::gil_scoped_acquire acquire;
                        try {
                            fn->function();
                        } catch (const py::error_already_set &e) {
                            LogPythonFrameCallbackError("pre-GUI", e);
                        }
                    });
                }
            },
            py::arg("callback"),
            "Set a Python callback invoked each frame before GUI rendering.\n"
            "Used for DeferredTaskRunner to ensure scene mutations finish before panels render.")
        .def(
            "set_post_draw_callback",
            [](Infernux &self, py::object callback) {
                auto *r = &RequireRenderer(self);
                if (callback.is_none()) {
                    r->SetPostDrawCallback(nullptr);
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    r->SetPostDrawCallback([fn]() {
                        py::gil_scoped_acquire acquire;
                        try {
                            fn->function();
                        } catch (const py::error_already_set &e) {
                            LogPythonFrameCallbackError("post-draw", e);
                        }
                    });
                }
            },
            py::arg("callback"),
            "Set a Python callback invoked at the frame's owner safe point.\n"
            "Runs after GPU submission, or without submission when presentation is skipped.\n"
            "Deferred scene loads and editor maintenance continue while minimized.")
        .def(
            "pump_events",
            [](Infernux &self) -> bool {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (!r) {
                    SDL_PumpEvents();
                    return true;
                }
                return r->PumpStartupEvents();
            },
            "Pump the OS message queue so a visible window stays responsive during long operations")
        .def("queue_synthetic_key_input", &Infernux::QueueSyntheticKeyInput, py::arg("scancode"), py::arg("pressed"),
             py::arg("repeat") = false, "Queue a synthetic key event for the next graphical input frame")
        .def("queue_synthetic_mouse_button_input", &Infernux::QueueSyntheticMouseButtonInput, py::arg("button"),
             py::arg("pressed"), py::arg("x"), py::arg("y"),
             "Queue a synthetic mouse-button event for the next graphical input frame")
        .def("queue_synthetic_mouse_motion_input", &Infernux::QueueSyntheticMouseMotionInput, py::arg("x"),
             py::arg("y"), py::arg("delta_x"), py::arg("delta_y"),
             "Queue a synthetic mouse-motion event for the next graphical input frame")
        .def("queue_synthetic_mouse_wheel_input", &Infernux::QueueSyntheticMouseWheelInput, py::arg("horizontal"),
             py::arg("vertical"), "Queue a synthetic mouse-wheel event for the next graphical input frame")
        .def("queue_synthetic_text_input", &Infernux::QueueSyntheticTextInput, py::arg("text"),
             "Queue UTF-8 text input for the next graphical input frame")
        .def("queue_synthetic_close_request", &Infernux::QueueSyntheticCloseRequest,
             "Queue a window-close request through the graphical event loop")
        .def_property_readonly("last_processed_synthetic_input_sequence",
                               &Infernux::GetLastProcessedSyntheticInputSequence,
                               "Sequence of the last synthetic input event consumed by the graphical event loop")
        .def_property_readonly("pending_synthetic_input_count", &Infernux::GetPendingSyntheticInputCount,
                               "Number of queued synthetic input events")
        .def("set_log_level", &Infernux::SetLogLevel)
        .def(
            "register_gui_renderable",
            [](Infernux &self, const std::string &name, py::object renderable, int priority) {
                auto *r = self.GetRenderer();
                if (r)
                    r->RegisterGUIRenderable(name.c_str(),
                                             RetainPythonRenderable<InxGUIRenderable>(std::move(renderable)), priority);
            },
            py::arg("name"), py::arg("renderable"), py::arg("priority") = 0)
        .def(
            "unregister_gui_renderable",
            [](Infernux &self, const std::string &name) {
                auto *r = self.GetRenderer();
                if (r)
                    r->UnregisterGUIRenderable(name.c_str());
            },
            py::arg("name"))
        .def("select_docked_window", &Infernux::SelectDockedWindow,
             "Select and focus a docked ImGui window by its stable window_id", py::arg("window_id"),
             py::arg("allow_during_modal") = false)
        .def("reset_imgui_layout", &Infernux::ResetImGuiLayout, "Clear ImGui docking layout and delete saved ini")
        .def("exit", &Infernux::Exit, "Exit the Infernux application")
        .def("_require_cleanup_boundary", &Infernux::RequireCleanupBoundary)
        .def(
            "cleanup",
            [](Infernux &self) {
                self.RequireOwnerThread();
                self.RequireCleanupBoundary();
                self.RequireComputeHostsReleased();
                // Python frame callbacks must be released while this binding
                // still owns the GIL. Native teardown may then release it while
                // joining workers and waiting for the GPU without destroying a
                // py::function from a GIL-free scope.
                self.SetPreSceneUpdateCallback(nullptr);
                self.SetEndFrameCallback(nullptr);
                self.SetRuntimeFrameCallbacks(nullptr, nullptr, nullptr);
                self.GetFrameWorkOwner().ClearSources();
                if (auto *renderer = self.GetRenderer()) {
                    renderer->SetPreGuiCallback(nullptr);
                    renderer->SetPostDrawCallback(nullptr);
                }
                py::gil_scoped_release release;
                self.Cleanup();
            },
            "Destroy renderer and release all GPU resources")
        .def(
            "is_close_requested",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsCloseRequested();
            },
            "True when the user clicked the window close button but Python has not yet confirmed")
        .def(
            "confirm_close",
            [](Infernux &self) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->ConfirmClose();
            },
            "Actually close the engine (call after save dialogs are handled)")
        .def(
            "cancel_close",
            [](Infernux &self) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->CancelClose();
            },
            "Cancel a pending close request (user chose Cancel in save dialog)")
        .def(
            "show",
            [](Infernux &self) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->ShowWindow();
            },
            "Show the Infernux window")
        .def(
            "hide",
            [](Infernux &self) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->HideWindow();
            },
            "Hide the Infernux window")
        .def(
            "is_window_minimized",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsWindowMinimized();
            },
            "Return whether native presentation is suspended by window state")
        .def(
            "set_window_icon",
            [](Infernux &self, const std::string &iconPath) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowIcon(iconPath);
            },
            py::arg("icon_path"), "Set the window icon from a PNG file")
        .def(
            "set_fullscreen",
            [](Infernux &self, bool fullscreen) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowFullscreen(fullscreen);
            },
            py::arg("fullscreen"), "Set the window to fullscreen or windowed mode")
        .def(
            "set_window_title",
            [](Infernux &self, const std::string &title) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowTitle(title);
            },
            py::arg("title"), "Set the window title bar text")
        .def(
            "set_maximized",
            [](Infernux &self, bool maximized) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowMaximized(maximized);
            },
            py::arg("maximized"), "Maximize or restore the window")
        .def(
            "set_resizable",
            [](Infernux &self, bool resizable) {
                self.RequireOwnerThread();
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowResizable(resizable);
            },
            py::arg("resizable"), "Set whether the window is resizable")
        .def("is_shader_loaded", &Infernux::IsShaderLoaded, py::arg("shader_id"), py::arg("shader_type"),
             "Query published standalone stages and linked material programs without loading resources.")
        .def("reload_shader_runtime", &Infernux::ReloadShaderRuntime, py::arg("shader_path"),
             py::arg("previous_shader_id"), py::arg("previous_source_path") = "",
             py::call_guard<py::gil_scoped_release>(),
             "Compile an already-imported shader and refresh renderer state. Returns empty string on success.")
        .def("_begin_shader_author_reload", &Infernux::BeginShaderAuthorReload, py::arg("path"),
             py::arg("removed_surface") = "", py::arg("refreshed_sources") = std::vector<std::string>{},
             py::call_guard<py::gil_scoped_release>())
        .def("_group_refreshed_shader_sources", &Infernux::GroupRefreshedShaderSources, py::arg("guids"),
             py::call_guard<py::gil_scoped_release>())
        .def("_try_commit_shader_author_reload", &Infernux::TryCommitShaderAuthorReload, py::arg("ticket"),
             py::arg("wait") = false, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("_shader_reload_sources", &Infernux::GetShaderReloadSources,
                               "Source receipt for the last shader candidate publication.")
        .def_property_readonly(
            "_shader_reload_diagnostics",
            [](const Infernux &engine) { return ShaderDiagnosticsToPython(engine.GetShaderReloadDiagnostics()); })
        .def("reload_texture", &Infernux::ReloadTexture, py::arg("texture_path"),
             "Invalidate cached texture and force materials to reload it")
        .def("reload_mesh", &Infernux::ReloadMesh, py::arg("mesh_path"),
             "Reload a mesh asset and notify dependent MeshRenderers")
        .def("reload_audio", &Infernux::ReloadAudio, py::arg("audio_path"),
             "Reload an audio clip asset and notify dependents")
        .def("get_asset_database", &Infernux::GetAssetDatabase, py::return_value_policy::reference,
             "Get the asset database instance")
        .def(
            "submit_imgui_texture",
            [](Infernux &self, const std::string &name, const py::buffer &pixels, int width, int height, bool nearest,
               bool pinned) -> uint64_t {
                auto *r = self.GetRenderer();
                if (!r)
                    throw std::logic_error("Cannot submit an ImGui texture without an initialized renderer");
                const py::buffer_info info = pixels.request();
                if (info.ndim != 1 || info.itemsize != 1 || info.strides[0] != 1)
                    throw std::invalid_argument("ImGui pixels must be a contiguous one-dimensional byte buffer");
                rhi::FilterMode f = nearest ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
                py::gil_scoped_release release;
                return r->SubmitTextureForImGui(name, static_cast<const unsigned char *>(info.ptr), info.size, width,
                                                height, f, pinned);
            },
            py::arg("name"), py::arg("pixels"), py::arg("width"), py::arg("height"), py::arg("nearest") = false,
            py::arg("pinned") = false, "Submit RGBA8 data for ImGui display and return its monotonic upload version")
        .def(
            "publish_immediate_imgui_texture",
            [](Infernux &self, const std::string &name, const py::buffer &pixels, int width, int height, bool nearest,
               bool pinned) -> uint64_t {
                auto *r = self.GetRenderer();
                if (!r)
                    throw std::logic_error("Cannot publish an ImGui texture without an initialized renderer");
                const py::buffer_info info = pixels.request();
                if (info.ndim != 1 || info.itemsize != 1 || info.strides[0] != 1)
                    throw std::invalid_argument("ImGui pixels must be a contiguous one-dimensional byte buffer");
                const rhi::FilterMode f = nearest ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
                py::gil_scoped_release release;
                return r->PublishImmediateRgba8TextureForImGui(
                    name, static_cast<const unsigned char *>(info.ptr), static_cast<size_t>(info.size), width, height,
                    f, pinned);
            },
            py::arg("name"), py::arg("pixels"), py::arg("width"), py::arg("height"), py::arg("nearest") = false,
            py::arg("pinned") = false,
            "Immediately upload and publish RGBA8 bytes as a Frame-1 resident ImGui/ScreenUI texture ID")
        .def(
            "publish_compute_buffer_imgui_texture",
            [](Infernux &self, const std::string &name, const std::shared_ptr<rhi::ComputeBuffer> &buffer,
               uint64_t byteOffset, int width, int height, bool nearest, bool pinned) -> uint64_t {
                auto *r = self.GetRenderer();
                if (!r)
                    throw std::logic_error("Cannot publish a GPU buffer ImGui texture without an initialized renderer");
                const rhi::FilterMode f = nearest ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
                py::gil_scoped_release release;
                return r->PublishComputeBufferTextureForImGui(name, buffer, byteOffset, width, height, f, pinned);
            },
            py::arg("name"), py::arg("buffer"), py::arg("byte_offset"), py::arg("width"), py::arg("height"),
            py::arg("nearest") = false, py::arg("pinned") = false,
            "Copy a GPU ComputeBuffer RGBA8 range directly to a Frame-1 resident ImGui/ScreenUI texture ID")
        .def(
            "remove_imgui_texture",
            [](Infernux &self, const std::string &name) {
                auto *r = self.GetRenderer();
                if (r)
                    r->RemoveImGuiTexture(name);
            },
            py::arg("name"), "Remove a previously uploaded ImGui texture")
        .def(
            "get_editor_icon_id",
            [](Infernux &self, const std::string &name) { return self.GetRenderer()->GetEditorIconId(name); },
            py::arg("name"), "Resolve a pinned editor icon through the GUI-owned icon registry")
        .def(
            "has_imgui_texture",
            [](Infernux &self, const std::string &name) -> bool {
                auto *r = self.GetRenderer();
                return r && r->HasImGuiTexture(name);
            },
            py::arg("name"), "Check if an ImGui texture with the given name exists")
        .def(
            "get_imgui_texture_id",
            [](Infernux &self, const std::string &name) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetImGuiTextureId(name) : 0;
            },
            py::arg("name"), "Get texture ID for an already uploaded texture")
        .def(
            "get_imgui_texture_version",
            [](Infernux &self, const std::string &name) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetImGuiTextureVersion(name) : 0;
            },
            py::arg("name"), "Get the published upload version for an ImGui texture")
        .def(
            "get_failed_imgui_texture_version",
            [](Infernux &self, const std::string &name) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetFailedImGuiTextureVersion(name) : 0;
            },
            py::arg("name"), "Get the latest failed upload version for an ImGui texture")
        .def(
            "get_resource_preview_manager",
            [](Infernux &self) -> ResourcePreviewManager * {
                auto *r = self.GetRenderer();
                return r ? r->GetResourcePreviewManager() : nullptr;
            },
            py::return_value_policy::reference, "Get the resource preview manager for file previews")
        .def("query_or_schedule_material_preview", &Infernux::QueryOrScheduleMaterialPreview, py::arg("resource_key"),
             py::arg("mat_file_path"), py::arg("material_json") = "", py::arg("file_mtime_hint") = 0,
             py::arg("authoring") = false, py::call_guard<py::gil_scoped_release>(),
             "Combined query + schedule for material preview. Returns ImGui texture id.")
        .def("query_or_schedule_live_material_preview", &Infernux::QueryOrScheduleLiveMaterialPreview,
             py::arg("resource_key"), py::arg("mat_file_path"), py::arg("live_material"), py::arg("authoring") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Zero-JSON live material preview scheduling directly from InxMaterial.")
        .def("query_or_schedule_mesh_preview", &Infernux::QueryOrScheduleMeshPreview, py::arg("resource_key"),
             py::arg("mesh_file_path"), py::arg("file_mtime_hint") = 0, py::call_guard<py::gil_scoped_release>(),
             "Combined query + schedule for mesh/model preview. Returns ImGui texture id.")
        .def("pump_preview_tasks", &Infernux::PumpPreviewTasks, py::call_guard<py::gil_scoped_release>(),
             "Pump completed preview work and submit texture upload tickets")
        .def("poll_gpu_completions", &Infernux::PollGpuCompletions, py::call_guard<py::gil_scoped_release>(),
             "Poll asynchronous GPU completion without waiting for a queue or device")
        .def("get_material_preview_texture_id", &Infernux::GetMaterialPreviewTextureId, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(),
             "Get texture id for material preview (stale-return for anti-flicker)")
        .def("is_material_preview_ready", &Infernux::IsMaterialPreviewReady, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(),
             "Check whether a material preview matches its latest requested generation")
        .def_property_readonly(
            "preview_task_snapshots",
            [](const Infernux &self) {
                py::list result;
                for (const auto &snapshot : self.GetPreviewTaskSnapshots()) {
                    py::dict item;
                    item["kind"] = snapshot.kind;
                    item["resource_key"] = snapshot.resourceKey;
                    item["texture_name"] = snapshot.textureName;
                    item["generation"] = snapshot.generation;
                    item["ready_generation"] = snapshot.readyGeneration;
                    item["pending_upload_version"] = snapshot.pendingUploadVersion;
                    item["pending_preview_generation"] = snapshot.pendingPreviewGeneration;
                    item["published_upload_version"] = snapshot.publishedUploadVersion;
                    item["failed_upload_version"] = snapshot.failedUploadVersion;
                    item["texture_id"] = snapshot.textureId;
                    item["in_flight"] = snapshot.inFlight;
                    item["authoring"] = snapshot.authoring;
                    item["has_render_ticket"] = snapshot.hasRenderTicket;
                    item["render_ticket_done"] = snapshot.renderTicketDone;
                    item["pending_width"] = snapshot.pendingWidth;
                    item["pending_height"] = snapshot.pendingHeight;
                    item["ready_width"] = snapshot.readyWidth;
                    item["ready_height"] = snapshot.readyHeight;
                    item["pixel_generation"] = snapshot.pixelGeneration;
                    item["pixel_hash"] = snapshot.pixelHash;
                    item["non_transparent_pixel_count"] = snapshot.nonTransparentPixelCount;
                    item["min_rgb"] = snapshot.minRgb;
                    item["max_rgb"] = snapshot.maxRgb;
                    item["imgui_draw_command_count"] = snapshot.imguiDrawCommandCount;
                    result.append(std::move(item));
                }
                return result;
            },
            "Read-only diagnostics for active material, texture, and mesh preview tasks")
        .def("render_model_animation_preview", &Infernux::RenderModelAnimationPreview, py::arg("mesh"), py::arg("take"),
             py::arg("seconds"), py::arg("size") = 256, py::arg("dependency_revision") = 0,
             py::call_guard<py::gil_scoped_release>(),
             "Render published skeletal animation to an isolated GPU preview; does not change the scene.")
        .def("render_timeline_cube_preview", &Infernux::RenderTimelineCubePreview, py::arg("px"), py::arg("py"),
             py::arg("pz"), py::arg("rx"), py::arg("ry"), py::arg("rz"), py::arg("sx"), py::arg("sy"), py::arg("sz"),
             py::arg("cam_yaw"), py::arg("cam_pitch"), py::arg("cam_distance"), py::arg("size") = 192,
             py::call_guard<py::gil_scoped_release>(),
             "Render a cube on a grid floor with the given transform (rotation in degrees), viewed by an orbit "
             "camera (yaw/pitch radians, distance=zoom), using the real engine renderer; returns an ImGui texture id "
             "(cached + throttled).")
        .def("get_texture_preview_texture_id", &Infernux::GetTexturePreviewTextureId, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(),
             "Get texture id for texture preview (stale-return for anti-flicker)")
        .def("get_mesh_preview_texture_id", &Infernux::GetMeshPreviewTextureId, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(),
             "Get uploaded mesh preview texture id without scheduling an import")
        .def("get_texture_preview_size", &Infernux::GetTexturePreviewSize, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(), "Get texture preview dimensions (stale-return for anti-flicker)")
        .def("invalidate_material_preview_task", &Infernux::InvalidateMaterialPreviewTask, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(), "Invalidate one material preview task/cache entry")
        .def("invalidate_texture_preview_task", &Infernux::InvalidateTexturePreviewTask, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(), "Invalidate one texture preview task/cache entry")
        .def("release_texture_preview_task", &Infernux::ReleaseTexturePreviewTask, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(), "Retire texture preview data and pending publications")
        .def("release_preview_authoring", &Infernux::ReleasePreviewAuthoring, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(),
             "Release Inspector ownership while keeping the shared preview visible")
        .def("release_material_preview_task", &Infernux::ReleaseMaterialPreviewTask, py::arg("resource_key"),
             py::call_guard<py::gil_scoped_release>(), "Retire material preview data and pending publications")
        .def("release_asset_preview_tasks", &Infernux::ReleaseAssetPreviewTasks, py::arg("asset_path"),
             py::call_guard<py::gil_scoped_release>(),
             "Retire previews for a deleted source path and its embedded products")
        .def("query_or_schedule_texture_preview", &Infernux::QueryOrScheduleTexturePreview, py::arg("resource_key"),
             py::arg("texture_file_path"), py::arg("content_stamp_hint"), py::arg("nearest") = false,
             py::arg("srgb") = false, py::arg("max_size") = 2048, py::arg("texture_format") = "auto",
             py::arg("texture_type") = "default", py::arg("authoring") = false, py::arg("pump") = true,
             py::arg("use_imported_texture") = true, py::call_guard<py::gil_scoped_release>(),
             "Combined pump + query + schedule for texture preview. Returns (tex_id, width, height). C++ manages "
             "caching via a shared generation counter.")
        .def(
            "schedule_texture_preview_from_memory",
            [](Infernux &self, const std::string &resourceKey, const py::buffer &imageData, uint64_t stamp,
               bool nearest) {
                const py::buffer_info info = imageData.request();
                if (info.ndim != 1 || info.itemsize != 1 || info.strides[0] != 1)
                    throw std::invalid_argument("encoded image data must be a contiguous one-dimensional byte buffer");
                const auto *begin = static_cast<const unsigned char *>(info.ptr);
                std::vector<unsigned char> owned(begin, begin + info.size);
                py::gil_scoped_release release;
                return self.ScheduleTexturePreviewFromMemory(resourceKey, std::move(owned), stamp, nearest);
            },
            py::arg("resource_key"), py::arg("image_data"), py::arg("stamp"), py::arg("nearest") = false,
            "Schedule texture preview from an encoded in-memory image buffer (JPEG/PNG/etc.)")
        // ========================================================================
        // Scene Render Target API - for offscreen scene rendering to ImGui
        // ========================================================================
        .def("_begin_editor_play_presentation",
             [](Infernux &self) { RequireRenderer(self).BeginEditorPlayPresentation(); })
        .def("_end_editor_play_presentation", [](Infernux &self) { RequireRenderer(self).EndEditorPlayPresentation(); })
        .def("_editor_scene_presentation",
             [](Infernux &self) { return RequireRenderer(self).GetEditorScenePresentation(); })
        .def(
            "get_scene_texture_id",
            [](Infernux &self) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetSceneTextureId() : 0;
            },
            "Get scene render target texture ID for ImGui display")
        .def(
            "wait_for_gpu_idle",
            [](Infernux &self) {
                auto *r = self.GetRenderer();
                if (r)
                    r->WaitForGpuIdle();
            },
            "Drain pending GPU work before destructive scene replacement")
        .def("_retire_active_scene_views",
             [](Infernux &self) { RequireRenderer(self).RetireActiveSceneViews(); })
        .def("_get_scene_view_error",
             [](Infernux &self) { return RequireRenderer(self).GetSceneViewError(); })
        .def("_prefetch_mesh_materials",
             [](Infernux &self, const std::vector<std::shared_ptr<InxMaterial>> &materials) {
                 RequireRenderer(self).PrefetchMeshMaterials(materials);
             },
             py::arg("materials"), py::call_guard<py::gil_scoped_release>())
        .def("_prefetch_meshes",
             [](Infernux &self, const std::vector<std::string> &guids) { RequireRenderer(self).PrefetchMeshes(guids); },
             py::arg("guids"), py::call_guard<py::gil_scoped_release>())
        .def(
            "_prepare_scene_render_assets",
            [](Infernux &self, uint64_t worldId, bool waitForMeshUploads) {
                auto *world = worldId ? SceneManager::Instance().FindRuntimeWorld(worldId) : nullptr;
                if (worldId && !world)
                    throw std::invalid_argument("Cannot prepare render assets for an unknown World");
                const WorldExecutionScope scope(world);
                RequireRenderer(self).PrepareSceneAssets(waitForMeshUploads);
            },
            py::arg("world_id") = 0, py::arg("wait_for_mesh_uploads") = true, py::call_guard<py::gil_scoped_release>())
        .def(
            "_prepare_authoring_screen_materials",
            [](Infernux &self, const std::vector<std::pair<std::string, uint64_t>> &sources) {
                std::vector<UIShaderMaterialBinding> materials;
                materials.reserve(sources.size());
                for (const auto &[guid, generation] : sources)
                    materials.push_back({guid, generation, guid});
                RequireRenderer(self).SetAuthoringScreenMaterials(std::move(materials));
            },
            py::arg("sources"))
        .def(
            "_warm_ui_materials",
            [](Infernux &self, const std::vector<std::pair<std::string, uint64_t>> &screenSources,
               const std::vector<std::pair<std::string, uint64_t>> &worldSources) {
                std::vector<UIShaderMaterialBinding> screenMaterials;
                screenMaterials.reserve(screenSources.size());
                for (const auto &[guid, generation] : screenSources)
                    screenMaterials.push_back({guid, generation, guid});
                std::vector<UIShaderMaterialBinding> worldMaterials;
                worldMaterials.reserve(worldSources.size());
                for (const auto &[guid, generation] : worldSources)
                    worldMaterials.push_back({guid, generation, guid});
                py::gil_scoped_release release;
                RequireRenderer(self).WarmUIMaterials(screenMaterials, worldMaterials);
            },
            py::arg("screen_sources"), py::arg("world_sources"))
        .def(
            "_prepare_scene_material_textures",
            [](Infernux &self, const std::vector<std::string> &guids, bool wait) {
                return RequireRenderer(self).PrepareSceneMaterialTextures(guids, wait);
            },
            py::arg("guids"), py::arg("wait"), py::call_guard<py::gil_scoped_release>())
        .def("_queue_scene_material_assets",
             [](Infernux &self, const std::vector<std::string> &guids) {
                 RequireRenderer(self).QueueSceneMaterialAssets(guids);
             },
             py::arg("material_guids"), py::call_guard<py::gil_scoped_release>())
        .def(
            "resize_scene_render_target",
            [](Infernux &self, uint32_t width, uint32_t height) {
                auto *r = self.GetRenderer();
                if (r)
                    r->ResizeSceneRenderTarget(width, height);
            },
            py::arg("width"), py::arg("height"), "Resize the scene render target to match viewport size")
        .def(
            "invalidate_temporal_history",
            [](Infernux &self, bool sceneView, bool gameView) {
                auto *renderer = self.GetRenderer();
                if (renderer)
                    renderer->InvalidateTemporalHistory(sceneView, gameView);
            },
            py::arg("scene_view") = true, py::arg("game_view") = true,
            "Invalidate accumulated temporal effect history for the selected render views")
        // ========================================================================
        // Game Camera Render Target API - for Game View panel
        // ========================================================================
        .def(
            "get_game_texture_id",
            [](Infernux &self) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetGameTextureId() : 0;
            },
            "Get game render target texture ID for ImGui display")
        .def(
            "get_game_live_texture_id",
            [](Infernux &self) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetGameLiveTextureId() : 0;
            },
            "Get zero-lag same-submission live game render target texture ID for ImGui display")
        .def(
            "request_render_target_readback",
            [](Infernux &self, bool gameView) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("GPU image readback requires graphical renderer initialization");
                return renderer->RequestRenderTargetReadback(gameView);
            },
            py::arg("game_view") = true, "Asynchronously read the most recently submitted scene or game render target")
        .def(
            "request_imgui_texture_readback",
            [](Infernux &self, const std::string &name) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("GUI texture readback requires graphical renderer initialization");
                return renderer->RequestImGuiTextureReadback(name);
            },
            py::arg("name"), "Explicitly read a resident GUI texture; ordinary preview display performs no CPU copy")
        .def(
            "request_capture",
            [](Infernux &self, const std::string &source, const std::string &outputPath, uint64_t cameraComponentId) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Capture requires graphical renderer initialization");
                CaptureSource captureSource;
                if (source == "scene")
                    captureSource = CaptureSource::Scene;
                else if (source == "game")
                    captureSource = CaptureSource::Game;
                else if (source == "editor")
                    captureSource = CaptureSource::Editor;
                else if (source == "camera")
                    captureSource = CaptureSource::Camera;
                else
                    throw std::invalid_argument("Capture source must be 'scene', 'game', 'editor', or 'camera'");
                return renderer->RequestCapture(captureSource, outputPath, cameraComponentId);
            },
            py::arg("source"), py::arg("output_path"), py::arg("camera_component_id") = 0,
            "Capture an engine-owned Scene, Game, or complete Editor render target without reading desktop pixels")
        .def(
            "query_capture",
            [](Infernux &self, uint64_t captureId) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Capture requires graphical renderer initialization");
                const CaptureSnapshot value = renderer->QueryCapture(captureId);
                py::dict result;
                result["capture_id"] = value.id;
                result["source"] = CaptureSourceName(value.source);
                result["pixel_origin"] = "engine_render_target";
                result["status"] = CaptureStatusName(value.status);
                result["source_generation"] = value.sourceGeneration;
                result["render_view_id"] = value.view.id;
                result["source_render_view_id"] = value.view.source;
                result["device_id"] = value.view.device;
                result["engine_frame"] = value.engineFrame;
                result["width"] = value.width;
                result["height"] = value.height;
                result["output_path"] = value.outputPath;
                result["error"] = value.error;
                return result;
            },
            py::arg("capture_id"), "Return status and metadata for an engine capture request")
        .def(
            "set_capture_completion_callback",
            [](Infernux &self, py::object callback) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Capture callbacks require graphical renderer initialization");
                if (callback.is_none()) {
                    renderer->SetCaptureCompletionCallback({});
                } else {
                    auto fn = std::make_shared<PythonCallback>(py::cast<py::function>(callback));
                    renderer->SetCaptureCompletionCallback([fn](uint64_t captureId) {
                        py::gil_scoped_acquire gil;
                        try {
                            fn->function(captureId);
                        } catch (const py::error_already_set &e) {
                            LogPythonFrameCallbackError("capture completion", e);
                        }
                    });
                }
            },
            py::arg("callback"))
        .def(
            "cancel_capture",
            [](Infernux &self, uint64_t captureId) {
                auto *renderer = self.GetRenderer();
                return renderer && renderer->CancelCapture(captureId);
            },
            py::arg("capture_id"), "Cancel an unfinished engine capture request")
        .def(
            "open_url",
            [](Infernux &, const std::string &url) {
                if (!SDL_OpenURL(url.c_str()))
                    throw std::runtime_error(std::string("SDL_OpenURL failed: ") + SDL_GetError());
                return true;
            },
            py::arg("url"), "Open a canonical URL through the active platform handler")
        .def(
            "resize_game_render_target",
            [](Infernux &self, uint32_t width, uint32_t height, bool pointFilter) {
                auto *r = self.GetRenderer();
                if (r)
                    r->ResizeGameRenderTarget(width, height,
                                              pointFilter ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear);
            },
            py::arg("width"), py::arg("height"), py::arg("point_filter") = false,
            "Resize the game render target and select its presentation sampler")
        .def(
            "get_game_render_target_generation",
            [](Infernux &self) -> uint64_t {
                auto *r = self.GetRenderer();
                return r ? r->GetGameRenderTargetGeneration() : 0;
            },
            "Return the monotonic generation of the native Game render target")
        .def(
            "set_game_camera_enabled",
            [](Infernux &self, bool enabled) { RequireRenderer(self).SetGameCameraEnabled(enabled); },
            py::arg("enabled"), "Enable/disable game camera rendering")
        .def(
            "set_scene_view_visible",
            [](Infernux &self, bool visible) { RequireRenderer(self).SetSceneViewVisible(visible); },
            py::arg("visible"), "Enable/disable scene view rendering")
        .def(
            "_scene_camera_preview",
            [](Infernux &self, uint64_t cameraId, const RenderGraphDescription *description) {
                return RequireRenderer(self).RequestSceneCameraPreview(cameraId, description);
            },
            py::arg("camera_id"), py::arg("description") = nullptr)
        .def(
            "set_gui_player_mode",
            [](Infernux &self, bool enabled) { RequireRenderer(self).SetGUIPlayerMode(enabled); }, py::arg("enabled"),
            "Skip DockSpace/layout overhead in standalone player mode")
        .def(
            "is_game_camera_enabled",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsGameCameraEnabled();
            },
            "Check if game camera rendering is enabled")
        .def(
            "get_last_game_render_ms",
            [](Infernux &self) -> double {
                auto *r = self.GetRenderer();
                return r ? r->GetLastGameRenderMs() : 0.0;
            },
            "Get last frame's game view render time (CPU command recording) in ms, excluding editor panels")
        .def(
            "get_game_only_frame_ms",
            [](Infernux &self) -> double {
                auto *r = self.GetRenderer();
                return r ? r->GetGameOnlyFrameMs() : 0.0;
            },
            "Get game-only frame cost in ms (SceneUpdate + PrepareFrame + GameRender), excluding editor panels")
        .def(
            "get_scene_update_ms",
            [](Infernux &self) -> double {
                auto *r = self.GetRenderer();
                return r ? r->GetSceneUpdateMs() : 0.0;
            },
            "Get SceneManager::Update + LateUpdate time in ms")
        .def(
            "get_gui_build_ms",
            [](Infernux &self) -> double {
                auto *r = self.GetRenderer();
                return r ? r->GetGuiBuildMs() : 0.0;
            },
            "Get GUI::BuildFrame (all ImGui panels) time in ms")
        .def(
            "get_prepare_frame_ms",
            [](Infernux &self) -> double {
                auto *r = self.GetRenderer();
                return r ? r->GetPrepareFrameMs() : 0.0;
            },
            "Get PrepareFrame (collect/cull renderables) time in ms")
        .def(
            "get_shader_time_seconds",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                return r ? r->GetShaderTimeSeconds() : 0.0f;
            },
            "Get the exact time uploaded to the global shader _Time.x value")
        .def(
            "get_screen_ui_renderer",
            [](Infernux &self) -> InxScreenUIRenderer * {
                auto *r = self.GetRenderer();
                return r ? r->GetScreenUIRenderer() : nullptr;
            },
            py::return_value_policy::reference,
            "Get the screen UI renderer for GPU-based 2D screen-space UI (returns None before game RT init)")
        // ========================================================================
        // MSAA Configuration
        // ========================================================================
        .def(
            "set_msaa_samples",
            [](Infernux &self, int samples) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetMsaaSamples(samples);
            },
            py::arg("samples"), "Set MSAA sample count (1=off, 2, 4, 8) for both scene and game render targets")
        .def(
            "get_msaa_samples",
            [](Infernux &self) -> int {
                auto *r = self.GetRenderer();
                return r ? r->GetMsaaSamples() : 4;
            },
            "Get current MSAA sample count (1=off)")
        .def_property_readonly(
            "msaa_state",
            [](const Infernux &self) {
                const auto *renderer = self.GetRenderer();
                const MsaaStateSnapshot snapshot = renderer ? renderer->GetMsaaStateSnapshot() : MsaaStateSnapshot{};
                py::list supportedSamples;
                for (const int samples : {1, 2, 4, 8}) {
                    if ((snapshot.supportedSampleMask & static_cast<uint32_t>(samples)) != 0)
                        supportedSamples.append(samples);
                }
                py::dict result;
                result["active_samples"] = snapshot.activeSamples;
                result["scene_requested_samples"] = snapshot.sceneRequestedSamples;
                result["game_requested_samples"] = snapshot.gameRequestedSamples;
                result["supported_samples"] = std::move(supportedSamples);
                result["request_conflict"] = snapshot.requestConflict;
                result["scene_target_aligned"] = snapshot.sceneTargetAligned;
                result["game_target_aligned"] = snapshot.gameTargetAligned;
                result["material_pipelines_aligned"] = snapshot.materialPipelinesAligned;
                result["scene_msaa_color_bytes"] = snapshot.sceneMsaaColorBytes;
                result["game_msaa_color_bytes"] = snapshot.gameMsaaColorBytes;
                result["reconfiguration_count"] = snapshot.reconfigurationCount;
                result["rejected_request_count"] = snapshot.rejectedRequestCount;
                return result;
            },
            "Validated MSAA requests, device support, resource alignment, and reconfiguration counters")
        // ========================================================================
        // Present Mode
        // ========================================================================
        .def(
            "set_present_mode", [](Infernux &self, int mode) { RequireRenderer(self).SetPresentMode(mode); },
            py::arg("mode"), "Set present mode: 0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED")
        .def(
            "get_present_mode",
            [](Infernux &self) -> int {
                auto *r = self.GetRenderer();
                return r ? r->GetPresentMode() : 1;
            },
            "Get current present mode (0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED)")
        .def(
            "set_v_sync_count", [](Infernux &self, int count) { RequireRenderer(self).SetVSyncCount(count); },
            py::arg("count"))
        .def("get_v_sync_count", [](Infernux &self) { return RequireRenderer(self).GetVSyncCount(); })
        // ========================================================================
        // Editor Power-Save / Idle Mode
        // ========================================================================
        .def(
            "set_editor_idle_enabled",
            [](Infernux &self, bool enabled) { RequireRenderer(self).SetEditorIdleEnabled(enabled); },
            py::arg("enabled"), "Enable/disable editor idle mode (reduced FPS when no input)")
        .def(
            "is_editor_idle_enabled",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsEditorIdleEnabled();
            },
            "Check if editor idle mode is enabled")
        .def(
            "set_editor_idle_fps", [](Infernux &self, float fps) { RequireRenderer(self).SetEditorIdleFps(fps); },
            py::arg("fps"), "Set idle-mode target FPS (e.g. 10). 0 disables idling.")
        .def(
            "get_editor_idle_fps",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                return r ? r->GetEditorIdleFps() : 0.0f;
            },
            "Get idle-mode target FPS")
        .def(
            "is_editor_idling",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsEditorIdling();
            },
            "Check if editor is currently in idle (reduced FPS) state")
        .def(
            "request_full_speed_frame",
            [](Infernux &self) {
                auto *r = self.GetRenderer();
                if (r)
                    r->RequestFullSpeedFrame();
            },
            "Force full-speed rendering for the next few frames")
        .def(
            "request_editor_wake",
            [](Infernux &self) {
                auto *r = self.GetRenderer();
                if (r)
                    r->RequestExternalWake();
            },
            "Wake the editor event loop from a background service")
        .def(
            "set_editor_fps_cap", [](Infernux &self, float fps) { RequireRenderer(self).SetEditorFpsCap(fps); },
            py::arg("fps"), "Set editor-mode FPS cap (e.g. 60). 0 = uncapped. Only applies outside play mode.")
        .def(
            "get_editor_fps_cap",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                return r ? r->GetEditorFpsCap() : 0.0f;
            },
            "Get editor-mode FPS cap")
        .def(
            "set_play_fps_cap", [](Infernux &self, float fps) { RequireRenderer(self).SetPlayFpsCap(fps); },
            py::arg("fps"), "Set play/player-mode FPS cap. 0 = uncapped.")
        .def(
            "get_play_fps_cap",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                return r ? r->GetPlayFpsCap() : 0.0f;
            },
            "Get play/player-mode FPS cap")
        .def(
            "set_play_mode_rendering",
            [](Infernux &self, bool play) {
                // Shared play-mode lifecycle notifies Headless too; only
                // graphical hosts have presentation pacing to configure.
                if (self.GetRuntimeMode() == RuntimeMode::Graphical)
                    RequireRenderer(self).SetPlayModeRendering(play);
            },
            py::arg("play"), "Enable/disable play-mode rendering (optional explicit FPS cap, no idle)")
        .def(
            "is_play_mode_rendering",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsPlayModeRendering();
            },
            "Check if renderer is in play-mode")
        // Material Pipeline API - for refreshing material shaders at runtime
        // ========================================================================
        .def("refresh_material_pipeline", &Infernux::RefreshMaterialPipeline, py::arg("material"),
             "Refresh a material's rendering pipeline by reloading its shaders")
        .def(
            "remove_material_pipeline",
            [](Infernux &self, const std::string &materialName) {
                auto *r = self.GetRenderer();
                if (r)
                    r->RemoveMaterialPipeline(materialName);
            },
            py::arg("material_name"), "Remove pipeline render data for a deleted material (releases GPU resources)")
        // ========================================================================
        // Render Pipeline API - for custom Python render pipelines (SRP)
        // ========================================================================
        .def(
            "set_render_pipeline",
            [](Infernux &self, py::object pipeline) {
                auto *r = &RequireRenderer(self);
                if (pipeline.is_none()) {
                    r->SetRenderPipeline(nullptr);
                } else {
                    if (!py::isinstance<RenderPipelineCallback>(pipeline))
                        pipeline = py::module_::import("infernux.renderstack._native_pipeline")
                                       .attr("NativeRenderPipeline")(std::move(pipeline));
                    r->SetRenderPipeline(RetainPythonRenderable<RenderPipelineCallback>(std::move(pipeline)));
                }
            },
            py::arg("pipeline"),
            "Set a custom RenderPipelineCallback to control rendering from Python. Pass None to revert to default.")
        // ========================================================================
        // Render Graph API
        // ========================================================================
        .def(
            "get_scene_render_graph",
            [](Infernux &self) -> SceneRenderGraph * {
                auto *r = self.GetRenderer();
                return r ? r->GetSceneRenderGraph() : nullptr;
            },
            py::return_value_policy::reference, "Get the scene render graph for pass configuration")
        .def(
            "get_camera_render_graph",
            [](Infernux &self, uint64_t cameraComponentId) -> SceneRenderGraph * {
                auto *renderer = self.GetRenderer();
                return renderer ? renderer->GetCameraRenderGraph(cameraComponentId) : nullptr;
            },
            py::arg("camera_component_id") = 0, py::return_value_policy::reference);

    infernux_binding::BindInfernuxEditorAndUIMethods(infernuxClass);
    infernux_binding::BindInfernuxParticleMethods(infernuxClass);

    // ── Logging bridge: let Python write to the C++ InxLog (engine.log) ──
    m.def(
        "inflog_warn", [](const std::string &msg) { INXLOG_WARN(msg); }, py::arg("msg"),
        "Write a WARN-level message to the engine log.");

    m.def(
        "inflog_internal", [](const std::string &msg) { INXLOG_INFO_INTERNAL(msg); }, py::arg("msg"),
        "Write an internal INFO-level message to the engine log without surfacing it in the editor console.");

    m.def(
        "inflog_debug_internal", [](const std::string &msg) { INXLOG_DEBUG_INTERNAL(msg); }, py::arg("msg"),
        "Write a debug-only internal message; release builds filter it before formatting or output.");

    m.def(
        "_show_native_file_dialog",
        [](const std::string &kind, const std::string &title, const std::string &defaultLocation,
           const std::vector<std::pair<std::string, std::string>> &filters) {
            NativeFileDialogKind nativeKind;
            if (kind == "open_file")
                nativeKind = NativeFileDialogKind::OpenFile;
            else if (kind == "save_file")
                nativeKind = NativeFileDialogKind::SaveFile;
            else if (kind == "open_folder")
                nativeKind = NativeFileDialogKind::OpenFolder;
            else
                throw py::value_error("Unknown native file dialog kind: " + kind);

            std::vector<NativeFileDialogFilter> nativeFilters;
            nativeFilters.reserve(filters.size());
            for (const auto &[name, pattern] : filters)
                nativeFilters.push_back({name, pattern});

            NativeFileDialogResult result;
            {
                py::gil_scoped_release release;
                result = ShowNativeFileDialog(nativeKind, title, defaultLocation, nativeFilters);
            }
            py::dict payload;
            payload["accepted"] = result.accepted;
            payload["cancelled"] = result.cancelled;
            payload["path"] = result.path;
            payload["error"] = result.error;
            payload["selected_filter"] = result.selectedFilter;
            return payload;
        },
        py::arg("kind"), py::arg("title"), py::arg("default_location") = "",
        py::arg("filters") = std::vector<std::pair<std::string, std::string>>{},
        "Show one modal system file dialog through SDL's platform backend.");

    infernux_binding::BindInfernuxGizmoGeometryHelpers(m);
}
