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

namespace
{

InxRenderer &RequireRenderer(Infernux &engine)
{
    auto *renderer = engine.GetRenderer();
    if (!renderer)
        throw std::logic_error("Renderer configuration requires an initialized graphical Engine");
    return *renderer;
}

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
    // error_already_set has already fetched and cleared the Python error
    // indicator. Never restore it here: these callbacks run every frame, and
    // leaving PyErr set poisons every later callback while the native render
    // loop continues, stranding deferred tasks and MCP main-thread commands.
    INXLOG_ERROR("[PythonFrameCallback] {} failed: {}", callbackName, error.what());
}

particle::ParticleSortMode DecodeParticleSortMode(const std::string &value)
{
    if (value == "none")
        return particle::ParticleSortMode::None;
    if (value == "back_to_front")
        return particle::ParticleSortMode::BackToFront;
    if (value == "front_to_back")
        return particle::ParticleSortMode::FrontToBack;
    throw std::invalid_argument("GPU particle output sort_mode must be 'none', 'back_to_front', or 'front_to_back'");
}

particle::GpuParticleBoundsMode DecodeParticleBoundsMode(const std::string &value)
{
    if (value == "automatic")
        return particle::GpuParticleBoundsMode::Automatic;
    if (value == "manual")
        return particle::GpuParticleBoundsMode::Manual;
    throw std::invalid_argument("GPU particle bounds_mode must be 'automatic' or 'manual'");
}

particle::GpuParticleOffscreenPolicy DecodeParticleOffscreenPolicy(const std::string &value)
{
    if (value == "always_simulate")
        return particle::GpuParticleOffscreenPolicy::AlwaysSimulate;
    if (value == "pause_when_offscreen")
        return particle::GpuParticleOffscreenPolicy::PauseWhenOffscreen;
    throw std::invalid_argument("GPU particle offscreen_policy must be 'always_simulate' or 'pause_when_offscreen'");
}

std::array<float, 3> DecodeParticleBoundsVector(const py::handle &value, const char *label)
{
    if (!py::isinstance<py::sequence>(value) || py::isinstance<py::str>(value))
        throw std::invalid_argument(std::string(label) + " must be a three-value sequence");
    const py::sequence sequence = py::reinterpret_borrow<py::sequence>(value);
    if (sequence.size() != 3)
        throw std::invalid_argument(std::string(label) + " must contain exactly three values");
    std::array<float, 3> result{};
    for (size_t axis = 0; axis < result.size(); ++axis) {
        result[axis] = py::cast<float>(sequence[axis]);
        if (!std::isfinite(result[axis]))
            throw std::invalid_argument(std::string(label) + " values must be finite");
    }
    return result;
}

const char *ParticleSortModeName(particle::ParticleSortMode value)
{
    switch (value) {
    case particle::ParticleSortMode::None:
        return "none";
    case particle::ParticleSortMode::BackToFront:
        return "back_to_front";
    case particle::ParticleSortMode::FrontToBack:
        return "front_to_back";
    }
    return "none";
}

ShaderTargetCode DecodeParticleStage(const py::handle &value, const char *stage)
{
    return particle::DecodeParticleComputeStage(py::cast<std::string>(value), ShaderCodeTarget::SpirV, stage);
}

particle::GpuParticleEmitterProgram DecodeGpuParticleProgram(const py::dict &value)
{
    for (const char *field :
         {"id", "graph_instance_id", "graph_emitter_index", "owner_object_id", "owner_layer_mask", "artifact_revision",
          "stable_id", "capacity", "state_stride", "event_type_count", "collision_enabled", "parameter_words",
          "continuation", "update_render_fusion", "stages", "outputs"}) {
        if (!value.contains(field))
            throw std::invalid_argument(std::string("GPU particle program is missing ") + field);
    }

    particle::GpuParticleEmitterProgram program;
    program.id = py::cast<uint64_t>(value["id"]);
    program.graphInstanceId = py::cast<uint64_t>(value["graph_instance_id"]);
    program.graphEmitterIndex = py::cast<uint32_t>(value["graph_emitter_index"]);
    program.ownerObjectId = py::cast<uint64_t>(value["owner_object_id"]);
    program.ownerLayerMask = py::cast<uint32_t>(value["owner_layer_mask"]);
    program.artifactRevision = py::cast<uint64_t>(value["artifact_revision"]);
    program.stableId = py::cast<std::string>(value["stable_id"]);
    program.capacity = py::cast<uint32_t>(value["capacity"]);
    program.stateStride = py::cast<uint32_t>(value["state_stride"]);
    program.eventTypeCount = py::cast<uint32_t>(value["event_type_count"]);
    program.collisionEnabled = py::cast<bool>(value["collision_enabled"]);
    program.parameterWords = py::cast<std::vector<uint32_t>>(value["parameter_words"]);
    if (program.parameterWords.size() % 4 != 0)
        throw std::invalid_argument("GPU particle parameter words must contain complete uvec4 slots");
    if (!value["continuation"].is_none()) {
        if (!py::isinstance<py::dict>(value["continuation"]))
            throw std::invalid_argument("GPU particle continuation must be a dictionary or None");
        const py::dict continuation = py::cast<py::dict>(value["continuation"]);
        for (const char *field :
             {"capacity", "record_stride", "lane_count", "join_count", "prepare", "classify", "dispatch"}) {
            if (!continuation.contains(field))
                throw std::invalid_argument(std::string("GPU particle continuation is missing ") + field);
        }
        if (py::len(continuation) != 7)
            throw std::invalid_argument("GPU particle continuation contains unknown fields");
        program.continuationCapacity = py::cast<uint32_t>(continuation["capacity"]);
        program.continuationRecordStride = py::cast<uint32_t>(continuation["record_stride"]);
        program.continuationLaneCount = py::cast<uint32_t>(continuation["lane_count"]);
        program.continuationJoinCount = py::cast<uint32_t>(continuation["join_count"]);
        const auto decode = [&](const char *stage) {
            return std::make_shared<const ShaderTargetCode>(DecodeParticleStage(continuation[stage], stage));
        };
        program.continuationProgram = {decode("prepare"), decode("classify"), decode("dispatch")};
    }
    if (value.contains("preserve_state"))
        program.preserveState = py::cast<bool>(value["preserve_state"]);
    if (value.contains("migration") && !value["migration"].is_none()) {
        const py::dict migration = py::cast<py::dict>(value["migration"]);
        for (const char *field : {"source_stride", "destination_stride", "copy_ranges", "default_state_words"}) {
            if (!migration.contains(field))
                throw std::invalid_argument(std::string("GPU particle migration is missing ") + field);
        }
        particle::GpuParticleEmitterProgram::StateMigration decoded;
        decoded.sourceStride = py::cast<uint32_t>(migration["source_stride"]);
        decoded.destinationStride = py::cast<uint32_t>(migration["destination_stride"]);
        decoded.defaultStateWords = py::cast<std::vector<uint32_t>>(migration["default_state_words"]);
        const py::sequence ranges = py::cast<py::sequence>(migration["copy_ranges"]);
        decoded.copyRanges.reserve(ranges.size());
        for (const py::handle item : ranges) {
            if (!py::isinstance<py::dict>(item))
                throw std::invalid_argument("GPU particle migration copy ranges must contain dictionaries");
            const py::dict range = py::reinterpret_borrow<py::dict>(item);
            for (const char *field : {"source_offset", "destination_offset", "byte_size"}) {
                if (!range.contains(field))
                    throw std::invalid_argument(std::string("GPU particle migration range is missing ") + field);
            }
            const uint32_t sourceOffset = py::cast<uint32_t>(range["source_offset"]);
            const uint32_t destinationOffset = py::cast<uint32_t>(range["destination_offset"]);
            const uint32_t byteSize = py::cast<uint32_t>(range["byte_size"]);
            if (sourceOffset % sizeof(uint32_t) != 0 || destinationOffset % sizeof(uint32_t) != 0 || byteSize == 0 ||
                byteSize % sizeof(uint32_t) != 0)
                throw std::invalid_argument("GPU particle migration range must be uint32 aligned");
            constexpr uint32_t wordSize = static_cast<uint32_t>(sizeof(uint32_t));
            decoded.copyRanges.push_back(
                {sourceOffset / wordSize, destinationOffset / wordSize, byteSize / wordSize, 0});
        }
        program.migration = std::move(decoded);
    }

    if (value.contains("data_interface_layout") && !value["data_interface_layout"].is_none()) {
        const py::dict layout = py::cast<py::dict>(value["data_interface_layout"]);
        for (const char *field : {"metadata_binding", "mesh_interfaces"}) {
            if (!layout.contains(field))
                throw std::invalid_argument(std::string("GPU data interface layout is missing ") + field);
        }
        const py::sequence meshInterfaces = py::cast<py::sequence>(layout["mesh_interfaces"]);
        program.meshInterfaces.reserve(meshInterfaces.size());
        for (const py::handle item : meshInterfaces) {
            if (!py::isinstance<py::dict>(item))
                throw std::invalid_argument("GPU Mesh Data layout must contain dictionaries");
            const py::dict mesh = py::reinterpret_borrow<py::dict>(item);
            for (const char *field :
                 {"stable_id", "interface_index", "metadata_offset", "vertex_binding", "triangle_binding",
                  "influence_binding", "palette_binding", "source_kind", "space", "mesh_to_space", "native"}) {
                if (!mesh.contains(field))
                    throw std::invalid_argument(std::string("GPU Mesh Data binding is missing ") + field);
            }
            particle::GpuParticleMeshInterfaceProgram decoded;
            decoded.stableId = py::cast<std::string>(mesh["stable_id"]);
            decoded.interfaceIndex = py::cast<uint32_t>(mesh["interface_index"]);
            decoded.metadataOffsetWords = py::cast<uint32_t>(mesh["metadata_offset"]);
            decoded.vertexBinding = py::cast<uint32_t>(mesh["vertex_binding"]);
            decoded.triangleBinding = py::cast<uint32_t>(mesh["triangle_binding"]);
            decoded.influenceBinding = py::cast<uint32_t>(mesh["influence_binding"]);
            decoded.paletteBinding = py::cast<uint32_t>(mesh["palette_binding"]);
            const std::string space = py::cast<std::string>(mesh["space"]);
            const auto meshToSpace = py::cast<std::vector<float>>(mesh["mesh_to_space"]);
            if (decoded.stableId.empty() || (space != "world" && space != "emitter_local") ||
                meshToSpace.size() != decoded.meshToSpace.size() ||
                !std::all_of(meshToSpace.begin(), meshToSpace.end(), [](float value) { return std::isfinite(value); }))
                throw std::invalid_argument("GPU Mesh Data identity, space, and transform must be valid");
            decoded.worldSpace = space == "world";
            std::copy(meshToSpace.begin(), meshToSpace.end(), decoded.meshToSpace.begin());
            const std::string sourceKind = py::cast<std::string>(mesh["source_kind"]);
            if (sourceKind == "asset") {
                if (mesh["native"].is_none())
                    throw std::invalid_argument("GPU Mesh Data native asset is missing");
                decoded.mesh = py::cast<std::shared_ptr<InxMesh>>(mesh["native"]);
                if (!decoded.mesh)
                    throw std::invalid_argument("GPU Mesh Data native asset is invalid");
            } else if (sourceKind == "skinned_renderer") {
                if (!mesh.contains("native_skinned_renderer") || mesh["native_skinned_renderer"].is_none())
                    throw std::invalid_argument("GPU Mesh Data SkinnedMeshRenderer source is missing");
                auto *renderer = py::cast<SkinnedMeshRenderer *>(mesh["native_skinned_renderer"]);
                if (!renderer || !renderer->HasRuntimeSkinnedMesh())
                    throw std::invalid_argument("GPU Mesh Data SkinnedMeshRenderer source is invalid");
                decoded.mesh = renderer->GetMeshAssetRef().Get();
                if (!decoded.mesh || !renderer->GetHandle().IsValid())
                    throw std::invalid_argument("GPU Mesh Data SkinnedMeshRenderer source is not scene-resident");
                decoded.skinnedRendererHandle = particle::BindSceneSkinnedMeshSource(*renderer);
            } else {
                throw std::invalid_argument("GPU Mesh Data source_kind is invalid");
            }
            program.meshInterfaces.push_back(std::move(decoded));
        }

        for (const char *field :
             {"volume_metadata_binding", "volume_stride_words", "volume_interfaces", "texture2d_parameters"}) {
            if (!layout.contains(field))
                throw std::invalid_argument(std::string("GPU volume-interface layout is missing ") + field);
        }
        program.vectorFields.metadataBinding = py::cast<uint32_t>(layout["volume_metadata_binding"]);
        program.vectorFields.interfaceStrideWords = py::cast<uint32_t>(layout["volume_stride_words"]);
        const py::sequence volumeInterfaces = py::cast<py::sequence>(layout["volume_interfaces"]);
        program.vectorFields.vectorFields.reserve(volumeInterfaces.size());
        for (const py::handle item : volumeInterfaces) {
            if (!py::isinstance<py::dict>(item))
                throw std::invalid_argument("GPU volume-interface layout must contain dictionaries");
            const py::dict field = py::reinterpret_borrow<py::dict>(item);
            for (const char *name : {"kind", "stable_id", "interface_index", "texture_binding", "texture_guid", "space",
                                     "field_to_space", "filtering", "native"}) {
                if (!field.contains(name))
                    throw std::invalid_argument(std::string("GPU volume binding is missing ") + name);
            }
            particle::GpuParticleVectorFieldProgram decoded;
            const std::string kind = py::cast<std::string>(field["kind"]);
            if (kind == "vector_field")
                decoded.kind = particle::GpuVectorFieldDesc::Kind::VectorField;
            else if (kind == "sdf")
                decoded.kind = particle::GpuVectorFieldDesc::Kind::SignedDistanceField;
            else
                throw std::invalid_argument("GPU volume-interface kind is invalid");
            decoded.stableId = py::cast<std::string>(field["stable_id"]);
            decoded.interfaceIndex = py::cast<uint32_t>(field["interface_index"]);
            decoded.textureBinding = py::cast<uint32_t>(field["texture_binding"]);
            const std::string textureGuid = py::cast<std::string>(field["texture_guid"]);
            const std::string space = py::cast<std::string>(field["space"]);
            const std::string filtering = py::cast<std::string>(field["filtering"]);
            if (space != "world" && space != "emitter_local")
                throw std::invalid_argument("GPU Vector Field space must be world or emitter_local");
            if (filtering != "nearest" && filtering != "linear")
                throw std::invalid_argument("GPU volume filtering must be nearest or linear");
            decoded.worldSpace = space == "world";
            decoded.linearFiltering = filtering == "linear";
            if (decoded.kind == particle::GpuVectorFieldDesc::Kind::VectorField) {
                if (!field.contains("boundary") || !field.contains("vector_scale"))
                    throw std::invalid_argument("GPU Vector Field binding is incomplete");
                const std::string boundary = py::cast<std::string>(field["boundary"]);
                if (boundary != "zero" && boundary != "clamp" && boundary != "repeat")
                    throw std::invalid_argument("GPU Vector Field boundary must be zero, clamp, or repeat");
                decoded.repeat = boundary == "repeat";
                decoded.vectorScale = py::cast<float>(field["vector_scale"]);
            } else {
                if (!field.contains("distance_scale"))
                    throw std::invalid_argument("GPU SDF binding is missing distance_scale");
                decoded.repeat = false;
                decoded.vectorScale = py::cast<float>(field["distance_scale"]);
                if (!(decoded.vectorScale > 0.0f))
                    throw std::invalid_argument("GPU SDF distance_scale must be positive");
            }
            const auto fieldToSpace = py::cast<std::vector<float>>(field["field_to_space"]);
            if (textureGuid.empty() || fieldToSpace.size() != decoded.fieldToSpace.size() ||
                !std::isfinite(decoded.vectorScale) ||
                !std::all_of(fieldToSpace.begin(), fieldToSpace.end(),
                             [](float value) { return std::isfinite(value); }))
                throw std::invalid_argument("GPU volume identity, scale, and transform must be valid");
            std::copy(fieldToSpace.begin(), fieldToSpace.end(), decoded.fieldToSpace.begin());
            if (field["native"].is_none())
                throw std::invalid_argument("GPU volume native texture is missing");
            decoded.texture = py::cast<std::shared_ptr<InxTexture>>(field["native"]);
            if (!decoded.texture || decoded.texture->GetGuid() != textureGuid)
                throw std::invalid_argument("GPU volume native texture identity does not match its GUID");
            program.vectorFields.vectorFields.push_back(std::move(decoded));
        }

        const py::sequence textureParameters = py::cast<py::sequence>(layout["texture2d_parameters"]);
        program.vectorFields.textureParameters.reserve(textureParameters.size());
        for (const py::handle item : textureParameters) {
            if (!py::isinstance<py::dict>(item))
                throw std::invalid_argument("GPU Texture2D parameter layout must contain dictionaries");
            const py::dict field = py::reinterpret_borrow<py::dict>(item);
            for (const char *name :
                 {"stable_id", "resource_index", "parameter_slot", "texture_binding", "texture_guid", "native"}) {
                if (!field.contains(name))
                    throw std::invalid_argument(std::string("GPU Texture2D parameter binding is missing ") + name);
            }
            particle::GpuParticleTexture2DParameterProgram decoded;
            decoded.stableId = py::cast<std::string>(field["stable_id"]);
            decoded.resourceIndex = py::cast<uint32_t>(field["resource_index"]);
            decoded.parameterSlot = py::cast<uint32_t>(field["parameter_slot"]);
            decoded.textureBinding = py::cast<uint32_t>(field["texture_binding"]);
            decoded.textureGuid = py::cast<std::string>(field["texture_guid"]);
            if (decoded.stableId.empty() || decoded.textureGuid.empty())
                throw std::invalid_argument("GPU Texture2D parameter identity cannot be empty");
            if (!field["native"].is_none()) {
                decoded.texture = py::cast<std::shared_ptr<InxTexture>>(field["native"]);
                if (!decoded.texture || decoded.texture->GetGuid() != decoded.textureGuid)
                    throw std::invalid_argument(
                        "GPU Texture2D parameter native texture identity does not match its GUID");
            } else if (decoded.textureGuid != "white" && decoded.textureGuid != "black" &&
                       decoded.textureGuid != "normal") {
                throw std::invalid_argument("GPU Texture2D parameter native texture is missing");
            }
            program.vectorFields.textureParameters.push_back(std::move(decoded));
        }
    }

    if (!py::isinstance<py::dict>(value["update_render_fusion"]))
        throw std::invalid_argument("GPU particle update_render_fusion must be a dictionary");
    const py::dict fusion = py::cast<py::dict>(value["update_render_fusion"]);
    if (!fusion.contains("eligible") || !fusion.contains("fused_stage") ||
        !py::isinstance<py::bool_>(fusion["eligible"]) || !py::isinstance<py::str>(fusion["fused_stage"]))
        throw std::invalid_argument("GPU particle update_render_fusion is missing eligibility metadata");
    program.supportsFusedUpdateRendering = py::cast<bool>(fusion["eligible"]);
    const std::string fusedStage = py::cast<std::string>(fusion["fused_stage"]);
    if (program.supportsFusedUpdateRendering) {
        if (fusedStage != "update_rendering_fused")
            throw std::invalid_argument("GPU particle fused stage metadata is invalid");
    } else if (!fusedStage.empty()) {
        throw std::invalid_argument("GPU particle ineligible fusion metadata must not name a fused stage");
    }

    if (!py::isinstance<py::dict>(value["stages"]))
        throw std::invalid_argument("GPU particle stages must be a dictionary");
    const py::dict stages = py::cast<py::dict>(value["stages"]);
    const size_t expectedStageCount =
        static_cast<size_t>(particle::GpuKernelStage::Count) - (program.supportsFusedUpdateRendering ? 0u : 1u);
    if (py::len(stages) != expectedStageCount)
        throw std::invalid_argument("GPU particle stages do not match update_render_fusion eligibility");
    auto shaderTargets = std::make_shared<particle::ParticleSimulationTargets>();
    for (size_t index = 0; index < particle::ParticleSimulationStageNames.size(); ++index) {
        const char *stage = particle::ParticleSimulationStageNames[index];
        const bool isFusedStage =
            static_cast<particle::GpuKernelStage>(index) == particle::GpuKernelStage::UpdateRenderingFused;
        if (isFusedStage && !program.supportsFusedUpdateRendering)
            continue;
        if (!stages.contains(stage))
            throw std::invalid_argument(std::string("GPU particle program is missing stage ") + stage);
        (*shaderTargets)[index] = DecodeParticleStage(stages[stage], stage);
    }
    program.shaderTargets = std::move(shaderTargets);
    const py::sequence outputs = py::cast<py::sequence>(value["outputs"]);
    program.outputs.reserve(outputs.size());
    for (const py::handle item : outputs) {
        if (!py::isinstance<py::dict>(item))
            throw std::invalid_argument("GPU particle outputs must contain dictionaries");
        const py::dict output = py::reinterpret_borrow<py::dict>(item);
        for (const char *field :
             {"id", "stable_id", "output_type", "mesh", "material", "receive_scene_lighting", "receive_shadows",
              "cast_shadows", "soft_particles", "soft_distance", "sort_mode", "ribbon_uv_mode", "ribbon_uv_scale",
              "flipbook_columns", "flipbook_rows", "sprite_alignment", "alignment_axis"}) {
            if (!output.contains(field))
                throw std::invalid_argument(std::string("GPU particle output is missing ") + field);
        }
        particle::GpuParticleOutputProgram decoded;
        decoded.id = py::cast<uint64_t>(output["id"]);
        decoded.stableId = py::cast<std::string>(output["stable_id"]);
        const std::string outputType = py::cast<std::string>(output["output_type"]);
        if (outputType == "sprite") {
            decoded.type = particle::GpuParticleOutputType::Sprite;
        } else if (outputType == "mesh") {
            decoded.type = particle::GpuParticleOutputType::Mesh;
            if (output["mesh"].is_none())
                throw std::invalid_argument("GPU particle Mesh Output requires a native mesh");
            decoded.mesh = py::cast<std::shared_ptr<InxMesh>>(output["mesh"]);
        } else if (outputType == "ribbon") {
            decoded.type = particle::GpuParticleOutputType::Ribbon;
        } else {
            throw std::invalid_argument("GPU particle output_type must be 'sprite', 'mesh', or 'ribbon'");
        }
        decoded.semantics.receiveSceneLighting = py::cast<bool>(output["receive_scene_lighting"]);
        decoded.semantics.receiveShadows = py::cast<bool>(output["receive_shadows"]);
        decoded.semantics.castShadows = py::cast<bool>(output["cast_shadows"]);
        decoded.semantics.softParticles = py::cast<bool>(output["soft_particles"]);
        decoded.semantics.softDistance = py::cast<float>(output["soft_distance"]);
        decoded.semantics.sortMode = DecodeParticleSortMode(py::cast<std::string>(output["sort_mode"]));
        const std::string spriteAlignment = py::cast<std::string>(output["sprite_alignment"]);
        if (spriteAlignment == "camera_plane")
            decoded.semantics.spriteAlignment = particle::ParticleSpriteAlignment::CameraPlane;
        else if (spriteAlignment == "camera_position")
            decoded.semantics.spriteAlignment = particle::ParticleSpriteAlignment::CameraPosition;
        else if (spriteAlignment == "axis")
            decoded.semantics.spriteAlignment = particle::ParticleSpriteAlignment::Axis;
        else if (spriteAlignment == "velocity")
            decoded.semantics.spriteAlignment = particle::ParticleSpriteAlignment::Velocity;
        else
            throw std::invalid_argument("GPU particle Sprite alignment is invalid");
        const py::sequence alignmentAxis = py::cast<py::sequence>(output["alignment_axis"]);
        if (alignmentAxis.size() != 3)
            throw std::invalid_argument("GPU particle Sprite alignment axis requires three values");
        for (size_t axis = 0; axis < decoded.semantics.alignmentAxis.size(); ++axis)
            decoded.semantics.alignmentAxis[axis] = py::cast<float>(alignmentAxis[axis]);
        if (!decoded.semantics.IsValid())
            throw std::invalid_argument("GPU particle output semantics are invalid");
        decoded.flipbookColumns = py::cast<uint32_t>(output["flipbook_columns"]);
        decoded.flipbookRows = py::cast<uint32_t>(output["flipbook_rows"]);
        if (decoded.flipbookColumns == 0 || decoded.flipbookRows == 0 ||
            static_cast<uint64_t>(decoded.flipbookColumns) * decoded.flipbookRows > 65536u)
            throw std::invalid_argument("GPU particle flipbook grid is invalid");
        if (decoded.type == particle::GpuParticleOutputType::Ribbon) {
            const std::string uvMode = py::cast<std::string>(output["ribbon_uv_mode"]);
            if (uvMode == "stretch")
                decoded.ribbonUvMode = particle::ParticleRibbonUvMode::Stretch;
            else if (uvMode == "repeat")
                decoded.ribbonUvMode = particle::ParticleRibbonUvMode::Repeat;
            else
                throw std::invalid_argument("GPU particle Ribbon UV mode must be 'stretch' or 'repeat'");
            decoded.ribbonUvScale = py::cast<float>(output["ribbon_uv_scale"]);
            if (!std::isfinite(decoded.ribbonUvScale) || decoded.ribbonUvScale <= 0.0f)
                throw std::invalid_argument("GPU particle Ribbon UV scale must be finite and greater than zero");
        }
        const py::dict material = py::cast<py::dict>(output["material"]);
        for (const char *field : {"render_queue", "blend_enabled", "depth_test_enabled", "depth_write_enabled"}) {
            if (!material.contains(field))
                throw std::invalid_argument(std::string("GPU particle material is missing ") + field);
        }
        decoded.fallbackMaterial.renderQueue = py::cast<int32_t>(material["render_queue"]);
        decoded.fallbackMaterial.blendEnabled = py::cast<bool>(material["blend_enabled"]);
        decoded.fallbackMaterial.depthTestEnabled = py::cast<bool>(material["depth_test_enabled"]);
        decoded.fallbackMaterial.depthWriteEnabled = py::cast<bool>(material["depth_write_enabled"]);
        if (material.contains("native") && !material["native"].is_none())
            decoded.material = py::cast<std::shared_ptr<InxMaterial>>(material["native"]);
        program.outputs.push_back(std::move(decoded));
    }
    return program;
}

std::string ResolveGpuParticleOutputPrograms(InxRenderer &renderer,
                                             std::vector<particle::GpuParticleEmitterProgram> &programs)
{
    for (auto &program : programs) {
        for (auto &output : program.outputs) {
            if (!output.material)
                continue;
            try {
                output.shaderProgram =
                    renderer.ResolveShaderProgramArtifact(output.material, ShaderProgramDomain::ParticleSprite);
            } catch (const std::exception &error) {
                return "particle output '" + output.stableId + "' shader resolution failed: " + error.what();
            }
            if (output.shaderProgram && output.shaderProgram->domain != ShaderProgramDomain::ParticleSprite) {
                return "particle output '" + output.stableId +
                       "' shader is incompatible with the particle Surface domain";
            }
            const auto &state = output.material->GetRenderState();
            output.fallbackMaterial = {
                state.renderQueue,
                state.blendEnable,
                state.depthTestEnable,
                state.depthWriteEnable,
                state.srcColorBlendFactor == MaterialBlendFactor::One &&
                    state.dstColorBlendFactor == MaterialBlendFactor::OneMinusSourceAlpha,
            };
        }
    }
    return {};
}

std::vector<particle::GpuParticleOutputProgram>
DecodeAuthoringParticlePrograms(InxRenderer &renderer,
                               const std::vector<std::tuple<std::string, std::shared_ptr<InxMaterial>,
                                                            bool, bool, bool>> &sources)
{
    std::vector<particle::GpuParticleOutputProgram> outputs;
    outputs.reserve(sources.size());
    for (const auto &[kind, material, lit, shadow, soft] : sources) {
        particle::GpuParticleOutputProgram output;
        if (kind == "mesh")
            output.type = particle::GpuParticleOutputType::Mesh;
        else if (kind == "ribbon")
            output.type = particle::GpuParticleOutputType::Ribbon;
        else if (kind != "sprite")
            throw std::invalid_argument("Unknown particle output type: " + kind);
        output.material = material;
        output.semantics.receiveSceneLighting = lit;
        output.semantics.castShadows = shadow;
        output.semantics.softParticles = soft;
        output.shaderProgram = renderer.ResolveShaderProgramArtifact(material, ShaderProgramDomain::ParticleSprite);
        if (output.shaderProgram)
            outputs.push_back(std::move(output));
    }
    return outputs;
}

particle::GpuParticleTransforms DecodeGpuParticleTransforms(const py::buffer &value)
{
    const py::buffer_info info = value.request();
    if (info.ndim != 1 || info.shape[0] != 64 || info.itemsize != sizeof(float) ||
        info.format != py::format_descriptor<float>::format() || info.strides[0] != sizeof(float)) {
        throw std::invalid_argument("GPU particle transforms must be a contiguous float32 array shaped (64,)");
    }
    particle::GpuParticleTransforms transforms;
    std::memcpy(&transforms, info.ptr, sizeof(transforms));
    return transforms;
}

} // namespace

void infernux::RegisterInfernuxBindings(py::module_ &m)
{
    m.doc() = "Python bindings for Infernux";

    using ParticleStateCapture = particle::GpuParticleStateCapture;
    py::class_<ParticleStateCapture, std::shared_ptr<ParticleStateCapture>>(m, "_GpuParticleStateCapture")
        .def_property_readonly("ready", &ParticleStateCapture::Ready)
        .def_property_readonly("done", &ParticleStateCapture::Done)
        .def_readonly("error", &ParticleStateCapture::error)
        .def_readonly("request_id", &ParticleStateCapture::requestId)
        .def_property_readonly("identity",
                               [](const ParticleStateCapture &capture) {
                                   return py::make_tuple(
                                       capture.graphInstanceId, capture.emitterId, capture.artifactRevision,
                                       capture.requestId, capture.sourceFrame, capture.sourceSubstep,
                                       static_cast<uint8_t>(capture.submission.queue), capture.submission.serial);
                               })
        .def("cancel", [](ParticleStateCapture &capture) { capture.Cancel("GPU particle capture was cancelled"); });
    using ParticleStatePort = particle::GpuParticleStatePort;
    py::class_<ParticleStatePort, std::shared_ptr<ParticleStatePort>>(m, "_GpuParticleStatePort")
        .def_readonly("capture", &ParticleStatePort::capture)
        .def_readonly("buffer", &ParticleStatePort::buffer);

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

    py::enum_<RuntimeMode>(m, "RuntimeMode")
        .value("Graphical", RuntimeMode::Graphical)
        .value("Headless", RuntimeMode::Headless)
        .export_values();

    py::enum_<vk::ImageReadbackStatus>(m, "ImageReadbackStatus")
        .value("Pending", vk::ImageReadbackStatus::Pending)
        .value("Completed", vk::ImageReadbackStatus::Completed)
        .value("Failed", vk::ImageReadbackStatus::Failed)
        .value("Cancelled", vk::ImageReadbackStatus::Cancelled);

    py::class_<vk::ImageReadbackTicket, std::shared_ptr<vk::ImageReadbackTicket>>(m, "ImageReadbackTicket")
        .def_property_readonly("status", &vk::ImageReadbackTicket::GetStatus)
        .def_property_readonly("done", &vk::ImageReadbackTicket::IsDone)
        .def_property_readonly("width", &vk::ImageReadbackTicket::GetWidth)
        .def_property_readonly("height", &vk::ImageReadbackTicket::GetHeight)
        .def_property_readonly("channel_count", &vk::ImageReadbackTicket::GetChannelCount)
        .def_property_readonly("element_type", &vk::ImageReadbackTicket::GetElementType)
        .def_property_readonly("byte_size", &vk::ImageReadbackTicket::GetByteSize)
        .def_property_readonly("error", &vk::ImageReadbackTicket::GetError)
        .def("cancel", &vk::ImageReadbackTicket::Cancel)
        .def("result_bytes",
             [](const vk::ImageReadbackTicket &ticket) {
                 const auto &data = ticket.GetData();
                 return py::bytes(reinterpret_cast<const char *>(data.data()), data.size());
             })
        .def("result_numpy", [](const std::shared_ptr<vk::ImageReadbackTicket> &ticket) {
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
        .def_readonly("display_encoded", &GameScreenSample::displayEncoded)
        .def_property_readonly("width", [](const GameScreenSample &s) { return s.image->width; })
        .def_property_readonly("height", [](const GameScreenSample &s) { return s.image->height; });
    py::class_<Infernux>(m, "Infernux")
        .def(py::init<std::string, RuntimeMode>(), py::arg("dll_path"), py::arg("mode") = RuntimeMode::Graphical)
        .def("init_renderer", [](Infernux &engine, int width, int height, const std::string &projectPath,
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
        }, py::arg("width"), py::arg("height"), py::arg("project_path"),
             py::arg("builtin_resource_path") = std::string(), py::arg("prepare_settings") = py::none())
        .def_property_readonly("startup_phase_timings_ms", &Infernux::GetStartupPhaseTimingsMs,
                               py::return_value_policy::reference_internal,
                               "Wall-clock timings for the most recent native graphical startup")
        .def("init_headless", &Infernux::InitHeadless, py::arg("project_path"),
             py::arg("builtin_resource_path") = std::string(),
             py::arg("prepare_settings") = py::none(),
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
        .def("_camera_output_texture", [](Infernux &engine, Camera &camera) {
            return RequireRenderer(engine).GetCameraOutputTexture(camera);
        }, py::arg("camera"))
        .def("_request_camera_render", [](Infernux &engine, Camera &camera) {
            RequireRenderer(engine).RequestCameraRender(camera);
        }, py::arg("camera"))
        .def("_prepare_material_texture_assets", [](Infernux &engine, const std::shared_ptr<InxMaterial> &material) {
            engine.GetRenderer()->PrepareMaterialTextureAssets(material);
        }, py::arg("material"))
        .def("_request_game_screen", [](Infernux &engine, const std::string &consumer, uint64_t world,
                                          uint32_t width, uint32_t height, bool nearest, bool required) {
            GameScreenOutputConfig config;
            config.width = width; config.height = height;
            config.filter = nearest ? rhi::FilterMode::Nearest : rhi::FilterMode::Linear;
            RequireRenderer(engine).RequestGameScreenOutput(consumer, world, config,
                required ? GameScreenConsumerKind::Required : GameScreenConsumerKind::Presentation);
        }, py::arg("consumer"), py::arg("world"), py::arg("width"), py::arg("height"),
           py::arg("nearest") = false, py::arg("required") = false)
        .def("_release_game_screen", [](Infernux &engine, const std::string &consumer) {
            RequireRenderer(engine).ReleaseGameScreenOutput(consumer);
        })
        .def("_acquire_game_screen", [](Infernux &engine, uint64_t world) {
            return std::const_pointer_cast<GameScreenSample>(RequireRenderer(engine).AcquireGameScreenOutput(world));
        })
        .def("_game_screen_image", [](Infernux &engine, const std::shared_ptr<GameScreenSample> &sample) {
            return RequireRenderer(engine).GetGameScreenTextureId(sample);
        })
        .def("_game_screen_live_image", [](Infernux &engine, uint64_t world) {
            return RequireRenderer(engine).GetGameScreenLiveTextureId(world);
        })
        .def("_game_screen_statistics", [](Infernux &engine, uint64_t world) -> py::object {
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
            if (const auto &publication = sample->admission->publication) {
                if (publication->logicMilliseconds)
                    result["logic_ms"] = *publication->logicMilliseconds;
                if (publication->gameFrameInterval) {
                    const auto &interval = *publication->gameFrameInterval;
                    result["frame_interval_ms"] = (interval.workSeconds + interval.pacingSeconds) * 1000.0;
                    result["frame_work_ms"] = interval.workSeconds * 1000.0;
                    if (interval.verticalSync && renderer.GetVSyncCount() > 0)
                        result["vsync_wait_ms"] = interval.pacingSeconds * 1000.0;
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
        }, py::arg("world"))
        .def("_game_screen_status", [](Infernux &engine, uint64_t world) {
            const auto status = RequireRenderer(engine).GetGameScreenOutputStatus(world);
            py::dict value;
            value["world_id"] = world;
            value["width"] = status.requested.width; value["height"] = status.requested.height;
            value["generation"] = status.generation;
            value["gui_recorded_sequence"] = status.guiRecordedSequence;
            value["gui_recording_count"] = status.guiRecordingCount;
            value["pending"] = status.pendingSamples;
            value["accepted_sequence"] = status.accepted ? status.accepted->sequence : 0;
            value["completed_sequence"] = status.completed ? status.completed->sequence : 0;
            value["allocated_slots"] = status.allocatedSlots;
            value["slot_stalls"] = status.slotStalls;
            value["consumers"] = status.consumers;
            value["no_camera"] = status.sourcePublished && !status.hasScreenCamera;
            value["withheld"] = status.workWithheld;
            value["error"] = status.error;
            value["wait_reason"] = status.publicationWaitReason;
            return value;
        })
        .def("_get_render_texture_ui_texture_id", [](Infernux &engine, const std::shared_ptr<rhi::RenderTexture> &texture) {
            return engine.GetRenderer()->GetRenderTextureUITextureId(texture);
        }, py::arg("texture"))
        .def("_get_render_texture_preview", [](Infernux &engine, const std::string &guid) {
            return RequireRenderer(engine).GetImportedRenderTexturePreview(guid);
        }, py::arg("guid"))
        .def("_get_imported_texture_ui_texture_id", [](Infernux &engine, const std::string &name,
                                                       const std::string &textureGuid) {
            bool progressed = false;
            bool pending = false;
            const auto textureId = RequireRenderer(engine).QueryImportedTextureForImGui(name, textureGuid,
                                                                                     progressed, pending);
            return py::make_tuple(textureId, pending);
        }, py::arg("name"), py::arg("texture_guid"))
        .def("begin_prepare_linked_shader_programs", &Infernux::BeginPrepareLinkedShaderPrograms,
             py::arg("material_guids"),
             "Compile linked shader programs for loaded materials on the engine JobSystem")
        .def("try_commit_linked_shader_programs", &Infernux::TryCommitLinkedShaderPrograms, py::arg("ticket"),
             "Publish a completed linked-shader preload on the engine owner thread")
        .def_property_readonly("has_renderer", [](const Infernux &self) { return self.GetRenderer() != nullptr; })
        .def_property_readonly("game_presentation_ready", [](Infernux &self) {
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
        .def(
            "trim_imgui_texture_budget",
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
        .def(
            "trim_texture_gpu_budget",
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
        .def(
            "trim_mesh_gpu_budget",
            [](Infernux &self) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("Cannot trim the GPU mesh budget without an initialized renderer");
                return renderer->TrimMeshGpuBudget();
            })
        .def_property_readonly("gpu_residency_snapshot",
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
                                    result["upload_timeline_enabled"] = snapshot.uploadTimelineEnabled;
                                    result["timeline_upload_publication_count"] =
                                        snapshot.timelineUploadPublicationCount;
                                    result["device_wait_idle_count"] = snapshot.deviceWaitIdleCount;
                                    result["shader_hot_reload_retirement_count"] =
                                        snapshot.shaderHotReloadRetirementCount;
                                    result["pending_async_graphics_submission_count"] =
                                        snapshot.pendingAsyncGraphicsSubmissionCount;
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
                                   result["retired_material_descriptor_set_count"] =
                                       snapshot.retiredMaterialDescriptorSetCount;
                                   result["material_descriptor_pool_count"] = snapshot.materialDescriptorPoolCount;
                                   result["material_pipeline_count"] = snapshot.materialPipelineCount;
                                   result["runtime_mesh_entry_count"] = snapshot.runtimeMeshEntryCount;
                                   result["runtime_mesh_bytes"] = snapshot.runtimeMeshBytes;
                                   result["scheduled_release_bytes"] = snapshot.scheduledReleaseBytes;
                                   result["tracked_bytes"] = snapshot.trackedBytes;
                                   result["unclassified_bytes"] = snapshot.unclassifiedBytes;
                                   result["effective_allocation_bytes"] = snapshot.effectiveAllocationBytes;
                                   result["runtime_effective_allocation_bytes"] =
                                       snapshot.runtimeEffectiveAllocationBytes;
                                   result["editor_texture_effective_allocation_bytes"] =
                                       snapshot.editorTextureEffectiveAllocationBytes;
                                   result["over_budget_bytes"] = snapshot.overBudgetBytes;
                                   result["runtime_over_budget_bytes"] = snapshot.runtimeOverBudgetBytes;
                                   result["editor_texture_over_budget_bytes"] = snapshot.editorTextureOverBudgetBytes;
                                   return result;
                               })
        .def_property_readonly("submitted_render_frames", &Infernux::GetSubmittedRenderFrameCount,
                               "Successful foreground frame submissions; excludes attempts, Deferred and Headless ticks")
        .def_property_readonly("_last_presentation", [](const Infernux &self) {
            const auto &receipt = self.GetLastPresentation();
            return py::make_tuple(receipt.sequence, receipt.hostOpportunity, receipt.acceptedNs);
        })
        .def_property_readonly("renderer_frame_snapshot",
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
                                   result["shader_build_time_ms"] = py::dict(
                                       py::arg("slang_wait") = build.Milliseconds(ShaderBuildPhase::SlangWait),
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
                                    result["scene_temporal_discontinuity_revision"] =
                                        snapshot.sceneTemporalDiscontinuityRevision;
                                     result["temporal_history_invalidation_count"] =
                                         snapshot.temporalHistoryInvalidationCount;
                                    result["scene_render_view_id"] = snapshot.sceneRenderViewId;
                                    result["game_render_view_id"] = snapshot.gameRenderViewId;
                                    result["scene_temporal_history_count"] = snapshot.sceneTemporalHistoryCount;
                                    result["game_temporal_history_count"] = snapshot.gameTemporalHistoryCount;
                                    result["scene_valid_temporal_history_count"] =
                                        snapshot.sceneValidTemporalHistoryCount;
                                    result["game_valid_temporal_history_count"] =
                                        snapshot.gameValidTemporalHistoryCount;
                                    result["scene_temporal_sample_index"] = snapshot.sceneTemporalSampleIndex;
                                    result["game_temporal_sample_index"] = snapshot.gameTemporalSampleIndex;
                                   result["gpu_particle_system_count"] = snapshot.gpuParticleSystemCount;
                                   result["gpu_particle_output_count"] = snapshot.gpuParticleOutputCount;
                                   result["gpu_particle_capacity"] = snapshot.gpuParticleCapacity;
                                   result["gpu_particle_last_scheduled_frame"] =
                                       snapshot.gpuParticleLastScheduledFrame;
                                   result["gpu_particle_scheduled_system_count"] =
                                       snapshot.gpuParticleScheduledSystemCount;
                                   result["gpu_particle_simulating_system_count"] =
                                       snapshot.gpuParticleSimulatingSystemCount;
                                   result["gpu_particle_rendering_system_count"] =
                                       snapshot.gpuParticleRenderingSystemCount;
                                   result["gpu_particle_requested_spawn_count"] =
                                       snapshot.gpuParticleRequestedSpawnCount;
                                   result["gpu_particle_continuation_system_count"] =
                                       snapshot.gpuParticleContinuationSystemCount;
                                   result["gpu_particle_continuation_capacity"] =
                                       snapshot.gpuParticleContinuationCapacity;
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
                                    result["gpu_particle_contact_runtime_system_count"] =
                                        snapshot.gpuParticleContactRuntimeSystemCount;
                                    result["gpu_particle_contact_record_capacity"] =
                                        snapshot.gpuParticleContactRecordCapacity;
                                    result["gpu_particle_contact_work_item_capacity"] =
                                        snapshot.gpuParticleContactWorkItemCapacity;
                                    result["gpu_particle_contact_resident_bytes"] =
                                        snapshot.gpuParticleContactResidentBytes;
                                     result["gpu_particle_contact_prepare_record_calls"] =
                                         snapshot.gpuParticleContactPrepareRecordCalls;
                                     result["gpu_particle_contact_solve_record_calls"] =
                                         snapshot.gpuParticleContactSolveRecordCalls;
                                    result["gpu_particle_collision_scene_revision"] =
                                       snapshot.gpuParticleCollisionSceneRevision;
                                   result["gpu_particle_collision_scene_collider_count"] =
                                       snapshot.gpuParticleCollisionSceneColliderCount;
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
                                   result["scene_render_graph_execution_count"] =
                                       snapshot.sceneRenderGraphExecutionCount;
                                   result["game_render_graph_execution_count"] =
                                       snapshot.gameRenderGraphExecutionCount;
                                   result["view_schedule_build_count"] = snapshot.viewScheduleBuildCount;
                                   result["scene_render_graph_current_executed"] =
                                       snapshot.sceneRenderGraphCurrentExecuted;
                                   result["game_render_graph_current_executed"] =
                                       snapshot.gameRenderGraphCurrentExecuted;
                                   result["scene_render_graph_pass_names"] = snapshot.sceneRenderGraphPassNames;
                                   result["game_render_graph_pass_names"] = snapshot.gameRenderGraphPassNames;
                                   result["scene_render_graph_debug"] = snapshot.sceneRenderGraphDebug;
                                   result["game_render_graph_debug"] = snapshot.gameRenderGraphDebug;
                                   result["submission_generation"] = snapshot.submissionGeneration;
                                   result["submission_compute_queue_independent"] =
                                       snapshot.submissionComputeQueueIndependent;
                                   result["submission_transfer_queue_independent"] =
                                       snapshot.submissionTransferQueueIndependent;
                                   result["submission_async_compute_active"] =
                                       snapshot.submissionAsyncComputeActive;
                                   result["submission_parallel_compute_graphics"] =
                                       snapshot.submissionParallelComputeGraphics;
                                   result["submission_batch_count"] = snapshot.submissionBatchCount;
                                   result["submission_graphics_batch_count"] =
                                       snapshot.submissionGraphicsBatchCount;
                                   result["submission_compute_batch_count"] =
                                       snapshot.submissionComputeBatchCount;
                                   result["submission_transfer_batch_count"] =
                                       snapshot.submissionTransferBatchCount;
                                   result["submission_cross_queue_dependency_count"] =
                                       snapshot.submissionCrossQueueDependencyCount;
                                   result["submission_unordered_compute_graphics_pair_count"] =
                                       snapshot.submissionUnorderedComputeGraphicsPairCount;
                                   result["submission_resident_compute_write_serial"] =
                                       snapshot.submissionResidentComputeWriteSerial;
                                   result["submission_latest_background_compute_serial"] =
                                       snapshot.submissionLatestBackgroundComputeSerial;
                                   result["submission_resident_compute_wait_pending"] =
                                       snapshot.submissionResidentComputeWaitPending;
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
                timings["gpu_wait"] = encodeStats(snapshot.gpuWait);
                timings["draw"] = encodeStats(snapshot.draw);
                constexpr const char *inputPhaseNames[] = {
                    "input_begin", "input_sdl_poll", "input_queued_dispatch", "input_imgui", "input_dispatch",
                    "input_synthetic", "input_window_query", "input_wait"};
                static_assert(std::size(inputPhaseNames) == RendererFramePerformanceSample::InputPhaseCount);
                for (size_t index = 0; index < snapshot.inputPhases.size(); ++index)
                    timings[inputPhaseNames[index]] = encodeStats(snapshot.inputPhases[index]);
                constexpr const char *drawPhaseNames[] = {"acquire", "record_submit", "present", "command_prepare",
                                                         "command_record", "queue_submit"};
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
                constexpr const char *sourcePhaseNames[] = {
                    "observe", "refresh", "describe", "advance_host", "advance_gpu"};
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
                    frame["frame_ms"] = sample.frameMs;
                    frame["host_ms"] = sample.hostMs;
                    frame["late_work_ms"] = sample.lateWorkMs;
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
        .def(
            "trim_gpu_residency_budget",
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
        .def(
            "run",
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
            py::arg("callback"),
            "Set a Python callback invoked before scene Update in graphical and headless modes.")
        .def_property_readonly("frame_work", &Infernux::GetFrameWorkOwner, py::return_value_policy::reference_internal)
        .def("_advance_required_work", &Infernux::AdvanceRequiredWork)
        .def("_set_runtime_frame_callbacks", [](Infernux &self, py::object before, py::object after,
                                                py::object pausedStepObservation) {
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
            self.SetRuntimeFrameCallbacks(std::move(beforeWork), std::move(afterWork), std::move(observePausedStep));
        }, py::arg("before"), py::arg("after"), py::arg("paused_step_observation") = py::none())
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
            }, py::arg("callback"),
            "Run at the Engine owner boundary after foreground completion in both runtime modes. "
            "False means foreground work was deferred; no renderer is required.")
        .def("_set_editor_view_world_provider", [](Infernux &self, py::object callback) {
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
        }, py::arg("callback"))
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
                auto *r = self.GetRenderer();
                if (!r) {
                    SDL_PumpEvents();
                    return true;
                }
                return r->PumpStartupEvents();
            },
            "Pump the OS message queue so a visible window stays responsive during long operations")
        .def("queue_synthetic_key_input", &Infernux::QueueSyntheticKeyInput, py::arg("scancode"),
             py::arg("pressed"), py::arg("repeat") = false,
             "Queue a synthetic key event for the next graphical input frame")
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
                    r->RegisterGUIRenderable(name.c_str(), RetainPythonRenderable<InxGUIRenderable>(std::move(renderable)),
                                             priority);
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
             "Select and focus a docked ImGui window by its stable window_id",
             py::arg("window_id"), py::arg("allow_during_modal") = false)
        .def("reset_imgui_layout", &Infernux::ResetImGuiLayout, "Clear ImGui docking layout and delete saved ini")
        .def("exit", &Infernux::Exit, "Exit the Infernux application")
        .def("_require_cleanup_boundary", &Infernux::RequireCleanupBoundary)
        .def(
            "cleanup",
            [](Infernux &self) {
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
                auto *r = self.GetRenderer();
                if (r)
                    r->ConfirmClose();
            },
            "Actually close the engine (call after save dialogs are handled)")
        .def(
            "cancel_close",
            [](Infernux &self) {
                auto *r = self.GetRenderer();
                if (r)
                    r->CancelClose();
            },
            "Cancel a pending close request (user chose Cancel in save dialog)")
        .def(
            "show",
            [](Infernux &self) {
                auto *r = self.GetRenderer();
                if (r)
                    r->ShowWindow();
            },
            "Show the Infernux window")
        .def(
            "hide",
            [](Infernux &self) {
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
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowIcon(iconPath);
            },
            py::arg("icon_path"), "Set the window icon from a PNG file")
        .def(
            "set_fullscreen",
            [](Infernux &self, bool fullscreen) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowFullscreen(fullscreen);
            },
            py::arg("fullscreen"), "Set the window to fullscreen or windowed mode")
        .def(
            "set_window_title",
            [](Infernux &self, const std::string &title) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowTitle(title);
            },
            py::arg("title"), "Set the window title bar text")
        .def(
            "set_maximized",
            [](Infernux &self, bool maximized) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowMaximized(maximized);
            },
            py::arg("maximized"), "Maximize or restore the window")
        .def(
            "set_resizable",
            [](Infernux &self, bool resizable) {
                auto *r = self.GetRenderer();
                if (r)
                    r->SetWindowResizable(resizable);
            },
            py::arg("resizable"), "Set whether the window is resizable")
        .def("is_shader_loaded", &Infernux::IsShaderLoaded, py::arg("shader_id"), py::arg("shader_type"),
             "Query published standalone stages and linked material programs without loading resources.")
        .def("reload_shader_runtime", &Infernux::ReloadShaderRuntime, py::arg("shader_path"),
             py::arg("previous_shader_id"), py::arg("previous_source_path") = "",
             "Compile an already-imported shader and refresh renderer state. Returns empty string on success.")
        .def_property_readonly("_shader_reload_sources", &Infernux::GetShaderReloadSources,
                               "Source receipt for the last synchronous shader candidate publication.")
        .def_property_readonly("_shader_reload_diagnostics", [](const Infernux &engine) {
            return ShaderDiagnosticsToPython(engine.GetShaderReloadDiagnostics());
        })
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
            py::arg("pinned") = false,
            "Submit RGBA8 data for ImGui display and return its monotonic upload version")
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
             py::arg("authoring") = false,
             py::call_guard<py::gil_scoped_release>(),
             "Combined query + schedule for material preview. Returns ImGui texture id.")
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
        .def("render_model_animation_preview", &Infernux::RenderModelAnimationPreview,
             py::arg("mesh"), py::arg("take"), py::arg("seconds"), py::arg("size") = 256,
             py::arg("dependency_revision") = 0, py::call_guard<py::gil_scoped_release>(),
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
             py::call_guard<py::gil_scoped_release>(),
             "Retire material preview data and pending publications")
        .def("release_asset_preview_tasks", &Infernux::ReleaseAssetPreviewTasks, py::arg("asset_path"),
             py::call_guard<py::gil_scoped_release>(),
             "Retire previews for a deleted source path and its embedded products")
        .def("query_or_schedule_texture_preview", &Infernux::QueryOrScheduleTexturePreview, py::arg("resource_key"),
             py::arg("texture_file_path"), py::arg("content_stamp_hint"), py::arg("nearest") = false,
             py::arg("srgb") = false, py::arg("max_size") = 2048, py::arg("texture_format") = "auto",
             py::arg("texture_type") = "default", py::arg("authoring") = false,
             py::arg("pump") = true, py::arg("use_imported_texture") = true,
             py::call_guard<py::gil_scoped_release>(),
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
        // Scene Render Target API - for offscreen scene rendering to ImGui
        // ========================================================================
        .def("_begin_editor_play_presentation", [](Infernux &self) {
            RequireRenderer(self).BeginEditorPlayPresentation();
        })
        .def("_end_editor_play_presentation", [](Infernux &self) {
            RequireRenderer(self).EndEditorPlayPresentation();
        })
        .def("_editor_scene_presentation", [](Infernux &self) {
            return RequireRenderer(self).GetEditorScenePresentation();
        })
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
        .def("_prepare_scene_render_assets", [](Infernux &self, uint64_t worldId) {
            auto *world = worldId ? SceneManager::Instance().FindRuntimeWorld(worldId) : nullptr;
            if (worldId && !world)
                throw std::invalid_argument("Cannot prepare render assets for an unknown World");
            const WorldExecutionScope scope(world);
            RequireRenderer(self).PrepareSceneAssets();
        }, py::arg("world_id") = 0, py::call_guard<py::gil_scoped_release>())
        .def("_prepare_authoring_particle_programs",
             [](Infernux &self,
                const std::vector<std::tuple<std::string, std::shared_ptr<InxMaterial>, bool, bool, bool>> &sources) {
                 auto &renderer = RequireRenderer(self);
                 renderer.SetAuthoringParticlePrograms(DecodeAuthoringParticlePrograms(renderer, sources));
             }, py::arg("sources"))
        .def("_prepare_authoring_screen_materials",
             [](Infernux &self, const std::vector<std::pair<std::string, uint64_t>> &sources) {
                 std::vector<UIShaderMaterialBinding> materials;
                 materials.reserve(sources.size());
                 for (const auto &[guid, generation] : sources)
                     materials.push_back({guid, generation, guid});
                 RequireRenderer(self).SetAuthoringScreenMaterials(std::move(materials));
             }, py::arg("sources"))
        .def("_prepare_scene_material_textures",
             [](Infernux &self, const std::vector<std::string> &guids, bool wait) {
                 return RequireRenderer(self).PrepareSceneMaterialTextures(guids, wait);
             },
             py::arg("guids"), py::arg("wait"), py::call_guard<py::gil_scoped_release>())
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
            "request_render_target_readback",
            [](Infernux &self, bool gameView) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("GPU image readback requires graphical renderer initialization");
                return renderer->RequestRenderTargetReadback(gameView);
            },
            py::arg("game_view") = true,
            "Asynchronously read the most recently submitted scene or game render target")
        .def(
            "request_imgui_texture_readback",
            [](Infernux &self, const std::string &name) {
                auto *renderer = self.GetRenderer();
                if (!renderer)
                    throw std::logic_error("GUI texture readback requires graphical renderer initialization");
                return renderer->RequestImGuiTextureReadback(name);
            },
            py::arg("name"),
            "Explicitly read a resident GUI texture; ordinary preview display performs no CPU copy")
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
                    renderer->SetCaptureCompletionCallback([callback = py::function(callback)](uint64_t captureId) {
                        py::gil_scoped_acquire gil;
                        callback(captureId);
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
            [](Infernux &self, bool enabled) {
                RequireRenderer(self).SetGameCameraEnabled(enabled);
            },
            py::arg("enabled"), "Enable/disable game camera rendering")
        .def(
            "set_scene_view_visible",
            [](Infernux &self, bool visible) {
                RequireRenderer(self).SetSceneViewVisible(visible);
            },
            py::arg("visible"), "Enable/disable scene view rendering")
        .def("_scene_camera_preview",
             [](Infernux &self, uint64_t cameraId, const RenderGraphDescription *description) {
                 return RequireRenderer(self).RequestSceneCameraPreview(cameraId, description);
             },
             py::arg("camera_id"), py::arg("description") = nullptr)
        .def(
            "set_gui_player_mode",
            [](Infernux &self, bool enabled) {
                RequireRenderer(self).SetGUIPlayerMode(enabled);
            },
            py::arg("enabled"), "Skip DockSpace/layout overhead in standalone player mode")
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
            "set_present_mode",
            [](Infernux &self, int mode) {
                RequireRenderer(self).SetPresentMode(mode);
            },
            py::arg("mode"), "Set present mode: 0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED")
        .def(
            "get_present_mode",
            [](Infernux &self) -> int {
                auto *r = self.GetRenderer();
                return r ? r->GetPresentMode() : 1;
            },
            "Get current present mode (0=IMMEDIATE, 1=MAILBOX, 2=FIFO, 3=FIFO_RELAXED)")
        .def("set_v_sync_count", [](Infernux &self, int count) { RequireRenderer(self).SetVSyncCount(count); },
             py::arg("count"))
        .def("get_v_sync_count", [](Infernux &self) { return RequireRenderer(self).GetVSyncCount(); })
        // ========================================================================
        // Editor Power-Save / Idle Mode
        // ========================================================================
        .def(
            "set_editor_idle_enabled",
            [](Infernux &self, bool enabled) {
                RequireRenderer(self).SetEditorIdleEnabled(enabled);
            },
            py::arg("enabled"), "Enable/disable editor idle mode (reduced FPS when no input)")
        .def(
            "is_editor_idle_enabled",
            [](Infernux &self) -> bool {
                auto *r = self.GetRenderer();
                return r && r->IsEditorIdleEnabled();
            },
            "Check if editor idle mode is enabled")
        .def(
            "set_editor_idle_fps",
            [](Infernux &self, float fps) {
                RequireRenderer(self).SetEditorIdleFps(fps);
            },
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
            "set_editor_fps_cap",
            [](Infernux &self, float fps) {
                RequireRenderer(self).SetEditorFpsCap(fps);
            },
            py::arg("fps"), "Set editor-mode FPS cap (e.g. 60). 0 = uncapped. Only applies outside play mode.")
        .def(
            "get_editor_fps_cap",
            [](Infernux &self) -> float {
                auto *r = self.GetRenderer();
                return r ? r->GetEditorFpsCap() : 0.0f;
            },
            "Get editor-mode FPS cap")
        .def(
            "set_play_fps_cap",
            [](Infernux &self, float fps) {
                RequireRenderer(self).SetPlayFpsCap(fps);
            },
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
        // ========================================================================
        // Scene Picking API - for editor selection
        // ========================================================================
        .def("pick_scene_object_id", &Infernux::PickSceneObjectId, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Pick a scene object or gizmo arrow by screen-space coordinates and return its ID (0 if none)")
        .def("pick_scene_object_ids", &Infernux::PickSceneObjectIds, py::arg("screen_x"), py::arg("screen_y"),
             py::arg("viewport_width"), py::arg("viewport_height"),
             "Pick ordered scene object candidate IDs from screen coordinates")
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
                const ScenePickSnapshot snapshot =
                    renderer ? renderer->QueryScenePick(requestId)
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
            [](Infernux &self, uint64_t objectId, const std::array<float, 3> &center,
               const std::array<float, 3> &axisU, const std::array<float, 3> &axisV,
               const std::array<float, 2> &halfSize, const std::array<int, 2> &axisIndices) {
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
            py::arg("object_id"), py::arg("center"), py::arg("axis_u"), py::arg("axis_v"),
            py::arg("half_size"), py::arg("axis_indices") = std::array<int, 2>{0, 1},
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
                        if (indexInfo.itemsize != static_cast<py::ssize_t>(sizeof(uint32_t)) ||
                            indexInfo.ndim != 1 || indexInfo.strides[0] != static_cast<py::ssize_t>(sizeof(uint32_t)))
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
            py::arg("descriptors"),
            "Publish GPU-resident component Gizmo line draws for the current frame")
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

                static int64_t s_lastIconUploadCount = -1;
                if (s_lastIconUploadCount != iconCount) {
                    uint32_t firstKind = entries.empty() ? 0u : entries.front().iconKind;
                    s_lastIconUploadCount = iconCount;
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
            "Clear all component gizmo icon data")
        .def(
            "_replace_gpu_particle_graph",
            [](Infernux &self, uint64_t graphInstanceId, const py::sequence &encodedPrograms,
               const std::vector<uint64_t> &removeIds) -> std::pair<particle::GpuParticlePublicationStatus, std::string> {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                if (!manager)
                    return {particle::GpuParticlePublicationStatus::Failed,
                            "GPU particle runtime requires graphical renderer initialization"};

                std::vector<particle::GpuParticleEmitterProgram> programs;
                programs.reserve(encodedPrograms.size());
                for (const py::handle item : encodedPrograms) {
                    if (!py::isinstance<py::dict>(item))
                        throw std::invalid_argument("GPU particle program batch must contain dictionaries");
                    programs.push_back(DecodeGpuParticleProgram(py::reinterpret_borrow<py::dict>(item)));
                }
                if (const std::string resolveError = ResolveGpuParticleOutputPrograms(*renderer, programs);
                    !resolveError.empty())
                    return {particle::GpuParticlePublicationStatus::Failed, resolveError};
                std::string error;
                particle::GpuParticleGraphProgram graphProgram;
                graphProgram.graphInstanceId = graphInstanceId;
                graphProgram.emitters = std::move(programs);
                graphProgram.removeEmitterIds = removeIds;
                const auto status = manager->ApplyGraph(graphProgram, &error);
                return {status, std::move(error)};
            },
            py::arg("graph_instance_id"), py::arg("programs"),
            py::arg("remove_ids") = std::vector<uint64_t>{},
            "Internal control-plane publication for one saved ParticleGraph revision")
        .def(
            "_replace_gpu_particle_graphs",
            [](Infernux &self, const py::sequence &encodedGraphs)
                -> std::pair<particle::GpuParticlePublicationStatus, std::string> {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                if (!manager)
                    return {particle::GpuParticlePublicationStatus::Failed,
                            "GPU particle runtime requires graphical renderer initialization"};

                std::vector<particle::GpuParticleGraphProgram> graphPrograms;
                graphPrograms.reserve(encodedGraphs.size());
                for (const py::handle graphValue : encodedGraphs) {
                    if (!py::isinstance<py::dict>(graphValue))
                        throw std::invalid_argument("GPU particle graph batch must contain dictionaries");
                    const py::dict graph = py::reinterpret_borrow<py::dict>(graphValue);
                    for (const char *field : {"graph_instance_id", "programs", "remove_ids"}) {
                        if (!graph.contains(field))
                            throw std::invalid_argument(std::string("GPU particle graph batch is missing ") + field);
                    }
                    particle::GpuParticleGraphProgram graphProgram;
                    graphProgram.graphInstanceId = py::cast<uint64_t>(graph["graph_instance_id"]);
                    const py::sequence encodedPrograms = py::cast<py::sequence>(graph["programs"]);
                    graphProgram.emitters.reserve(encodedPrograms.size());
                    for (const py::handle item : encodedPrograms) {
                        if (!py::isinstance<py::dict>(item))
                            throw std::invalid_argument("GPU particle program batch must contain dictionaries");
                        graphProgram.emitters.push_back(
                            DecodeGpuParticleProgram(py::reinterpret_borrow<py::dict>(item)));
                    }
                    if (const std::string resolveError =
                            ResolveGpuParticleOutputPrograms(*renderer, graphProgram.emitters);
                        !resolveError.empty())
                        return {particle::GpuParticlePublicationStatus::Failed, resolveError};
                    graphProgram.removeEmitterIds = py::cast<std::vector<uint64_t>>(graph["remove_ids"]);
                    graphPrograms.push_back(std::move(graphProgram));
                }
                std::string error;
                const auto status = manager->ApplyGraphs(graphPrograms, &error);
                return {status, std::move(error)};
            },
            py::arg("graphs"),
            "Internal atomic publication for several saved ParticleGraph instances")
        .def(
            "_update_gpu_particle_parameters",
            [](Infernux &self, uint64_t graphInstanceId,
               const std::vector<std::pair<uint32_t, std::vector<uint32_t>>> &parameterUpdates) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                if (!manager)
                    return std::string("GPU particle runtime requires graphical renderer initialization");
                std::vector<particle::GpuParticleParameterUpdate> updates;
                updates.reserve(parameterUpdates.size());
                for (const auto &[offset, words] : parameterUpdates)
                    updates.push_back({offset, words});
                std::string error;
                if (!manager->UpdateGraphParameters(graphInstanceId, updates, &error))
                    return error.empty() ? std::string("failed to update GPU particle parameters") : error;
                return std::string{};
            },
            py::arg("graph_instance_id"), py::arg("parameter_updates"),
            "Update explicitly authored word ranges without overwriting other GPU parameter state")
        .def(
            "_begin_gpu_particle_batch",
            [](Infernux &self, uint64_t graphInstanceId, const py::sequence &encodedItems) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                if (!manager)
                    return false;
                const uint64_t frameIndex = renderer->GetNextFrameIndex();
                std::vector<particle::GpuParticleBatchFrameItem> items;
                items.reserve(encodedItems.size());
                for (const py::handle value : encodedItems) {
                    if (!py::isinstance<py::dict>(value))
                        throw std::invalid_argument("GPU particle frame batch must contain dictionaries");
                    const py::dict item = py::reinterpret_borrow<py::dict>(value);
                    for (const char *field : {"emitter_id", "preroll_steps", "spawn_count", "spawn_base_id", "spawn_generation",
                                              "system_seed", "simulation_step", "simulation_time_ticks", "delta_time", "transforms",
                                              "simulate", "render", "offscreen_policy", "force_simulation",
                                              "bounds_mode", "manual_bounds_lower", "manual_bounds_upper", "owner_layer_mask"}) {
                        if (!item.contains(field))
                            throw std::invalid_argument(std::string("GPU particle frame item is missing ") + field);
                    }
                    particle::GpuParticleBatchFrameItem decoded;
                    decoded.emitterId = py::cast<uint64_t>(item["emitter_id"]);
                    decoded.ownerLayerMask = py::cast<uint32_t>(item["owner_layer_mask"]);
                    decoded.request.frameIndex = frameIndex;
                    decoded.request.spawnCount = py::cast<uint32_t>(item["spawn_count"]);
                    decoded.request.spawnBaseId = py::cast<uint32_t>(item["spawn_base_id"]);
                    decoded.request.spawnGeneration = py::cast<uint32_t>(item["spawn_generation"]);
                    decoded.request.systemSeed = py::cast<uint32_t>(item["system_seed"]);
                    decoded.request.simulationStep = py::cast<uint32_t>(item["simulation_step"]);
                    decoded.request.continuationTimeTicks = py::cast<uint64_t>(item["simulation_time_ticks"]);
                    decoded.request.deltaTime = py::cast<float>(item["delta_time"]);
                    decoded.request.simulate = py::cast<bool>(item["simulate"]);
                    decoded.request.render = py::cast<bool>(item["render"]);
                    decoded.request.offscreenPolicy =
                        DecodeParticleOffscreenPolicy(py::cast<std::string>(item["offscreen_policy"]));
                    decoded.request.forceSimulation = py::cast<bool>(item["force_simulation"]);
                    decoded.request.boundsMode =
                        DecodeParticleBoundsMode(py::cast<std::string>(item["bounds_mode"]));
                    decoded.request.manualBoundsLower =
                        DecodeParticleBoundsVector(item["manual_bounds_lower"], "GPU particle manual_bounds_lower");
                    decoded.request.manualBoundsUpper =
                        DecodeParticleBoundsVector(item["manual_bounds_upper"], "GPU particle manual_bounds_upper");
                    const py::sequence prerollSteps = py::cast<py::sequence>(item["preroll_steps"]);
                    if (prerollSteps.size() > 4096)
                        throw std::invalid_argument("GPU particle preroll exceeds 4096 fixed steps");
                    decoded.prerollRequests.reserve(prerollSteps.size());
                    uint32_t substepIndex = 0;
                    for (const py::handle stepValue : prerollSteps) {
                        if (!py::isinstance<py::dict>(stepValue))
                            throw std::invalid_argument("GPU particle preroll steps must be dictionaries");
                        const py::dict step = py::reinterpret_borrow<py::dict>(stepValue);
                        for (const char *field : {"spawn_count", "spawn_base_id", "spawn_generation", "system_seed",
                                                  "simulation_step", "simulation_time_ticks", "delta_time"}) {
                            if (!step.contains(field))
                                throw std::invalid_argument(std::string("GPU particle preroll step is missing ") + field);
                        }
                        auto request = decoded.request;
                        request.substepIndex = substepIndex++;
                        request.spawnCount = py::cast<uint32_t>(step["spawn_count"]);
                        request.spawnBaseId = py::cast<uint32_t>(step["spawn_base_id"]);
                        request.spawnGeneration = py::cast<uint32_t>(step["spawn_generation"]);
                        request.systemSeed = py::cast<uint32_t>(step["system_seed"]);
                        request.simulationStep = py::cast<uint32_t>(step["simulation_step"]);
                        request.continuationTimeTicks = py::cast<uint64_t>(step["simulation_time_ticks"]);
                        request.deltaTime = py::cast<float>(step["delta_time"]);
                        request.simulate = true;
                        request.render = false;
                        request.offscreenPolicy = particle::GpuParticleOffscreenPolicy::AlwaysSimulate;
                        request.forceSimulation = true;
                        decoded.prerollRequests.push_back(request);
                    }
                    decoded.request.substepIndex = substepIndex;
                    decoded.transforms =
                        DecodeGpuParticleTransforms(py::cast<py::buffer>(item["transforms"]));
                    items.push_back(std::move(decoded));
                }
                return manager->BeginFrameBatch(graphInstanceId, items);
            },
            py::arg("graph_instance_id"), py::arg("items"),
            "Internal graph-instance GPU particle batch scheduling hook")
        .def(
            "_set_gpu_particle_emitter_playing",
            [](Infernux &self, uint64_t emitterId, bool playing) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager && manager->SetEmitterPlaying(emitterId, playing);
            },
            py::arg("emitter_id"), py::arg("playing"),
            "Set one GPU emitter's graph-owned runtime playing state")
        .def(
            "_reset_gpu_particle_emitter",
            [](Infernux &self, uint64_t emitterId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager && manager->Reset(emitterId);
            },
            py::arg("emitter_id"), "Reset one GPU emitter at the next simulation boundary")
        .def(
            "_gpu_particle_artifact_revision",
            [](Infernux &self, uint64_t emitterId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager ? manager->ActiveArtifactRevision(emitterId) : uint64_t{0};
            },
            py::arg("emitter_id"), "Return the active GPU particle artifact revision")
        .def(
            "_gpu_particle_state_was_preserved",
            [](Infernux &self, uint64_t emitterId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager && manager->ActiveStateWasPreserved(emitterId);
            },
            py::arg("emitter_id"), "Return whether the latest GPU particle revision retained resident state")
        .def(
            "_gpu_particle_output_count",
            [](Infernux &self, uint64_t emitterId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager ? manager->ActiveOutputCount(emitterId) : size_t{0};
            },
            py::arg("emitter_id"), "Return the active GPU particle rendering output count")
        .def(
            "_capture_gpu_particle_state",
            [](Infernux &self, uint64_t graphInstanceId, uint64_t emitterId, uint64_t artifactRevision, uint32_t firstRow,
               uint32_t rowCount, const std::vector<std::tuple<uint32_t, uint32_t, rhi::ComputeScalarType>> &selection) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                if (!manager)
                    throw std::runtime_error("GPU particle capture requires an initialized renderer");
                std::vector<particle::GpuParticleStateField> fields;
                fields.reserve(selection.size());
                for (const auto &[offset, count, scalar] : selection)
                    fields.push_back({offset, count, scalar});
                return manager->CaptureState(graphInstanceId, emitterId, artifactRevision, firstRow, rowCount,
                                             std::move(fields));
            },
            py::arg("graph_instance_id"), py::arg("emitter_id"), py::arg("artifact_revision"), py::arg("first_row"),
            py::arg("row_count"), py::arg("fields"))
        .def(
            "_request_gpu_particle_diagnostics",
            [](Infernux &self, uint64_t graphInstanceId, uint32_t sampleFrames, uint32_t stateSampleCount) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager ? manager->RequestDiagnostics(graphInstanceId, sampleFrames, stateSampleCount)
                               : uint64_t{0};
            },
            py::arg("graph_instance_id"), py::arg("sample_frames") = 60, py::arg("state_sample_count") = 0,
            "Request one asynchronous GPU particle counter, bounds, and optional bounded-state snapshot")
        .def(
            "_poll_gpu_particle_diagnostics",
            [](Infernux &self, uint64_t requestId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                const auto snapshot = manager ? manager->QueryDiagnostics(requestId)
                                              : particle::GpuParticleDiagnosticSnapshot{};
                py::dict result;
                result["request_id"] = snapshot.requestId;
                result["graph_instance_id"] = snapshot.graphInstanceId;
                switch (snapshot.status) {
                case particle::GpuParticleDiagnosticStatus::Pending:
                    result["status"] = "pending";
                    break;
                case particle::GpuParticleDiagnosticStatus::Completed:
                    result["status"] = "completed";
                    break;
                case particle::GpuParticleDiagnosticStatus::Inactive:
                    result["status"] = "inactive";
                    break;
                case particle::GpuParticleDiagnosticStatus::Failed:
                    result["status"] = "failed";
                    break;
                default:
                    result["status"] = "unknown";
                    break;
                }
                result["error"] = snapshot.error;
                py::list emitters;
                for (const auto &emitter : snapshot.emitters) {
                    py::dict item;
                    item["emitter_id"] = emitter.emitterId;
                    item["emitter_index"] = emitter.emitterIndex;
                    item["capacity"] = emitter.capacity;
                    item["free_count"] = emitter.freeCount;
                    item["alive_count"] = emitter.aliveCount;
                    item["visible_count"] = emitter.visibleCount;
                    item["dropped_count"] = emitter.droppedCount;
                    item["initialized_spawn_count"] = emitter.initializedSpawnCount;
                    item["collision_hit_count"] = emitter.collisionHitCount;
                    item["collision_response_count"] = emitter.collisionResponseCount;
                    item["collision_trigger_count"] = emitter.collisionTriggerCount;
                    item["collision_enter_count"] = emitter.collisionEnterCount;
                    item["collision_stay_count"] = emitter.collisionStayCount;
                    item["collision_exit_count"] = emitter.collisionExitCount;
                    item["collision_max_outward_speed"] = emitter.collisionMaxOutwardSpeed;
                    item["collision_max_tangent_speed"] = emitter.collisionMaxTangentSpeed;
                    item["collision_candidate_overflow_count"] = emitter.collisionCandidateOverflowCount;
                    item["contact_overflow_count"] = emitter.contactOverflowCount;
                    item["contact_work_item_overflow_count"] = emitter.contactWorkItemOverflowCount;
                    item["contact_current_simulation_step"] = emitter.contactCurrentSimulationStep;
                    item["contact_reset_serial"] = emitter.contactResetSerial;
                    item["contact_current_record_count"] = emitter.contactCurrentRecordCount;
                    item["contact_work_item_count"] = emitter.contactWorkItemCount;
                    item["contact_max_per_particle"] = emitter.contactMaxPerParticle;
                    item["multi_contact_particle_count"] = emitter.multiContactParticleCount;
                    item["contact_retained_order_hash"] = emitter.contactRetainedOrderHash;
                    item["contact_dropped_order_hash"] = emitter.contactDroppedOrderHash;
                    item["contact_min_particle_index"] = emitter.contactMinParticleIndex;
                    item["contact_max_particle_index"] = emitter.contactMaxParticleIndex;
                    item["prepared_spawn_count"] = emitter.preparedSpawnCount;
                    item["prepared_spawn_base_id"] = emitter.preparedSpawnBaseId;
                    item["prepared_spawn_generation"] = emitter.preparedSpawnGeneration;
                    item["spawn_overflow_count"] = emitter.spawnOverflowCount;
                    item["accepted_spawn_total"] = emitter.acceptedSpawnTotal;
                    item["queued_burst_count"] = emitter.queuedBurstCount;
                    item["consuming_burst_count"] = emitter.consumingBurstCount;
                    item["accepting_burst_requests"] = emitter.acceptingBurstRequests;
                    item["gpu_emitter_playing"] = emitter.gpuEmitterPlaying;
                    item["event_overflow_counts"] = emitter.eventOverflowCounts;
                    item["event_enqueue_counts"] = emitter.eventEnqueueCounts;
                    item["event_complete_counts"] = emitter.eventCompleteCounts;
                    item["bounds_mode"] = emitter.boundsMode == particle::GpuParticleBoundsMode::Manual
                                               ? "manual"
                                               : "automatic";
                    item["bounds_valid"] = emitter.boundsValid;
                    item["bounds_lower"] = emitter.boundsLower;
                    item["bounds_upper"] = emitter.boundsUpper;
                    py::list stateSamples;
                    for (const auto &sample : emitter.stateSamples) {
                        py::dict state;
                        state["slot_index"] = sample.slotIndex;
                        state["lifecycle_flags"] = sample.lifecycleFlags;
                        state["spawn_generation"] = sample.spawnGeneration;
                        state["raw_words"] = sample.words;
                        stateSamples.append(std::move(state));
                    }
                    item["state_samples"] = std::move(stateSamples);
                    emitters.append(std::move(item));
                }
                result["emitters"] = std::move(emitters);
                return result;
            },
            py::arg("request_id"), "Poll one asynchronous GPU particle counter-and-bounds snapshot")
        .def(
            "_request_gpu_particle_view_diagnostics",
            [](Infernux &self, uint64_t graphInstanceId, const std::string &view, uint64_t cameraComponentId) {
                if (view != "scene" && view != "game")
                    throw py::value_error("particle view must be 'scene' or 'game'");
                auto *renderer = self.GetRenderer();
                return renderer ? renderer->RequestGpuParticleViewDiagnostics(view == "game", graphInstanceId,
                                                                               cameraComponentId)
                                : uint64_t{0};
            },
            py::arg("graph_instance_id"), py::arg("view"), py::arg("camera_component_id") = 0,
            "Request one asynchronous per-view GPU particle cull-and-draw snapshot")
        .def(
            "_poll_gpu_particle_view_diagnostics",
            [](Infernux &self, const std::string &view, uint64_t requestId, uint64_t cameraComponentId) {
                if (view != "scene" && view != "game")
                    throw py::value_error("particle view must be 'scene' or 'game'");
                auto *renderer = self.GetRenderer();
                const auto snapshot = renderer
                                          ? renderer->QueryGpuParticleViewDiagnostics(view == "game", requestId,
                                                                                      cameraComponentId)
                                          : particle::GpuParticleViewDiagnosticSnapshot{};
                py::dict result;
                result["request_id"] = snapshot.requestId;
                result["graph_instance_id"] = snapshot.graphInstanceId;
                result["view"] = view;
                result["camera_component_id"] = snapshot.cameraComponentId;
                result["render_view_id"] = snapshot.renderViewId;
                switch (snapshot.status) {
                case particle::GpuParticleViewDiagnosticStatus::Pending:
                    result["status"] = "pending";
                    break;
                case particle::GpuParticleViewDiagnosticStatus::Completed:
                    result["status"] = "completed";
                    break;
                case particle::GpuParticleViewDiagnosticStatus::Failed:
                    result["status"] = "failed";
                    break;
                default:
                    result["status"] = "unknown";
                    break;
                }
                result["error"] = snapshot.error;
                py::list outputs;
                for (const auto &output : snapshot.outputs) {
                    py::dict item;
                    item["output_id"] = output.outputId;
                    item["output_stable_id"] = output.outputStableId;
                    item["emitter_id"] = output.emitterId;
                    item["emitter_index"] = output.emitterIndex;
                    item["capacity"] = output.capacity;
                    item["source_count"] = output.sourceCount;
                    item["visible_count"] = output.visibleCount;
                    item["draw_vertex_count"] = output.drawVertexCount;
                    item["draw_instance_count"] = output.drawInstanceCount;
                    item["sort_mode"] = ParticleSortModeName(output.sortMode);
                    item["sort_group_count_x"] = output.sortGroupCountX;
                    item["resident_view_binding_count"] = output.residentViewBindingCount;
                    item["sorter_allocated"] = output.sorterAllocated;
                    item["bounds_valid"] = output.boundsValid;
                    item["coarse_rejected"] = output.coarseRejected;
                    item["cull_mode"] = output.cullMode == particle::GpuParticleCullMode::RibbonSegments
                                                ? "ribbon_segments"
                                                : "instances";
                    outputs.append(std::move(item));
                }
                result["outputs"] = std::move(outputs);
                return result;
            },
            py::arg("view"), py::arg("request_id"), py::arg("camera_component_id") = 0,
            "Poll one asynchronous per-view GPU particle cull-and-draw snapshot")
        .def(
            "_gpu_particle_vector_field_generation",
            [](Infernux &self, uint64_t emitterId, uint32_t interfaceIndex) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager ? manager->ActiveVectorFieldGeneration(emitterId, interfaceIndex) : uint64_t{0};
            },
            py::arg("emitter_id"), py::arg("interface_index"),
            "Return the active GPU Vector Field generation for validation")
        .def(
            "_gpu_particle_output_render_queue",
            [](Infernux &self, uint64_t emitterId, uint64_t outputId) {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                return manager ? manager->ActiveOutputRenderQueue(emitterId, outputId) : int32_t{-1};
            },
            py::arg("emitter_id"), py::arg("output_id"), "Return the active GPU particle output render queue")
        .def(
            "_gpu_particle_output_semantics",
            [](Infernux &self, uint64_t emitterId, uint64_t outputId) -> py::object {
                auto *renderer = self.GetRenderer();
                auto *manager = renderer ? renderer->GetParticleGpuSystemManager() : nullptr;
                const auto semantics =
                    manager ? manager->ActiveOutputSemantics(emitterId, outputId) : std::nullopt;
                if (!semantics)
                    return py::none();
                py::dict result;
                result["receive_scene_lighting"] = semantics->receiveSceneLighting;
                result["receive_shadows"] = semantics->receiveShadows;
                result["cast_shadows"] = semantics->castShadows;
                result["soft_particles"] = semantics->softParticles;
                result["soft_distance"] = semantics->softDistance;
                result["sort_mode"] = ParticleSortModeName(semantics->sortMode);
                return result;
            },
            py::arg("emitter_id"), py::arg("output_id"), "Return the active GPU particle output semantics")
        // ========================================================================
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
        .def("get_camera_render_graph", [](Infernux &self, uint64_t cameraComponentId) -> SceneRenderGraph * {
            auto *renderer = self.GetRenderer();
            return renderer ? renderer->GetCameraRenderGraph(cameraComponentId) : nullptr;
        }, py::arg("camera_component_id") = 0, py::return_value_policy::reference);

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
