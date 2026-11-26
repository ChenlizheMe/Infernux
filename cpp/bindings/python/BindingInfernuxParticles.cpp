/**
 * @file BindingInfernuxParticles.cpp
 * @brief Python bindings for GPU particle program decoding, execution batches, and diagnostics.
 */

#include "BindingInfernuxInternal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <function/renderer/particle/ParticleGpuSystemManager.h>
#include <function/renderer/particle/ParticleSceneSources.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace infernux;
namespace py = pybind11;

namespace
{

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

std::vector<particle::GpuParticleOutputProgram> DecodeAuthoringParticlePrograms(
    InxRenderer &renderer,
    const std::vector<std::tuple<std::string, std::shared_ptr<InxMaterial>, bool, bool, bool>> &sources)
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

namespace infernux::infernux_binding
{

void BindInfernuxParticleTypes(py::module_ &m)
{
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
}

void BindInfernuxParticleMethods(py::class_<Infernux> &cls)
{
    cls.def(
           "_prepare_authoring_particle_programs",
           [](Infernux &self,
              const std::vector<std::tuple<std::string, std::shared_ptr<InxMaterial>, bool, bool, bool>> &sources) {
               auto &renderer = RequireRenderer(self);
               renderer.SetAuthoringParticlePrograms(DecodeAuthoringParticlePrograms(renderer, sources));
           },
           py::arg("sources"))
        .def(
            "_replace_gpu_particle_graph",
            [](Infernux &self, uint64_t graphInstanceId, const py::sequence &encodedPrograms,
               const std::vector<uint64_t> &removeIds)
                -> std::pair<particle::GpuParticlePublicationStatus, std::string> {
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
            py::arg("graph_instance_id"), py::arg("programs"), py::arg("remove_ids") = std::vector<uint64_t>{},
            "Internal control-plane publication for one saved ParticleGraph revision")
        .def(
            "_replace_gpu_particle_graphs",
            [](Infernux &self,
               const py::sequence &encodedGraphs) -> std::pair<particle::GpuParticlePublicationStatus, std::string> {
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
            py::arg("graphs"), "Internal atomic publication for several saved ParticleGraph instances")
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
                    for (const char *field :
                         {"emitter_id", "preroll_steps", "spawn_count", "spawn_base_id", "spawn_generation",
                          "system_seed", "simulation_step", "simulation_time_ticks", "delta_time", "transforms",
                          "simulate", "render", "offscreen_policy", "force_simulation", "bounds_mode",
                          "manual_bounds_lower", "manual_bounds_upper", "owner_layer_mask"}) {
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
                    decoded.request.boundsMode = DecodeParticleBoundsMode(py::cast<std::string>(item["bounds_mode"]));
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
                                throw std::invalid_argument(std::string("GPU particle preroll step is missing ") +
                                                            field);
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
                    decoded.transforms = DecodeGpuParticleTransforms(py::cast<py::buffer>(item["transforms"]));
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
            py::arg("emitter_id"), py::arg("playing"), "Set one GPU emitter's graph-owned runtime playing state")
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
            [](Infernux &self, uint64_t graphInstanceId, uint64_t emitterId, uint64_t artifactRevision,
               uint32_t firstRow, uint32_t rowCount,
               const std::vector<std::tuple<uint32_t, uint32_t, rhi::ComputeScalarType>> &selection) {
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
                const auto snapshot =
                    manager ? manager->QueryDiagnostics(requestId) : particle::GpuParticleDiagnosticSnapshot{};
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
                    item["bounds_mode"] =
                        emitter.boundsMode == particle::GpuParticleBoundsMode::Manual ? "manual" : "automatic";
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
                const auto snapshot =
                    renderer ? renderer->QueryGpuParticleViewDiagnostics(view == "game", requestId, cameraComponentId)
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
                const auto semantics = manager ? manager->ActiveOutputSemantics(emitterId, outputId) : std::nullopt;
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
            py::arg("emitter_id"), py::arg("output_id"), "Return the active GPU particle output semantics");
}

} // namespace infernux::infernux_binding
