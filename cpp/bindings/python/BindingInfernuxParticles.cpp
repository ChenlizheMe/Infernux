/**
 * @file BindingInfernuxParticles.cpp
 * @brief Python bindings for GPU particle program decoding, execution batches, and diagnostics.
 */

#include "BindingInfernuxInternal.h"
#include "ParticlePythonDecode.h"

#include <function/renderer/particle/ParticleGpuSystemManager.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace infernux;
namespace py = pybind11;

namespace
{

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

                auto programs = DecodeGpuParticleEmitterPrograms(encodedPrograms, ShaderCodeTarget::SpirV);
                if (const std::string resolveError = ResolveGpuParticleOutputPrograms(*renderer, programs);
                    !resolveError.empty())
                    return {particle::GpuParticlePublicationStatus::Failed, resolveError};
                std::string error;
                particle::GpuParticleGraphProgram graphProgram;
                graphProgram.graphInstanceId = graphInstanceId;
                graphProgram.emitters = std::move(programs);
                graphProgram.removeEmitterIds = removeIds;
                const auto status = manager->ApplyGraph(graphProgram, &error, !self.HasActiveFrameDriver());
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

                auto graphPrograms = DecodeGpuParticleGraphBatch(encodedGraphs, ShaderCodeTarget::SpirV);
                for (auto &graphProgram : graphPrograms) {
                    if (const std::string resolveError =
                            ResolveGpuParticleOutputPrograms(*renderer, graphProgram.emitters);
                        !resolveError.empty())
                        return {particle::GpuParticlePublicationStatus::Failed, resolveError};
                }
                std::string error;
                const auto status = manager->ApplyGraphs(graphPrograms, &error, !self.HasActiveFrameDriver());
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
                const auto items = DecodeGpuParticleBatchFrameItems(encodedItems, renderer->GetNextFrameIndex());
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
