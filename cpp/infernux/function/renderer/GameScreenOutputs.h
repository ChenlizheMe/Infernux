#pragma once

// Internal owner implementation for the renderer and its frame submission.
#include "GameScreenOutput.h"
#include "RenderWorld.h"
#include "SceneMeshStatistics.h"
#include "SceneRenderTarget.h"
#include "core/threading/FrameWorkOwner.h"
#include "function/scene/SceneManager.h"
#include "function/scene/SceneRenderBridge.h"
#include "gui/InxGUI.h"
#include "host/RendererBackendHost.h"
#include "rhi/RhiRenderTexture.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <core/log/InxLog.h>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace infernux
{
/// Device-owner-thread registry. It allocates images through existing RHI,
/// contributes to the existing frame plan, and never owns a device/queue/renderer.
class GameScreenOutputs final
{
  public:
    struct PixelStorage
    {
        std::shared_ptr<rhi::RenderTexture> texture;
        mutable uint64_t textureId = 0;
        mutable bool registered = false;
        mutable bool guiDisplayEncoded = false;
        mutable std::vector<uint64_t> guiDescriptors;
    };
    struct Slot
    {
        std::shared_ptr<PixelStorage> pixels = std::make_shared<PixelStorage>();
        std::shared_ptr<SceneRenderTarget> target;
    };
    struct Output
    {
        struct PendingSample
        {
            std::shared_ptr<const GameScreenSample> sample;
            std::shared_ptr<GameScreenStatisticsCapture> statistics;
        };

        uint64_t worldId = 0, generation = 1, nextSequence = 1, nextSlot = 1;
        const rhi::RenderViewId id = rhi::AllocateRenderViewId();
        GameScreenOutputConfig config;
        rhi::SampleCount samples = rhi::SampleCount::One;
        bool retired = false;
        uint64_t liveGuiTextureId = 0;
        uint64_t guiRecordedSequence = 0, guiRecordingCount = 0;
        uint64_t presentedSequence = 0, presentedCount = 0, presentedNs = 0;
        uint64_t deferredGuiSequence = 0;
        uint64_t slotStalls = 0;
        GameScreenColorContract colorContract;
        OwnedDiagnostic colorDiagnostic;
        OwnedDiagnostic preserveColorDiagnostic;
        OwnedDiagnostic allocationDiagnostic;
        bool workWithheld = false;
        bool waitingForPublication = false;
        bool forceSample = false, requiredBufferWork = false;
        std::optional<bool> hasScreenCamera;
        uint64_t activeAuthoringSceneId = 0;
        bool statisticsRequested = false;
        uint64_t statisticsAcceptedGeneration = 0;
        GameScreenStatisticsSample statistics;
        std::string error;
        std::string publicationWaitReason;
        std::vector<std::shared_ptr<Slot>> slots;
        std::shared_ptr<Slot> work;
        std::shared_ptr<const GameScreenAdmission> admission;
        std::shared_ptr<const GameScreenSample> front, lastAccepted, inFlight;
        std::shared_ptr<const GameScreenSample> retainedPresentation;
        struct SequenceFrameStamp
        {
            uint64_t sequence = 0;
            uint64_t simulationEpoch = 0;
            uint64_t completedWorldFrame = 0;
        };
        std::array<SequenceFrameStamp, 16> sequenceFrames{};
        size_t sequenceFrameCursor = 0;
        std::vector<PendingSample> pending;
        std::shared_ptr<const RenderWorldFrame> acceptedSource;
        std::weak_ptr<const RenderWorldFrame> omittedSource;
        struct Consumer
        {
            GameScreenOutputConfig config;
            GameScreenConsumerKind kind = GameScreenConsumerKind::Presentation;
        };
        std::map<std::string, Consumer> consumers;

        const std::shared_ptr<const GameScreenSample> &PresentationFallback() const noexcept
        {
            if (front && front->generation != generation)
                return front;
            return retainedPresentation;
        }

        bool HasPresentationConsumer(bool includeHidden = false) const
        {
            return std::any_of(consumers.begin(), consumers.end(), [includeHidden](const auto &entry) {
                return entry.second.kind == GameScreenConsumerKind::Presentation ||
                       (includeHidden && entry.second.kind == GameScreenConsumerKind::HiddenPresentation);
            });
        }
    };

    GameScreenOutputs(rhi::RendererBackendHost &core, InxGUI &gui) : m_core(core), m_gui(gui)
    {
    }
    std::shared_ptr<Output> Touch(uint64_t worldId)
    {
        return Ensure(worldId);
    }
    rhi::SampleCount Samples() const noexcept
    {
        return m_samples;
    }

    bool Request(const std::string &consumer, uint64_t worldId, const GameScreenOutputConfig &config,
                 GameScreenConsumerKind kind = GameScreenConsumerKind::Presentation)
    {
        if (consumer.empty() || !worldId || !config.width || !config.height)
            throw std::invalid_argument(
                "Game screen request needs a stable consumer, actual World and positive extent");
        auto output = Ensure(worldId);
        const auto existing = output->consumers.find(consumer);
        if (existing != output->consumers.end() && existing->second.config == config && existing->second.kind == kind)
            return false;
        for (const auto &[other, requested] : output->consumers)
            if (kind != GameScreenConsumerKind::Required && other != consumer &&
                requested.kind != GameScreenConsumerKind::Required && !(requested.config == config))
                throw std::invalid_argument("Consumers of one World screen output requested different raster sizes");
        const bool first = output->consumers.empty() && !output->requiredBufferWork;
        output->consumers[consumer] = {config, kind};
        if ((kind != GameScreenConsumerKind::Required || first) && !(output->config == config)) {
            output->config = config;
            Reconfigure(*output);
        }
        return true;
    }

    std::vector<uint64_t> Release(const std::string &consumer, uint64_t keepWorld = 0)
    {
        std::vector<uint64_t> emptied;
        for (auto &[world, output] : m_outputs) {
            if (world == keepWorld || !output->consumers.erase(consumer) || !output->consumers.empty() ||
                output->requiredBufferWork)
                continue;
            Reconfigure(*output, false);
            output->front.reset();
            output->retainedPresentation.reset();
            output->lastAccepted.reset();
            output->inFlight.reset();
            output->pending.clear();
            output->acceptedSource.reset();
            emptied.push_back(world);
        }
        return emptied;
    }

    void SetSamples(rhi::SampleCount samples)
    {
        m_samples = samples;
        for (auto &[world, output] : m_outputs)
            if (output->samples != samples) {
                output->samples = samples;
                output->work.reset();
                output->admission.reset();
                output->inFlight.reset();
                Reconfigure(*output);
                output->forceSample = true;
            }
    }

    void InvalidatePresentation()
    {
        for (auto &[world, output] : m_outputs) {
            output->work.reset();
            output->admission.reset();
            output->inFlight.reset();
            output->forceSample = true;
        }
    }

    std::shared_ptr<Output> Find(uint64_t worldId) const
    {
        const auto found = m_outputs.find(worldId);
        return found == m_outputs.end() ? nullptr : found->second;
    }

    GameScreenOutputConfig Config(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output ? output->config : m_defaultConfig;
    }

    void SetDefaultConfig(const GameScreenOutputConfig &config)
    {
        m_defaultConfig = config;
        for (auto &[world, output] : m_outputs)
            if (output->consumers.empty() && !output->requiredBufferWork)
                output->config = config;
    }

    bool Requested(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output && !output->retired && (!output->consumers.empty() || output->requiredBufferWork);
    }

    bool Required(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output && (output->requiredBufferWork ||
                          std::any_of(output->consumers.begin(), output->consumers.end(), [](const auto &entry) {
                              return entry.second.kind == GameScreenConsumerKind::Required;
                          }));
    }

    void RequestPausedPublications(SceneManager &scenes)
    {
        auto &bridge = SceneRenderBridge::Instance();
        for (const auto &[worldId, output] : m_outputs) {
            if ((output->front && output->front->generation == output->generation) ||
                !output->HasPresentationConsumer())
                continue;
            auto *world = scenes.FindRuntimeWorld(worldId);
            if (!world || !world->simulation.isPaused || world->pausedAuthor.Pending() ||
                world->simulation.stepFrameOpen)
                continue;
            const auto publication = bridge.AcquireLatestDisplayPublication(worldId);
            if (publication && publication->screenConfig && publication->screenConfig->outputId == output->id &&
                publication->screenConfig->generation == output->generation &&
                publication->screenConfig->config == output->config)
                continue;
            // A World can pause while its first view is still being prepared.
            // The existing Game subscription must survive that missed publication.
            const WorldExecutionScope scope(world);
            scenes.RequestPausedAuthorPresentation();
        }
    }

    void RequestSample(const std::string &consumer, uint64_t worldId)
    {
        const auto output = Find(worldId);
        if (!output || !output->consumers.count(consumer) ||
            output->consumers.at(consumer).kind != GameScreenConsumerKind::Required)
            throw std::invalid_argument("Explicit screen sampling needs an active Required consumer");
        output->forceSample = true;
    }

    std::vector<uint64_t> SyncRequiredBufferWork(const std::unordered_set<uint64_t> &required)
    {
        for (const auto world : required)
            Ensure(world)->requiredBufferWork = true;
        std::vector<uint64_t> emptied;
        for (auto &[world, output] : m_outputs)
            if (output->requiredBufferWork && !required.count(world)) {
                output->requiredBufferWork = false;
                if (output->consumers.empty()) {
                    Reconfigure(*output, false);
                    output->work.reset();
                    output->admission.reset();
                    output->front.reset();
                    output->retainedPresentation.reset();
                    output->lastAccepted.reset();
                    output->inFlight.reset();
                    output->pending.clear();
                    emptied.push_back(world);
                }
            }
        return emptied;
    }

    bool Due(uint64_t worldId, const std::shared_ptr<const RenderWorldFrame> &source, bool refresh = false) const
    {
        const auto output = Find(worldId);
        if (!source || !output || output->retired || (output->consumers.empty() && !output->requiredBufferWork))
            return false;
        // Park the hidden tab after accepting the first frame for this generation.
        if (!refresh && !output->forceSample && output->lastAccepted &&
            output->lastAccepted->generation == output->generation && !output->HasPresentationConsumer() &&
            !Required(worldId))
            return false;
        if (refresh || output->work || output->acceptedSource != source || output->forceSample ||
            output->requiredBufferWork)
            return true;

        const auto *world = SceneManager::Instance().FindRuntimeWorld(worldId);
        if (!world || !world->simulation.isPlaying || !world->simulation.isPaused || !output->lastAccepted ||
            output->lastAccepted->generation != output->generation || output->omittedSource.lock() == source)
            return false;
        const auto &simulation = world->simulation;
        return !simulation.isStepping && !simulation.pausedStepPending && !simulation.stepFrameOpen &&
               output->HasPresentationConsumer();
    }

    void ObserveAuthoringScene(uint64_t worldId, uint64_t sceneId)
    {
        const auto output = Find(worldId);
        if (!output || output->activeAuthoringSceneId == sceneId)
            return;
        // A resident additive Scene can become active with the same output
        // and raster. Keep its old completed pixels until the new Scene draws.
        if (output->activeAuthoringSceneId) {
            ++output->generation;
            RejectUnsubmittedSource(worldId);
        }
        output->activeAuthoringSceneId = sceneId;
    }

    void ObserveScreenCamera(uint64_t worldId, bool present)
    {
        const auto output = Find(worldId);
        if (!output || output->hasScreenCamera == present)
            return;
        if (output->HasPresentationConsumer())
            m_gui.RequestFrame();
        if (present && output->hasScreenCamera == false)
            output->forceSample = true;
        output->hasScreenCamera = present;
    }

    bool Prepare(uint64_t worldId, const std::shared_ptr<const RenderWorldFrame> &source,
                 std::shared_ptr<const RenderWorldPublication> publication = {}, bool refresh = false)
    {
        const auto output = Find(worldId);
        if (!Due(worldId, source, refresh))
            return false;
        if (output->work)
            return true;
        if (publication && !publication->screenConfig) {
            output->waitingForPublication = true;
            output->publicationWaitReason = "Completed World frame has no sealed screen admission";
            return false;
        }
        if (!publication && SceneManager::Instance().IsRuntimeWorldManagementActive())
            throw std::logic_error("Runtime screen source requires its completed World publication");
        const auto raster =
            publication ? *publication->screenConfig
                        : GameScreenSourceConfig{output->id, output->generation, output->config, output->samples};
        if (raster.outputId != output->id)
            throw std::logic_error("Sealed screen admission belongs to a different logical output");
        for (const auto &camera : source->Views())
            if (!camera.editorView && !camera.renderToTexture &&
                (camera.outputWidth != raster.config.width || camera.outputHeight != raster.config.height)) {
                output->waitingForPublication = true;
                output->workWithheld = true;
                return false;
            }
        output->waitingForPublication = raster.generation != output->generation;
        output->publicationWaitReason =
            output->waitingForPublication ? "Waiting for a new completed World frame for the requested raster" : "";
        const auto admit = [&output, &source, &publication, &raster](const std::shared_ptr<Slot> &slot) {
            auto admission = std::make_shared<GameScreenAdmission>();
            admission->worldId = output->worldId;
            admission->generation = raster.generation;
            admission->outputId = raster.outputId;
            admission->config = raster.config;
            admission->samples = raster.samples;
            admission->source = source;
            admission->publication = publication;
            output->work = slot;
            output->admission = std::move(admission);
        };
        for (const auto &slot : output->slots) {
            const auto image = slot->pixels->texture->Acquire();
            if (image->width != raster.config.width || image->height != raster.config.height ||
                image->description.samples != raster.samples || image->description.filter != raster.config.filter)
                continue;
            if (slot->pixels.use_count() == 1 &&
                std::none_of(slot->pixels->guiDescriptors.begin(), slot->pixels->guiDescriptors.end(),
                             [this](uint64_t id) { return m_gui.IsTextureReferencedByCurrentDrawData(id); })) {
                admit(slot);
                output->workWithheld = false;
                output->allocationDiagnostic.Reset();
                output->error.clear();
                return true;
            }
        }
        const size_t limit = static_cast<size_t>(m_core.GetMaxFramesInFlight()) * 2 + 2;
        if (output->slots.size() >= limit) {
            ++output->slotStalls;
            output->workWithheld = true;
            return false;
        }
        try {
            auto slot = std::make_shared<Slot>();
            rhi::RenderTextureDesc desc;
            desc.width = raster.config.width;
            desc.height = raster.config.height;
            desc.filter = raster.config.filter;
            desc.colorFormat = rhi::PixelFormat::RGBA16SFloat;
            desc.depthFormat = m_core.FindSampledDepthFormat();
            desc.sampledDepth = true;
            desc.samples = raster.samples;
            slot->pixels->texture = std::make_shared<rhi::RenderTexture>(
                m_core.GetRhiDevice(),
                "WorldScreen/" + std::to_string(output->id) + "/storage/" + std::to_string(output->nextSlot++), desc);
            slot->target = std::make_shared<SceneRenderTarget>(&m_core);
            slot->target->BindAttachments(slot->pixels->texture->Acquire());
            const auto generation = slot->pixels->texture->Acquire();
            m_images.push_back(generation->color);
            if (generation->multisampleColor)
                m_images.push_back(generation->multisampleColor);
            if (generation->depth)
                m_images.push_back(generation->depth);
            output->slots.push_back(slot);
            admit(slot);
            output->workWithheld = false;
            output->allocationDiagnostic.Reset();
            output->error.clear();
            return true;
        } catch (const std::exception &error) {
            output->error = error.what();
            if (!output->allocationDiagnostic)
                output->allocationDiagnostic = InxLog::GetInstance().CreateOwnedDiagnostic(
                    "WorldScreen/" + std::to_string(worldId), "screen.allocation");
            output->allocationDiagnostic.Set(LOG_ERROR, output->error);
            output->workWithheld = true;
            return false;
        }
    }

    SceneRenderTarget *Work(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output && output->work ? output->work->target.get() : nullptr;
    }

    std::shared_ptr<const GameScreenAdmission> Admitted(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output ? output->admission : nullptr;
    }

    std::shared_ptr<const void> WorkOwner(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output ? output->work : nullptr;
    }

    SceneRenderTarget *LatestTarget(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        if (!output)
            return nullptr;
        if (output->work)
            return output->work->target.get();
        if (output->lastAccepted)
            for (const auto &slot : output->slots)
                if (slot->pixels == output->lastAccepted->storageOwner)
                    return slot->target.get();
        return nullptr;
    }

    uint32_t AppendPreserve(rhi::FrameSubmissionHost &submission, uint64_t worldId,
                            const std::vector<uint32_t> &frameDependencies, bool color, bool depth)
    {
        const auto output = Find(worldId);
        const auto previous = output ? output->lastAccepted : nullptr;
        if (!output || !output->work || !output->admission || !previous ||
            previous->generation != output->admission->generation || (!color && !depth))
            return 0;
        const auto source = previous->image;
        const auto destination = output->work->pixels->texture->Acquire();
        if (source == destination)
            throw std::logic_error("A pinned screen sample was selected for writable work");
        const auto work = m_core.AppendScreenPreserveCopy(submission, output->id, source, destination,
                                                          frameDependencies, color, depth);
        if (work) {
            submission.Retain(std::const_pointer_cast<GameScreenSample>(previous));
            submission.Retain(output->work);
        }
        return work;
    }

    std::shared_ptr<const GameScreenSample> Acquire(uint64_t worldId) const
    {
        const auto output = Find(worldId);
        return output && !output->retired ? output->front : nullptr;
    }

    std::shared_ptr<const GameScreenSample> AcquireForReadback(uint64_t worldId,
                                                               uint64_t timeoutNanoseconds = 250'000'000)
    {
        Poll(true);
        const auto output = Find(worldId);
        if (!output || output->retired)
            return nullptr;
        if (!output->pending.empty()) {
            const auto ticket = output->pending.back().sample->completion;
            if (m_core.WaitWorkCompletion(ticket, timeoutNanoseconds))
                Poll(true);
        }
        return Acquire(worldId);
    }

    void AcknowledgePresentation(uint64_t worldId, rhi::RenderViewId outputId, uint64_t sequence, uint64_t acceptedNs)
    {
        const auto output = Find(worldId);
        if (output && output->id == outputId && sequence > output->presentedSequence) {
            output->presentedSequence = sequence;
            output->presentedNs = acceptedNs;
            ++output->presentedCount;
            for (const auto &stamp : output->sequenceFrames) {
                if (stamp.sequence == sequence && stamp.completedWorldFrame != 0) {
                    SceneManager::Instance().RecordPresentedWorldFrame(worldId, stamp.simulationEpoch,
                                                                       stamp.completedWorldFrame, acceptedNs);
                    break;
                }
            }
        }
    }

    GameScreenOutputStatus Status(uint64_t worldId) const
    {
        GameScreenOutputStatus result;
        result.worldId = worldId;
        const auto output = Find(worldId);
        if (!output)
            return result;
        result.outputId = output->id;
        result.generation = output->generation;
        result.requested = output->config;
        result.consumers = output->consumers.size();
        result.pendingSamples = output->pending.size();
        result.allocatedSlots = output->slots.size();
        result.hasCompletedSample = static_cast<bool>(output->front);
        result.guiRecordedSequence = output->guiRecordedSequence;
        result.guiRecordingCount = output->guiRecordingCount;
        result.presentedSequence = output->presentedSequence;
        result.presentedCount = output->presentedCount;
        result.presentedNs = output->presentedNs;
        result.slotStalls = output->slotStalls;
        result.hasPresentationConsumer = output->HasPresentationConsumer();
        result.hasRequiredConsumer = Required(worldId);
        result.admitted = output->admission;
        result.accepted = output->lastAccepted;
        result.completed = output->front;
        result.retainedPresentation = output->retainedPresentation;
        result.workWithheld = output->workWithheld;
        result.waitingForPublication = output->waitingForPublication;
        result.error = output->error;
        result.publicationWaitReason = output->publicationWaitReason;
        return result;
    }

    void WaitForPublication(uint64_t worldId, std::string reason)
    {
        if (const auto output = Find(worldId)) {
            output->waitingForPublication = !reason.empty();
            output->workWithheld = !reason.empty();
            output->publicationWaitReason = std::move(reason);
        }
    }

    void RejectUnsubmittedSource(uint64_t worldId)
    {
        if (const auto output = Find(worldId)) {
            if (output->admission)
                output->omittedSource = output->admission->source;
            output->work.reset();
            output->admission.reset();
            output->inFlight.reset();
        }
    }

    bool ValidateColorContract(uint64_t worldId, const GameScreenColorContract &contract, bool checkPrevious = true)
    {
        auto output = Ensure(worldId);
        if (!contract.hasColor) {
            output->colorDiagnostic.Reset();
            output->preserveColorDiagnostic.Reset();
            output->allocationDiagnostic.Reset();
            output->colorContract = {};
            output->error.clear();
            output->workWithheld = false;
            return true;
        }
        const auto previous = output->lastAccepted;
        const auto issue = contract.Check(checkPrevious && previous && output->admission &&
                                                  previous->generation == output->admission->generation
                                              ? std::optional{previous->displayEncoded}
                                              : std::nullopt);
        const bool mixedPrevious = issue == GameScreenColorIssue::PreservedFrame;
        if (contract.compatible)
            output->colorDiagnostic.Reset();
        if (checkPrevious && !mixedPrevious)
            output->preserveColorDiagnostic.Reset();
        if (issue != GameScreenColorIssue::None) {
            const std::string message = GameScreenColorMessage(issue);
            auto &diagnostic = mixedPrevious ? output->preserveColorDiagnostic : output->colorDiagnostic;
            if (!diagnostic)
                diagnostic = InxLog::GetInstance().CreateOwnedDiagnostic(
                    "WorldScreen/" + std::to_string(worldId),
                    mixedPrevious ? "screen.preserve_color_encoding" : "screen.color_encoding");
            diagnostic.Set(LOG_ERROR, message);
            output->error = message;
            output->workWithheld = true;
            if (checkPrevious)
                RejectUnsubmittedSource(worldId);
            return false;
        }
        if (checkPrevious) {
            output->colorContract = contract;
            output->error.clear();
        }
        return true;
    }

    void PublishOnCompletion(rhi::FrameSubmissionHost &submission, uint64_t worldId,
                             const std::shared_ptr<const RenderWorldFrame> &source, uint32_t completionWork,
                             const std::shared_ptr<GameScreenStatisticsCapture> &statistics,
                             std::vector<std::shared_ptr<const std::vector<std::string>>> cameraShaderGuids)
    {
        const auto output = Find(worldId);
        const auto admission = output ? output->admission : nullptr;
        if (!output || !output->work || !admission || !completionWork)
            throw std::logic_error("Game screen completion has no real stack work");
        if (admission->source != source || admission->worldId != worldId)
            throw std::logic_error("Screen work source changed after admission");
        output->pending.reserve(output->pending.size() + 1);
        auto sample = std::make_shared<GameScreenSample>();
        sample->cameraShaderGuids = std::move(cameraShaderGuids);
        sample->worldId = worldId;
        sample->generation = admission->generation;
        sample->sequence = output->nextSequence++;
        sample->outputId = output->id;
        sample->completedWorldFrame = source->CompletedWorldFrame();
        sample->pausedAuthorPresentation = source->IsPausedAuthorPresentation();
        sample->presentationRevision = source->PausedAuthor().revision;
        sample->baseCompletedWorldFrame = source->PausedAuthor().baseCompletedWorldFrame;
        sample->simulationEpoch = source->SimulationEpoch();
        sample->displayEncoded = output->colorContract.displayEncoded;
        sample->source = source;
        sample->admission = admission;
        sample->image = output->work->pixels->texture->Acquire();
        sample->storageOwner = output->work->pixels;
        output->inFlight = sample;
        output->sequenceFrames[output->sequenceFrameCursor++ % output->sequenceFrames.size()] = {
            sample->sequence, sample->simulationEpoch, sample->completedWorldFrame};
        const auto workOwner = output->work;
        submission.OnWorkAccepted(completionWork, [this, output, sample, source, admission, workOwner,
                                                   statistics](rhi::SubmissionTicket ticket) {
            sample->completion = ticket;
            sample->acceptedNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           std::chrono::steady_clock::now().time_since_epoch())
                                                           .count());
            m_core.WatchWorkCompletion(ticket, sample->receipt);
            sample->retirementEpoch = m_core.GetLastSubmittedCompletionEpoch();
            if (!output->retired) {
                output->acceptedSource = source;
                output->forceSample = false;
                if (statistics) {
                    output->statisticsRequested = false;
                    output->statisticsAcceptedGeneration = sample->generation;
                }
                output->pending.push_back({sample, statistics});
                output->lastAccepted = sample;
                if (output->inFlight == sample)
                    output->inFlight.reset();
                if (output->admission == admission) {
                    output->work.reset();
                    output->admission.reset();
                }
                if (admission->generation != output->generation) {
                    output->slots.erase(std::remove(output->slots.begin(), output->slots.end(), workOwner),
                                        output->slots.end());
                    m_core.GetRetirementQueue().RetireAfter(sample->retirementEpoch, [workOwner] {});
                }
            }
        });
        submission.Retain(sample);
        submission.Retain(statistics);
    }

    void Poll(bool forceObserve = false)
    {
        m_core.ObserveWorkCompletions(forceObserve ? 0 : m_core.GetFrameWorkOwner()->Opportunity());
        for (auto &[world, output] : m_outputs) {
            auto &pending = output->pending;
            const bool hadCurrentFrame = output->front && output->front->generation == output->generation;
            for (auto it = pending.begin(); it != pending.end();) {
                const auto &sample = it->sample;
                if (sample->receipt->Failed()) {
                    output->error = "Graphics work completion failed or its device owner stopped";
                    INXLOG_ERROR(output->error, ", World=", world);
                    it = pending.erase(it);
                    continue;
                }
                if (!sample->receipt->Succeeded()) {
                    ++it;
                    continue;
                }
                if (!output->retired) {
                    if (it->statistics && sample->generation == output->generation &&
                        sample->sequence > output->statistics.sequence) {
                        it->statistics->ResolveMeshReadbacks(m_core.GetRhiDevice());
                        output->statistics = {sample->generation, sample->sequence, it->statistics->totals};
                    }
                    if (!output->front || sample->sequence > output->front->sequence)
                        output->front = sample;
                }
                it = pending.erase(it);
            }
            if (!hadCurrentFrame && output->front && output->front->generation == output->generation) {
                output->retainedPresentation.reset();
                // A waiting Game panel may still have a static old image in its draw data.
                if (output->HasPresentationConsumer())
                    m_gui.RequestFrame();
            }
        }
        m_images.erase(
            std::remove_if(m_images.begin(), m_images.end(), [](const auto &image) { return image.expired(); }),
            m_images.end());
    }

    bool HasPendingCompletion() const
    {
        return std::any_of(m_outputs.begin(), m_outputs.end(),
                           [](const auto &entry) { return !entry.second->pending.empty(); });
    }

    void Retire(uint64_t worldId, bool keepConsumers)
    {
        const auto found = m_outputs.find(worldId);
        if (found == m_outputs.end())
            return;
        auto output = found->second;
        output->retired = true;
        if (keepConsumers && !output->consumers.empty()) {
            // Authoring consumers follow the World across Scene replacements.
            // Old submissions still hold the retired output until completion.
            auto replacement = std::make_shared<Output>();
            replacement->worldId = worldId;
            replacement->generation = output->generation + 1;
            replacement->config = output->config;
            replacement->samples = output->samples;
            if (output->HasPresentationConsumer(true))
                replacement->retainedPresentation = output->front ? output->front : output->retainedPresentation;
            replacement->consumers.swap(output->consumers);
            found->second = std::move(replacement);
        } else {
            output->consumers.clear();
            m_outputs.erase(found);
        }
        Reconfigure(*output);
        output->front.reset();
        output->lastAccepted.reset();
        output->inFlight.reset();
        output->pending.clear();
        output->acceptedSource.reset();
        const auto epoch = m_core.GetLastReservedCompletionEpoch();
        m_core.GetRetirementQueue().RetireAfter(epoch, [output = std::move(output)] {});
    }

    uint64_t ResidentBytes() const
    {
        uint64_t bytes = 0;
        for (const auto &entry : m_images)
            if (const auto image = entry.lock())
                bytes += image->GetResidentBytes();
        return bytes;
    }

  private:
    void Unregister(const PixelStorage &pixels)
    {
        if (!pixels.registered)
            return;
        const auto &sampled = pixels.texture->Acquire()->sampledColor;
        m_gui.RemoveImGuiTexture("RenderTextureUI/" + sampled->GetSourceId());
        pixels.registered = false;
    }

    std::shared_ptr<Output> Ensure(uint64_t worldId)
    {
        auto &output = m_outputs[worldId];
        if (!output) {
            output = std::make_shared<Output>();
            output->worldId = worldId;
            output->config = m_defaultConfig;
            output->samples = m_samples;
        }
        return output;
    }
    void Reconfigure(Output &output, bool rasterChanged = true)
    {
        output.allocationDiagnostic.Reset();
        if (output.consumers.empty() && !output.requiredBufferWork) {
            output.colorDiagnostic.Reset();
            output.preserveColorDiagnostic.Reset();
            output.colorContract = {};
        }
        if (rasterChanged)
            ++output.generation;
        output.error.clear();
        output.workWithheld = false;
        output.forceSample = false;
        for (const auto &slot : output.slots)
            Unregister(*slot->pixels);
        if (output.front)
            Unregister(*std::static_pointer_cast<const PixelStorage>(output.front->storageOwner));
        output.waitingForPublication = true;
        output.publicationWaitReason = "Waiting for a new completed World frame for the requested raster";
        auto slots = std::move(output.slots);
        output.slots.clear();
        if (output.work && !output.retired && (!output.consumers.empty() || output.requiredBufferWork)) {
            slots.erase(std::remove(slots.begin(), slots.end(), output.work), slots.end());
            output.slots.push_back(output.work);
        } else {
            output.work.reset();
            output.admission.reset();
        }
        const auto epoch = m_core.GetLastReservedCompletionEpoch();
        m_core.GetRetirementQueue().RetireAfter(epoch, [slots = std::move(slots)] {});
    }
    rhi::RendererBackendHost &m_core;
    InxGUI &m_gui;
    GameScreenOutputConfig m_defaultConfig;
    rhi::SampleCount m_samples = rhi::SampleCount::One;
    std::unordered_map<uint64_t, std::shared_ptr<Output>> m_outputs;
    std::vector<std::weak_ptr<const rhi::TextureResource>> m_images;
};
} // namespace infernux
