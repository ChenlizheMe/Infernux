#include "GameScreenOutputs.h"
#include "InxRenderer.h"
#include "MsaaPolicy.h"
#include "SceneRenderGraph.h"
#include "SceneRenderTarget.h"
#include "gui/InxGUI.h"
#include "host/RendererBackendHost.h"
#include <algorithm>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <platform/window/InxView.h>
#include <stdexcept>

namespace infernux
{
GameScreenOutputs &InxRenderer::GameScreens()
{
    if (!m_vkCore || !m_gui)
        throw std::logic_error("Game screen requests require an initialized renderer and GUI owner");
    if (!m_gameScreenOutputs) {
        m_gameScreenOutputs = std::make_unique<GameScreenOutputs>(*m_vkCore, *m_gui);
        m_gameScreenOutputs->SetDefaultConfig(m_defaultGameOutput);
        m_gameScreenOutputs->SetSamples(ToRhiSampleCount(GetMsaaSamples()));
    }
    return *m_gameScreenOutputs;
}

uint64_t InxRenderer::PrimaryScreenWorldId() const
{
    const auto &manager = SceneManager::Instance();
    const auto *primary = manager.GetPrimaryRuntimeWorld();
    return manager.IsRuntimeWorldManagementActive() ? (primary ? primary->id : 0) : manager.AuthoringWorld().id;
}

void InxRenderer::RequestGameScreenOutput(const std::string &consumer, uint64_t worldId,
                                          const GameScreenOutputConfig &config, GameScreenConsumerKind kind)
{
    auto &manager = SceneManager::Instance();
    auto *world =
        worldId == manager.AuthoringWorld().id ? &manager.AuthoringWorld() : manager.FindRuntimeWorld(worldId);
    if (!world)
        throw std::invalid_argument("Game screen request refers to an unknown World");
    auto &screens = GameScreens();
    const auto previous = screens.Config(worldId);
    if (!screens.Request(consumer, worldId, config, kind))
        return;
    const auto desired = screens.Config(worldId);
    if (!(previous == desired)) {
        ResizeRelativeRenderTextures(worldId, desired.width, desired.height);
        const WorldExecutionScope scope(world);
        manager.RequestPausedAuthorPresentation();
    }
    m_gameCameraCacheValid = false;
    RequestFullSpeedFrame();
}

void InxRenderer::ReleaseGameScreenOutput(const std::string &consumer)
{
    SyncRequiredScreenWork();
    if (m_gameScreenOutputs)
        for (const auto worldId : m_gameScreenOutputs->Release(consumer))
            RetireUnrequestedScreenGraphs(worldId);
    RefreshPrimaryScreenAliases();
}

void InxRenderer::RefreshPrimaryScreenAliases()
{
    const auto output = m_gameScreenOutputs ? m_gameScreenOutputs->Find(PrimaryScreenWorldId()) : nullptr;
    const auto previousId = m_gameScreenViewId;
    m_gameScreenViewId = output ? output->id : rhi::InvalidRenderViewId;
    m_gameRenderTarget = nullptr;
    if (output)
        m_gameRenderTarget = m_gameScreenOutputs->LatestTarget(output->worldId);
    if (previousId != m_gameScreenViewId)
        ++m_gameRenderTargetGeneration;
}

void InxRenderer::SyncRequiredScreenWork()
{
    if (!m_gameScreenOutputs)
        return;
    std::unordered_set<uint64_t> required;
    for (const auto &[camera, graph] : m_gameRenderGraphs)
        if (!graph->HasOutputTexture() && graph->HasPendingBufferCaptures())
            required.insert(m_gameGraphWorlds.at(camera));
    for (const auto worldId : m_gameScreenOutputs->SyncRequiredBufferWork(required))
        RetireUnrequestedScreenGraphs(worldId);
}

void InxRenderer::SyncPrimaryScreenRequest()
{
    SyncRequiredScreenWork();
    if (!m_vkCore || !m_gui)
        return;
    auto &screens = GameScreens();
    // The original one-panel convenience API is one named consumer of the
    // same registry. New panels own separate consumers and do not use this flag.
    auto &manager = SceneManager::Instance();
    const auto primary = PrimaryScreenWorldId();
    const bool displayed =
        !manager.IsRuntimeWorldManagementActive() || (primary && manager.GetRuntimeWorldHandle(primary)->displayInGame);
    const auto keepWorld = m_gameCameraEnabled && displayed ? primary : 0;
    const auto emptied = screens.Release("host/default-game", keepWorld);
    if (m_gameCameraEnabled && displayed && primary) {
        const auto worldId = PrimaryScreenWorldId();
        const auto previous = screens.Config(worldId);
        screens.Request("host/default-game", worldId, m_defaultGameOutput);
        if (!(previous == m_defaultGameOutput))
            ResizeRelativeRenderTextures(worldId, m_defaultGameOutput.width, m_defaultGameOutput.height);
    }
    for (const auto worldId : emptied)
        RetireUnrequestedScreenGraphs(worldId);
    RefreshPrimaryScreenAliases();
}

std::shared_ptr<const GameScreenSample> InxRenderer::AcquireGameScreenOutput(uint64_t worldId)
{
    if (!m_gameScreenOutputs)
        return nullptr;
    m_gameScreenOutputs->Poll();
    return m_gameScreenOutputs->Acquire(worldId);
}

GameScreenOutputStatus InxRenderer::GetGameScreenOutputStatus(uint64_t worldId) const
{
    auto result = m_gameScreenOutputs ? m_gameScreenOutputs->Status(worldId) : GameScreenOutputStatus{};
    result.worldId = worldId;
    auto &bridge = SceneRenderBridge::Instance();
    const auto runtime = bridge.AcquireLatestDisplayPublication(worldId);
    const auto frame = runtime                                                   ? runtime->world
                       : worldId == SceneManager::Instance().AuthoringWorld().id ? bridge.AcquirePreparedGameFrame()
                                                                                 : nullptr;
    result.sourcePublished = frame && frame->WorldId() == worldId;
    if (result.sourcePublished && !runtime) {
        // A scene can commit between extraction and the GUI poll. The previous
        // scene's lack of a camera says nothing about the incoming scene.
        const auto *active = SceneManager::Instance().AuthoringWorld().scenes.active;
        result.sourcePublished = frame->ActiveSceneId() == (active ? active->GetWorldId() : 0) &&
                                 frame->ActiveSceneRevision() == (active ? active->GetTemporalDiscontinuityRevision() : 0);
    }
    result.hasScreenCamera =
        runtime ? runtime->HasScreenViews()
                : result.sourcePublished &&
                      std::any_of(frame->Views().begin(), frame->Views().end(),
                                  [](const auto &view) { return !view.editorView && !view.renderToTexture; });
    return result;
}

void InxRenderer::SetGameStatisticsWorld(uint64_t worldId) noexcept
{
    const bool changed = m_gameStatisticsWorld != worldId;
    m_gameStatisticsWorld = worldId;
    // A paused screen can otherwise show its previously presented pixels
    // indefinitely. Record one sample without advancing the simulation.
    if (worldId && m_gameScreenOutputs) {
        const auto output = m_gameScreenOutputs->Find(worldId);
        if (output) {
            output->statisticsRequested = true;
            if (changed && (!output->front || output->statistics.sequence != output->front->sequence))
                output->forceSample = true;
        }
    }
}

GameScreenStatisticsSample InxRenderer::GetGameScreenStatistics(uint64_t worldId) const noexcept
{
    if (m_gameScreenOutputs)
        if (const auto output = m_gameScreenOutputs->Find(worldId))
            return output->statistics;
    return {};
}

uint64_t InxRenderer::GetGameScreenTextureId(const std::shared_ptr<const GameScreenSample> &sample)
{
    if (!sample)
        return 0;
    if (!m_gui)
        throw std::logic_error("Screen sample presentation outlived the renderer GUI owner");
    const auto pixels = std::static_pointer_cast<const GameScreenOutputs::PixelStorage>(sample->storageOwner);
    if (pixels->registered && pixels->guiDisplayEncoded == sample->displayEncoded &&
        m_gui->TouchImGuiTextureId(pixels->textureId))
        return pixels->textureId;
    // Touch the native GUI owner on every presentation; cached draw data keeps
    // old descriptors alive and the slot pool checks it before reusing pixels.
    // The completed sample retains its producer's actual output encoding.
    pixels->textureId = m_gui->PublishRenderTextureForImGui(pixels->texture, sample->displayEncoded);
    pixels->registered = true;
    pixels->guiDisplayEncoded = sample->displayEncoded;
    m_gui->SetImGuiTexturePixelLease(pixels->textureId, pixels);
    auto &descriptors = pixels->guiDescriptors;
    descriptors.erase(std::remove_if(descriptors.begin(), descriptors.end(),
                                     [this, &pixels](uint64_t id) {
                                         return id != pixels->textureId &&
                                                !m_gui->IsTextureReferencedByCurrentDrawData(id);
                                     }),
                      descriptors.end());
    if (std::find(descriptors.begin(), descriptors.end(), pixels->textureId) == descriptors.end())
        descriptors.push_back(pixels->textureId);
    return pixels->textureId;
}

uint64_t InxRenderer::GetGameScreenLiveTextureId(uint64_t worldId)
{
    const auto completedSample = AcquireGameScreenOutput(worldId);
    const auto output = m_gameScreenOutputs ? m_gameScreenOutputs->Find(worldId) : nullptr;
    if (!output || output->hasScreenCamera == false)
        return 0;
    const auto &fallback = output->PresentationFallback();
    const auto &seed = completedSample ? completedSample : (fallback ? fallback : output->lastAccepted);
    if (!seed)
        return 0;
    output->liveGuiTextureId = m_gui->PublishLiveImageForImGui(
        "GameScreenLive/" + std::to_string(worldId), seed->image->sampledColor,
        [this, worldId]() -> InxGUI::FrameImage {
            const auto output = GameScreens().Find(worldId);
            if (!output || !GameScreens().Requested(worldId) || output->hasScreenCamera == false)
                return {};
            if (const auto &previous = output->PresentationFallback())
                return {GetGameScreenTextureId(previous), previous};
            const auto &live =
                output->inFlight ? output->inFlight : (output->lastAccepted ? output->lastAccepted : output->front);
            if (!live)
                return {};
            const auto texture = GetGameScreenTextureId(live);
            output->guiRecordedSequence = live->sequence;
            ++output->guiRecordingCount;
            if (texture)
                m_recordedDesktopGameImages.push_back({worldId, live->outputId, live->sequence});
            return {texture, live};
        },
        [this, worldId]() -> std::pair<uint64_t, uint64_t> {
            const auto output = GameScreens().Find(worldId);
            if (!output || !GameScreens().Requested(worldId) || output->hasScreenCamera == false)
                return {};
            if (const auto &previous = output->PresentationFallback())
                return {previous->generation, previous->sequence};
            if (output->inFlight)
                return {output->inFlight->generation, output->inFlight->sequence};
            if (output->admission && output->work)
                return {output->admission->generation, output->nextSequence};
            if (output->lastAccepted)
                return {output->lastAccepted->generation, output->lastAccepted->sequence};
            if (output->front)
                return {output->front->generation, output->front->sequence};
            return {};
        });
    return output->liveGuiTextureId;
}

bool InxRenderer::IsGamePresentationReady() const
{
    const auto worldId = PrimaryScreenWorldId();
    const auto output = m_gameScreenOutputs ? m_gameScreenOutputs->Find(worldId) : nullptr;
    if (!output || output->hasScreenCamera == false)
        return false;
    if (output->PresentationFallback())
        return true;
    const auto sample =
        output->inFlight ? output->inFlight : (output->lastAccepted ? output->lastAccepted : output->front);
    const auto *runtime = SceneManager::Instance().GetPrimaryRuntimeWorld();
    if (sample && runtime && runtime->id == worldId &&
        runtime->simulation.scenePresentation != RuntimeWorld::ScenePresentation::Inactive)
        return true;
    const auto source = SceneRenderBridge::Instance().AcquirePreparedGameFrame();
    return sample && source && sample->generation == output->generation && sample->worldId == source->WorldId() &&
           sample->simulationEpoch == source->SimulationEpoch();
}

uint64_t InxRenderer::GetGameTextureId()
{
    return GetGameScreenTextureId(AcquireGameScreenOutput(PrimaryScreenWorldId()));
}

uint64_t InxRenderer::GetGameLiveTextureId()
{
    return GetGameScreenLiveTextureId(PrimaryScreenWorldId());
}

void InxRenderer::ResizeGameRenderTarget(uint32_t width, uint32_t height, rhi::FilterMode filter)
{
    if (!width || !height)
        return;
    const GameScreenOutputConfig config{width, height, filter};
    if (m_defaultGameOutput == config)
        return;
    auto &screens = GameScreens();
    if (m_defaultGameOutput.width != width || m_defaultGameOutput.height != height)
        m_renderTextures.ResizeWhere(width, height, [&screens](uint64_t world) { return !screens.Requested(world); });
    m_defaultGameOutput = config;
    screens.SetDefaultConfig(config);
    ++m_gameRenderTargetGeneration;
    SyncPrimaryScreenRequest();
    if (m_gui)
        m_gui->RequestFrame();
}

} // namespace infernux
