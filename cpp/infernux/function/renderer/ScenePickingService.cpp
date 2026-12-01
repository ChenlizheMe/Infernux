#include "ScenePickingService.h"

#include "rhi/GpuRetirementQueue.h"
#include "rhi/RhiDescriptors.h"
#include "rhi/RhiDevice.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace infernux
{

namespace
{
constexpr uint64_t kPickingPixelBytes = sizeof(uint32_t) * 2u;
} // namespace

struct ScenePickingService::TargetGeneration
{
    rhi::Device *device = nullptr;
    rhi::TextureHandle color;
    rhi::TextureViewHandle colorView;
    rhi::TextureHandle depth;
    rhi::TextureViewHandle depthView;
    bool colorInitialized = false;
    bool depthInitialized = false;
    uint32_t width = 0;
    uint32_t height = 0;
    rhi::PixelFormat depthFormat = rhi::PixelFormat::Undefined;

    ~TargetGeneration()
    {
        if (!device)
            return;
        device->Release(colorView);
        device->Release(color);
        device->Release(depthView);
        device->Release(depth);
    }
};

ScenePickingService::ScenePickingService() = default;

ScenePickingService::~ScenePickingService()
{
    Destroy();
}

void ScenePickingService::Initialize(rhi::RendererBackendHost *core)
{
    if (!core)
        throw std::invalid_argument("ScenePickingService requires a renderer backend host");
    m_core = core;
}

void ScenePickingService::Destroy()
{
    CancelPending("Scene picking service stopped");
    DestroyTarget();
    m_particleDrawRegistry = nullptr;
    m_core = nullptr;
}

void ScenePickingService::CancelPending(const std::string &reason)
{
    m_hasPending = false;
    std::scoped_lock lock(m_state->mutex);
    for (auto &[id, snapshot] : m_state->snapshots) {
        (void)id;
        if (snapshot.status == ScenePickStatus::Pending) {
            snapshot.status = ScenePickStatus::Cancelled;
            snapshot.error = reason;
        }
    }
}

uint64_t ScenePickingService::Request(float x, float y, float viewportWidth, float viewportHeight)
{
    if (!m_core || viewportWidth <= 0.0f || viewportHeight <= 0.0f)
        return 0;

    if (m_hasPending) {
        std::scoped_lock lock(m_state->mutex);
        auto found = m_state->snapshots.find(m_pending.id);
        if (found != m_state->snapshots.end()) {
            found->second.status = ScenePickStatus::Cancelled;
            found->second.error = "Superseded by a newer scene pick request";
        }
    }

    const uint64_t id = m_nextRequestId++;
    m_pending = {id, x, y, viewportWidth, viewportHeight};
    m_hasPending = true;

    std::scoped_lock lock(m_state->mutex);
    m_state->snapshots[id] = {id, ScenePickStatus::Pending, 0, {}};
    if (m_state->snapshots.size() > 64) {
        for (auto it = m_state->snapshots.begin(); it != m_state->snapshots.end();) {
            if (it->first != id && it->second.status != ScenePickStatus::Pending)
                it = m_state->snapshots.erase(it);
            else
                ++it;
            if (m_state->snapshots.size() <= 64)
                break;
        }
    }
    return id;
}

ScenePickSnapshot ScenePickingService::Query(uint64_t requestId) const
{
    if (!m_state || requestId == 0)
        return {requestId, ScenePickStatus::Unknown, 0, "Unknown scene pick request"};
    std::scoped_lock lock(m_state->mutex);
    const auto found = m_state->snapshots.find(requestId);
    if (found == m_state->snapshots.end())
        return {requestId, ScenePickStatus::Unknown, 0, "Unknown scene pick request"};
    return found->second;
}

bool ScenePickingService::HasPendingRecord() const noexcept
{
    return m_hasPending;
}

void ScenePickingService::PublishFailure(uint64_t requestId, const std::string &error)
{
    std::scoped_lock lock(m_state->mutex);
    auto &snapshot = m_state->snapshots[requestId];
    snapshot.requestId = requestId;
    snapshot.status = ScenePickStatus::Failed;
    snapshot.error = error;
}

bool ScenePickingService::EnsureTarget(uint32_t width, uint32_t height)
{
    if (m_target && m_target->color.IsValid() && m_target->depth.IsValid() && width == m_target->width &&
        height == m_target->height && m_core)
        return true;
    if (!m_core || width == 0 || height == 0)
        return false;

    auto &device = m_core->GetRhiDevice();
    auto candidate = std::make_unique<TargetGeneration>();
    candidate->device = &device;

    rhi::TextureDesc colorDesc;
    colorDesc.width = width;
    colorDesc.height = height;
    colorDesc.format = rhi::PixelFormat::RG32UInt;
    colorDesc.usage = rhi::TextureUsageFlags::ColorAttachment | rhi::TextureUsageFlags::TransferSource;
    candidate->color = device.CreateTexture(colorDesc);
    if (!candidate->color.IsValid())
        return false;
    rhi::TextureViewDesc colorViewDesc;
    colorViewDesc.texture = candidate->color;
    colorViewDesc.format = colorDesc.format;
    candidate->colorView = device.CreateTextureView(colorViewDesc);

    candidate->depthFormat = m_core->FindDepthFormat();
    if (candidate->depthFormat == rhi::PixelFormat::Undefined)
        return false;
    rhi::TextureDesc depthDesc;
    depthDesc.width = width;
    depthDesc.height = height;
    depthDesc.format = candidate->depthFormat;
    depthDesc.usage = rhi::TextureUsageFlags::DepthStencilAttachment;
    candidate->depth = device.CreateTexture(depthDesc);
    if (!candidate->depth.IsValid())
        return false;
    rhi::TextureViewDesc depthViewDesc;
    depthViewDesc.texture = candidate->depth;
    depthViewDesc.format = candidate->depthFormat;
    depthViewDesc.aspect = rhi::IsStencilFormat(candidate->depthFormat) ? rhi::TextureAspect::DepthStencil
                                                                        : rhi::TextureAspect::Depth;
    candidate->depthView = device.CreateTextureView(depthViewDesc);
    if (!candidate->colorView.IsValid() || !candidate->depthView.IsValid())
        return false;

    candidate->width = width;
    candidate->height = height;
    if (m_target) {
        const rhi::SubmissionSerial cutoverEpoch = m_core->GetLastReservedCompletionEpoch();
        std::shared_ptr<TargetGeneration> retired(m_target.release());
        m_core->GetRetirementQueue().RetireAfter(cutoverEpoch, [retired = std::move(retired)] {});
    }
    m_target = std::move(candidate);
    return true;
}

void ScenePickingService::DestroyTarget()
{
    if (!m_target)
        return;
    if (m_core && !m_core->IsShuttingDown()) {
        const rhi::SubmissionSerial cutoverEpoch = m_core->GetLastReservedCompletionEpoch();
        std::shared_ptr<TargetGeneration> retired(m_target.release());
        m_core->GetRetirementQueue().RetireAfter(cutoverEpoch, [retired = std::move(retired)] {});
    } else {
        m_target.reset();
    }
}

void ScenePickingService::Record(rhi::CommandRecordingHandle command, uint32_t targetWidth, uint32_t targetHeight,
                                 SceneRenderGraph &sceneGraph, const glm::mat4 &viewMatrix)
{
    if (!m_hasPending || !m_core || !command)
        return;

    const RequestData request = m_pending;
    m_hasPending = false;
    if (!EnsureTarget(targetWidth, targetHeight)) {
        PublishFailure(request.id, "Failed to create GPU scene picking target");
        return;
    }
    TargetGeneration &target = *m_target;

    auto &device = m_core->GetRhiDevice();
    rhi::BufferDesc readbackDesc;
    readbackDesc.byteSize = kPickingPixelBytes;
    readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
    readbackDesc.memory = rhi::BufferMemory::Readback;
    const rhi::BufferHandle readback = device.CreateBuffer(readbackDesc);
    if (!readback.IsValid()) {
        PublishFailure(request.id, "Failed to allocate GPU scene picking readback buffer");
        return;
    }
    void *mapped = device.MapBuffer(readback, 0, kPickingPixelBytes, rhi::BufferMapAccess::Write);
    if (!mapped) {
        device.Release(readback);
        PublishFailure(request.id, "Failed to map GPU scene picking readback buffer");
        return;
    }
    std::memset(mapped, 0, static_cast<size_t>(kPickingPixelBytes));
    (void)device.UnmapBuffer(readback, 0, kPickingPixelBytes, rhi::BufferMapAccess::Write);

    const float normalizedX = std::clamp(request.x / request.viewportWidth, 0.0f, 0.999999f);
    const float normalizedY = std::clamp(request.y / request.viewportHeight, 0.0f, 0.999999f);
    const uint32_t pixelX = static_cast<uint32_t>(normalizedX * static_cast<float>(target.width));
    const uint32_t pixelY = static_cast<uint32_t>(normalizedY * static_cast<float>(target.height));

    m_core->RecordScenePickingDraws(command, target.width, target.height, target.color, target.colorView,
                                    target.colorInitialized, target.depth, target.depthView, target.depthFormat,
                                    target.depthInitialized, readback, pixelX, pixelY, sceneGraph, viewMatrix,
                                    m_particleDrawRegistry);

    const std::shared_ptr<SharedState> state = m_state;
    rhi::Device *devicePtr = &device;
    m_core->GetRetirementQueue().Retire([state, devicePtr, readback, requestId = request.id] {
        ScenePickSnapshot result{requestId, ScenePickStatus::Failed, 0, "GPU scene picking readback was unavailable"};
        uint32_t words[2]{};
        if (devicePtr->ReadBuffer(readback, 0, words, kPickingPixelBytes)) {
            result.objectId = static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32u);
            result.status = ScenePickStatus::Completed;
            result.error.clear();
        }
        devicePtr->Release(readback);
        std::scoped_lock lock(state->mutex);
        const auto found = state->snapshots.find(requestId);
        if (found != state->snapshots.end() && found->second.status == ScenePickStatus::Pending)
            found->second = std::move(result);
    });
}

} // namespace infernux
