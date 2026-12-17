#pragma once

#include "rhi/RenderStatistics.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiDescriptors.h"
#include "rhi/RhiSubmission.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernux
{
class RenderWorldFrame;
struct RenderWorldPublication;
namespace rhi
{
struct RenderTextureGeneration;
}

enum class GameScreenConsumerKind : uint8_t
{
    Presentation,
    HiddenPresentation,
    Required,
};

/// A display consumer subscribes to a logical World screen-camera stack.
/// Its identity is independent of World order, Camera IDs and allocation slots.
struct GameScreenOutputConfig
{
    uint32_t width = 1920, height = 1080;
    rhi::FilterMode filter = rhi::FilterMode::Linear;
    bool operator==(const GameScreenOutputConfig &other) const noexcept
    {
        return width == other.width && height == other.height && filter == other.filter;
    }
};

/// The actual raster configuration at CPU World/view-plan sealing.
struct GameScreenSourceConfig
{
    rhi::RenderViewId outputId = rhi::InvalidRenderViewId;
    uint64_t generation = 0;
    GameScreenOutputConfig config;
    rhi::SampleCount samples = rhi::SampleCount::One;
};

enum class GameScreenColorIssue
{
    None,
    MixedLayers,
    PreservedFrame,
};

inline const char *GameScreenColorMessage(GameScreenColorIssue issue) noexcept
{
    if (issue == GameScreenColorIssue::PreservedFrame)
        return "Screen color encoding changed while a Camera preserves the previous image. Use a full color clear "
               "or keep the previous output encoding.";
    return "Screen Cameras preserve pixels with different output color encodings. All contributing Cameras "
           "must use the same encoding, or begin with a full color clear.";
}

/// All color contributors to a screen must agree when they preserve pixels.
/// A full color replacement starts a new domain; depth never changes it.
struct GameScreenColorContract
{
    bool hasColor = false, compatible = true;
    bool preservesPreviousColor = false, firstDisplayEncoded = false, displayEncoded = false;

    void Append(bool encoded, bool preservesColor) noexcept
    {
        if (!hasColor) {
            firstDisplayEncoded = encoded;
            preservesPreviousColor = preservesColor;
        } else if (preservesColor && encoded != displayEncoded) {
            compatible = false;
        }
        hasColor = true;
        displayEncoded = encoded;
    }

    [[nodiscard]] GameScreenColorIssue Check(std::optional<bool> previous = {}) const noexcept
    {
        if (hasColor && preservesPreviousColor && previous && *previous != firstDisplayEncoded)
            return GameScreenColorIssue::PreservedFrame;
        return compatible ? GameScreenColorIssue::None : GameScreenColorIssue::MixedLayers;
    }
};

/// One admitted source/configuration. A desired resize cannot rewrite it.
struct GameScreenAdmission
{
    uint64_t worldId = 0, generation = 0;
    rhi::RenderViewId outputId = rhi::InvalidRenderViewId;
    GameScreenOutputConfig config;
    rhi::SampleCount samples = rhi::SampleCount::One;
    std::shared_ptr<const RenderWorldFrame> source;
    std::shared_ptr<const RenderWorldPublication> publication;
};

/// Immutable accepted pixels. Only published after completion of this output's
/// actual terminal queue ticket. Consumers must retain the whole sample while
/// using its image; owning only copied native handles is not a pixel lease.
struct GameScreenSample
{
    std::vector<std::shared_ptr<const std::vector<std::string>>> cameraShaderGuids;
    uint64_t worldId = 0, generation = 0, sequence = 0;
    rhi::RenderViewId outputId = rhi::InvalidRenderViewId;
    uint64_t completedWorldFrame = 0, simulationEpoch = 0;
    bool pausedAuthorPresentation = false;
    uint64_t presentationRevision = 0, baseCompletedWorldFrame = 0;
    bool displayEncoded = false;
    rhi::SubmissionTicket completion; // Internal dependency identity; never a user timeline API.
    uint64_t acceptedNs = 0;
    std::shared_ptr<rhi::WorkCompletionReceipt> receipt = std::make_shared<rhi::WorkCompletionReceipt>();
    rhi::SubmissionSerial retirementEpoch = rhi::InvalidSubmissionSerial;
    std::shared_ptr<const RenderWorldFrame> source;
    std::shared_ptr<const GameScreenAdmission> admission;
    std::shared_ptr<const rhi::RenderTextureGeneration> image;
    std::shared_ptr<const void> storageOwner;
};

struct GameScreenStatisticsSample
{
    uint64_t generation = 0, sequence = 0;
    std::shared_ptr<const rhi::RenderStatistics> totals;
};

struct GameScreenOutputStatus
{
    uint64_t worldId = 0, generation = 0;
    rhi::RenderViewId outputId = rhi::InvalidRenderViewId;
    GameScreenOutputConfig requested;
    std::size_t consumers = 0, pendingSamples = 0, allocatedSlots = 0;
    bool hasCompletedSample = false, workWithheld = false, waitingForPublication = false;
    bool sourcePublished = false, hasScreenCamera = false;
    bool hasPresentationConsumer = false, hasRequiredConsumer = false;
    uint64_t guiRecordedSequence = 0, guiRecordingCount = 0;
    uint64_t presentedSequence = 0, presentedCount = 0, presentedNs = 0;
    uint64_t slotStalls = 0;
    // Snapshot facts for the shared SceneManager Step owner. Desired config
    // above never changes the identity/config of these retained records.
    std::shared_ptr<const GameScreenAdmission> admitted;
    std::shared_ptr<const GameScreenSample> accepted, completed;
    std::shared_ptr<const GameScreenSample> retainedPresentation;
    std::string error;
    std::string publicationWaitReason;
};
} // namespace infernux
