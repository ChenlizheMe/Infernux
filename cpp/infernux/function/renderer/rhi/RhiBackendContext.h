#pragma once

#include "../GpuResidency.h"
#include "RhiComputeHost.h"
#include "RhiSubmission.h"

#include <cstddef>
#include <memory>

namespace infernux::rhi
{

/// Engine-owned backend device & compute queue services.
class BackendContext
{
  public:
    virtual ~BackendContext() = default;

    [[nodiscard]] virtual bool IsInitialized() const noexcept = 0;
    [[nodiscard]] virtual GpuResidencySnapshot GetGpuResidencySnapshot() const = 0;
    [[nodiscard]] virtual std::unique_ptr<ComputeHost> AcquireComputeHost() = 0;
    [[nodiscard]] virtual size_t GetComputeHostLeaseCount() const noexcept = 0;
    virtual void CollectComputeResources() = 0;
    virtual void CollectFrameComputeCompletions() = 0;
    [[nodiscard]] virtual size_t GetPendingComputeSubmissionCount() const noexcept = 0;
    [[nodiscard]] virtual GpuQueuePressure GetFramePressure() const = 0;
    [[nodiscard]] virtual bool IsSubmissionCompleted(SubmissionTicket ticket) const noexcept = 0;
    virtual void BeginShutdown() noexcept = 0;
};

} // namespace infernux::rhi
