#pragma once

#include "RhiDevice.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace infernux::rhi
{

// The owner keeps the shader alive through publication and destroys this
// ticket before releasing the shader or the device.
class ComputePipelinePublication final
{
  public:
    ComputePipelinePublication(Device &device, const ComputePipelineDesc &desc)
        : m_device(device), m_entryPoint(desc.entryPoint), m_preparation(device.PrepareComputePipeline(desc))
    {
    }

    ~ComputePipelinePublication()
    {
        if (m_preparation.completion.Cancel())
            JobSystem::Get().WaitPassiveCompletion(m_preparation.completion);
        m_device.Release(m_handle);
    }

    ComputePipelinePublication(const ComputePipelinePublication &) = delete;
    ComputePipelinePublication &operator=(const ComputePipelinePublication &) = delete;

    [[nodiscard]] bool CanPublish() const
    {
        return m_preparation.IsReady();
    }

    void WaitUntilReady() const
    {
        if (m_preparation.completion.IsValid() && !m_preparation.completion.IsComplete())
            JobSystem::Get().WaitPassiveCompletion(m_preparation.completion);
        if (m_preparation.wait && !CanPublish())
            m_preparation.wait();
    }

    [[nodiscard]] bool TryPublish()
    {
        if (m_handle.IsValid())
            return true;
        if (!CanPublish())
            return false;
        auto preparation = std::exchange(m_preparation, {});
        if (preparation.publish)
            m_handle = preparation.publish();
        if (!m_handle.IsValid())
            throw std::runtime_error("Compute pipeline preparation failed for " + m_entryPoint);
        return true;
    }

    [[nodiscard]] ComputePipelineHandle Handle() const noexcept
    {
        return m_handle;
    }

  private:
    Device &m_device;
    std::string m_entryPoint;
    ComputePipelinePreparation m_preparation;
    ComputePipelineHandle m_handle;
};

} // namespace infernux::rhi
