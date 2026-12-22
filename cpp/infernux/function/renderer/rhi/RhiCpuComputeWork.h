#pragma once

#include "RhiComputeKernel.h"
#include "RhiTensorBuffer.h"
#include <core/compute/CpuRangeSlice.h>
#include <map>

namespace infernux
{
struct CpuWorkSlot
{
    std::vector<int64_t> shape;
    rhi::TensorDType dtype;
    std::shared_ptr<rhi::TensorBuffer> external;

    [[nodiscard]] INFERNUX_RENDER_CORE_API bool Accepts(const rhi::TensorBuffer &buffer) const noexcept;
};

struct CpuWorkOperation
{
    std::shared_ptr<void> code;
    CpuRangeOperation range;
    std::vector<uint32_t> completeWrites;
};

class CpuWorkInstance;

class CpuWorkRecipe final : public std::enable_shared_from_this<CpuWorkRecipe>
{
  public:
    INFERNUX_RENDER_CORE_API CpuWorkRecipe(std::vector<CpuWorkSlot> slots, std::vector<rhi::ComputeWorkPort> ports,
                                           std::vector<CpuRangeValueKind> kinds,
                                           std::vector<CpuWorkOperation> operations);
    [[nodiscard]] const auto &GetSlots() const noexcept
    {
        return m_slots;
    }
    [[nodiscard]] const auto &GetPorts() const noexcept
    {
        return m_ports;
    }

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<CpuWorkInstance>
    Instantiate(const std::map<std::string, std::shared_ptr<rhi::TensorBuffer>> &inputs = {}) const;

  private:
    std::vector<CpuWorkSlot> m_slots;
    std::vector<rhi::ComputeWorkPort> m_ports;
    std::vector<std::shared_ptr<void>> m_code;
    CpuRangeRecipe m_ranges;
};

class CpuWorkInstance final
{
  public:
    [[nodiscard]] const auto &GetBuffers() const noexcept
    {
        return m_buffers;
    }
    INFERNUX_RENDER_CORE_API void Execute() const;

  private:
    friend class CpuWorkRecipe;
    CpuWorkInstance(std::shared_ptr<const CpuWorkRecipe> recipe,
                    std::vector<std::shared_ptr<rhi::TensorBuffer>> buffers, std::shared_ptr<CpuRangeSlice> work)
        : m_recipe(std::move(recipe)), m_buffers(std::move(buffers)), m_work(std::move(work))
    {
    }

    std::shared_ptr<const CpuWorkRecipe> m_recipe;
    std::vector<std::shared_ptr<rhi::TensorBuffer>> m_buffers;
    std::shared_ptr<CpuRangeSlice> m_work;
};
} // namespace infernux
