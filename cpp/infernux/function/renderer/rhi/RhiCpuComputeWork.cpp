#include "RhiCpuComputeWork.h"

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>

namespace infernux
{
namespace
{
std::vector<CpuRangeOperation> UnpackOperations(std::vector<std::shared_ptr<void>> &code,
                                                std::vector<CpuWorkOperation> &operations)
{
    std::vector<CpuRangeOperation> ranges;
    ranges.reserve(operations.size());
    for (auto &operation : operations) {
        if (!operation.code)
            throw std::invalid_argument("CPU Work requires a retained native program");
        code.push_back(std::move(operation.code));
        ranges.push_back(operation.range);
    }
    return ranges;
}

uint64_t SlotBytes(const CpuWorkSlot &slot)
{
    uint64_t elements = 1;
    for (const auto extent : slot.shape)
        elements *= static_cast<uint64_t>(extent);
    return rhi::TensorDTypeStorageBytes(slot.dtype, elements);
}
} // namespace

bool CpuWorkSlot::Accepts(const rhi::TensorBuffer &buffer) const noexcept
{
    return buffer.GetDevice() == rhi::TensorDevice::Cpu && buffer.IsContiguous() && buffer.GetDType() == dtype &&
           buffer.GetShape() == shape;
}

CpuWorkRecipe::CpuWorkRecipe(std::vector<CpuWorkSlot> slots, std::vector<rhi::ComputeWorkPort> ports,
                             std::vector<CpuRangeValueKind> kinds, std::vector<CpuWorkOperation> operations)
    : m_slots(std::move(slots)), m_ports(std::move(ports)),
      m_ranges(std::move(kinds), UnpackOperations(m_code, operations))
{
    const auto &layout = m_ranges.GetKinds();
    if (m_slots.size() != layout.size())
        throw std::invalid_argument("CPU Work requires one allocation per compiled binding");
    using DType = rhi::TensorDType;
    constexpr std::array dtypes{DType::Float32, DType::Int32,   DType::UInt32,
                                DType::Int64,   DType::Float32, DType::Int32};
    std::vector<bool> initialized(layout.size(), false);
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto &slot = m_slots[i];
        if (slot.dtype != dtypes.at(static_cast<size_t>(layout[i])) ||
            (layout[i] >= CpuRangeValueKind::Float32 && (!slot.external || SlotBytes(slot) != sizeof(uint32_t))))
            throw std::invalid_argument("CPU Work allocation differs from the compiled POD layout");
        initialized[i] = bool(slot.external);
    }
    std::set<std::string> names;
    for (const auto &port : m_ports) {
        const auto &slot = m_slots.at(port.range.slot);
        if (port.name.empty() || !names.insert(port.name).second || slot.external || port.range.offset != 0 ||
            port.range.byteSize != SlotBytes(slot))
            throw std::invalid_argument("CPU Work ports must name distinct complete private allocations");
        if (port.input)
            initialized[port.range.slot] = true;
    }
    for (const auto &operation : operations) {
        const auto &operands = operation.range.operands;
        for (size_t i = 0; i < operands.size(); ++i) {
            const auto &operand = operands[i];
            if (operand.writable && m_slots[operand.binding].external)
                throw std::invalid_argument("CPU Work cannot write external storage");
            const bool complete = std::find(operation.completeWrites.begin(), operation.completeWrites.end(), i) !=
                                  operation.completeWrites.end();
            if (!initialized[operand.binding] && !complete)
                throw std::invalid_argument("CPU Work operand has no input or preceding complete writer");
        }
        for (const auto index : operation.completeWrites) {
            const auto &operand = operands.at(index);
            if (!operand.writable)
                throw std::invalid_argument("CPU Work complete write must be writable");
            initialized[operand.binding] = true;
        }
    }
    for (const auto &port : m_ports)
        if (!port.input && !initialized[port.range.slot])
            throw std::invalid_argument("CPU Work output has no complete writer");
}

std::shared_ptr<CpuWorkInstance>
CpuWorkRecipe::Instantiate(const std::map<std::string, std::shared_ptr<rhi::TensorBuffer>> &inputs) const
{
    std::vector<std::shared_ptr<rhi::TensorBuffer>> buffers(m_slots.size());
    for (const auto &port : m_ports) {
        if (!port.input)
            continue;
        const auto found = inputs.find(port.name);
        const auto &slot = m_slots[port.range.slot];
        auto &bound = buffers[port.range.slot];
        if (found == inputs.end() || !found->second || !slot.Accepts(*found->second) ||
            (bound && bound != found->second))
            throw std::invalid_argument("CPU Work input differs from its declared allocation: " + port.name);
        bound = found->second;
    }
    std::vector<CpuRangeSlot> bindings;
    bindings.reserve(m_slots.size());
    const auto &kinds = m_ranges.GetKinds();
    for (size_t i = 0; i < m_slots.size(); ++i) {
        const auto &slot = m_slots[i];
        auto &buffer = buffers[i];
        if (!buffer)
            buffer = slot.external ? slot.external : rhi::TensorBuffer::CreateCpu(slot.shape, slot.dtype);
        const bool scalar = kinds[i] >= CpuRangeValueKind::Float32;
        const auto data = static_cast<const rhi::TensorBuffer &>(*buffer).GetCpuDataPtr();
        bindings.push_back({const_cast<void *>(data), static_cast<size_t>(buffer->GetLogicalByteSize()), scalar,
                            !scalar && !slot.external && !buffer->IsReadOnly(),
                            kinds[i] == CpuRangeValueKind::Int64Array ? sizeof(int64_t) : sizeof(uint32_t)});
    }
    auto work = m_ranges.Bind(bindings);
    return std::shared_ptr<CpuWorkInstance>(
        new CpuWorkInstance(shared_from_this(), std::move(buffers), std::move(work)));
}

void CpuWorkInstance::Execute() const
{
    const auto result = m_work->ExecuteInline();
    if (result != 0)
        throw std::runtime_error("CPU Work could not execute its compiled range (code " + std::to_string(result) + ")");
}
} // namespace infernux
