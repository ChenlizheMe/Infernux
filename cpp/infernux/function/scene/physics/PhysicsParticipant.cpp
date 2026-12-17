#include "PhysicsParticipant.h"
#include "../Component.h"
#include "../GameObject.h"
#include "../Rigidbody.h"
#include "../RuntimeWorld.h"
#include "../Scene.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <core/math/Intervals.h>
#include <cstddef>
#include <cstring>
#include <function/renderer/rhi/RhiCpuComputeWork.h>
#include <function/renderer/rhi/RhiTensorBuffer.h>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>

namespace infernux
{
namespace
{
uint64_t NextParticipantGeneration()
{
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}
rhi::ComputeScalarType CpuScalarType(rhi::TensorDType dtype)
{
    switch (dtype) {
    case rhi::TensorDType::Float32:
        return rhi::ComputeScalarType::Float32;
    case rhi::TensorDType::Int32:
        return rhi::ComputeScalarType::Int32;
    case rhi::TensorDType::UInt32:
        return rhi::ComputeScalarType::UInt32;
    case rhi::TensorDType::Int64:
        return rhi::ComputeScalarType::Int64;
    default:
        throw std::invalid_argument("CPU participant storage requires f32/i32/u32/i64 scalars");
    }
}
const RuntimeWorld *WorldOf(const Component *component)
{
    const auto *owner = component ? component->GetGameObject() : nullptr;
    const auto *scene = owner ? owner->GetScene() : nullptr;
    return scene ? scene->GetRuntimeWorld() : nullptr;
}

const char *StageName(PhysicsParticipantStage stage)
{
    switch (stage) {
    case PhysicsParticipantStage::Predict:
        return "predict";
    case PhysicsParticipantStage::Prepare:
        return "prepare";
    case PhysicsParticipantStage::Exchange:
        return "exchange";
    case PhysicsParticipantStage::Accept:
        return "accept";
    case PhysicsParticipantStage::Initialize:
        return "initialize";
    }
    throw std::logic_error("Unknown participant stage");
}
PhysicsParticipantIndices StageIndices(PhysicsParticipantStage stage, const PhysicsParticipantStageInputs &inputs,
                                       uint32_t count)
{
    return {inputs.substep,    inputs.substeps, stage == PhysicsParticipantStage::Exchange ? inputs.iteration : 0u,
            inputs.iterations, count,           static_cast<uint32_t>(stage)};
}

std::vector<rhi::ComputeWorkInput> Bindings(const std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> &values)
{
    std::vector<rhi::ComputeWorkInput> result;
    for (const auto &[name, buffer] : values)
        result.push_back({name, buffer});
    return result;
}
const rhi::ComputeWorkPort *FindPort(const rhi::ComputeWorkRecipe &recipe, const std::string &name, bool input)
{
    for (const auto &port : recipe.GetPorts())
        if (port.input == input && port.name == name)
            return &port;
    return nullptr;
}
template <class Value> std::vector<uint8_t> Bytes(const Value &value)
{
    std::vector<uint8_t> result(sizeof(Value));
    std::memcpy(result.data(), &value, sizeof(Value));
    return result;
}
void AppendMaskedWords(PhysicsParticipant::PreparedStage &work, const std::shared_ptr<rhi::ComputeKernel> &kernel,
                       const std::shared_ptr<rhi::ComputeBuffer> &mask, uint64_t maskOffset,
                       const std::shared_ptr<rhi::ComputeBuffer> &source, uint64_t sourceOffset,
                       const std::shared_ptr<rhi::ComputeBuffer> &target, uint64_t targetOffset, uint64_t bytes)
{
    constexpr uint64_t maximumSliceBytes = 8u * 1024u * 1024u;
    constexpr auto R = rhi::ComputeBufferAccess::Read;
    constexpr auto RW = rhi::ComputeBufferAccess::ReadWrite;
    for (uint64_t offset = 0; offset < bytes;) {
        const auto size = std::min(maximumSliceBytes, bytes - offset);
        const std::array<uint32_t, 8> parameters{static_cast<uint32_t>(size / sizeof(uint32_t)),
                                                 1,
                                                 static_cast<uint32_t>(maskOffset),
                                                 1,
                                                 0,
                                                 static_cast<uint32_t>((sourceOffset + offset) / sizeof(uint32_t)),
                                                 static_cast<uint32_t>((targetOffset + offset) / sizeof(uint32_t)),
                                                 0};
        auto meta = std::make_shared<rhi::ComputeBuffer>(
            *work.host, rhi::ComputeBufferDesc{parameters.size(), rhi::ComputeScalarType::UInt32, 1});
        work.updates.push_back({meta, 0, Bytes(parameters)});
        rhi::ComputeDispatchDesc dispatch;
        dispatch.kernel = kernel;
        dispatch.buffers = {meta, mask, source, target};
        dispatch.bufferAccesses = {R, R, R, RW};
        dispatch.bufferSlices = {
            {0, sizeof(parameters)}, {0, mask->GetByteSize()}, {0, source->GetByteSize()}, {0, target->GetByteSize()}};
        dispatch.groupCountX = (parameters[0] + 63u) / 64u;
        dispatch.proof = rhi::ComputeDispatchProof{{{0, 0, sizeof(parameters)},
                                                    {1, maskOffset, sizeof(uint32_t)},
                                                    {2, sourceOffset + offset, size},
                                                    {3, targetOffset + offset, size}},
                                                   {},
                                                   {}};
        work.dispatches.push_back(std::move(dispatch));
        offset += size;
    }
}
} // namespace

PhysicsParticipant::PhysicsParticipant(const Component &component, Recipes recipes, Controls controls, uint32_t count,
                                       const std::vector<Rigidbody *> &rigidbodies,
                                       const ExchangeStates &exchangeStates)
    : m_component(&component), m_recipes(std::move(recipes)), m_controls(std::move(controls)), m_count(count),
      m_initialCount(count)
{
    m_generation = NextParticipantGeneration();
    const auto *world = WorldOf(&component);
    std::set<const Rigidbody *> unique;
    for (const auto *body : rigidbodies) {
        if (!world || WorldOf(body) != world || !unique.insert(body).second)
            throw std::invalid_argument(
                "Participant rigid bindings require distinct Rigidbody components in the same World");
        m_rigidbodies.emplace_back(body);
    }
    const auto initialize = m_recipes.find("initialize");
    if (initialize == m_recipes.end() || !initialize->second)
        throw std::invalid_argument("Participant needs initialize Work");
    const auto &host = initialize->second->GetHost();
    for (const auto &[stage, recipe] : m_recipes) {
        if (stage != "initialize" && stage != "predict" && stage != "prepare" && stage != "exchange" &&
            stage != "accept")
            throw std::invalid_argument("Unknown participant Work stage");
        if (!recipe || !recipe->GetHost().SharesServicesWith(host))
            throw std::invalid_argument("Participant Work must share one compute host");
    }
    for (const auto stage : {PhysicsParticipantStage::Predict, PhysicsParticipantStage::Prepare,
                             PhysicsParticipantStage::Exchange, PhysicsParticipantStage::Accept})
        if (m_recipes.count(StageName(stage)))
            m_stages |= PhysicsParticipantStageBit(stage);
    for (auto &[name, value] : m_controls) {
        if (name == "step" || name == "indices" || !value.prototype ||
            !value.prototype->GetHost().SharesServicesWith(host) ||
            value.initial.size() != value.prototype->GetDesc().GetByteSize())
            throw std::invalid_argument("Participant controls need complete matching author values");
        auto payload = std::make_shared<const std::vector<uint8_t>>(std::move(value.initial));
        m_initialControls.emplace(name, payload);
        m_pendingControls.emplace(name, std::move(payload));
    }
    if (!m_rigidbodies.empty())
        ValidateRigidPorts();
    bool state = false;
    for (const auto &port : initialize->second->GetPorts())
        if (!port.input) {
            if (port.name == "step" || port.name == "indices" || m_controls.count(port.name))
                throw std::invalid_argument("Participant state and runtime input names must be distinct");
            state = true;
        }
    if (!state)
        throw std::invalid_argument("Participant initialize must declare persistent outputs");
    DeclareExchangeStates(exchangeStates);
    for (const auto &[name, recipe] : m_recipes)
        for (const auto &port : recipe->GetPorts()) {
            if (!port.input || port.name == "step" || port.name == "indices" || m_controls.count(port.name) ||
                (name == "exchange" &&
                 (m_exchangeStates.count(port.name) || (!m_rigidbodies.empty() && port.name == "rigid_motion"))))
                continue;
            const auto *output = FindPort(*initialize->second, port.name, false);
            if (name == "initialize" || !output || port.range.offset != output->range.offset ||
                port.range.byteSize > output->range.byteSize)
                throw std::invalid_argument("Participant state input exceeds its named initialized output");
        }
}

struct PhysicsParticipant::CpuState
{
    struct Range
    {
        std::shared_ptr<rhi::TensorBuffer> buffer;
        uint64_t offset, bytes;
    };
    struct Control
    {
        std::vector<int64_t> shape;
        rhi::TensorDType dtype;
        uint64_t bytes;
    };
    CpuRecipes recipes;
    std::map<std::string, Control> controls;
    std::map<std::string, std::shared_ptr<rhi::TensorBuffer>> state, controlStorage, peers;
    std::map<uint32_t, std::shared_ptr<rhi::TensorBuffer>> stateSlots;
    std::map<std::string, std::shared_ptr<CpuWorkInstance>> instances;
    std::shared_ptr<rhi::TensorBuffer> step, indices, rigidMotion;

    static uint64_t Bytes(const CpuWorkSlot &slot)
    {
        uint64_t count = 1;
        for (const auto extent : slot.shape)
            count *= static_cast<uint64_t>(extent);
        return rhi::TensorDTypeStorageBytes(slot.dtype, count);
    }

    static std::shared_ptr<rhi::TensorBuffer> ReadOnlyInput(const std::shared_ptr<rhi::TensorBuffer> &buffer)
    {
        return rhi::TensorBuffer::BorrowCpu(buffer->GetCpuDataPtr(), buffer->GetLogicalByteSize(), buffer->GetShape(),
                                            buffer->GetStrides(), 0, buffer->GetDType(), true, buffer);
    }

    std::map<std::string, std::shared_ptr<rhi::TensorBuffer>> Inputs(const CpuWorkRecipe &recipe) const
    {
        std::map<std::string, std::shared_ptr<rhi::TensorBuffer>> values;
        for (const auto &port : recipe.GetPorts()) {
            if (!port.input)
                continue;
            if (port.name == "step")
                values.emplace(port.name, ReadOnlyInput(step));
            else if (port.name == "indices")
                values.emplace(port.name, ReadOnlyInput(indices));
            else if (port.name == "rigid_motion" && rigidMotion)
                values.emplace(port.name, ReadOnlyInput(rigidMotion));
            else if (const auto control = controlStorage.find(port.name); control != controlStorage.end())
                values.emplace(port.name, ReadOnlyInput(control->second));
            else if (const auto peer = peers.find(port.name); peer != peers.end())
                values.emplace(port.name, peer->second);
            else if (const auto output = state.find(port.name); output != state.end())
                values.emplace(port.name, output->second);
            else
                throw std::invalid_argument(
                    "CPU participant Work input must name initialized state, step, indices or control");
        }
        return values;
    }
    std::vector<Range> OwnedRanges() const
    {
        std::map<uint32_t, intervals::Set> regions;
        for (const auto &port : recipes.at("initialize")->GetPorts())
            if (!port.input)
                intervals::Add(regions[port.range.slot], port.range.offset, port.range.offset + port.range.byteSize);
        std::vector<Range> ranges;
        for (const auto &[slot, spans] : regions)
            for (const auto &[begin, end] : spans)
                ranges.push_back({stateSlots.at(slot), begin, end - begin});
        for (const auto &[name, buffer] : controlStorage)
            ranges.push_back({buffer, 0, buffer->GetLogicalByteSize()});
        return ranges;
    }
};

PhysicsParticipant::PhysicsParticipant(const Component &component, CpuRecipes recipes, CpuControls controls,
                                       uint32_t count, const std::vector<Rigidbody *> &rigidbodies,
                                       const ExchangeStates &exchangeStates)
    : m_component(&component), m_count(count), m_initialCount(count)
{
    m_generation = NextParticipantGeneration();
    m_cpu = std::make_shared<CpuState>();
    m_cpu->recipes = std::move(recipes);
    const auto *world = WorldOf(&component);
    std::set<const Rigidbody *> unique;
    for (const auto *body : rigidbodies) {
        if (!world || WorldOf(body) != world || !unique.insert(body).second)
            throw std::invalid_argument(
                "CPU participant rigid bindings require distinct Rigidbody components in the same World");
        m_rigidbodies.emplace_back(body);
    }
    if (!m_cpu->recipes.count("initialize") || !m_cpu->recipes.at("initialize"))
        throw std::invalid_argument("CPU participant requires initialize Work");
    for (const auto &[name, recipe] : m_cpu->recipes) {
        if (name != "initialize" && name != "predict" && name != "prepare" && name != "exchange" && name != "accept")
            throw std::invalid_argument("Unknown CPU participant Work stage");
        if (!recipe)
            throw std::invalid_argument("CPU participant Work must be a native CPU recipe");
    }
    for (const auto stage : {PhysicsParticipantStage::Predict, PhysicsParticipantStage::Prepare,
                             PhysicsParticipantStage::Exchange, PhysicsParticipantStage::Accept})
        if (m_cpu->recipes.count(StageName(stage)))
            m_stages |= PhysicsParticipantStageBit(stage);
    for (auto &[name, control] : controls) {
        if (name == "step" || name == "indices" || !control.prototype ||
            control.prototype->GetDevice() != rhi::TensorDevice::Cpu || !control.prototype->IsContiguous() ||
            control.prototype->GetEffectiveByteOffset() ||
            control.prototype->GetLogicalByteSize() != control.prototype->GetCpuStorage()->GetByteSize() ||
            control.initial.size() != control.prototype->GetLogicalByteSize())
            throw std::invalid_argument(
                "CPU participant controls require complete contiguous CPU storage and author values");
        auto initial = std::make_shared<const std::vector<uint8_t>>(std::move(control.initial));
        m_initialControls.emplace(name, initial);
        m_pendingControls.emplace(name, std::move(initial));
        m_cpu->controls.emplace(name, CpuState::Control{control.prototype->GetShape(), control.prototype->GetDType(),
                                                        control.prototype->GetLogicalByteSize()});
    }
    const auto &initialize = *m_cpu->recipes.at("initialize");
    bool hasState = false;
    for (const auto &port : initialize.GetPorts()) {
        if (port.input)
            continue;
        if (port.name == "step" || port.name == "indices" || m_cpu->controls.count(port.name))
            throw std::invalid_argument("CPU participant state and runtime input names must be distinct");
        hasState = true;
    }
    if (!hasState)
        throw std::invalid_argument("CPU participant initialize must declare persistent outputs");
    if (!m_rigidbodies.empty())
        ValidateCpuRigidPorts();
    DeclareExchangeStates(exchangeStates);
    for (const auto &[stage, recipe] : m_cpu->recipes)
        for (const auto &port : recipe->GetPorts()) {
            if (!port.input || port.name == "step" || port.name == "indices" || m_cpu->controls.count(port.name) ||
                (stage == "exchange" &&
                 (m_exchangeStates.count(port.name) || (!m_rigidbodies.empty() && port.name == "rigid_motion"))))
                continue;
            const auto &ports = initialize.GetPorts();
            const auto output = std::find_if(
                ports.begin(), ports.end(), [&](const auto &value) { return !value.input && value.name == port.name; });
            if (stage == "initialize" || output == ports.end() || port.range.offset != output->range.offset ||
                port.range.byteSize > output->range.byteSize)
                throw std::invalid_argument("CPU participant input exceeds its initialized state port");
        }
}

void PhysicsParticipant::InitializeCpu()
{
    if (!m_cpu || IsRetired() || m_ready)
        return;
    // A rejected cold preparation must not leave later attempts bound to its
    // partial allocations. Only successful execution publishes readiness.
    m_cpu->instances.clear();
    m_cpu->state.clear();
    m_cpu->stateSlots.clear();
    m_cpu->controlStorage.clear();
    m_cpu->peers.clear();
    m_cpu->step.reset();
    m_cpu->indices.reset();
    m_cpu->rigidMotion.reset();
    for (const auto &[name, source] : m_exchangeStates) {
        const auto peer = source.owner.lock();
        if (!peer || peer->IsRetired()) {
            ReleasePeerExchange();
            break;
        }
        if (!peer->IsReady())
            throw std::logic_error("CPU participant Exchange requires its earlier registered peer to be initialized");
        m_cpu->peers.emplace(name, peer->m_cpu->state.at(source.output));
    }
    if (!m_rigidbodies.empty()) {
        const auto &slot = m_cpu->recipes.at("exchange")->GetSlots().at(m_rigidMotionSlot);
        m_cpu->rigidMotion = rhi::TensorBuffer::CreateCpu(slot.shape, slot.dtype);
    }
    for (const auto &[name, control] : m_cpu->controls) {
        auto buffer = rhi::TensorBuffer::CreateCpu(control.shape, control.dtype);
        std::memcpy(buffer->GetCpuDataPtr(), m_initialControls.at(name)->data(), buffer->GetLogicalByteSize());
        m_cpu->controlStorage.emplace(name, std::move(buffer));
    }
    for (const auto &[name, recipe] : m_cpu->recipes)
        for (const auto &port : recipe->GetPorts())
            if (port.input && (port.name == "step" || port.name == "indices")) {
                const bool indices = port.name == "indices";
                const auto &slot = recipe->GetSlots().at(port.range.slot);
                const uint64_t bytes = indices ? sizeof(PhysicsParticipantIndices) : sizeof(PhysicsParticipantStep);
                if (slot.external || port.range.offset || port.range.byteSize != bytes ||
                    CpuState::Bytes(slot) != bytes ||
                    slot.dtype != (indices ? rhi::TensorDType::UInt32 : rhi::TensorDType::Float32))
                    throw std::invalid_argument("CPU participant runtime ports require step f32[2] / indices u32[6]");
                auto &buffer = indices ? m_cpu->indices : m_cpu->step;
                if (!buffer)
                    buffer = rhi::TensorBuffer::CreateCpu(slot.shape, slot.dtype);
            }
    const auto &initialize = *m_cpu->recipes.at("initialize");
    auto instance = initialize.Instantiate(m_cpu->Inputs(initialize));
    for (const auto &port : initialize.GetPorts()) {
        if (port.input)
            continue;
        const auto &buffer = instance->GetBuffers().at(port.range.slot);
        m_cpu->stateSlots.emplace(port.range.slot, buffer);
        m_cpu->state.emplace(port.name, buffer);
    }
    m_cpu->instances.emplace("initialize", std::move(instance));
    for (const auto &[name, recipe] : m_cpu->recipes)
        if (name != "initialize")
            m_cpu->instances.emplace(name, recipe->Instantiate(m_cpu->Inputs(*recipe)));
    if (m_cpu->step) {
        const PhysicsParticipantStep timing{};
        std::memcpy(m_cpu->step->GetCpuDataPtr(), &timing, sizeof(timing));
    }
    if (m_cpu->indices) {
        const PhysicsParticipantIndices indices{
            0, 0, 0, 0, m_initialCount, uint32_t(PhysicsParticipantStage::Initialize)};
        std::memcpy(m_cpu->indices->GetCpuDataPtr(), &indices, sizeof(indices));
    }
    m_cpu->instances.at("initialize")->Execute();
    AcceptControls(m_initialControls);
    m_initialControls.clear();
    m_ready = true;
}

void PhysicsParticipant::ExecuteCpuStage(PhysicsParticipantStage stage, const PhysicsParticipantStageInputs &inputs,
                                         const Prefix &prefix)
{
    if (!m_cpu || !m_ready)
        throw std::logic_error("CPU participant stage requires initialized CPU Work");
    if (stage == PhysicsParticipantStage::Predict && inputs.substep == 0)
        for (const auto &[name, payload] : prefix.controls)
            std::memcpy(m_cpu->controlStorage.at(name)->GetCpuDataPtr(), payload->data(), payload->size());
    if (!(prefix.stages & PhysicsParticipantStageBit(stage)))
        return;
    const auto instance = m_cpu->instances.find(StageName(stage));
    if (instance == m_cpu->instances.end())
        return;
    if (m_cpu->step)
        std::memcpy(m_cpu->step->GetCpuDataPtr(), &inputs.timing, sizeof(inputs.timing));
    if (m_cpu->indices) {
        const PhysicsParticipantIndices indices{inputs.substep,    inputs.substeps, inputs.iteration,
                                                inputs.iterations, prefix.count,    uint32_t(stage)};
        std::memcpy(m_cpu->indices->GetCpuDataPtr(), &indices, sizeof(indices));
    }
    instance->second->Execute();
}

PhysicsParticipant::CpuRigidExchangeBuffers PhysicsParticipant::GetCpuRigidExchangeBuffers() const
{
    if (!m_cpu || !IsReady() || !m_cpu->rigidMotion)
        throw std::logic_error("CPU rigid exchange requires an initialized participant with rigid targets");
    const auto &impulses = m_cpu->instances.at("exchange")->GetBuffers().at(m_rigidImpulseSlot);
    return {static_cast<float *>(m_cpu->rigidMotion->GetCpuDataPtr()),
            static_cast<const float *>(static_cast<const rhi::TensorBuffer &>(*impulses).GetCpuDataPtr())};
}

void PhysicsParticipant::ValidateCpuRigidPorts()
{
    const auto exchange = m_cpu->recipes.find("exchange");
    if (exchange == m_cpu->recipes.end() || m_cpu->controls.count("rigid_motion") ||
        m_cpu->controls.count("rigid_impulse_delta"))
        throw std::invalid_argument(
            "CPU participant rigid targets require Exchange with dedicated motion and impulse ports");
    const uint64_t targets = m_rigidbodies.size();
    for (const auto &[stage, recipe] : m_cpu->recipes)
        for (const auto &port : recipe->GetPorts()) {
            const bool motion = port.name == "rigid_motion";
            if (!motion && port.name != "rigid_impulse_delta")
                continue;
            const auto &slot = recipe->GetSlots().at(port.range.slot);
            const uint64_t elements = targets * (motion ? 16u : 6u);
            if (stage != "exchange" || port.input != motion || slot.external || port.range.offset ||
                slot.dtype != rhi::TensorDType::Float32 ||
                slot.shape != std::vector<int64_t>{static_cast<int64_t>(elements)} ||
                port.range.byteSize != elements * sizeof(float))
                throw std::invalid_argument("CPU rigid exchange requires exact private f32[16N] / f32[6N] ports");
            auto &selected = motion ? m_rigidMotionSlot : m_rigidImpulseSlot;
            if (selected != UINT32_MAX)
                throw std::invalid_argument("CPU rigid exchange port is declared more than once");
            selected = port.range.slot;
        }
    if (m_rigidMotionSlot == UINT32_MAX || m_rigidImpulseSlot == UINT32_MAX || m_rigidMotionSlot == m_rigidImpulseSlot)
        throw std::invalid_argument("CPU rigid exchange requires distinct motion and impulse storage");
    for (const auto &port : exchange->second->GetPorts())
        if ((port.range.slot == m_rigidMotionSlot && port.name != "rigid_motion") ||
            (port.range.slot == m_rigidImpulseSlot && port.name != "rigid_impulse_delta"))
            throw std::invalid_argument("CPU rigid ports cannot alias other Work ports");
    // Motion is bound through a read-only native view. The isolated private
    // impulse output has no initialized input alias, so the Work proof requires
    // a complete writer before any read on every invocation.
}

void PhysicsParticipant::DeclareExchangeStates(const ExchangeStates &states)
{
    if (states.empty())
        return;
    if (m_cpu) {
        const auto exchange = m_cpu->recipes.find("exchange");
        if (exchange == m_cpu->recipes.end())
            throw std::invalid_argument("Shared CPU participant state requires Exchange Work");
        const auto &recipe = *exchange->second;
        const auto *world = WorldOf(m_component.GetComponent());
        std::map<uint32_t, std::pair<uint64_t, uint32_t>> slots;
        const auto find = [](const CpuWorkRecipe &work, const std::string &name, bool input) {
            const auto &ports = work.GetPorts();
            return std::find_if(ports.begin(), ports.end(),
                                [&](const auto &port) { return port.name == name && port.input == input; });
        };
        for (const auto &[name, source] : states) {
            const auto &[peer, output] = source;
            if (!peer || peer->IsRetired() || !peer->UsesCpu() || !world ||
                WorldOf(peer->m_component.GetComponent()) != world)
                throw std::invalid_argument(
                    "Shared CPU Exchange state requires a live CPU participant in the same World");
            const auto &initialize = *peer->m_cpu->recipes.at("initialize");
            const auto from = find(initialize, output, false);
            const auto to = find(recipe, name, true);
            const auto &localInitialize = *m_cpu->recipes.at("initialize");
            if (from == initialize.GetPorts().end() || to == recipe.GetPorts().end() || name == "step" ||
                name == "indices" || m_cpu->controls.count(name) ||
                find(localInitialize, name, false) != localInitialize.GetPorts().end() ||
                (!m_rigidbodies.empty() && name == "rigid_motion"))
                throw std::invalid_argument("CPU Exchange must bind a distinct input to named peer state");
            const auto &target = recipe.GetSlots().at(to->range.slot);
            const auto &origin = initialize.GetSlots().at(from->range.slot);
            if (target.external || target.shape != origin.shape || target.dtype != origin.dtype ||
                to->range.offset != from->range.offset || to->range.byteSize != from->range.byteSize)
                throw std::invalid_argument("CPU Exchange input must match its peer state allocation");
            const auto identity = std::make_pair(peer->m_generation, from->range.slot);
            const auto [entry, inserted] = slots.emplace(to->range.slot, identity);
            if (!inserted && entry->second != identity)
                throw std::invalid_argument("One CPU Exchange slot cannot bind different participant allocations");
            m_exchangeStates.emplace(name, ExchangeState{peer, output, {}});
        }
        for (const auto &port : recipe.GetPorts())
            if (port.input && slots.count(port.range.slot) && !states.count(port.name))
                throw std::invalid_argument("Local and peer CPU Exchange inputs cannot share one allocation slot");
        return;
    }
    const auto exchange = m_recipes.find("exchange");
    if (exchange == m_recipes.end())
        throw std::invalid_argument("Shared participant state requires Exchange Work");
    const auto &recipe = *exchange->second;
    const auto *world = WorldOf(m_component.GetComponent());
    std::map<std::pair<uint64_t, uint32_t>, uint64_t> owners;
    std::vector<uint64_t> identities(recipe.GetSlots().size());
    std::map<uint32_t, intervals::Set> grants;
    for (const auto &[name, source] : states) {
        const auto &[peer, output] = source;
        if (!peer || peer->IsRetired() || peer->UsesCpu() || !world ||
            WorldOf(peer->m_component.GetComponent()) != world)
            throw std::invalid_argument("Shared Exchange state requires a live participant in the same World");
        const auto &initialize = *peer->m_recipes.at("initialize");
        const auto *from = FindPort(initialize, output, false);
        const auto *to = FindPort(recipe, name, true);
        if (!from || !to || name == "step" || name == "indices" || m_controls.count(name) ||
            FindPort(*m_recipes.at("initialize"), name, false) || (!m_rigidbodies.empty() && name == "rigid_motion"))
            throw std::invalid_argument("Exchange must bind a distinct input to a named peer state");
        const auto &slot = recipe.GetSlots().at(to->range.slot);
        if (!slot.Accepts(initialize.GetSlots().at(from->range.slot).allocation) ||
            to->range.offset < from->range.offset ||
            to->range.offset + to->range.byteSize > from->range.offset + from->range.byteSize)
            throw std::invalid_argument("Exchange input must match its peer allocation and named state range");
        const auto key = std::make_pair(peer->m_generation, from->range.slot);
        const auto identity = owners.try_emplace(key, owners.size() + 1).first->second;
        auto &assigned = identities[to->range.slot];
        if (assigned && assigned != identity)
            throw std::invalid_argument("One Exchange slot cannot bind different participant allocations");
        assigned = identity;
        intervals::Add(grants[to->range.slot], from->range.offset, from->range.offset + from->range.byteSize);
        m_exchangeStates.emplace(name, ExchangeState{peer, output, {}});
    }
    for (const auto &port : recipe.GetPorts())
        if (port.input && identities[port.range.slot] && !states.count(port.name))
            throw std::invalid_argument("Local and peer Exchange inputs cannot share one allocation slot");
    recipe.ValidateStorageAliases(identities);
    const auto requireGranted = [&](const rhi::ComputeWorkRange &range) {
        const auto found = grants.find(range.slot);
        if (found != grants.end() && !intervals::Contains(found->second, range.offset, range.offset + range.byteSize))
            throw std::invalid_argument("Exchange kernel accesses outside its named peer states");
    };
    for (const auto &dispatch : recipe.GetDispatches()) {
        for (const auto &binding : dispatch.bindings)
            requireGranted(binding.range);
        if (dispatch.indirectArguments)
            requireGranted(*dispatch.indirectArguments);
    }
}

void PhysicsParticipant::ValidateRigidPorts()
{
    const auto exchange = m_recipes.find("exchange");
    if (exchange == m_recipes.end() || m_controls.count("rigid_motion") || m_controls.count("rigid_impulse_delta"))
        throw std::invalid_argument(
            "Participant rigid targets require Exchange with dedicated motion and impulse ports");
    const uint64_t targets = m_rigidbodies.size();
    const auto &recipe = *exchange->second;
    for (const auto &[stage, declared] : m_recipes)
        for (const auto &port : declared->GetPorts()) {
            const bool motion = port.name == "rigid_motion";
            const bool response = port.name == "rigid_impulse_delta";
            if (!motion && !response)
                continue;
            const auto &slot = declared->GetSlots().at(port.range.slot);
            const uint64_t elements = targets * (motion ? 16u : 6u);
            if (stage != "exchange" || port.input != motion || slot.external || port.range.offset ||
                slot.allocation.scalarType != rhi::ComputeScalarType::Float32 || slot.allocation.lanes != 1 ||
                slot.allocation.elementCount != elements || port.range.byteSize != elements * sizeof(float))
                throw std::invalid_argument("Participant rigid exchange needs exact private f32[16N] / f32[6N] ports");
            auto &selected = motion ? m_rigidMotionSlot : m_rigidImpulseSlot;
            if (selected != UINT32_MAX)
                throw std::invalid_argument("Participant rigid exchange port is declared more than once");
            selected = port.range.slot;
        }
    if (m_rigidMotionSlot == UINT32_MAX || m_rigidImpulseSlot == UINT32_MAX || m_rigidMotionSlot == m_rigidImpulseSlot)
        throw std::invalid_argument("Participant rigid exchange requires distinct motion and impulse storage");
    for (const auto &port : recipe.GetPorts())
        if ((port.range.slot == m_rigidMotionSlot && port.name != "rigid_motion") ||
            (port.range.slot == m_rigidImpulseSlot && port.name != "rigid_impulse_delta"))
            throw std::invalid_argument("Participant rigid ports cannot alias other Work ports");

    std::vector<std::pair<uint64_t, uint64_t>> written;
    for (const auto &dispatch : recipe.GetDispatches()) {
        for (const auto &binding : dispatch.bindings)
            if (binding.range.slot == m_rigidMotionSlot && binding.access != rhi::ComputeBufferAccess::Read)
                throw std::invalid_argument("Participant rigid motion is read only");
        if (dispatch.indirectArguments)
            continue;
        for (const auto &fact : dispatch.completeWrites)
            if (dispatch.bindings.at(fact.binding).range.slot == m_rigidImpulseSlot)
                written.emplace_back(fact.offset, fact.offset + fact.byteSize);
    }
    std::sort(written.begin(), written.end());
    uint64_t covered = 0;
    for (const auto &[first, end] : written) {
        if (first > covered)
            break;
        covered = std::max(covered, end);
    }
    if (covered != targets * 6u * sizeof(float))
        throw std::invalid_argument(
            "Participant Exchange must freshly write every rigid impulse row on each invocation");
}

bool PhysicsParticipantOutput::IsDone() const
{
    const auto participant = owner.lock();
    return ready || cancelled || !error.empty() || !participant || participant->IsRetired();
}
std::string PhysicsParticipantOutput::Error() const
{
    if (!error.empty())
        return error;
    if (cancelled)
        return "Participant output was cancelled";
    const auto participant = owner.lock();
    return !ready && (!participant || participant->IsRetired()) ? "Participant owner is retired" : "";
}
void PhysicsParticipantOutput::Cancel() noexcept
{
    cancelled = true;
    copySource.reset();
    value.reset();
    storage.reset();
    cpuValue.reset();
}
void PhysicsParticipantOutput::Fail(std::string reason)
{
    error = std::move(reason);
    copySource.reset();
    value.reset();
    storage.reset();
    cpuValue.reset();
}
void PhysicsParticipant::Retire() noexcept
{
    m_retired = true;
    m_maskedRestoreMetadata.reset();
    m_restoreConstants.reset();
    m_pendingGpuCount.reset();
    for (const auto &entry : m_outputs)
        if (const auto capture = entry.lock(); capture && !capture->ready)
            capture->Cancel();
    m_outputs.clear();
}
std::shared_ptr<PhysicsParticipantOutput> PhysicsParticipant::CaptureOutput(const std::string &name, uint64_t offset,
                                                                            std::optional<uint64_t> count)
{
    if (IsRetired())
        throw std::logic_error("Participant owner is retired");
    const auto &ports = m_cpu ? m_cpu->recipes.at("initialize")->GetPorts() : m_recipes.at("initialize")->GetPorts();
    const auto port =
        std::find_if(ports.begin(), ports.end(), [&](const auto &value) { return !value.input && value.name == name; });
    if (port == ports.end())
        throw std::invalid_argument("Participant output must name an initialized state port");
    const auto allocation = [&] {
        if (!m_cpu)
            return m_recipes.at("initialize")->GetSlots().at(port->range.slot).allocation;
        const auto &slot = m_cpu->recipes.at("initialize")->GetSlots().at(port->range.slot);
        const auto scalar = CpuScalarType(slot.dtype);
        const auto stride = rhi::TensorDTypeStorageBytes(slot.dtype, 1);
        return rhi::ComputeBufferDesc{CpuState::Bytes(slot) / stride, scalar, 1};
    }();
    const auto stride = allocation.GetElementStride();
    const uint64_t size = port->range.byteSize / stride;
    if (allocation.lanes != 1 || port->range.offset % stride || port->range.byteSize % stride || offset > size ||
        (count && (!*count || *count > size - offset)) || (!count && offset == size))
        throw std::invalid_argument("Participant output range exceeds its scalar port");
    auto result = std::make_shared<PhysicsParticipantOutput>();
    result->owner = shared_from_this();
    result->cpu = UsesCpu();
    result->name = name;
    result->token = m_nextOutput++;
    result->participantGeneration = m_generation;
    result->offset = offset;
    result->sourceByteOffset = port->range.offset + offset * stride;
    result->layout = {count.value_or(size - offset), allocation.scalarType, 1};
    const auto handle = m_component.GetComponent()->GetHandle();
    result->componentId = handle.id;
    result->componentGeneration = handle.generation;
    result->componentSceneId = handle.worldId;
    const auto *world = m_component.GetComponent()->GetGameObject()->GetScene()->GetRuntimeWorld();
    if (!world || world->handle->destroyRequested ||
        (world->handle->state != "preparing" && world->handle->state != "ready"))
        throw std::logic_error("Participant output requires a live RuntimeWorld");
    result->worldId = world->id;
    m_outputs.push_back(result);
    return result;
}
std::vector<std::shared_ptr<PhysicsParticipantOutput>> PhysicsParticipant::FreezeOutputs(uint64_t epoch, uint64_t step,
                                                                                         bool isFixedStep)
{
    if (!IsReady())
        return {};
    m_outputs.erase(std::remove_if(m_outputs.begin(), m_outputs.end(),
                                   [](const auto &entry) {
                                       const auto capture = entry.lock();
                                       return !capture || capture->IsDone();
                                   }),
                    m_outputs.end());
    std::vector<std::shared_ptr<PhysicsParticipantOutput>> copies;
    for (const auto &entry : m_outputs) {
        const auto capture = entry.lock();
        if (!capture || capture->copySource)
            continue;
        if (m_cpu) {
            const auto &source = m_cpu->state.at(capture->name);
            const auto bytes = capture->layout.GetByteSize();
            const auto *data = static_cast<const uint8_t *>(source->GetCpuDataPtr()) + capture->sourceByteOffset;
            auto copy = rhi::TensorBuffer::CreateCpu({static_cast<int64_t>(capture->layout.elementCount)},
                                                     source->GetDType(), data);
            capture->cpuValue = rhi::TensorBuffer::BorrowCpu(copy->GetCpuDataPtr(), bytes, copy->GetShape(),
                                                             rhi::ComputeContiguousStrides(copy->GetShape()), 0,
                                                             copy->GetDType(), true, copy);
            capture->simulationEpoch = epoch;
            capture->fixedStepIndex = step;
            capture->isFixedStep = isFixedStep;
            capture->ready = true;
            continue;
        }
        const auto &source = m_state.at(capture->name);
        const auto bytes = capture->layout.GetByteSize();
        if (!source->HasInitializedRange(capture->sourceByteOffset, bytes)) {
            capture->Fail("Participant output lacks an accepted complete writer");
            continue;
        }
        auto frozen = source->Freeze();
        capture->sourceWrite = frozen->GetLastWriteSubmission();
        capture->simulationEpoch = epoch;
        capture->fixedStepIndex = step;
        capture->isFixedStep = isFixedStep;
        if (capture->sourceByteOffset || bytes != source->GetByteSize()) {
            copies.push_back(capture);
            capture->copySource = std::move(frozen);
        } else {
            capture->value = std::move(frozen);
            capture->ready = true;
        }
    }
    return copies;
}
PhysicsGpuWork PhysicsParticipant::PrepareOutput(const std::shared_ptr<PhysicsParticipantOutput> &capture)
{
    if (IsRetired() || capture->IsDone())
        return {};
    auto self = shared_from_this();
    auto &host = m_recipes.at("initialize")->GetHost();
    if (!capture->storage)
        capture->storage = rhi::ComputeBuffer::TryCreatePrivate(host, capture->layout);
    const std::weak_ptr<PhysicsParticipantOutput> observed = capture;
    if (!capture->storage)
        return {nullptr, [self, observed] {
                    const auto capture = observed.lock();
                    return capture ? self->PrepareOutput(capture) : PhysicsGpuWork{};
                }};
    auto packet = rhi::PrepareComputeBatch(
        host, {}, {}, {},
        {{capture->copySource, capture->storage, {capture->sourceByteOffset, 0, capture->layout.GetByteSize()}}});
    return {packet, [self, observed, packet] {
                const auto capture = observed.lock();
                if (capture && !self->IsRetired() && !capture->IsDone()) {
                    capture->copySubmission = packet->GetSubmission();
                    capture->value = capture->storage->Freeze();
                    capture->ready = true;
                    capture->copySource.reset();
                    capture->storage.reset();
                }
                return PhysicsGpuWork{};
            }};
}

bool PhysicsParticipant::IsActive() const
{
    const auto *component = m_component.GetComponent();
    return IsReady() && component && component->HasAwake() && component->IsPreparationReady() &&
           component->IsEnabled() && component->GetGameObject() && component->GetGameObject()->IsActiveInHierarchy();
}
void PhysicsParticipant::SetControl(const std::string &name, std::vector<uint8_t> bytes)
{
    if (IsRetired())
        throw std::logic_error("Participant owner is retired");
    const bool valid = [&] {
        if (m_cpu) {
            const auto found = m_cpu->controls.find(name);
            return found != m_cpu->controls.end() && bytes.size() == found->second.bytes;
        }
        const auto found = m_controls.find(name);
        return found != m_controls.end() && bytes.size() == found->second.prototype->GetDesc().GetByteSize();
    }();
    if (!valid)
        throw std::invalid_argument("Control author value must match its declared storage");
    // New owner even for equal bytes: a caller may be overwriting GPU changes.
    m_pendingControls[name] = std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
}
void PhysicsParticipant::AcceptControls(const ControlPayloads &values)
{
    for (const auto &[name, payload] : values) {
        const auto pending = m_pendingControls.find(name);
        if (pending != m_pendingControls.end() && pending->second == payload)
            m_pendingControls.erase(pending);
    }
}
void PhysicsParticipant::ReleasePeerExchange()
{
    m_stages &= ~PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange);
    m_instances.erase("exchange");
    m_recipes.erase("exchange");
    m_exchangeStates.clear();
    m_rigidbodies.clear();
    m_rigidMotion.reset();
    if (m_cpu) {
        m_cpu->instances.erase("exchange");
        m_cpu->recipes.erase("exchange");
        m_cpu->peers.clear();
        m_cpu->rigidMotion.reset();
    }
}
PhysicsParticipant::Prefix PhysicsParticipant::CapturePrefix()
{
    const bool active = IsActive();
    bool peersActive = true;
    for (const auto &[name, state] : m_exchangeStates) {
        const auto peer = state.owner.lock();
        if (!peer || peer->IsRetired()) {
            ReleasePeerExchange();
            break;
        }
        if (active && !peer->IsActive())
            peersActive = false;
    }
    if (!active)
        return {};
    Prefix prefix{m_pendingControls, m_count, m_stages, {}, m_maskedRestoreMetadata, m_pendingGpuCount};
    if (!peersActive)
        prefix.stages &= ~PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange);
    if (m_rigidbodies.empty() || !(prefix.stages & PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange)))
        return prefix;
    const auto *world = WorldOf(m_component.GetComponent());
    prefix.rigidBodyIds.reserve(m_rigidbodies.size());
    for (const auto &reference : m_rigidbodies) {
        const auto *body = dynamic_cast<Rigidbody *>(reference.GetComponent());
        if (!body || WorldOf(body) != world || !body->IsEnabled() || !body->GetGameObject()->IsActiveInHierarchy() ||
            body->IsKinematic() || body->GetBodyId() == UINT32_MAX) {
            prefix.rigidBodyIds.clear();
            prefix.stages &= ~PhysicsParticipantStageBit(PhysicsParticipantStage::Exchange);
            return prefix;
        }
        prefix.rigidBodyIds.push_back(body->GetBodyId());
    }
    prefix.stages |= PhysicsParticipantStageBit(PhysicsParticipantStage::Prepare);
    return prefix;
}
void PhysicsParticipant::SetCount(uint32_t count)
{
    if (IsRetired())
        throw std::logic_error("Participant owner is retired");
    m_count = count;
    if (m_maskedRestoreMetadata)
        m_pendingGpuCount = count;
}

std::vector<rhi::ComputeBufferRead> PhysicsParticipant::CheckpointRanges() const
{
    // Only initialize outputs and declared controls can carry reads across Work
    // invocations. Other private recipe slots require a writer within each Work.
    std::map<uint32_t, intervals::Set> outputs;
    for (const auto &port : m_recipes.at("initialize")->GetPorts())
        if (!port.input)
            intervals::Add(outputs[port.range.slot], port.range.offset, port.range.offset + port.range.byteSize);
    std::vector<rhi::ComputeBufferRead> ranges;
    for (const auto &[slot, regions] : outputs)
        for (const auto &[begin, end] : regions)
            ranges.push_back({m_stateSlots.at(slot), begin, end - begin});
    for (const auto &[name, buffer] : m_controlStorage)
        ranges.push_back({buffer, 0, buffer->GetByteSize()});
    return ranges;
}

std::vector<std::array<uint64_t, 3>> PhysicsParticipant::CheckpointExternalWriters() const
{
    std::vector<std::array<uint64_t, 3>> writers;
    std::set<const rhi::ComputeBufferState *> seen;
    for (const auto &[name, recipe] : m_recipes)
        for (const auto &slot : recipe->GetSlots())
            if (slot.external && seen.insert(slot.external->GetWriterStateIdentity()).second) {
                const auto ticket = slot.external->GetLastWriteSubmission();
                writers.push_back({ticket.device, static_cast<uint64_t>(ticket.queue), ticket.serial});
            }
    return writers;
}

PhysicsParticipant::Checkpoint PhysicsParticipant::CaptureCheckpoint()
{
    ConsumeMaskedRestoreMetadata();
    if (m_cpu) {
        Checkpoint checkpoint{m_generation, m_stages, m_count, m_pendingControls, {}, {}};
        for (const auto &range : m_cpu->OwnedRanges()) {
            const auto *data = static_cast<const uint8_t *>(range.buffer->GetCpuDataPtr()) + range.offset;
            checkpoint.state.emplace_back(data, data + range.bytes);
        }
        return checkpoint;
    }
    auto &host = m_recipes.at("initialize")->GetHost();
    return {m_generation,
            m_stages,
            m_count,
            m_pendingControls,
            CheckpointExternalWriters(),
            rhi::CaptureComputeRanges(host, CheckpointRanges())};
}

void PhysicsParticipant::ValidateCheckpoint(const Checkpoint &checkpoint) const
{
    if (checkpoint.generation != m_generation || checkpoint.stages != m_stages)
        throw std::invalid_argument("World snapshot participant topology has changed");
    if (m_cpu) {
        const auto ranges = m_cpu->OwnedRanges();
        if (!checkpoint.externalWriters.empty() || checkpoint.state.size() != ranges.size())
            throw std::invalid_argument("World snapshot CPU participant state layout has changed");
        for (size_t index = 0; index < ranges.size(); ++index)
            if (checkpoint.state[index].size() != ranges[index].bytes)
                throw std::invalid_argument("World snapshot CPU participant state layout has changed");
        for (const auto &[name, bytes] : checkpoint.pendingControls) {
            const auto control = m_cpu->controlStorage.find(name);
            if (control == m_cpu->controlStorage.end() || !bytes ||
                bytes->size() != control->second->GetLogicalByteSize())
                throw std::invalid_argument("World snapshot CPU participant control layout has changed");
        }
        return;
    }
    if (checkpoint.externalWriters != CheckpointExternalWriters())
        throw std::invalid_argument("World snapshot participant external compute inputs have changed");
    const auto ranges = CheckpointRanges();
    if (ranges.size() != checkpoint.state.size())
        throw std::invalid_argument("World snapshot participant state layout has changed");
    for (size_t i = 0; i < ranges.size(); ++i)
        if (ranges[i].byteSize != checkpoint.state[i].size())
            throw std::invalid_argument("World snapshot participant state layout has changed");
    for (const auto &[name, bytes] : checkpoint.pendingControls) {
        const auto control = m_controlStorage.find(name);
        if (control == m_controlStorage.end() || bytes->size() != control->second->GetByteSize())
            throw std::invalid_argument("World snapshot participant control layout has changed");
    }
}

void PhysicsParticipant::RestoreCheckpoint(const Checkpoint &checkpoint)
{
    if (m_cpu) {
        const auto ranges = m_cpu->OwnedRanges();
        for (size_t index = 0; index < ranges.size(); ++index)
            std::memcpy(static_cast<uint8_t *>(ranges[index].buffer->GetCpuDataPtr()) + ranges[index].offset,
                        checkpoint.state[index].data(), ranges[index].bytes);
        m_pendingControls = checkpoint.pendingControls;
        m_count = checkpoint.count;
        for (const auto &entry : m_outputs)
            if (const auto output = entry.lock(); output && !output->IsDone())
                output->Cancel();
        return;
    }
    auto &host = m_recipes.at("initialize")->GetHost();
    // All local and peer Work instances keep their original logical buffer
    // owners. Frozen observations retain their prior storage generations.
    (void)rhi::RestoreComputeRanges(host, CheckpointRanges(), checkpoint.state);
    m_maskedRestoreMetadata.reset();
    m_pendingGpuCount.reset();
    m_pendingControls = checkpoint.pendingControls;
    m_count = checkpoint.count;
    for (auto &runtime : m_batchRuntime) {
        runtime.timing.reset();
        runtime.stageIndices.reset();
    }
    for (const auto &entry : m_outputs)
        if (const auto output = entry.lock(); output && !output->IsDone() && !output->copySource)
            output->Cancel();
}

std::vector<uint8_t> PhysicsParticipant::EncodeRestoreMetadata(uint32_t count, const ControlPayloads &pending) const
{
    const auto limit = std::min<uint64_t>(uint64_t{UINT32_MAX} + 1, std::numeric_limits<size_t>::max());
    uint64_t size = sizeof(count);
    for (const auto &[name, storage] : m_controlStorage) {
        if (size > limit - sizeof(uint32_t) || storage->GetByteSize() > limit - size - sizeof(uint32_t))
            throw std::length_error("Device-masked participant metadata exceeds its address range");
        size += sizeof(uint32_t) + storage->GetByteSize();
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size), 0);
    std::memcpy(bytes.data(), &count, sizeof(count));
    size_t offset = sizeof(count);
    for (const auto &[name, storage] : m_controlStorage) {
        const auto value = pending.find(name);
        const uint32_t present = value != pending.end();
        std::memcpy(bytes.data() + offset, &present, sizeof(present));
        offset += sizeof(present);
        if (present)
            std::memcpy(bytes.data() + offset, value->second->data(), value->second->size());
        offset += static_cast<size_t>(storage->GetByteSize());
    }
    return bytes;
}

PhysicsParticipant::MaskedRestorePreparation
PhysicsParticipant::PrepareMaskedRestoreCheckpoint(const Checkpoint &checkpoint) const
{
    if (m_cpu || !IsReady())
        throw std::logic_error("Device-masked participant restore requires initialized GPU Work");
    ValidateCheckpoint(checkpoint);
    MaskedRestorePreparation prepared;
    const auto ranges = CheckpointRanges();
    prepared.ranges.reserve(ranges.size() + 1);
    for (size_t i = 0; i < ranges.size(); ++i)
        prepared.ranges.push_back({ranges[i].buffer, ranges[i].offset, checkpoint.state[i]});
    prepared.metadata = m_maskedRestoreMetadata;
    if (!prepared.metadata) {
        auto current = EncodeRestoreMetadata(m_count, m_pendingControls);
        auto &host = m_recipes.at("initialize")->GetHost();
        prepared.metadata = std::make_shared<rhi::ComputeBuffer>(
            host, rhi::ComputeBufferDesc{current.size() / sizeof(uint32_t), rhi::ComputeScalarType::UInt32, 1});
        prepared.uploads.push_back({prepared.metadata, 0, std::move(current)});
    } else
        AppendRestoreMetadataUpdates(prepared.metadata, m_pendingGpuCount, m_pendingControls, prepared.uploads);
    prepared.constants = m_restoreConstants;
    if (!prepared.constants) {
        auto &host = m_recipes.at("initialize")->GetHost();
        prepared.constants =
            std::make_shared<rhi::ComputeBuffer>(host, rhi::ComputeBufferDesc{2, rhi::ComputeScalarType::UInt32, 1});
        prepared.uploads.push_back({prepared.constants, 0, Bytes(std::array<uint32_t, 2>{1, 0})});
    }
    // Preserve prior device authority, plus newer host author writes, before
    // applying the next mask. Never upload a stale complete host record.
    prepared.ranges.push_back(
        {prepared.metadata, 0, EncodeRestoreMetadata(checkpoint.count, checkpoint.pendingControls)});
    return prepared;
}

void PhysicsParticipant::AcceptMaskedRestoreCheckpoint(const MaskedRestorePreparation &prepared) noexcept
{
    m_maskedRestoreMetadata = prepared.metadata;
    m_restoreConstants = prepared.constants;
    m_pendingControls.clear();
    m_pendingGpuCount.reset();
    for (auto &runtime : m_batchRuntime) {
        runtime.timing.reset();
        runtime.stageIndices.reset();
    }
}

void PhysicsParticipant::ConsumeMaskedRestoreMetadata()
{
    if (!m_maskedRestoreMetadata)
        return;
    auto &host = m_recipes.at("initialize")->GetHost();
    const auto values =
        rhi::CaptureComputeRanges(host, {{m_maskedRestoreMetadata, 0, m_maskedRestoreMetadata->GetByteSize()}});
    const auto &bytes = values.at(0);
    uint32_t count;
    std::memcpy(&count, bytes.data(), sizeof(count));
    size_t offset = sizeof(count);
    ControlPayloads pending;
    for (const auto &[name, storage] : m_controlStorage) {
        uint32_t present;
        std::memcpy(&present, bytes.data() + offset, sizeof(present));
        offset += sizeof(present);
        if (present > 1)
            throw std::runtime_error("Device-masked participant control metadata is invalid");
        const auto size = static_cast<size_t>(storage->GetByteSize());
        if (present)
            pending.emplace(name, std::make_shared<const std::vector<uint8_t>>(bytes.data() + offset,
                                                                               bytes.data() + offset + size));
        offset += size;
    }
    for (const auto &[name, payload] : m_pendingControls)
        pending[name] = payload;
    m_count = m_pendingGpuCount.value_or(count);
    m_pendingControls = std::move(pending);
    m_maskedRestoreMetadata.reset();
    m_pendingGpuCount.reset();
    // Device stages overwrite the count word after uploading cached host
    // indices. Returning authority to the host invalidates that cache.
    for (auto &runtime : m_batchRuntime)
        runtime.stageIndices.reset();
}

void PhysicsParticipant::AppendRestoreMetadataUpdates(const std::shared_ptr<rhi::ComputeBuffer> &target,
                                                      std::optional<uint32_t> count, const ControlPayloads &pending,
                                                      std::vector<rhi::ComputeBufferUpdate> &updates) const
{
    if (count)
        updates.push_back({target, 0, Bytes(*count)});
    uint64_t offset = sizeof(uint32_t);
    for (const auto &[name, storage] : m_controlStorage) {
        if (const auto value = pending.find(name); value != pending.end()) {
            auto bytes = Bytes(uint32_t{1});
            bytes.insert(bytes.end(), value->second->begin(), value->second->end());
            updates.push_back({target, offset, std::move(bytes)});
        }
        offset += sizeof(uint32_t) + storage->GetByteSize();
    }
}

std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>>
PhysicsParticipant::Inputs(const rhi::ComputeWorkRecipe &recipe, bool initialize) const
{
    std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> result;
    for (const auto &port : recipe.GetPorts()) {
        if (!port.input)
            continue;
        if (port.name == "step")
            result.emplace(port.name, m_step);
        else if (port.name == "indices")
            result.emplace(port.name, m_indices);
        else if (!initialize && !m_rigidbodies.empty() && port.name == "rigid_motion")
            result.emplace(port.name, m_rigidMotion);
        else if (const auto control = m_controlStorage.find(port.name); control != m_controlStorage.end())
            result.emplace(port.name, control->second);
        else if (const auto peer = m_exchangeStates.find(port.name); peer != m_exchangeStates.end())
            result.emplace(port.name, peer->second.buffer);
        else if (!initialize && m_state.count(port.name))
            result.emplace(port.name, m_state.at(port.name));
        else
            throw std::invalid_argument("Participant Work input must name initialized state, step or control");
    }
    if (initialize)
        for (const auto &[name, storage] : m_state)
            result.emplace(name, storage);
    return result;
}
PhysicsParticipant::BoundStage::BoundStage(std::shared_ptr<rhi::ComputeWorkInstance> instance)
    : work(std::move(instance))
{
    const auto &recipe = work->GetRecipe();
    for (const auto &port : recipe.GetPorts()) {
        usesStep |= port.input && port.name == "step";
        usesIndices |= port.input && port.name == "indices";
    }
}
bool PhysicsParticipant::BindInstances()
{
    auto &host = m_recipes.at("initialize")->GetHost();
    for (auto &[name, state] : m_exchangeStates) {
        const auto peer = state.owner.lock();
        if (!peer || peer->IsRetired()) {
            ReleasePeerExchange();
            break;
        }
        // Bindings refer to earlier registrations. World preparation initializes
        // those owners before admitting this participant's initialization.
        if (!peer->IsReady())
            return false;
        state.buffer = peer->m_state.at(state.output);
    }
    if (!m_rigidbodies.empty() && !m_rigidMotion) {
        const auto &layout = m_recipes.at("exchange")->GetSlots().at(m_rigidMotionSlot).allocation;
        m_rigidMotion = rhi::ComputeBuffer::TryCreatePrivate(host, layout);
        if (!m_rigidMotion)
            return false;
    }
    for (const auto &[name, control] : m_controls)
        if (!m_controlStorage.count(name)) {
            auto buffer = rhi::ComputeBuffer::TryCreatePrivate(host, control.prototype->GetDesc());
            if (!buffer)
                return false;
            m_controlStorage.emplace(name, std::move(buffer));
        }
    for (const auto &[name, recipe] : m_recipes)
        for (const auto &port : recipe->GetPorts())
            if (port.input && (port.name == "step" || port.name == "indices")) {
                const bool indices = port.name == "indices";
                const auto &layout = recipe->GetSlots().at(port.range.slot).allocation;
                const uint64_t bytes = indices ? sizeof(PhysicsParticipantIndices) : sizeof(PhysicsParticipantStep);
                if (layout.GetByteSize() != bytes ||
                    layout.scalarType != (indices ? rhi::ComputeScalarType::UInt32 : rhi::ComputeScalarType::Float32) ||
                    layout.lanes != 1 || port.range.offset || port.range.byteSize != bytes)
                    throw std::invalid_argument("Participant runtime ports require step f32[2] / indices u32[6]");
                auto &storage = indices ? m_indices : m_step;
                if (!storage) {
                    storage = rhi::ComputeBuffer::TryCreatePrivate(host, layout);
                    if (!storage)
                        return false;
                }
            }
    const auto &initialize = *m_recipes.at("initialize");
    for (const auto &port : initialize.GetPorts()) {
        if (port.input)
            continue;
        auto &storage = m_stateSlots[port.range.slot];
        if (!storage) {
            // These are Compute FIFO writers. Explicit frozen published values
            // still protect their accepted allocation through the common API.
            storage = rhi::ComputeBuffer::TryCreatePrivate(host, initialize.GetSlots().at(port.range.slot).allocation);
            if (!storage)
                return false;
        }
        m_state.emplace(port.name, storage);
    }
    if (!m_instances.count("initialize")) {
        auto instance = m_recipes.at("initialize")->Instantiate(Bindings(Inputs(*m_recipes.at("initialize"), true)));
        if (!instance)
            return false;
        for (const auto &port : instance->GetRecipe().GetPorts())
            if (!port.input)
                m_state.emplace(port.name, instance->GetBuffers().at(port.range.slot));
        m_instances.try_emplace("initialize", std::move(instance));
    }
    for (const auto &[name, recipe] : m_recipes) {
        if (m_instances.count(name))
            continue;
        auto instance = recipe->Instantiate(Bindings(Inputs(*recipe, false)));
        if (!instance)
            return false;
        m_instances.try_emplace(name, std::move(instance));
    }
    return true;
}
PhysicsGpuWork PhysicsParticipant::PrepareInitialize()
{
    auto self = shared_from_this();
    if (IsRetired() || m_ready)
        return {};
    if (!BindInstances())
        return {nullptr, [self] { return self->PrepareInitialize(); }};
    std::vector<rhi::ComputeBufferUpdate> updates;
    for (const auto &[name, payload] : m_initialControls)
        updates.push_back({m_controlStorage.at(name), 0, *payload});
    const auto &initialize = m_instances.at("initialize");
    if (initialize.usesStep)
        updates.push_back({m_step, 0, Bytes(PhysicsParticipantStep{})});
    if (initialize.usesIndices) {
        const PhysicsParticipantIndices values{
            0u, 0u, 0u, 0u, m_initialCount, uint32_t(PhysicsParticipantStage::Initialize)};
        updates.push_back({m_indices, 0, Bytes(values)});
    }
    PhysicsGpuWork work{initialize.work->PrepareBatch(std::move(updates)), [self] {
                            self->AcceptControls(self->m_initialControls);
                            self->m_initialControls.clear();
                            if (!self->IsRetired())
                                self->m_ready = true;
                            return PhysicsGpuWork{};
                        }}; // Completion boundary: allocation or accepted dispatch is not readiness.
    return work;
}
std::optional<PhysicsParticipant::PreparedStage>
PhysicsParticipant::PrepareGpuStage(PhysicsParticipantStage stage, const PhysicsParticipantStageInputs &inputs,
                                    const Prefix &prefix, uint32_t runtimeSlot,
                                    std::shared_ptr<rhi::ComputeKernel> metadataKernel)
{
    PreparedStage result;
    result.host = &m_recipes.at("initialize")->GetHost();
    PreparedStage prolog;
    prolog.host = result.host;
    const bool device = bool(prefix.deviceMetadata);
    const bool consumeControls = device && stage == PhysicsParticipantStage::Predict && inputs.substep == 0;
    if (device && (!metadataKernel || !m_restoreConstants))
        throw std::logic_error("Device-authoritative participant metadata requires its native copy kernel");
    if (consumeControls) {
        AppendRestoreMetadataUpdates(prefix.deviceMetadata, prefix.countOverride, prefix.controls, result.updates);
        uint64_t offset = sizeof(uint32_t);
        for (const auto &[name, storage] : m_controlStorage) {
            AppendMaskedWords(prolog, metadataKernel, prefix.deviceMetadata, offset, prefix.deviceMetadata,
                              offset + sizeof(uint32_t), storage, 0, storage->GetByteSize());
            AppendMaskedWords(prolog, metadataKernel, m_restoreConstants, 0, m_restoreConstants, sizeof(uint32_t),
                              prefix.deviceMetadata, offset, sizeof(uint32_t));
            offset += sizeof(uint32_t) + storage->GetByteSize();
        }
    }
    const auto found = m_instances.find(StageName(stage));
    if (found != m_instances.end()) {
        const auto &work = *found->second.work;
        const auto &recipe = work.GetRecipe();
        work.AppendDispatches(result.dispatches);
        // Each stage's values are reused after its writer is accepted. The
        // private allocation can have outstanding readers on the compute queue.
        BatchRuntime runtime = runtimeSlot < m_batchRuntime.size() ? m_batchRuntime[runtimeSlot] : BatchRuntime{};
        for (const auto &port : recipe.GetPorts()) {
            if (!port.input || (port.name != "step" && port.name != "indices"))
                continue;
            for (const auto &other : recipe.GetPorts())
                if (&other != &port && other.range.slot == port.range.slot)
                    return std::nullopt;
            const auto &original = work.GetBuffers().at(port.range.slot);
            for (const auto &dispatch : result.dispatches)
                for (size_t i = 0; i < dispatch.buffers.size(); ++i)
                    if (dispatch.buffers[i] == original && dispatch.bufferAccesses[i] != rhi::ComputeBufferAccess::Read)
                        return std::nullopt;

            const bool indices = port.name == "indices";
            auto &storage = indices ? runtime.indices : runtime.step;
            if (!storage)
                storage = rhi::ComputeBuffer::TryCreatePrivate(*result.host, original->GetDesc());
            if (!storage)
                return std::nullopt;
            for (auto &dispatch : result.dispatches) {
                for (auto &buffer : dispatch.buffers)
                    if (buffer == original)
                        buffer = storage;
                if (dispatch.indirectArguments && dispatch.indirectArguments->buffer == original)
                    dispatch.indirectArguments->buffer = storage;
            }
            const auto upload = [&](auto &accepted, const auto &value) {
                if (accepted && std::memcmp(&*accepted, &value, sizeof(value)) == 0)
                    return;
                result.updates.push_back({storage, 0, Bytes(value)});
                accepted = value;
            };
            if (indices)
                upload(runtime.stageIndices, StageIndices(stage, inputs, device ? 0u : prefix.count));
            else
                upload(runtime.timing, inputs.timing);
            if (indices && device)
                AppendMaskedWords(prolog, metadataKernel, m_restoreConstants, 0, prefix.deviceMetadata, 0, storage,
                                  offsetof(PhysicsParticipantIndices, count), sizeof(uint32_t));
        }
        if (!result.updates.empty())
            result.accepted = [self = shared_from_this(), runtimeSlot, runtime = std::move(runtime)]() mutable {
                if (runtimeSlot >= self->m_batchRuntime.size())
                    self->m_batchRuntime.resize(size_t{runtimeSlot} + 1);
                self->m_batchRuntime[runtimeSlot] = std::move(runtime);
            };
    }
    if (!device && stage == PhysicsParticipantStage::Predict && inputs.substep == 0)
        for (const auto &[control, value] : prefix.controls)
            result.updates.push_back({m_controlStorage.at(control), 0, *value});
    if (consumeControls && prefix.countOverride) {
        auto accepted = std::move(result.accepted);
        result.accepted = [self = shared_from_this(), accepted = std::move(accepted), count = prefix.countOverride] {
            if (accepted)
                accepted();
            if (self->m_pendingGpuCount == count)
                self->m_pendingGpuCount.reset();
        };
    }
    result.updates.insert(result.updates.end(), std::make_move_iterator(prolog.updates.begin()),
                          std::make_move_iterator(prolog.updates.end()));
    result.dispatches.insert(result.dispatches.begin(), std::make_move_iterator(prolog.dispatches.begin()),
                             std::make_move_iterator(prolog.dispatches.end()));
    return result;
}

std::optional<PhysicsParticipant::DeviceRigidExchange>
PhysicsParticipant::PrepareDeviceRigidExchange(const PhysicsParticipantStageInputs &inputs, const Prefix &prefix,
                                               uint32_t runtimeSlot, std::shared_ptr<rhi::ComputeKernel> metadataKernel)
{
    constexpr auto stage = PhysicsParticipantStage::Exchange;
    if (prefix.rigidBodyIds.empty() || !(prefix.stages & PhysicsParticipantStageBit(stage)))
        return std::nullopt;
    auto work = PrepareGpuStage(stage, inputs, prefix, runtimeSlot, std::move(metadataKernel));
    if (!work)
        return std::nullopt;
    return DeviceRigidExchange{std::move(*work), m_rigidMotion,
                               m_instances.at("exchange").work->GetBuffers().at(m_rigidImpulseSlot)};
}

} // namespace infernux
