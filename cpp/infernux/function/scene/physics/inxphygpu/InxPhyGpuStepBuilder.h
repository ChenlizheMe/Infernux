// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0
//
// Internal step-compilation types, slot allocators, and stage-builder declarations
// shared across the InxPhyGpuStep translation units.

#pragma once

#include "../../GameObject.h"
#include "../../Rigidbody.h"
#include "InxPhyGpuCollisionModel.h"
#include "InxPhyGpuKernelCache.h"
#include "InxPhyGpuParticleExport.h"
#include "InxPhyGpuProgramSources.h"
#include "InxPhyGpuStep.h"
#include "PhysicsRayIndex.h"
#include "contact_report_layout.slang"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>

namespace infernux::physics::inxphygpu::detail
{
using namespace rhi;
using Access = ComputeBufferAccess;
constexpr auto R = Access::Read;
constexpr auto W = Access::Write;
constexpr auto RW = Access::ReadWrite;
// Match contact_avbd_dual.slang. Snapshots retain records and discard scratch.
constexpr uint32_t AvbdHistoryRecordWords = 32;
constexpr uint32_t AvbdHistoryAnchorWords = 6;
static_assert(sizeof(InxPhyGpuRay) == 48);
static_assert(sizeof(InxPhyGpuRayHit) == 32);
static_assert(sizeof(InxPhyGpuShapeCastHit) == 48);
static_assert(sizeof(InxPhyGpuBodyCommand) == 48);
static_assert(sizeof(ModelJointVectors) == 32);
static_assert(sizeof(ModelWords) == 16 && sizeof(ModelVector) == 16);
static_assert(sizeof(InxPhyGpuDistanceSpring) == 8);
static_assert(sizeof(InxPhyGpuBodyState) == PhysicsGpuPoseSource::RowBytes);
static_assert(sizeof(InxPhyGpuContactReport) == 96);
static_assert(static_cast<uint32_t>(ForceMode::Force) == 0 && static_cast<uint32_t>(ForceMode::Acceleration) == 1 &&
              static_cast<uint32_t>(ForceMode::Impulse) == 2 && static_cast<uint32_t>(ForceMode::VelocityChange) == 3);

inline uint32_t FloatWord(float value)
{
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}

enum ControlMotion : uint8_t
{
    Uncontrolled,
    DynamicControl,
    KinematicControl,
    StaticControl,
    ArticulatedControl,
};

struct Use
{
    uint32_t binding;
    uint32_t slot;
    Access access;
    bool complete = false;
};

struct InitialValue
{
    uint32_t slot;
    std::vector<uint8_t> data;
};

template <class Dispatch> void LinearGrid(Dispatch &dispatch)
{
    constexpr uint32_t groupsPerRow = 65535;
    dispatch.groupCountY = (dispatch.groupCountX - 1) / groupsPerRow + 1;
    dispatch.groupCountX = std::min(dispatch.groupCountX, groupsPerRow);
}

constexpr uint32_t FixedWorldBinding = 60;
constexpr uint32_t PackedWorldBinding = 61;

class StepBuilder
{
  public:
    StepBuilder(ComputeHost &host, ShaderCodeTarget target, uint32_t worlds,
                const std::vector<InxPhyGpuStepInitialWorld> *initialWorlds = nullptr, bool programsOnly = false)
        : worlds(worlds), host(host), target(target), initialWorlds(initialWorlds), programsOnly(programsOnly)
    {
    }

    std::vector<std::shared_ptr<ComputeKernel>> Programs() const
    {
        return programOrder;
    }

    uint32_t Slot(uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto index = static_cast<uint32_t>(slots.size());
        slots.push_back(
            {{std::max(uint64_t{1}, words), ComputeScalarType::UInt32, 1, BufferUsageFlags::Storage | usage},
             {},
             false});
        return index;
    }

    const InxPhyGpuWorldInitialState *ReferenceInitial() const noexcept
    {
        return initialWorlds ? initialWorlds->front().state : nullptr;
    }

    const PhysicsRayIndex &EnsureRayIndex(const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision)
    {
        if (!m_rayIndex || m_rayIndexModel != &model || m_rayIndexCollision != &collision) {
            m_rayIndex = BuildInxPhyGpuRayIndex(model, collision, ReferenceInitial());
            m_rayIndexModel = &model;
            m_rayIndexCollision = &collision;
        }
        return *m_rayIndex;
    }

    [[nodiscard]] bool HasBuiltRayIndex() const noexcept
    {
        return m_rayIndex.has_value();
    }

    [[nodiscard]] std::optional<PhysicsRayIndex> TakeBuiltRayIndex() noexcept
    {
        m_rayIndexModel = nullptr;
        m_rayIndexCollision = nullptr;
        return std::exchange(m_rayIndex, std::nullopt);
    }

    std::optional<uint32_t> TryBindImmutable(const std::shared_ptr<ComputeBuffer> &buffer,
                                             const ComputeBufferDesc &required)
    {
        if (programsOnly || !buffer)
            return std::nullopt;
        const auto ticket = buffer->GetLastWriteSubmission();
        ComputeWorkSlot candidate{required, buffer, false};
        if (!buffer->GetHost().SharesServicesWith(host) || !candidate.Accepts(buffer->GetDesc()) ||
            !buffer->GetBuffer().IsValid() || !ticket.IsValid() || ticket.device != host.device.GetDeviceId() ||
            !buffer->HasInitializedRange(0, required.GetByteSize()))
            return std::nullopt;
        const auto index = static_cast<uint32_t>(slots.size());
        slots.push_back(std::move(candidate));
        return index;
    }

    uint32_t BindConvexModel(const InxPhyGpuCollisionModel &collision)
    {
        const auto &words = collision.ConvexWords();
        const uint64_t expectedWords = std::max(size_t{1}, words.size()) * (sizeof(ModelWords) / sizeof(uint32_t));
        if (collision.sharedConvexData && sharedConvexSource == collision.sharedConvexData) {
            const ComputeBufferDesc required{expectedWords, ComputeScalarType::UInt32, 1, BufferUsageFlags::Storage};
            if (const auto slot = TryBindImmutable(sharedConvexModel, required)) {
                convexModelSlot = *slot;
                return *slot;
            }
        }
        const auto slot = Shared("convexModel", words);
        convexModelSlot = slot;
        return slot;
    }

    uint32_t BindAvbdColor(uint32_t color, uint32_t massStride)
    {
        if (worlds == 1 && previousAvbdColors && color < previousAvbdColors->size()) {
            const ComputeBufferDesc required{4, ComputeScalarType::UInt32, 1,
                                             BufferUsageFlags::Storage | BufferUsageFlags::Uniform};
            if (const auto slot = TryBindImmutable((*previousAvbdColors)[color], required))
                return *slot;
        }
        // contact_avbd_primal indexes mass by world * stride. For world zero
        // the stride can stay zero across changes to the packed mass layout.
        const ModelWords options{color, worlds == 1 ? 0u : massStride, 0, 0};
        return Seed("avbdColor" + std::to_string(color), 4, &options, 1, BufferUsageFlags::Uniform);
    }

    ComputeWorkRange Range(uint32_t slot) const
    {
        return {slot, 0, slots[slot].allocation.GetByteSize()};
    }

    uint32_t Seed(std::string name, uint64_t rowWords, const void *row, uint32_t rows = 1,
                  BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto slot = Slot(rowWords * rows, BufferUsageFlags::TransferDestination | usage);
        ports.push_back({std::move(name), Range(slot), true});
        if (programsOnly) {
            initial.push_back({slot, {}});
            return slot;
        }
        const auto totalBytes = Range(slot).byteSize;
        if (row && rowWords != 0 && rows == 1) {
            const auto *bytes = static_cast<const uint8_t *>(row);
            initial.emplace_back(InitialValue{slot, std::vector<uint8_t>(bytes, bytes + totalBytes)});
            return slot;
        }
        auto &value = initial.emplace_back(InitialValue{slot, std::vector<uint8_t>(totalBytes)});
        if (row && rowWords != 0) {
            const auto rowBytes = rowWords * sizeof(uint32_t);
            for (uint32_t index = 0; index < rows; ++index)
                std::memcpy(value.data.data() + index * rowBytes, row, rowBytes);
        }
        return slot;
    }

    template <class T>
    uint32_t SeedWorlds(std::string name, uint64_t rowCount, const InxPhyGpuWorldInitialState &defaults,
                        std::vector<T> InxPhyGpuWorldInitialState::*field)
    {
        static_assert(sizeof(T) % sizeof(uint32_t) == 0);
        const auto rowWords = rowCount * (sizeof(T) / sizeof(uint32_t));
        if (!initialWorlds || rowCount == 0) {
            const auto &values = defaults.*field;
            return Seed(std::move(name), rowWords, values.empty() ? nullptr : values.data(), worlds);
        }
        const auto slot = Seed(std::move(name), rowWords, nullptr, worlds);
        if (programsOnly)
            return slot;
        auto &upload = initial.back().data;
        const auto rowBytes = rowCount * sizeof(T);
        for (uint32_t world = 0; world < worlds; ++world) {
            const auto &values = (*initialWorlds)[world].state->*field;
            if (!values.empty())
                std::memcpy(upload.data() + world * rowBytes, values.data(), rowBytes);
        }
        return slot;
    }

    template <class T> uint32_t Shared(std::string name, const std::vector<T> &table)
    {
        static_assert(sizeof(T) % sizeof(uint32_t) == 0);
        const auto words = std::max(size_t{1}, table.size()) * (sizeof(T) / sizeof(uint32_t));
        return Seed(std::move(name), words, table.empty() ? nullptr : table.data());
    }

    const InxPhyGpuModel &WorldParameters(uint32_t world) const
    {
        return *(*initialWorlds)[world].model;
    }

    template <class T, class Read>
    uint32_t BindWorldTable(std::string name, const std::vector<T> &reference, Read read, bool *varies = nullptr,
                            bool forcePerWorld = false)
    {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % sizeof(uint32_t) == 0);
        constexpr uint64_t elementWords = sizeof(T) / sizeof(uint32_t);
        const uint64_t rowBytes = uint64_t{reference.size()} * sizeof(T);
        bool varying = false;
        for (uint32_t world = 0; initialWorlds && world < worlds; ++world) {
            const auto &rows = read(world);
            if (rows.size() != reference.size())
                throw std::invalid_argument("inxphygpu world parameter rows do not match their shared topology");
            if (rowBytes != 0 && rows.data() != reference.data())
                varying |= std::memcmp(rows.data(), reference.data(), rowBytes) != 0;
        }
        if (varies)
            *varies = varying;
        const bool perWorld = varying || forcePerWorld;
        const uint64_t wordCount = uint64_t{reference.size()} * elementWords * (perWorld ? worlds : 1u);
        const uint64_t byteCount = wordCount * sizeof(uint32_t);
        const auto &limits = host.device.GetCapabilities().portable;
        if (wordCount > UINT32_MAX ||
            (limits.maxStorageBufferBinding != 0u && byteCount > limits.maxStorageBufferBinding) ||
            (limits.maxBufferSize != 0u && byteCount > limits.maxBufferSize))
            throw std::length_error("inxphygpu world parameters exceed the storage binding limit");
        if (!perWorld)
            return Shared(std::move(name), reference);
        if (!initialWorlds)
            return Seed(std::move(name), rowBytes / sizeof(uint32_t), reference.empty() ? nullptr : reference.data(),
                        worlds);
        const auto slot = Seed(std::move(name), rowBytes / sizeof(uint32_t), nullptr, worlds);
        if (programsOnly)
            return slot;
        auto &upload = initial.back().data;
        for (uint32_t world = 0; world < worlds; ++world) {
            const auto &rows = read(world);
            std::memcpy(upload.data() + world * rowBytes, rows.data(), rowBytes);
        }
        return slot;
    }

    template <class T>
    uint32_t BindWorldTable(std::string name, const InxPhyGpuModel &model, std::vector<T> InxPhyGpuModel::*member,
                            bool *varies = nullptr, bool forcePerWorld = false)
    {
        return BindWorldTable(
            std::move(name), model.*member,
            [&](uint32_t world) -> const auto & { return WorldParameters(world).*member; }, varies, forcePerWorld);
    }

    uint32_t BindCollisionMaterials(const InxPhyGpuCollisionModel &collision)
    {
        const auto count = collision.materials.size();
        if (count > UINT32_MAX / 24u)
            throw std::length_error("inxphygpu material table exceeds the shader address space");
        bool varying = false;
        for (uint32_t world = 0; initialWorlds && world < worlds; ++world) {
            const auto *state = (*initialWorlds)[world].state;
            if (!state || state->sceneSurfaceParameters.empty())
                continue;
            const auto &values = state->sceneSurfaceParameters;
            if (values.size() != count)
                throw std::invalid_argument("inxphygpu world material rows must match the cooked collision topology");
            for (size_t row = 0; row < count; ++row) {
                const auto &value = values[row];
                if (!std::isfinite(value[0]) || value[0] < 0.0f || !std::isfinite(value[1]) || value[1] < 0.0f ||
                    value[1] > 1.0f)
                    throw std::invalid_argument("inxphygpu world surface coefficients must be finite and in range");
                varying |=
                    value[0] != collision.materials[row].friction[0] || value[1] != collision.materials[row].extra[2];
            }
        }
        sceneMaterialStride = varying ? static_cast<uint32_t>(count) : 0u;
        const uint64_t rows = uint64_t{count} * (varying ? worlds : 1u);
        const uint64_t words = 24u * rows;
        const uint64_t bytes = words * sizeof(uint32_t);
        const auto &limits = host.device.GetCapabilities().portable;
        if (words > UINT32_MAX || (limits.maxStorageBufferBinding != 0u && bytes > limits.maxStorageBufferBinding) ||
            (limits.maxBufferSize != 0u && bytes > limits.maxBufferSize))
            throw std::length_error("inxphygpu world materials exceed the device storage binding limit");
        if (!varying)
            return Shared("collisionMaterials", collision.materials);
        const auto slot = Seed("collisionMaterials", 24u * uint64_t{count}, collision.materials.data(), worlds);
        if (programsOnly)
            return slot;
        auto &upload = initial.back().data;
        for (uint32_t world = 0; world < worlds; ++world) {
            const auto *state = (*initialWorlds)[world].state;
            if (!state || state->sceneSurfaceParameters.empty())
                continue;
            for (size_t row = 0; row < count; ++row) {
                auto material = collision.materials[row];
                material.friction[0] = state->sceneSurfaceParameters[row][0];
                material.extra[2] = state->sceneSurfaceParameters[row][1];
                std::memcpy(upload.data() + (uint64_t{world} * count + row) * sizeof(material), &material,
                            sizeof(material));
            }
        }
        return slot;
    }

    ComputeWorkDispatch Dispatch(std::string_view module, std::string_view name, uint32_t x,
                                 std::initializer_list<Use> uses, bool groups = false)
    {
        return Bind(module, name, x, uses, groups);
    }

    template <class Uses>
    ComputeWorkDispatch Bind(std::string_view module, std::string_view name, uint32_t x, const Uses &uses,
                             bool groups = false, bool packedWorlds = false)
    {
        const auto &[program, entry] = Resolve(module, name, packedWorlds);
        ComputeWorkDispatch result;
        const auto width = entry.workgroupSize[0];
        const auto height = std::max(uint32_t{1}, entry.workgroupSize[1]);
        result.groupCountX = groups ? x : (x - 1) / width + 1;
        result.groupCountY = (worlds - 1) / height + 1;
        result.bindings.reserve(uses.size());
        for (const auto &use : uses) {
            const auto range = Range(use.slot);
            if (use.complete)
                result.completeWrites.push_back({static_cast<uint32_t>(result.bindings.size()), 0, range.byteSize});
            result.bindings.push_back({range, use.access});
        }
        result.kernel = Kernel(program, entry, uses, [](const Use &use) { return use.binding; });
        return result;
    }

    std::shared_ptr<ComputeKernel> Kernel(std::string_view module, std::string_view name,
                                          std::initializer_list<uint32_t> bindings)
    {
        const auto &[program, entry] = Resolve(module, name);
        return Kernel(program, entry, bindings, [](uint32_t binding) { return binding; });
    }

    void PrepareKernelInBindingOrder(std::string_view module, std::string_view name)
    {
        const auto &[program, entry] = Resolve(module, name);
        auto bindings = entry.bindings;
        std::sort(bindings.begin(), bindings.end());
        (void)Kernel(program, entry, bindings, [](const auto &binding) { return binding[1]; });
    }

    std::pair<const ShaderTargetCode &, const ShaderEntryPointCode &>
    Resolve(std::string_view module, std::string_view name, bool packedWorlds = false)
    {
        auto &cache = programs[packedWorlds];
        auto foundProgram = cache.find(module);
        if (foundProgram == cache.end())
            foundProgram = cache.emplace(module, &LoadInxPhyGpuProgram(module, target, packedWorlds)).first;
        const auto &program = *foundProgram->second;
        const auto entry = std::find_if(program.entries.begin(), program.entries.end(),
                                        [name](const auto &item) { return item.name == name; });
        if (entry == program.entries.end())
            throw std::logic_error("inxphygpu step program has no entry " + std::string(name));
        return {program, *entry};
    }

    template <class Bindings, class Projection>
    std::shared_ptr<ComputeKernel> Kernel(const ShaderTargetCode &program, const ShaderEntryPointCode &entry,
                                          const Bindings &bindings, Projection bindingOf)
    {
        auto &layout = kernels[&entry];
        if (layout && layout->Matches(program, entry, bindings, bindingOf))
            return layout->kernel;
        auto next = InxPhyGpuKernelCache::AcquireReflected(host, target, program, entry, bindings, bindingOf);
        // Permutations share the same native pipeline. Prepare it once per entry.
        if (!layout)
            programOrder.push_back(next->kernel);
        layout = std::move(next);
        return layout->kernel;
    }

    void Add(std::string_view module, std::string_view name, uint32_t x, std::initializer_list<Use> uses,
             bool groups = false)
    {
        if (x != 0)
            dispatches.push_back(Dispatch(module, name, x, uses, groups));
    }

    uint32_t Zero(std::string name, uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto slot = Slot(words, usage);
        ClearOnInitialize(std::move(name), slot);
        return slot;
    }

    bool TryReuseScratch(const std::string &name, uint32_t slot)
    {
        if (programsOnly || !reusableScratchPorts)
            return false;
        // Adjacent scene layouts normally bind scratch in the same order.
        // Optional stages may change it, so always match the name before use.
        const auto &previous = *reusableScratchPorts;
        const auto index = scratchPortSlots.size();
        const auto found =
            index < previous.size() && previous[index].first == name
                ? previous.begin() + index
                : std::find_if(
                      previous.begin(), previous.end(), [&](const auto &entry) { return entry.first == name; });
        if (found == previous.end())
            return false;
        const auto &buffer = found->second;
        if (!buffer || buffer->IsFrozen() || buffer->GetAllocation()->IsReadProtected() ||
            !buffer->GetHost().SharesServicesWith(host) || !buffer->GetBuffer().IsValid() ||
            !slots[slot].Accepts(buffer->GetDesc()) || !buffer->HasInitializedRange(0, Range(slot).byteSize))
            return false;
        reusedPortInputs.emplace_back(static_cast<uint32_t>(ports.size()), buffer);
        return true;
    }

    // A complete writer in the fixed recipe produces these rows from scratch.
    // Binding the predecessor as an output preserves the first-writer proof:
    // stale data cannot satisfy a read, even when the old allocation was initialized.
    uint32_t OverwrittenScratch(std::string name, uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto slot = Slot(words, usage);
        if (worlds == 1 && initialWorlds && !programsOnly) {
            if (TryReuseScratch(name, slot))
                ports.push_back({name, Range(slot), false});
            scratchPortSlots.emplace_back(std::move(name), slot);
        }
        return slot;
    }

    uint32_t ReusableZero(std::string name, uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto slot = Slot(words, usage);
        TryReuseScratch(name, slot);
        scratchPortSlots.emplace_back(name, slot);
        ClearOnInitialize(std::move(name), slot);
        return slot;
    }

    uint32_t TransientScratch(std::string name, uint64_t words, BufferUsageFlags usage = BufferUsageFlags::None)
    {
        const auto slot = Slot(words, usage);
        const bool reuse = TryReuseScratch(name, slot);
        scratchPortSlots.emplace_back(name, slot);
        if (reuse)
            ports.push_back({std::move(name), Range(slot), true});
        else
            ClearOnInitialize(std::move(name), slot);
        return slot;
    }

    uint32_t AdmittedScratch(std::string name, uint64_t words)
    {
        // Sparse writers leave the unadmitted rows initialized by the scene load.
        return worlds > 1 ? Zero(std::move(name), words) : Slot(words);
    }

    void ClearOnInitialize(std::string name, uint32_t slot)
    {
        const auto words = slots[slot].allocation.elementCount;
        if (words > UINT32_MAX)
            throw std::length_error("inxphygpu scratch exceeds the shader address space");
        ports.push_back({std::move(name), Range(slot), true});
        auto clear =
            Dispatch("state_snapshot", "initialize_step_scratch", static_cast<uint32_t>(words), {{5, slot, W, true}});
        LinearGrid(clear);
        initialize.push_back(std::move(clear));
    }

    template <class Uses>
    ComputeWorkDispatch BindAdmitted(std::string_view module, std::string_view entry, uint32_t jobs, const Uses &uses,
                                     bool groups = false)
    {
        if (worlds == 1)
            return Bind(module, entry, jobs, uses, groups);
        if (admittedRows == NoModelIndex)
            admittedRows = Slot(worlds);
        std::vector<Use> bindings(uses.begin(), uses.end());
        for (auto &binding : bindings)
            binding.complete = false;
        bindings.push_back({PackedWorldBinding, admittedRows, R});
        return Bind(module, entry, jobs, bindings, groups, true);
    }

    ComputeWorkDispatch BindAdmitted(std::string_view module, std::string_view entry, uint32_t jobs,
                                     std::initializer_list<Use> uses, bool groups = false)
    {
        return BindAdmitted<std::initializer_list<Use>>(module, entry, jobs, uses, groups);
    }

    void AddAdmitted(std::string_view module, std::string_view entry, uint32_t jobs, std::initializer_list<Use> uses,
                     bool groups = false)
    {
        if (jobs != 0)
            dispatches.push_back(BindAdmitted(module, entry, jobs, uses, groups));
    }

    ComputeWorkDispatch BindSelected(std::string_view module, std::string_view entry, uint32_t jobs,
                                     std::vector<Use> uses, bool groups = false)
    {
        if (worlds == 1)
            uses.push_back({FixedWorldBinding, worldSelection, R});
        return BindAdmitted(module, entry, jobs, uses, groups);
    }

    ComputeWorkDispatch PrepareWorldRows(uint32_t candidateCounts)
    {
        if (admittedRows == NoModelIndex)
            return {};
        ports.push_back({"admittedWorldRows", Range(admittedRows), true});
        std::vector<Use> uses{{7, admittedRows, W, true}, {FixedWorldBinding, worldSelection, R}};
        const bool collision = candidateCounts != NoModelIndex;
        if (collision) {
            ports.push_back({"collisionCandidateCounts", Range(candidateCounts), true});
            uses.push_back({8, candidateCounts, W, true});
        }
        auto plan = Bind("fixed_substeps", collision ? "plan_fixed_collision_worlds" : "plan_fixed_worlds", 1, uses);
        plan.groupCountY = 1;
        initialize.push_back(plan);
        return plan;
    }

    const uint32_t worlds;
    uint32_t worldSelection = NoModelIndex;
    uint32_t sceneMaterialStride = 0;
    bool worldBodiesVary = false;
    uint32_t admittedRows = NoModelIndex;
    uint32_t sceneJointState = NoModelIndex, sceneJointCount = 0;
    uint32_t sceneJointWatch = NoModelIndex, sceneJointReaction = NoModelIndex;
    uint32_t convexModelSlot = NoModelIndex;
    std::shared_ptr<const std::vector<ModelWords>> sharedConvexSource;
    std::shared_ptr<ComputeBuffer> sharedConvexModel;
    std::vector<ComputeWorkSlot> slots;
    std::vector<ComputeWorkPort> ports;
    std::vector<ComputeWorkDispatch> dispatches;
    std::vector<ComputeWorkDispatch> initialize;
    std::vector<InitialValue> initial;
    const InxPhyGpuStateHandoff::ScratchPorts *reusableScratchPorts = nullptr;
    const InxPhyGpuStateHandoff::SingleWorldAvbdColors *previousAvbdColors = nullptr;
    std::vector<uint32_t> singleWorldAvbdColorSlots;
    std::vector<std::pair<uint32_t, std::shared_ptr<ComputeBuffer>>> reusedPortInputs;
    std::vector<std::pair<std::string, uint32_t>> scratchPortSlots;

  private:
    ComputeHost &host;
    ShaderCodeTarget target;
    const std::vector<InxPhyGpuStepInitialWorld> *initialWorlds;
    bool programsOnly;
    std::array<std::unordered_map<std::string_view, const ShaderTargetCode *>, 2> programs;
    std::unordered_map<const ShaderEntryPointCode *, std::shared_ptr<const InxPhyGpuKernelCache::Entry>> kernels;
    std::vector<std::shared_ptr<ComputeKernel>> programOrder;
    std::optional<PhysicsRayIndex> m_rayIndex;
    const InxPhyGpuModel *m_rayIndexModel = nullptr;
    const InxPhyGpuCollisionModel *m_rayIndexCollision = nullptr;
};

inline ComputeDispatchDesc BindDispatch(ComputeWorkDispatch command,
                                        const std::vector<std::shared_ptr<ComputeBuffer>> &buffers)
{
    ComputeDispatchDesc snapshot;
    snapshot.kernel = std::move(command.kernel);
    snapshot.groupCountX = command.groupCountX;
    snapshot.groupCountY = command.groupCountY;
    snapshot.proof.emplace();
    snapshot.proof->writes = std::move(command.completeWrites);
    snapshot.buffers.reserve(command.bindings.size());
    snapshot.bufferAccesses.reserve(command.bindings.size());
    if (command.bindings.size() > 1)
        snapshot.proof->reads.reserve(command.bindings.size());
    for (const auto &binding : command.bindings) {
        if (binding.access != W)
            snapshot.proof->reads.push_back(
                {static_cast<uint32_t>(snapshot.buffers.size()), 0, binding.range.byteSize});
        snapshot.buffers.push_back(buffers[binding.range.slot]);
        snapshot.bufferAccesses.push_back(binding.access);
    }
    return snapshot;
}

struct ContactSlots
{
    uint32_t candidateCounts;
    uint32_t counts;
    uint32_t records;
    uint32_t narrowphaseStatus;
    uint32_t pairRules;
    uint32_t materials;
    uint32_t rowGrid;
    uint32_t rowTileCount;
};

struct GeometrySlots
{
    uint32_t geometries, bounds, frames, shapes, data;
};

struct CollisionPredictionInputs
{
    uint32_t bodies = NoModelIndex;
    uint32_t velocities = NoModelIndex;
    uint32_t timesteps = NoModelIndex;
    uint32_t prescribed = NoModelIndex;
    uint32_t fixedSteps = NoModelIndex;
};

struct CandidateSlots
{
    uint32_t counts, pairs, rules, settings;
    uint32_t emitWorkers = 0;
};

struct BodyControlSlots
{
    uint32_t spans, commands, force, saved, prescribed, fixedSteps, activity, pendingWrenches;
};

struct RaySlots
{
    uint32_t inputs = NoModelIndex, hits = NoModelIndex, settings = NoModelIndex;
    uint32_t metadata = NoModelIndex;
    uint32_t inputSettings = NoModelIndex, outputSettings = NoModelIndex;
    uint32_t closestSettings = NoModelIndex, closestResult = NoModelIndex;
    uint32_t overlapRequest = NoModelIndex, overlapMask = NoModelIndex;
    uint32_t particlePoses = NoModelIndex, particleShapes = NoModelIndex, particleCold = NoModelIndex;
    ComputeWorkDispatch pack, project, traceAll, closest, overlap;
    bool lazyRayBvh = false;
};

struct LazyPublishedRayState
{
    std::mutex mutex;
    ShaderCodeTarget shaderTarget{ShaderCodeTarget::SpirV};
    InxPhyGpuRayBatchLayout layout{};
    uint32_t geometryCount = 0;
    std::shared_ptr<ComputeBuffer> localBounds;
    std::shared_ptr<ComputeBuffer> geometryFrames;
    std::shared_ptr<ComputeBuffer> collisionShapes;
    std::shared_ptr<ComputeBuffer> rayMetadata;
    std::shared_ptr<ComputeBuffer> convexData;
    std::optional<PhysicsRayIndex> prebuiltIndex;
    std::optional<LazyRayBvhSource> source;

    bool built = false;
    std::shared_ptr<ComputeBuffer> nodesBuffer;
    std::vector<uint8_t> nodesUpload;
    std::shared_ptr<ComputeBuffer> refitSubtreesBuffer;
    ModelWords refitSubtreesWords{};
    std::shared_ptr<ComputeBuffer> refitRootBuffer;
    ModelWords refitRootWords{};
};

constexpr uint32_t SavedMotionWords = 44;
constexpr uint32_t MaxBodyCommands = UINT32_MAX / SavedMotionWords;

struct ContactWorkSlots
{
    uint32_t offsets = NoModelIndex;
    uint32_t grids = NoModelIndex;
};

constexpr uint32_t ContactSortWork = 0;
constexpr uint32_t ContactWakeWork = 1;
constexpr uint32_t ContactMergeWork = 2;

inline void SetContactWorkGrid(ComputeWorkDispatch &dispatch, ContactWorkSlots work, uint32_t phase)
{
    dispatch.groupCountY = 1;
    dispatch.indirectArguments =
        ComputeWorkRange{work.grids, uint64_t{phase} * sizeof(ModelWords), ComputeIndirectArguments::ByteSize};
}

struct AvbdHistoryPublication
{
    uint32_t acceptedRows = NoModelIndex;
    ComputeWorkDispatch begin, rows, header;
};

struct ContactResponse
{
    uint32_t acceleration;
    uint32_t status;
    uint32_t topology;
    uint32_t reportRecords = NoModelIndex;
    std::vector<ComputeWorkDispatch> capture;
    uint32_t settings;
    ModelWords worldDefaults;
    std::vector<ComputeWorkDispatch> appendSweptReports;
    uint32_t reportCapacity = 0;
    ComputeWorkDispatch captureJointReactions{};
    ConstraintTapeBuffers<uint32_t> constraintSources{};
    uint32_t constraintRows = 0;
    uint32_t constraintColumns = 0;
    bool rigidContactColumns = false;
    uint32_t reportFilter = NoModelIndex;
    uint32_t inlineReportRecords = NoModelIndex;
    uint32_t reportFilterWordsPerWorld = 0;
    uint32_t reportStationaryWordsPerWorld = 0;
    std::vector<ComputeWorkDispatch> clearReports;
    uint32_t solvedSceneDisplacement = NoModelIndex;
    AvbdHistoryPublication historyPublication{};
    ContactWorkSlots contactWakeWork{};
    bool detectContacts = false;
};

struct SweptContactReports
{
    uint32_t slot = NoModelIndex;
    uint32_t capacity = 0;
};

struct ContactDynamics
{
    uint32_t dofs;
    uint32_t bodyModel;
    uint32_t bodyPose;
    uint32_t centeredDof;
    uint32_t subtreeCom;
    uint32_t velocities;
    uint32_t mass;
    uint32_t smoothForce;
    uint32_t smoothAcceleration;
    uint32_t previousAcceleration;
    uint32_t motionModel;
    uint32_t fixedSteps;
    uint32_t prescribedMotion;
    uint32_t bodyVelocity;
    uint32_t positions = NoModelIndex;
    uint32_t joints = NoModelIndex;
    uint32_t sceneMotion = NoModelIndex;
    uint32_t geometryFrames = NoModelIndex;
};

struct SceneWakeWork
{
    const BodyControlSlots *control;
    uint32_t groups;
    uint32_t applied;
    InxPhyGpuSleepSettings sleep{};
    uint32_t gravity = NoModelIndex;
};

constexpr uint32_t CompactSceneActivityWidth = 64;
constexpr uint32_t ContactSortTileSize = 256;

struct BodyBoundsSlots
{
    uint32_t request = NoModelIndex, mask = NoModelIndex;
    std::vector<uint32_t> rows;
    ComputeWorkDispatch select;
};

// Collision and spatial-index stage builders (InxPhyGpuStepCollision.cpp)
GeometrySlots BindGeometry(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                           bool rays);
ContactSlots AddCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                          uint32_t dimensions, uint32_t bodyPose, const GeometrySlots &geometry,
                          InxPhyGpuCollisionCapacity capacity, float minimumRestitutionSpeed,
                          CollisionPredictionInputs prediction);
ContactSlots BindEmptyContactStream(StepBuilder &b);
RaySlots AddRayWork(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                    const GeometrySlots &geometry, InxPhyGpuRayBatchLayout layout,
                    std::vector<ComputeWorkDispatch> &work, bool published);
RaySlots AddPublishedQuerySlots(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                const GeometrySlots &geometry, InxPhyGpuRayBatchLayout layout);
BodyBoundsSlots AddPublishedBodyBounds(StepBuilder &b, const GeometrySlots &geometry, uint32_t metadata,
                                       uint32_t bodyCount, const std::vector<ModelGeometry> &geometries,
                                       std::vector<uint32_t> bodyRows);

// Wake graph, constraint assembly, AVBD solver and CCD builders (InxPhyGpuStepSolver.cpp).
BodyControlSlots BindBodyControls(StepBuilder &b, const InxPhyGpuModel &model, uint32_t capacity, bool multiple);
struct SceneCcdSlots
{
    uint32_t table = NoModelIndex;
    uint32_t work = NoModelIndex;
    uint32_t rayNodeCount = 0;
    uint32_t refitSubtrees = 0;
    bool refitRoot = false;
    uint32_t impactCapacity = 0;
    bool angular = false;
};
SceneCcdSlots PrepareSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model,
                                              const InxPhyGpuCollisionModel &collision,
                                              const InxPhyGpuContactSolver &solver, uint32_t impactCapacity,
                                              uint32_t positions);
void AddSceneContinuousCollision(StepBuilder &b, const InxPhyGpuModel &model, const InxPhyGpuCollisionModel &collision,
                                 const GeometrySlots &geometry, const ContactSlots &contacts, uint32_t stepSizes,
                                 const SceneCcdSlots &ccd, uint32_t bodies, uint32_t start, uint32_t positions,
                                 uint32_t velocities, uint32_t previousAcceleration, uint32_t status,
                                 const BodyControlSlots &controls, uint32_t reportSlot);
void AddSceneWakeWork(StepBuilder &b, const InxPhyGpuModel &model, const ContactDynamics &dyn,
                      const SceneWakeWork &wake, const ContactSlots *contacts = nullptr, ContactWorkSlots work = {},
                      uint32_t settings = NoModelIndex, uint32_t colliderTopology = NoModelIndex,
                      uint32_t joints = NoModelIndex, bool compactContacts = false);
ContactResponse AddContactResponse(StepBuilder &b, const InxPhyGpuModel &model, const ContactSlots &stream,
                                   InxPhyGpuCollisionCapacity capacity, const InxPhyGpuContactSolver &solver,
                                   float timestep, const ContactDynamics &dyn, uint32_t factors, uint32_t inverse,
                                   bool contactReports, uint32_t substeps, const rhi::DeviceLimits &deviceLimits,
                                   const SceneWakeWork &wake, uint32_t sceneJoints, uint32_t jointParameters,
                                   SweptContactReports swept, bool independentScene, bool hasArticulatedBodies);

} // namespace infernux::physics::inxphygpu::detail
