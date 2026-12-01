#pragma once

#include "PhysicsGpuWork.h"
#include "PhysicsParticipantStage.h"
#include "PhysicsTargetReference.h"
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <array>
#include <map>
#include <string>
#include <type_traits>

namespace infernux
{
class CpuWorkRecipe;
class Component;
class Rigidbody;
class PhysicsParticipant;
struct RuntimeWorldHandle;
namespace rhi
{
class TensorBuffer;
}

/// An immutable observation, owned by ordinary BufferSource leases.
/// The participant only keeps weak entries. Queue bundles retain submitted storage.
class PhysicsParticipantOutput final
{
  public:
    std::weak_ptr<PhysicsParticipant> owner;
    std::string name, error;
    uint64_t token = 0, participantGeneration = 0, worldId = 0;
    uint64_t componentId = 0, componentGeneration = 0, componentSceneId = 0;
    uint64_t offset = 0, sourceByteOffset = 0;
    rhi::ComputeBufferDesc layout;
    uint64_t simulationEpoch = 0, fixedStepIndex = 0;
    bool isFixedStep = false, ready = false, cancelled = false, cpu = false;
    rhi::SubmissionTicket sourceWrite, copySubmission;
    std::shared_ptr<rhi::ComputeBuffer> copySource, storage, value;
    std::shared_ptr<rhi::TensorBuffer> cpuValue;
    [[nodiscard]] bool IsDone() const;
    [[nodiscard]] bool IsReady() const
    {
        return ready && !cancelled && error.empty();
    }
    [[nodiscard]] std::string Error() const;
    void Cancel() noexcept;
    void Fail(std::string reason);
};

/// Exact scalar-array port ABI; independent from any project state layout.
struct PhysicsParticipantStep
{
    float substepDeltaTime, fixedDeltaTime;
};
struct PhysicsParticipantIndices
{
    uint32_t substep, substeps, iteration, iterations, count, stage;
};
static_assert(std::is_standard_layout_v<PhysicsParticipantStep> &&
              std::is_trivially_copyable_v<PhysicsParticipantStep>);
static_assert(std::is_standard_layout_v<PhysicsParticipantIndices> &&
              std::is_trivially_copyable_v<PhysicsParticipantIndices>);
static_assert(sizeof(PhysicsParticipantStep) == 8 && sizeof(PhysicsParticipantIndices) == 24);

/// Timing and indices supplied by the fixed-step scheduler to a project recipe.
/// Rigid exchange addresses the solver separately from these public inputs.
struct PhysicsParticipantStageInputs
{
    PhysicsParticipantStep timing;
    uint32_t substep, substeps, iteration, iterations;
};

/// Author values only. The allocation is per participant, never the prototype.
struct PhysicsParticipantControl
{
    std::shared_ptr<rhi::ComputeBuffer> prototype;
    std::vector<uint8_t> initial;
};

struct PhysicsParticipantCpuControl
{
    std::shared_ptr<rhi::TensorBuffer> prototype;
    std::vector<uint8_t> initial;
};

/// Native owner for public Work recipes. No project callback runs during a tick.
/// The selected tick captures shared owners; removal revokes later admission only.
class PhysicsParticipant final : public std::enable_shared_from_this<PhysicsParticipant>
{
  public:
    using Recipes = std::map<std::string, std::shared_ptr<rhi::ComputeWorkRecipe>>;
    using Controls = std::map<std::string, PhysicsParticipantControl>;
    using CpuRecipes = std::map<std::string, std::shared_ptr<CpuWorkRecipe>>;
    using CpuControls = std::map<std::string, PhysicsParticipantCpuControl>;
    using ExchangeStates = std::map<std::string, std::pair<std::shared_ptr<PhysicsParticipant>, std::string>>;
    using ControlPayloads = std::map<std::string, std::shared_ptr<const std::vector<uint8_t>>>;
    struct Prefix
    {
        ControlPayloads controls;
        uint32_t count, stages;
        std::vector<uint32_t> rigidBodyIds;
        std::shared_ptr<rhi::ComputeBuffer> deviceMetadata;
        std::optional<uint32_t> countOverride;
    };
    struct Checkpoint
    {
        uint64_t generation = 0;
        uint32_t stages = 0, count = 0;
        ControlPayloads pendingControls;
        std::vector<std::array<uint64_t, 3>> externalWriters;
        std::vector<std::vector<uint8_t>> state;
    };

    PhysicsParticipant(const Component &component, Recipes recipes, Controls controls, uint32_t count,
                       const std::vector<Rigidbody *> &rigidbodies, const ExchangeStates &exchangeStates);
    PhysicsParticipant(const Component &component, CpuRecipes recipes, CpuControls controls, uint32_t count,
                       const std::vector<Rigidbody *> &rigidbodies, const ExchangeStates &exchangeStates);
    [[nodiscard]] bool UsesCpu() const noexcept
    {
        return bool(m_cpu);
    }
    void InitializeCpu();
    void ExecuteCpuStage(PhysicsParticipantStage, const PhysicsParticipantStageInputs &, const Prefix &);
    struct CpuRigidExchangeBuffers
    {
        float *motion;
        const float *impulses;
    };
    [[nodiscard]] CpuRigidExchangeBuffers GetCpuRigidExchangeBuffers() const;
    [[nodiscard]] bool IsReady() const noexcept
    {
        return m_ready && !m_retired;
    }
    [[nodiscard]] bool IsRetired() const noexcept
    {
        return m_retired || !m_component.GetComponent();
    }
    [[nodiscard]] bool IsActive() const;
    /// Cold preparation hint only; Fixed routing still resolves accepted body ownership.
    void Retire() noexcept;
    [[nodiscard]] std::shared_ptr<PhysicsParticipantOutput> CaptureOutput(const std::string &name, uint64_t offset,
                                                                          std::optional<uint64_t> count);
    /// Pin allocations at the accepted boundary and return the ranges requiring a compact copy.
    [[nodiscard]] std::vector<std::shared_ptr<PhysicsParticipantOutput>> FreezeOutputs(uint64_t epoch, uint64_t step,
                                                                                       bool isFixedStep);
    [[nodiscard]] PhysicsGpuWork PrepareOutput(const std::shared_ptr<PhysicsParticipantOutput> &capture);
    void SetControl(const std::string &name, std::vector<uint8_t> bytes);
    void SetCount(uint32_t count);
    void AcceptControls(const ControlPayloads &values);
    [[nodiscard]] Prefix CapturePrefix();
    [[nodiscard]] Checkpoint CaptureCheckpoint();
    void ValidateCheckpoint(const Checkpoint &checkpoint) const;
    void RestoreCheckpoint(const Checkpoint &checkpoint);
    struct MaskedRestorePreparation
    {
        std::vector<rhi::ComputeBufferUpdate> uploads;
        std::vector<rhi::ComputeBufferUpdate> ranges;
        std::shared_ptr<rhi::ComputeBuffer> metadata, constants;
    };
    [[nodiscard]] MaskedRestorePreparation PrepareMaskedRestoreCheckpoint(const Checkpoint &checkpoint) const;
    void AcceptMaskedRestoreCheckpoint(const MaskedRestorePreparation &prepared) noexcept;
    [[nodiscard]] PhysicsGpuWork PrepareInitialize();
    struct PreparedStage
    {
        rhi::ComputeHost *host = nullptr;
        std::vector<rhi::ComputeBufferUpdate> updates;
        std::vector<rhi::ComputeDispatchDesc> dispatches;
        std::function<void()> accepted;
    };
    /// Lower one GPU-only stage without changing its bound state or private
    /// scratch identities. Each fixed stage has its own read-only runtime ports.
    [[nodiscard]] std::optional<PreparedStage> PrepareGpuStage(PhysicsParticipantStage,
                                                               const PhysicsParticipantStageInputs &, const Prefix &,
                                                               uint32_t runtimeSlot,
                                                               std::shared_ptr<rhi::ComputeKernel> metadataKernel = {});

    struct DeviceRigidExchange
    {
        PreparedStage work;
        std::shared_ptr<rhi::ComputeBuffer> motion, impulses;
    };
    [[nodiscard]] std::optional<DeviceRigidExchange> PrepareDeviceRigidExchange(const PhysicsParticipantStageInputs &,
                                                                                const Prefix &, uint32_t runtimeSlot,
                                                                                std::shared_ptr<rhi::ComputeKernel> metadataKernel = {});

  private:
    struct CpuState;
    std::shared_ptr<CpuState> m_cpu;
    struct ExchangeState
    {
        std::weak_ptr<PhysicsParticipant> owner;
        std::string output;
        std::shared_ptr<rhi::ComputeBuffer> buffer;
    };
    void DeclareExchangeStates(const ExchangeStates &states);
    void ReleasePeerExchange();
    void ValidateRigidPorts();
    void ValidateCpuRigidPorts();
    bool BindInstances();
    [[nodiscard]] std::vector<rhi::ComputeBufferRead> CheckpointRanges() const;
    [[nodiscard]] std::vector<std::array<uint64_t, 3>> CheckpointExternalWriters() const;
    [[nodiscard]] std::vector<uint8_t> EncodeRestoreMetadata(uint32_t count, const ControlPayloads &pending) const;
    void ConsumeMaskedRestoreMetadata();
    void AppendRestoreMetadataUpdates(const std::shared_ptr<rhi::ComputeBuffer> &target,
                                      std::optional<uint32_t> count, const ControlPayloads &pending,
                                      std::vector<rhi::ComputeBufferUpdate> &updates) const;
    std::shared_ptr<rhi::ComputeBuffer> m_maskedRestoreMetadata, m_restoreConstants;
    std::optional<uint32_t> m_pendingGpuCount;
    std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> Inputs(const rhi::ComputeWorkRecipe &recipe,
                                                                      bool initialize) const;
    PhysicsTargetReference m_component;
    std::vector<PhysicsTargetReference> m_rigidbodies;
    Recipes m_recipes;
    Controls m_controls;
    std::map<std::string, ExchangeState> m_exchangeStates;
    std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> m_state, m_controlStorage;
    std::map<uint32_t, std::shared_ptr<rhi::ComputeBuffer>> m_stateSlots;
    ControlPayloads m_pendingControls, m_initialControls;
    struct BoundStage
    {
        explicit BoundStage(std::shared_ptr<rhi::ComputeWorkInstance> instance);
        std::shared_ptr<rhi::ComputeWorkInstance> work;
        bool usesStep = false, usesIndices = false;
    };
    std::map<std::string, BoundStage> m_instances;
    std::shared_ptr<rhi::ComputeBuffer> m_step, m_indices, m_rigidMotion;
    struct BatchRuntime
    {
        std::shared_ptr<rhi::ComputeBuffer> step, indices;
        std::optional<PhysicsParticipantStep> timing;
        std::optional<PhysicsParticipantIndices> stageIndices;
    };
    std::vector<BatchRuntime> m_batchRuntime;
    uint32_t m_rigidMotionSlot = UINT32_MAX, m_rigidImpulseSlot = UINT32_MAX;
    std::vector<std::weak_ptr<PhysicsParticipantOutput>> m_outputs;
    uint64_t m_generation = 0, m_nextOutput = 1;
    uint32_t m_count, m_initialCount, m_stages = 0;
    bool m_ready = false, m_retired = false;
};

} // namespace infernux
