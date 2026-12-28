#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/scene/physics/inxphygpu/InxPhyGpuKernelCache.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace infernux::rhi;

namespace
{
class TestDevice final : public Device
{
  public:
    ShaderSourceLanguage GetShaderSourceLanguage() const noexcept override
    {
        return ShaderSourceLanguage::SpirV;
    }
    DeviceId GetDeviceId() const noexcept override
    {
        return 1;
    }
    DeviceCaps caps;
    std::shared_ptr<DeviceLifetime> lifetime = std::make_shared<DeviceLifetime>();
    std::set<uint32_t> live;
    uint32_t next = 1;
    TestDevice()
    {
        caps.limits.maxComputeWorkgroupCount[0] = 4;
        caps.limits.maxComputeWorkgroupCount[1] = 3;
        caps.limits.maxComputeWorkgroupCount[2] = 2;
    }
    const DeviceCaps &GetCapabilities() const noexcept override
    {
        return caps;
    }
    std::shared_ptr<DeviceLifetime> GetLifetime() const noexcept override
    {
        return lifetime;
    }
    template <class H> H Allocate()
    {
        live.insert(next);
        return H{next++, ComposeHandleGeneration(1, 1)};
    }
    template <class H> void Free(H h)
    {
        if (h.IsValid())
            assert(live.erase(h.index) == 1);
    }
    TextureHandle CreateTexture(const TextureDesc &) override
    {
        assert(false);
        return {};
    }
    TextureViewHandle CreateTextureView(const TextureViewDesc &) override
    {
        assert(false);
        return {};
    }
    SamplerHandle CreateSampler(const SamplerDesc &) override
    {
        assert(false);
        return {};
    }
    BufferHandle CreateBuffer(const BufferDesc &) override
    {
        ++bufferCreations;
        return Allocate<BufferHandle>();
    }
    uint32_t bufferCreations = 0;
    ShaderModuleHandle CreateShaderModule(const ShaderModuleDesc &) override
    {
        return Allocate<ShaderModuleHandle>();
    }
    BindingLayoutHandle CreateBindingLayout(const BindingLayoutDesc &) override
    {
        return Allocate<BindingLayoutHandle>();
    }
    BindGroupHandle CreateBindGroup(const BindGroupDesc &) override
    {
        return Allocate<BindGroupHandle>();
    }
    GraphicsPipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc &) override
    {
        assert(false);
        return {};
    }
    ComputePipelineHandle CreateComputePipeline(const ComputePipelineDesc &) override
    {
        return Allocate<ComputePipelineHandle>();
    }
    bool pipelinesReady = true;
    uint32_t scheduledPipelines = 0;
    ComputePipelinePreparation PrepareComputePipeline(const ComputePipelineDesc &) override
    {
        ++scheduledPipelines;
        ComputePipelinePreparation preparation;
        preparation.ready = [this] { return pipelinesReady; };
        preparation.publish = [this] { return Allocate<ComputePipelineHandle>(); };
        return preparation;
    }
    bool WriteBuffer(BufferHandle, uint64_t, const void *, uint64_t) override
    {
        return true;
    }
    bool ReadBuffer(BufferHandle, uint64_t, void *data, uint64_t size) override
    {
        std::memset(data, 0, static_cast<size_t>(size));
        return true;
    }
    void Release(TextureHandle h) noexcept override
    {
        Free(h);
    }
    void Release(TextureViewHandle h) noexcept override
    {
        Free(h);
    }
    void Release(SamplerHandle h) noexcept override
    {
        Free(h);
    }
    void Release(BufferHandle h) noexcept override
    {
        Free(h);
    }
    void Release(ShaderModuleHandle h) noexcept override
    {
        Free(h);
    }
    void Release(BindingLayoutHandle h) noexcept override
    {
        Free(h);
    }
    void Release(BindGroupHandle h) noexcept override
    {
        Free(h);
    }
    void Release(GraphicsPipelineHandle h) noexcept override
    {
        Free(h);
    }
    void Release(ComputePipelineHandle h) noexcept override
    {
        Free(h);
    }
};

// Record through the real batch metadata path; encoders below execute no GPU
// math. Vulkan tests cover values; this fixture covers ownership and admission.
class TestRecordingContext final : public ComputeRecordingContext
{
  public:
    std::string barriers;
    char pendingBarrier = '-';
    void AfterDispatch(std::string_view) override
    {
        barriers += pendingBarrier;
        pendingBarrier = '-';
    }
    std::vector<std::pair<BufferHandle, uint64_t>> indirect;
    bool indirectDependency = false;
    ComputeCommandEncoder Compute() override
    {
        static const ComputeCommandEncoder::DispatchTable table{
            [](void *, ComputePipelineHandle) {},
            [](void *, ComputePipelineHandle, uint32_t, BindGroupHandle) {},
            [](void *, ComputePipelineHandle, uint32_t, const void *) {},
            [](void *, uint32_t, uint32_t, uint32_t) {},
            [](void *context, BufferHandle buffer, uint64_t offset) {
                static_cast<TestRecordingContext *>(context)->indirect.emplace_back(buffer, offset);
            },
            [](void *, ComputePipelineHandle, BindGroupHandle) { return true; }};
        return {this, &table};
    }
    TransferCommandEncoder Transfer() override
    {
        static const TransferCommandEncoder::DispatchTable table{
            [](void *, BufferHandle, BufferHandle, const BufferCopyRegion &) {},         nullptr, nullptr, nullptr,
            [](void *, BufferHandle, uint64_t, const void *, uint64_t) { return true; }, nullptr};
        return {this, &table};
    }
    void PipelineBarrier(PipelineStage, Access, PipelineStage destination, Access access) override
    {
        const bool indirectRead =
            (static_cast<uint64_t>(destination) & static_cast<uint64_t>(PipelineStage::DrawIndirect)) &&
            (static_cast<uint64_t>(access) & static_cast<uint64_t>(Access::IndirectRead));
        indirectDependency |= indirectRead;
        if (!barriers.empty())
            pendingBarrier = indirectRead ? 'I' : 'C';
    }
    void Require(SubmissionTicket) override
    {
    }
};

class TestQueue final : public ComputeQueue
{
  public:
    std::string barriers;
    uint64_t submissions = 0;
    uint64_t waits = 0;
    uint64_t completed = 0;
    bool complete = true;
    std::vector<std::pair<BufferHandle, uint64_t>> indirect;
    bool indirectDependency = false;
    std::map<uint64_t, ComputeSubmissionResources> retained;
    ~TestQueue() override
    {
        complete = true;
        Collect();
    }
    SubmissionTicket Submit(const Recorder &record, ComputeSubmissionResources resources = {}) override
    {
        TestRecordingContext context;
        assert(record(context));
        barriers = context.barriers;
        indirect.insert(indirect.end(), context.indirect.begin(), context.indirect.end());
        indirectDependency |= context.indirectDependency;
        retained.emplace(submissions + 1, std::move(resources));
        return {1, QueueRole::Compute, ++submissions};
    }
    std::optional<SubmissionTicket> TrySubmit(const Recorder &record, const ComputeSubmissionResources &resources = {},
                                              const Admission &admit = {}) override
    {
        if (admit && !admit())
            return std::nullopt;
        return Submit(record, resources);
    }
    void Wait(SubmissionTicket ticket) override
    {
        assert(ticket.IsValid());
        if (ticket.serial <= completed)
            return;
        ++waits;
        CompleteThrough(ticket.serial);
    }
    bool WaitFor(SubmissionTicket ticket, uint64_t) override
    {
        return IsComplete(ticket);
    }
    bool IsComplete(SubmissionTicket ticket) override
    {
        assert(ticket.IsValid());
        if (!complete && ticket.serial > completed)
            return false;
        CompleteThrough(ticket.serial);
        return true;
    }
    void Collect() override
    {
        if (complete)
            CompleteThrough(submissions);
    }
    bool SetProfilingEnabled(bool) override
    {
        return false;
    }
    GpuTimestampFrame GetProfile() const override
    {
        return {};
    }
    uint64_t GetPendingSubmissionCount() const noexcept override
    {
        return retained.size();
    }
    uint64_t GetRetainedUploadBytes() const noexcept override
    {
        return 0;
    }
    SubmissionTicket GetCapacityPredecessor() const noexcept override
    {
        return {}; // This test queue has no bounded submission pool.
    }
    void FailPending()
    {
        CompleteThrough(submissions, false);
    }

  private:
    void CompleteThrough(uint64_t serial, bool success = true)
    {
        completed = (std::max)(completed, serial);
        while (!retained.empty() && retained.begin()->first <= completed) {
            auto owner = std::move(retained.begin()->second);
            retained.erase(retained.begin());
            if (owner.receipt)
                owner.receipt->Resolve(success);
        }
    }
};

std::shared_ptr<ComputeReadback> SubmitReadback(const std::shared_ptr<ComputeBuffer> &source, uint64_t offset,
                                                uint64_t byteSize)
{
    auto batch = PrepareComputeBatch(source->GetHost(), {}, {}, {{source, offset, byteSize}});
    auto result = batch->Readback(0);
    (void)batch->Submit();
    return result;
}

void VerifyReflectedKernelLayouts()
{
    using Cache = infernux::physics::inxphygpu::InxPhyGpuKernelCache;
    using Target = infernux::ShaderCodeTarget;
    TestDevice device;
    TestQueue queue;
    auto services = std::make_shared<ComputeHostServices>();
    services->alive = true;
    ComputeHost host(device, queue, services), alias(device, queue);
    infernux::ShaderTargetCode program;
    program.entries.resize(2);
    auto &entry = program.entries[0];
    entry.name = "main";
    entry.code.resize(20);
    entry.bindings = {{0, 71}, {0, 2}};
    program.entries[1] = entry;
    program.resources.resize(3);
    program.resources[0].set = 1;
    program.resources[0].binding.binding = 2;
    program.resources[1].binding.binding = 2;
    program.resources[2].binding.binding = 71;
    for (auto &resource : program.resources)
        resource.binding.type = BindingType::StorageBuffer;
    program.resources[2].binding.readOnlyStorage = true;

    const auto slot = [](uint32_t value) { return value; };
    const std::array<uint32_t, 2> sorted{2, 71}, reversed{71, 2};
    const auto acquire = [&](const auto &bindings) {
        return Cache::AcquireReflected(alias, Target::SpirV, program, entry, bindings, slot);
    };
    const std::vector<ComputeBufferBinding> descriptors{{2}, {71, BindingType::StorageBuffer, true}};
    std::weak_ptr<ComputeKernel> canonical, permutation;
    {
        auto prepared = Cache::Acquire(host, Target::SpirV, entry, descriptors);
        canonical = prepared;
        auto ordered = acquire(sorted);
        assert(ordered->kernel == prepared && ordered == acquire(sorted));
        assert(ordered->Matches(program, entry, sorted, slot));
        assert(!ordered->Matches(program, entry, reversed, slot));
        auto alternate = acquire(reversed);
        permutation = alternate->kernel;
        assert(alternate != ordered && alternate == acquire(reversed));
        assert((alternate->kernel->GetBufferBindings() == std::vector<uint32_t>{71, 2}));
        assert(device.live.size() == 1); // Both orders share one native binding layout.
        assert(Cache::Acquire(alias, Target::Wgsl, entry, descriptors) != prepared);
        assert(Cache::Acquire(alias, Target::SpirV, program.entries[1], descriptors) != prepared);

        program.resources[2].binding.readOnlyStorage = false;
        auto writable = acquire(sorted);
        assert(writable->kernel != prepared);
        program.resources[2].binding.type = BindingType::UniformBuffer;
        auto uniform = acquire(sorted);
        assert(uniform->kernel != writable->kernel && uniform->kernel != prepared);
        const auto rejects = [&](const auto &bindings) {
            try {
                (void)acquire(bindings);
            } catch (const std::logic_error &) {
                return true;
            }
            return false;
        };
        assert(rejects(std::array<uint32_t, 1>{2}));
        assert(rejects(std::array<uint32_t, 2>{2, 5}));
        entry.bindings[1][0] = 1;
        assert(rejects(sorted));
        entry.bindings[1][0] = 0;
        program.resources.pop_back();
        assert(rejects(sorted));
    }
    services->alive = false;
    // A hit on a live alias still retires the old service and all of its views.
    (void)Cache::Acquire(alias, Target::Wgsl, entry, descriptors);
    assert(canonical.expired() && permutation.expired());
    Cache::Clear(alias);
    assert(device.live.empty());
}

void VerifyCompletionFailure()
{
    TestDevice device;
    TestQueue queue;
    auto services = std::make_shared<ComputeHostServices>();
    services->alive = true;
    ComputeHost host(device, queue, services);
    auto buffer = std::make_shared<ComputeBuffer>(host, ComputeBufferDesc{4});
    const auto submit = [&] {
        auto batch = PrepareComputeBatch(host, {{buffer, 0, {0, 0, 0, 0}}}, {}, {{buffer, 0, 4}});
        assert(!batch->Readback(0)->IsComplete());
        (void)batch->Submit();
        return std::pair(batch->GetCompletion(), batch->Readback(0));
    };

    auto [succeeded, successfulReadback] = submit();
    succeeded.Wait();
    queue.complete = false;
    auto [failed, failedReadback] = submit();
    assert(!failed.IsComplete() && !failed.HasRetired());
    assert(!failedReadback->IsComplete());
    queue.FailPending();

    const auto verifyFailure = [](auto &&observe) {
        try {
            observe();
            assert(false);
        } catch (const std::runtime_error &error) {
            assert(std::string_view(error.what()) == "Compute submission failed");
        }
    };
    assert(failed.HasRetired() && !failed.GetDeviceElapsedNanoseconds());
    verifyFailure([&] { (void)failed.IsComplete(); });
    verifyFailure([&] { (void)failedReadback->IsComplete(); });
    std::array<uint8_t, 4> destination{1, 2, 3, 4};
    const auto unmodified = destination;
    verifyFailure([&] { failedReadback->ReadInto(destination.data(), destination.size()); });
    assert(queue.GetStatistics().hostMapCount == 0 && destination == unmodified);
    services->alive = false;
    verifyFailure([&] { failed.Wait(); });
    verifyFailure([&] { failedReadback->Wait(); });
    assert(succeeded.HasRetired() && succeeded.IsComplete());
    assert(successfulReadback->IsComplete());
    succeeded.Wait();
}

bool VerifyDispatchLimits()
{
    struct Scenario
    {
        std::array<uint32_t, 3> groups;
        bool valid;
    };
    const std::array<Scenario, 11> scenarios{{
        {{1, 1, 1}, true},
        {{4, 3, 2}, true},
        {{0, 1, 1}, false},
        {{1, 0, 1}, false},
        {{1, 1, 0}, false},
        {{5, 1, 1}, false},
        {{1, 4, 1}, false},
        {{1, 1, 3}, false},
        {{UINT32_MAX, 1, 1}, false},
        {{1, UINT32_MAX, 1}, false},
        {{1, 1, UINT32_MAX}, false},
    }};
    unsigned passed = 0, failed = 0;
    for (int path = 0; path < 3; ++path) {
        for (const auto &scenario : scenarios) {
            TestDevice device;
            TestQueue queue;
            ComputeHost host(device, queue);
            bool rejected = false;
            {
                const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
                auto buffer = std::make_shared<ComputeBuffer>(host, ComputeBufferDesc{4});
                auto kernel = std::make_shared<ComputeKernel>(host, spirv, 5, 1, 0);
                try {
                    if (path == 0) {
                        kernel->Dispatch({buffer}, nullptr, 0, scenario.groups[0], scenario.groups[1],
                                         scenario.groups[2]);
                    } else {
                        ComputeDispatchDesc invalid;
                        invalid.kernel = kernel;
                        invalid.buffers = {buffer};
                        invalid.bufferAccesses = {ComputeBufferAccess::ReadWrite};
                        invalid.groupCountX = scenario.groups[0];
                        invalid.groupCountY = scenario.groups[1];
                        invalid.groupCountZ = scenario.groups[2];
                        if (path == 1) {
                            SubmitComputeBatch(host, {invalid});
                        } else {
                            auto valid = invalid;
                            valid.groupCountX = valid.groupCountY = valid.groupCountZ = 1;
                            SubmitComputeBatch(host, {{buffer, 0, {0, 0, 0, 0}}}, {valid, invalid});
                        }
                    }
                } catch (const std::invalid_argument &) {
                    rejected = true;
                }
            }
            queue.Collect();
            const bool correct =
                rejected == !scenario.valid && queue.submissions == (scenario.valid ? 1u : 0u) && device.live.empty();
            if (correct)
                ++passed;
            else {
                ++failed;
                std::cerr << "dispatch limits failed path=" << path << " groups=" << scenario.groups[0] << ','
                          << scenario.groups[1] << ',' << scenario.groups[2] << " submissions=" << queue.submissions
                          << '\n';
            }
        }
    }
    std::cout << "Compute dispatch limits: passed=" << passed << " failed=" << failed << '\n';
    return failed == 0;
}

void VerifyDispatchDependencies()
{
    TestDevice device;
    TestQueue queue;
    ComputeHost host(device, queue);
    const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
    auto arguments = std::make_shared<ComputeBuffer>(
        host, ComputeBufferDesc{4, ComputeScalarType::UInt32, 1, BufferUsageFlags::Indirect});
    auto output = std::make_shared<ComputeBuffer>(host, ComputeBufferDesc{4, ComputeScalarType::UInt32});
    ComputeDispatchDesc write;
    write.kernel = std::make_shared<ComputeKernel>(host, spirv, 5, 1, 0);
    write.buffers = {output};
    write.bufferAccesses = {ComputeBufferAccess::Write};
    write.proof = ComputeDispatchProof{{}, {{0, 0, 16}}};
    auto produce = write;
    produce.buffers = {arguments};
    auto consume = write;
    consume.indirectArguments = ComputeIndirectArguments{arguments, 4};
    ComputeDispatchDesc read;
    read.kernel = std::make_shared<ComputeKernel>(host, spirv, 5, 2, 0);
    read.buffers = {output, output};
    read.bufferAccesses = {ComputeBufferAccess::Read, ComputeBufferAccess::Read};
    // A compute barrier releases shader accesses but not a pending indirect read.
    // The next indirect dispatch only needs to synchronize its output write.
    (void)SubmitComputeBatch(host, {}, {produce, write, read, read, consume, consume});
    assert(queue.barriers == "--C-IC");

    // Reading one allocation twice must not introduce an intra-dispatch hazard.
    // Crossing a recorded block invalidates the previous access group.
    auto block = PrepareComputeDispatchBlock(host, {write, read});
    (void)PrepareComputeBatch(host, {}, {read, read, read, write}, {}, {}, {{block, 1, 1}})->Submit();
    assert(queue.barriers == "-CCC-C");

    // Entering an indirect block must not release arguments written at its end.
    // A plain read between the block and the consumer only synchronizes shaders.
    auto indirect = PrepareComputeDispatchBlock(host, {consume, produce});
    (void)PrepareComputeBatch(host, {}, {write, read, consume}, {}, {}, {{indirect, 1, 1}})->Submit();
    assert(queue.barriers == "-ICCI");
}

void VerifyIndirectLifetime()
{
    TestDevice device;
    TestQueue queue;
    queue.complete = false;
    ComputeHost host(device, queue);
    {
        const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
        auto kernel = std::make_shared<ComputeKernel>(host, spirv, 5, 1, 0);
        auto output = std::make_shared<ComputeBuffer>(host, ComputeBufferDesc{4, ComputeScalarType::UInt32});
        auto arguments = std::make_shared<ComputeBuffer>(
            host, ComputeBufferDesc{4, ComputeScalarType::UInt32, 1, BufferUsageFlags::Indirect});
        ComputeDispatchDesc consumer;
        consumer.kernel = kernel;
        consumer.buffers = {output};
        consumer.bufferAccesses = {ComputeBufferAccess::Write};
        consumer.proof = ComputeDispatchProof{{}, {{0, 0, 16}}};
        consumer.indirectArguments = ComputeIndirectArguments{arguments, 4};
        const auto rejects = [](auto &&operation) {
            bool rejected = false;
            try {
                operation();
            } catch (const std::invalid_argument &) {
                rejected = true;
            } catch (const std::out_of_range &) {
                rejected = true;
            }
            assert(rejected);
        };
        for (const uint64_t offset : {uint64_t{2}, uint64_t{8}}) {
            auto invalid = consumer;
            invalid.indirectArguments->offset = offset;
            rejects([&] { (void)PrepareComputeBatch(host, {}, {invalid}); });
        }
        auto invalid = consumer;
        invalid.indirectArguments->buffer = output; // No Indirect allocation usage.
        rejects([&] { (void)PrepareComputeBatch(host, {}, {invalid}); });
        invalid = consumer;
        invalid.buffers = {arguments}; // One WebGPU usage scope cannot write its command buffer.
        rejects([&] { (void)PrepareComputeBatch(host, {}, {invalid}); });
        rejects([&] { (void)PrepareComputeBatch(host, {}, {consumer})->Submit(); });
        assert(queue.submissions == 0);

        ComputeDispatchDesc producer;
        producer.kernel = kernel;
        producer.buffers = {arguments};
        producer.bufferAccesses = {ComputeBufferAccess::Write};
        producer.proof = ComputeDispatchProof{{}, {{0, 4, 12}}};
        // A potentially empty consumer cannot initialize a fresh fixed output.
        rejects([&] { (void)PrepareComputeBatch(host, {}, {producer, consumer})->Submit(); });
        assert(queue.submissions == 0 && !output->HasInitializedRange(0, 16));

        (void)SubmitComputeBatch(host, {{output, 0, std::vector<uint8_t>(16)}}, {});
        const auto oldOutput = output->Freeze();
        auto work = PrepareComputeBatch(host, {}, {producer, consumer});
        auto preservation = work->PreparePreservation(64, false);
        // Even a declared full write needs preservation: its device count may be zero.
        assert(preservation.ready && preservation.copy);
        auto whole = preservation.copy;
        preservation = work->PreparePreservation(7, false);
        assert(preservation.copy != whole && preservation.copy->GetTransferBytes() == 4);
        assert(whole->GetTransferBytes() == 0);
        assert(work->PreparePreservation(64, false).copy == preservation.copy);
        (void)preservation.copy->Submit();
        preservation = work->PreparePreservation(64, false);
        assert(preservation.copy && preservation.copy->GetTransferBytes() == 12);
        (void)preservation.copy->Submit();
        preservation = work->PreparePreservation(64, false);
        assert(preservation.ready && !preservation.copy);
        assert(work->TrySubmit());
        assert(output->GetBuffer() != oldOutput->GetBuffer());
        assert(queue.indirect.size() == 1 && queue.indirect.back().first == arguments->GetBuffer());
        assert(queue.indirect.back().second == 4 && queue.indirectDependency);

        const auto oldArguments = arguments->Freeze();
        work = PrepareComputeBatch(host, {}, {producer, consumer});
        (void)work->Submit();
        assert(arguments->GetBuffer() != oldArguments->GetBuffer());
        assert(queue.indirect.size() == 2 && queue.indirect.back().first == arguments->GetBuffer());
        assert(HasBufferUsage(arguments->GetAllocation()->GetStorageDesc().usage, BufferUsageFlags::Indirect));
        assert(queue.waits == 0);
    }
    // Accepted command reads retain their allocations after all wrappers vanish.
    assert(!device.live.empty() && queue.waits == 0);
    queue.complete = true;
    queue.Collect();
    assert(device.live.empty() && queue.waits == 0);
}
} // namespace

int main()
{
    VerifyReflectedKernelLayouts();
    VerifyCompletionFailure();
    if (!VerifyDispatchLimits())
        return 1;
    VerifyDispatchDependencies();
    VerifyIndirectLifetime();
    {
        using infernux::physics::inxphygpu::InxPhyGpuKernelCache;
        TestDevice device;
        TestQueue firstQueue, secondQueue;
        ComputeHost first(device, firstQueue), second(device, secondQueue), alias(device, firstQueue);
        infernux::ShaderEntryPointCode entry;
        entry.name = "main";
        entry.code.resize(20);
        auto a = InxPhyGpuKernelCache::Acquire(first, infernux::ShaderCodeTarget::SpirV, entry, {});
        auto b = InxPhyGpuKernelCache::Acquire(second, infernux::ShaderCodeTarget::SpirV, entry, {});
        assert(a == InxPhyGpuKernelCache::Acquire(alias, infernux::ShaderCodeTarget::SpirV, entry, {}));
        std::weak_ptr<ComputeKernel> firstLifetime = a, secondLifetime = b;
        a.reset();
        b.reset();
        InxPhyGpuKernelCache::Clear(alias);
        assert(firstLifetime.expired() && !secondLifetime.expired());
        InxPhyGpuKernelCache::Clear(second);
        assert(secondLifetime.expired() && device.live.empty());
    }
    {
        TestDevice device;
        TestQueue queue;
        ComputeHost host(device, queue);
        const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
        const ShaderModuleDesc code{ShaderSourceLanguage::SpirV, spirv, sizeof(spirv)};
        auto kernel = std::make_shared<ComputeKernel>(host, code, "main",
            std::vector<ComputeBufferBinding>{{2}, {7}}, 0, ComputeKernel::PipelineCreation::FirstDispatch);
        auto reversed = std::make_shared<ComputeKernel>(kernel, std::vector<ComputeBufferBinding>{{7}, {2}});
        assert((reversed->GetBufferBindings() == std::vector<uint32_t>{7, 2}));
        auto batch = PreparedComputeBatch::CreatePipelinePreparation(host, {kernel, reversed});
        assert(!batch->IsPipelinePreparationBlocked()); // Scheduling is still useful owner work.
        device.pipelinesReady = false;
        assert(!batch->PreparePipelines());
        assert(device.scheduledPipelines == 1 && queue.submissions == 0);
        for (int poll = 0; poll < 100; ++poll)
            assert(batch->IsPipelinePreparationBlocked());
        assert(device.scheduledPipelines == 1); // Observing readiness never submits or republishes work.
        device.pipelinesReady = true;
        assert(!batch->IsPipelinePreparationBlocked()); // Completion wakes an owner publication visit.
        assert(batch->PreparePipelines());
        assert(!batch->RequiresPreparation() && !batch->IsPipelinePreparationBlocked());
        assert(queue.submissions == 0);
        assert(!batch->HasWork() && batch->GetRetainedPayloadBytes() == 0);
        assert(device.bufferCreations == 0);
        assert(batch->Cancel());
    }
    {
        TestDevice device;
        TestQueue queue;
        ComputeHost host(device, queue);
        const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
        const ShaderModuleDesc code{ShaderSourceLanguage::SpirV, spirv, sizeof(spirv)};
        std::vector<std::shared_ptr<ComputeKernel>> kernels;
        for (int i = 0; i < 9; ++i)
            kernels.push_back(std::make_shared<ComputeKernel>(host, code, "main",
                std::vector<ComputeBufferBinding>{{2}}, 0, ComputeKernel::PipelineCreation::FirstDispatch));
        auto warmup = PreparedComputeBatch::CreatePipelinePreparation(host, kernels);
        device.pipelinesReady = false;
        for (int poll = 0; poll < 100; ++poll)
            assert(!warmup->PreparePipelineWindow(2));
        assert(device.scheduledPipelines == 2);
        // A foreground scene can request a later kernel without waiting for warmup.
        assert(!kernels.back()->TryPreparePipeline());
        assert(device.scheduledPipelines == 3);
        device.pipelinesReady = true;
        assert(!warmup->PreparePipelineWindow(2));
        assert(device.scheduledPipelines == 5);
        assert(!warmup->PreparePipelineWindow(2));
        assert(device.scheduledPipelines == 7);
        assert(!warmup->PreparePipelineWindow(2));
        assert(warmup->PreparePipelineWindow(2));
        assert(device.scheduledPipelines == 9 && queue.submissions == 0);
        assert(!warmup->RequiresPreparation());
    }
    TestDevice device;
    TestQueue originalQueue, replacementQueue;
    std::optional<ComputeHost> wrapper;
    wrapper.emplace(device, originalQueue);
    auto buffer = std::make_shared<ComputeBuffer>(*wrapper, ComputeBufferDesc{4});
    const uint32_t spirv[] = {0x07230203u, 0, 0, 0, 0};
    auto kernel = std::make_shared<ComputeKernel>(*wrapper, spirv, 5, 1, 0);
    auto readback = SubmitReadback(buffer, 0, 4);

    // Replace the complete host object at the same address. This deterministically
    // catches borrowing the wrapper instead of its services, without a UAF in the test.
    wrapper.emplace(device, replacementQueue);
    assert(&buffer->GetHost().queue == &originalQueue);
    assert(&kernel->GetHost().queue == &originalQueue);
    readback->Wait();
    assert(originalQueue.waits == 1 && replacementQueue.waits == 0);

    // Different wrappers for the same device/queue are the same compute host.
    ComputeHost otherWrapper(device, originalQueue);
    auto otherPrepared = PrepareComputeBatch(otherWrapper, {}, {}, {{buffer, 0, 4}});
    auto otherReadback = otherPrepared->Readback(0);
    (void)otherPrepared->Submit();
    otherPrepared.reset();
    auto bytes = ReadComputeBatch(otherWrapper, {{buffer, 0, 4}});
    assert(bytes.size() == 1 && bytes.front().size() == 4);
    ComputeDispatchDesc dispatch;
    dispatch.kernel = kernel;
    dispatch.buffers = {buffer};
    dispatch.bufferAccesses = {ComputeBufferAccess::ReadWrite};
    assert(SubmitComputeBatch(otherWrapper, {{buffer, 0, {0, 0, 0, 0}}}, {dispatch}).IsValid());

    // The real queue boundary still rejects a buffer from a different host.
    bool rejected = false;
    try {
        ReadComputeBatch(*wrapper, {{buffer, 0, 4}});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);

    wrapper.reset();
    readback.reset();
    otherReadback.reset();
    kernel->Wait();
    dispatch = {};
    kernel.reset();
    buffer.reset();
    assert(device.live.empty());
    assert(originalQueue.waits > 1 && replacementQueue.waits == 0);

    // Abandoning a pending readback must neither wait nor release either GPU
    // allocation. The existing queue owns both until its completion boundary.
    TestQueue pendingQueue;
    pendingQueue.complete = false;
    ComputeHost pendingHost(device, pendingQueue);
    auto pendingSource = std::make_shared<ComputeBuffer>(pendingHost, ComputeBufferDesc{4});
    auto pendingRead = SubmitReadback(pendingSource, 0, 4);
    std::weak_ptr<ComputeBufferAllocation> sourceLifetime = pendingSource->GetAllocation();
    pendingSource.reset();
    pendingRead.reset();
    assert(pendingQueue.waits == 0);
    assert(!sourceLifetime.expired() && device.live.size() == 2);
    pendingQueue.Collect();
    assert(!sourceLifetime.expired() && device.live.size() == 2);
    pendingQueue.complete = true;
    pendingQueue.Collect();
    assert(sourceLifetime.expired() && device.live.empty());
    assert(pendingQueue.waits == 0);

    TestQueue reuseQueue;
    ComputeHost reuseHost(device, reuseQueue);
    auto reuseSource = std::make_shared<ComputeBuffer>(reuseHost, ComputeBufferDesc{4});
    auto first = SubmitReadback(reuseSource, 0, 16);
    first->Wait();
    first.reset();
    assert(device.live.size() == 1 && reuseQueue.GetStatistics().stagingAllocationCount == 1);
    auto smaller = SubmitReadback(reuseSource, 4, 8);
    smaller->Wait();
    assert(device.live.size() == 2 && reuseQueue.GetStatistics().stagingAllocationCount == 2);
    const auto waits = reuseQueue.waits;
    // Completion alone is insufficient: the caller still owns this snapshot.
    auto concurrent = SubmitReadback(reuseSource, 0, 16);
    assert(device.live.size() == 3 && reuseQueue.GetStatistics().stagingAllocationCount == 3);
    assert(reuseQueue.waits == waits);
    concurrent->Wait();
    smaller.reset();
    concurrent.reset();
    assert(device.live.size() == 1); // Only the source remains after both snapshots are released.
    reuseSource.reset();
    assert(device.live.empty());
}
