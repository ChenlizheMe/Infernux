// CPU regression of production graph declarations and emitted buffer barriers.
// No Vulkan instance, VkDevice, allocation, or GPU submission.
#include <function/renderer/particle/ParticleRenderGraph.h>
#include <function/renderer/particle/shader_sources/BuiltinParticleSources.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/renderer/vk/RenderGraph.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef NDEBUG
#error Test assertions must remain enabled
#endif
using namespace infernux;
using json = nlohmann::json;

// Explicit-instantiation access is restricted to this test TU. Production files
// and class definitions remain unchanged. It connects a CPU handle registry and
// intercepts the final Vulkan barrier call; all declarations/barrier decisions
// are made by the linked production methods, not a reimplementation.
template<class Tag, typename Tag::type Member> struct AuditAccess {
    friend typename Tag::type audit_member(Tag) { return Member; }
};
#define AUDIT_MEMBER(tag, member, ...) \
    struct tag { using type = __VA_ARGS__; friend type audit_member(tag); }; \
    template struct AuditAccess<tag, &vk::RenderGraph::member>
AUDIT_MEMBER(ContextTag, m_context, vk::VkDeviceContext* vk::RenderGraph::*);
AUDIT_MEMBER(IdentityTag, m_deviceId, rhi::DeviceId vk::RenderGraph::*);
AUDIT_MEMBER(DeviceTag, m_rhiDevice, vk::VulkanRhiDevice* vk::RenderGraph::*);
AUDIT_MEMBER(PassesTag, m_passes, std::vector<vk::RenderPassData> vk::RenderGraph::*);
AUDIT_MEMBER(BarrierTag, m_cmdPipelineBarrier2, PFN_vkCmdPipelineBarrier2 vk::RenderGraph::*);
AUDIT_MEMBER(InsertTag, InsertBarriers, void (vk::RenderGraph::*)(VkCommandBuffer, uint32_t));
AUDIT_MEMBER(PrepareTag, PrepareExecutionResourceStates, void (vk::RenderGraph::*)());
#undef AUDIT_MEMBER

template<class T> T Sentinel(uintptr_t n) {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(n);
    else return static_cast<T>(n);
}

// Same recording-device boundary as ParticleGpuRuntimeTests, with buffers
// additionally registered in the real VulkanRhiDevice CPU handle registry.
struct RecordingDevice final : rhi::Device {
    rhi::ShaderSourceLanguage GetShaderSourceLanguage() const noexcept override {
        return rhi::ShaderSourceLanguage::SpirV;
    }
    rhi::DeviceCaps capabilities;
    vk::VulkanRhiDevice registry;
    uint32_t next = 1, buffersCreated = 0, buffersReleased = 0;
    uint32_t objectsCreated = 0, objectsReleased = 0;
    RecordingDevice() {
        capabilities.limits.minStorageBufferOffsetAlignment = 256;
        capabilities.portable.maxStorageBufferBinding = 1u << 30;
    }
    const rhi::DeviceCaps& GetCapabilities() const noexcept override { return capabilities; }
    rhi::BufferHandle CreateBuffer(const rhi::BufferDesc& d) override {
        ++buffersCreated;
        return registry.RegisterBuffer(Sentinel<VkBuffer>(0x1000 + next++), d.byteSize);
    }
#define MAKE_OBJECT(handle, desc, name) \
    rhi::handle name(const rhi::desc&) override { ++objectsCreated; return {next++, 1}; }
    MAKE_OBJECT(TextureHandle, TextureDesc, CreateTexture)
    MAKE_OBJECT(TextureViewHandle, TextureViewDesc, CreateTextureView)
    MAKE_OBJECT(SamplerHandle, SamplerDesc, CreateSampler)
    MAKE_OBJECT(ShaderModuleHandle, ShaderModuleDesc, CreateShaderModule)
    MAKE_OBJECT(BindingLayoutHandle, BindingLayoutDesc, CreateBindingLayout)
    MAKE_OBJECT(BindGroupHandle, BindGroupDesc, CreateBindGroup)
    MAKE_OBJECT(GraphicsPipelineHandle, GraphicsPipelineDesc, CreateGraphicsPipeline)
    MAKE_OBJECT(ComputePipelineHandle, ComputePipelineDesc, CreateComputePipeline)
#undef MAKE_OBJECT
    bool WriteBuffer(rhi::BufferHandle h, uint64_t, const void* p, uint64_t n) override {
        return h.IsValid() && p && n;
    }
    void Release(rhi::BufferHandle h) noexcept override {
        if (h.IsValid()) { ++buffersReleased; registry.Release(h); }
    }
#define RELEASE_OBJECT(handle) \
    void Release(rhi::handle h) noexcept override { objectsReleased += h.IsValid(); }
    RELEASE_OBJECT(TextureHandle)
    RELEASE_OBJECT(TextureViewHandle)
    RELEASE_OBJECT(SamplerHandle)
    RELEASE_OBJECT(ShaderModuleHandle)
    RELEASE_OBJECT(BindingLayoutHandle)
    RELEASE_OBJECT(BindGroupHandle)
    RELEASE_OBJECT(GraphicsPipelineHandle)
    RELEASE_OBJECT(ComputePipelineHandle)
#undef RELEASE_OBJECT
};

static std::vector<VkBufferMemoryBarrier2> captured;
static std::vector<VkImageMemoryBarrier2> capturedImages;
static uint32_t globalMemoryBarriers = 0;
static VKAPI_ATTR void VKAPI_CALL CaptureBarriers(VkCommandBuffer, const VkDependencyInfo* info) {
    globalMemoryBarriers += info->memoryBarrierCount;
    if (info->bufferMemoryBarrierCount)
        captured.insert(captured.end(), info->pBufferMemoryBarriers,
                        info->pBufferMemoryBarriers + info->bufferMemoryBarrierCount);
    if (info->imageMemoryBarrierCount)
        capturedImages.insert(capturedImages.end(), info->pImageMemoryBarriers,
                              info->pImageMemoryBarriers + info->imageMemoryBarrierCount);
}
static bool HasVisibility(VkBuffer buffer) {
    return std::any_of(captured.begin(), captured.end(), [&](const auto& b) {
        return b.buffer == buffer && (b.srcAccessMask & VK_ACCESS_2_SHADER_WRITE_BIT) &&
               (b.dstAccessMask & VK_ACCESS_2_SHADER_READ_BIT);
    });
}
static vk::RenderPassData& FindPass(vk::RenderGraph& graph, const std::string& suffix) {
    auto& passes = graph.*audit_member(PassesTag{});
    auto it = std::find_if(passes.begin(), passes.end(), [&](const auto& p) {
        return p.name.size() >= suffix.size() &&
               p.name.compare(p.name.size() - suffix.size(), suffix.size(), suffix) == 0;
    });
    if (it == passes.end()) throw std::runtime_error("missing production pass " + suffix);
    return *it;
}
static bool Declares(vk::RenderGraph& graph, const std::vector<vk::ResourceAccess>& list,
                     VkBuffer buffer, rhi::Access access) {
    return std::any_of(list.begin(), list.end(), [&](const auto& a) {
        return graph.ResolveBuffer(a.handle) == buffer && rhi::HasAny(a.access, access);
    });
}

int main() {
    json result = {{"boundary", "CPU production ParticleRenderGraph::Attach and RenderGraph barrier methods; no GPU execution"},
                   {"cases", json::array()}, {"gpu_submissions", 0}};
    int failures = 0;
    auto record = [&](std::string name, bool ok, json detail = json::object()) {
        detail["case"] = name; detail["passed"] = ok;
        result["cases"].push_back(std::move(detail)); failures += !ok;
    };
    try {
        RecordingDevice device;
        // A non-initialized context satisfies the compiler's ownership boundary.
        // All resources are imported CPU-registry buffers: no Vulkan instance,
        // VkDevice, allocation or submission is created by full Compile().
        vk::VkDeviceContext context;
        {
            particle::ParticleGpuRuntime runtime;
            particle::ParticleGpuBounds bounds;
            particle::ParticleGpuGraphSpawnDomain spawn;
            particle::ParticleRenderGraph scheduler;
            vk::RenderGraph graph;
            graph.*audit_member(ContextTag{}) = &context;
            graph.*audit_member(IdentityTag{}) = 1;
            graph.*audit_member(DeviceTag{}) = &device.registry;
            graph.*audit_member(BarrierTag{}) = &CaptureBarriers;
            std::array<vk::NativeQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)> topology;
            topology.fill({0, 0}); // All stages intentionally run on one queue/family.
            graph.SetQueueTopology(topology);
            const auto compile = [](std::string_view source) {
                return std::make_shared<const ShaderTargetCode>(CompileSlangNativeModule(
                    {"particle_contact", "<test/particle_contact>", std::string(source)}, ShaderCodeTarget::SpirV));
            };
            particle::GpuEmitterDesc desc;
            desc.capacity = 32; desc.stateStride = 32; desc.collisionEnabled = true;
            desc.collisionSceneHeader = {0xffd0u, 1}; desc.collisionSceneColliders = {0xffd1u, 1};
            desc.collisionSceneGridOffsets = {0xffd2u, 1}; desc.collisionSceneGridColliderIndices = {0xffd3u, 1};
            desc.collisionSceneMeshVertices = {0xffd4u, 1}; desc.collisionSceneMeshIndices = {0xffd5u, 1};
            desc.collisionSceneMeshBvhNodes = {0xffd6u, 1};
            particle::ParticleSimulationTargets targets;
            targets.fill(*compile(R"slang([shader("compute")] [numthreads(256, 1, 1)] void main() {})slang"));
            desc.shaderTargets = &targets;
            if (!runtime.Create(device, desc)) throw std::runtime_error("runtime Create");
            particle::GpuParticleBoundsDesc bd;
            bd.capacity = desc.capacity; bd.visibility = runtime.VisibilityBuffer();
            bd.sourceIndices = runtime.RenderIndexBuffer(); bd.sourceIndirectArguments = runtime.IndirectBuffer();
            bd.simulationControl = runtime.SimulationControlBuffer();
            bd.program = {compile(particle::GpuParticleBoundsShaderSources::Prepare()),
                          compile(particle::GpuParticleBoundsShaderSources::Reset()),
                          compile(particle::GpuParticleBoundsShaderSources::Reduce())};
            const particle::GpuParticleSpawnProgram spawnProgram{
                compile(particle::GpuParticleSpawnShaderSources::Advance()),
                compile(particle::GpuParticleSpawnShaderSources::Prepare())};
            particle::ParticleGpuGraphSpawnDomain::GraphResources spawnResources;
            if (!bounds.Create(device, bd) || !spawn.Create(device, 1, 1, spawnProgram, {}) ||
                !spawn.RegisterEmitter(0, runtime) || !spawn.Attach(graph, "ContactSpawn", spawnResources) ||
                !scheduler.Attach(graph, runtime, bounds, spawn, spawnResources, 0, "ContactParticle"))
                throw std::runtime_error("production graph Attach");
            auto& solve = FindPass(graph, "ContactSolve");
            auto& dispatch = FindPass(graph, "ContactDispatch");
            const auto resources = runtime.ContactResources();
            VkBuffer records = device.registry.Resolve(resources.contactRecords);
            VkBuffer states = device.registry.Resolve(resources.particleStates);
            VkBuffer particleStates = device.registry.Resolve(runtime.StateBuffer());
            VkBuffer transforms = device.registry.Resolve(runtime.TransformBuffer());
            VkBuffer work = device.registry.Resolve(resources.workItems);
            record("solve_declares_record_write", Declares(graph, solve.writes, records, rhi::Access::ShaderWrite));
            record("solve_declares_particle_state_write", Declares(graph, solve.writes, states, rhi::Access::ShaderWrite));
            record("dispatch_declares_particle_state_read", Declares(graph, dispatch.reads, states, rhi::Access::ShaderRead));
            record("solve_reads_particle_generation", Declares(graph, solve.reads, particleStates, rhi::Access::ShaderRead));
            record("dispatch_reads_transforms", Declares(graph, dispatch.reads, transforms, rhi::Access::UniformRead));
            if (!graph.Compile())
                throw std::runtime_error("production graph failed to compile");
            const auto order = graph.GetExecutionPassNames();
            result["production_execution_order"] = order;
            (graph.*audit_member(PrepareTag{}))();
            bool sawSolve = false, sawDispatch = false;
            for (const auto& name : order) {
                auto& pass = FindPass(graph, name);
                captured.clear();
                (graph.*audit_member(InsertTag{}))(VK_NULL_HANDLE, pass.id);
                if (pass.name == solve.name) {
                    sawSolve = true;
                    record("update_to_solve_particle_generation_visibility", HasVisibility(particleStates));
                }
                if (pass.name == dispatch.name) {
                    if (!sawSolve) throw std::runtime_error("contact dispatch before solve");
                    sawDispatch = true;
                    record("solve_to_dispatch_record_visibility", HasVisibility(records));
                    record("solve_to_dispatch_particle_state_visibility", HasVisibility(states));
                    record("solve_to_dispatch_work_item_visibility_control", HasVisibility(work));
                    result["dispatch_barrier_count"] = captured.size();
                    break;
                }
            }
            if (!sawDispatch) throw std::runtime_error("contact stage was culled");
            result["production_debug_graph"] = graph.GetDebugString();
            // Normal control uses public PassBuilder declarations. It differs
            // only in accurately declaring the two actual writes and reads.
            vk::RenderGraph corrected;
            corrected.*audit_member(ContextTag{}) = &context;
            corrected.*audit_member(IdentityTag{}) = 1;
            corrected.*audit_member(DeviceTag{}) = &device.registry;
            corrected.*audit_member(BarrierTag{}) = &CaptureBarriers;
            corrected.SetQueueTopology(topology);
            vk::ResourceHandle controlRecords, controlStates;
            auto writer = corrected.AddComputePass("CorrectSolve", [&](vk::PassBuilder& b) {
                controlRecords = b.ReadWrite(b.ImportBuffer("Records", records, 96), rhi::PipelineStage::ComputeShader);
                controlStates = b.ReadWrite(b.ImportBuffer("States", states, 16), rhi::PipelineStage::ComputeShader);
                return [](vk::RenderContext&) {};
            });
            auto reader = corrected.AddComputePass("CorrectDispatch", [&](vk::PassBuilder& b) {
                b.ReadStorageBuffer(controlRecords); b.ReadStorageBuffer(controlStates);
                b.SetSideEffect(); // Keep this read-only observation in the compiled graph.
                return [](vk::RenderContext&) {};
            });
            if (!corrected.Compile())
                throw std::runtime_error("control graph failed to compile");
            (corrected.*audit_member(PrepareTag{}))();
            (corrected.*audit_member(InsertTag{}))(VK_NULL_HANDLE, writer.id);
            captured.clear();
            (corrected.*audit_member(InsertTag{}))(VK_NULL_HANDLE, reader.id);
            record("correct_declarations_record_visibility_control", HasVisibility(records));
            record("correct_declarations_particle_state_visibility_control", HasVisibility(states));

            // Two unrelated resource dependencies in one pass must keep their
            // own Sync2 stage scopes instead of a pass-wide cross product.
            vk::RenderGraph scoped;
            scoped.*audit_member(ContextTag{}) = &context;
            scoped.*audit_member(IdentityTag{}) = 1;
            scoped.*audit_member(DeviceTag{}) = &device.registry;
            scoped.*audit_member(BarrierTag{}) = &CaptureBarriers;
            scoped.SetQueueTopology(topology);
            vk::ResourceHandle vertexInput, fragmentInput, imageInput;
            const VkImage importedImage = Sentinel<VkImage>(0x4000);
            const auto consumer = scoped.AddComputePass("ScopedReads", [&](vk::PassBuilder& b) {
                b.SetQueueRole(rhi::QueueRole::Graphics);
                vertexInput = b.ImportBuffer("VertexInput", records, 96);
                fragmentInput = b.ImportBuffer("FragmentInput", states, 16);
                b.ReadStorageBuffer(vertexInput, rhi::PipelineStage::VertexShader);
                b.ReadStorageBuffer(fragmentInput, rhi::PipelineStage::FragmentShader);
                imageInput = scoped.ImportTexture("RemoteImage", importedImage, Sentinel<VkImageView>(0x4001),
                                                  VK_FORMAT_R8G8B8A8_UNORM, 1, 1);
                b.Read(imageInput);
                b.SetSideEffect();
                return [](vk::RenderContext&) {};
            });
            scoped.SetResourceInitialState(vertexInput, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                                           rhi::PipelineStage::ComputeShader);
            scoped.SetResourceInitialState(fragmentInput, rhi::TextureLayout::Undefined, rhi::Access::TransferWrite,
                                           rhi::PipelineStage::Transfer);
            if (!scoped.Compile())
                throw std::runtime_error("resource-scoped barrier graph failed to compile");
            captured.clear();
            (scoped.*audit_member(InsertTag{}))(VK_NULL_HANDLE, consumer.id);
            const auto hasScope = [&](VkBuffer buffer, VkPipelineStageFlags2 source, VkPipelineStageFlags2 destination) {
                return std::any_of(captured.begin(), captured.end(), [&](const auto& barrier) {
                    return barrier.buffer == buffer && barrier.srcStageMask == source &&
                           barrier.dstStageMask == destination;
                });
            };
            record("resource_scopes_keep_compute_to_vertex", hasScope(records, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                                      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT));
            record("resource_scopes_keep_transfer_to_fragment", hasScope(states, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                                                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
            record("previous_execution_same_native_lane_uses_resource_barriers",
                   scoped.GetPreviousExecutionWaitStages(0) == rhi::PipelineStage::None);

            auto splitTopology = topology;
            splitTopology[static_cast<size_t>(rhi::QueueRole::Compute)] = {0, 1};
            splitTopology[static_cast<size_t>(rhi::QueueRole::Transfer)] = {2, 2};
            scoped.SetQueueTopology(splitTopology);
            scoped.SetResourceInitialState(vertexInput, rhi::TextureLayout::Undefined, rhi::Access::ShaderWrite,
                                           rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            scoped.SetResourceInitialState(fragmentInput, rhi::TextureLayout::Undefined, rhi::Access::ShaderRead,
                                           rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            record("previous_execution_waits_at_actual_cross_lane_consumers",
                   scoped.GetPreviousExecutionWaitStages(0) ==
                       (rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader));
            scoped.SetResourceInitialState(vertexInput, rhi::TextureLayout::Undefined, rhi::Access::ShaderRead,
                                           rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            record("previous_execution_final_read_state_keeps_earlier_remote_producer_dependency",
                   scoped.GetPreviousExecutionWaitStages(0) ==
                       (rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader));
            scoped.SetResourceInitialState(imageInput, rhi::TextureLayout::General, rhi::Access::ShaderWrite,
                                           rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            capturedImages.clear();
            (scoped.*audit_member(InsertTag{}))(VK_NULL_HANDLE, consumer.id);
            record("same_family_remote_image_transition_chains_after_consumer_stage_wait",
                   std::any_of(capturedImages.begin(), capturedImages.end(), [&](const auto& barrier) {
                       return barrier.image == importedImage && barrier.srcAccessMask == 0 &&
                              barrier.srcStageMask == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT &&
                              barrier.dstStageMask == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
                   }));
            scoped.SetResourceInitialState(vertexInput, rhi::TextureLayout::Undefined, rhi::Access::TransferWrite,
                                           rhi::PipelineStage::Transfer, rhi::QueueRole::Transfer);
            record("previous_execution_family_acquire_retains_full_wait_scope",
                   (scoped.GetPreviousExecutionWaitStages(0) & rhi::PipelineStage::AllCommands) !=
                       rhi::PipelineStage::None);
            scoped.Destroy();
            result["global_memory_barriers"] = globalMemoryBarriers;
            corrected.Destroy(); graph.Destroy();
            spawn.Destroy(); bounds.Destroy(); runtime.Destroy();
        }
        result["buffers_created"] = device.buffersCreated;
        result["buffers_released"] = device.buffersReleased;
        result["objects_created"] = device.objectsCreated;
        result["objects_released"] = device.objectsReleased;
        result["cleanup_complete"] = device.buffersCreated == device.buffersReleased &&
                                       device.objectsCreated == device.objectsReleased;
        if (!result["cleanup_complete"].get<bool>()) throw std::runtime_error("resource cleanup");
        result["case_count"] = result["cases"].size(); result["failures"] = failures;
        std::cout << result.dump(2) << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        result["fixture_error"] = e.what(); std::cout << result.dump(2) << '\n'; return 2;
    }
}
