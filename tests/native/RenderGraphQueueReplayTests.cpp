#include "PreparedVulkanGraphFixture.h"
#include "SlangShaderFixture.h"
#include <SDL3/SDL.h>
#include <function/renderer/CommandBuffer.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/vk/runtime/MaterialDescriptor.h>
#include <function/renderer/vk/runtime/VulkanFrameSubmission.h>
#include <function/renderer/rhi/RhiComputeBuffer.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/vk/VulkanGraphBindings.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanComputeQueue.h>
#include <function/renderer/vk/VulkanQueueManager.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/renderer/vk/VulkanSubmissionExecutor.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>

using namespace infernux;

enum class ResourceKind
{
    Color,
    Depth,
    Buffer
};

static rhi::ComposedSubmissionRange AppendTestGraph(vk::VulkanFrameSubmission &submission, RhiRenderGraph &graph,
                                                   vk::VulkanGraphBindings &bindings,
                                                   const std::vector<uint32_t> &dependencies = {})
{
    return submission.AppendGraphBatches(
        graph.SubmissionPlan(), dependencies,
        [&](uint32_t batch) { return graph.PreviousFrameWaits(batch); },
        [&](uint32_t batch, rhi::CommandRecordingHandle command) {
            vk::GraphRecording recording(bindings, command, batch == 0);
            return graph.RecordPreparedBatch(batch, recording);
        });
}

static bool RecordTestRelease(RhiRenderGraph &graph, vk::VulkanGraphBindings &bindings, rhi::QueueRole queue,
                              VkCommandBuffer command)
{
    vk::GraphRecording recording(bindings, {command});
    return graph.RecordExternalReleases(recording.Encoder(), queue,
                                        [&](uint32_t id) { return recording.ResolveResource(id); });
}

static const ShaderEntryPointCode &Entry(const ShaderTargetCode &target, rhi::ShaderStage stage)
{
    const auto entry = std::find_if(target.entries.begin(), target.entries.end(),
                                    [stage](const auto &value) { return value.stage == stage; });
    assert(entry != target.entries.end());
    return *entry;
}

static VkPipeline CreateFullscreenPipeline(VkDevice device, VkShaderModule vertex, VkShaderModule fragment,
                                           VkPipelineLayout layout, const char *vertexEntry, const char *fragmentEntry)
{
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = vertexEntry;
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment;
    stages[1].pName = fragmentEntry;
    VkPipelineVertexInputStateCreateInfo vertexInput{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState colorAttachment{};
    colorAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &colorAttachment;
    constexpr std::array<VkDynamicState, 2> dynamicStates = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamic.pDynamicStates = dynamicStates.data();
    const VkFormat colorFormat = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &colorFormat;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.pNext = &rendering;
    info.stageCount = static_cast<uint32_t>(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    assert(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) == VK_SUCCESS);
    return pipeline;
}

static void CheckRendererParameterBuffer(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                                         vk::VulkanSubmissionExecutor &executor, VkFence fence,
                                         const ShaderTargetCode &computeCode, const ShaderTargetCode &graphicsCode)
{
    auto &device = context.GetRhiDevice();
    const auto &computeEntry = Entry(computeCode, rhi::ShaderStage::Compute);
    const auto &vertexEntry = Entry(graphicsCode, rhi::ShaderStage::Vertex);
    const auto &fragmentEntry = Entry(graphicsCode, rhi::ShaderStage::Fragment);
    const ShaderProgramMetadata metadata{ShaderProgramDomain::Fullscreen, vertexEntry.name, fragmentEntry.name,
                                         graphicsCode, graphicsCode};

    // Use the public inx.buffer backing object. The second vec4 is authored on
    // the host, copied into device-local storage by the engine compute queue,
    // and then copied to the first vec4 by a real compute dispatch below.
    vk::VulkanComputeQueue computeQueue;
    assert(computeQueue.Initialize(context, queues, 2));
    rhi::ComputeHost computeHost(device, computeQueue);
    auto parameters = std::make_shared<rhi::ComputeBuffer>(
        computeHost, rhi::ComputeBufferDesc{2, rhi::ComputeScalarType::Float32, 4});
    auto secondary = std::make_shared<rhi::ComputeBuffer>(
        computeHost, rhi::ComputeBufferDesc{2, rhi::ComputeScalarType::Float32, 4});
    const std::array<float, 8> authored = {
        1.0f, 0.0f, 0.0f, 1.0f, 32.0f / 255.0f, 128.0f / 255.0f, 224.0f / 255.0f, 1.0f,
    };
    parameters->SetData(0, authored.data(), sizeof(authored));
    secondary->SetData(0, authored.data(), sizeof(authored));
    computeQueue.Wait(secondary->GetLastWriteSubmission());
    computeQueue.Wait(parameters->GetLastWriteSubmission());
    const auto hostRoundTrip = parameters->GetData(0, sizeof(authored));
    assert(hostRoundTrip.size() == sizeof(authored));
    assert(std::memcmp(hostRoundTrip.data(), authored.data(), sizeof(authored)) == 0);

    // Draw parameters expose one reflected binding namespace. A field cannot
    // silently exist as both a value and a storage buffer; callers must remove
    // the old binding before changing its kind.
    DrawParameterBlock bufferFirst;
    bufferFirst.SetBuffer("parameters", parameters);
    bool rejectedConflictingBinding = false;
    try {
        bufferFirst.SetFloat("parameters", 1.0f);
    } catch (const std::invalid_argument &) {
        rejectedConflictingBinding = true;
    }
    assert(rejectedConflictingBinding);
    DrawParameterBlock valueFirst;
    valueFirst.SetFloat("parameters", 1.0f);
    rejectedConflictingBinding = false;
    try {
        valueFirst.SetBuffer("parameters", parameters);
    } catch (const std::invalid_argument &) {
        rejectedConflictingBinding = true;
    }
    assert(rejectedConflictingBinding);

    // Authoring order must not depend on the renderer having already
    // published the material's first Forward program. Reflection validation
    // happens when that real pass is resolved below.
    auto material = std::make_shared<InxMaterial>("renderer-parameter-buffer");
    material->SetBuffer("parameters", parameters);
    DrawParameterBlock prepublishedParameters;
    prepublishedParameters.SetBuffer("parameters", parameters);
    auto publication = prepublishedParameters.Capture(*material);
    assert(publication && publication->buffers.at("parameters") == parameters);

    rhi::BindingLayoutDesc computeLayoutDesc;
    computeLayoutDesc.entries[0] = {0, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute, 1};
    computeLayoutDesc.entryCount = 1;
    const auto computeLayout = device.CreateBindingLayout(computeLayoutDesc);
    rhi::BindGroupDesc groupDesc;
    groupDesc.layout = computeLayout;
    groupDesc.buffers[0] = {0, rhi::BindingType::StorageBuffer, parameters->GetBuffer(), 0, parameters->GetByteSize()};
    groupDesc.bufferCount = 1;
    const auto group = device.CreateBindGroup(groupDesc);
    groupDesc.buffers[0].buffer = secondary->GetBuffer();
    const auto secondaryGroup = device.CreateBindGroup(groupDesc);
    assert(secondaryGroup.IsValid());
    const auto computeShader = device.CreateShaderModule(
        {rhi::ShaderSourceLanguage::SpirV, computeEntry.code.data(), computeEntry.code.size()});
    auto program = std::make_shared<ShaderProgram>();
    ShaderProgramVariantKey programKey;
    programKey.program.stages = {"Tests/RendererParameterBuffer.vert", "Tests/RendererParameterBuffer.frag"};
    programKey.program.revision = 1;
    programKey.target = ShaderCompileTarget::Forward;
    assert(program->Create(context.GetDevice(), vertexEntry.code, fragmentEntry.code, programKey, metadata));
    const auto storageBinding = std::find_if(
        program->GetDescriptorBindings().begin(), program->GetDescriptorBindings().end(),
        [](const MergedDescriptorBinding &binding) {
            return binding.set == 0 && binding.binding == 0 && binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        });
    assert(storageBinding != program->GetDescriptorBindings().end() && storageBinding->name == "parameters");
    assert(storageBinding->readOnly);
    rhi::ComputePipelineDesc computeDesc;
    computeDesc.computeShader = computeShader;
    computeDesc.entryPoint = computeEntry.name.c_str();
    computeDesc.bindingLayouts[0] = computeLayout;
    computeDesc.bindingLayoutCount = 1;
    const auto computePipeline = device.CreateComputePipeline(computeDesc);
    const VkPipeline nativeGraphicsPipeline =
        CreateFullscreenPipeline(context.GetDevice(), program->GetVertexModule(), program->GetFragmentModule(),
                                 program->GetPipelineLayout(), vertexEntry.name.c_str(), fragmentEntry.name.c_str());
    const auto graphicsPipeline = device.RegisterGraphicsPipeline(nativeGraphicsPipeline, program->GetPipelineLayout());
    assert(computeLayout.IsValid() && group.IsValid() && computeShader.IsValid() && computePipeline.IsValid() &&
           graphicsPipeline.IsValid());

    // Build the renderer descriptor through the production reflected set-0
    // path. The graphics pipeline's independent RHI layout is Vulkan-compatible
    // with this reflected layout, so the draw below consumes the exact
    // descriptor publication used by material/per-draw renderer parameters.
    vk::VkDescriptorManager descriptorAllocator(context.GetDevice(), context.GetDeviceId());
    MaterialDescriptorManager descriptors;
    rhi::SubmissionSerial rendererRetirementSerial = 40;
    GpuRetirementQueue rendererRetirement;
    rendererRetirement.BindSerialSource([&] { return rendererRetirementSerial; });
    descriptors.SetRetirementQueue(&rendererRetirement);
    descriptors.Initialize(context.GetVmaAllocator(), context.GetDevice(), context.GetPhysicalDevice(),
                           &descriptorAllocator);
    descriptors.SetBufferResolver([&device](const std::shared_ptr<rhi::ComputeBufferAllocation> &buffer) {
        if (!buffer || buffer->GetBuffer().Device() != device.GetDeviceId())
            return VkDescriptorBufferInfo{};
        return VkDescriptorBufferInfo{device.Resolve(buffer->GetBuffer()), 0, buffer->GetByteSize()};
    });
    MaterialDescriptorSet *rendererDescriptor =
        descriptors.GetOrCreateRendererDescriptorSet(*material, *program, publication);
    assert(rendererDescriptor && rendererDescriptor->isValid && !rendererDescriptor->hasUnboundRequiredBuffers &&
           rendererDescriptor->descriptorSet != VK_NULL_HANDLE &&
           rendererDescriptor->storageBufferBindings.at(storageBinding->binding) == parameters->GetAllocation());
    assert(program->GetPipelineLayout() != VK_NULL_HANDLE);

    // Semantic passes consume the Forward material set-0 ABI. Calling the
    // renderer publication path with another compatible program must neither
    // replace the Forward base descriptor nor create a pass-local override
    // for the same immutable parameter block.
    auto semanticProgram = std::make_shared<ShaderProgram>();
    auto semanticKey = programKey;
    semanticKey.target = ShaderCompileTarget::GBuffer;
    auto semanticMetadata = metadata;
    semanticMetadata.materialLayoutOwner = program;
    assert(semanticProgram->Create(context.GetDevice(), vertexEntry.code, fragmentEntry.code, semanticKey,
                                   semanticMetadata));
    MaterialDescriptorSet *forwardBase = descriptors.GetOrCreateDescriptorSet(*material, *program);
    auto emptyPublication = std::make_shared<RendererParameterBlock>();
    assert(descriptors.GetOrCreateRendererDescriptorSet(*material, *semanticProgram, emptyPublication) == forwardBase);
    assert(descriptors.GetOrCreateRendererDescriptorSet(*material, *semanticProgram, publication) ==
           rendererDescriptor);

    rhi::BufferDesc readbackDesc;
    readbackDesc.byteSize = 4;
    readbackDesc.usage = rhi::BufferUsageFlags::TransferDestination;
    readbackDesc.memory = rhi::BufferMemory::Readback;
    readbackDesc.queueAccess = rhi::QueueAccessFlags::Graphics;
    const auto readback = device.CreateBuffer(readbackDesc);
    assert(readback.IsValid());

    RhiRenderGraph viewGraph;
    infernux::test::PreparedVulkanGraph graph(viewGraph);
    graph.Initialize(&context, nullptr, &queues);
    vk::ResourceHandle residentParameters;
    vk::ResourceHandle color;
    const std::array buffers{secondary.get(), parameters.get()};
    const std::array groups{secondaryGroup, group};
    for (size_t index = 0; index < buffers.size(); ++index) {
        const char *name = index == 0 ? "Write secondary buffer" : "Write inx.buffer";
        const auto pass = graph.AddComputeWorkPass(name, [&](vk::PassBuilder &builder) {
            const auto &buffer = *buffers[index];
            const auto imported = builder.ImportBuffer(name, buffer.GetBuffer(), buffer.GetByteSize());
            graph.SetResourceInitialState(imported, rhi::TextureLayout::Undefined,
                                          rhi::Access::ShaderRead | rhi::Access::ShaderWrite,
                                          rhi::PipelineStage::ComputeShader, rhi::QueueRole::Compute);
            builder.ReadStorageBuffer(imported, rhi::PipelineStage::ComputeShader);
            const auto written = builder.WriteStorageBuffer(imported);
            if (index == 1)
                residentParameters = written;
            return [&, index](rhi::ComputePassContext &commands) {
                auto &encoder = commands.GetComputeCommandEncoder();
                encoder.BindPipeline(computePipeline);
                encoder.BindGroup(computePipeline, 0, groups[index]);
                encoder.Dispatch(1, 1, 1);
            };
        });
        viewGraph.PreparedProgram().Pass(pass.id).computeScope = 0;
    }
    graph.AddPass("Consume set0 storage buffer", [&](vk::PassBuilder &builder) {
        builder.ReadStorageBuffer(residentParameters, rhi::PipelineStage::FragmentShader);
        color = builder.CreateTexture("RendererParameterPixel", 1, 1, VK_FORMAT_R8G8B8A8_UNORM);
        color = builder.WriteColor(color);
        builder.SetClearColor(1.0f, 0.0f, 1.0f, 1.0f);
        builder.SetRenderArea(1, 1);
        return [&](vk::RenderContext &commands) {
            auto &encoder = commands.GetGraphicsCommandEncoder();
            // Raw command-buffer access deliberately invalidates the RHI
            // encoder's binding cache. Record every raw command first, then
            // bind the registered pipeline immediately before the RHI draw so
            // the encoder cannot correctly elide the draw as unbound.
            const VkCommandBuffer commandBuffer = commands.GetCommandBuffer();
            const VkViewport viewport{0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
            const VkRect2D scissor{{0, 0}, {1, 1}};
            vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
            vkCmdSetScissor(commandBuffer, 0, 1, &scissor);
            const VkDescriptorSet set = rendererDescriptor->descriptorSet;
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, program->GetPipelineLayout(), 0, 1,
                                    &set, 0, nullptr);
            encoder.BindPipeline(graphicsPipeline);
            encoder.Draw(3);
        };
    });
    graph.AddTransferPass("Read renderer parameter pixel", [&](vk::PassBuilder &builder) {
        builder.SetQueueRole(rhi::QueueRole::Graphics);
        builder.TransferRead(color);
        builder.TransferWrite(builder.ImportBuffer("RendererParameterReadback", readback, 4));
        builder.SetSideEffect();
        return [&](vk::RenderContext &commands) {
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {1, 1, 1};
            vkCmdCopyImageToBuffer(commands.GetCommandBuffer(), device.Resolve(commands.GetTextureHandle(color)),
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(readback), 1, &copy);
            VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = device.Resolve(readback);
            barrier.size = 4;
            vkCmdPipelineBarrier(commands.GetCommandBuffer(), VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
        };
    });
    graph.AddPass("Unused storage read", [&](vk::PassBuilder &builder) {
        builder.ReadStorageBuffer(residentParameters, rhi::PipelineStage::VertexShader);
        return [](vk::RenderContext &) { assert(false && "Unused read must be culled"); };
    });
    assert(graph.Compile());
    assert(graph.GetImportedBufferAccessStages(parameters->GetBuffer()) ==
           (rhi::PipelineStage::ComputeShader | rhi::PipelineStage::FragmentShader));
    assert(graph.GetImportedBufferAccessStages(readback) == rhi::PipelineStage::Transfer);
    assert(graph.GetImportedBufferAccessStages({}) == rhi::PipelineStage::None);
    assert(graph.GetImportedBufferAccessStages(parameters->GetBuffer(), rhi::QueueRole::Compute) ==
           rhi::PipelineStage::ComputeShader);
    assert(graph.GetImportedBufferAccessStages(parameters->GetBuffer(), rhi::QueueRole::Graphics) ==
           rhi::PipelineStage::FragmentShader);
    assert(graph.GetImportedBufferAccessStages(parameters->GetBuffer(), rhi::QueueRole::Transfer) ==
           rhi::PipelineStage::None);
    assert(graph.GetImportedBufferAccessStages(readback, rhi::QueueRole::Graphics) == rhi::PipelineStage::Transfer);
    assert(graph.GetImportedBufferAccessStages(readback, rhi::QueueRole::Transfer) == rhi::PipelineStage::None);

    const auto &graphPlan = graph.CompiledGraph().SubmissionPlan();
    assert(graphPlan.batches.size() >= 2);
    assert(graphPlan.batches.front().queue == rhi::QueueRole::Compute);
    assert(graphPlan.batches.front().workItems.size() == 1);
    assert(graphPlan.batches.back().queue == rhi::QueueRole::Graphics);
    // inx.buffer is created for concurrent graphics/compute/transfer access:
    // lane changes require a timeline dependency and memory barrier, but must
    // not emit illegal exclusive-family ownership transfers.
    assert(graph.CompiledGraph().QueueOwnershipTransfers().empty());
    const auto computeLane = queues.GetSnapshot(rhi::QueueRole::Compute).nativeLane;
    const auto graphicsLane = queues.GetSnapshot(rhi::QueueRole::Graphics).nativeLane;
    if (computeLane != graphicsLane) {
        const auto graphicsBatch =
            std::find_if(graphPlan.batches.begin(), graphPlan.batches.end(),
                         [](const rhi::SubmissionBatch &batch) { return batch.queue == rhi::QueueRole::Graphics; });
        assert(graphicsBatch != graphPlan.batches.end());
        const auto &waits = graphicsBatch->waitsFor;
        assert(std::any_of(waits.begin(), waits.end(), [](const rhi::SubmissionBatchDependency &dependency) {
            return dependency.sourceBatch == 0 &&
                   rhi::HasAny(dependency.waitStages, rhi::PipelineStage::FragmentShader);
        }));
    }

    vk::VulkanFrameSubmission submission;
    submission.Reset();
    assert(!AppendTestGraph(submission, viewGraph, graph).Empty());
    rhi::SubmissionPlan plan;
    std::string error;
    assert(submission.Build(plan, error));
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    vk::VulkanSubmissionExecutor::ExternalSync sync{};
    sync.completionFence = fence;
    sync.completionEpoch = queues.ReserveCompletionEpoch();
    const auto result = executor.Execute(
        0, plan,
        [&](uint32_t batch, VkCommandBuffer commands) { return submission.RecordBatch(plan, batch, commands); }, sync);
    assert(result.Succeeded());
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    executor.CompleteFrame(0);
    queues.CompleteCompletionEpoch(sync.completionEpoch);
    const auto computedRoundTrip = parameters->GetData(0, sizeof(authored));
    assert(computedRoundTrip.size() == sizeof(authored));
    std::array<float, 8> computed{};
    std::memcpy(computed.data(), computedRoundTrip.data(), computedRoundTrip.size());
    assert(std::equal(computed.begin(), computed.begin() + 4, authored.begin() + 4));
    const auto secondaryBytes = secondary->GetData(0, sizeof(authored) / 2);
    assert(secondaryBytes.size() == sizeof(authored) / 2);
    assert(std::memcmp(secondaryBytes.data(), authored.data() + 4, secondaryBytes.size()) == 0);
    std::array<uint8_t, 4> pixel{};
    assert(device.ReadBuffer(readback, 0, pixel.data(), pixel.size()));
    if (pixel != std::array<uint8_t, 4>{32, 128, 224, 255}) {
        std::cerr << "Renderer parameter pixel mismatch: " << static_cast<unsigned>(pixel[0]) << ','
                  << static_cast<unsigned>(pixel[1]) << ',' << static_cast<unsigned>(pixel[2]) << ','
                  << static_cast<unsigned>(pixel[3]) << '\n';
    }
    assert((pixel == std::array<uint8_t, 4>{32, 128, 224, 255}));
    std::cout << "Fused compute scope verified: two dispatches write distinct buffers, second output reaches raster\n";

    // Renderer parameter publications are immutable submission owners. A
    // texture hot-reload/delete follows this same publication boundary: the
    // replacement descriptor may become live immediately, while the old one
    // remains owned until both the captured CPU publication and its exact GPU
    // submission serial have retired.
    auto replacementPublication = std::make_shared<RendererParameterBlock>();
    replacementPublication->buffers.emplace(storageBinding->name, parameters);
    replacementPublication->revision = 2;
    MaterialDescriptorSet *replacementDescriptor =
        descriptors.GetOrCreateRendererDescriptorSet(*material, *program, replacementPublication);
    assert(replacementDescriptor && replacementDescriptor != rendererDescriptor);
    assert(descriptors.CollectExpiredRendererDescriptorSets() == 0);
    publication.reset();
    assert(descriptors.CollectExpiredRendererDescriptorSets() == 1);
    assert(descriptors.GetRetiredDescriptorSetCount() == 1 && rendererRetirement.PendingCount() == 1);
    assert(rendererRetirement.Collect(rendererRetirementSerial - 1) == 0);
    assert(descriptors.GetRetiredDescriptorSetCount() == 1);
    assert(rendererRetirement.Collect(rendererRetirementSerial) == 1);
    assert(descriptors.GetRetiredDescriptorSetCount() == 0);
    replacementPublication.reset();
    assert(descriptors.CollectExpiredRendererDescriptorSets() == 1);
    assert(rendererRetirement.Collect(rendererRetirementSerial) == 1);
    assert(descriptors.GetRetiredDescriptorSetCount() == 0);

    graph.Destroy();
    device.Release(readback);
    device.Release(graphicsPipeline);
    vkDestroyPipeline(context.GetDevice(), nativeGraphicsPipeline, nullptr);
    device.Release(computePipeline);
    device.Release(computeShader);
    device.Release(group);
    device.Release(secondaryGroup);
    device.Release(computeLayout);
    descriptors.Shutdown();
    descriptorAllocator.Destroy();
    material.reset();
    semanticProgram.reset();
    program.reset();
    parameters.reset();
    secondary.reset();
    computeQueue.Destroy();
}

static void CheckReplay(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                        vk::VulkanSubmissionExecutor &executor, VkFence fence, ResourceKind kind,
                        rhi::QueueRole producer, rhi::QueueRole consumer, rhi::BindingLayoutHandle layout,
                        rhi::ComputePipelineHandle pipeline, rhi::SamplerHandle sampler)
{
    auto &device = context.GetRhiDevice();
    rhi::BufferDesc desc;
    desc.byteSize = 8 * 4 * 4 * (kind == ResourceKind::Depth ? 4 : 1);
    desc.memory = rhi::BufferMemory::Readback;
    desc.usage =
        kind == ResourceKind::Depth ? rhi::BufferUsageFlags::Storage : rhi::BufferUsageFlags::TransferDestination;
    desc.queueAccess = consumer == rhi::QueueRole::Compute    ? rhi::QueueAccessFlags::Compute
                       : consumer == rhi::QueueRole::Transfer ? rhi::QueueAccessFlags::Transfer
                                                              : rhi::QueueAccessFlags::Graphics;
    const auto readback = device.CreateBuffer(desc);
    assert(readback.IsValid());
    rhi::BufferHandle upload;
    if (kind == ResourceKind::Color && producer == rhi::QueueRole::Transfer) {
        auto uploadDesc = desc;
        uploadDesc.memory = rhi::BufferMemory::Upload;
        uploadDesc.usage = rhi::BufferUsageFlags::TransferSource;
        uploadDesc.queueAccess = rhi::QueueAccessFlags::Transfer;
        upload = device.CreateBuffer(uploadDesc);
        assert(upload.IsValid());
    }
    {
        RhiRenderGraph viewGraph;
        infernux::test::PreparedVulkanGraph graph(viewGraph);
        graph.Initialize(&context, nullptr, &queues);
        auto image = kind == ResourceKind::Buffer
                         ? graph.RegisterTransientBuffer("ReplayBuffer", desc.byteSize,
                                                         rhi::BufferUsageFlags::TransferSource |
                                                             rhi::BufferUsageFlags::TransferDestination)
                         : graph.RegisterTransientTexture("ReplayImage", 8, 4,
                                                          kind == ResourceKind::Depth ? VK_FORMAT_D32_SFLOAT
                                                                                      : VK_FORMAT_R8G8B8A8_UNORM);
        uint32_t frame = 0;
        rhi::BindGroupHandle group;
        graph.AddTransferPass("Produce", [&](vk::PassBuilder &builder) {
            builder.SetQueueRole(producer);
            if (upload.IsValid())
                builder.TransferRead(builder.ImportBuffer("ReplayUpload", upload, desc.byteSize));
            image = builder.TransferWrite(image);
            return [&](vk::RenderContext &commands) {
                if (kind == ResourceKind::Buffer) {
                    vkCmdFillBuffer(commands.GetCommandBuffer(), commands.GetBuffer(image), 0, desc.byteSize,
                                    0x01020300u + frame);
                    return;
                }
                if (kind == ResourceKind::Depth) {
                    VkClearDepthStencilValue depth{(frame + 1) / 8.0f, 0};
                    VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                    vkCmdClearDepthStencilImage(commands.GetCommandBuffer(),
                                                device.Resolve(commands.GetTextureHandle(image)),
                                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &depth, 1, &range);
                    return;
                }
                if (upload.IsValid()) {
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {8, 4, 1};
                    vkCmdCopyBufferToImage(commands.GetCommandBuffer(), device.Resolve(upload),
                                           device.Resolve(commands.GetTextureHandle(image)),
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                    return;
                }
                VkClearColorValue color{};
                color.float32[frame % 3] = 1.0f;
                color.float32[3] = 1.0f;
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdClearColorImage(commands.GetCommandBuffer(), device.Resolve(commands.GetTextureHandle(image)),
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
            };
        });
        if (kind == ResourceKind::Depth) {
            // Exercise actual attachment LOAD/STORE accesses, not just a
            // transfer clear. A read-only attachment must not secretly store
            // depth before the next pass's read -> write/layout dependency.
            graph.AddPass("DepthLoad", [&](vk::PassBuilder &builder) {
                image = builder.WriteDepth(image);
                builder.SetRenderArea(8, 4);
                return [](vk::RenderContext &) {};
            });
            graph.AddPass("DepthReadOnly", [&](vk::PassBuilder &builder) {
                builder.ReadDepth(image);
                builder.SetRenderArea(8, 4);
                builder.SetSideEffect();
                return [](vk::RenderContext &) {};
            });
            graph.AddPass("DepthLoadAgain", [&](vk::PassBuilder &builder) {
                image = builder.WriteDepth(image);
                builder.SetRenderArea(8, 4);
                return [](vk::RenderContext &) {};
            });
            // Depth clear/copy requires Graphics without optional maintenance
            // features. Sample it with a real compute shader to exercise the
            // Graphics -> Compute -> next-frame Graphics ownership cycle.
            assert(producer == rhi::QueueRole::Graphics && consumer != rhi::QueueRole::Transfer);
            graph.AddComputePass("SampleDepth", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(consumer);
                builder.Read(image, rhi::PipelineStage::ComputeShader);
                builder.WriteStorageBuffer(builder.ImportBuffer("DepthReadback", readback, desc.byteSize));
                builder.SetSideEffect();
                return [&](vk::RenderContext &commands) {
                    auto &encoder = commands.GetComputeCommandEncoder();
                    encoder.BindPipeline(pipeline);
                    encoder.BindGroup(pipeline, 0, group);
                    encoder.Dispatch(1, 1, 1);
                    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = device.Resolve(readback);
                    barrier.size = desc.byteSize;
                    vkCmdPipelineBarrier(commands.GetCommandBuffer(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
                };
            });
        } else
            graph.AddTransferPass("Consume", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(consumer);
                builder.TransferRead(image);
                builder.TransferWrite(builder.ImportBuffer("ReplayReadback", readback, desc.byteSize));
                builder.SetSideEffect();
                return [&](vk::RenderContext &commands) {
                    if (kind == ResourceKind::Buffer) {
                        VkBufferCopy copy{0, 0, desc.byteSize};
                        vkCmdCopyBuffer(commands.GetCommandBuffer(), commands.GetBuffer(image),
                                        device.Resolve(readback), 1, &copy);
                    } else {
                        VkBufferImageCopy copy{};
                        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        copy.imageExtent = {8, 4, 1};
                        vkCmdCopyImageToBuffer(
                            commands.GetCommandBuffer(), device.Resolve(commands.GetTextureHandle(image)),
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(readback), 1, &copy);
                    }
                    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = device.Resolve(readback);
                    barrier.size = desc.byteSize;
                    vkCmdPipelineBarrier(commands.GetCommandBuffer(), VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
                };
            });
        assert(graph.Compile());
        if (kind == ResourceKind::Depth) {
            rhi::BindGroupDesc groupDesc;
            groupDesc.layout = layout;
            groupDesc.textures[0] = {0, rhi::BindingType::CombinedTextureSampler, graph.ResolveRhiTextureView(image),
                                     sampler};
            groupDesc.textureCount = 1;
            groupDesc.buffers[0] = {1, rhi::BindingType::StorageBuffer, readback, 0, desc.byteSize};
            groupDesc.bufferCount = 1;
            group = device.CreateBindGroup(groupDesc);
            assert(group.IsValid());
        }
        assert(graph.CompiledGraph().SubmissionPlan().batches.front().queue == producer);
        assert(graph.CompiledGraph().SubmissionPlan().batches.back().queue == consumer);
        const bool crossLane = queues.GetSnapshot(producer).nativeLane != queues.GetSnapshot(consumer).nativeLane;
        assert(!graph.HasExternalQueueOwnershipReleases(consumer));
        for (; frame < 6; ++frame) {
            if (upload.IsValid()) {
                std::array<uint32_t, 8 * 4> source;
                source.fill(0xff000000u | (0xffu << (8 * (frame % 3))));
                assert(device.WriteBuffer(upload, 0, source.data(), sizeof(source)));
            }
            if (frame == 2) {
                infernux::test::PreparedVulkanGraph moved(std::move(graph));
                assert(!graph.HasExternalQueueOwnershipReleases(consumer));
                assert(moved.HasExternalQueueOwnershipReleases(consumer) == crossLane);
                graph = std::move(moved);
                assert(!moved.HasExternalQueueOwnershipReleases(consumer));
            }
            if (frame == 3)
                assert(graph.Compile()); // Recompile without replacing the physical allocation.
            const bool pendingRelease = graph.HasExternalQueueOwnershipReleases(consumer);
            if (pendingRelease != (crossLane && frame != 0))
                std::cerr << "Release mismatch kind=" << static_cast<int>(kind)
                          << " producer=" << static_cast<int>(producer) << " consumer=" << static_cast<int>(consumer)
                          << " frame=" << frame << " transfers=" << graph.CompiledGraph().QueueOwnershipTransfers().size()
                          << " pending=" << pendingRelease << std::endl;
            assert(pendingRelease == (crossLane && frame != 0));
            vk::VulkanFrameSubmission submission;
            submission.Reset();
            std::vector<uint32_t> releases;
            for (auto role : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer}) {
                if (graph.HasExternalQueueOwnershipReleases(role))
                    releases.push_back(submission.AddWork(
                        context.GetDeviceId(), role, rhi::SubmissionDomain::Frame, rhi::InvalidRenderViewId,
                        rhi::PipelineStage::AllCommands, {},
                        [&, role](VkCommandBuffer commands) {
                            return RecordTestRelease(viewGraph, graph, role, commands);
                        },
                        "ReplayRelease"));
            }
            assert(!AppendTestGraph(submission, viewGraph, graph, releases).Empty());
            rhi::SubmissionPlan plan;
            std::string error;
            assert(submission.Build(plan, error));
            assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
            vk::VulkanSubmissionExecutor::ExternalSync sync{};
            sync.completionFence = fence;
            sync.completionEpoch = queues.ReserveCompletionEpoch();
            const uint32_t slot = frame % 2;
            const auto result = executor.Execute(
                slot, plan,
                [&](uint32_t batch, VkCommandBuffer commands) { return submission.RecordBatch(plan, batch, commands); },
                sync);
            assert(result.Succeeded());
            assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
            executor.CompleteFrame(slot);
            queues.CompleteCompletionEpoch(sync.completionEpoch);
            std::vector<uint32_t> pixels(desc.byteSize / sizeof(uint32_t));
            assert(device.ReadBuffer(readback, 0, pixels.data(), desc.byteSize));
            uint32_t expected = 0x01020300u + frame;
            if (kind == ResourceKind::Depth) {
                const float depth = (frame + 1) / 8.0f;
                std::memcpy(&expected, &depth, sizeof(expected));
            } else if (kind == ResourceKind::Color) {
                std::array<uint8_t, 4> color{};
                color[frame % 3] = color[3] = 255;
                std::memcpy(&expected, color.data(), sizeof(expected));
            }
            for (size_t i = 0; i < pixels.size(); ++i) {
                uint32_t channelExpected = expected;
                if (kind == ResourceKind::Depth && i % 4 != 0)
                    channelExpected = i % 4 == 3 ? 0x3f800000u : 0;
                const auto pixel = pixels[i];
                if (pixel != channelExpected)
                    std::cerr << "Readback mismatch kind=" << static_cast<int>(kind)
                              << " producer=" << static_cast<int>(producer)
                              << " consumer=" << static_cast<int>(consumer) << " frame=" << frame << " actual=" << pixel
                              << " expected=" << channelExpected << std::endl;
                assert(pixel == channelExpected);
            }
        }
        graph.Reset();
        assert(!graph.HasExternalQueueOwnershipReleases(consumer));
        if (group.IsValid())
            device.Release(group);
    }
    device.Release(readback);
    if (upload.IsValid())
        device.Release(upload);
}

static void ReplayAliasGraph(RhiRenderGraph &viewGraph, vk::VulkanGraphBindings &graph, vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                             vk::VulkanSubmissionExecutor &executor, VkFence fence, uint32_t slot)
{
    vk::VulkanFrameSubmission submission;
    submission.Reset();
    std::vector<uint32_t> releases;
    for (const auto role : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer})
        if (graph.HasExternalQueueOwnershipReleases(role))
            releases.push_back(submission.AddWork(context.GetDeviceId(), role, rhi::SubmissionDomain::Frame,
                rhi::InvalidRenderViewId, rhi::PipelineStage::AllCommands, {},
                [&, role](VkCommandBuffer commands) { return RecordTestRelease(viewGraph, graph, role, commands); },
                "AliasReplayRelease"));
    assert(!AppendTestGraph(submission, viewGraph, graph, releases).Empty());
    rhi::SubmissionPlan plan;
    std::string error;
    assert(submission.Build(plan, error));
    assert(vkResetFences(context.GetDevice(), 1, &fence) == VK_SUCCESS);
    vk::VulkanSubmissionExecutor::ExternalSync sync{};
    sync.completionFence = fence;
    sync.completionEpoch = queues.ReserveCompletionEpoch();
    assert(executor.Execute(slot, plan, [&](uint32_t batch, VkCommandBuffer commands) {
        return submission.RecordBatch(plan, batch, commands);
    }, sync).Succeeded());
    assert(vkWaitForFences(context.GetDevice(), 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS);
    executor.CompleteFrame(slot);
    queues.CompleteCompletionEpoch(sync.completionEpoch);
}

static void CheckImportedBufferRebinding(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues)
{
    auto &device = context.GetRhiDevice();
    const auto firstBuffer = device.CreateBuffer({16, rhi::BufferUsageFlags::Storage});
    const auto secondBuffer = device.CreateBuffer({16, rhi::BufferUsageFlags::Storage});
    assert(firstBuffer.IsValid() && secondBuffer.IsValid());
    {
        RhiRenderGraph program;
        infernux::test::PreparedVulkanGraph graph(program);
        graph.Initialize(&context, nullptr, &queues);
        const auto first = graph.ImportBuffer("First", firstBuffer, 16);
        const auto firstAlias = device.RegisterBuffer(firstBuffer);
        assert(firstAlias.IsValid());
        assert(graph.ImportBuffer("Same native allocation", firstAlias, 16) == first);
        device.Release(firstAlias);
        const auto second = graph.ImportBuffer("Second", secondBuffer, 16);
        assert(first.IsValid() && second.IsValid() && first.id != second.id);
        graph.AddComputePass("Read imports", [&](vk::PassBuilder &builder) {
            builder.ReadStorageBuffer(first, rhi::PipelineStage::ComputeShader);
            builder.ReadStorageBuffer(second, rhi::PipelineStage::ComputeShader);
            builder.SetSideEffect();
            return vk::PassExecuteCallback{};
        });
        assert(graph.Compile());

        const auto resolves = [&](vk::ResourceHandle id, rhi::BufferHandle source) {
            return device.Resolve(graph.ResolveRhiBuffer(id)) == device.Resolve(source);
        };
        const auto keepWriter = rhi::QueueRole::Count;
        assert(!graph.RebindImportedBuffers({{first, secondBuffer, keepWriter, false},
                                             {second, firstBuffer, keepWriter, false}}));
        assert(resolves(first, firstBuffer) && resolves(second, secondBuffer));
        assert(graph.RebindImportedBuffers({{first, secondBuffer, keepWriter, false},
                                            {first, secondBuffer, keepWriter, false},
                                            {second, firstBuffer, keepWriter, false}}));
        assert(resolves(first, secondBuffer) && resolves(second, firstBuffer));
        assert(!graph.RebindImportedBuffers({{first, firstBuffer, keepWriter, false},
                                             {first, firstBuffer, keepWriter, false}}));
        assert(resolves(first, secondBuffer) && resolves(second, firstBuffer));
    }
    device.Release(firstBuffer);
    device.Release(secondBuffer);
    std::cout << "Imported buffer bindings verified: physical alias, two-slot swap, atomic merge/split rejection\n";
}

static void CheckTransientImageHandoff(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues)
{
    RhiRenderGraph firstProgram, nextProgram, changedProgram, computeProgram;
    infernux::test::PreparedVulkanGraph first(firstProgram);
    infernux::test::PreparedVulkanGraph next(nextProgram);
    infernux::test::PreparedVulkanGraph changed(changedProgram);
    infernux::test::PreparedVulkanGraph compute(computeProgram);
    for (auto *graph : {&first, &next, &changed, &compute})
        graph->Initialize(&context, nullptr, &queues);

    const auto compile = [](infernux::test::PreparedVulkanGraph &graph, bool copySource, bool computeRead = false) {
        vk::ResourceHandle color;
        graph.AddPass("Clear", [&](vk::PassBuilder &builder) {
            color = builder.WriteColor(builder.CreateTexture("ReusableColor", 8, 8, VK_FORMAT_R8G8B8A8_UNORM));
            builder.SetClearColor(0.f, 0.f, 0.f, 1.f);
            builder.SetRenderArea(8, 8);
            return vk::PassExecuteCallback{};
        });
        if (copySource) {
            graph.AddTransferPass("Read for copy", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(rhi::QueueRole::Graphics);
                builder.TransferRead(color);
                builder.SetSideEffect();
                return vk::PassExecuteCallback{};
            });
        }
        if (computeRead) {
            graph.AddComputePass("Read on compute", [&](vk::PassBuilder &builder) {
                builder.Read(color, rhi::PipelineStage::ComputeShader);
                builder.SetSideEffect();
                return vk::PassExecuteCallback{};
            });
        }
        graph.SetOutput(color);
        assert(graph.Compile());
        return color;
    };

    auto &device = context.GetRhiDevice();
    const auto firstColor = compile(first, false);
    const auto oldHandle = first.ResolveRhiTexture(firstColor);
    const auto image = device.Resolve(oldHandle);
    const auto publication = first.AcquireSampledTransientTexture(firstColor);
    assert(image && publication && publication->view.IsValid());

    next.TakeReusableImagesFrom(first);
    const auto nextColor = compile(next, false);
    assert(!device.Resolve(oldHandle));
    assert(device.Resolve(next.ResolveRhiTexture(nextColor)) == image);
    assert(next.AcquireSampledTransientTexture(nextColor) == publication);

    changed.TakeReusableImagesFrom(next);
    const auto changedColor = compile(changed, true);
    const auto changedImage = device.Resolve(changed.ResolveRhiTexture(changedColor));
    const auto changedPublication = changed.AcquireSampledTransientTexture(changedColor);
    assert(changedImage && changedImage != image);
    assert(rhi::HasTextureUsage(changedPublication->usage, rhi::TextureUsageFlags::TransferSource));
    compute.TakeReusableImagesFrom(changed);
    const auto computeColor = compile(compute, true, true);
    const auto computeImage = device.Resolve(compute.ResolveRhiTexture(computeColor));
    assert(computeImage && computeImage != changedImage);
    assert(device.Resolve(changedPublication->view) != VK_NULL_HANDLE);
    std::cout << "Transient image handoff verified: compatible reuse, expired handles, changed usage and lane"
              << std::endl;
}

static void CheckTransientImageAlias(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                                     vk::VulkanSubmissionExecutor &executor, VkFence fence,
                                     VkSampleCountFlagBits samples, bool partialResolve = false)
{
    auto &device = context.GetRhiDevice();
    rhi::BufferDesc description;
    description.byteSize = 8;
    description.memory = rhi::BufferMemory::Readback;
    description.usage = rhi::BufferUsageFlags::TransferDestination;
    description.queueAccess = rhi::QueueAccessFlags::Transfer;
    const auto readback = device.CreateBuffer(description);
    assert(readback.IsValid());
    std::shared_ptr<const vk::SampledTransientTexture> sampled;
    {
        RhiRenderGraph viewGraph;
        infernux::test::PreparedVulkanGraph graph(viewGraph);
        graph.Initialize(&context, nullptr, &queues);
        const bool multisampled = samples != VK_SAMPLE_COUNT_1_BIT;
        auto resolved = multisampled ? graph.RegisterTransientTexture("AliasResolve", 8, 8, VK_FORMAT_R8G8B8A8_UNORM)
                                     : vk::ResourceHandle{};
        std::array<vk::ResourceHandle, 2> images;
        vk::PassHandle previousRead;
        for (size_t index = 0; index < images.size(); ++index) {
            const auto clear = graph.AddPass("Clear transient", [&](vk::PassBuilder &builder) {
                images[index] = builder.WriteColor(builder.CreateTexture(
                    "Transient" + std::to_string(index), 8, 8, VK_FORMAT_R8G8B8A8_UNORM, samples));
                if (multisampled)
                    resolved = builder.WriteResolve(resolved);
                builder.SetClearColor(index == 0 ? 1.f : 0.f, index == 1 ? 1.f : 0.f, 0.f, 1.f);
                builder.SetRenderArea(partialResolve && index == 1 ? 4 : 8, 8);
                return [](vk::RenderContext &) {};
            });
            if (partialResolve && index == 0)
                continue;
            if (previousRead.IsValid())
                graph.AddPassDependency(clear, previousRead);
            previousRead = graph.AddTransferPass("Read transient on Transfer", [&](vk::PassBuilder &builder) {
                const auto source = multisampled ? resolved : images[index];
                builder.TransferRead(source);
                builder.TransferWrite(builder.ImportBuffer("Readback", readback, description.byteSize));
                builder.SetSideEffect();
                return [&, index, source](vk::RenderContext &commands) {
                    const auto commandBuffer = commands.GetCommandBuffer();
                    std::array<VkBufferImageCopy, 2> copies{};
                    for (auto &copy : copies) {
                        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        copy.imageExtent = {1, 1, 1};
                    }
                    copies[0].bufferOffset = partialResolve ? 0 : index * 4;
                    copies[0].imageOffset.x = partialResolve ? 5 : 0;
                    copies[1].bufferOffset = 4;
                    vkCmdCopyImageToBuffer(commandBuffer, device.Resolve(commands.GetTextureHandle(source)),
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, device.Resolve(readback),
                                           partialResolve ? 2 : 1, copies.data());
                    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = device.Resolve(readback);
                    barrier.offset = copies[0].bufferOffset;
                    barrier.size = partialResolve ? 8 : 4;
                    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                         0, nullptr, 1, &barrier, 0, nullptr);
                };
            });
        }
        assert(graph.Compile());
        if (!partialResolve) {
            assert(graph.GetTransientAllocationCount() == (multisampled ? 2 : 1));
            assert(graph.ResolveTextureView(images[0]) == graph.ResolveTextureView(images[1]));
            if (!multisampled) {
                sampled = graph.AcquireSampledTransientTexture(images[0]);
                assert(sampled == graph.AcquireSampledTransientTexture(images[1]));
            }
        }
        for (int frame = 0; frame < 3; ++frame) {
            ReplayAliasGraph(viewGraph, graph, context, queues, executor, fence, frame % 2);
            std::array<uint8_t, 8> pixels{};
            assert(device.ReadBuffer(readback, 0, pixels.data(), pixels.size()));
            assert((pixels == std::array<uint8_t, 8>{255, 0, 0, 255, 0, 255, 0, 255}));
        }
    }
    if (sampled) {
        const auto view = sampled->view;
        assert(device.Resolve(view) != VK_NULL_HANDLE);
        sampled.reset();
        assert(device.Resolve(view) == VK_NULL_HANDLE);
    }
    device.Release(readback);
    if (partialResolve)
        std::cout << "Partial resolve retained the preceding pixels outside its render area over three frames\n";
    else
        std::cout << "Transient alias verified at " << uint32_t(samples)
                  << " samples across Graphics and Transfer: two logical images, one allocation, exact readback over three frames\n";
}

static void CheckTransientBufferAlias(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                                       vk::VulkanSubmissionExecutor &executor, VkFence fence, bool ordered)
{
    auto &device = context.GetRhiDevice();
    constexpr uint64_t bytes = 256;
    using rhi::BufferUsageFlags;
    const std::array readbacks{
        device.CreateBuffer({bytes, BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback, nullptr, 0,
                             rhi::QueueAccessFlags::Transfer}),
        device.CreateBuffer({bytes, BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback})};
    assert(readbacks[0].IsValid() && readbacks[1].IsValid());
    {
        RhiRenderGraph viewGraph;
        infernux::test::PreparedVulkanGraph graph(viewGraph);
        graph.Initialize(&context, nullptr, &queues);
        const std::array<uint32_t, 2> values{0xacc0cafe, 0x01234567};
        std::array<vk::ResourceHandle, 2> scratch;
        vk::PassHandle previousRead;
        for (size_t index = 0; index < scratch.size(); ++index) {
            const auto queue = index ? rhi::QueueRole::Graphics : rhi::QueueRole::Transfer;
            const auto write = graph.AddTransferPass("Replace scratch", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(queue);
                scratch[index] = builder.TransferWrite(builder.CreateBuffer("Scratch", bytes,
                    BufferUsageFlags::TransferSource | BufferUsageFlags::TransferDestination));
                return [&, index](vk::RenderContext &commands) {
                    vkCmdFillBuffer(commands.GetCommandBuffer(), commands.GetBuffer(scratch[index]), 0, bytes,
                                    values[index]);
                };
            });
            if (ordered && previousRead.IsValid())
                graph.AddPassDependency(write, previousRead);
            previousRead = graph.AddTransferPass("Read scratch", [&](vk::PassBuilder &builder) {
                builder.SetQueueRole(queue);
                builder.TransferRead(scratch[index]);
                const auto target = builder.ImportBuffer("Readback", readbacks[index], bytes);
                graph.SetResourceInitialState(target, rhi::TextureLayout::Undefined, rhi::Access::TransferWrite,
                                              rhi::PipelineStage::Transfer, queue);
                const auto destination = builder.TransferWrite(target);
                builder.SetSideEffect();
                return [&, index, destination](vk::RenderContext &commands) {
                    VkBufferCopy copy{0, 0, bytes};
                    const auto output = commands.GetBuffer(destination);
                    const auto commandBuffer = commands.GetCommandBuffer();
                    vkCmdCopyBuffer(commandBuffer, commands.GetBuffer(scratch[index]), output, 1, &copy);
                    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barrier.buffer = output;
                    barrier.size = bytes;
                    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                         0, nullptr, 1, &barrier, 0, nullptr);
                };
            });
        }
        assert(graph.Compile());
        const bool share = ordered || queues.GetSnapshot(rhi::QueueRole::Graphics).nativeLane ==
                                          queues.GetSnapshot(rhi::QueueRole::Transfer).nativeLane;
        assert(graph.GetTransientAllocationCount() == (share ? 1 : 2));
        assert((graph.ResolveBuffer(scratch[0]) == graph.ResolveBuffer(scratch[1])) == share);
        const auto &program = viewGraph.PreparedProgram();
        for (const auto logical : scratch) {
            const auto *owner = program.FindTransientBuffer(program.TransientOwner(logical.id));
            assert(owner && device.Resolve(owner->GetBuffer()) == graph.ResolveBuffer(logical));
        }
        for (int frame = 0; frame < 3; ++frame) {
            const bool crossLane = queues.GetSnapshot(rhi::QueueRole::Graphics).nativeLane !=
                                   queues.GetSnapshot(rhi::QueueRole::Transfer).nativeLane;
            assert(graph.HasExternalQueueOwnershipReleases(rhi::QueueRole::Graphics) ==
                   (ordered && crossLane && frame > 0));
            ReplayAliasGraph(viewGraph, graph, context, queues, executor, fence, frame % 2);
            for (size_t index = 0; index < readbacks.size(); ++index) {
                std::array<uint32_t, bytes / sizeof(uint32_t)> data{};
                assert(device.ReadBuffer(readbacks[index], 0, data.data(), sizeof(data)));
                assert(std::all_of(data.begin(), data.end(), [&](uint32_t value) { return value == values[index]; }));
            }
        }
        const std::array bindings{graph.ResolveRhiBuffer(scratch[0]), graph.ResolveRhiBuffer(scratch[1])};
        graph.Reset();
        assert(program.TransientBuffers().empty());
        for (const auto binding : bindings)
            assert(device.Resolve(binding) == VK_NULL_HANDLE);
        for (const auto readback : readbacks)
            assert(device.Resolve(readback) != VK_NULL_HANDLE);
    }
    for (const auto readback : readbacks)
        device.Release(readback);
    std::cout << "Transient buffer replay passed with " << (ordered ? "ordered" : "independent") << " queue lifetimes\n";
}

static void CheckHostPublishedInput(vk::VkDeviceContext &context, vk::VulkanQueueManager &queues,
                                    vk::VulkanSubmissionExecutor &executor, VkFence fence)
{
    auto &device = context.GetRhiDevice();
    constexpr uint64_t bytes = sizeof(uint32_t);
    using rhi::BufferUsageFlags;
    const rhi::BufferDesc uploadDesc{bytes, BufferUsageFlags::TransferSource, rhi::BufferMemory::Upload};
    const auto first = device.CreateBuffer(uploadDesc);
    const auto second = device.CreateBuffer(uploadDesc);
    const auto readback = device.CreateBuffer({bytes, BufferUsageFlags::TransferDestination, rhi::BufferMemory::Readback});
    assert(first.IsValid() && second.IsValid() && readback.IsValid());
    {
        RhiRenderGraph viewGraph;
        infernux::test::PreparedVulkanGraph graph(viewGraph);
        graph.Initialize(&context, nullptr, &queues);
        const auto input = graph.ImportBuffer("CPU publication", first, bytes);
        graph.SetResourceInitialState(input, rhi::TextureLayout::Undefined, rhi::Access::HostWrite,
                                      rhi::PipelineStage::Host);
        graph.AddTransferPass("Read CPU publication", [&](vk::PassBuilder &builder) {
            builder.SetQueueRole(rhi::QueueRole::Compute);
            builder.TransferRead(input);
            const auto output = builder.TransferWrite(builder.ImportBuffer("Readback", readback, bytes));
            builder.SetSideEffect();
            return [&, output](vk::RenderContext &commands) {
                const auto commandBuffer = commands.GetCommandBuffer();
                const auto target = commands.GetBuffer(output);
                const VkBufferCopy copy{0, 0, bytes};
                vkCmdCopyBuffer(commandBuffer, commands.GetBuffer(input), target, 1, &copy);
                VkBufferMemoryBarrier hostRead{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                hostRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                hostRead.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                hostRead.srcQueueFamilyIndex = hostRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                hostRead.buffer = target;
                hostRead.size = bytes;
                vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                     0, nullptr, 1, &hostRead, 0, nullptr);
            };
        });
        assert(graph.Compile());
        assert(graph.CompiledGraph().QueueOwnershipTransfers().empty());
        for (uint32_t frame = 0; frame < 3; ++frame) {
            const auto source = frame == 0 ? first : second;
            const uint32_t expected = 0xacc07000u + frame;
            assert(device.WriteBuffer(source, 0, &expected, bytes));
            if (frame == 1)
                assert(graph.RebindImportedBuffers({{input, source, rhi::QueueRole::Count, false}}));
            ReplayAliasGraph(viewGraph, graph, context, queues, executor, fence, frame % 2);
            uint32_t result = 0;
            assert(device.ReadBuffer(readback, 0, &result, bytes) && result == expected);
        }
    }
    device.Release(readback);
    device.Release(second);
    device.Release(first);
    std::cout << "CPU buffer publication verified on Compute before and after allocation replacement\n";
}

static void VerifyConcurrentImportedImageReplayWait()
{
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::QueueRole;
    using rhi::TextureLayout;
    const auto graphics = static_cast<size_t>(QueueRole::Graphics);
    const auto compute = static_cast<size_t>(QueueRole::Compute);
    GraphQueueTopology topology{};
    topology[graphics] = {0, 0};
    topology[compute] = {1, 1};
    const std::vector<GraphQueueResource> resources = {
        {"history", {TextureLayout::ShaderReadOnly, Access::ShaderRead, PipelineStage::FragmentShader,
                     UINT32_MAX, QueueRole::Graphics, 0, 0}, true, true}};
    std::vector<GraphQueuePass> passes = {
        {0, "unrelated", QueueRole::Graphics, {}},
        {1, "initialize history", QueueRole::Graphics,
         {{0, TextureLayout::TransferDestination, Access::TransferWrite, PipelineStage::Transfer, true}}},
        {2, "read history", QueueRole::Compute,
         {{0, TextureLayout::ShaderReadOnly, Access::ShaderRead, PipelineStage::ComputeShader}}}};
    rhi::SubmissionPlan source;
    for (const auto &pass : passes) {
        auto &batch = source.batches.emplace_back();
        batch.index = pass.id;
        batch.queue = pass.queue;
        batch.workItems = {pass.id};
    }
    const auto compile = [&](PipelineStage expected) {
        GraphQueueOwnershipPlan ownership;
        std::string error;
        auto plan = source;
        assert(CompileGraphQueueOwnership(passes, resources, topology, plan, ownership, error));
        const std::vector<PipelineStage> waits{PipelineStage::None, expected, PipelineStage::None};
        assert(ownership.externalImageReplayWaits == waits);
        assert(plan.batches[2].waitsFor.size() == 1 && plan.batches[2].waitsFor[0].sourceBatch == 1);
    };
    compile(PipelineStage::AllCommands);
    passes[1].accesses[0] = {0, TextureLayout::ShaderReadOnly, Access::ShaderRead, PipelineStage::FragmentShader};
    compile(PipelineStage::None);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    VerifyConcurrentImportedImageReplayWait();
    const auto code = infernux::test::FixtureSpirv(argv[1]);
    const auto rendererParameterCompute =
        CompileSlangNativeModule({"renderer_parameter_write", "RendererParameterBuffer.compute.slang", R"(
[[vk::binding(0, 0)]] RWStructuredBuffer<float4> parameters;
[shader("compute")]
[numthreads(1, 1, 1)]
void write_parameters() { parameters[0] = parameters[1]; }
)"},
                                 ShaderCodeTarget::SpirV);
    const auto rendererParameterGraphics =
        CompileSlangNativeModule({"renderer_parameter_draw", "RendererParameterBuffer.graphics.slang",
                                  infernux::test::ReadSceneShaderFixture("fullscreen_triangle.slang").source + R"(
[shader("vertex")]
float4 fullscreen_vertex(uint id : SV_VulkanVertexID) : SV_Position
{
    return fullscreen_triangle_position(id);
}
[[vk::binding(0, 0)]] StructuredBuffer<float4> parameters;
[shader("fragment")]
float4 parameter_color() : SV_Target0 { return parameters[0]; }
)"},
                                 ShaderCodeTarget::SpirV);
    assert(SDL_Init(SDL_INIT_VIDEO));
    auto *window = SDL_CreateWindow("RenderGraph queue replay", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    assert(window);
    vk::VkDeviceContext context;
    vk::DeviceConfig config;
    config.enableValidationLayers = true;
    assert(context.Initialize(window, config));
    auto &device = context.GetRhiDevice();
    const auto shader = device.CreateShaderModule(rhi::ShaderModuleDesc::FromSpirV(code.data(), code.size()));
    rhi::BindingLayoutDesc layoutDesc;
    layoutDesc.entries[0] = {0, rhi::BindingType::CombinedTextureSampler, rhi::ShaderStage::Compute, 1};
    layoutDesc.entries[1] = {1, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute, 1};
    layoutDesc.entryCount = 2;
    const auto layout = device.CreateBindingLayout(layoutDesc);
    rhi::ComputePipelineDesc pipelineDesc;
    pipelineDesc.computeShader = shader;
    pipelineDesc.bindingLayouts[0] = layout;
    pipelineDesc.bindingLayoutCount = 1;
    const auto pipeline = device.CreateComputePipeline(pipelineDesc);
    rhi::SamplerDesc samplerDesc;
    samplerDesc.minFilter = samplerDesc.magFilter = samplerDesc.mipFilter = rhi::FilterMode::Nearest;
    const auto sampler = device.CreateSampler(samplerDesc);
    assert(shader.IsValid() && layout.IsValid() && pipeline.IsValid() && sampler.IsValid());
    vk::VulkanQueueManager queues;
    assert(queues.Initialize(context, 2));
    vk::VulkanSubmissionExecutor executor;
    assert(executor.Initialize(context, queues, 2));
    std::cout << "Replay queue families: graphics=" << queues.GetSnapshot(rhi::QueueRole::Graphics).family
              << " compute=" << queues.GetSnapshot(rhi::QueueRole::Compute).family
              << " transfer=" << queues.GetSnapshot(rhi::QueueRole::Transfer).family << std::endl;
    VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence{};
    assert(vkCreateFence(context.GetDevice(), &info, nullptr, &fence) == VK_SUCCESS);
    CheckHostPublishedInput(context, queues, executor, fence);
    CheckImportedBufferRebinding(context, queues);
    CheckTransientImageHandoff(context, queues);
    CheckTransientImageAlias(context, queues, executor, fence, VK_SAMPLE_COUNT_1_BIT);
    if (device.GetCapabilities().CheckSampleCount(rhi::PixelFormat::RGBA8UNorm, rhi::SampleCount::Four).IsSupported()) {
        CheckTransientImageAlias(context, queues, executor, fence, VK_SAMPLE_COUNT_4_BIT);
        CheckTransientImageAlias(context, queues, executor, fence, VK_SAMPLE_COUNT_4_BIT, true);
    }
    CheckTransientBufferAlias(context, queues, executor, fence, true);
    CheckTransientBufferAlias(context, queues, executor, fence, false);
    CheckRendererParameterBuffer(context, queues, executor, fence, rendererParameterCompute, rendererParameterGraphics);
    for (auto kind : {ResourceKind::Color, ResourceKind::Buffer}) {
        for (auto producer : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer}) {
            for (auto consumer : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute, rhi::QueueRole::Transfer})
                CheckReplay(context, queues, executor, fence, kind, producer, consumer, layout, pipeline, sampler);
        }
    }
    for (auto consumer : {rhi::QueueRole::Graphics, rhi::QueueRole::Compute})
        CheckReplay(context, queues, executor, fence, ResourceKind::Depth, rhi::QueueRole::Graphics, consumer, layout,
                    pipeline, sampler);
    std::cout << "Replay verified: color/buffer x 9 queue pairs + depth x 2 sampling queues; 120 executions"
              << std::endl;
    vkDestroyFence(context.GetDevice(), fence, nullptr);
    executor.Destroy();
    queues.Destroy();
    device.Release(sampler);
    device.Release(pipeline);
    device.Release(layout);
    device.Release(shader);
    context.Destroy();
    SDL_DestroyWindow(window);
    SDL_Quit();
}
