// Independent graph branches must own disjoint memory even when their linear
// lifetimes do not overlap. Submission order alone does not synchronize aliases.
bool VerifyTransientBufferIsolation(TestResources &resources)
{
    using namespace infernux;
    struct Owner
    {
        vk::VkDeviceContext &context;
        vk::VulkanQueueManager queues;
        vk::VulkanSubmissionExecutor executor;
        RhiRenderGraph viewGraph;
        infernux::test::PreparedVulkanGraph graph{viewGraph};
        std::array<rhi::BufferHandle, 3> readbacks{};
        VkFence fence = VK_NULL_HANDLE;
        ~Owner()
        {
            context.WaitIdle();
            graph.Destroy();
            executor.Destroy();
            queues.Destroy();
            for (const auto buffer : readbacks)
                context.GetRhiDevice().Release(buffer);
            if (fence)
                vkDestroyFence(context.GetDevice(), fence, nullptr);
        }
    } owner{resources.context};
    if (!Require(owner.queues.Initialize(resources.context, 1) &&
                     owner.executor.Initialize(resources.context, owner.queues, 1),
                 "Transient buffer executor initialization failed"))
        return false;
    owner.graph.Initialize(&resources.context, nullptr, &owner.queues);
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (!Require(vkCreateFence(resources.context.GetDevice(), &fenceInfo, nullptr, &owner.fence) == VK_SUCCESS,
                 "Transient buffer fence creation failed"))
        return false;
    auto &device = resources.context.GetRhiDevice();
    const std::array<rhi::QueueRole, 3> roles = {rhi::QueueRole::Graphics, rhi::QueueRole::Compute,
                                                 rhi::QueueRole::Transfer};
    for (const uint64_t bytes : {16u, 256u, 65540u, 1048580u}) {
        for (uint32_t mixedQueues = 0; mixedQueues < 2; ++mixedQueues) {
            std::array<uint32_t, 3> lanes{};
            for (size_t branch = 0; branch < lanes.size(); ++branch)
                lanes[branch] = owner.queues.GetSnapshot(mixedQueues ? roles[branch] : roles.front()).nativeLane;
            auto distinct = lanes;
            std::sort(distinct.begin(), distinct.end());
            const auto expectedAllocations = std::unique(distinct.begin(), distinct.end()) - distinct.begin();
            owner.graph.Reset();
            for (uint32_t branch = 0; branch < 3; ++branch) {
                device.Release(owner.readbacks[branch]);
                rhi::BufferDesc desc;
                desc.byteSize = bytes;
                desc.memory = rhi::BufferMemory::Readback;
                desc.usage = rhi::BufferUsageFlags::TransferDestination;
                desc.queueAccess = !mixedQueues || branch == 0 ? rhi::QueueAccessFlags::Graphics
                                   : branch == 1               ? rhi::QueueAccessFlags::Compute
                                                               : rhi::QueueAccessFlags::Transfer;
                owner.readbacks[branch] = device.CreateBuffer(desc);
                if (!Require(owner.readbacks[branch].IsValid(), "Transient branch readback allocation failed"))
                    return false;
            }
            for (uint32_t rebuild = 0; rebuild < 2; ++rebuild) {
                owner.graph.Reset();
                std::array<ResourceHandle, 3> buffers{};
                std::vector<std::string> expectedOrder;
                const uint32_t patternBase = 0x12340000u + rebuild * 0x10000u;
                for (uint32_t branch = 0; branch < 3; ++branch) {
                    const auto role = mixedQueues ? roles[branch] : roles[0];
                    const auto suffix = std::to_string(branch);
                    expectedOrder.push_back("Fill" + suffix);
                    expectedOrder.push_back("Read" + suffix);
                    owner.graph.AddTransferPass("Fill" + suffix, [&, branch, role, suffix](PassBuilder &builder) {
                        builder.SetQueueRole(role);
                        buffers[branch] = builder.TransferWrite(
                            builder.CreateBuffer("Branch" + suffix, bytes,
                                                 rhi::BufferUsageFlags::TransferSource |
                                                     rhi::BufferUsageFlags::TransferDestination));
                        return [&, branch, patternBase](RenderContext &context) {
                            if (!context.GetTransferCommandEncoder().FillBuffer(
                                    context.GetBufferHandle(buffers[branch]), 0, bytes, patternBase + branch))
                                throw std::runtime_error("Transient branch fill failed");
                        };
                    });
                    owner.graph.AddTransferPass("Read" + suffix, [&, branch, role, suffix](PassBuilder &builder) {
                        builder.SetQueueRole(role);
                        builder.TransferRead(buffers[branch]);
                        const auto output = builder.TransferWrite(
                            builder.ImportBuffer("Result" + suffix, owner.readbacks[branch], bytes));
                        return [&, branch, output](RenderContext &context) {
                            context.GetTransferCommandEncoder().CopyBuffer(context.GetBufferHandle(buffers[branch]),
                                                                           context.GetBufferHandle(output),
                                                                           {0, 0, bytes});
                        };
                    });
                }
                ResourceHandle unused;
                owner.graph.AddTransferPass("Unreachable", [&](PassBuilder &builder) {
                    unused =
                        builder.TransferWrite(builder.CreateBuffer("Unused", bytes, rhi::BufferUsageFlags::TransferDestination));
                    return [](RenderContext &) { throw std::runtime_error("Culled branch executed"); };
                });
                if (!Require(owner.graph.Compile() && owner.graph.CompiledGraph().CompiledPassNames() == expectedOrder,
                             "Independent branch lifetimes are not disjoint in the compiled order"))
                    return false;
                const auto allocations = owner.graph.GetTransientAllocationCount();
                if (!Require(allocations == expectedAllocations &&
                                 owner.graph.GetTransientResidentBytes() >= expectedAllocations * bytes &&
                                 owner.graph.ResolveBuffer(unused) == VK_NULL_HANDLE,
                             "Transient buffers did not reuse only the storage ordered on one native queue"))
                    return false;
                std::array<VkBuffer, 3> resident{};
                for (uint32_t branch = 0; branch < 3; ++branch) {
                    resident[branch] = owner.graph.ResolveBuffer(buffers[branch]);
                    for (uint32_t previous = 0; previous < branch; ++previous)
                        if (!Require((resident[branch] == resident[previous]) == (lanes[branch] == lanes[previous]),
                                     "Transient buffer ownership disagrees with native queue order"))
                            return false;
                }
                if (!Require(owner.graph.Compile() && owner.graph.GetTransientAllocationCount() == expectedAllocations,
                             "Compiling resident buffers again allocated duplicate storage"))
                    return false;
                for (uint32_t branch = 0; branch < 3; ++branch)
                    if (!Require(resident[branch] == owner.graph.ResolveBuffer(buffers[branch]),
                                 "Recompilation replaced a resident buffer"))
                        return false;

                if (!Require(vkResetFences(resources.context.GetDevice(), 1, &owner.fence) == VK_SUCCESS,
                             "Transient buffer fence reset failed"))
                    return false;
                vk::VulkanSubmissionExecutor::ExternalSync sync;
                sync.completionFence = owner.fence;
                sync.completionEpoch = owner.queues.ReserveCompletionEpoch();
                const auto submitted = owner.executor.Execute(
                    0, owner.viewGraph.SubmissionPlan(),
                    [&](uint32_t batch, VkCommandBuffer commands) {
                        vk::GraphRecording recording(owner.graph, {commands}, batch == 0);
                        return owner.viewGraph.RecordPreparedBatch(batch, recording);
                    },
                    sync);
                if (!Require(submitted.Succeeded() && vkWaitForFences(resources.context.GetDevice(), 1, &owner.fence,
                                                                      VK_TRUE, 5'000'000'000ull) == VK_SUCCESS,
                             "Transient buffer GPU submission failed"))
                    return false;
                owner.executor.CompleteFrame(0);
                owner.queues.CompleteCompletionEpoch(sync.completionEpoch);
                std::vector<uint32_t> actual(bytes / sizeof(uint32_t));
                for (uint32_t branch = 0; branch < 3; ++branch) {
                    if (!Require(device.ReadBuffer(owner.readbacks[branch], 0, actual.data(), bytes) &&
                                     std::all_of(actual.begin(), actual.end(),
                                                 [&](uint32_t word) { return word == patternBase + branch; }),
                                 "Transient branch GPU data was overwritten by an independent branch"))
                        return false;
                }
            }
        }
    }
    owner.graph.Reset();
    return Require(owner.graph.GetTransientAllocationCount() == 0 && owner.graph.GetTransientResidentBytes() == 0,
                   "Transient buffer allocations remained resident after graph reset");
}

// A rebuild with an identical graphics-only image keeps the previous allocation
// instead of holding two generations while the old one is still in flight.
bool VerifyRebuildReusesGraphicsImages(TestResources &resources)
{
    using namespace infernux;
    infernux::RhiRenderGraph graphExecution;
    infernux::test::PreparedVulkanGraph graph{graphExecution};
    graph.Initialize(&resources.context);
    const auto build = [&graph](uint32_t width) {
        graph.Reset();
        ResourceHandle color;
        graph.AddPass("Color", [&color, width](PassBuilder &builder) {
            color = builder.WriteColor(builder.CreateTexture("Color", width, 4, VK_FORMAT_R8G8B8A8_UNORM));
            builder.SetRenderArea(width, 4);
            return [](RenderContext &) {};
        });
        graph.SetOutput(color);
        return graph.Compile() ? graph.ResolveTextureView(color) : VkImageView{VK_NULL_HANDLE};
    };
    const VkImageView first = build(4);
    const VkImageView rebuilt = build(4);
    const VkImageView resized = build(8);
    const bool reused = first != VK_NULL_HANDLE && rebuilt == first && resized != VK_NULL_HANDLE &&
                        resized != first && graph.GetTransientAllocationCount() == 1;
    graph.Destroy();
    return Require(reused, "RenderGraph rebuild did not reuse an identical graphics image exactly once");
}
