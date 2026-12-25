#include <SDL3/SDL.h>
#include <core/threading/JobSystem.h>
#include <core/types/ShaderBuildStatistics.h>
#include <function/renderer/Frustum.h>
#include <function/renderer/SceneMaterialPass.h>
#include <function/renderer/SceneMeshVisibility.h>
#include <function/renderer/shader/BuiltinSceneProgram.h>
#include <function/renderer/vk/VkDeviceContext.h>
#include <function/renderer/vk/VulkanRhiDevice.h>
#include <function/renderer/vk/runtime/VkSceneMeshVisibility.h>
#include <function/resources/ShaderAsset/ShaderAuthorMaterial.h>
#include <function/resources/ShaderAsset/SlangCompiler.h>

#include <array>
#include <chrono>
#include <thread>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace infernux;

namespace
{
void Require(bool result, const char *message)
{
    if (!result)
        throw std::runtime_error(message);
}

void CheckIndirectCameraLayers()
{
    VkSceneMeshVisibility view;
    view.plan.candidates.resize(4);
    view.plan.candidates[0].layers = 1;
    view.plan.candidates[1].layers = 2;
    view.plan.candidates[2].layers = 4;
    view.plan.candidates[3].layers = 8;
    view.plan.batches.push_back({2, 3, 0, 0});
    const VkSceneMeshVisibility::Head head{1, 0};
    Require(view.IntersectsCameraLayers(head), "An unfiltered camera must keep the batch");
    view.cameraLayerMask = 4;
    Require(view.IntersectsCameraLayers(head), "A visible second instance must retain the indirect command");
    view.cameraLayerMask = 1 | 8;
    Require(!view.IntersectsCameraLayers(head), "Adjacent batches must not cause an invisible material binding");
    view.cameraLayerMask = 0;
    Require(!view.IntersectsCameraLayers(head), "An overlay-only camera cannot bind World mesh materials");
}

void Barrier(VkCommandBuffer commands, VkImage image, VkImageLayout before, VkImageLayout after,
             VkPipelineStageFlags source, VkPipelineStageFlags destination, VkAccessFlags reads, VkAccessFlags writes)
{
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = before;
    barrier.newLayout = after;
    barrier.srcAccessMask = reads;
    barrier.dstAccessMask = writes;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(commands, source, destination, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void Run()
{
    Require(SDL_Init(SDL_INIT_VIDEO), "SDL initialization failed");
    auto *window = SDL_CreateWindow("Shared scene material", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN);
    vk::VkDeviceContext context;
    vk::DeviceConfig configuration;
    configuration.enableValidationLayers = true;
    Require(window && context.Initialize(window, configuration), "Vulkan initialization failed");
    auto &device = context.GetRhiDevice();
    const auto native = context.GetDevice();
    rhi::SubmissionSerial serial = 1;
    device.UseSubmissionSerials([&] { return serial; });

    ShaderAuthorSource source;
    source.source = {"scene_material", "<scene material>", R"(
struct Parameters { float4 signal; };
[[vk::binding(0, 0)]] ConstantBuffer<Parameters> inx_parameters;
[shader("vertex")] float4 vertex_main(uint id : SV_VulkanVertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * 2.0 - 1.0, 0.5, 1.0);
}
[shader("vertex")] float4 vertex_main_visible(uint id : SV_VulkanVertexID,
                                               [[vk::location(8)]] uint source : TEXCOORD8) : SV_Position {
    float2 triangle = float2((id << 1) & 2, id & 2) * 2.0 - 1.0;
    return float4(source == 1u ? triangle : triangle + 10.0, 0.5, 1.0);
}
[shader("fragment")] float4 fragment_main() : SV_Target0 { return inx_parameters.signal; }
)"};
    source.schema = R"({"domain":"mesh", "inputs":[], "parameters":[
        {"name":"signal","kind":"vec4","default":[0,0,0,1],"hdr":false,"range":null,"stages":["fragment"]}]})";
    const auto compiled = std::make_shared<const ShaderCompilation>(
        SlangCompiler::Get().CompileAuthorProgram(source, {ShaderCodeTarget::SpirV}));
    auto artifact = std::make_shared<const ShaderProgramArtifact>(
        CreateShaderAuthorMaterial("test/scene", compiled, source.schema, "infernux/standard"));
    const auto *nativePass = artifact->FindPassCode(ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV);
    const auto *parallelPass = artifact->FindPassCode(ShaderCompileTarget::ForwardPlus, ShaderCodeTarget::SpirV);
    Require(nativePass && parallelPass && nativePass->vertex == parallelPass->vertex &&
                nativePass->fragment == parallelPass->fragment,
            "Semantic passes must share their compiled entry storage");

    const auto webOnly = std::make_shared<const ShaderCompilation>(
        SlangCompiler::Get().CompileAuthorProgram(source, {ShaderCodeTarget::Wgsl}));
    const auto web = CreateShaderAuthorMaterial("test/scene", webOnly, source.schema, "infernux/standard");
    Require(webOnly->targets.size() == 1 && web.IsValid() &&
                !web.FindPassCode(ShaderCompileTarget::Forward, ShaderCodeTarget::SpirV),
            "A Web-only material needs exactly one compiled target");
    const auto entries = SelectMaterialShaderEntries(web, ShaderCompileTarget::Forward, ShaderCodeTarget::Wgsl);
    Require(entries.size() == 2 && &entries[0].program == &webOnly->targets.front() &&
                entries[1].program.entries[entries[1].entry].name == "fragment_main",
            "Web device must select entries from the original WGSL module");
    InxMaterial material;
    material.SynchronizeShaderPropertyDefaults(*artifact);
    RenderState state;
    state.cullMode = MaterialCullMode::None;
    state.depthTestEnable = state.depthWriteEnable = false;
    MaterialPassPipelineDescriptor contract;
    contract.colorFormats = {rhi::PixelFormat::RGBA16SFloat};
    constexpr uint32_t size = 8, count = 3;
    const std::array<glm::vec4, count> signals{{{.25f, .5f, .75f, 1}, {.75f, .25f, .5f, 1}, {.5f, .75f, .25f, 1}}};
    const std::array<std::array<uint16_t, 4>, count> expected{
        {{0x3400, 0x3800, 0x3a00, 0x3c00}, {0x3a00, 0x3400, 0x3800, 0x3c00}, {0x3800, 0x3a00, 0x3400, 0x3c00}}};
    std::array<rhi::TextureHandle, count> images;
    std::array<rhi::TextureViewHandle, count> views;
    std::array<rhi::BufferHandle, count> readbacks;
    VkCommandPool pool;
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.queueFamilyIndex = context.GetQueueIndices().graphicsFamily.value();
    Require(vkCreateCommandPool(native, &poolInfo, nullptr, &pool) == VK_SUCCESS, "Command pool failed");
    const auto destroyPool = [native](VkCommandPool allocation) { vkDestroyCommandPool(native, allocation, nullptr); };
    std::unique_ptr<std::remove_pointer_t<VkCommandPool>, decltype(destroyPool)> commandPool(pool, destroyPool);
    std::array<VkCommandBuffer, count> commandBuffers;
    VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocation.commandPool = pool;
    allocation.commandBufferCount = count;
    allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    Require(vkAllocateCommandBuffers(native, &allocation, commandBuffers.data()) == VK_SUCCESS, "Commands failed");
    {
        const auto before = GetShaderBuildStatistics().graphicsPipelineCreationAttempts;
        const auto passPipeline = std::make_shared<SceneMaterialPipeline>(device, artifact, state, contract, false);
        const auto indirectPipeline = std::make_shared<SceneMaterialPipeline>(device, artifact, state, contract, true);
        SceneMaterialPass pass(device, passPipeline);
        SceneMaterialPass indirectPass(device, indirectPipeline);
        Require(!passPipeline->Handle().IsValid() && !indirectPipeline->Handle().IsValid(),
                "Pipeline was exposed before publication");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            const bool directReady = pass.TryPublishPipeline();
            const bool indirectReady = indirectPass.TryPublishPipeline();
            if (directReady && indirectReady)
                break;
            Require(std::chrono::steady_clock::now() < deadline, "Worker-built pipelines did not publish");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        SceneMaterialPass sharedPass(device, passPipeline);
        Require(sharedPass.TryPublishPipeline() && passPipeline->Handle().IsValid(),
                "Another material could not use the published pipeline");
        Require(GetShaderBuildStatistics().graphicsPipelineCreationAttempts == before + 2,
                "Each vertex entry must compile exactly once");
        const auto visibility = std::make_shared<SceneMeshVisibilityProgram>(
            device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
        const auto visibilityDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!visibility->TryPublish()) {
            Require(std::chrono::steady_clock::now() < visibilityDeadline, "Visibility pipelines did not publish");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto capacity = std::make_shared<SceneMeshVisibilityCapacity>();
        std::array<SceneMeshVisibilityFrame, 2> meshViews{SceneMeshVisibilityFrame(visibility, capacity),
                                                          SceneMeshVisibilityFrame(visibility, capacity)};
        // Different populations at first use must not invalidate the compiled
        // graph on every frame-slot rotation, even with unchanged publications.
        auto prepareSlot = [&](uint32_t slot, uint32_t population) {
            Frustum frustum;
            frustum.ExtractFromMatrix(glm::mat4(1));
            std::vector<SceneVisibilityCandidate> candidates(population);
            for (uint32_t i = 0; i < population; ++i)
                candidates[i] = {{0, 0, .25f, 0}, {1, 1, .75f, 0}, i, 1, 1};
            meshViews[slot].Prepare(candidates, {{population, 3, 0, 0}}, frustum, 1, 0, {nullptr},
                                    std::vector<SceneMeshInstanceSeed>(population), population, {}, population);
            return meshViews[slot].GetBufferSize(visibility::Candidates);
        };
        const auto small = prepareSlot(0, 3);
        const auto large = prepareSlot(1, 257);
        Require(small < large && prepareSlot(0, 3) == large && prepareSlot(1, 257) == large,
                "Visibility slot sizes must converge without repeated growth");
        Require(meshViews[0].GetBuffer(visibility::Candidates) != meshViews[1].GetBuffer(visibility::Candidates),
                "Visibility slots must retain independent GPU buffers");
        const std::array<uint32_t, 3> indices{0, 1, 2};
        const std::vector<SceneMeshInstanceSeed> seeds(indices.size());
        const auto indexStream = device.CreateBuffer(
            {sizeof(indices), rhi::BufferUsageFlags::Index | rhi::BufferUsageFlags::Vertex, rhi::BufferMemory::Upload});
        Require(device.WriteBuffer(indexStream, 0, indices.data(), sizeof(indices)), "Index upload failed");
        for (uint32_t frame = 0; frame < count; ++frame) {
            serial = frame + 1;
            material.SetVector4("signal", signals[frame]);
            auto values = material.CaptureRenderPublication();
            // CaptureRenderPublication deliberately has its own property version.
            // Successive immutable publications must still update the GPU value.
            auto &materialPass = frame ? indirectPass : pass;
            Require(materialPass.Prepare(
                        values, {},
                        [](const auto &, auto &) -> bool { throw std::runtime_error("Unexpected external resource"); }),
                    "Material preparation failed");
            rhi::TextureDesc image;
            image.width = image.height = size;
            image.format = contract.colorFormats.front();
            image.usage = rhi::TextureUsageFlags::ColorAttachment | rhi::TextureUsageFlags::TransferSource;
            images[frame] = device.CreateTexture(image);
            rhi::TextureViewDesc view;
            view.texture = images[frame];
            view.format = image.format;
            views[frame] = device.CreateTextureView(view);
            rhi::BufferDesc readback;
            readback.byteSize = size * 256;
            readback.memory = rhi::BufferMemory::Readback;
            readback.usage = rhi::BufferUsageFlags::TransferDestination;
            readbacks[frame] = device.CreateBuffer(readback);
            const auto commands = commandBuffers[frame];
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            Require(vkBeginCommandBuffer(commands, &begin) == VK_SUCCESS, "Begin failed");
            if (frame) {
                auto &visibilityFrame = meshViews[frame - 1];
                Frustum frustum;
                frustum.ExtractFromMatrix(glm::mat4(1));
                const uint32_t visibleLayer = 1u << frame;
                visibilityFrame.Prepare({{{2, 0, .25f, 0}, {3, 1, .75f, 0}, 0, visibleLayer, 1},
                                         {{0, 0, .25f, 0}, {1, 1, .75f, 0}, 1, visibleLayer, 1},
                                         {{0, 0, .25f, 0}, {1, 1, .75f, 0}, 2, 1, 1}},
                                        {{3, 3, 0, 0}}, frustum, visibleLayer, (1u << Frustum::Count) - 1u,
                                        {nullptr}, seeds);
                vk::VulkanComputeCommandContext compute;
                const auto encoder = device.MakeComputeCommandEncoder(compute, commands);
                VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                for (const auto stage : {SceneVisibilityStage::Classify, SceneVisibilityStage::PrepareDraws,
                                         SceneVisibilityStage::Scatter}) {
                    visibilityFrame.Record(stage, encoder);
                    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                }
                barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
                vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1,
                                     &barrier, 0, nullptr, 0, nullptr);
            }
            Barrier(commands, device.Resolve(images[frame]), VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
            rhi::RasterPassDescription raster;
            raster.width = raster.height = size;
            raster.colorCount = 1;
            raster.colors[0].view = views[frame];
            raster.colors[0].format = image.format;
            raster.colors[0].load = rhi::AttachmentLoad::Clear;
            vk::VulkanRasterPass prepared;
            device.PrepareRasterPass(raster, prepared);
            vkCmdBeginRendering(commands, &prepared.info);
            const VkViewport viewport{0, 0, float(size), float(size), 0, 1};
            const VkRect2D scissor{{0, 0}, {size, size}};
            vkCmdSetViewport(commands, 0, 1, &viewport);
            vkCmdSetScissor(commands, 0, 1, &scissor);
            vk::VulkanGraphicsCommandContext graphics;
            const auto draw = device.MakeGraphicsCommandEncoder(graphics, commands);
            materialPass.Bind(draw);
            if (frame) {
                draw.BindVertexBuffer(0, indexStream, 0, sizeof(indices));
                draw.BindIndexBuffer(indexStream, rhi::IndexFormat::Uint32);
                meshViews[frame - 1].DrawIndexed(0, draw);
            } else {
                draw.Draw(3);
            }
            vkCmdEndRendering(commands);
            Barrier(commands, device.Resolve(images[frame]), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vk::VulkanTransferCommandContext transfer;
            rhi::TextureBufferCopyRegion region;
            region.width = region.height = size;
            region.bytesPerRow = 256;
            Require(device.MakeTransferCommandEncoder(transfer, commands)
                        .CopyTextureToBuffer(images[frame], readbacks[frame], region),
                    "Copy failed");
            Require(vkEndCommandBuffer(commands) == VK_SUCCESS, "End failed");
        }
        // All updates happen before any GPU work, so overwriting a shared
        // uniform allocation makes every image incorrectly use the final value.
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = count;
        submit.pCommandBuffers = commandBuffers.data();
        Require(vkQueueSubmit(context.GetGraphicsQueue(), 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "Submit failed");
        Require(vkQueueWaitIdle(context.GetGraphicsQueue()) == VK_SUCCESS, "Completion failed");
        for (uint32_t frame = 0; frame < count; ++frame) {
            std::array<std::byte, size * 256> pixels;
            Require(device.ReadBuffer(readbacks[frame], 0, pixels.data(), pixels.size()), "Readback failed");
            for (uint32_t y = 0; y < size; ++y)
                for (uint32_t x = 0; x < size; ++x) {
                    std::array<uint16_t, 4> pixel;
                    std::memcpy(pixel.data(), pixels.data() + y * 256 + x * 8, 8);
                    Require(pixel == expected[frame], "Queued material publication changed its recorded value");
                }
        }
        device.Release(indexStream);
    }
    for (uint32_t frame = 0; frame < count; ++frame) {
        device.Release(readbacks[frame]);
        device.Release(views[frame]);
        device.Release(images[frame]);
    }
    device.CollectDescriptorRetirements(serial);
    device.CollectResourceRetirements(serial);
    commandPool.reset();
    context.Destroy();
    SDL_DestroyWindow(window);
    SDL_Quit();
    std::cout << "Shared scene material: two worker-built PSOs, three queued Vulkan frames preserve their exact values\n";
}
} // namespace

int main()
{
    JobSystem::Initialize(2);
    try {
        CheckIndirectCameraLayers();
        Run();
        JobSystem::Shutdown();
        return 0;
    } catch (const std::exception &error) {
        JobSystem::Shutdown();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
