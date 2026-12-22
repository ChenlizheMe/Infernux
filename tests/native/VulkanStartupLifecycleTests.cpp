// Each CTest case runs in its own process: a teardown crash must fail the case.
#include <function/renderer/vk/VulkanWindowExtensions.h>
#include <function/renderer/vk/runtime/InxVkCoreModular.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#include <Windows.h>
#endif

#include "SwapchainRecreationTests.h"
#include "RhiIdentityGpuTests.h"

int main(int argc, char **argv)
{
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    assert(argc == 2);
    const std::string scenario = argv[1];
    auto backend = std::make_unique<infernux::vk::VulkanBackendContext>();
    constexpr uint32_t frameSlots = 2;
    auto core = std::make_unique<infernux::InxVkCoreModular>(*backend, frameSlots);
    infernux::vk::DeviceConfig config;
    config.presentation = true;
    SDL_Window *window = nullptr;
    if (scenario == "rejected_init") {
        assert(!backend->Device().InitializeDevice(VK_NULL_HANDLE, config));
    } else if (scenario == "instance_failure") {
        config.windowInstanceExtensions = {"VK_INFERNUX_nonexistent_test_extension"};
        assert(!backend->InitializeInstance(config));
    } else if (scenario != "default") {
        assert(SDL_Init(SDL_INIT_VIDEO));
        window = SDL_CreateWindow("Vulkan startup lifecycle", 64, 64,
                                  SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE);
        assert(window != nullptr);
        config.windowInstanceExtensions = infernux::vk::GetVulkanWindowInstanceExtensions();
        assert(!config.windowInstanceExtensions.empty());
        assert(backend->InitializeInstance(config));
        auto &device = core->GetDeviceContext();
        assert(device.GetInstance() != VK_NULL_HANDLE && !device.IsValid());

        if (scenario == "missing_surface") {
            assert(!core->PrepareSurface());
        } else if (scenario == "destroy_twice") {
            device.Destroy();
            device.Destroy();
            assert(device.GetInstance() == VK_NULL_HANDLE && device.GetSurface() == VK_NULL_HANDLE);
            assert(!device.IsValid());
        } else if (scenario != "instance_only") {
            assert(backend->CreateWindowSurface(window));
            assert(device.GetSurface() != VK_NULL_HANDLE);
            if (scenario != "surface_only") {
                assert(backend->InitializeDevice(device.GetSurface(), frameSlots));
                device.SetExternalSurface(device.GetSurface());
            }
            if (scenario == "surface_suspend") {
                core->SuspendPresentationSurface();
                assert(device.GetSurface() == VK_NULL_HANDLE);
                core->SuspendPresentationSurface();
            } else if (scenario == "presentation_graph") {
                core->SetWindowSize(64, 64);
                assert(core->PrepareSurface());
                uint32_t guiPasses = 0;
                core->SetGuiCommandRecorder([&](infernux::rhi::CommandRecordingHandle command) {
                    assert(command.native);
                    ++guiPasses;
                });
                const auto present = [&] {
                    assert(core->TryPrepareCurrentFrame(5'000'000'000ULL));
                    const auto receipt = core->DrawFrame();
                    assert(receipt.acceptedNs > 0);
                };
                present();
                present();
                const auto revision = core->GetPresentationViewContext().revision;
                assert(SDL_SetWindowSize(window, 96, 80));
                assert(SDL_SyncWindow(window));
                SDL_PumpEvents();
                int width = 0, height = 0;
                assert(SDL_GetWindowSizeInPixels(window, &width, &height));
                core->SetWindowSize(uint32_t(width), uint32_t(height));
                assert(core->RefreshPresentationSize());
                assert(core->GetPresentationViewContext().revision == revision + 1);
                present();
                assert(guiPasses == 3);
            } else if (scenario == "presentation_resize") {
                core->SetWindowSize(64, 64);
                assert(core->PrepareSurface());
                const auto initialRevision = core->GetPresentationViewContext().revision;
                assert(core->RefreshPresentationSize());
                assert(core->GetPresentationViewContext().revision == initialRevision);

                // No acquire or present is performed in this scenario. The
                // driver therefore cannot rescue missing resize notification
                // by returning OUT_OF_DATE. Exercise the same frame-start
                // entry point used by the Editor and the native Player.
                for (const auto size : {VkExtent2D{1600, 900}, VkExtent2D{2560, 1494},
                                        VkExtent2D{1024, 700}, VkExtent2D{800, 600}, VkExtent2D{1600, 900}}) {
                    assert(SDL_SetWindowSize(window, int(size.width), int(size.height)));
                    assert(SDL_SyncWindow(window));
                    SDL_PumpEvents();
                    int width = 0, height = 0;
                    assert(SDL_GetWindowSizeInPixels(window, &width, &height));
                    const auto revision = core->GetPresentationViewContext().revision;
                    core->SetWindowSize(uint32_t(width), uint32_t(height));
                    assert(core->RefreshPresentationSize());
                    assert(core->GetSwapchainExtent().width == uint32_t(width));
                    assert(core->GetSwapchainExtent().height == uint32_t(height));
                    assert(core->GetPresentationViewContext().width == uint32_t(width));
                    assert(core->GetPresentationViewContext().height == uint32_t(height));
                    assert(core->GetPresentationViewContext().revision == revision + 1);
                    for (int frame = 0; frame < 8; ++frame) {
                        core->SetWindowSize(uint32_t(width), uint32_t(height));
                        assert(core->RefreshPresentationSize());
                        assert(core->GetPresentationViewContext().revision == revision + 1);
                    }

                    // Minimize must not create zero-sized images or consume a
                    // pending resize. Restoring the same dimensions is valid.
                    core->SetWindowSize(0, 0);
                    assert(!core->RefreshPresentationSize());
                    assert(!core->RefreshPresentationSize());
                    assert(core->GetPresentationViewContext().revision == revision + 1);
                    core->SetWindowSize(uint32_t(width), uint32_t(height));
                    assert(core->RefreshPresentationSize());
                    assert(core->GetPresentationViewContext().revision == revision + 2);
                }
                std::cout << "presentation_resize_without_acquire_present_passed" << std::endl;
            } else if (scenario == "device_ready") {
                assert(device.IsValid() && device.GetDeviceId() != infernux::rhi::InvalidDeviceId);
                rhi_identity_test::RealBufferRecycling(device);
                swapchain_recreation_test::Run(device, window);
            } else {
                assert(scenario == "surface_only");
            }
        }
    }
    std::cout << "before_destroy " << scenario << std::endl;
    core.reset();
    backend.reset();
    if (window) {
        SDL_DestroyWindow(window);
        SDL_Quit();
    }
    std::cout << "cleanup_complete " << scenario << std::endl;
}
