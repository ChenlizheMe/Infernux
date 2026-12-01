/// Vulkan pass and resource bindings that lower into an RHI-owned graph program.

#pragma once

#include "VulkanBackendApi.h"

#include "VkTypes.h"
#include "VulkanRhiDevice.h"
#include <array>
#include <chrono>
#include <function/renderer/ProfileConfig.h>
#include <function/renderer/RenderGraphIdentity.h>
#include <function/renderer/RenderGraphQueueOwnership.h>
#include <function/renderer/RhiRenderGraphProgram.h>
#include <function/renderer/RenderGraphSchedule.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/RendererList.h>
#include <function/renderer/rhi/ComputePassContext.h>
#include <function/renderer/rhi/GpuRetirementQueue.h>
#include <function/renderer/rhi/RenderSubmissionPlan.h>
#include <function/renderer/rhi/RenderViewContext.h>
#include <function/renderer/rhi/RhiDescriptors.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/rhi/RhiSubmission.h>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vk_mem_alloc.h>

namespace infernux::rhi
{
struct CommandRecordingHandle;
struct RenderStatistics;
}

namespace infernux
{
namespace vk
{

// Forward declarations
class VkDeviceContext;
class VulkanQueueManager;
class VulkanGraphBindings;
class RenderPass;
class PassBuilder;
class RenderContext;
class GraphRecording;
class GraphPassBinding;
class GpuTimestampQueries;

// ============================================================================
// Resource Handles
// ============================================================================

using ResourceType = GraphResourceType;

/**
 * @brief Resource usage flags for a pass
 */
using ResourceUsage = GraphResourceUsage;

using ResourceHandle = GraphResourceHandle;
using ResourceHandleHash = GraphResourceHandleHash;

[[nodiscard]] inline uint64_t GraphBufferStorageIdentity(VkBuffer buffer) noexcept
{
#if VK_USE_64_BIT_PTR_DEFINES
    return reinterpret_cast<uintptr_t>(buffer);
#else
    return static_cast<uint64_t>(buffer);
#endif
}

// ============================================================================
// Pass Definitions
// ============================================================================

using PassHandle = GraphPassHandle;
using PassHandleHash = GraphPassHandleHash;

/**
 * @brief Pass type enumeration
 */
using PassType = GraphPassType;

/**
 * @brief Configuration for a render pass
 */
struct PassConfig
{
    std::string name;
    PassType type = PassType::Raster;
    rhi::PipelineStage stageMask = rhi::PipelineStage::AllGraphics;
};

/**
 * @brief Resource access record for dependency tracking
 */
using ResourceAccess = GraphScheduleAccess;

// ============================================================================
// Resource state and layout tracking
// ============================================================================

using ResourceState = GraphResourceState;
using NativeQueueBinding = GraphQueueBinding;

// ============================================================================
// Render Context
// ============================================================================

/**
 * @brief Context provided to pass execute callbacks
 *
 * This provides access to resolved resources and command buffer for rendering.
 */
class RenderContext
{
  public:
    RenderContext(VkCommandBuffer cmdBuffer, VulkanGraphBindings *graph);

    class DrawTiming
    {
      public:
        DrawTiming() = default;
        INFERNUX_VULKAN_BACKEND_API ~DrawTiming();
        DrawTiming(const DrawTiming &) = delete;
        DrawTiming &operator=(const DrawTiming &) = delete;

      private:
        friend class RenderContext;
        DrawTiming(GpuTimestampQueries *queries, VkCommandBuffer commands, rhi::TimestampRegionHandle region)
            : m_queries(queries), m_commands(commands), m_region(region) {}
        GpuTimestampQueries *m_queries = nullptr;
        VkCommandBuffer m_commands = VK_NULL_HANDLE;
        rhi::TimestampRegionHandle m_region;
    };

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API DrawTiming TimeDraw(std::string_view name) const;

    /// @brief Get the command buffer
    [[nodiscard]] VkCommandBuffer GetCommandBuffer()
    {
        InvalidateRhiBindingState();
        return m_cmdBuffer;
    }

    /// @brief Get the current viewport
    [[nodiscard]] VkViewport GetViewport() const
    {
        return m_viewport;
    }

    /// @brief Get the current scissor rect
    [[nodiscard]] VkRect2D GetScissor() const
    {
        return m_scissor;
    }

    /// @brief Set viewport for rendering
    INFERNUX_VULKAN_BACKEND_API void SetViewport(const VkViewport &viewport);

    /// @brief Set scissor rect
    INFERNUX_VULKAN_BACKEND_API void SetScissor(const VkRect2D &scissor);

    /// @brief Bind a graphics pipeline
    void BindPipeline(VkPipeline pipeline);

    /// @brief Draw command
    void Draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0, uint32_t firstInstance = 0);

    /// @brief Indexed draw command
    void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1, uint32_t firstIndex = 0, int32_t vertexOffset = 0,
                     uint32_t firstInstance = 0);

    /// @brief Transition to the next subpass (for multi-subpass render passes)
    void NextSubpass();

    /// @brief Get resolved texture for a resource handle
    [[nodiscard]] VkImageView GetTexture(ResourceHandle handle) const;
    /// Backend-neutral texture view used by RHI draw paths.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::TextureViewHandle GetTextureView(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::TextureHandle GetTextureHandle(ResourceHandle handle) const;

    [[nodiscard]] rhi::GraphicsCommandEncoder &GetGraphicsCommandEncoder()
    {
        return m_graphicsEncoder;
    }

    [[nodiscard]] rhi::ComputeCommandEncoder &GetComputeCommandEncoder()
    {
        return m_computeEncoder;
    }

    [[nodiscard]] rhi::TransferCommandEncoder &GetTransferCommandEncoder()
    {
        return m_transferEncoder;
    }

    /// @brief Get resolved buffer for a resource handle
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API VkBuffer GetBuffer(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::BufferHandle GetBufferHandle(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API const RendererList *GetRendererList(ResourceHandle handle) const;
    INFERNUX_VULKAN_BACKEND_API void RecordSceneMeshUpload(uint64_t bytes) const noexcept;

#if INFERNUX_FRAME_PROFILE
    /// Record a particle draw submitted by the current graphics pass. This is
    /// CPU-side submission telemetry only; the indirect instance count is not
    /// read back from the GPU.
    INFERNUX_VULKAN_BACKEND_API void RecordParticleDraw(bool indirect = true);

    /// Record a compute dispatch issued by the current pass for the optional
    /// particle profile. This only updates CPU-side counters; it never reads
    /// the GPU or changes the command stream.
    INFERNUX_VULKAN_BACKEND_API void RecordComputeDispatch(uint32_t groupCountX, uint32_t groupCountY,
                                                           uint32_t groupCountZ, uint64_t inputCount,
                                                           bool indirect = false);
#else
    void RecordParticleDraw(bool = true)
    {
    }
    void RecordComputeDispatch(uint32_t, uint32_t, uint32_t, uint64_t, bool = false)
    {
    }
#endif

  private:
    friend class VulkanGraphBindings;
    friend class GraphRecording;
    friend class GraphPassBinding;

    void InvalidateRhiBindingState() noexcept
    {
        m_graphicsCommandContext.ResetBindingState();
        m_computeCommandContext.ResetBindingState();
    }

    VkCommandBuffer m_cmdBuffer;
    VulkanGraphBindings *m_graph;
    VulkanGraphicsCommandContext m_graphicsCommandContext;
    rhi::GraphicsCommandEncoder m_graphicsEncoder;
    VulkanComputeCommandContext m_computeCommandContext;
    rhi::ComputeCommandEncoder m_computeEncoder;
    VulkanTransferCommandContext m_transferCommandContext;
    rhi::TransferCommandEncoder m_transferEncoder;
    VkViewport m_viewport{};
    VkRect2D m_scissor{};
    // RenderContext crosses native module boundaries through pass callbacks.
    // Keep its layout independent of per-target profiling flags.
    uint32_t m_activePassId = UINT32_MAX;
};

// ============================================================================
// Pass Builder
// ============================================================================

/**
 * @brief Builder for configuring render pass resources
 *
 * Used in pass setup callbacks to declare resource dependencies.
 */
class PassBuilder
{
  public:
    PassBuilder(VulkanGraphBindings *graph, uint32_t passId);

    /// @brief Create a new transient texture resource
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle
    CreateTexture(const std::string &name, uint32_t width, uint32_t height, VkFormat format,
                  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);

    /// @brief Create a new transient depth/stencil resource
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle
    CreateDepthStencil(const std::string &name, uint32_t width, uint32_t height, VkFormat format = VK_FORMAT_D32_SFLOAT,
                       VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);

    /// @brief Create a new transient buffer resource
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle CreateBuffer(const std::string &name, uint64_t size,
                                                                          rhi::BufferUsageFlags usage);

    /// @brief Import an external texture (e.g., swapchain image)
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportTexture(const std::string &name, VkImage image,
                                                                           VkImageView view, VkFormat format,
                                                                           uint32_t width, uint32_t height);

    /// @brief Import an external buffer
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportBuffer(const std::string &name, VkBuffer buffer,
                                                                          VkDeviceSize size);

    /// Register a non-owning Vulkan alias. The caller owns the RHI allocation.
    /// Graph-local contents are observable through declared graph consumers.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportBuffer(const std::string &name,
                                                                          rhi::BufferHandle buffer, uint64_t size,
                                                                          bool graphLocal = false);

    /// @brief Read a texture in shader
    INFERNUX_VULKAN_BACKEND_API ResourceHandle Read(ResourceHandle handle,
                                                    rhi::PipelineStage stages = rhi::PipelineStage::FragmentShader);

    /// @brief Read a depth texture in shader as sampler2D
    INFERNUX_VULKAN_BACKEND_API ResourceHandle
    ReadSampledDepth(ResourceHandle handle, rhi::PipelineStage stages = rhi::PipelineStage::FragmentShader);

    /// @brief Write to a color attachment
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteColor(ResourceHandle handle, uint32_t attachmentIndex = 0);

    /// Declare a whole-image clear encoded by a prepared RHI raster command.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ClearColorForRecording(ResourceHandle handle);

    /// @brief Write to depth/stencil attachment
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteDepth(ResourceHandle handle);

    /// @brief Read depth/stencil as a read-only attachment (for depth testing without writing)
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadDepth(ResourceHandle handle);

    /// @brief Declare MSAA resolve target (1x image that receives resolved data)
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteResolve(ResourceHandle handle);

    /// @brief Read/Write a resource (UAV access)
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadWrite(ResourceHandle handle, rhi::PipelineStage stages);

    /// Read a storage buffer from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle
    ReadStorageBuffer(ResourceHandle handle, rhi::PipelineStage stages = rhi::PipelineStage::ComputeShader);

    /// Read a uniform buffer from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadUniformBuffer(ResourceHandle handle);

    /// Read a reflected compute input with its combined shader and indirect scopes.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle
    ReadComputeBuffer(ResourceHandle handle, rhi::Access access, rhi::PipelineStage stages);

    /// Write a storage buffer from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteStorageBuffer(ResourceHandle handle);
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteBuffer(ResourceHandle handle, rhi::Access access,
                                                           rhi::PipelineStage stages, bool preservePreviousContents);

    /// Write a storage texture from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteStorageTexture(ResourceHandle handle,
                                                                  bool preservePreviousContents = true);
    /// Read a storage texture in the shader's general layout.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadStorageTexture(ResourceHandle handle);

    /// Consume a buffer as graphics indirect draw arguments.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadIndirectBuffer(ResourceHandle handle);
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadVertexBuffer(ResourceHandle handle);

    /// Consume a host-side renderer list without creating a GPU barrier.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ReadRendererList(ResourceHandle handle);

    /// Skip only this pass's callback when all declared renderer lists are empty.
    /// Attachment clears and layout transitions still execute.
    INFERNUX_VULKAN_BACKEND_API void SkipCallbackWhenRendererListsEmpty(bool enabled = true);
    /// Skip draw recording when the producer has no commands. Attachment clears and resolves still execute.
    INFERNUX_VULKAN_BACKEND_API void SetDrawCondition(std::function<bool()> condition);
    /// Keep compiled transitions, but skip raster clears and execution when a
    /// private optional batch was not admitted for this submission.
    INFERNUX_VULKAN_BACKEND_API void SetExecutionGate(std::function<bool()> gate);

    /// @brief Read a resource as transfer source (for blit/copy operations)
    INFERNUX_VULKAN_BACKEND_API ResourceHandle TransferRead(ResourceHandle handle);

    /// @brief Write a resource as transfer destination (for blit/copy operations)
    INFERNUX_VULKAN_BACKEND_API ResourceHandle TransferWrite(ResourceHandle handle,
                                                             bool preservePreviousContents = false);

    /// Preserve an image while transitioning it back to color-attachment state.
    /// This is used by graph-owned export passes that prepare a persistent
    /// multisampled target for the next execution without creating a new SSA version.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle PrepareColorAttachment(ResourceHandle handle);

    /// Preserve an image while transitioning it back to writable depth state.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle PrepareDepthStencilAttachment(ResourceHandle handle);

    /// Declare the final presentation read and retain this pass as an external side effect.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle PresentRead(ResourceHandle handle);

    /// Keep this pass even when it has no path to a graph output. Use only for
    /// externally observable work such as readback, events, or debug capture.
    INFERNUX_VULKAN_BACKEND_API void SetSideEffect(bool enabled = true);

    /// @brief Set the pass render area
    INFERNUX_VULKAN_BACKEND_API void SetRenderArea(uint32_t width, uint32_t height);

    /// Override the native queue role for commands whose Vulkan capability
    /// requirements are stricter than their logical pass type. For example,
    /// vkCmdResolveImage is transfer-like work but requires a Graphics-capable
    /// command pool.
    INFERNUX_VULKAN_BACKEND_API void SetQueueRole(rhi::QueueRole queue);

    /// @brief Enable/disable depth test
    void SetDepthTest(bool enable)
    {
        m_depthTestEnabled = enable;
    }

    /// @brief Set clear values
    INFERNUX_VULKAN_BACKEND_API void SetClearColor(float r, float g, float b, float a = 1.0f);
    INFERNUX_VULKAN_BACKEND_API void DiscardPreviousColor();
    INFERNUX_VULKAN_BACKEND_API void SetClearDepth(float depth, uint32_t stencil = 0);

  private:
    void AddRead(ResourceAccess access);
    void AddWrite(ResourceAccess access);
    ResourceHandle AddBufferRead(ResourceHandle handle, ResourceUsage usage, rhi::PipelineStage stages,
                                 rhi::Access access);
    void PreservePreviousVersion(ResourceHandle handle);
    VulkanGraphBindings *m_graph;
    uint32_t m_passId;
    bool m_depthTestEnabled = true;

    friend class VulkanGraphBindings;
};

// ============================================================================
// Render Pass Data
// ============================================================================

/**
 * @brief Internal data structure for a render pass
 */
struct VulkanGraphPassBinding
{
    bool skipCallbackWhenRendererListsEmpty = false;
    std::vector<ResourceHandle> rendererListInputs;

    // Native encoder bindings for the shared raster pass.
    VulkanRasterPass rasterPass;
};

/**
 * @brief Internal data structure for a resource
 */
using ::infernux::SampledTransientTexture;

struct VulkanGraphResourceBinding
{
    VkImage externalImage = VK_NULL_HANDLE;
    VkImageView externalView = VK_NULL_HANDLE;
    rhi::TextureViewHandle rhiView;
    rhi::TextureHandle rhiTexture;
    VkBuffer nativeBuffer = VK_NULL_HANDLE;
    // Physical transient owners borrow the program's handle. Imports and
    // logical aliases have their own non-owning RHI registrations.
    rhi::BufferHandle rhiBuffer;
    uint32_t bufferImportCount = 0;
    const RendererList *externalRendererList = nullptr;

};

// ============================================================================
// Render Graph
// ============================================================================

/**
 * @brief Execute callback type for passes
 */
using PassExecuteCallback = std::function<void(RenderContext &)>;

/**
 * @brief Setup callback type for passes
 */
using PassSetupCallback = std::function<PassExecuteCallback(PassBuilder &)>;
using ComputeWorkSetupCallback = std::function<rhi::ComputePassExecuteCallback(PassBuilder &)>;
using RecordedPassSetupCallback = std::function<std::function<void(const rhi::CommandEncoder &)>(PassBuilder &)>;

/// Native resource bindings, pass construction and observation hooks for an RHI graph.
class VulkanGraphBindings
{
  public:
#if INFERNUX_FRAME_PROFILE
    struct ExecuteProfileSnapshot
    {
        double barrierMs = 0.0;
        double beginPassMs = 0.0;
        double callbackMs = 0.0;
        double endPassMs = 0.0;
        uint64_t executeCalls = 0;
        uint64_t passCount = 0;
        uint64_t graphicsPassCount = 0;
        uint64_t computePassCount = 0;
        uint64_t barrierCallCount = 0;
        uint64_t rhiPipelineBinds = 0;
        uint64_t rhiPipelineBindSkips = 0;
        uint64_t rhiGroupBinds = 0;
        uint64_t rhiGroupBindSkips = 0;
    };

    struct PassCallbackProfileEntry
    {
        std::string name;
        double totalMs = 0.0;
        uint64_t calls = 0;
    };
#endif

    struct ViewPassProfileEntry
    {
        rhi::RenderViewId view = rhi::InvalidRenderViewId;
        uint32_t pass = 0;
        std::string name;
        double recordMs = 0.0;
        double barrierMs = 0.0;
        double callbackMs = 0.0;
        uint64_t calls = 0;
        uint64_t gpuRegions = 0;
        uint64_t gpuNotSampled = 0;
        uint64_t gpuSamples = 0;
        double gpuMs = 0.0;
    };

#if INFERNUX_FRAME_PROFILE
    struct ParticlePassProfileEntry
    {
        std::string name;
        uint64_t passCalls = 0;
        uint64_t dispatchCalls = 0;
        uint64_t directDispatchCalls = 0;
        uint64_t indirectDispatchCalls = 0;
        uint64_t workgroups = 0;
        uint64_t inputCount = 0;
        uint64_t barrierPhases = 0;
        uint64_t drawCalls = 0;
        uint64_t indirectDrawCalls = 0;
    };
#endif

    // The RHI graph owns the program and outlives this resource and command adapter.
    INFERNUX_VULKAN_BACKEND_API explicit VulkanGraphBindings(RhiRenderGraphProgram &program);
    INFERNUX_VULKAN_BACKEND_API ~VulkanGraphBindings();

    // Non-copyable, movable
    VulkanGraphBindings(const VulkanGraphBindings &) = delete;
    VulkanGraphBindings &operator=(const VulkanGraphBindings &) = delete;
    INFERNUX_VULKAN_BACKEND_API VulkanGraphBindings(VulkanGraphBindings &&other) noexcept;
    INFERNUX_VULKAN_BACKEND_API VulkanGraphBindings &operator=(VulkanGraphBindings &&other) noexcept;

    // ========================================================================
    // Initialization
    // ========================================================================

    /**
     * @brief Initialize the render graph
     *
     * @param context Device context for Vulkan access
     * @param pipelineManager Pipeline manager for render pass creation
     */
    INFERNUX_VULKAN_BACKEND_API void Initialize(VkDeviceContext *context, GpuRetirementQueue *deletionQueue = nullptr,
                                                const VulkanQueueManager *queueManager = nullptr);

    /// Native queue identity is copied into the graph and remains stable for a
    /// compiled generation. Backends may replace it before Compile after a
    /// device/queue topology change.
    INFERNUX_VULKAN_BACKEND_API void
    SetQueueTopology(const std::array<NativeQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)> &topology);

    INFERNUX_VULKAN_BACKEND_API void SetRenderView(const rhi::RenderViewContext &view);
    [[nodiscard]] rhi::DeviceId GetDeviceId() const noexcept
    {
        return m_deviceId;
    }
    [[nodiscard]] rhi::RenderViewId GetRenderViewId() const noexcept
    {
        return m_renderViewId;
    }

    /**
     * @brief Reset the graph for a new frame
     *
     * Clears all passes and transient resources.
     */
    INFERNUX_VULKAN_BACKEND_API void Reset();

    /// Take only reusable graphics images from a graph being replaced at an
    /// idle scene boundary. This graph must already be initialized on the same
    /// device/graphics lane and have no resources. Resets the previous graph,
    /// invalidating its handles and callbacks; logical identities are not moved.
    /// Unclaimed images follow the existing Compile/Destroy retirement path.
    INFERNUX_VULKAN_BACKEND_API void TakeReusableImagesFrom(VulkanGraphBindings &previous);

    /**
     * @brief Cleanup all resources
     */
    INFERNUX_VULKAN_BACKEND_API void Destroy();

    // ========================================================================
    // Graph Building
    // ========================================================================

    /**
     * @brief Add a render pass to the graph
     *
     * @param name Pass name for debugging
     * @param setup Setup callback that configures resources and returns execute callback
     * @return Pass handle
     */
    INFERNUX_VULKAN_BACKEND_API PassHandle AddPass(const std::string &name, PassSetupCallback setup);

    /// Add a compute pass. It records commands outside a Vulkan render pass.
    INFERNUX_VULKAN_BACKEND_API PassHandle AddComputePass(const std::string &name, PassSetupCallback setup);

    /// A typed buffer-compute callback can be recorded by Graphics or the shared
    /// RHI compute queue. It has no native command-buffer or graphics methods.
    INFERNUX_VULKAN_BACKEND_API PassHandle AddComputeWorkPass(const std::string &name, ComputeWorkSetupCallback setup);
    /// Declare dependencies here and give the shared command encoder responsibility for opening passes.
    INFERNUX_VULKAN_BACKEND_API PassHandle AddRecordedPass(const std::string &name, RecordedPassSetupCallback setup);

    /// Start a new native submission before this pass even when its queue and
    /// domain match the previous pass. Used for explicit async phase joins.
    INFERNUX_VULKAN_BACKEND_API void SetSubmissionBoundaryBefore(PassHandle pass);

    /// Require `later` to run after `earlier` even when they do not share a
    /// resource version. Do not use this to force a global sim-before-export
    /// cut across particle graphs: versioned spawn-domain writes already
    /// serialize Rendering before a sibling Init, and a complete bipartite
    /// Update→RenderReset cut closes a cycle once two multi-emitter graphs
    /// compile together.
    INFERNUX_VULKAN_BACKEND_API void AddPassDependency(PassHandle later, PassHandle earlier);

    /**
     * @brief Add a transfer pass to the graph (copy/blit operations, no render pass)
     */
    INFERNUX_VULKAN_BACKEND_API PassHandle AddTransferPass(const std::string &name, PassSetupCallback setup);

    /// Add a final presentation/export pass outside a Vulkan render pass.
    INFERNUX_VULKAN_BACKEND_API PassHandle AddPresentPass(const std::string &name, PassSetupCallback setup);

    /**
     * @brief Set the backbuffer (swapchain image) for this frame
     */
    INFERNUX_VULKAN_BACKEND_API ResourceHandle
    SetBackbuffer(VkImage image, VkImageView view, VkFormat format, uint32_t width, uint32_t height,
                  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                  rhi::TextureLayout initialLayout = rhi::TextureLayout::Automatic);

    /**
     * @brief Import an external texture as an MSAA resolve target
     */
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportResolveTarget(VkImage image, VkImageView view, VkFormat format,
                                                                   uint32_t width, uint32_t height);

    /// Import a persistent texture owned outside the graph.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportTexture(const std::string &name, VkImage image, VkImageView view,
                                                             VkFormat format, uint32_t width, uint32_t height,
                                                             VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                                             uint32_t depth = 1, bool isVolume = false);

    /// Import a persistent RHI texture while preserving its queue-sharing contract.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportTexture(const std::string &name, rhi::TextureHandle texture,
                                                             rhi::TextureViewHandle view, VkFormat format,
                                                             uint32_t width, uint32_t height,
                                                             VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                                             uint32_t depth = 1, bool isVolume = false);

    struct RenderTextureResources
    {
        ResourceHandle color;
        ResourceHandle depth;
        ResourceHandle resolve; // Invalid for single-sample targets; sample color directly.
    };
    /// Borrow one complete persistent allocation generation. Graph versions
    /// describe pass writes; they do not replace the owner's resize revision.
    /// Reimporting a generation returns the latest declared versions of the
    /// same attachments, rather than creating aliases with unrelated hazards.
    INFERNUX_VULKAN_BACKEND_API RenderTextureResources
    ImportRenderTexture(const std::string &name, const std::shared_ptr<const rhi::RenderTextureGeneration> &generation);

    /// Select an already imported color attachment as this graph's output.
    INFERNUX_VULKAN_BACKEND_API void SetBackbuffer(ResourceHandle color);

    /// Rebind an imported texture to another image with the same description.
    bool UpdateImportedTexture(ResourceHandle handle, VkImage image, VkImageView view);
    /// Rebind a single-sample persistent color slot without changing its graph
    /// identity or attachment contract (e.g. a history ping-pong).
    INFERNUX_VULKAN_BACKEND_API void
    UpdateImportedRenderTextureColor(ResourceHandle handle,
                                     const std::shared_ptr<const rhi::RenderTextureGeneration> &generation);

    INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportBuffer(const std::string &name, rhi::BufferHandle buffer,
                                                            uint64_t size, bool graphLocal = false);
    struct ImportedBufferBinding
    {
        ResourceHandle resource;
        rhi::BufferHandle source;
        rhi::QueueRole writer;
        bool graphLocal;
    };
    /// Update physical storage before recording when the compiled alias, layout
    /// and ownership contracts still hold. Supply every import of a replaced slot.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool
    RebindImportedBuffers(const std::vector<ImportedBufferBinding> &bindings);

    /// Rotate all imports of a same-description persistent allocation.
    /// Attachment bindings/owners change; pass and resource identities do not.
    INFERNUX_VULKAN_BACKEND_API void
    RebindRenderTextureGeneration(const std::shared_ptr<const rhi::RenderTextureGeneration> &previous,
                                  const std::shared_ptr<const rhi::RenderTextureGeneration> &next);

    /// Import a stable host-side renderer list object. Its contents may change every frame.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle ImportRendererList(const std::string &name,
                                                                  const RendererList *rendererList);

    /**
     * @brief Override the initial tracked state of an imported/external resource.
     *
     * External resources can be transitioned outside the graph recording
     * (for example by post-scene callbacks or explicit resolve barriers).
     * Call this before Execute() to keep the tracked oldLayout aligned with
     * the real Vulkan image layout at frame start.
     * A host-initialized buffer has no prior device owner unless one is supplied.
     */
    INFERNUX_VULKAN_BACKEND_API void SetResourceInitialState(ResourceHandle handle, rhi::TextureLayout layout,
                                                             rhi::Access accessMask, rhi::PipelineStage stages,
                                                             rhi::QueueRole ownerQueue = rhi::QueueRole::Count);

    /**
     * @brief Mark a resource as the final output
     */
    INFERNUX_VULKAN_BACKEND_API void SetOutput(ResourceHandle handle);

#if INFERNUX_FRAME_PROFILE
    INFERNUX_VULKAN_BACKEND_API static ExecuteProfileSnapshot GetExecuteProfileSnapshot();
    INFERNUX_VULKAN_BACKEND_API static std::vector<PassCallbackProfileEntry> GetTopCallbackProfiles(size_t maxEntries);
    INFERNUX_VULKAN_BACKEND_API static PassCallbackProfileEntry GetCallbackProfile(std::string_view name);
    INFERNUX_VULKAN_BACKEND_API static std::vector<ViewPassProfileEntry> GetViewPassProfiles();
    INFERNUX_VULKAN_BACKEND_API static void AccumulateGpuTimes(const rhi::GpuTimestampFrame &frame);
    INFERNUX_VULKAN_BACKEND_API static std::vector<ParticlePassProfileEntry> GetParticlePassProfiles(size_t maxEntries);
    INFERNUX_VULKAN_BACKEND_API static void ResetExecuteProfileSnapshot();
#endif

    /**
     * @brief Pre-register a transient texture resource before passes are added.
     *
     * This allocates a real VulkanGraphResourceBinding slot so the returned handle is
     * valid for ResolveTextureView() after Compile().  The texture will be
     * allocated during Compile()'s AllocateResources() phase.
     *
     * @param name       Debug name for the resource
     * @param width      Texture width
     * @param height     Texture height
     * @param format     Vulkan format
     * @param samples    MSAA sample count
     * @param isTransient Transient usage hint; graph-owned storage remains independent
     * @return ResourceHandle with a valid id
     */
    INFERNUX_VULKAN_BACKEND_API ResourceHandle
    RegisterTransientTexture(const std::string &name, uint32_t width, uint32_t height, VkFormat format,
                             VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, bool isTransient = true);

    /// Pre-register a transient buffer before pass declarations reference it.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle RegisterTransientBuffer(const std::string &name, uint64_t size,
                                                                       rhi::BufferUsageFlags usage);

    // ========================================================================
    // Compilation and Execution
    // ========================================================================

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API GraphPreparedBindings PrepareCompilation();
    [[nodiscard]] ResourceHandle CompilationOutput() const noexcept
    {
        return m_output.IsValid() ? m_output : m_backbuffer;
    }

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API GraphQueueResourceBinding ResolveQueueResourceBinding(uint32_t id) const;

    /// Initialize resident sampled color and attachment layouts before graph work.
    /// The frame shares this list across views and publishes it after submission.
    INFERNUX_VULKAN_BACKEND_API void
    CollectPersistentImageInitializations(rhi::RenderTextureInitializations &images) const;

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool
    HasExternalQueueOwnershipReleases(rhi::QueueRole sourceQueue) const noexcept;

    // ========================================================================
    // Per-Frame Clear Value Updates (no rebuild/recompile needed)
    // ========================================================================

    /**
     * @brief Update a pass's clear color without rebuilding the graph.
     *
     * The render pass keeps its existing load operation.
     *
     * @param passName Target pass name
     * @param r, g, b, a Clear color components
     * @return true if the pass was found and updated
     */
    INFERNUX_VULKAN_BACKEND_API bool UpdatePassClearColor(const std::string &passName, float r, float g, float b,
                                                          float a);

    /**
     * @brief Update a pass's clear depth value without rebuilding the graph.
     *
     * @param passName  Name of the target pass
     * @param depth     New depth clear value
     * @param stencil   New stencil clear value
     * @return true if the pass was found and updated
     */
    bool UpdatePassClearDepth(const std::string &passName, float depth, uint32_t stencil = 0);

    // ========================================================================
    // Debug / Visualization
    // ========================================================================

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool HasLiveWriteToImage(VkImage image) const noexcept;

    /// Actual access stages of live passes for an imported buffer. The compiler
    /// excludes culled passes and graph-only version dependencies.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::PipelineStage
    GetImportedBufferAccessStages(rhi::BufferHandle buffer,
                                  rhi::QueueRole queue = rhi::QueueRole::Count) const noexcept;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::PipelineStage
    GetImportedBufferBatchAccessStages(rhi::BufferHandle buffer, uint32_t batch) const noexcept;

    /**
     * @brief Get resource count
     */
    [[nodiscard]] size_t GetResourceCount() const
    {
        return m_resourceBindings.size();
    }

    [[nodiscard]] RenderGraphScopeId GetIdentityScope() const noexcept
    {
        return m_program ? m_program->ResourceVersions().Scope() : RenderGraphScopeId{};
    }

    [[nodiscard]] bool Owns(ResourceHandle handle) const noexcept
    {
        return m_program && m_program->ResourceVersions().Owns(handle);
    }

    [[nodiscard]] bool Owns(PassHandle handle) const noexcept
    {
        return handle.IsValid() && handle.scope == GetIdentityScope();
    }

    // ========================================================================
    // Resource Resolution (for RenderContext)
    // ========================================================================

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API VkImageView ResolveTextureView(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::TextureViewHandle ResolveRhiTextureView(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::TextureHandle ResolveRhiTexture(ResourceHandle handle) const;
    /// Borrow the physical allocation of a compiled transient resource.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::shared_ptr<const SampledTransientTexture>
    AcquireSampledTransientTexture(ResourceHandle handle);
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API VkBuffer ResolveBuffer(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::BufferHandle ResolveRhiBuffer(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API const RendererList *ResolveRendererList(ResourceHandle handle) const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API uint64_t GetTransientResidentBytes() const;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API size_t GetTransientAllocationCount() const;

  private:
    // ========================================================================
    // Internal Methods
    // ========================================================================

    // PassBuilder needs access to internal methods and data
    friend class PassBuilder;
    friend class RenderContext;
    friend class GraphRecording;
    friend class GraphPassBinding;

    PassHandle AddNativePass(const std::string &name, PassType type, const PassSetupCallback &setup);

    ResourceHandle AppendResource(GraphResourceDeclaration declaration, VulkanGraphResourceBinding binding = {});
    [[nodiscard]] GraphResourceDeclaration DescribeTexture(const std::string &name, uint32_t width, uint32_t height,
                                                           VkFormat format, VkSampleCountFlagBits samples) const;

    ResourceHandle ImportBufferAlias(const std::string &name, VkBuffer buffer, VkDeviceSize size,
                                     rhi::BufferHandle source = {}, bool graphLocal = false);
    ResourceHandle ImportTextureAlias(const std::string &name, VkImage image, VkImageView view, VkFormat format,
                                      uint32_t width, uint32_t height, VkSampleCountFlagBits samples, uint32_t depth,
                                      bool isVolume, rhi::TextureHandle source);

    /// Produce the next SSA-style version for a resource write. Writes must
    /// consume the latest version; reads may keep referencing older versions.
    ResourceHandle AdvanceResourceVersion(ResourceHandle handle);

    /// @brief Allocate transient resources
    bool AllocateResources();
    [[nodiscard]] GraphTransientPlan PlanTransientResources() const;
    [[nodiscard]] uint32_t ResourceStateIndex(uint32_t resource) const;

    static VkClearColorValue EncodeClearColor(const std::array<float, 4> &color, rhi::PixelFormat format);
    void RefreshImportedAttachmentViews(uint32_t resourceId);
    void BindRenderTextureAttachment(uint32_t resourceId, GraphPersistentTextureImport binding);

#if INFERNUX_FRAME_PROFILE
    void RecordParticleDispatch(uint32_t passId, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ,
                                uint64_t inputCount, bool indirect);
#endif

    /// @brief Free transient resources
    void FreeResources();

    /// Reset() keeps graph-owned images whose last use was on the graphics
    /// lane; the next Compile() claims an identical image instead of holding
    /// two generations while the old one is still in flight. Unclaimed images
    /// are retired through the GPU deletion queue.
    void RetireReusableImages();
    GpuRetirementQueue *PrepareResourceRetirement(bool ownsTextures, bool ownsBuffers) const;

  private:
    VkDeviceContext *m_context = nullptr;
    rhi::DeviceId m_deviceId = rhi::InvalidDeviceId;
    rhi::RenderViewId m_renderViewId = rhi::InvalidRenderViewId;
    VulkanRhiDevice *m_rhiDevice = nullptr;
    GpuRetirementQueue *m_deletionQueue = nullptr;

    // Graph data
    std::vector<VulkanGraphPassBinding> m_passBindings;
    std::vector<VulkanGraphResourceBinding> m_resourceBindings;
    RhiRenderGraphProgram *m_program;


    // Output
    ResourceHandle m_backbuffer;
    ResourceHandle m_output;

#if INFERNUX_FRAME_PROFILE
    static ExecuteProfileSnapshot s_executeProfile; // The windows msvc will parse later. But linux gcc will not.
    inline static std::unordered_map<std::string, PassCallbackProfileEntry> s_callbackProfiles;
    inline static std::unordered_map<std::string, ViewPassProfileEntry> s_viewPassProfiles;
    inline static std::unordered_map<std::string, ParticlePassProfileEntry> s_particlePassProfiles;
#endif
};

#if INFERNUX_FRAME_PROFILE
inline VulkanGraphBindings::ExecuteProfileSnapshot VulkanGraphBindings::s_executeProfile = {};
#endif

/// Native encoder state borrowed while RhiRenderGraph replays a submission.
class GraphRecording
{
  public:
    INFERNUX_VULKAN_BACKEND_API GraphRecording(VulkanGraphBindings &graph, rhi::CommandRecordingHandle command,
                                              bool startsFrame = false);
    INFERNUX_VULKAN_BACKEND_API ~GraphRecording();
    GraphRecording(const GraphRecording &) = delete;
    GraphRecording &operator=(const GraphRecording &) = delete;

    [[nodiscard]] const rhi::CommandEncoder &Encoder() const noexcept { return m_encoder; }
    [[nodiscard]] GraphQueueResourceBinding ResolveResource(uint32_t id) const
    {
        return m_graph.ResolveQueueResourceBinding(id);
    }
    [[nodiscard]] ResolveGraphQueueBinding ResourceResolver() const
    {
        return [this](uint32_t id) { return ResolveResource(id); };
    }
    [[nodiscard]] GraphPassBinding BindPass(const GraphPassRecording &prepared);
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API GraphBatchPhaseObserver ObserveBatchPhases(uint32_t batch) const;

  private:
    friend class GraphPassBinding;

    VulkanGraphBindings &m_graph;
    RenderContext m_context;
    VulkanCommandEncoderContext m_encoding;
    rhi::CommandEncoder m_encoder;
    rhi::RenderStatistics *m_statistics = nullptr;
};

/// Supplies the native attachments and reports replay boundaries. Its
/// lifetime closes any timing region even if recording the pass throws.
class GraphPassBinding
{
  public:
    INFERNUX_VULKAN_BACKEND_API ~GraphPassBinding();
    GraphPassBinding(const GraphPassBinding &) = delete;
    GraphPassBinding &operator=(const GraphPassBinding &) = delete;

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool HasDraws() const;
    [[nodiscard]] RenderContext *Adapter() noexcept { return &m_recording.m_context; }
    [[nodiscard]] rhi::TransferCommandEncoder Transfer() noexcept { return Adapter()->GetTransferCommandEncoder(); }

    INFERNUX_VULKAN_BACKEND_API void BeginReplay(const GraphPassReplay &replay);
    INFERNUX_VULKAN_BACKEND_API void BeginBody(bool hasCommands);
    INFERNUX_VULKAN_BACKEND_API void EndBody(bool hasCommands);
    [[nodiscard]] rhi::ComputePassContext::DispatchObserver DispatchObserver()
    {
        return [this](uint32_t x, uint32_t y, uint32_t z, uint64_t count, bool indirect) {
            Adapter()->RecordComputeDispatch(x, y, z, count, indirect);
        };
    }

  private:
    friend class GraphRecording;
    INFERNUX_VULKAN_BACKEND_API GraphPassBinding(GraphRecording &recording, const GraphPassRecording &prepared);

    GraphRecording &m_recording;
    const GraphPassDeclaration &m_pass;
    const VulkanGraphPassBinding &m_binding;
    GpuTimestampQueries *m_queries = nullptr;
    rhi::TimestampRegionHandle m_region;
    bool m_raster = false;
    // Preserve the layout across consumers that specialize profiling flags.
    VulkanGraphBindings::ViewPassProfileEntry *m_profile = nullptr;
    std::chrono::steady_clock::time_point m_recordStart, m_rasterBoundary, m_callbackStart;
    double m_barrierMs = 0.0;
};

inline GraphPassBinding GraphRecording::BindPass(const GraphPassRecording &prepared)
{
    return GraphPassBinding(*this, prepared);
}

} // namespace vk
} // namespace infernux
