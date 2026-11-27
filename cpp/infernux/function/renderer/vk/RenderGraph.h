/**
 * @file RenderGraph.h
 * @brief Frame graph / Render graph system for modern rendering architecture
 *
 * The RenderGraph provides a declarative way to describe the rendering pipeline.
 * It enables:
 * - Automatic resource barrier management
 * - Render pass optimization and merging
 * - Resource lifetime tracking and transient resource allocation
 * - Easy visualization of the rendering pipeline
 * - Future: Python layer configuration for dynamic pipeline modification
 *
 * Architecture Notes:
 * - Resources are virtual handles that get resolved to actual GPU resources at execution
 * - Passes are recorded first, then compiled to optimize barriers and resource usage
 * - Designed for easy extension with pybind11 for Python layer control
 *
 * Usage:
 *   RenderGraph graph;
 *
 *   // Define passes
 *   auto gbufferPass = graph.AddPass("GBuffer", [&](PassBuilder& builder) {
 *       auto albedo = builder.CreateTexture("Albedo", width, height, format);
 *       auto depth = builder.CreateDepthStencil("Depth", width, height);
 *       builder.WriteColor(albedo);
 *       builder.WriteDepth(depth);
 *       return [=](RenderContext& ctx) {
 *           // Render geometry
 *       };
 *   });
 *
 *   auto lightingPass = graph.AddPass("Lighting", [&](PassBuilder& builder) {
 *       builder.Read(gbufferAlbedo);
 *       builder.Read(gbufferDepth);
 *       builder.WriteColor(backbuffer);
 *       return [=](RenderContext& ctx) {
 *           // Apply lighting
 *       };
 *   });
 *
 *   graph.Compile();
 *   graph.Execute(commandBuffer);
 */

#pragma once

#include "VulkanBackendApi.h"

#include "VkTypes.h"
#include "VulkanRhiDevice.h"
#include <array>
#include <function/renderer/ProfileConfig.h>
#include <function/renderer/RenderGraphIdentity.h>
#include <function/renderer/RenderGraphSchedule.h>
#include <function/renderer/RendererList.h>
#include <function/renderer/rhi/ComputePassContext.h>
#include <function/renderer/rhi/GpuRetirementQueue.h>
#include <function/renderer/rhi/RenderSubmissionPlan.h>
#include <function/renderer/rhi/RenderViewContext.h>
#include <function/renderer/rhi/RhiComputeQueue.h>
#include <function/renderer/rhi/RhiDescriptors.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/rhi/RhiSubmission.h>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <vk_mem_alloc.h>

namespace infernux
{
namespace vk
{

// Forward declarations
class VkDeviceContext;
class VulkanQueueManager;
class RenderGraph;
class RenderPass;
class PassBuilder;
class RenderContext;

// ============================================================================
// Resource Handles
// ============================================================================

/**
 * @brief Resource type enumeration
 */
enum class ResourceType
{
    Buffer,
    Texture2D,
    Texture3D,
    TextureCube,
    DepthStencil,
    RendererList,
};

/**
 * @brief Resource usage flags for a pass
 */
enum class ResourceUsage
{
    None = 0,
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    ColorOutput = 1 << 2,
    DepthOutput = 1 << 3,
    ShaderRead = 1 << 4,
    Transfer = 1 << 5,
    DepthRead = 1 << 6, ///< Read-only depth attachment (depth testing without writing)
    IndirectArgument = 1 << 7,
    VersionDependency = 1 << 8, ///< Graph ordering only; emits no backend access or barrier
    Present = 1 << 9,           ///< Final presentation/export read
    RendererListRead = 1 << 10, ///< Host-side renderer list consumed by a raster callback
    Storage = 1 << 11,          ///< Storage image/buffer access in GENERAL layout
    Discard = 1 << 12,          ///< The transfer replaces the entire resource
};

inline ResourceUsage operator|(ResourceUsage a, ResourceUsage b)
{
    return static_cast<ResourceUsage>(static_cast<int>(a) | static_cast<int>(b));
}

inline ResourceUsage operator&(ResourceUsage a, ResourceUsage b)
{
    return static_cast<ResourceUsage>(static_cast<int>(a) & static_cast<int>(b));
}

using ResourceHandle = GraphResourceHandle;
using ResourceHandleHash = GraphResourceHandleHash;

/**
 * @brief Description of a virtual texture resource
 */
struct TextureDesc
{
    std::string name;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool isTransient = true;
};

// ============================================================================
// Pass Definitions
// ============================================================================

using PassHandle = GraphPassHandle;
using PassHandleHash = GraphPassHandleHash;

struct ComputeRegionHandle
{
    RenderGraphScopeId scope;
    uint32_t id = UINT32_MAX;
};

/**
 * @brief Pass type enumeration
 */
enum class PassType
{
    Graphics, ///< Regular graphics pass with render targets
    Compute,  ///< Compute dispatch without a render pass
    Transfer, ///< Resource copy/transfer pass
    Present   ///< Final present pass
};

using PassCullReason = GraphPassRetention;

struct PassCompileInfo
{
    std::string name;
    PassType type = PassType::Graphics;
    bool culled = true;
    PassCullReason reason = PassCullReason::Unreachable;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    rhi::QueueRole queue = rhi::QueueRole::Graphics;
    rhi::SubmissionDomain submissionDomain = rhi::SubmissionDomain::Frame;
    rhi::RenderViewId view = rhi::InvalidRenderViewId;
};

/// Attachment contract produced by RenderGraph compilation.
struct PassRenderingContract
{
    bool found = false;
    bool culled = true;
    bool depthReadOnly = false;
    ResourceHandle depthAttachment;
    rhi::GraphicsRenderingSignature attachments;
};

/**
 * @brief Configuration for a render pass
 */
struct PassConfig
{
    std::string name;
    PassType type = PassType::Graphics;
    rhi::PipelineStage stageMask = rhi::PipelineStage::AllGraphics;
};

/**
 * @brief Resource access record for dependency tracking
 */
struct ResourceAccess
{
    ResourceHandle handle;
    ResourceUsage usage = ResourceUsage::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    rhi::Access access = rhi::Access::None;
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
};

// ============================================================================
// Resource state and layout tracking
// ============================================================================

/**
 * @brief Tracks the backend-neutral state of a resource after each pass
 *
 * Used for precise barrier insertion: knowing the old layout, access mask,
 * and pipeline stages allow the active RHI backend to generate precise barriers.
 */
struct ResourceState
{
    rhi::TextureLayout layout = rhi::TextureLayout::Undefined;
    rhi::Access accessMask = rhi::Access::None;
    rhi::PipelineStage stages = rhi::PipelineStage::None;
    uint32_t writerPassId = UINT32_MAX; ///< Pass that last wrote/used this resource
    rhi::QueueRole queue = rhi::QueueRole::Count;
    uint32_t queueFamily = VK_QUEUE_FAMILY_IGNORED;
    uint32_t nativeQueueLane = UINT32_MAX;
    rhi::Access visibleReadAccess = rhi::Access::None;
    rhi::PipelineStage visibleReadStages = rhi::PipelineStage::None;
};

struct NativeQueueBinding
{
    uint32_t family = VK_QUEUE_FAMILY_IGNORED;
    uint32_t lane = UINT32_MAX;

    [[nodiscard]] bool IsValid() const noexcept
    {
        return family != VK_QUEUE_FAMILY_IGNORED && lane != UINT32_MAX;
    }

    friend bool operator==(const NativeQueueBinding &left, const NativeQueueBinding &right) noexcept
    {
        return left.family == right.family && left.lane == right.lane;
    }

    friend bool operator!=(const NativeQueueBinding &left, const NativeQueueBinding &right) noexcept
    {
        return !(left == right);
    }
};

struct QueueOwnershipTransferInfo
{
    uint32_t resourceId = UINT32_MAX;
    uint32_t sourcePass = UINT32_MAX;
    uint32_t targetPass = UINT32_MAX;
    uint32_t sourceBatch = rhi::InvalidSubmissionBatchIndex;
    uint32_t targetBatch = rhi::InvalidSubmissionBatchIndex;
    uint32_t sourceFamily = VK_QUEUE_FAMILY_IGNORED;
    uint32_t targetFamily = VK_QUEUE_FAMILY_IGNORED;
};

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
    RenderContext(VkCommandBuffer cmdBuffer, RenderGraph *graph);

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
    friend class RenderGraph;

    void InvalidateRhiBindingState() noexcept
    {
        m_graphicsCommandContext.ResetBindingState();
        m_computeCommandContext.ResetBindingState();
    }

    VkCommandBuffer m_cmdBuffer;
    RenderGraph *m_graph;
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
    PassBuilder(RenderGraph *graph, uint32_t passId);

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

    /// Write a storage buffer from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteStorageBuffer(ResourceHandle handle);

    /// Write a storage texture from a compute shader.
    INFERNUX_VULKAN_BACKEND_API ResourceHandle WriteStorageTexture(ResourceHandle handle);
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
    INFERNUX_VULKAN_BACKEND_API void SetExecutionTiming(std::function<void(VkCommandBuffer, bool)> timing);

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
    INFERNUX_VULKAN_BACKEND_API void SetClearDepth(float depth, uint32_t stencil = 0);

  private:
    ResourceHandle AddBufferRead(ResourceHandle handle, ResourceUsage usage, rhi::PipelineStage stages,
                                 rhi::Access access);
    void PreservePreviousVersion(ResourceHandle handle);
    RenderGraph *m_graph;
    uint32_t m_passId;
    bool m_depthTestEnabled = true;

    friend class RenderGraph;
};

// ============================================================================
// Render Pass Data
// ============================================================================

/**
 * @brief Internal data structure for a render pass
 */
struct RenderPassData
{
    std::string name;
    uint32_t id = 0;
    PassType type = PassType::Graphics;
    rhi::DeviceId device = rhi::InvalidDeviceId;
    rhi::QueueRole queue = rhi::QueueRole::Graphics;
    rhi::SubmissionDomain submissionDomain = rhi::SubmissionDomain::Frame;
    rhi::RenderViewId view = rhi::InvalidRenderViewId;
    bool forceSubmissionBoundary = false;

    // Resource accesses
    std::vector<ResourceAccess> reads;
    std::vector<ResourceAccess> writes;

    // Color/depth outputs
    std::vector<ResourceHandle> colorOutputs;
    ResourceHandle depthOutput;
    ResourceHandle depthInput;    ///< Read-only depth attachment shared from an earlier pass
    ResourceHandle resolveOutput; // MSAA resolve target (1x)

    // Render area
    VkExtent2D renderArea{0, 0};

    // Clear values
    VkClearColorValue clearColor = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkClearDepthStencilValue clearDepth = {0.0f, 0};
    bool clearColorEnabled = false;
    bool clearDepthEnabled = false;
    bool hasResolveAttachment = false; // True when MSAA resolve is used
    rhi::GraphicsRenderingSignature renderingSignature;
    bool hasSideEffect = false;
    bool skipCallbackWhenRendererListsEmpty = false;
    std::function<bool()> drawCondition;
    std::function<bool()> executionGate;
    std::function<void(VkCommandBuffer, bool)> executionTiming;
    std::vector<ResourceHandle> rendererListInputs;

    // Execute callback
    std::variant<std::function<void(RenderContext &)>, rhi::ComputePassExecuteCallback> executeCallback;

    // Dependency tracking
    std::vector<uint32_t> dependsOn;
    uint32_t refCount = 0;
    bool culled = false;
    PassCullReason cullReason = PassCullReason::Unreachable;

    // Execution data derived from the pass declarations during Compile.
    std::vector<ResourceAccess> barrierReads;
    bool splitReadWriteBarriers = false;
    VulkanRasterPass rasterPass;
    VkViewport cachedViewport{};
    VkRect2D cachedScissor{};
};

/**
 * @brief Internal data structure for a resource
 */
struct SampledTransientTexture
{
    rhi::TextureViewHandle view;
    rhi::SamplerHandle sampler;
    rhi::PixelFormat format;
    rhi::SampleCount samples;
    bool storage;
    std::array<uint32_t, 3> extent;
};

struct ResourceData
{
    std::string name;
    ResourceType type = ResourceType::Texture2D;
    rhi::DeviceId ownerDevice = rhi::InvalidDeviceId;

    // Texture info
    TextureDesc textureDesc;

    // Buffer info
    rhi::BufferDesc bufferDesc;

    // External resource (imported)
    bool isExternal = false;
    bool graphLocalBuffer = false;
    bool concurrentQueueSharing = false;
    VkImage externalImage = VK_NULL_HANDLE;
    VkImageView externalView = VK_NULL_HANDLE;
    struct AttachmentBinding
    {
        enum class Kind
        {
            Color,
            Resolve,
            Depth
        };
        uint32_t passId;
        uint32_t colorIndex;
        Kind kind;
    };
    // Compile-time reverse references; imported image swaps update only the
    // attachment slots that consume this resource, not the whole graph.
    std::vector<AttachmentBinding> attachmentBindings;
    rhi::TextureViewHandle rhiView;
    rhi::TextureHandle rhiTexture;
    VkBuffer nativeBuffer = VK_NULL_HANDLE;
    rhi::BufferHandle rhiBuffer;
    uint32_t bufferImportCount = 0;
    rhi::PipelineStage bufferAccessStages = rhi::PipelineStage::None;
    std::array<rhi::PipelineStage, static_cast<size_t>(rhi::QueueRole::Count)> bufferQueueAccessStages{};
    const RendererList *externalRendererList = nullptr;
    // Imported persistent allocations stay alive for the compiled graph.
    // Reset releases the borrow through the owning RHI retirement path.
    std::shared_ptr<const rhi::RenderTextureGeneration> externalOwner;

    // Only the physical owner holds the native allocation.
    VulkanRhiDevice::TextureAllocation transientTexture;
    std::shared_ptr<const SampledTransientTexture> sampledTransient;
    VkImageUsageFlags allocatedUsage = 0;
    uint32_t transientOwner = UINT32_MAX;

    // Lifetime tracking
    uint32_t firstPass = UINT32_MAX;
    uint32_t lastPass = 0;
    uint32_t refCount = 0;
    rhi::TextureUsageFlags textureAccessUsage = rhi::TextureUsageFlags::None;

    // Layout state tracking
    VkImageLayout currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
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

/**
 * @brief Main render graph class
 *
 * Manages the entire frame rendering pipeline with automatic
 * resource management and barrier handling.
 */
class RenderGraph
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

    INFERNUX_VULKAN_BACKEND_API RenderGraph();
    INFERNUX_VULKAN_BACKEND_API ~RenderGraph();

    // Non-copyable, movable
    RenderGraph(const RenderGraph &) = delete;
    RenderGraph &operator=(const RenderGraph &) = delete;
    INFERNUX_VULKAN_BACKEND_API RenderGraph(RenderGraph &&other) noexcept;
    INFERNUX_VULKAN_BACKEND_API RenderGraph &operator=(RenderGraph &&other) noexcept;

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
    INFERNUX_VULKAN_BACKEND_API void TakeReusableImagesFrom(RenderGraph &previous);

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

    /// Cold-prepare a recorder for the existing ComputeQueue. The caller retains
    /// this graph/job, unchanged imports and callback bindings through its real
    /// receipt, and supplies every non-upload
    /// producer ticket. Queue admission does not run this recorder when denied.
    /// All referenced buffers must support the actual Graphics/Compute family
    /// relationship; this first adapter does not transfer exclusive ownership.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::ComputeQueue::Recorder
    PrepareComputeRegionRecorder(ComputeRegionHandle region, std::vector<rhi::SubmissionTicket> dependencies,
                                 rhi::ComputePassContext::DispatchObserver observer = {});

    /// Start a new native submission before this pass even when its queue and
    /// domain match the previous pass. Used for explicit async phase joins.
    INFERNUX_VULKAN_BACKEND_API void SetSubmissionBoundaryBefore(PassHandle pass);

    /// Declare repeatable work during preparation, before Compile(). Every
    /// written buffer must be carried explicitly: a storage write need not
    /// overwrite all elements. Actual resources remain borrowed by this graph.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API ComputeRegionHandle
    DeclareComputeRegion(const std::string &name, const std::vector<PassHandle> &passes,
                         const std::vector<ResourceHandle> &loopCarriedResources);

    /// Region facts are available after CompileExecutionOrder(); native batch
    /// boundaries are filled by Compile(). Handles follow graph moves and are
    /// invalidated by Reset()/Destroy(), like pass and resource handles.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API const rhi::CompiledComputeRegion &
    GetCompiledComputeRegion(ComputeRegionHandle region) const;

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
     * External resources can be transitioned outside RenderGraph::Execute()
     * (for example by post-scene callbacks or explicit resolve barriers).
     * Call this before Execute() to keep the tracked oldLayout aligned with
     * the real Vulkan image layout at frame start.
     */
    INFERNUX_VULKAN_BACKEND_API void SetResourceInitialState(ResourceHandle handle, rhi::TextureLayout layout,
                                                             rhi::Access accessMask, rhi::PipelineStage stages,
                                                             rhi::QueueRole ownerQueue = rhi::QueueRole::Graphics);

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
     * This allocates a real ResourceData slot so the returned handle is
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

    /**
     * @brief Compile the render graph
     *
     * This performs:
     * - Dead pass culling
     * - Resource lifetime analysis
     * - Barrier generation
     * - Render pass creation/caching
     *
     * @return true if compilation succeeded
     */
    INFERNUX_VULKAN_BACKEND_API bool Compile();

    /// Cull unused passes and produce a cycle-free execution order without
    /// allocating GPU resources. Compile() uses this as its structural step.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool CompileExecutionOrder();

    /**
     * @brief Execute the render graph
     *
     * @param commandBuffer Command buffer to record into
     */
    INFERNUX_VULKAN_BACKEND_API void Execute(VkCommandBuffer commandBuffer,
                                             rhi::QueueRole recordingQueue = rhi::QueueRole::Graphics);

    /// Record another execution into the same command buffer while preserving
    /// the resource state produced by the preceding Execute/ContinueExecution.
    /// This is required for fixed-step replay where one graph is recorded
    /// repeatedly into a single submission.
    void ContinueExecution(VkCommandBuffer commandBuffer, rhi::QueueRole recordingQueue = rhi::QueueRole::Graphics);

    /// Start one logical execution. Count selects the compiled queue batches;
    /// an explicit queue records its prefix, regions and suffix on that native
    /// queue. Resource states are seeded once, never at each region iteration.
    INFERNUX_VULKAN_BACKEND_API void BeginExecution(rhi::QueueRole recordingQueue = rhi::QueueRole::Count);

    /// Record a prepared region, retaining the preceding pass/resource states
    /// and the current execution's real recording queue. Prefix/suffix, Host
    /// receipts, completion dependencies and publication remain caller-owned.
    INFERNUX_VULKAN_BACKEND_API void RecordComputeRegion(VkCommandBuffer commandBuffer, ComputeRegionHandle region,
                                                         rhi::QueueRole actualQueue = rhi::QueueRole::Count);

    /// Initialize resident sampled color and attachment layouts before graph work.
    /// The frame shares this list across views and publishes it after submission.
    using PersistentImageInitializations = std::vector<std::shared_ptr<const rhi::RenderTextureGeneration>>;
    INFERNUX_VULKAN_BACKEND_API void
    CollectPersistentImageInitializations(PersistentImageInitializations &images) const;
    INFERNUX_VULKAN_BACKEND_API static void
    AddPersistentImageInitialization(PersistentImageInitializations &images,
                                     const std::shared_ptr<const rhi::RenderTextureGeneration> &generation);
    INFERNUX_VULKAN_BACKEND_API static void
    RecordPersistentImageInitializations(VkCommandBuffer commandBuffer, VulkanRhiDevice &device,
                                         const PersistentImageInitializations &images);
    INFERNUX_VULKAN_BACKEND_API static void
    PublishPersistentImageInitializations(const PersistentImageInitializations &images) noexcept;

    /// Record one compiler-produced submission batch into a command buffer.
    /// Batches must be recorded in SubmissionPlan order.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool
    RecordSubmissionBatch(uint32_t batchIndex, VkCommandBuffer commandBuffer,
                          rhi::QueueRole actualQueue = rhi::QueueRole::Count);

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool
    HasExternalQueueOwnershipReleases(rhi::QueueRole sourceQueue) const noexcept;
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool RecordExternalQueueOwnershipReleases(rhi::QueueRole sourceQueue,
                                                                                        VkCommandBuffer commandBuffer);

    // ========================================================================
    // Per-Frame Clear Value Updates (no rebuild/recompile needed)
    // ========================================================================

    /**
     * @brief Update a pass's clear color value without rebuilding the graph.
     *
     * Only modifies the VkClearColorValue used in VkRenderPassBeginInfo;
     * does NOT change the VkRenderPass loadOp.  Safe to call every frame.
     *
     * @param passName  Name of the target pass
     * @param r, g, b, a  New clear color components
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

    /**
     * @brief Get a text representation of the graph for debugging
     */
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::string GetDebugString() const;

    /**
     * @brief Get pass count
     */
    [[nodiscard]] size_t GetPassCount() const
    {
        return m_passes.size();
    }

    /// Passes in the compiled execution order, excluding culled passes.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<std::string> GetExecutionPassNames() const;
    [[nodiscard]] const std::vector<uint32_t> &GetExecutionOrder() const noexcept
    {
        return m_executionOrder;
    }
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API bool HasLiveWriteToImage(VkImage image) const noexcept;

    /// Declaration-order culling report for Graph Viewer and diagnostics.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API std::vector<PassCompileInfo> GetPassCompileInfos() const;

    /// Backend-neutral queue batches produced by the compiler. The plan is the
    /// authoritative input for backend command-buffer recording and submission.
    [[nodiscard]] const rhi::SubmissionPlan &GetSubmissionPlan() const noexcept
    {
        return m_submissionPlan;
    }

    /// Actual access stages of live passes for an imported buffer. The compiler
    /// excludes culled passes and graph-only version dependencies.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::PipelineStage
    GetImportedBufferAccessStages(rhi::BufferHandle buffer,
                                  rhi::QueueRole queue = rhi::QueueRole::Count) const noexcept;

    /// Cross-lane hazards against the state preceding this execution. Same
    /// native-lane reuse is ordered by the resource's ordinary pass barriers.
    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::PipelineStage
    GetPreviousExecutionWaitStages(uint32_t batchIndex) const;

    [[nodiscard]] const std::vector<QueueOwnershipTransferInfo> &GetQueueOwnershipTransfers() const noexcept
    {
        return m_queueOwnershipTransferInfos;
    }

    /**
     * @brief Get resource count
     */
    [[nodiscard]] size_t GetResourceCount() const
    {
        return m_resources.size();
    }

    [[nodiscard]] RenderGraphScopeId GetIdentityScope() const noexcept
    {
        return m_identity.Current();
    }

    [[nodiscard]] bool Owns(ResourceHandle handle) const noexcept
    {
        return handle.IsValid() && handle.scope == m_identity.Current() && handle.id < m_resources.size() &&
               handle.id < m_resourceVersions.size() && handle.version <= m_resourceVersions[handle.id];
    }

    [[nodiscard]] bool Owns(PassHandle handle) const noexcept
    {
        return handle.IsValid() && handle.scope == m_identity.Current();
    }

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API rhi::GraphicsRenderingSignature
    GetPassRenderingSignature(const std::string &passName) const noexcept;

    [[nodiscard]] INFERNUX_VULKAN_BACKEND_API PassRenderingContract
    GetPassRenderingContract(const std::string &passName) const noexcept;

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

    /// Number of rebuilds that reused dependency analysis from an identical
    /// graph structure. Native resource handles and frame bindings are never
    /// part of this cache.
    [[nodiscard]] uint64_t GetStructuralCacheHitCount() const noexcept
    {
        return m_structuralCacheHits;
    }

    [[nodiscard]] uint64_t GetStructuralCacheMissCount() const noexcept
    {
        return m_structuralCacheMisses;
    }

  private:
    // ========================================================================
    // Internal Methods
    // ========================================================================

    // PassBuilder needs access to internal methods and data
    friend class PassBuilder;
    friend class RenderContext;

    /// @brief Create a new resource entry
    ResourceHandle CreateResource(const std::string &name, ResourceType type);

    ResourceHandle ImportBufferAlias(const std::string &name, VkBuffer buffer, VkDeviceSize size,
                                     rhi::BufferHandle source = {}, bool graphLocal = false);
    ResourceHandle ImportTextureAlias(const std::string &name, VkImage image, VkImageView view, VkFormat format,
                                      uint32_t width, uint32_t height, VkSampleCountFlagBits samples, uint32_t depth,
                                      bool isVolume, rhi::TextureHandle source);

    /// Produce the next SSA-style version for a resource write. Writes must
    /// consume the latest version; reads may keep referencing older versions.
    ResourceHandle AdvanceResourceVersion(ResourceHandle handle);

    /// Compile live passes and versioned dependencies through the shared scheduler.
    bool CompileSchedule();

    /// @brief Compute resource lifetimes
    void ComputeResourceLifetimes(const std::vector<GraphSchedulePass> &inputs);

    /// Reuse or retain the backend-neutral dependency analysis for a graph
    /// structure. Per-frame values, callbacks, and native handles are excluded.
    [[nodiscard]] std::vector<uint64_t> BuildStructuralSignature() const;
    bool RestoreStructuralCompilation(const std::vector<uint64_t> &signature);
    void StoreStructuralCompilation(std::vector<uint64_t> signature);

    /// @brief Allocate transient resources
    bool AllocateResources();
    void PlanTransientAliases();
    [[nodiscard]] uint32_t ResourceStateIndex(uint32_t resource) const;

    /// Compile graphics attachment signatures and validate their contracts.
    bool CompileGraphicsAttachments();

    /// Pre-compute per-pass Dynamic Rendering attachments, viewport and scissor.
    void PrecomputeExecuteData();
    static VkClearColorValue EncodeClearColor(const VkClearColorValue &color, VkFormat format);
    void RefreshImportedAttachmentViews(uint32_t resourceId);

    /// Compile the topological pass order into device/queue/view batches.
    [[nodiscard]] bool CompileSubmissionPlan();

    [[nodiscard]] bool CompileComputeRegions();
    [[nodiscard]] bool ValidateComputeRegionOwnership() const;

    /// Compile exclusive-sharing ownership transfers between native queue
    /// families. Timeline waits alone do not transfer Vulkan ownership.
    [[nodiscard]] bool CompileQueueOwnershipTransfers();

    /// @brief Insert barriers between passes using tracked resource layouts
    /// The CPU contact graph test records these barriers without a Vulkan device.
    INFERNUX_VULKAN_BACKEND_API void InsertBarriers(VkCommandBuffer cmdBuffer, uint32_t passIndex);

    /// Emit the release half of every queue-family ownership transfer whose
    /// source work completes in this submission batch.
    void InsertQueueOwnershipReleases(VkCommandBuffer cmdBuffer, uint32_t batchIndex);

    /// Emit the accumulated resource barriers through Synchronization2.
    void IssuePipelineBarriers(VkCommandBuffer commandBuffer, VkPipelineStageFlags sourceStages,
                               VkPipelineStageFlags destinationStages, VkPipelineStageFlags localWriteStages = 0);

    /// Record an ordered set of pass ids while preserving the graph's current
    /// resource-state cursor. Used by both Execute() and batch execution.
    void RecordPasses(VkCommandBuffer commandBuffer, const std::vector<uint32_t> &passIndices,
                      rhi::QueueRole recordingQueue);

    /// Start a new graph frame without discarding the final state of graph-owned
    /// resources. External resources receive an authoritative state from their
    /// owner every frame; internal images and buffers are reused across frames
    /// and therefore need their preceding access/layout as the source scope of
    /// the next frame's first barrier.
    INFERNUX_VULKAN_BACKEND_API void PrepareExecutionResourceStates();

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
    void RetainReusableImages();
    [[nodiscard]] bool ClaimReusableImage(uint32_t resourceIndex, const VkImageCreateInfo &info);
    void RetireReusableImages();
    GpuRetirementQueue *PrepareResourceRetirement(bool ownsTextures, bool ownsBuffers) const;

    // ========================================================================
    // Layout / barrier helpers
    // ========================================================================

    /// @brief Get the effective depth handle for a pass (write takes priority over read)
    static ResourceHandle GetEffectiveDepth(const RenderPassData &pass);

  private:
    RenderGraphIdentitySource m_identity;
    VkDeviceContext *m_context = nullptr;
    rhi::DeviceId m_deviceId = rhi::InvalidDeviceId;
    rhi::RenderViewId m_renderViewId = rhi::InvalidRenderViewId;
    VulkanRhiDevice *m_rhiDevice = nullptr;
    GpuRetirementQueue *m_deletionQueue = nullptr;
    std::array<NativeQueueBinding, static_cast<size_t>(rhi::QueueRole::Count)> m_queueTopology{};

    // Graph data
    std::vector<RenderPassData> m_passes;
    std::vector<std::pair<uint32_t, uint32_t>> m_explicitPassDependencies;
    std::vector<ResourceData> m_resources;
    std::vector<uint32_t> m_resourceVersions;
    std::vector<uint32_t> m_executionOrder;
    rhi::SubmissionPlan m_submissionPlan;
    std::unordered_map<VkBuffer, uint32_t> m_importedBuffers;

    struct QueueOwnershipTransfer
    {
        QueueOwnershipTransferInfo info;
        ResourceState sourceState;
        ResourceAccess targetAccess;
        bool fromPreviousExecution = false;
    };
    [[nodiscard]] bool NeedsOwnershipRelease(uint32_t transferIndex) const noexcept;
    std::vector<QueueOwnershipTransfer> m_queueOwnershipTransfers;
    std::vector<QueueOwnershipTransferInfo> m_queueOwnershipTransferInfos;
    std::vector<std::vector<uint32_t>> m_batchOutgoingOwnershipTransfers;
    std::array<std::vector<uint32_t>, static_cast<size_t>(rhi::QueueRole::Count)> m_externalOutgoingOwnershipTransfers;

    // Output
    ResourceHandle m_backbuffer;
    ResourceHandle m_output;

    // State
    bool m_compiled = false;
    bool m_recordingSubmissionBatches = false;
    rhi::QueueRole m_immediateRecordingQueue = rhi::QueueRole::Graphics;

    struct CachedPassAnalysis
    {
        uint32_t refCount = 0;
        bool culled = true;
        PassCullReason cullReason = PassCullReason::Unreachable;
        std::vector<uint32_t> dependencies;
    };

    struct CachedResourceLifetime
    {
        uint32_t firstPass = UINT32_MAX;
        uint32_t lastPass = 0;
        uint32_t refCount = 0;
        rhi::TextureUsageFlags textureAccessUsage = rhi::TextureUsageFlags::None;
    };

    struct StructuralCompileCacheEntry
    {
        std::vector<uint64_t> signature;
        std::vector<CachedPassAnalysis> passes;
        std::vector<CachedResourceLifetime> resources;
        std::vector<uint32_t> executionOrder;
    };

    static constexpr size_t kStructuralCacheCapacity = 8;
    std::vector<StructuralCompileCacheEntry> m_structuralCompileCache;
    uint64_t m_structuralCacheHits = 0;
    uint64_t m_structuralCacheMisses = 0;

    // Per-resource layout state. External entries are reset from the owner on
    // every execution. Graph-owned entries retain their preceding final state
    // so a later in-flight frame cannot reuse them without a real dependency.
    // Flat vector indexed by resource id — O(1) lookup.
    std::vector<ResourceState> m_resourceStates;
    // Initial states set during Import/SetBackbuffer. They seed first use and
    // are reapplied to external resources at each Execute() so owner-driven
    // layout changes (e.g. ResolveSceneMsaa) do not leave stale barriers.
    std::vector<ResourceState> m_initialResourceStates;

    struct ReusableImage
    {
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mipLevels = 1;
        uint32_t arrayLayers = 1;
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
        VkImageUsageFlags usage = 0;
        uint32_t graphicsLane = UINT32_MAX;
        VulkanRhiDevice::TextureAllocation storage;
        std::shared_ptr<const SampledTransientTexture> sampledTransient;
    };
    std::vector<ReusableImage> m_reusableImages;

    // Pre-allocated scratch buffers reused every Execute() to avoid per-pass heap allocs.
    std::vector<VkImageMemoryBarrier> m_barrierScratch;
    std::vector<VkBufferMemoryBarrier> m_bufferBarrierScratch;
    std::vector<std::pair<VkPipelineStageFlags, VkPipelineStageFlags>> m_imageBarrierStages;
    std::vector<std::pair<VkPipelineStageFlags, VkPipelineStageFlags>> m_bufferBarrierStages;
    std::vector<VkImageMemoryBarrier2> m_barrier2Scratch;
    std::vector<VkBufferMemoryBarrier2> m_bufferBarrier2Scratch;
    PFN_vkCmdPipelineBarrier2 m_cmdPipelineBarrier2 = nullptr;
    PFN_vkCmdBeginRendering m_cmdBeginRendering = nullptr;
    PFN_vkCmdEndRendering m_cmdEndRendering = nullptr;

    std::vector<rhi::ComputeRegionDeclaration> m_computeRegionDeclarations;
    std::vector<rhi::CompiledComputeRegion> m_computeRegions;

#if INFERNUX_FRAME_PROFILE
    static ExecuteProfileSnapshot s_executeProfile; // The windows msvc will parse later. But linux gcc will not.
    inline static std::unordered_map<std::string, PassCallbackProfileEntry> s_callbackProfiles;
    inline static std::unordered_map<std::string, ViewPassProfileEntry> s_viewPassProfiles;
    inline static std::unordered_map<std::string, ParticlePassProfileEntry> s_particlePassProfiles;
#endif
};

#if INFERNUX_FRAME_PROFILE
inline RenderGraph::ExecuteProfileSnapshot RenderGraph::s_executeProfile = {};
#endif

} // namespace vk
} // namespace infernux
