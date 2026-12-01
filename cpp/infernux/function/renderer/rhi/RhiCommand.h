#pragma once

#include "RhiDescriptors.h"
#include "RhiRasterPass.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>

namespace infernux::rhi
{

class GraphicsCommandEncoder
{
  public:
    struct Dispatch
    {
        void (*bindPipeline)(void *, GraphicsPipelineHandle) = nullptr;
        void (*bindGroup)(void *, GraphicsPipelineHandle, uint32_t, BindGroupHandle) = nullptr;
        void (*pushConstants)(void *, GraphicsPipelineHandle, ShaderStage, uint32_t, const void *) = nullptr;
        void (*draw)(void *, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
        void (*drawIndirect)(void *, BufferHandle, uint64_t, uint32_t, uint32_t) = nullptr;
        void (*bindVertexBuffer)(void *, uint32_t, BufferHandle, uint64_t, uint64_t) = nullptr;
        void (*bindIndexBuffer)(void *, BufferHandle, IndexFormat, uint64_t, uint64_t) = nullptr;
        void (*drawIndexed)(void *, uint32_t, uint32_t, uint32_t, int32_t, uint32_t) = nullptr;
        void (*drawIndexedIndirect)(void *, BufferHandle, uint64_t, uint32_t, uint32_t) = nullptr;
        void (*bindGroupDynamic)(void *, GraphicsPipelineHandle, uint32_t, BindGroupHandle, uint32_t) = nullptr;
        void (*setScissor)(void *, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
        void (*setViewport)(void *, float, float, float, float, float, float) = nullptr;

        [[nodiscard]] constexpr bool IsComplete() const noexcept
        {
            return bindPipeline && bindGroup && pushConstants && draw && drawIndirect && bindVertexBuffer &&
                   bindIndexBuffer && drawIndexed && drawIndexedIndirect;
        }
    };

    /// An empty encoder is only a placeholder until a backend assigns a
    /// recording encoder; recording through it is invalid.
    constexpr GraphicsCommandEncoder() noexcept = default;

    /// Contract: a recording encoder has a context and a complete dispatch
    /// table. This is checked once here, in every build configuration; the
    /// recording methods rely on it and do not re-check. The optional entries
    /// (bindGroupDynamic, setScissor, setViewport) are checked by their own methods.
    GraphicsCommandEncoder(void *context, const Dispatch *dispatch) noexcept : m_context(context), m_dispatch(dispatch)
    {
        if (context == nullptr || dispatch == nullptr || !dispatch->IsComplete())
            std::terminate();
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return m_context != nullptr && m_dispatch != nullptr;
    }

    /// Equivalent to IsValid(): a constructed encoder always has a complete
    /// table. Kept for callers that state the full graphics contract.
    [[nodiscard]] constexpr bool HasCompleteDispatch() const noexcept
    {
        return IsValid() && m_dispatch->IsComplete();
    }

    void BindPipeline(GraphicsPipelineHandle pipeline) const
    {
        m_dispatch->bindPipeline(m_context, pipeline);
    }

    void BindGroup(GraphicsPipelineHandle pipeline, uint32_t setIndex, BindGroupHandle group) const
    {
        m_dispatch->bindGroup(m_context, pipeline, setIndex, group);
    }

    /// Optional entry: only backends that provide bindGroupDynamic accept a
    /// dynamic offset; calling it on another backend violates the contract.
    void BindGroup(GraphicsPipelineHandle pipeline, uint32_t setIndex, BindGroupHandle group,
                   uint32_t dynamicOffset) const
    {
        if (m_dispatch->bindGroupDynamic == nullptr)
            std::terminate();
        m_dispatch->bindGroupDynamic(m_context, pipeline, setIndex, group, dynamicOffset);
    }

    /// Optional entry: only backends that provide setScissor accept it.
    void SetScissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height) const
    {
        if (m_dispatch->setScissor == nullptr)
            std::terminate();
        m_dispatch->setScissor(m_context, x, y, width, height);
    }

    /// Optional entry: updates the active rasterizer viewport rectangle and depth range.
    void SetViewport(float x, float y, float width, float height, float minDepth = 0.0f, float maxDepth = 1.0f) const
    {
        if (m_dispatch->setViewport == nullptr)
            std::terminate();
        m_dispatch->setViewport(m_context, x, y, width, height, minDepth, maxDepth);
    }

    /// An empty push (byteSize == 0 or no data) records nothing.
    void PushConstants(GraphicsPipelineHandle pipeline, ShaderStage stages, uint32_t byteSize, const void *data) const
    {
        if (byteSize > 0 && data)
            m_dispatch->pushConstants(m_context, pipeline, stages, byteSize, data);
    }

    void Draw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0,
              uint32_t firstInstance = 0) const
    {
        m_dispatch->draw(m_context, vertexCount, instanceCount, firstVertex, firstInstance);
    }

    /// An indirect draw without an argument buffer or with no draws records nothing.
    void DrawIndirect(BufferHandle arguments, uint64_t offset = 0, uint32_t drawCount = 1, uint32_t stride = 16) const
    {
        if (arguments.IsValid() && drawCount > 0)
            m_dispatch->drawIndirect(m_context, arguments, offset, drawCount, stride);
    }

    void BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset = 0, uint64_t byteSize = 0) const
    {
        m_dispatch->bindVertexBuffer(m_context, slot, buffer, offset, byteSize);
    }

    void BindIndexBuffer(BufferHandle buffer, IndexFormat format, uint64_t offset = 0, uint64_t byteSize = 0) const
    {
        m_dispatch->bindIndexBuffer(m_context, buffer, format, offset, byteSize);
    }

    void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1, uint32_t firstIndex = 0, int32_t baseVertex = 0,
                     uint32_t firstInstance = 0) const
    {
        m_dispatch->drawIndexed(m_context, indexCount, instanceCount, firstIndex, baseVertex, firstInstance);
    }

    void DrawIndexedIndirect(BufferHandle arguments, uint64_t offset = 0, uint32_t drawCount = 1,
                             uint32_t stride = 20) const
    {
        m_dispatch->drawIndexedIndirect(m_context, arguments, offset, drawCount, stride);
    }

  private:
    void *m_context = nullptr;
    const Dispatch *m_dispatch = nullptr;
};

class ComputeCommandEncoder
{
  public:
    struct DispatchTable
    {
        void (*bindPipeline)(void *, ComputePipelineHandle) = nullptr;
        void (*bindGroup)(void *, ComputePipelineHandle, uint32_t, BindGroupHandle) = nullptr;
        void (*pushConstants)(void *, ComputePipelineHandle, uint32_t, const void *) = nullptr;
        void (*dispatch)(void *, uint32_t, uint32_t, uint32_t) = nullptr;
        void (*dispatchIndirect)(void *, BufferHandle, uint64_t) = nullptr;
        bool (*canRecord)(void *, ComputePipelineHandle, BindGroupHandle) = nullptr;

        [[nodiscard]] constexpr bool IsComplete() const noexcept
        {
            return bindPipeline && bindGroup && pushConstants && dispatch && dispatchIndirect && canRecord;
        }
    };

    constexpr ComputeCommandEncoder() noexcept = default;
    constexpr ComputeCommandEncoder(void *context, const DispatchTable *dispatch) noexcept
        : m_context(context), m_dispatch(dispatch)
    {
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return m_context != nullptr && m_dispatch != nullptr;
    }

    [[nodiscard]] constexpr bool HasCompleteDispatch() const noexcept
    {
        return IsValid() && m_dispatch->IsComplete();
    }

    /// Check the actual recording context and the set-zero pipeline/group
    /// contract before emitting any commands. A dispatch table alone does not
    /// prove that a native command buffer or matching device exists.
    [[nodiscard]] bool CanRecord(ComputePipelineHandle pipeline, BindGroupHandle group) const
    {
        return HasCompleteDispatch() && pipeline.IsValid() && group.IsValid() &&
               m_dispatch->canRecord(m_context, pipeline, group);
    }

    void BindPipeline(ComputePipelineHandle pipeline) const
    {
        if (IsValid() && m_dispatch->bindPipeline)
            m_dispatch->bindPipeline(m_context, pipeline);
    }

    void BindGroup(ComputePipelineHandle pipeline, uint32_t setIndex, BindGroupHandle group) const
    {
        if (IsValid() && m_dispatch->bindGroup)
            m_dispatch->bindGroup(m_context, pipeline, setIndex, group);
    }

    void PushConstants(ComputePipelineHandle pipeline, uint32_t byteSize, const void *data) const
    {
        if (IsValid() && m_dispatch->pushConstants && byteSize > 0 && data)
            m_dispatch->pushConstants(m_context, pipeline, byteSize, data);
    }

    void Dispatch(uint32_t groupCountX, uint32_t groupCountY = 1, uint32_t groupCountZ = 1) const
    {
        if (IsValid() && m_dispatch->dispatch && groupCountX > 0 && groupCountY > 0 && groupCountZ > 0)
            m_dispatch->dispatch(m_context, groupCountX, groupCountY, groupCountZ);
    }

    void DispatchIndirect(BufferHandle arguments, uint64_t offset = 0) const
    {
        if (IsValid() && m_dispatch->dispatchIndirect && arguments.IsValid())
            m_dispatch->dispatchIndirect(m_context, arguments, offset);
    }

  private:
    void *m_context = nullptr;
    const DispatchTable *m_dispatch = nullptr;
};

struct BufferCopyRegion
{
    uint64_t sourceOffset = 0;
    uint64_t destinationOffset = 0;
    uint64_t byteSize = 0;
};

struct TextureCopyRegion
{
    TextureAspect aspect = TextureAspect::Color;
    uint32_t sourceMip = 0;
    uint32_t sourceLayer = 0;
    uint32_t destinationMip = 0;
    uint32_t destinationLayer = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t sourceX = 0;
    uint32_t sourceY = 0;
    uint32_t sourceZ = 0;
    uint32_t destinationX = 0;
    uint32_t destinationY = 0;
    uint32_t destinationZ = 0;
};

/// Single-aspect texels at the origin of one 2D mip/layer.
struct TextureBufferCopyRegion
{
    TextureAspect aspect = TextureAspect::Color;
    uint32_t textureMip = 0;
    uint32_t textureLayer = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t bufferOffset = 0;
    /// Zero is tightly packed. WebGPU multi-row command copies require 256-byte rows.
    uint32_t bytesPerRow = 0;
    uint32_t textureX = 0;
    uint32_t textureY = 0;

    [[nodiscard]] static constexpr uint32_t TexelBytes(PixelFormat format) noexcept
    {
        const auto layout = GetPixelFormatLayout(format);
        return layout.blockWidth == 1 && layout.blockHeight == 1 && !IsStencilFormat(format) ? layout.bytesPerBlock : 0;
    }

    [[nodiscard]] static constexpr TextureAspect AspectFor(PixelFormat format) noexcept
    {
        return IsDepthFormat(format) ? TextureAspect::Depth : TextureAspect::Color;
    }

    [[nodiscard]] static constexpr uint64_t ByteSize(PixelFormat format, uint32_t width, uint32_t height) noexcept
    {
        const auto rowBytes = uint64_t{width} * TexelBytes(format);
        return rowBytes && height <= UINT64_MAX / rowBytes ? rowBytes * height : 0;
    }

    [[nodiscard]] constexpr bool Fits(PixelFormat format, uint64_t bytes) const noexcept
    {
        auto size = ByteSize(format, width, height);
        const auto texelBytes = TexelBytes(format);
        if (size && bytesPerRow) {
            const auto rowBytes = uint64_t{width} * texelBytes;
            if (bytesPerRow < rowBytes || bytesPerRow % texelBytes != 0)
                return false;
            size = uint64_t{height - 1} * bytesPerRow + rowBytes;
        }
        return aspect == AspectFor(format) && size && size <= bytes &&
               bufferOffset % (texelBytes > 4u ? texelBytes : 4u) == 0;
    }
};

struct TextureResolveRegion
{
    TextureAspect aspect = TextureAspect::Color;
    uint32_t sourceMip = 0;
    uint32_t sourceLayer = 0;
    uint32_t destinationMip = 0;
    uint32_t destinationLayer = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
};

class TransferCommandEncoder
{
  public:
    struct DispatchTable
    {
        void (*copyBuffer)(void *, BufferHandle, BufferHandle, const BufferCopyRegion &) = nullptr;
        void (*copyTexture)(void *, TextureHandle, TextureHandle, const TextureCopyRegion &) = nullptr;
        void (*resolveTexture)(void *, TextureHandle, TextureHandle, const TextureResolveRegion &) = nullptr;
        bool (*fillBuffer)(void *, BufferHandle, uint64_t, uint64_t, uint32_t) = nullptr;
        bool (*updateBuffer)(void *, BufferHandle, uint64_t, const void *, uint64_t) = nullptr;
        bool (*copyTextureToBuffer)(void *, TextureHandle, BufferHandle, const TextureBufferCopyRegion &) = nullptr;
        bool (*copyBufferToTexture)(void *, BufferHandle, TextureHandle, const TextureBufferCopyRegion &) = nullptr;

        [[nodiscard]] constexpr bool IsComplete() const noexcept
        {
            return copyBuffer && copyTexture && resolveTexture && fillBuffer && updateBuffer && copyTextureToBuffer &&
                   copyBufferToTexture;
        }
    };

    constexpr TransferCommandEncoder() noexcept = default;
    constexpr TransferCommandEncoder(void *context, const DispatchTable *dispatch) noexcept
        : m_context(context), m_dispatch(dispatch)
    {
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return m_context != nullptr && m_dispatch != nullptr;
    }

    [[nodiscard]] constexpr bool HasCompleteDispatch() const noexcept
    {
        return IsValid() && m_dispatch->IsComplete();
    }

    void CopyBuffer(BufferHandle source, BufferHandle destination, const BufferCopyRegion &region) const
    {
        if (IsValid() && m_dispatch->copyBuffer && source.IsValid() && destination.IsValid() && region.byteSize > 0)
            m_dispatch->copyBuffer(m_context, source, destination, region);
    }

    /// Record a repeated 32-bit pattern, not a byte memset. Destination must
    /// have TransferDestination usage. Offset and size are explicit multiples
    /// of four; caller owns transfer-write barriers and completion dependencies.
    /// Returns false without recording if the encoder, handle or range is invalid.
    [[nodiscard]] bool FillBuffer(BufferHandle destination, uint64_t offset, uint64_t byteSize,
                                  uint32_t value = 0) const
    {
        return IsValid() && m_dispatch->fillBuffer && destination.IsValid() && byteSize > 0 && offset % 4 == 0 &&
               byteSize % 4 == 0 && m_dispatch->fillBuffer(m_context, destination, offset, byteSize, value);
    }

    /// Capture host bytes into this recording's immutable upload payload. The
    /// caller may change or release data immediately after successful recording.
    /// The destination changes only when the transfer executes. Callers own
    /// transfer-write barriers and completion dependencies. Requires
    /// TransferDestination usage and nonempty, four-byte-aligned ranges. Large
    /// updates require submission-owned staging storage in the native recording
    /// scope. This command must be outside a render pass.
    [[nodiscard]] bool UpdateBuffer(BufferHandle destination, uint64_t offset, const void *data,
                                    uint64_t byteSize) const
    {
        return IsValid() && m_dispatch->updateBuffer && destination.IsValid() && data && byteSize > 0 &&
               offset % 4 == 0 && byteSize % 4 == 0 &&
               m_dispatch->updateBuffer(m_context, destination, offset, data, byteSize);
    }

    void CopyTexture(TextureHandle source, TextureHandle destination, const TextureCopyRegion &region) const
    {
        if (IsValid() && m_dispatch->copyTexture && source.IsValid() && destination.IsValid() && region.width > 0 &&
            region.height > 0 && region.depth > 0)
            m_dispatch->copyTexture(m_context, source, destination, region);
    }

    /// Record image-to-buffer transfer without submission, host mapping or
    /// implicit barriers. Source requires a single-sample image with a tightly
    /// packed color or depth aspect and TransferSource usage. The buffer needs
    /// TransferDestination usage. Depth copies require a graphics queue. The caller
    /// chooses buffer memory, including explicit Readback, and owns any host
    /// visibility barrier and completion wait before mapping it.
    /// The caller owns both resources through actual GPU completion and must
    /// establish the transfer layouts/accesses outside a render pass.
    /// Returns false without recording when any resource or range is invalid.
    [[nodiscard]] bool CopyTextureToBuffer(TextureHandle source, BufferHandle destination,
                                           const TextureBufferCopyRegion &region) const
    {
        return CanCopyTextureBuffer(source, destination, region) && m_dispatch->copyTextureToBuffer &&
               m_dispatch->copyTextureToBuffer(m_context, source, destination, region);
    }

    /// Record the reverse transfer using the same texel layout. The source is
    /// TransferSource and the texture must be in its transfer-destination layout.
    [[nodiscard]] bool CopyBufferToTexture(BufferHandle source, TextureHandle destination,
                                           const TextureBufferCopyRegion &region) const
    {
        return CanCopyTextureBuffer(destination, source, region) && m_dispatch->copyBufferToTexture &&
               m_dispatch->copyBufferToTexture(m_context, source, destination, region);
    }

    void ResolveTexture(TextureHandle source, TextureHandle destination, const TextureResolveRegion &region) const
    {
        if (IsValid() && m_dispatch->resolveTexture && source.IsValid() && destination.IsValid() &&
            source != destination && region.width > 0 && region.height > 0 && region.depth > 0)
            m_dispatch->resolveTexture(m_context, source, destination, region);
    }

  private:
    [[nodiscard]] bool CanCopyTextureBuffer(TextureHandle texture, BufferHandle buffer,
                                            const TextureBufferCopyRegion &region) const noexcept
    {
        return IsValid() && texture.IsValid() && buffer.IsValid() &&
               (region.aspect == TextureAspect::Color || region.aspect == TextureAspect::Depth) && region.width > 0 &&
               region.height > 0 && region.bufferOffset % 4u == 0;
    }

    void *m_context = nullptr;
    const DispatchTable *m_dispatch = nullptr;
};

static_assert(sizeof(GraphicsCommandEncoder) == sizeof(void *) * 2);
static_assert(sizeof(ComputeCommandEncoder) == sizeof(void *) * 2);
static_assert(sizeof(TransferCommandEncoder) == sizeof(void *) * 2);

struct TextureBarrier
{
    TextureHandle texture;
    TextureAspect aspect = TextureAspect::Color;
    TextureLayout oldLayout = TextureLayout::Undefined;
    TextureLayout newLayout = TextureLayout::Undefined;
    // Acquired images can discard their old layout while still waiting at the acquire stage.
    PipelineStage srcStage = PipelineStage::None;
};

struct QueueFamilyOwnership
{
    uint32_t source = UINT32_MAX;
    uint32_t destination = UINT32_MAX;
};

struct BufferBarrier
{
    BufferHandle buffer;
    uint64_t offset = 0;
    uint64_t byteSize = ~uint64_t{0};
    Access srcAccess = Access::None;
    Access dstAccess = Access::None;
    PipelineStage srcStage = PipelineStage::None;
    PipelineStage dstStage = PipelineStage::None;
    QueueFamilyOwnership ownership;
};

struct TextureAccessBarrier
{
    TextureHandle texture;
    TextureAspect aspect = TextureAspect::Color;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    TextureLayout oldLayout = TextureLayout::Undefined;
    TextureLayout newLayout = TextureLayout::Undefined;
    Access srcAccess = Access::None;
    Access dstAccess = Access::None;
    PipelineStage srcStage = PipelineStage::None;
    PipelineStage dstStage = PipelineStage::None;
    QueueFamilyOwnership ownership;
};

/// One dependency point with explicit scopes for each resource. Backends with
/// implicit resource tracking need no native command for this dependency.
struct ResourceBarrierBatch
{
    const TextureAccessBarrier *textures = nullptr;
    uint32_t textureCount = 0;
    const BufferBarrier *buffers = nullptr;
    uint32_t bufferCount = 0;
    PipelineStage waitForLocalWork = PipelineStage::None;
};

/// Backend-neutral pass and transfer scope recorder over an active command
/// buffer or command encoder. Vulkan dynamic rendering and WebGPU pass encoders
/// implement this contract so RenderGraph, scene preparation, region copies,
/// and UI/particle passes share one unified RHI recording path.
class CommandEncoder
{
  public:
    using RasterCallback = void (*)(void *, const GraphicsCommandEncoder &);
    using ComputeCallback = void (*)(void *, const ComputeCommandEncoder &);
    using TransferCallback = void (*)(void *, const TransferCommandEncoder &);

    struct DispatchTable
    {
        void (*beginRasterPass)(void *, const RasterPassDescription &, const char *, void *,
                                RasterCallback) = nullptr;
        void (*beginComputePass)(void *, const char *, void *, ComputeCallback) = nullptr;
        void (*recordTransfer)(void *, void *, TransferCallback) = nullptr;
        void (*transitionTextures)(void *, const TextureBarrier *, uint32_t) = nullptr;
        void (*transitionBuffers)(void *, const BufferBarrier *, uint32_t) = nullptr;
        void (*requireBufferUpload)(void *, BufferHandle, PipelineStage) = nullptr;
        void (*transitionResources)(void *, const ResourceBarrierBatch &) = nullptr;
        void (*requireTextureUpload)(void *, TextureHandle) = nullptr;

        [[nodiscard]] constexpr bool IsComplete() const noexcept
        {
            return beginRasterPass && beginComputePass && recordTransfer;
        }
    };

    constexpr CommandEncoder() noexcept = default;
    CommandEncoder(void *context, const DispatchTable *dispatch) noexcept : m_context(context), m_dispatch(dispatch)
    {
        if (context == nullptr || dispatch == nullptr || !dispatch->IsComplete())
            std::terminate();
    }

    [[nodiscard]] constexpr bool IsValid() const noexcept
    {
        return m_context != nullptr && m_dispatch != nullptr;
    }

    [[nodiscard]] constexpr bool HasCompleteDispatch() const noexcept
    {
        return IsValid() && m_dispatch->IsComplete();
    }

    void TransitionTextures(const TextureBarrier *barriers, uint32_t count) const
    {
        if (count > 0 && barriers != nullptr && m_dispatch && m_dispatch->transitionTextures)
            m_dispatch->transitionTextures(m_context, barriers, count);
    }

    void TransitionBuffers(const BufferBarrier *barriers, uint32_t count) const
    {
        if (count > 0 && barriers != nullptr && m_dispatch && m_dispatch->transitionBuffers)
            m_dispatch->transitionBuffers(m_context, barriers, count);
    }

    void TransitionResources(const ResourceBarrierBatch &barriers) const
    {
        if ((barriers.textureCount || barriers.bufferCount || barriers.waitForLocalWork != PipelineStage::None) &&
            m_dispatch && m_dispatch->transitionResources)
            m_dispatch->transitionResources(m_context, barriers);
    }

    [[nodiscard]] bool UsesExplicitResourceBarriers() const noexcept
    {
        return m_dispatch && m_dispatch->transitionResources;
    }

    [[nodiscard]] bool UsesExplicitUploadWaits() const noexcept
    {
        return m_dispatch && (m_dispatch->requireBufferUpload || m_dispatch->requireTextureUpload);
    }

    /// Explicit queue backends add the accepted upload to this recording's submission waits.
    void RequireBufferUpload(BufferHandle buffer, PipelineStage stages) const
    {
        if (m_dispatch && m_dispatch->requireBufferUpload)
            m_dispatch->requireBufferUpload(m_context, buffer, stages);
    }

    /// A layout transition can run before the texture's first shader or copy access.
    void RequireTextureUpload(TextureHandle texture) const
    {
        if (m_dispatch && m_dispatch->requireTextureUpload)
            m_dispatch->requireTextureUpload(m_context, texture);
    }

    template <typename Fn>
    void RasterPass(const RasterPassDescription &description, const char *label, Fn &&callback) const
    {
        using CallablePtr = decltype(&callback);
        const auto invoke = +[](void *opaque, const GraphicsCommandEncoder &commands) {
            (*static_cast<CallablePtr>(opaque))(commands);
        };
        m_dispatch->beginRasterPass(m_context, description, label,
                                    const_cast<void *>(static_cast<const void *>(&callback)), invoke);
    }

    template <typename Fn> void ComputePass(const char *label, Fn &&callback) const
    {
        using CallablePtr = decltype(&callback);
        const auto invoke = +[](void *opaque, const ComputeCommandEncoder &commands) {
            (*static_cast<CallablePtr>(opaque))(commands);
        };
        m_dispatch->beginComputePass(m_context, label, const_cast<void *>(static_cast<const void *>(&callback)),
                                     invoke);
    }

    template <typename Fn> void Transfer(Fn &&callback) const
    {
        using CallablePtr = decltype(&callback);
        const auto invoke = +[](void *opaque, const TransferCommandEncoder &commands) {
            (*static_cast<CallablePtr>(opaque))(commands);
        };
        m_dispatch->recordTransfer(m_context, const_cast<void *>(static_cast<const void *>(&callback)), invoke);
    }

  private:
    void *m_context = nullptr;
    const DispatchTable *m_dispatch = nullptr;
};

static_assert(sizeof(CommandEncoder) == sizeof(void *) * 2);

} // namespace infernux::rhi
