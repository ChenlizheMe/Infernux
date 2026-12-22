#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infernux::rhi
{

enum class TextureReadbackStatus : uint8_t
{
    Pending,
    Completed,
    Failed,
    Cancelled,
};

enum class TextureReadbackOutput : uint8_t
{
    Pixels,
    Mapped,
};

/// Backend-neutral asynchronous texture readback ticket.
class TextureReadbackTicket
{
  public:
    virtual ~TextureReadbackTicket() = default;

    [[nodiscard]] virtual TextureReadbackStatus GetStatus() const noexcept = 0;
    [[nodiscard]] bool IsDone() const noexcept
    {
        return GetStatus() != TextureReadbackStatus::Pending;
    }
    [[nodiscard]] virtual uint32_t GetWidth() const noexcept = 0;
    [[nodiscard]] virtual uint32_t GetHeight() const noexcept = 0;
    [[nodiscard]] virtual uint32_t GetChannelCount() const noexcept = 0;
    [[nodiscard]] virtual const std::string &GetElementType() const noexcept = 0;
    [[nodiscard]] virtual bool IsBgra() const noexcept = 0;
    [[nodiscard]] virtual size_t GetByteSize() const noexcept = 0;
    [[nodiscard]] virtual bool IsGpuComplete() const noexcept = 0;
    [[nodiscard]] virtual size_t GetCopiedBytes() const noexcept = 0;
    [[nodiscard]] virtual size_t GetHostCapacityBytes() const noexcept = 0;
    [[nodiscard]] virtual const std::string &GetError() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<uint8_t> &GetData() const = 0;
    [[nodiscard]] virtual std::string_view GetMappedData() const = 0;
    virtual void Cancel() noexcept = 0;
};

/// Backend-neutral receipt for an offscreen graphics submission (e.g. GPU previews).
class GraphicsSubmissionReceipt
{
  public:
    virtual ~GraphicsSubmissionReceipt() = default;

    [[nodiscard]] virtual bool IsComplete() const noexcept = 0;
    [[nodiscard]] virtual uint64_t GetExecutionNanoseconds() const noexcept = 0;
    [[nodiscard]] virtual bool HasExecutionTiming() const noexcept = 0;
};

} // namespace infernux::rhi
