#pragma once

#include "RenderCoreApi.h"
#include "RhiCommand.h"
#include "RhiComputeBuffer.h"
#include "RhiRenderTexture.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernux::rhi
{

enum class TensorDevice : uint8_t
{
    Cpu = 0,
    Gpu = 1,
};

enum class TensorDType : uint8_t
{
    Float64 = 0,
    Float32 = 1,
    TF32 = 2,
    Float16 = 3,
    BFloat16 = 4,
    FP8E4M3FN = 5,
    FP8E5M2 = 6,
    Int64 = 7,
    UInt64 = 8,
    Int32 = 9,
    UInt32 = 10,
    Int16 = 11,
    UInt16 = 12,
    Int8 = 13,
    UInt8 = 14,
    Int4 = 15,
    UInt4 = 16,
    NF4 = 17,
    Bool = 18,
    Complex64 = 19,
};

enum class TensorQuantizationScheme : uint8_t
{
    None = 0,
    PerTensor = 1,
    PerChannel = 2,
    Block = 3,
};

struct TensorQuantizationSpec
{
    TensorQuantizationScheme scheme = TensorQuantizationScheme::None;
    int32_t axis = 0;
    int32_t groupSize = 32;
    std::vector<float> scales;
    std::vector<float> zeroPoints;
    std::shared_ptr<ComputeBuffer> gpuScales;
    std::shared_ptr<ComputeBuffer> gpuZeroPoints;
};

[[nodiscard]] INFERNUX_RENDER_CORE_API uint32_t TensorDTypeBitWidth(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API bool TensorDTypeIsFloatingPoint(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API bool TensorDTypeIsSignedInteger(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API bool TensorDTypeIsUnsignedInteger(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API bool TensorDTypeIsSubByte(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API uint64_t TensorDTypeStorageBytes(TensorDType dtype, uint64_t numel);
[[nodiscard]] INFERNUX_RENDER_CORE_API const char *TensorDTypeName(TensorDType dtype) noexcept;
[[nodiscard]] INFERNUX_RENDER_CORE_API TensorDType TensorDTypeFromName(std::string_view name);
[[nodiscard]] INFERNUX_RENDER_CORE_API std::vector<int64_t> ComputeContiguousStrides(const std::vector<int64_t> &shape);

/// 64-byte cache-line-aligned CPU storage block (or zero-copy borrowed external DLPack/host owner).
class CpuTensorStorage final
{
  public:
    INFERNUX_RENDER_CORE_API explicit CpuTensorStorage(uint64_t byteSize, const void *initialData = nullptr);
    INFERNUX_RENDER_CORE_API CpuTensorStorage(void *externalData, uint64_t byteSize, bool readOnly,
                                              std::shared_ptr<void> externalOwner);
    INFERNUX_RENDER_CORE_API ~CpuTensorStorage();

    CpuTensorStorage(const CpuTensorStorage &) = delete;
    CpuTensorStorage &operator=(const CpuTensorStorage &) = delete;

    [[nodiscard]] void *Data() noexcept
    {
        return m_data;
    }
    [[nodiscard]] const void *Data() const noexcept
    {
        return m_data;
    }
    [[nodiscard]] uint64_t GetByteSize() const noexcept
    {
        return m_byteSize;
    }
    [[nodiscard]] bool IsReadOnly() const noexcept
    {
        return m_readOnly;
    }

  private:
    void *m_data = nullptr;
    uint64_t m_byteSize = 0;
    bool m_owned = false;
    bool m_readOnly = false;
    std::shared_ptr<void> m_externalOwner;
};

/// Tensor shape, strides, and dtype over host storage or an RHI compute buffer.
class TensorBuffer final : public std::enable_shared_from_this<TensorBuffer>
{
  public:
    /// Allocate a contiguous CPU TensorBuffer (supports 0-row / 0-element shapes).
    [[nodiscard]] INFERNUX_RENDER_CORE_API static std::shared_ptr<TensorBuffer>
    CreateCpu(std::vector<int64_t> shape, TensorDType dtype, const void *initialData = nullptr,
              std::optional<TensorQuantizationSpec> quantSpec = std::nullopt);

    /// Borrow external CPU memory with explicit strides and a byte offset.
    [[nodiscard]] INFERNUX_RENDER_CORE_API static std::shared_ptr<TensorBuffer>
    BorrowCpu(void *data, uint64_t totalStorageBytes, std::vector<int64_t> shape, std::vector<int64_t> strides,
              int64_t storageOffset, TensorDType dtype, bool readOnly, std::shared_ptr<void> owner,
              std::optional<TensorQuantizationSpec> quantSpec = std::nullopt);

    /// Allocate a contiguous GPU TensorBuffer on *host* (supports 0-row / 0-element shapes).
    [[nodiscard]] INFERNUX_RENDER_CORE_API static std::shared_ptr<TensorBuffer>
    CreateGpu(ComputeHost &host, std::vector<int64_t> shape, TensorDType dtype,
              std::optional<TensorQuantizationSpec> quantSpec = std::nullopt);

    /// Wrap an existing RHI ComputeBuffer with N-D strided TensorBuffer metadata.
    [[nodiscard]] INFERNUX_RENDER_CORE_API static std::shared_ptr<TensorBuffer>
    FromComputeBuffer(std::shared_ptr<ComputeBuffer> buffer, std::vector<int64_t> shape,
                      std::optional<std::vector<int64_t>> strides = std::nullopt, int64_t storageOffset = 0,
                      uint64_t baseByteOffset = 0, TensorDType dtype = TensorDType::Float32, bool readOnly = false,
                      std::optional<TensorQuantizationSpec> quantSpec = std::nullopt);

    [[nodiscard]] TensorDevice GetDevice() const noexcept
    {
        return m_device;
    }
    [[nodiscard]] TensorDType GetDType() const noexcept
    {
        return m_dtype;
    }
    [[nodiscard]] const std::vector<int64_t> &GetShape() const noexcept
    {
        return m_shape;
    }
    [[nodiscard]] const std::vector<int64_t> &GetStrides() const noexcept
    {
        return m_strides;
    }
    [[nodiscard]] size_t GetNdim() const noexcept
    {
        return m_shape.size();
    }
    [[nodiscard]] int64_t GetStorageOffset() const noexcept
    {
        return m_storageOffset;
    }
    [[nodiscard]] uint64_t GetBaseByteOffset() const noexcept
    {
        return m_baseByteOffset;
    }
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint64_t GetEffectiveByteOffset() const noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint64_t GetNumel() const noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API uint64_t GetLogicalByteSize() const noexcept;
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool IsContiguous() const noexcept;
    [[nodiscard]] bool IsReadOnly() const noexcept
    {
        return m_readOnly;
    }
    [[nodiscard]] const std::optional<TensorQuantizationSpec> &GetQuantSpec() const noexcept
    {
        return m_quantSpec;
    }
    void SetQuantSpec(std::optional<TensorQuantizationSpec> spec)
    {
        m_quantSpec = std::move(spec);
    }

    [[nodiscard]] const std::shared_ptr<CpuTensorStorage> &GetCpuStorage() const noexcept
    {
        return m_cpuStorage;
    }
    [[nodiscard]] const std::shared_ptr<ComputeBuffer> &GetGpuBuffer() const noexcept
    {
        return m_gpuBuffer;
    }
    [[nodiscard]] INFERNUX_RENDER_CORE_API void *GetCpuDataPtr();
    [[nodiscard]] INFERNUX_RENDER_CORE_API const void *GetCpuDataPtr() const;

    // Strided views
    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer>
    AsStrided(std::vector<int64_t> shape, std::vector<int64_t> strides, int64_t storageOffset) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer>
    ReshapeView(const std::vector<int64_t> &shape) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer> Transpose(int64_t dim0, int64_t dim1) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer>
    Permute(const std::vector<int64_t> &dims) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer>
    Expand(const std::vector<int64_t> &sizes) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API std::shared_ptr<TensorBuffer> Slice(int64_t dim, int64_t start, int64_t stop,
                                                                               int64_t step = 1) const;

    // GPU render texture access
    [[nodiscard]] INFERNUX_RENDER_CORE_API bool RecordCopyFromTexture(const TransferCommandEncoder &encoder,
                                                                      const RenderTexture &texture,
                                                                      uint32_t mipLevel = 0,
                                                                      uint32_t arrayLayer = 0) const;

    [[nodiscard]] INFERNUX_RENDER_CORE_API bool RecordCopyToTexture(const TransferCommandEncoder &encoder,
                                                                    const RenderTexture &texture, uint32_t mipLevel = 0,
                                                                    uint32_t arrayLayer = 0) const;

  private:
    TensorBuffer(TensorDevice device, TensorDType dtype, std::vector<int64_t> shape, std::vector<int64_t> strides,
                 int64_t storageOffset, uint64_t baseByteOffset, bool readOnly,
                 std::shared_ptr<CpuTensorStorage> cpuStorage, std::shared_ptr<ComputeBuffer> gpuBuffer,
                 std::optional<TensorQuantizationSpec> quantSpec);

    TensorDevice m_device = TensorDevice::Cpu;
    TensorDType m_dtype = TensorDType::Float32;
    std::vector<int64_t> m_shape;
    std::vector<int64_t> m_strides;
    int64_t m_storageOffset = 0;
    uint64_t m_baseByteOffset = 0;
    bool m_readOnly = false;
    std::shared_ptr<CpuTensorStorage> m_cpuStorage;
    std::shared_ptr<ComputeBuffer> m_gpuBuffer;
    std::optional<TensorQuantizationSpec> m_quantSpec;
};

} // namespace infernux::rhi
