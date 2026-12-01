#include "RhiTensorBuffer.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>

namespace infernux::rhi
{

namespace
{

constexpr size_t kCpuTensorAlignment = 64;

void *AllocateAligned64(size_t byteSize)
{
    const size_t allocSize = std::max<size_t>(1, byteSize);
    void *ptr = ::operator new(allocSize, std::align_val_t{kCpuTensorAlignment});
    std::memset(ptr, 0, allocSize);
    return ptr;
}

void FreeAligned64(void *ptr) noexcept
{
    ::operator delete(ptr, std::align_val_t{kCpuTensorAlignment});
}

void ValidateNonNegativeShape(const std::vector<int64_t> &shape)
{
    for (const int64_t d : shape) {
        if (d < 0)
            throw std::invalid_argument("TensorBuffer shape dimensions must be non-negative");
    }
}

uint64_t ComputeNumelChecked(const std::vector<int64_t> &shape)
{
    uint64_t total = 1;
    for (const int64_t d : shape) {
        if (d < 0)
            throw std::invalid_argument("TensorBuffer shape dimensions must be non-negative");
        if (d == 0)
            return 0;
        const uint64_t ud = static_cast<uint64_t>(d);
        if (total > std::numeric_limits<uint64_t>::max() / ud)
            throw std::overflow_error("TensorBuffer numel overflow");
        total *= ud;
    }
    return total;
}

void ValidateViewLayout(const std::vector<int64_t> &shape, const std::vector<int64_t> &strides, int64_t storageOffset,
                        uint64_t baseByteOffset, TensorDType dtype, uint64_t capacity)
{
    if (shape.size() != strides.size())
        throw std::invalid_argument("TensorBuffer strides rank must match shape rank");
    if (storageOffset < 0)
        throw std::invalid_argument("TensorBuffer storageOffset must be non-negative");
    if (TensorDTypeIsSubByte(dtype) && (storageOffset % 2 != 0 || strides != ComputeContiguousStrides(shape)))
        throw std::invalid_argument("A 4-bit TensorBuffer view requires a byte-aligned offset and contiguous strides");

    const auto numel = ComputeNumelChecked(shape);
    uint64_t end = static_cast<uint64_t>(storageOffset);
    if (numel != 0) {
        ++end;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] <= 1)
                continue;
            if (strides[i] < 0)
                throw std::invalid_argument("Negative strides are unsupported in TensorBuffer views");
            const auto count = static_cast<uint64_t>(shape[i] - 1);
            const auto stride = static_cast<uint64_t>(strides[i]);
            if (stride > (std::numeric_limits<uint64_t>::max() - end) / count)
                throw std::overflow_error("TensorBuffer view span overflow");
            end += count * stride;
        }
    }
    const auto bytes = TensorDTypeStorageBytes(dtype, end);
    if (numel > end)
        (void)TensorDTypeStorageBytes(dtype, numel);
    if (baseByteOffset > capacity || bytes > capacity - baseByteOffset)
        throw std::out_of_range("TensorBuffer view exceeds its underlying allocation");
}

} // namespace

uint32_t TensorDTypeBitWidth(TensorDType dtype) noexcept
{
    switch (dtype) {
    case TensorDType::Float64:
    case TensorDType::Int64:
    case TensorDType::UInt64:
    case TensorDType::Complex64:
        return 64;
    case TensorDType::Float32:
    case TensorDType::TF32:
    case TensorDType::Int32:
    case TensorDType::UInt32:
        return 32;
    case TensorDType::Float16:
    case TensorDType::BFloat16:
    case TensorDType::Int16:
    case TensorDType::UInt16:
        return 16;
    case TensorDType::FP8E4M3FN:
    case TensorDType::FP8E5M2:
    case TensorDType::Int8:
    case TensorDType::UInt8:
    case TensorDType::Bool:
        return 8;
    case TensorDType::Int4:
    case TensorDType::UInt4:
    case TensorDType::NF4:
        return 4;
    }
    return 32;
}

bool TensorDTypeIsFloatingPoint(TensorDType dtype) noexcept
{
    switch (dtype) {
    case TensorDType::Float64:
    case TensorDType::Float32:
    case TensorDType::TF32:
    case TensorDType::Float16:
    case TensorDType::BFloat16:
    case TensorDType::FP8E4M3FN:
    case TensorDType::FP8E5M2:
        return true;
    default:
        return false;
    }
}

bool TensorDTypeIsSignedInteger(TensorDType dtype) noexcept
{
    switch (dtype) {
    case TensorDType::Int64:
    case TensorDType::Int32:
    case TensorDType::Int16:
    case TensorDType::Int8:
    case TensorDType::Int4:
        return true;
    default:
        return false;
    }
}

bool TensorDTypeIsUnsignedInteger(TensorDType dtype) noexcept
{
    switch (dtype) {
    case TensorDType::UInt64:
    case TensorDType::UInt32:
    case TensorDType::UInt16:
    case TensorDType::UInt8:
    case TensorDType::UInt4:
        return true;
    default:
        return false;
    }
}

bool TensorDTypeIsSubByte(TensorDType dtype) noexcept
{
    return TensorDTypeBitWidth(dtype) < 8;
}

uint64_t TensorDTypeStorageBytes(TensorDType dtype, uint64_t numel)
{
    if (numel == 0)
        return 0;
    const uint32_t bits = TensorDTypeBitWidth(dtype);
    if (bits == 4)
        return numel / 2u + numel % 2u;
    const uint64_t elemBytes = bits / 8u;
    if (numel > std::numeric_limits<uint64_t>::max() / elemBytes)
        throw std::overflow_error("TensorBuffer byte size overflow");
    return numel * elemBytes;
}

const char *TensorDTypeName(TensorDType dtype) noexcept
{
    switch (dtype) {
    case TensorDType::Float64:
        return "float64";
    case TensorDType::Float32:
        return "float32";
    case TensorDType::TF32:
        return "tf32";
    case TensorDType::Float16:
        return "float16";
    case TensorDType::BFloat16:
        return "bfloat16";
    case TensorDType::FP8E4M3FN:
        return "float8_e4m3fn";
    case TensorDType::FP8E5M2:
        return "float8_e5m2";
    case TensorDType::Int64:
        return "int64";
    case TensorDType::UInt64:
        return "uint64";
    case TensorDType::Int32:
        return "int32";
    case TensorDType::UInt32:
        return "uint32";
    case TensorDType::Int16:
        return "int16";
    case TensorDType::UInt16:
        return "uint16";
    case TensorDType::Int8:
        return "int8";
    case TensorDType::UInt8:
        return "uint8";
    case TensorDType::Int4:
        return "int4";
    case TensorDType::UInt4:
        return "uint4";
    case TensorDType::NF4:
        return "nf4";
    case TensorDType::Bool:
        return "bool";
    case TensorDType::Complex64:
        return "complex64";
    }
    return "float32";
}

TensorDType TensorDTypeFromName(std::string_view name)
{
    if (name == "float64" || name == "f64")
        return TensorDType::Float64;
    if (name == "float32" || name == "f32")
        return TensorDType::Float32;
    if (name == "tf32")
        return TensorDType::TF32;
    if (name == "float16" || name == "f16" || name == "half")
        return TensorDType::Float16;
    if (name == "bfloat16" || name == "bf16")
        return TensorDType::BFloat16;
    if (name == "float8_e4m3fn" || name == "fp8_e4m3fn" || name == "fp8_e4m3" || name == "e4m3fn" || name == "e4m3")
        return TensorDType::FP8E4M3FN;
    if (name == "float8_e5m2" || name == "fp8_e5m2" || name == "e5m2")
        return TensorDType::FP8E5M2;
    if (name == "int64" || name == "i64")
        return TensorDType::Int64;
    if (name == "uint64" || name == "u64")
        return TensorDType::UInt64;
    if (name == "int32" || name == "i32")
        return TensorDType::Int32;
    if (name == "uint32" || name == "u32")
        return TensorDType::UInt32;
    if (name == "int16" || name == "i16")
        return TensorDType::Int16;
    if (name == "uint16" || name == "u16")
        return TensorDType::UInt16;
    if (name == "int8" || name == "i8")
        return TensorDType::Int8;
    if (name == "uint8" || name == "u8")
        return TensorDType::UInt8;
    if (name == "int4" || name == "i4")
        return TensorDType::Int4;
    if (name == "uint4" || name == "u4")
        return TensorDType::UInt4;
    if (name == "nf4")
        return TensorDType::NF4;
    if (name == "bool")
        return TensorDType::Bool;
    if (name == "complex64" || name == "c64")
        return TensorDType::Complex64;
    throw std::invalid_argument("Unsupported TensorBuffer dtype: " + std::string(name));
}

std::vector<int64_t> ComputeContiguousStrides(const std::vector<int64_t> &shape)
{
    if (shape.empty())
        return {};
    std::vector<int64_t> strides(shape.size(), 1);
    int64_t running = 1;
    for (size_t idx = shape.size() - 1; idx != 0; --idx) {
        strides[idx] = running;
        const int64_t dim = std::max<int64_t>(1, shape[idx]);
        if (running > std::numeric_limits<int64_t>::max() / dim)
            throw std::overflow_error("TensorBuffer contiguous stride overflow");
        running *= dim;
    }
    strides.front() = running;
    return strides;
}

CpuTensorStorage::CpuTensorStorage(uint64_t byteSize, const void *initialData)
    : m_data(AllocateAligned64(static_cast<size_t>(byteSize))), m_byteSize(byteSize), m_owned(true), m_readOnly(false)
{
    if (initialData && byteSize > 0)
        std::memcpy(m_data, initialData, static_cast<size_t>(byteSize));
}

CpuTensorStorage::CpuTensorStorage(void *externalData, uint64_t byteSize, bool readOnly,
                                   std::shared_ptr<void> externalOwner)
    : m_data(externalData), m_byteSize(byteSize), m_owned(false), m_readOnly(readOnly),
      m_externalOwner(std::move(externalOwner))
{
}

CpuTensorStorage::~CpuTensorStorage()
{
    if (m_owned && m_data)
        FreeAligned64(m_data);
    m_data = nullptr;
    m_externalOwner.reset();
}

TensorBuffer::TensorBuffer(TensorDevice device, TensorDType dtype, std::vector<int64_t> shape,
                           std::vector<int64_t> strides, int64_t storageOffset, uint64_t baseByteOffset, bool readOnly,
                           std::shared_ptr<CpuTensorStorage> cpuStorage, std::shared_ptr<ComputeBuffer> gpuBuffer,
                           std::optional<TensorQuantizationSpec> quantSpec)
    : m_device(device), m_dtype(dtype), m_shape(std::move(shape)), m_strides(std::move(strides)),
      m_storageOffset(storageOffset), m_baseByteOffset(baseByteOffset), m_readOnly(readOnly),
      m_cpuStorage(std::move(cpuStorage)), m_gpuBuffer(std::move(gpuBuffer)), m_quantSpec(std::move(quantSpec))
{
}

std::shared_ptr<TensorBuffer> TensorBuffer::CreateCpu(std::vector<int64_t> shape, TensorDType dtype,
                                                      const void *initialData,
                                                      std::optional<TensorQuantizationSpec> quantSpec)
{
    ValidateNonNegativeShape(shape);
    const uint64_t numel = ComputeNumelChecked(shape);
    const uint64_t bytes = TensorDTypeStorageBytes(dtype, numel);
    auto storage = std::make_shared<CpuTensorStorage>(bytes, initialData);
    auto strides = ComputeContiguousStrides(shape);
    return std::shared_ptr<TensorBuffer>(new TensorBuffer(TensorDevice::Cpu, dtype, std::move(shape),
                                                          std::move(strides), 0, 0, false, std::move(storage), nullptr,
                                                          std::move(quantSpec)));
}

std::shared_ptr<TensorBuffer> TensorBuffer::BorrowCpu(void *data, uint64_t totalStorageBytes,
                                                      std::vector<int64_t> shape, std::vector<int64_t> strides,
                                                      int64_t storageOffset, TensorDType dtype, bool readOnly,
                                                      std::shared_ptr<void> owner,
                                                      std::optional<TensorQuantizationSpec> quantSpec)
{
    ValidateNonNegativeShape(shape);
    if (shape.size() != strides.size())
        throw std::invalid_argument("BorrowCpu shape and strides must have equal rank");
    if (storageOffset < 0)
        throw std::invalid_argument("BorrowCpu storageOffset must be non-negative");
    auto storage = std::make_shared<CpuTensorStorage>(data, totalStorageBytes, readOnly, std::move(owner));
    return std::shared_ptr<TensorBuffer>(new TensorBuffer(TensorDevice::Cpu, dtype, std::move(shape),
                                                          std::move(strides), storageOffset, 0, readOnly,
                                                          std::move(storage), nullptr, std::move(quantSpec)));
}

std::shared_ptr<TensorBuffer> TensorBuffer::CreateGpu(ComputeHost &host, std::vector<int64_t> shape, TensorDType dtype,
                                                      std::optional<TensorQuantizationSpec> quantSpec)
{
    ValidateNonNegativeShape(shape);
    const uint64_t numel = ComputeNumelChecked(shape);
    const uint64_t logicalBytes = TensorDTypeStorageBytes(dtype, numel);
    if (logicalBytes > std::numeric_limits<uint64_t>::max() - 3u)
        throw std::overflow_error("TensorBuffer aligned byte size overflow");
    const uint64_t alignedBytes = std::max<uint64_t>(4u, ((logicalBytes + 3u) / 4u) * 4u);

    ComputeBufferDesc desc{};
    if (dtype == TensorDType::Float32 || dtype == TensorDType::TF32) {
        desc.scalarType = ComputeScalarType::Float32;
        desc.elementCount = std::max<uint64_t>(1u, numel);
    } else if (dtype == TensorDType::Int32) {
        desc.scalarType = ComputeScalarType::Int32;
        desc.elementCount = std::max<uint64_t>(1u, numel);
    } else if (dtype == TensorDType::UInt32) {
        desc.scalarType = ComputeScalarType::UInt32;
        desc.elementCount = std::max<uint64_t>(1u, numel);
    } else if (dtype == TensorDType::Int64) {
        desc.scalarType = ComputeScalarType::Int64;
        desc.elementCount = std::max<uint64_t>(1u, numel);
    } else {
        desc.scalarType = ComputeScalarType::UInt32;
        desc.elementCount = alignedBytes / 4u;
    }
    desc.lanes = 1;
    auto gpuBuffer = std::make_shared<ComputeBuffer>(host, desc);
    auto strides = ComputeContiguousStrides(shape);
    return std::shared_ptr<TensorBuffer>(new TensorBuffer(TensorDevice::Gpu, dtype, std::move(shape),
                                                          std::move(strides), 0, 0, false, nullptr,
                                                          std::move(gpuBuffer), std::move(quantSpec)));
}

std::shared_ptr<TensorBuffer> TensorBuffer::FromComputeBuffer(std::shared_ptr<ComputeBuffer> buffer,
                                                              std::vector<int64_t> shape,
                                                              std::optional<std::vector<int64_t>> strides,
                                                              int64_t storageOffset, uint64_t baseByteOffset,
                                                              TensorDType dtype, bool readOnly,
                                                              std::optional<TensorQuantizationSpec> quantSpec)
{
    if (!buffer)
        throw std::invalid_argument("FromComputeBuffer requires a non-null ComputeBuffer");
    ValidateNonNegativeShape(shape);
    std::vector<int64_t> resolvedStrides = strides ? std::move(*strides) : ComputeContiguousStrides(shape);
    ValidateViewLayout(shape, resolvedStrides, storageOffset, baseByteOffset, dtype, buffer->GetByteSize());
    const bool effectiveReadOnly = readOnly || buffer->IsFrozen();
    return std::shared_ptr<TensorBuffer>(
        new TensorBuffer(TensorDevice::Gpu, dtype, std::move(shape), std::move(resolvedStrides), storageOffset,
                         baseByteOffset, effectiveReadOnly, nullptr, std::move(buffer),
                         std::move(quantSpec)));
}

uint64_t TensorBuffer::GetEffectiveByteOffset() const noexcept
{
    if (TensorDTypeIsSubByte(m_dtype))
        return m_baseByteOffset + static_cast<uint64_t>(m_storageOffset) / 2u;
    return m_baseByteOffset + static_cast<uint64_t>(m_storageOffset) * (TensorDTypeBitWidth(m_dtype) / 8u);
}

uint64_t TensorBuffer::GetNumel() const noexcept
{
    return ComputeNumelChecked(m_shape);
}

uint64_t TensorBuffer::GetLogicalByteSize() const noexcept
{
    return TensorDTypeStorageBytes(m_dtype, GetNumel());
}

bool TensorBuffer::IsContiguous() const noexcept
{
    if (GetNumel() <= 1)
        return true;
    uint64_t expected = 1;
    for (size_t idx = m_shape.size(); idx-- > 0;) {
        if (m_shape[idx] == 1)
            continue;
        if (m_strides[idx] < 0 || static_cast<uint64_t>(m_strides[idx]) != expected)
            return false;
        expected *= m_shape[idx];
    }
    return true;
}

void *TensorBuffer::GetCpuDataPtr()
{
    if (m_device != TensorDevice::Cpu || !m_cpuStorage)
        throw std::logic_error("GetCpuDataPtr requires a CPU TensorBuffer");
    if (m_readOnly || m_cpuStorage->IsReadOnly())
        throw std::logic_error("Cannot obtain mutable pointer from read-only TensorBuffer");
    return static_cast<uint8_t *>(m_cpuStorage->Data()) + GetEffectiveByteOffset();
}

const void *TensorBuffer::GetCpuDataPtr() const
{
    if (m_device != TensorDevice::Cpu || !m_cpuStorage)
        throw std::logic_error("GetCpuDataPtr requires a CPU TensorBuffer");
    return static_cast<const uint8_t *>(m_cpuStorage->Data()) + GetEffectiveByteOffset();
}

std::shared_ptr<TensorBuffer> TensorBuffer::AsStrided(std::vector<int64_t> shape, std::vector<int64_t> strides,
                                                      int64_t storageOffset) const
{
    ValidateNonNegativeShape(shape);
    const auto capacity = m_device == TensorDevice::Cpu ? m_cpuStorage->GetByteSize() : m_gpuBuffer->GetByteSize();
    ValidateViewLayout(shape, strides, storageOffset, m_baseByteOffset, m_dtype, capacity);
    return std::shared_ptr<TensorBuffer>(new TensorBuffer(m_device, m_dtype, std::move(shape), std::move(strides),
                                                          storageOffset, m_baseByteOffset, m_readOnly, m_cpuStorage,
                                                          m_gpuBuffer, m_quantSpec));
}

std::shared_ptr<TensorBuffer> TensorBuffer::ReshapeView(const std::vector<int64_t> &shape) const
{
    if (!IsContiguous())
        throw std::runtime_error("ReshapeView requires a contiguous TensorBuffer; materialize contiguous() first");
    std::vector<int64_t> resolved = shape;
    int64_t negIdx = -1;
    uint64_t known = 1;
    bool hasZero = false;
    for (size_t i = 0; i < resolved.size(); ++i) {
        if (resolved[i] == -1) {
            if (negIdx != -1)
                throw std::invalid_argument("Only one dimension can be inferred (-1)");
            negIdx = static_cast<int64_t>(i);
        } else if (resolved[i] < 0) {
            throw std::invalid_argument("Invalid negative dimension in ReshapeView");
        } else if (resolved[i] == 0) {
            hasZero = true;
            known = 0;
        } else if (!hasZero) {
            const auto dim = static_cast<uint64_t>(resolved[i]);
            if (known > std::numeric_limits<uint64_t>::max() / dim)
                throw std::overflow_error("ReshapeView element count overflow");
            known *= dim;
        }
    }
    const uint64_t total = GetNumel();
    if (negIdx != -1) {
        if (known == 0 || total % known != 0)
            throw std::invalid_argument("Cannot infer -1 dimension for ReshapeView");
        const auto inferred = total / known;
        if (inferred > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw std::overflow_error("ReshapeView inferred dimension overflow");
        resolved[static_cast<size_t>(negIdx)] = static_cast<int64_t>(inferred);
    }
    if (ComputeNumelChecked(resolved) != total)
        throw std::invalid_argument("ReshapeView element count mismatch");
    auto newStrides = ComputeContiguousStrides(resolved);
    return AsStrided(std::move(resolved), std::move(newStrides), m_storageOffset);
}

std::shared_ptr<TensorBuffer> TensorBuffer::Transpose(int64_t dim0, int64_t dim1) const
{
    const int64_t rank = static_cast<int64_t>(m_shape.size());
    const int64_t d0 = dim0 < 0 ? dim0 + rank : dim0;
    const int64_t d1 = dim1 < 0 ? dim1 + rank : dim1;
    if (d0 < 0 || d0 >= rank || d1 < 0 || d1 >= rank)
        throw std::out_of_range("Transpose dimension out of range");
    auto ns = m_shape;
    auto nst = m_strides;
    std::swap(ns[static_cast<size_t>(d0)], ns[static_cast<size_t>(d1)]);
    std::swap(nst[static_cast<size_t>(d0)], nst[static_cast<size_t>(d1)]);
    return AsStrided(std::move(ns), std::move(nst), m_storageOffset);
}

std::shared_ptr<TensorBuffer> TensorBuffer::Permute(const std::vector<int64_t> &dims) const
{
    const int64_t rank = static_cast<int64_t>(m_shape.size());
    if (static_cast<int64_t>(dims.size()) != rank)
        throw std::invalid_argument("Permute dimensions length must match tensor rank");
    std::vector<bool> seen(m_shape.size(), false);
    std::vector<int64_t> ns(m_shape.size());
    std::vector<int64_t> nst(m_shape.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t d = dims[i] < 0 ? dims[i] + rank : dims[i];
        if (d < 0 || d >= rank || seen[static_cast<size_t>(d)])
            throw std::invalid_argument("Invalid or duplicate dimension in Permute");
        seen[static_cast<size_t>(d)] = true;
        ns[i] = m_shape[static_cast<size_t>(d)];
        nst[i] = m_strides[static_cast<size_t>(d)];
    }
    return AsStrided(std::move(ns), std::move(nst), m_storageOffset);
}

std::shared_ptr<TensorBuffer> TensorBuffer::Expand(const std::vector<int64_t> &sizes) const
{
    if (sizes.size() < m_shape.size())
        throw std::invalid_argument("Expand target rank cannot be smaller than tensor rank");
    const size_t pad = sizes.size() - m_shape.size();
    std::vector<int64_t> outShape(sizes.size());
    std::vector<int64_t> outStrides(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        const int64_t curS = i < pad ? 1 : m_shape[i - pad];
        const int64_t curSt = i < pad ? 0 : m_strides[i - pad];
        const int64_t req = sizes[i] == -1 ? curS : sizes[i];
        if (req < 0)
            throw std::invalid_argument("Invalid negative size in Expand");
        if (curS == req) {
            outShape[i] = req;
            outStrides[i] = curSt;
        } else if (curS == 1) {
            outShape[i] = req;
            outStrides[i] = 0;
        } else {
            throw std::invalid_argument("Expand non-singleton dimension mismatch");
        }
    }
    return AsStrided(std::move(outShape), std::move(outStrides), m_storageOffset);
}

std::shared_ptr<TensorBuffer> TensorBuffer::Slice(int64_t dim, int64_t start, int64_t stop, int64_t step) const
{
    const int64_t rank = static_cast<int64_t>(m_shape.size());
    const int64_t d = dim < 0 ? dim + rank : dim;
    if (d < 0 || d >= rank)
        throw std::out_of_range("Slice dimension out of range");
    if (step <= 0)
        throw std::invalid_argument("Slice step must be positive");
    const int64_t size = m_shape[static_cast<size_t>(d)];
    int64_t s = start < 0 ? std::max<int64_t>(0, start + size) : std::min<int64_t>(size, start);
    int64_t e = stop < 0 ? std::max<int64_t>(0, stop + size) : std::min<int64_t>(size, stop);
    const int64_t len = e > s ? 1 + (e - s - 1) / step : 0;
    auto ns = m_shape;
    auto nst = m_strides;
    const int64_t stride = m_strides[static_cast<size_t>(d)];
    if (stride < 0)
        throw std::invalid_argument("Negative strides are unsupported in TensorBuffer::Slice");
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    if (stride > limit / step || (s && stride > (limit - m_storageOffset) / s))
        throw std::overflow_error("TensorBuffer slice layout overflow");
    const int64_t newOffset = m_storageOffset + s * stride;
    ns[static_cast<size_t>(d)] = len;
    nst[static_cast<size_t>(d)] = stride * step;
    return AsStrided(std::move(ns), std::move(nst), newOffset);
}

bool TensorBuffer::RecordCopyFromTexture(const TransferCommandEncoder &encoder, const RenderTexture &texture,
                                         uint32_t mipLevel, uint32_t arrayLayer) const
{
    if (m_device != TensorDevice::Gpu || !m_gpuBuffer || m_readOnly || !IsContiguous())
        return false;
    const auto gen = texture.Acquire();
    if (!gen || !gen->color)
        return false;
    const uint32_t width = std::max(1u, gen->width >> mipLevel);
    const uint32_t height = std::max(1u, gen->height >> mipLevel);
    const uint64_t reqBytes = TextureBufferCopyRegion::ByteSize(gen->color->GetFormat(), width, height);
    const uint64_t off = GetEffectiveByteOffset();
    if (reqBytes == 0 || GetLogicalByteSize() < reqBytes || off > m_gpuBuffer->GetByteSize() ||
        reqBytes > m_gpuBuffer->GetByteSize() - off)
        return false;
    TextureBufferCopyRegion region{};
    region.bufferOffset = off;
    region.textureMip = mipLevel;
    region.textureLayer = arrayLayer;
    region.width = width;
    region.height = height;
    region.aspect = TextureAspect::Color;
    return encoder.CopyTextureToBuffer(gen->color->GetTexture(), m_gpuBuffer->GetBuffer(), region);
}

bool TensorBuffer::RecordCopyToTexture(const TransferCommandEncoder &encoder, const RenderTexture &texture,
                                       uint32_t mipLevel, uint32_t arrayLayer) const
{
    if (m_device != TensorDevice::Gpu || !m_gpuBuffer || !IsContiguous())
        return false;
    const auto gen = texture.Acquire();
    if (!gen || !gen->color)
        return false;
    const uint32_t width = std::max(1u, gen->width >> mipLevel);
    const uint32_t height = std::max(1u, gen->height >> mipLevel);
    const uint64_t reqBytes = TextureBufferCopyRegion::ByteSize(gen->color->GetFormat(), width, height);
    const uint64_t off = GetEffectiveByteOffset();
    if (reqBytes == 0 || GetLogicalByteSize() < reqBytes || off > m_gpuBuffer->GetByteSize() ||
        reqBytes > m_gpuBuffer->GetByteSize() - off)
        return false;
    TextureBufferCopyRegion region{};
    region.bufferOffset = off;
    region.textureMip = mipLevel;
    region.textureLayer = arrayLayer;
    region.width = width;
    region.height = height;
    region.aspect = TextureAspect::Color;
    return encoder.CopyBufferToTexture(m_gpuBuffer->GetBuffer(), gen->color->GetTexture(), region);
}

} // namespace infernux::rhi
