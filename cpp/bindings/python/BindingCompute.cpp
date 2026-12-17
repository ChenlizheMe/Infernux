#include "BindingRegistration.h"
#include "BufferPyView.h"
#include "SpirvPyBridge.h"
#include <function/renderer/RenderPoseBuffer.h>
#include <function/renderer/rhi/RhiComputeKernel.h>
#include <function/renderer/rhi/RhiTensorBuffer.h>
#include <function/renderer/rhi/RhiUpload.h>
#include <function/renderer/shader/ShaderTargetArchive.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxNeural/NeuralForwardPlan.h>
#include <cstring>
#include <map>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <tuple>
#include <unordered_set>

using namespace infernux;
namespace py = pybind11;

namespace
{
// Official C DLPack ABI (v0.8 / v1.0 binary-compatible layout)
enum InxDLDeviceType : int32_t
{
    kInxDLCPU = 1,
    kInxDLVulkan = 7,
    kInxDLWebGPU = 15,
};

struct InxDLDevice
{
    int32_t device_type;
    int32_t device_id;
};

enum InxDLDataTypeCode : uint8_t
{
    kInxDLInt = 0U,
    kInxDLUInt = 1U,
    kInxDLFloat = 2U,
    kInxDLOpaqueHandle = 3U,
    kInxDLBfloat = 4U,
    kInxDLComplex = 5U,
    kInxDLBool = 6U,
};

struct InxDLDataType
{
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
};

struct InxDLTensor
{
    void *data;
    InxDLDevice device;
    int32_t ndim;
    InxDLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
};

struct InxDLManagedTensor
{
    InxDLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(InxDLManagedTensor *self);
};

struct InxGpuDLPackHandleRecord
{
    uint64_t magic = 0x494E58564B444C50ULL; // "INXVKDLP"
    uintptr_t hostQueueIdentity = 0;
    uint32_t bufferIndex = 0;
    uint32_t bufferGeneration = 0;
};

struct DLPackExportContext
{
    std::shared_ptr<rhi::TensorBuffer> owner;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    InxGpuDLPackHandleRecord gpuRecord{};
    InxDLManagedTensor managed{};
};

void DeleteExportedDLManagedTensor(InxDLManagedTensor *self) noexcept
{
    if (!self || !self->manager_ctx)
        return;
    auto *ctx = static_cast<DLPackExportContext *>(self->manager_ctx);
    self->manager_ctx = nullptr;
    delete ctx;
}

void CapsuleDestructorDLTensor(PyObject *capsule) noexcept
{
    if (!PyCapsule_IsValid(capsule, "dltensor"))
        return;
    auto *managed = static_cast<InxDLManagedTensor *>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (managed && managed->deleter)
        managed->deleter(managed);
}

InxDLDataType ToDLDataType(rhi::TensorDType dtype)
{
    using rhi::TensorDType;
    switch (dtype) {
    case TensorDType::Float64:
        return {kInxDLFloat, 64, 1};
    case TensorDType::Float32:
    case TensorDType::TF32:
        return {kInxDLFloat, 32, 1};
    case TensorDType::Float16:
        return {kInxDLFloat, 16, 1};
    case TensorDType::BFloat16:
        return {kInxDLBfloat, 16, 1};
    case TensorDType::Int64:
        return {kInxDLInt, 64, 1};
    case TensorDType::UInt64:
        return {kInxDLUInt, 64, 1};
    case TensorDType::Int32:
        return {kInxDLInt, 32, 1};
    case TensorDType::UInt32:
        return {kInxDLUInt, 32, 1};
    case TensorDType::Int16:
        return {kInxDLInt, 16, 1};
    case TensorDType::UInt16:
        return {kInxDLUInt, 16, 1};
    case TensorDType::Int8:
        return {kInxDLInt, 8, 1};
    case TensorDType::UInt8:
    case TensorDType::FP8E4M3FN:
    case TensorDType::FP8E5M2:
        return {kInxDLUInt, 8, 1};
    case TensorDType::Bool:
        return {kInxDLBool, 8, 1};
    case TensorDType::Complex64:
        return {kInxDLComplex, 64, 1};
    case TensorDType::Int4:
    case TensorDType::UInt4:
    case TensorDType::NF4:
        throw py::buffer_error("Sub-byte 4-bit quantized TensorBuffer cannot be exported via DLPack without unpacking");
    }
    throw py::buffer_error("Unsupported TensorDType for DLPack export");
}

rhi::TensorDType FromDLDataType(InxDLDataType dtype)
{
    using rhi::TensorDType;
    if (dtype.lanes != 1)
        throw py::buffer_error("DLPack import only supports lanes == 1 scalar elements");
    switch (dtype.code) {
    case kInxDLFloat:
        if (dtype.bits == 64)
            return TensorDType::Float64;
        if (dtype.bits == 32)
            return TensorDType::Float32;
        if (dtype.bits == 16)
            return TensorDType::Float16;
        break;
    case kInxDLBfloat:
        if (dtype.bits == 16)
            return TensorDType::BFloat16;
        break;
    case kInxDLInt:
        if (dtype.bits == 64)
            return TensorDType::Int64;
        if (dtype.bits == 32)
            return TensorDType::Int32;
        if (dtype.bits == 16)
            return TensorDType::Int16;
        if (dtype.bits == 8)
            return TensorDType::Int8;
        break;
    case kInxDLUInt:
        if (dtype.bits == 64)
            return TensorDType::UInt64;
        if (dtype.bits == 32)
            return TensorDType::UInt32;
        if (dtype.bits == 16)
            return TensorDType::UInt16;
        if (dtype.bits == 8)
            return TensorDType::UInt8;
        break;
    case kInxDLBool:
        if (dtype.bits == 8 || dtype.bits == 1)
            return TensorDType::Bool;
        break;
    case kInxDLComplex:
        if (dtype.bits == 64)
            return TensorDType::Complex64;
        break;
    default:
        break;
    }
    throw py::buffer_error("Unsupported DLPack dtype (code=" + std::to_string(dtype.code) +
                           ", bits=" + std::to_string(dtype.bits) + ")");
}

py::capsule ExportTensorBufferDLPack(const std::shared_ptr<rhi::TensorBuffer> &buffer)
{
    if (!buffer)
        throw py::value_error("Cannot export null TensorBuffer to DLPack");
    const bool isCpu = buffer->GetDevice() == rhi::TensorDevice::Cpu;
    if (isCpu && !buffer->GetCpuStorage())
        throw py::buffer_error("CPU TensorBuffer has no backing storage for DLPack export");
    if (!isCpu && !buffer->GetGpuBuffer())
        throw py::buffer_error("GPU TensorBuffer has no backing ComputeBuffer for DLPack export");

    const InxDLDataType dlDtype = ToDLDataType(buffer->GetDType());
    auto *ctx = new DLPackExportContext();
    ctx->owner = buffer;
    ctx->shape = buffer->GetShape();
    ctx->strides = buffer->GetStrides();

    auto &dl = ctx->managed.dl_tensor;
    if (isCpu) {
        dl.data = const_cast<void *>(buffer->GetCpuStorage()->Data());
        dl.device = {kInxDLCPU, 0};
    } else {
        const auto &gpuBuf = buffer->GetGpuBuffer();
        const auto alloc = gpuBuf->GetAllocation();
        const auto handle = alloc->GetBuffer();
        ctx->gpuRecord.hostQueueIdentity = reinterpret_cast<uintptr_t>(&gpuBuf->GetHost().queue);
        ctx->gpuRecord.bufferIndex = handle.index;
        ctx->gpuRecord.bufferGeneration = handle.generation;
        dl.data = &ctx->gpuRecord;
        const auto lang = gpuBuf->GetHost().device.GetShaderSourceLanguage();
        dl.device = {lang == rhi::ShaderSourceLanguage::Wgsl ? kInxDLWebGPU : kInxDLVulkan, 0};
    }
    dl.ndim = static_cast<int32_t>(ctx->shape.size());
    dl.dtype = dlDtype;
    dl.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
    dl.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
    dl.byte_offset = buffer->GetEffectiveByteOffset();
    ctx->managed.manager_ctx = ctx;
    ctx->managed.deleter = &DeleteExportedDLManagedTensor;

    PyObject *raw = PyCapsule_New(&ctx->managed, "dltensor", &CapsuleDestructorDLTensor);
    if (!raw) {
        delete ctx;
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::capsule>(raw);
}

std::shared_ptr<rhi::TensorBuffer> ImportTensorBufferDLPack(py::handle source)
{
    py::object capsuleObj;
    PyObject *capsulePtr = nullptr;
    if (PyCapsule_CheckExact(source.ptr())) {
        capsulePtr = source.ptr();
    } else if (py::hasattr(source, "__dlpack__")) {
        capsuleObj = source.attr("__dlpack__")();
        capsulePtr = capsuleObj.ptr();
    } else {
        throw py::type_error("Object does not provide a DLPack capsule or __dlpack__ method");
    }

    if (!PyCapsule_IsValid(capsulePtr, "dltensor"))
        throw py::buffer_error("Invalid or already-consumed DLPack capsule (expected 'dltensor')");

    auto *managed = static_cast<InxDLManagedTensor *>(PyCapsule_GetPointer(capsulePtr, "dltensor"));
    if (!managed)
        throw py::error_already_set();

    const auto &dl = managed->dl_tensor;
    if (dl.ndim < 0)
        throw py::buffer_error("DLPack tensor has negative ndim");

    const rhi::TensorDType dtype = FromDLDataType(dl.dtype);
    const uint64_t elemBytes = std::max<uint64_t>(1, rhi::TensorDTypeBitWidth(dtype) / 8);

    std::vector<int64_t> shape(static_cast<size_t>(dl.ndim));
    for (int32_t i = 0; i < dl.ndim; ++i) {
        if (dl.shape[i] < 0)
            throw py::buffer_error("DLPack tensor has negative shape dimension");
        shape[static_cast<size_t>(i)] = dl.shape[i];
    }

    std::vector<int64_t> strides;
    if (dl.strides) {
        strides.resize(static_cast<size_t>(dl.ndim));
        for (int32_t i = 0; i < dl.ndim; ++i) {
            if (dl.strides[i] < 0)
                throw py::buffer_error("Negative DLPack strides require contiguous copy before import");
            strides[static_cast<size_t>(i)] = dl.strides[i];
        }
    } else {
        strides = rhi::ComputeContiguousStrides(shape);
    }

    if (dl.device.device_type == kInxDLVulkan || dl.device.device_type == kInxDLWebGPU) {
        if (managed->deleter != &DeleteExportedDLManagedTensor || !managed->manager_ctx) {
            throw py::buffer_error(
                "External GPU DLPack capsule does not belong to an Infernux RHI queue; request dl_device=(1, 0)");
        }
        auto *ctx = static_cast<DLPackExportContext *>(managed->manager_ctx);
        auto srcTb = ctx->owner;
        if (!srcTb || !srcTb->GetGpuBuffer())
            throw py::buffer_error("Exported GPU DLPack TensorBuffer has no live ComputeBuffer");

        if (PyCapsule_SetName(capsulePtr, "used_dltensor") != 0)
            throw py::error_already_set();
        PyCapsule_SetDestructor(capsulePtr, nullptr);
        auto imported = rhi::TensorBuffer::FromComputeBuffer(
            srcTb->GetGpuBuffer(), std::move(shape), std::move(strides), srcTb->GetStorageOffset(),
            srcTb->GetBaseByteOffset(), dtype, srcTb->IsReadOnly(), srcTb->GetQuantSpec());
        managed->deleter(managed);
        return imported;
    }

    if (dl.device.device_type != kInxDLCPU)
        throw py::buffer_error("Infernux DLPack import accepts kDLCPU, kDLVulkan, or kDLWebGPU capsules (got device_type=" +
                               std::to_string(dl.device.device_type) + ")");

    uint64_t numel = 1;
    uint64_t maxSpanElems = 0;
    for (size_t i = 0; i < shape.size(); ++i) {
        numel *= static_cast<uint64_t>(shape[i]);
        if (shape[i] > 1 && strides[i] > 0)
            maxSpanElems += static_cast<uint64_t>(shape[i] - 1) * static_cast<uint64_t>(strides[i]);
    }
    const uint64_t logicalStorageBytes = numel == 0 ? 0 : (maxSpanElems + 1) * elemBytes;

    // Consume the capsule per DLPack specification so capsule GC will not double-invoke deleter.
    if (PyCapsule_SetName(capsulePtr, "used_dltensor") != 0)
        throw py::error_already_set();
    PyCapsule_SetDestructor(capsulePtr, nullptr);

    std::shared_ptr<void> owner(managed, [](void *ptr) noexcept {
        auto *m = static_cast<InxDLManagedTensor *>(ptr);
        if (m && m->deleter)
            m->deleter(m);
    });

    auto *effectivePtr =
        dl.data ? static_cast<void *>(static_cast<uint8_t *>(dl.data) + dl.byte_offset) : nullptr;
    return rhi::TensorBuffer::BorrowCpu(effectivePtr, logicalStorageBytes, std::move(shape), std::move(strides), 0,
                                        dtype, false, std::move(owner));
}

std::shared_ptr<void> MakePyObjectPin(py::object obj)
{
    auto *heapObj = new py::object(std::move(obj));
    return std::shared_ptr<void>(heapObj, [](void *ptr) noexcept {
        auto *saved = static_cast<py::object *>(ptr);
        if (Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            delete saved;
        }
    });
}
} // namespace

namespace
{
using ComputeStorage = std::map<std::tuple<uintptr_t, uint32_t, uint32_t>, uint64_t>;

void AppendComputeStorage(ComputeStorage &blocks, const std::shared_ptr<rhi::ComputeBuffer> &buffer)
{
    // Resolve the current allocation, including copy-on-write replacement.
    const auto allocation = buffer->GetAllocation();
    const auto handle = allocation->GetBuffer();
    blocks[{reinterpret_cast<uintptr_t>(&buffer->GetHost().queue), handle.index, handle.generation}] =
        allocation->GetByteSize();
}

py::dict ComputeStorageDictionary(const ComputeStorage &blocks)
{
    py::dict result;
    for (const auto &[key, bytes] : blocks)
        result[py::make_tuple("gpu", std::get<0>(key), std::get<1>(key), std::get<2>(key))] = bytes;
    return result;
}

class ComputeStorageGroup
{
  public:
    explicit ComputeStorageGroup(const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &buffers)
    {
        std::unordered_set<rhi::ComputeBuffer *> seen;
        for (const auto &buffer : buffers)
            if (seen.insert(buffer.get()).second)
                m_buffers.push_back(buffer);
    }

    py::dict Blocks() const
    {
        ComputeStorage blocks;
        for (const auto &entry : m_buffers)
            if (const auto buffer = entry.lock())
                AppendComputeStorage(blocks, buffer);
        return ComputeStorageDictionary(blocks);
    }

  private:
    // Accounting must neither pin a dead buffer nor freeze a writer's storage.
    std::vector<std::weak_ptr<rhi::ComputeBuffer>> m_buffers;
};

auto SubmissionIdentity(rhi::SubmissionTicket ticket)
{
    return py::make_tuple(ticket.device, static_cast<uint32_t>(ticket.queue), ticket.serial);
}
template <typename Owner> auto RetainedComputeStorage(const Owner &owner)
{
    std::vector<rhi::ComputeStorageBlock> blocks;
    owner.AppendRetainedStorage(blocks);
    std::vector<std::tuple<uint32_t, uint32_t, uint64_t>> result;
    result.reserve(blocks.size());
    for (const auto &block : blocks)
        result.emplace_back(block.buffer.index, block.buffer.generation, block.byteSize);
    return result;
}
rhi::ComputeBufferAccess DecodeComputeAccess(const std::string &access)
{
    if (access == "read")
        return rhi::ComputeBufferAccess::Read;
    if (access == "write")
        return rhi::ComputeBufferAccess::Write;
    if (access == "read_write")
        return rhi::ComputeBufferAccess::ReadWrite;
    throw py::value_error("Compute buffer access must be read, write, or read_write");
}

const char *ComputeScalarName(rhi::ComputeScalarType type)
{
    switch (type) {
    case rhi::ComputeScalarType::Float32:
        return "float32";
    case rhi::ComputeScalarType::Int32:
        return "int32";
    case rhi::ComputeScalarType::UInt32:
        return "uint32";
    case rhi::ComputeScalarType::Int64:
        return "int64";
    }
    throw std::runtime_error("Unknown compute buffer scalar type");
}

std::vector<uint8_t> DecodeComputeBytes(py::handle value)
{
    const auto payload = bindings::ContiguousBuffer(value);
    if (!payload.size)
        return {};
    const auto *begin = static_cast<const uint8_t *>(payload.ptr);
    return {begin, begin + payload.size * payload.itemsize};
}

std::vector<rhi::ComputeBindingRange> DecodeComputeRanges(py::iterable values)
{
    std::vector<rhi::ComputeBindingRange> result;
    for (const auto value : values) {
        const auto range = py::cast<py::tuple>(value);
        if (range.size() != 3)
            throw py::value_error("Compute range must contain binding index, byte offset and byte size");
        result.push_back({range[0].cast<uint32_t>(), range[1].cast<uint64_t>(), range[2].cast<uint64_t>()});
    }
    return result;
}

std::optional<rhi::ComputeIndirectArguments> DecodeIndirectArguments(py::handle value)
{
    if (value.is_none())
        return {};
    const auto arguments = py::cast<py::tuple>(value);
    if (arguments.size() != 2)
        throw py::value_error("Indirect arguments require a compute buffer and byte offset");
    return rhi::ComputeIndirectArguments{arguments[0].cast<std::shared_ptr<rhi::ComputeBuffer>>(),
                                         arguments[1].cast<uint64_t>()};
}

std::vector<rhi::ComputeDispatchDesc> DecodeComputeDispatches(py::iterable values)
{
    std::vector<rhi::ComputeDispatchDesc> dispatches;
    for (const auto value : values) {
        const auto dispatch = py::cast<py::tuple>(value);
        if (dispatch.size() < 8 || dispatch.size() > 10)
            throw py::value_error("Compute dispatch requires kernel, buffers, accesses, constants, three group "
                                  "counts, a proof and optional indirect arguments and buffer slices");
        std::vector<rhi::ComputeBufferAccess> accesses;
        for (const auto access : dispatch[2].cast<py::iterable>())
            accesses.push_back(DecodeComputeAccess(py::cast<std::string>(access)));
        std::optional<rhi::ComputeDispatchProof> proof;
        if (!dispatch[7].is_none()) {
            const auto ranges = dispatch[7].cast<py::tuple>();
            if (ranges.size() != 2)
                throw py::value_error("Compute proof requires read ranges and complete writes");
            proof = rhi::ComputeDispatchProof{DecodeComputeRanges(ranges[0].cast<py::iterable>()),
                                              DecodeComputeRanges(ranges[1].cast<py::iterable>())};
        }
        dispatches.push_back({dispatch[0].cast<std::shared_ptr<rhi::ComputeKernel>>(),
                              dispatch[1].cast<std::vector<std::shared_ptr<rhi::ComputeBuffer>>>(), std::move(accesses),
                              DecodeComputeBytes(dispatch[3]), dispatch[4].cast<uint32_t>(),
                              dispatch[5].cast<uint32_t>(), dispatch[6].cast<uint32_t>(), std::move(proof),
                              dispatch.size() >= 9 ? DecodeIndirectArguments(dispatch[8]) : std::nullopt});
        if (dispatch.size() == 10)
            for (const auto value : dispatch[9].cast<py::iterable>()) {
                const auto slice = py::cast<std::array<uint64_t, 2>>(value);
                dispatches.back().bufferSlices.push_back({slice[0], slice[1]});
            }
    }
    return dispatches;
}

std::vector<rhi::ComputeWorkSlot> DecodeComputeWorkSlots(rhi::ComputeHost &host, py::iterable values)
{
    std::vector<rhi::ComputeWorkSlot> result;
    for (const auto value : values) {
        const auto slot = py::cast<py::tuple>(value);
        if (slot.size() != 2)
            throw py::value_error("Compute work slot must contain a prototype buffer and private-storage flag");
        auto prototype = slot[0].cast<std::shared_ptr<rhi::ComputeBuffer>>();
        if (!prototype || !prototype->GetHost().SharesServicesWith(host))
            throw py::value_error("Compute work prototypes must belong to its host");
        result.push_back({prototype->GetDesc(), slot[1].cast<bool>() ? nullptr : std::move(prototype)});
    }
    return result;
}

std::vector<rhi::ComputeWorkPort> DecodeComputeWorkPorts(py::iterable values)
{
    std::vector<rhi::ComputeWorkPort> result;
    for (const auto value : values) {
        const auto port = py::cast<py::tuple>(value);
        if (port.size() != 5)
            throw py::value_error("Compute work port must contain name, slot, offset, bytes and input flag");
        result.push_back({port[0].cast<std::string>(),
                          {port[1].cast<uint32_t>(), port[2].cast<uint64_t>(), port[3].cast<uint64_t>()},
                          port[4].cast<bool>()});
    }
    return result;
}

std::vector<rhi::ComputeWorkDispatch> DecodeComputeWorkDispatches(py::iterable values)
{
    std::vector<rhi::ComputeWorkDispatch> result;
    for (const auto value : values) {
        const auto dispatch = py::cast<py::tuple>(value);
        if (dispatch.size() < 7 || dispatch.size() > 10)
            throw py::value_error("Compute work dispatch must contain kernel, bindings, complete writes, "
                                  "constants, three group bounds and optional indirect, counted or texture domain");
        rhi::ComputeWorkDispatch item;
        item.kernel = dispatch[0].cast<std::shared_ptr<rhi::ComputeKernel>>();
        for (const auto bindingValue : dispatch[1].cast<py::iterable>()) {
            const auto binding = py::cast<py::tuple>(bindingValue);
            if (binding.size() != 4 && binding.size() != 5)
                throw py::value_error("Compute work binding must contain slot, offset, bytes, access and optional slice flag");
            item.bindings.push_back(
                {{binding[0].cast<uint32_t>(), binding[1].cast<uint64_t>(), binding[2].cast<uint64_t>()},
                 DecodeComputeAccess(binding[3].cast<std::string>()), binding.size() == 5 && binding[4].cast<bool>()});
        }
        item.completeWrites = DecodeComputeRanges(dispatch[2].cast<py::iterable>());
        item.pushConstants = DecodeComputeBytes(dispatch[3]);
        item.groupCountX = dispatch[4].cast<uint32_t>();
        item.groupCountY = dispatch[5].cast<uint32_t>();
        item.groupCountZ = dispatch[6].cast<uint32_t>();
        if (dispatch.size() >= 8 && !dispatch[7].is_none()) {
            const auto arguments = dispatch[7].cast<py::tuple>();
            if (arguments.size() != 2)
                throw py::value_error("Work indirect arguments require a slot and byte offset");
            item.indirectArguments = rhi::ComputeWorkRange{arguments[0].cast<uint32_t>(), arguments[1].cast<uint64_t>(),
                                                           rhi::ComputeIndirectArguments::ByteSize};
        }
        if (dispatch.size() >= 9 && !dispatch[8].is_none()) {
            const auto prefix = dispatch[8].cast<py::tuple>();
            if (prefix.size() != 3)
                throw py::value_error("Counted work requires count and payload bindings and a workgroup size");
            const auto count = prefix[0].cast<uint32_t>();
            const auto payload = prefix[1].cast<uint32_t>();
            if (count >= item.bindings.size() || payload >= item.bindings.size())
                throw py::value_error("Counted work must name existing bindings");
            const auto &countRange = item.bindings[count].range;
            const auto &payloadRange = item.bindings[payload].range;
            item.prefix = rhi::ComputePrefixAccess{{count, countRange.offset, countRange.byteSize},
                                                   {payload, payloadRange.offset, payloadRange.byteSize},
                                                   item.bindings[payload].access,
                                                   prefix[2].cast<std::array<uint32_t, 3>>()};
        }
        if (dispatch.size() == 10)
            item.textureDomain = dispatch[9].cast<std::string>();
        result.push_back(std::move(item));
    }
    return result;
}

std::vector<rhi::ComputeBufferUpdate> DecodeComputeUpdates(py::iterable values)
{
    std::vector<rhi::ComputeBufferUpdate> updates;
    for (const auto value : values) {
        if (!py::isinstance<py::tuple>(value) && !py::isinstance<py::list>(value))
            throw py::type_error("Compute buffer update must be a tuple or list");
        const auto update = py::reinterpret_borrow<py::sequence>(value);
        if (update.size() != 3)
            throw py::value_error("Compute buffer update must contain buffer, bytes, and byte offset");
        updates.push_back({py::cast<std::shared_ptr<rhi::ComputeBuffer>>(update[0]), py::cast<uint64_t>(update[2]),
                           DecodeComputeBytes(update[1])});
    }
    return updates;
}

std::vector<rhi::ComputeBufferRead> DecodeComputeReads(py::iterable values)
{
    std::vector<rhi::ComputeBufferRead> reads;
    for (const auto value : values) {
        if (!py::isinstance<py::tuple>(value) && !py::isinstance<py::list>(value))
            throw py::type_error("Compute buffer read must be a tuple or list");
        const auto read = py::reinterpret_borrow<py::sequence>(value);
        if (read.size() != 3)
            throw py::value_error("Compute buffer read must contain buffer, byte offset, and byte size");
        reads.push_back({
            py::cast<std::shared_ptr<rhi::ComputeBuffer>>(read[0]),
            py::cast<uint64_t>(read[1]),
            py::cast<uint64_t>(read[2]),
        });
    }
    return reads;
}

std::vector<rhi::ComputeBufferCopy> DecodeComputeCopies(py::iterable values)
{
    std::vector<rhi::ComputeBufferCopy> copies;
    for (const auto &value : values) {
        const auto entry = py::cast<py::tuple>(value);
        if (entry.size() != 5)
            throw py::value_error(
                "Compute copies require source, destination, source offset, destination offset and byte size");
        copies.push_back({entry[0].cast<std::shared_ptr<rhi::ComputeBuffer>>(),
                          entry[1].cast<std::shared_ptr<rhi::ComputeBuffer>>(),
                          {entry[2].cast<uint64_t>(), entry[3].cast<uint64_t>(), entry[4].cast<uint64_t>()}});
    }
    return copies;
}
} // namespace

void infernux::RegisterComputeBindings(py::module_ &m)
{
    py::class_<ComputeStorageGroup>(m, "_ComputeStorageGroup")
        .def(py::init<const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &>())
        .def_property_readonly("storage_blocks", &ComputeStorageGroup::Blocks);
    m.def("_compute_buffer_storage", [](const std::vector<std::shared_ptr<rhi::ComputeBuffer>> &buffers) {
        ComputeStorage blocks;
        for (const auto &buffer : buffers)
            AppendComputeStorage(blocks, buffer);
        return ComputeStorageDictionary(blocks);
    });
    m.def("_compute_upload_staging_bytes",
          [](uint64_t bytes) { return bytes > rhi::InlineBufferUpdateBytes ? rhi::UploadStagingClass(bytes) : 0; });
    py::enum_<rhi::ComputeScalarType>(m, "ComputeScalarType")
        .value("FLOAT32", rhi::ComputeScalarType::Float32)
        .value("INT32", rhi::ComputeScalarType::Int32)
        .value("UINT32", rhi::ComputeScalarType::UInt32)
        .value("INT64", rhi::ComputeScalarType::Int64);
    py::class_<rhi::ComputeBufferDesc>(m, "ComputeBufferDesc")
        .def(py::init<>())
        .def_readwrite("element_count", &rhi::ComputeBufferDesc::elementCount)
        .def_readwrite("scalar_type", &rhi::ComputeBufferDesc::scalarType)
        .def_readwrite("lanes", &rhi::ComputeBufferDesc::lanes);
    m.def(
        "_snapshot_material_fields",
        [](const std::vector<std::shared_ptr<InxMaterial>> &materials, py::iterable fields) {
            struct Field
            {
                std::string kind, name;
                py::array_t<float, 0> output;
            };
            std::vector<Field> columns;
            for (const auto &value : fields) {
                auto row = py::cast<py::tuple>(value);
                columns.push_back({row[0].cast<std::string>(), row[1].cast<std::string>(),
                                   row[2].cast<py::array_t<float, 0>>()});
                const auto &column = columns.back();
                const auto width = column.kind == "float"     ? 1
                                   : column.kind == "vector2" ? 2
                                   : column.kind == "vector3" ? 3
                                                              : 4;
                if (column.output.ndim() != 2 || column.output.shape(0) != static_cast<py::ssize_t>(materials.size()) ||
                    column.output.shape(1) != width || column.output.strides(1) != sizeof(float) ||
                    !column.output.writeable())
                    throw py::value_error("material snapshot destination must be a writable float32 field matrix");
            }
            // The owning thread reads all requested fields together. These private
            // CPU arrays become the actual NN inputs; no second packing copy follows.
            for (size_t row = 0; row < materials.size(); ++row) {
                if (!materials[row])
                    throw py::value_error("material snapshot source has retired");
                for (auto &column : columns) {
                    auto *output = column.output.mutable_data(row);
                    const auto *property = materials[row]->GetProperty(column.name);
                    if (!property)
                        throw py::key_error(column.name);
                    glm::vec4 value(0.0f);
                    if (column.kind == "float") {
                        output[0] = std::get<float>(property->value);
                        continue;
                    }
                    if (column.kind == "vector2")
                        value = glm::vec4(std::get<glm::vec2>(property->value), 0.0f, 0.0f);
                    else if (column.kind == "vector3")
                        value = glm::vec4(std::get<glm::vec3>(property->value), 0.0f);
                    else
                        value = std::get<glm::vec4>(property->value);
                    for (py::ssize_t lane = 0; lane < column.output.shape(1); ++lane)
                        output[lane] = value[static_cast<int>(lane)];
                }
            }
        },
        py::arg("materials"), py::arg("fields"));

    py::class_<rhi::ComputeReadback, std::shared_ptr<rhi::ComputeReadback>>(m, "_ComputeReadback")
        .def_property_readonly("storage_blocks", &RetainedComputeStorage<rhi::ComputeReadback>)
        .def_property_readonly("done",
                               [](rhi::ComputeReadback &readback) {
                                   if (readback.GetHost().IsAlive())
                                       readback.GetHost().Queue().RecordNativeBoundary();
                                   return readback.IsComplete();
                               })
        .def_property_readonly("cancelled", &rhi::ComputeReadback::IsCancelled)
        .def_property_readonly("submission_serial",
                               [](const rhi::ComputeReadback &readback) { return readback.GetSubmission().serial; })
        .def_property_readonly(
            "source_write_serial",
            [](const rhi::ComputeReadback &readback) { return readback.GetSourceWriteSubmission().serial; })
        .def_property_readonly("source_write_submission",
                               [](const rhi::ComputeReadback &readback) {
                                   return SubmissionIdentity(readback.GetSourceWriteSubmission());
                               })
        .def_property_readonly("byte_size", &rhi::ComputeReadback::GetByteSize)
        .def("cancel",
             [](rhi::ComputeReadback &readback) {
                 if (readback.GetHost().IsAlive())
                     readback.GetHost().Queue().RecordNativeBoundary();
                 return readback.Cancel();
             })
        .def("get_bytes",
             [](rhi::ComputeReadback &readback) {
                 readback.GetHost().Queue().RecordNativeBoundary();
                 const auto size = readback.GetByteSize();
                 if (size > static_cast<uint64_t>(PY_SSIZE_T_MAX))
                     throw py::value_error("Compute readback exceeds the Python bytes address range");
                 auto *object = PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size));
                 if (!object)
                     throw py::error_already_set();
                 auto result = py::reinterpret_steal<py::bytes>(object);
                 void *destination = PyBytes_AS_STRING(result.ptr());
                 {
                     py::gil_scoped_release release;
                     readback.ReadInto(destination, size);
                 }
                 return result;
             })
        .def(
            "copy_into",
            [](rhi::ComputeReadback &readback, py::array destination) {
                const auto dtype = destination.dtype();
                if (!(dtype.equal(py::dtype::of<float>()) || dtype.equal(py::dtype::of<int32_t>()) ||
                      dtype.equal(py::dtype::of<uint32_t>()) || dtype.equal(py::dtype::of<int64_t>())))
                    throw py::type_error(
                        "Compute readback destination requires native float32, int32, uint32 or int64");
                if (!(destination.flags() & py::array::c_style) || !destination.writeable())
                    throw py::value_error("Compute readback destination must be writable and C-contiguous");
                const auto size = static_cast<uint64_t>(destination.nbytes());
                if (size != readback.GetByteSize())
                    throw py::value_error("Compute readback destination byte size does not match the snapshot");
                void *data = destination.mutable_data();
                readback.GetHost().Queue().RecordNativeBoundary();
                py::gil_scoped_release release;
                readback.ReadInto(data, size);
            },
            py::arg("destination").noconvert());

    py::class_<rhi::ComputeBuffer, std::shared_ptr<rhi::ComputeBuffer>>(m, "_ComputeBuffer")
        .def("freeze", &rhi::ComputeBuffer::Freeze)
        .def("freeze_scalars", &rhi::ComputeBuffer::FreezeScalars)
        .def("publish_storage", &rhi::ComputeBuffer::PublishStorage)
        .def("enable_overwrite_storage_reuse", &rhi::ComputeBuffer::EnableOverwriteStorageReuse)
        .def("enable_disjoint_ring_storage_reuse", &rhi::ComputeBuffer::EnableDisjointRingStorageReuse)
        .def("acquire_python_view", &rhi::ComputeBuffer::AcquirePythonView)
        .def("release_python_view", &rhi::ComputeBuffer::ReleasePythonView)
        .def_property_readonly("python_view_count", &rhi::ComputeBuffer::GetPythonViewCount)
        .def("can_reuse_exclusive", &rhi::ComputeBuffer::CanReuseExclusive, py::arg("max_python_views") = 1u)
        .def_property_readonly("is_unleased",
                               [](const rhi::ComputeBuffer &buffer) {
                                   const auto alloc = buffer.GetAllocation();
                                   return !buffer.IsFrozen() && alloc && !alloc->IsReadProtected() &&
                                          alloc.use_count() <= 2;
                               })
        .def("belongs_to", [](const rhi::ComputeBuffer &buffer,
                              const rhi::ComputeHost &host) { return buffer.GetHost().SharesServicesWith(host); })
        .def_property_readonly("storage_blocks", &RetainedComputeStorage<rhi::ComputeBuffer>)
        .def_property_readonly("byte_size", &rhi::ComputeBuffer::GetByteSize)
        .def_property_readonly("last_write_serial",
                               [](const rhi::ComputeBuffer &buffer) { return buffer.GetLastWriteSubmission().serial; })
        .def_property_readonly(
            "last_write_submission",
            [](const rhi::ComputeBuffer &buffer) { return SubmissionIdentity(buffer.GetLastWriteSubmission()); })
        .def("has_initialized_range", &rhi::ComputeBuffer::HasInitializedRange, py::arg("offset"), py::arg("byte_size"))
        .def_property_readonly("resource_index",
                               [](const rhi::ComputeBuffer &buffer) { return buffer.GetBuffer().index; })
        .def_property_readonly("resource_generation",
                               [](const rhi::ComputeBuffer &buffer) { return buffer.GetBuffer().generation; })
        .def_property_readonly("element_count",
                               [](const rhi::ComputeBuffer &buffer) { return buffer.GetDesc().elementCount; })
        .def_property_readonly("element_stride",
                               [](const rhi::ComputeBuffer &buffer) { return buffer.GetDesc().GetElementStride(); })
        .def_property_readonly("lanes", [](const rhi::ComputeBuffer &buffer) { return buffer.GetDesc().lanes; })
        .def_property_readonly("usage",
                               [](const rhi::ComputeBuffer &buffer) {
                                   return static_cast<uint16_t>(buffer.GetAllocation()->GetStorageDesc().usage);
                               })
        .def_property_readonly(
            "scalar_type",
            [](const rhi::ComputeBuffer &buffer) { return ComputeScalarName(buffer.GetDesc().scalarType); })
        .def(
            "set_bytes",
            [](rhi::ComputeBuffer &buffer, py::bytes value, uint64_t offset) {
                buffer.GetHost().Queue().RecordNativeBoundary();
                std::string bytes = value;
                buffer.SetData(offset, bytes.data(), static_cast<uint64_t>(bytes.size()));
            },
            py::arg("value"), py::arg("offset") = 0)
        .def(
            "get_bytes",
            [](rhi::ComputeBuffer &buffer, uint64_t byteSize, uint64_t offset) {
                buffer.GetHost().Queue().RecordNativeBoundary();
                auto bytes = buffer.GetData(offset, byteSize);
                return py::bytes(reinterpret_cast<const char *>(bytes.data()), static_cast<py::ssize_t>(bytes.size()));
            },
            py::arg("byte_size"), py::arg("offset") = 0);

    py::class_<RenderPoseBuffer, std::shared_ptr<RenderPoseBuffer>>(m, "_RenderPoseBuffer")
        .def(py::init<const std::shared_ptr<rhi::ComputeBuffer> &, const std::shared_ptr<rhi::ComputeBuffer> &,
                      uint32_t, uint32_t, uint32_t>(),
             py::arg("models"), py::arg("bounds"), py::arg("count"), py::arg("first_model") = 0,
             py::arg("first_bounds") = 0)
        .def("publish", &RenderPoseBuffer::Publish, py::arg("models"), py::arg("bounds"), py::arg("first_model") = 0,
             py::arg("first_bounds") = 0)
        .def_property_readonly("count", &RenderPoseBuffer::GetCount)
        .def_property_readonly("generation",
                               [](const RenderPoseBuffer &source) { return source.Acquire()->generation; });

    py::class_<rhi::ComputeKernel, std::shared_ptr<rhi::ComputeKernel>>(m, "_ComputeKernel")
        .def_property_readonly("buffer_binding_count", &rhi::ComputeKernel::GetBufferBindingCount)
        .def_property_readonly("buffer_bindings", &rhi::ComputeKernel::GetBufferBindings)
        .def_property_readonly("push_constant_bytes", &rhi::ComputeKernel::GetPushConstantBytes)
        .def_property_readonly("pending_dispatch_count", &rhi::ComputeKernel::GetPendingDispatchCount)
        .def_property_readonly("cached_binding_group_count", &rhi::ComputeKernel::GetCachedBindingGroupCount)
        .def(
            "dispatch",
            [](rhi::ComputeKernel &kernel, std::vector<std::shared_ptr<rhi::ComputeBuffer>> buffers,
               py::bytes pushConstants, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
                kernel.GetHost().Queue().RecordNativeBoundary();
                const std::string constants = pushConstants;
                kernel.Dispatch(std::move(buffers), constants.empty() ? nullptr : constants.data(),
                                static_cast<uint32_t>(constants.size()), groupCountX, groupCountY, groupCountZ);
            },
            py::arg("buffers"), py::arg("push_constants") = py::bytes(), py::arg("group_count_x") = 1,
            py::arg("group_count_y") = 1, py::arg("group_count_z") = 1)
        .def("collect", &rhi::ComputeKernel::Collect)
        .def("wait", &rhi::ComputeKernel::Wait);

    py::class_<rhi::ComputeWorkRecipe, std::shared_ptr<rhi::ComputeWorkRecipe>>(m, "_ComputeWorkRecipe")
        .def_property_readonly("slots",
                               [](const rhi::ComputeWorkRecipe &work) {
                                   py::list result;
                                   for (const auto &slot : work.GetSlots())
                                       result.append(py::make_tuple(slot.allocation.elementCount,
                                                                    ComputeScalarName(slot.allocation.scalarType),
                                                                    slot.allocation.lanes, slot.external,
                                                                    static_cast<uint16_t>(slot.allocation.usage)));
                                   return result;
                               })
        .def_property_readonly("ports",
                               [](const rhi::ComputeWorkRecipe &work) {
                                   py::list result;
                                   for (const auto &port : work.GetPorts())
                                       result.append(py::make_tuple(port.name, port.range.slot, port.range.offset,
                                                                    port.range.byteSize, port.input));
                                   return result;
                               })
        .def_property_readonly("required_inputs",
                               [](const rhi::ComputeWorkRecipe &work) {
                                   py::list result;
                                   for (const auto &range : work.GetRequiredInputs())
                                       result.append(py::make_tuple(range.slot, range.offset, range.byteSize));
                                   return result;
                               })
        .def_property_readonly("dispatch_count",
                               [](const rhi::ComputeWorkRecipe &work) { return work.GetDispatches().size(); })
        .def("instantiate", [](const rhi::ComputeWorkRecipe &work,
                               const std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> &values) {
            work.GetHost().Queue().RecordNativeBoundary();
            std::vector<rhi::ComputeWorkInput> inputs;
            for (const auto &[name, buffer] : values)
                inputs.push_back({name, buffer});
            return work.Instantiate(std::move(inputs));
        })
        .def("instantiate_indexed",
             [](const rhi::ComputeWorkRecipe &work,
                const std::vector<std::pair<uint32_t, std::shared_ptr<rhi::ComputeBuffer>>> &portInputs) {
                 work.GetHost().Queue().RecordNativeBoundary();
                 return work.InstantiateIndexed(portInputs);
             });

    py::class_<rhi::ComputeWorkInstance, std::shared_ptr<rhi::ComputeWorkInstance>>(m, "_ComputeWorkInstance")
        .def("rebind",
             [](const rhi::ComputeWorkInstance &work,
                const std::map<std::string, std::shared_ptr<rhi::ComputeBuffer>> &values) {
                 work.GetRecipe().GetHost().Queue().RecordNativeBoundary();
                 std::vector<rhi::ComputeWorkInput> inputs;
                 for (const auto &[name, buffer] : values)
                     inputs.push_back({name, buffer});
                 return work.Rebind(std::move(inputs));
             })
        .def("rebind_indexed",
             [](const rhi::ComputeWorkInstance &work,
                const std::vector<std::pair<uint32_t, std::shared_ptr<rhi::ComputeBuffer>>> &portInputs) {
                 work.GetRecipe().GetHost().Queue().RecordNativeBoundary();
                 return work.RebindIndexed(portInputs);
             })
        .def("buffer", [](const rhi::ComputeWorkInstance &work, size_t slot) { return work.GetBuffers().at(slot); })
        .def(
            "prepare_batch",
            [](const rhi::ComputeWorkInstance &work, py::iterable updates, py::iterable reads) {
                work.GetRecipe().GetHost().Queue().RecordNativeBoundary();
                return work.PrepareBatch(DecodeComputeUpdates(updates), DecodeComputeReads(reads));
            },
            py::arg("updates") = py::tuple(), py::kw_only(), py::arg("reads") = py::tuple());

    py::class_<NeuralForwardPlan>(m, "_NeuralForwardPlan")
        .def(py::init([](std::shared_ptr<rhi::ComputeWorkRecipe> recipe,
                         std::vector<NeuralForwardPlan::InputPort> inputs,
                         std::vector<NeuralForwardPlan::Binding> resident,
                         const std::vector<std::tuple<uint32_t, py::bytes, std::array<uint32_t, 4>>> &uniforms) {
                 std::vector<NeuralForwardPlan::RandomUniform> decoded;
                 decoded.reserve(uniforms.size());
                 for (const auto &[slot, data, offsets] : uniforms) {
                     const std::string bytes = data;
                     decoded.push_back({slot, std::vector<uint8_t>(bytes.begin(), bytes.end()), offsets});
                 }
                 return std::make_unique<NeuralForwardPlan>(std::move(recipe), std::move(inputs),
                                                            std::move(resident), std::move(decoded));
             }))
        .def("bind", [](const NeuralForwardPlan &plan, const std::vector<NeuralForwardPlan::Buffer> &inputs) {
            plan.Recipe().GetHost().Queue().RecordNativeBoundary();
            return plan.Bind(inputs);
        })
        .def("prepare", [](const NeuralForwardPlan &plan, const rhi::ComputeWorkInstance &instance,
                           const std::vector<NeuralForwardPlan::RandomKey> &keys) {
            plan.Recipe().GetHost().Queue().RecordNativeBoundary();
            return plan.Prepare(instance, keys);
        })
        .def("prepare_invocation", [](const NeuralForwardPlan &plan,
                                       const std::vector<NeuralForwardPlan::Buffer> &inputs) {
            plan.Recipe().GetHost().Queue().RecordNativeBoundary();
            return plan.PrepareInvocation(inputs);
        });

    py::class_<rhi::ComputeCompletion>(m, "_ComputeCompletion")
        .def_property_readonly(
            "done",
            [](rhi::ComputeCompletion &completion) {
                const auto &host = completion.GetHost();
                if (host.IsAlive())
                    host.Queue().RecordNativeBoundary();
                return completion.IsComplete();
            },
            "Poll this accepted submission on the engine owner thread without waiting")
        .def_property_readonly("retired", &rhi::ComputeCompletion::HasRetired)
        .def(
            "wait",
            [](rhi::ComputeCompletion &completion) {
                const auto &host = completion.GetHost();
                if (host.IsAlive())
                    host.Queue().RecordNativeBoundary();
                completion.Wait();
            },
            "Wait for exactly this accepted submission at an explicit owner-thread synchronization boundary")
        .def_property_readonly(
            "submission_serial",
            [](const rhi::ComputeCompletion &completion) { return completion.GetSubmission().serial; })
        .def_property_readonly("device_elapsed_ns", &rhi::ComputeCompletion::GetDeviceElapsedNanoseconds,
                               "Exact submission's collected GPU command-region time; None when pending or "
                               "unavailable. Does not poll or wait.");

    py::class_<rhi::PreparedComputeBatch, std::shared_ptr<rhi::PreparedComputeBatch>>(m, "_PreparedComputeBatch")
        .def_property_readonly("storage_blocks", &RetainedComputeStorage<rhi::PreparedComputeBatch>)
        .def_property_readonly("payload_bytes", &rhi::PreparedComputeBatch::GetRetainedPayloadBytes)
        .def_property_readonly("pending_staging_bytes", &rhi::PreparedComputeBatch::GetPendingStagingBytes)
        .def_property_readonly("transfer_bytes", &rhi::PreparedComputeBatch::GetTransferBytes)
        .def_property_readonly("execution_signature", &rhi::PreparedComputeBatch::GetExecutionSignature)
        .def_property_readonly("requires_preparation", &rhi::PreparedComputeBatch::RequiresPreparation)
        .def("prepare_pipelines", &rhi::PreparedComputeBatch::PreparePipelines,
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("pipeline_preparation_blocked", &rhi::PreparedComputeBatch::IsPipelinePreparationBlocked)
        .def_property_readonly("preparation_bytes", &rhi::PreparedComputeBatch::GetPreparationBytes)
        .def_property_readonly("has_preservation_work", &rhi::PreparedComputeBatch::HasPreservationWork)
        .def(
            "prepare_preservation",
            [](rhi::PreparedComputeBatch &batch, uint64_t maxBytes, bool managed) {
                auto preparation = batch.PreparePreservation(maxBytes, managed);
                return py::make_tuple(preparation.ready, std::move(preparation.copy));
            },
            py::arg("max_bytes"), py::arg("managed"))
        .def_property_readonly("has_work", &rhi::PreparedComputeBatch::HasWork)
        .def("has_pending_write", &rhi::PreparedComputeBatch::HasPendingWrite, py::arg("buffer"))
        .def("completion", &rhi::PreparedComputeBatch::GetCompletion,
             "Return an accepted submission ticket without retaining this batch or a host lease")
        .def("readback", &rhi::PreparedComputeBatch::Readback, py::arg("index"), py::keep_alive<0, 1>())
        .def("cancel",
             [](rhi::PreparedComputeBatch &batch) {
                 if (batch.GetHost().IsAlive())
                     batch.GetHost().Queue().RecordNativeBoundary();
                 return batch.Cancel();
             })
        .def("submit",
             [](rhi::PreparedComputeBatch &batch) {
                 batch.GetHost().Queue().RecordNativeBoundary();
                 return batch.Submit().serial;
             })
        .def("try_submit",
             [](rhi::PreparedComputeBatch &batch) -> std::optional<uint64_t> {
                 batch.GetHost().Queue().RecordNativeBoundary();
                 const auto ticket = batch.TrySubmit();
                 return ticket ? std::optional{ticket->serial} : std::nullopt;
             })
        .def_property_readonly("submission_serial",
                               [](const rhi::PreparedComputeBatch &batch) { return batch.GetSubmission().serial; });

    py::class_<rhi::ComputeHost>(m, "_ComputeHost")
        .def_property_readonly("shader_target",
                               [](const rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   switch (host.device.GetShaderSourceLanguage()) {
                                   case rhi::ShaderSourceLanguage::SpirV:
                                       return "spirv";
                                   case rhi::ShaderSourceLanguage::Wgsl:
                                       return "wgsl";
                                   }
                                   throw std::logic_error("Compute device declared an unknown shader source language");
                               })
        .def_property_readonly("shader_float32_preserve",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderFloat32Preserve;
                               })
        .def_property_readonly("shader_float16",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderFloat16;
                               })
        .def_property_readonly("shader_int8",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderInt8;
                               })
        .def_property_readonly("shader_int16",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderInt16;
                               })
        .def_property_readonly("shader_int64",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderInt64;
                               })
        .def_property_readonly("storage_buffer_16bit",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.storageBuffer16BitAccess;
                               })
        .def_property_readonly("storage_buffer_8bit",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.storageBuffer8BitAccess;
                               })
        .def_property_readonly("shader_buffer_float32_atomic_add",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderBufferFloat32AtomicAdd;
                               })
        .def_property_readonly("shader_shared_float32_atomic_add",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.shaderSharedFloat32AtomicAdd;
                               })
        .def_property_readonly("cooperative_matrix",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.cooperativeMatrix;
                               })
        .def_property_readonly("cooperative_matrix_fp16_acc_fp32_16x16x16",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.cooperativeMatrixFp16AccFp32_16x16x16;
                               })
        .def_property_readonly("cooperative_matrix_fp16_acc_fp16_16x16x16",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.cooperativeMatrixFp16AccFp16_16x16x16;
                               })
        .def_property_readonly("cooperative_vector",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.cooperativeVector;
                               })
        .def_property_readonly("cooperative_vector_fp16",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.cooperativeVectorFp16;
                               })
        .def_property_readonly("subgroup_size",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().portable.subgroupSize;
                               })
        .def_property_readonly("device_capabilities",
                               [](rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   const auto &caps = host.device.GetCapabilities();
                                   const auto &p = caps.portable;
                                   py::dict d;
                                   d["backend"] = std::string(caps.BackendName());
                                   d["adapter_name"] = std::string(caps.AdapterName());
                                   d["vendor_id"] = caps.vendorId;
                                   d["device_id"] = caps.deviceId;
                                   d["driver_version"] = caps.driverVersion;
                                   d["shader_float16"] = p.shaderFloat16;
                                   d["shader_int8"] = p.shaderInt8;
                                   d["shader_int16"] = p.shaderInt16;
                                   d["shader_int64"] = p.shaderInt64;
                                   d["shader_float64"] = p.shaderFloat64;
                                   d["shader_float32_preserve"] = p.shaderFloat32Preserve;
                                   d["storage_buffer_16bit"] = p.storageBuffer16BitAccess;
                                   d["uniform_and_storage_buffer_16bit"] = p.uniformAndStorageBuffer16BitAccess;
                                   d["storage_buffer_8bit"] = p.storageBuffer8BitAccess;
                                   d["vulkan_memory_model"] = p.vulkanMemoryModel;
                                   d["vulkan_memory_model_device_scope"] = p.vulkanMemoryModelDeviceScope;
                                   d["shader_buffer_float32_atomics"] = p.shaderBufferFloat32Atomics;
                                   d["shader_buffer_float32_atomic_add"] = p.shaderBufferFloat32AtomicAdd;
                                   d["shader_shared_float32_atomic_add"] = p.shaderSharedFloat32AtomicAdd;
                                   d["cooperative_matrix"] = p.cooperativeMatrix;
                                   d["cooperative_matrix_fp16_acc_fp32_16x16x16"] = p.cooperativeMatrixFp16AccFp32_16x16x16;
                                   d["cooperative_matrix_fp16_acc_fp16_16x16x16"] = p.cooperativeMatrixFp16AccFp16_16x16x16;
                                   d["cooperative_vector"] = p.cooperativeVector;
                                   d["cooperative_vector_fp16"] = p.cooperativeVectorFp16;
                                   d["cooperative_vector_training"] = p.cooperativeVectorTraining;
                                   d["subgroup_size"] = p.subgroupSize;
                                   d["min_subgroup_size"] = p.minSubgroupSize;
                                   d["max_subgroup_size"] = p.maxSubgroupSize;
                                   d["subgroup_compute_arithmetic"] = p.subgroupComputeArithmetic;
                                   d["subgroup_compute_shuffle"] = p.subgroupComputeShuffle;
                                   d["subgroup_compute_ballot"] = p.subgroupComputeBallot;
                                   d["max_workgroup_storage_bytes"] = caps.limits.maxComputeWorkgroupStorageSize;
                                   d["max_workgroup_invocations"] = caps.limits.maxComputeWorkgroupInvocations;
                                   d["max_workgroup_size"] =
                                       py::make_tuple(caps.limits.maxComputeWorkgroupSize[0],
                                                      caps.limits.maxComputeWorkgroupSize[1],
                                                      caps.limits.maxComputeWorkgroupSize[2]);
                                   d["max_storage_buffers_per_stage"] = caps.limits.maxStorageBuffersPerStage;
                                   d["max_sampled_textures_per_stage"] = caps.limits.maxSampledTexturesPerStage;
                                   d["min_storage_buffer_offset_alignment"] =
                                       caps.limits.minStorageBufferOffsetAlignment;
                                   d["max_storage_buffer_binding_bytes"] = p.maxStorageBufferBinding;
                                   d["max_buffer_bytes"] = p.maxBufferSize;
                                   d["max_push_constant_bytes"] =
                                       caps.limits.maxPushConstantBytes > 0 ? caps.limits.maxPushConstantBytes
                                                                            : p.pushConstantBytes;
                                   return d;
                               })
        .def("is_serial_complete",
             [](rhi::ComputeHost &host, uint64_t serial) {
                 host.RequireAlive();
                 if (serial == 0)
                     return true;
                 return host.queue.IsComplete({host.GetDeviceId(), rhi::QueueRole::Compute, serial});
             },
             py::arg("serial"))
        .def("wait_serial",
             [](rhi::ComputeHost &host, uint64_t serial) {
                 host.RequireAlive();
                 if (serial == 0)
                     return;
                 py::gil_scoped_release release;
                 host.queue.Wait({host.GetDeviceId(), rhi::QueueRole::Compute, serial});
             },
             py::arg("serial"))
        .def_property_readonly("max_dispatch_groups_x",
                               [](const rhi::ComputeHost &host) {
                                   host.RequireAlive();
                                   return host.device.GetCapabilities().limits.maxComputeWorkgroupCount[0];
                               })
        .def("_release_lease", &rhi::ComputeHost::ReleaseLease,
             "Release the engine teardown lease after all Python compute resources are closed")
        .def("collect",
             [](rhi::ComputeHost &host) {
                 host.Queue().RecordNativeBoundary();
                 host.Collect();
                 return host.Queue().GetPendingSubmissionCount();
             })
        .def_property_readonly(
            "queue_pressure",
            [](rhi::ComputeHost &host) {
                host.Queue().RecordNativeBoundary();
                const auto pressure = host.GetQueuePressure();
                py::dict result;
                result["frame_slots"] = pressure.frameSlots;
                result["pending_frames"] = pressure.pendingFrames;
                result["older_pending_frames"] = pressure.olderPendingFrames;
                result["recording_frames"] = pressure.recordingFrames;
                result["compute_submissions"] = pressure.computeSubmissions;
                return result;
            },
            "Non-waiting collection and original GPU pool/fence facts;no submission or graphics slot retirement")
        .def_property_readonly("identity",
                               [](rhi::ComputeHost &host) {
                                   // Leases acquired from one engine are distinct wrapper objects,
                                   // but they borrow the same ordered compute lane.  That queue is
                                   // the compatibility identity for buffers and kernels.
                                   return reinterpret_cast<uintptr_t>(&host.queue);
                               })
        .def(
            "create_buffer",
            [](rhi::ComputeHost &host, uint64_t elementCount, const std::string &scalarType, uint8_t lanes,
               bool managed, bool indirect) {
                host.Queue().RecordNativeBoundary();
                rhi::ComputeScalarType scalar;
                if (scalarType == "float32")
                    scalar = rhi::ComputeScalarType::Float32;
                else if (scalarType == "int32")
                    scalar = rhi::ComputeScalarType::Int32;
                else if (scalarType == "uint32")
                    scalar = rhi::ComputeScalarType::UInt32;
                else if (scalarType == "int64")
                    scalar = rhi::ComputeScalarType::Int64;
                else
                    throw std::invalid_argument("Compute buffer scalar_type must be float32, int32, uint32, or int64");
                const rhi::ComputeBufferDesc desc{elementCount, scalar, lanes,
                                                  indirect ? rhi::BufferUsageFlags::Indirect
                                                           : rhi::BufferUsageFlags::None};
                return managed ? rhi::ComputeBuffer::TryCreatePrivate(host, desc)
                               : std::make_shared<rhi::ComputeBuffer>(host, desc);
            },
            py::arg("element_count"), py::arg("scalar_type"), py::arg("lanes") = 1, py::kw_only(),
            py::arg("managed") = false, py::arg("indirect") = false, py::keep_alive<0, 1>())
        .def(
            "create_kernel",
            [](rhi::ComputeHost &host, py::bytes spirv, uint32_t bufferBindingCount, uint32_t pushConstantBytes) {
                host.Queue().RecordNativeBoundary();
                const auto words = bindings::DecodeSpirvBytes(spirv, "compute kernel");
                return std::make_shared<rhi::ComputeKernel>(host, words.data(), words.size(), bufferBindingCount,
                                                            pushConstantBytes);
            },
            py::arg("spirv"), py::arg("buffer_binding_count"), py::arg("push_constant_bytes") = 0,
            py::keep_alive<0, 1>())
        .def(
            "create_kernel_with_bindings",
            [](rhi::ComputeHost &host, py::bytes spirv, std::vector<uint32_t> bufferBindings,
               uint32_t pushConstantBytes) {
                host.Queue().RecordNativeBoundary();
                const auto words = bindings::DecodeSpirvBytes(spirv, "compute kernel");
                return std::make_shared<rhi::ComputeKernel>(host, words.data(), words.size(), std::move(bufferBindings),
                                                            pushConstantBytes);
            },
            py::arg("spirv"), py::arg("buffer_bindings"), py::arg("push_constant_bytes") = 0, py::keep_alive<0, 1>())
        .def(
            "_create_kernel_from_compiler",
            [](rhi::ComputeHost &host, py::bytes code, const std::vector<std::pair<uint32_t, std::string>> &bindings,
               uint32_t pushConstantBytes, const std::string &entryPoint, const std::string &target,
               const std::optional<py::bytes> &graphMetadata) {
                host.Queue().RecordNativeBoundary();
                std::vector<rhi::ComputeBufferBinding> bufferBindings;
                std::shared_ptr<const ShaderTargetCode> program;
                if (graphMetadata)
                    program = std::make_shared<const ShaderTargetCode>(
                        DecodeShaderTarget(py::cast<std::string>(*graphMetadata)));
                bufferBindings.reserve(bindings.size());
                for (const auto &[slot, type] : bindings) {
                    if (type == "uniform")
                        bufferBindings.push_back({slot, rhi::BindingType::UniformBuffer});
                    else if (type == "storage")
                        bufferBindings.push_back({slot, rhi::BindingType::StorageBuffer});
                    else if (type == "read_only_storage")
                        bufferBindings.push_back({slot, rhi::BindingType::StorageBuffer, true});
                    else
                        throw py::value_error(
                            "Compiler buffer binding type must be uniform, storage or read_only_storage");
                }
                const auto creation = program ? rhi::ComputeKernel::PipelineCreation::FirstDispatch
                                              : rhi::ComputeKernel::PipelineCreation::Immediate;
                if (target == "spirv") {
                    const auto words = bindings::DecodeSpirvBytes(code, "compiled compute kernel");
                    return std::make_shared<rhi::ComputeKernel>(
                        host, rhi::ShaderModuleDesc::FromSpirV(words.data(), words.size()), entryPoint,
                        std::move(bufferBindings), pushConstantBytes, creation,
                        std::move(program));
                }
                if (target != "wgsl")
                    throw py::value_error("Compiler target must be spirv or wgsl");
                const std::string text = code;
                return std::make_shared<rhi::ComputeKernel>(
                    host, rhi::ShaderModuleDesc::FromWgsl(text.data(), text.size()), entryPoint,
                    std::move(bufferBindings), pushConstantBytes, creation,
                    std::move(program));
            },
            py::arg("code"), py::arg("bindings"), py::arg("push_constant_bytes") = 0, py::arg("entry_point") = "main",
            py::arg("target") = "spirv", py::arg("graph_metadata") = py::none(), py::keep_alive<0, 1>())
        .def(
            "prepare_batch",
            [](rhi::ComputeHost &host, py::iterable values, py::iterable updateValues, py::iterable readValues,
               py::iterable copyValues) {
                host.Queue().RecordNativeBoundary();
                return rhi::PrepareComputeBatch(host, DecodeComputeUpdates(updateValues),
                                                DecodeComputeDispatches(values), DecodeComputeReads(readValues),
                                                DecodeComputeCopies(copyValues));
            },
            py::arg("dispatches"), py::arg("updates") = py::tuple(), py::arg("reads") = py::tuple(),
            py::arg("copies") = py::tuple(), py::keep_alive<0, 1>())
        .def(
            "prepare_work",
            [](rhi::ComputeHost &host, py::iterable slots, py::iterable ports, py::iterable dispatches) {
                host.Queue().RecordNativeBoundary();
                return std::make_shared<rhi::ComputeWorkRecipe>(host, DecodeComputeWorkSlots(host, slots),
                                                                DecodeComputeWorkPorts(ports),
                                                                DecodeComputeWorkDispatches(dispatches));
            },
            py::arg("slots"), py::arg("ports"), py::arg("dispatches"), py::keep_alive<0, 1>())
        .def(
            "dispatch_batch",
            [](rhi::ComputeHost &host, py::iterable values, py::iterable updateValues) {
                host.Queue().RecordNativeBoundary();
                rhi::SubmitComputeBatch(host, DecodeComputeUpdates(updateValues), DecodeComputeDispatches(values));
            },
            py::arg("dispatches"), py::arg("updates") = py::tuple())
        .def(
            "dispatch_batch_and_read",
            [](rhi::ComputeHost &host, py::iterable values, py::iterable updateValues, py::iterable readValues) {
                host.Queue().RecordNativeBoundary();
                auto dispatches = DecodeComputeDispatches(values);
                auto updates = DecodeComputeUpdates(updateValues);
                auto reads = DecodeComputeReads(readValues);
                std::vector<std::vector<uint8_t>> payloads;
                {
                    py::gil_scoped_release release;
                    payloads = rhi::SubmitComputeBatchAndRead(host, std::move(updates), std::move(dispatches),
                                                              std::move(reads));
                }
                py::list result;
                for (const auto &payload : payloads)
                    result.append(py::bytes(reinterpret_cast<const char *>(payload.data()), payload.size()));
                return result;
            },
            py::arg("dispatches"), py::arg("updates"), py::arg("reads"))
        .def(
            "set_profiling_enabled",
            [](rhi::ComputeHost &host, bool enabled) { return host.Queue().SetProfilingEnabled(enabled); },
            py::arg("enabled"))
        .def("get_profile",
             [](rhi::ComputeHost &host) {
                 host.Collect();
                 const auto frame = host.Queue().GetProfile();
                 py::dict result;
                 result["serial"] = frame.serial;
                 result["available"] = frame.available;
                 py::dict samples;
                 for (uint32_t i = 0; i < frame.sampleCount; ++i)
                     samples[py::str(frame.samples[i].Name())] = frame.samples[i].milliseconds;
                 result["samples_ms"] = std::move(samples);
                 return result;
             })
        .def_property_readonly("retained_upload_bytes",
                               [](const rhi::ComputeHost &host) {
                                   if (!host.IsAlive())
                                       throw std::runtime_error("Compute host has retired");
                                   return host.Queue().GetRetainedUploadBytes();
                               })
        .def("get_statistics",
             [](rhi::ComputeHost &host) {
                 host.Collect();
                 const auto statistics = host.Queue().GetStatistics();
                 const auto profile = host.Queue().GetProfile();
                 py::dict result;
                 result["submission_count"] = statistics.submissionCount;
                 result["dispatch_count"] = statistics.dispatchCount;
                 result["upload_request_count"] = statistics.uploadRequestCount;
                 result["upload_bytes"] = statistics.uploadBytes;
                 result["copy_request_count"] = statistics.copyRequestCount;
                 result["copy_bytes"] = statistics.copyBytes;
                 result["readback_request_count"] = statistics.readbackRequestCount;
                 result["readback_bytes"] = statistics.readbackBytes;
                 result["staging_allocation_count"] = statistics.stagingAllocationCount;
                 result["host_map_count"] = statistics.hostMapCount;
                 result["native_boundary_count"] = statistics.nativeBoundaryCount;
                 result["wait_count"] = statistics.waitCount;
                 result["cpu_submit_ms"] = statistics.cpuSubmitMilliseconds;
                 result["wait_ms"] = statistics.waitMilliseconds;
                 result["gpu_profiled_submission_count"] = statistics.gpuProfiledSubmissionCount;
                 result["gpu_elapsed_total_ms"] = statistics.gpuElapsedTotalMilliseconds;
                 result["pending_submission_count"] = host.Queue().GetPendingSubmissionCount();
                 result["gpu_profile_available"] = profile.available;
                 result["gpu_profile_serial"] = profile.serial;
                 double gpuMilliseconds = 0.0;
                 for (uint32_t i = 0; i < profile.sampleCount; ++i)
                     gpuMilliseconds += profile.samples[i].milliseconds;
                 result["gpu_time_ms"] = profile.available ? py::cast(gpuMilliseconds) : py::none();
                 return result;
             })
        .def("reset_statistics", [](rhi::ComputeHost &host) { host.Queue().ResetStatistics(); });

    py::class_<rhi::TensorBuffer, std::shared_ptr<rhi::TensorBuffer>>(m, "_TensorBuffer")
        .def_static(
            "create_cpu",
            [](std::vector<int64_t> shape, const std::string &dtypeName, std::optional<py::bytes> initialBytes) {
                const auto dtype = rhi::TensorDTypeFromName(dtypeName);
                if (!initialBytes)
                    return rhi::TensorBuffer::CreateCpu(std::move(shape), dtype, nullptr);
                const std::string raw = *initialBytes;
                const uint64_t expected = rhi::TensorDTypeStorageBytes(
                    dtype, [&] {
                        uint64_t n = 1;
                        for (int64_t d : shape)
                            n *= static_cast<uint64_t>(std::max<int64_t>(0, d));
                        return n;
                    }());
                if (raw.size() < expected)
                    throw py::value_error("Initial byte payload is smaller than logical TensorBuffer byte size");
                return rhi::TensorBuffer::CreateCpu(std::move(shape), dtype, expected ? raw.data() : nullptr);
            },
            py::arg("shape"), py::arg("dtype"), py::arg("initial_bytes") = py::none())
        .def_static(
            "borrow_cpu",
            [](py::buffer ownerBuf, std::vector<int64_t> shape, std::vector<int64_t> strides, int64_t storageOffset,
               const std::string &dtypeName, bool readOnly) {
                py::buffer_info info = ownerBuf.request(!readOnly);
                const auto dtype = rhi::TensorDTypeFromName(dtypeName);
                const uint64_t totalBytes =
                    static_cast<uint64_t>(std::max<py::ssize_t>(0, info.size)) * static_cast<uint64_t>(info.itemsize);
                auto pin = MakePyObjectPin(py::reinterpret_borrow<py::object>(ownerBuf));
                return rhi::TensorBuffer::BorrowCpu(info.ptr, totalBytes, std::move(shape), std::move(strides),
                                                    storageOffset, dtype, readOnly || info.readonly, std::move(pin));
            },
            py::arg("buffer"), py::arg("shape"), py::arg("strides"), py::arg("storage_offset") = 0,
            py::arg("dtype") = "float32", py::arg("readonly") = false)
        .def_static(
            "create_gpu",
            [](rhi::ComputeHost &host, std::vector<int64_t> shape, const std::string &dtypeName) {
                host.Queue().RecordNativeBoundary();
                return rhi::TensorBuffer::CreateGpu(host, std::move(shape), rhi::TensorDTypeFromName(dtypeName));
            },
            py::arg("host"), py::arg("shape"), py::arg("dtype") = "float32")
        .def_static(
            "from_compute_buffer",
            [](std::shared_ptr<rhi::ComputeBuffer> buffer, std::vector<int64_t> shape,
               std::optional<std::vector<int64_t>> strides, int64_t storageOffset, uint64_t baseByteOffset,
               const std::string &dtypeName, bool readOnly) {
                return rhi::TensorBuffer::FromComputeBuffer(std::move(buffer), std::move(shape), std::move(strides),
                                                            storageOffset, baseByteOffset,
                                                            rhi::TensorDTypeFromName(dtypeName), readOnly);
            },
            py::arg("buffer"), py::arg("shape"), py::arg("strides") = py::none(), py::arg("storage_offset") = 0,
            py::arg("base_byte_offset") = 0, py::arg("dtype") = "float32", py::arg("readonly") = false)
        .def_static("from_dlpack", &ImportTensorBufferDLPack, py::arg("source"))
        .def("export_dlpack", &ExportTensorBufferDLPack)
        .def("__dlpack_device__",
             [](const rhi::TensorBuffer &tb) {
                 if (tb.GetDevice() == rhi::TensorDevice::Cpu)
                     return py::make_tuple(static_cast<int>(kInxDLCPU), 0);
                 const auto &gpuBuf = tb.GetGpuBuffer();
                 if (gpuBuf && gpuBuf->GetHost().device.GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::Wgsl)
                     return py::make_tuple(static_cast<int>(kInxDLWebGPU), 0);
                 return py::make_tuple(static_cast<int>(kInxDLVulkan), 0);
             })
        .def(
            "__dlpack__",
            [](const std::shared_ptr<rhi::TensorBuffer> &tb, py::object /*stream*/, py::object /*max_version*/,
               py::object dlDevice, py::object copyFlag) {
                if (!tb)
                    throw py::value_error("Cannot export null TensorBuffer to DLPack");
                int ownType = kInxDLCPU;
                if (tb->GetDevice() == rhi::TensorDevice::Gpu) {
                    const auto &gpuBuf = tb->GetGpuBuffer();
                    ownType = (gpuBuf && gpuBuf->GetHost().device.GetShaderSourceLanguage() == rhi::ShaderSourceLanguage::Wgsl)
                                  ? kInxDLWebGPU
                                  : kInxDLVulkan;
                }
                int reqType = ownType;
                int reqId = 0;
                if (!dlDevice.is_none()) {
                    auto devTuple = py::cast<std::pair<int, int>>(dlDevice);
                    reqType = devTuple.first;
                    reqId = devTuple.second;
                }
                if (reqId != 0 || (reqType != kInxDLCPU && reqType != kInxDLVulkan && reqType != kInxDLWebGPU))
                    throw py::buffer_error("Unsupported requested dl_device for _TensorBuffer");
                const bool explicitNoCopy = !copyFlag.is_none() && !py::cast<bool>(copyFlag);
                const bool explicitCopy = !copyFlag.is_none() && py::cast<bool>(copyFlag);
                if (reqType != ownType) {
                    if (explicitNoCopy)
                        throw py::buffer_error("Cannot export _TensorBuffer across devices with copy=False");
                    if (reqType == kInxDLCPU && tb->GetDevice() == rhi::TensorDevice::Gpu) {
                        if (!tb->IsContiguous() || !tb->GetGpuBuffer())
                            throw py::buffer_error("Cross-device GPU->CPU DLPack export requires a contiguous GPU _TensorBuffer");
                        const uint64_t logicalBytes = tb->GetLogicalByteSize();
                        const uint64_t alignedBytes = ((std::max<uint64_t>(4u, logicalBytes) + 3u) / 4u) * 4u;
                        const uint64_t off = tb->GetEffectiveByteOffset();
                        if (off + alignedBytes > tb->GetGpuBuffer()->GetByteSize())
                            throw py::buffer_error("GPU _TensorBuffer range exceeds ComputeBuffer allocation");
                        auto &host = tb->GetGpuBuffer()->GetHost();
                        auto batches = rhi::ReadComputeBatch(host, {{tb->GetGpuBuffer(), off, alignedBytes}});
                        auto cpuCopy = rhi::TensorBuffer::CreateCpu(
                            tb->GetShape(), tb->GetDType(), logicalBytes ? batches[0].data() : nullptr, tb->GetQuantSpec());
                        return ExportTensorBufferDLPack(cpuCopy);
                    }
                    throw py::buffer_error("Direct CPU->GPU _TensorBuffer DLPack export requires explicit host upload");
                }
                if (explicitCopy && tb->GetDevice() == rhi::TensorDevice::Cpu && tb->IsContiguous()) {
                    auto cloned = rhi::TensorBuffer::CreateCpu(
                        tb->GetShape(), tb->GetDType(),
                        tb->GetLogicalByteSize() ? tb->GetCpuDataPtr() : nullptr, tb->GetQuantSpec());
                    return ExportTensorBufferDLPack(cloned);
                }
                return ExportTensorBufferDLPack(tb);
            },
            py::arg("stream") = py::none(), py::arg("max_version") = py::none(),
            py::arg("dl_device") = py::none(), py::arg("copy") = py::none())
        .def_property_readonly(
            "device",
            [](const rhi::TensorBuffer &tb) { return tb.GetDevice() == rhi::TensorDevice::Gpu ? "gpu" : "cpu"; })
        .def_property_readonly("dtype", [](const rhi::TensorBuffer &tb) { return rhi::TensorDTypeName(tb.GetDType()); })
        .def_property_readonly("shape",
                               [](const rhi::TensorBuffer &tb) {
                                   py::tuple t(tb.GetShape().size());
                                   for (size_t i = 0; i < tb.GetShape().size(); ++i)
                                       t[i] = tb.GetShape()[i];
                                   return t;
                               })
        .def_property_readonly("strides",
                               [](const rhi::TensorBuffer &tb) {
                                   py::tuple t(tb.GetStrides().size());
                                   for (size_t i = 0; i < tb.GetStrides().size(); ++i)
                                       t[i] = tb.GetStrides()[i];
                                   return t;
                               })
        .def_property_readonly("ndim", &rhi::TensorBuffer::GetNdim)
        .def_property_readonly("storage_offset", &rhi::TensorBuffer::GetStorageOffset)
        .def_property_readonly("base_byte_offset", &rhi::TensorBuffer::GetBaseByteOffset)
        .def_property_readonly("effective_byte_offset", &rhi::TensorBuffer::GetEffectiveByteOffset)
        .def_property_readonly("numel", &rhi::TensorBuffer::GetNumel)
        .def_property_readonly("nbytes", &rhi::TensorBuffer::GetLogicalByteSize)
        .def_property_readonly("is_contiguous", &rhi::TensorBuffer::IsContiguous)
        .def_property_readonly("is_readonly", &rhi::TensorBuffer::IsReadOnly)
        .def_property_readonly("gpu_buffer", &rhi::TensorBuffer::GetGpuBuffer)
        .def_property_readonly("backing_buffer", &rhi::TensorBuffer::GetGpuBuffer)
        .def(
            "cpu_memoryview",
            [](const std::shared_ptr<rhi::TensorBuffer> &tb) {
                if (!tb || tb->GetDevice() != rhi::TensorDevice::Cpu || !tb->GetCpuStorage())
                    throw py::buffer_error("TensorBuffer is not backed by CPU memory");
                const auto &storage = tb->GetCpuStorage();
                const auto size = static_cast<py::ssize_t>(storage->GetByteSize());
                if (storage->IsReadOnly() || tb->IsReadOnly())
                    return py::memoryview::from_memory(static_cast<const void *>(storage->Data()), size);
                return py::memoryview::from_memory(storage->Data(), size);
            },
            py::keep_alive<0, 1>())
        .def("as_strided", &rhi::TensorBuffer::AsStrided, py::arg("shape"), py::arg("strides"),
             py::arg("storage_offset") = 0)
        .def("reshape_view", &rhi::TensorBuffer::ReshapeView, py::arg("shape"))
        .def("transpose", &rhi::TensorBuffer::Transpose, py::arg("dim0"), py::arg("dim1"))
        .def("permute", &rhi::TensorBuffer::Permute, py::arg("dims"))
        .def("expand", &rhi::TensorBuffer::Expand, py::arg("sizes"))
        .def("slice", &rhi::TensorBuffer::Slice, py::arg("dim"), py::arg("start"), py::arg("stop"),
             py::arg("step") = 1)
        .def(
            "copy_from_texture",
            [](const std::shared_ptr<rhi::TensorBuffer> &tb, rhi::ComputeHost &host, const rhi::RenderTexture &texture,
               uint32_t mipLevel, uint32_t arrayLayer, bool wait) {
                if (!tb || tb->GetDevice() != rhi::TensorDevice::Gpu || !tb->GetGpuBuffer())
                    throw py::value_error("copy_from_texture requires a GPU TensorBuffer");
                if (tb->IsReadOnly())
                    throw py::value_error("copy_from_texture requires a writable TensorBuffer");
                if (!tb->IsContiguous())
                    throw py::value_error("copy_from_texture requires a contiguous TensorBuffer");
                const auto gen = texture.Acquire();
                if (!gen || !gen->color)
                    return false;
                host.Queue().RecordNativeBoundary();
                rhi::ComputeSubmissionResources resources{};
                resources.retained = std::make_shared<std::pair<std::shared_ptr<rhi::TensorBuffer>,
                                                                std::shared_ptr<const rhi::RenderTextureGeneration>>>(
                    tb, gen);
                const auto handoffLayout =
                    rhi::RenderTextureHandoffLayout(gen->color->GetFormat(), rhi::SampleCount::One, false);
                const auto oldLayout =
                    gen->graphLayoutsInitialized ? handoffLayout : rhi::TextureLayout::Undefined;
                const auto ticket = host.Queue().Submit(
                    [tb, &texture, gen, oldLayout, handoffLayout, mipLevel, arrayLayer](rhi::ComputeRecordingContext &ctx) {
                        rhi::TextureAccessBarrier toSrc{};
                        toSrc.texture = gen->color->GetTexture();
                        toSrc.aspect = rhi::TextureAspect::Color;
                        toSrc.oldLayout = oldLayout;
                        toSrc.newLayout = rhi::TextureLayout::TransferSource;
                        toSrc.srcAccess = rhi::Access::MemoryWrite;
                        toSrc.dstAccess = rhi::Access::TransferRead;
                        toSrc.srcStage = rhi::PipelineStage::AllCommands;
                        toSrc.dstStage = rhi::PipelineStage::Transfer;
                        ctx.TransitionTexture(toSrc);
                        const bool ok = tb->RecordCopyFromTexture(ctx.Transfer(), texture, mipLevel, arrayLayer);
                        rhi::TextureAccessBarrier toHandoff{};
                        toHandoff.texture = gen->color->GetTexture();
                        toHandoff.aspect = rhi::TextureAspect::Color;
                        toHandoff.oldLayout = rhi::TextureLayout::TransferSource;
                        toHandoff.newLayout = handoffLayout;
                        toHandoff.srcAccess = rhi::Access::TransferRead;
                        toHandoff.dstAccess = rhi::Access::MemoryRead;
                        toHandoff.srcStage = rhi::PipelineStage::Transfer;
                        toHandoff.dstStage = rhi::PipelineStage::AllCommands;
                        ctx.TransitionTexture(toHandoff);
                        if (ok) {
                            ctx.PipelineBarrier(rhi::PipelineStage::Transfer, rhi::Access::TransferWrite,
                                                rhi::PipelineStage::ComputeShader,
                                                rhi::Access::ShaderRead | rhi::Access::ShaderWrite);
                        }
                        return ok;
                    },
                    std::move(resources));
                if (ticket.IsValid()) {
                    gen->graphLayoutsInitialized = true;
                    const uint64_t off = tb->GetEffectiveByteOffset();
                    const uint64_t end = std::min<uint64_t>(
                        tb->GetGpuBuffer()->GetByteSize(),
                        off + ((std::max<uint64_t>(4u, tb->GetLogicalByteSize()) + 3u) / 4u) * 4u);
                    intervals::Set covered;
                    if (end > off)
                        intervals::Add(covered, off, end);
                    tb->GetGpuBuffer()->GetAllocation()->PublishGraphValue(ticket, rhi::QueueRole::Compute, covered,
                                                                           covered);
                    if (wait) {
                        py::gil_scoped_release release;
                        host.Queue().Wait(ticket);
                    }
                }
                return ticket.IsValid();
            },
            py::arg("host"), py::arg("texture"), py::arg("mip_level") = 0, py::arg("array_layer") = 0,
            py::arg("wait") = false)
        .def(
            "copy_to_texture",
            [](const std::shared_ptr<rhi::TensorBuffer> &tb, rhi::ComputeHost &host, const rhi::RenderTexture &texture,
               uint32_t mipLevel, uint32_t arrayLayer, bool wait) {
                if (!tb || tb->GetDevice() != rhi::TensorDevice::Gpu || !tb->GetGpuBuffer())
                    throw py::value_error("copy_to_texture requires a GPU TensorBuffer");
                if (!tb->IsContiguous())
                    throw py::value_error("copy_to_texture requires a contiguous TensorBuffer");
                const auto gen = texture.Acquire();
                if (!gen || !gen->color)
                    return false;
                host.Queue().RecordNativeBoundary();
                rhi::ComputeSubmissionResources resources{};
                resources.retained = std::make_shared<std::pair<std::shared_ptr<rhi::TensorBuffer>,
                                                                std::shared_ptr<const rhi::RenderTextureGeneration>>>(
                    tb, gen);
                const auto producer = tb->GetGpuBuffer()->GetLastWriteSubmission();
                const auto handoffLayout =
                    rhi::RenderTextureHandoffLayout(gen->color->GetFormat(), rhi::SampleCount::One, false);
                const auto oldLayout =
                    gen->graphLayoutsInitialized ? handoffLayout : rhi::TextureLayout::Undefined;
                const auto ticket = host.Queue().Submit(
                    [tb, &texture, gen, oldLayout, handoffLayout, mipLevel, arrayLayer, producer](rhi::ComputeRecordingContext &ctx) {
                        if (producer.IsValid())
                            ctx.Require(producer);
                        ctx.PipelineBarrier(rhi::PipelineStage::ComputeShader, rhi::Access::ShaderWrite,
                                            rhi::PipelineStage::Transfer, rhi::Access::TransferRead);
                        rhi::TextureAccessBarrier toDst{};
                        toDst.texture = gen->color->GetTexture();
                        toDst.aspect = rhi::TextureAspect::Color;
                        toDst.oldLayout = oldLayout;
                        toDst.newLayout = rhi::TextureLayout::TransferDestination;
                        toDst.srcAccess = rhi::Access::MemoryRead | rhi::Access::MemoryWrite;
                        toDst.dstAccess = rhi::Access::TransferWrite;
                        toDst.srcStage = rhi::PipelineStage::AllCommands;
                        toDst.dstStage = rhi::PipelineStage::Transfer;
                        ctx.TransitionTexture(toDst);
                        const bool ok = tb->RecordCopyToTexture(ctx.Transfer(), texture, mipLevel, arrayLayer);
                        rhi::TextureAccessBarrier toHandoff{};
                        toHandoff.texture = gen->color->GetTexture();
                        toHandoff.aspect = rhi::TextureAspect::Color;
                        toHandoff.oldLayout = rhi::TextureLayout::TransferDestination;
                        toHandoff.newLayout = handoffLayout;
                        toHandoff.srcAccess = rhi::Access::TransferWrite;
                        toHandoff.dstAccess = rhi::Access::MemoryRead;
                        toHandoff.srcStage = rhi::PipelineStage::Transfer;
                        toHandoff.dstStage = rhi::PipelineStage::AllCommands;
                        ctx.TransitionTexture(toHandoff);
                        return ok;
                    },
                    std::move(resources));
                if (ticket.IsValid()) {
                    gen->graphLayoutsInitialized = true;
                    if (wait) {
                        py::gil_scoped_release release;
                        host.Queue().Wait(ticket);
                    }
                }
                return ticket.IsValid();
            },
            py::arg("host"), py::arg("texture"), py::arg("mip_level") = 0, py::arg("array_layer") = 0,
            py::arg("wait") = false);
}
