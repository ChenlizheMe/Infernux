// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuConstraintAdjoint.h"
#include "InxPhyGpuStepBuilder.h"

#include <cmath>

namespace infernux::physics::inxphygpu
{

PreparedConstraintAdjoint
PrepareConstraintAdjoint(rhi::ComputeHost &host, const InxPhyGpuConstraintTape &tape, uint32_t world, uint32_t substep,
                         const std::shared_ptr<rhi::ComputeBuffer> &seed, uint32_t iterations, float tolerance)
{
    using namespace detail;
    using Usage = rhi::BufferUsageFlags;
    using Scalar = rhi::ComputeScalarType;
    using Buffer = std::shared_ptr<rhi::ComputeBuffer>;
    using Binding = std::pair<Buffer, rhi::ComputeBufferAccess>;

    if (world >= tape.worlds || substep >= tape.substeps.size())
        throw std::out_of_range("Constraint adjoint tape world or substep is out of range");
    if (iterations == 0 || !std::isfinite(tolerance) || tolerance <= 0.0f || tolerance >= 1.0f)
        throw std::invalid_argument("Constraint adjoint requires positive iterations and tolerance in (0, 1)");
    if (!seed || !host.SharesServicesWith(seed->GetHost()) || seed->GetDesc().scalarType != Scalar::Float32 ||
        seed->GetDesc().lanes != 1 || seed->GetByteSize() != uint64_t{tape.dofs} * sizeof(float))
        throw std::invalid_argument("Constraint adjoint seed requires one f32 value per DOF on the recording device");

    const auto &record = tape.substeps[substep];
    const auto get = [&record](ConstraintTapeBuffer field) -> const Buffer & { return record[static_cast<size_t>(field)]; };
    const auto &settings = get(ConstraintTapeBuffer::Settings);
    if (!host.SharesServicesWith(settings->GetHost()))
        throw std::invalid_argument("Constraint adjoint tape belongs to a different compute device");
    const auto language = host.device.GetShaderSourceLanguage();
    if (language != rhi::ShaderSourceLanguage::SpirV && language != rhi::ShaderSourceLanguage::Wgsl)
        throw std::invalid_argument("Unsupported InxPhyGPU adjoint shader target");
    const auto target = language == rhi::ShaderSourceLanguage::SpirV ? ShaderCodeTarget::SpirV : ShaderCodeTarget::Wgsl;
    StepBuilder builder(host, target, tape.worlds);
    const auto kernel = [&builder](std::string_view entry, std::initializer_list<uint32_t> bindings) {
        return builder.Kernel("constraint_pcg", entry, bindings);
    };
    const auto makeBuffer = [&host](uint64_t words, Scalar scalar = Scalar::Float32, Usage use = Usage::None) {
        return std::make_shared<rhi::ComputeBuffer>(host, rhi::ComputeBufferDesc{words, scalar, 1, Usage::Storage | use});
    };
    const auto bind = [](std::shared_ptr<rhi::ComputeKernel> shader, uint32_t groups,
                         std::initializer_list<Binding> bindings) {
        rhi::ComputeDispatchDesc dispatch;
        dispatch.kernel = std::move(shader);
        dispatch.groupCountX = groups;
        LinearGrid(dispatch);
        dispatch.proof.emplace();
        for (const auto &[buffer, access] : bindings) {
            const rhi::ComputeBindingRange range{static_cast<uint32_t>(dispatch.buffers.size()), 0,
                                                 buffer->GetByteSize()};
            dispatch.buffers.push_back(buffer);
            dispatch.bufferAccesses.push_back(access);
            if (access != W)
                dispatch.proof->reads.push_back(range);
            if (access != R)
                dispatch.proof->writes.push_back(range);
        }
        return dispatch;
    };
    const auto groups = [](uint64_t items) { return static_cast<uint32_t>((items - 1) / 64 + 1); };
    const uint64_t dofs = uint64_t{tape.worlds} * tape.dofs;
    const uint64_t rows = uint64_t{tape.worlds} * tape.rowCapacity;
    const auto parameters = makeBuffer(4, Scalar::UInt32, Usage::TransferDestination);
    const ModelWords options{world, FloatWord(tolerance * tolerance), 0, 0};
    const auto *bytes = reinterpret_cast<const uint8_t *>(options.data());

    const auto vectors = makeBuffer(4ull * tape.dofs);
    const auto direction = makeBuffer(dofs);
    const auto product = makeBuffer(dofs);
    const auto projected = makeBuffer(rows);
    const auto curved = makeBuffer(rows);
    const auto control = makeBuffer(4, Scalar::UInt32);
    auto forceGradient = makeBuffer(tape.dofs, Scalar::Float32, Usage::TransferSource);
    auto referenceGradient = makeBuffer(tape.rowCapacity, Scalar::Float32, Usage::TransferSource);
    auto diagnostics = makeBuffer(4, Scalar::UInt32, Usage::TransferSource);

    const auto &topology = get(ConstraintTapeBuffer::MassTopology);
    const auto &mass = get(ConstraintTapeBuffer::Mass);
    constexpr auto apply = "constraint_adjoint";
    const std::vector matvec{
        bind(builder.Kernel(apply, "project_constraint_direction", {0, 1, 2, 3, 4, 5}), groups(rows),
             {{settings, R}, {get(ConstraintTapeBuffer::Counts), R}, {get(ConstraintTapeBuffer::Rows), R},
              {get(ConstraintTapeBuffer::Columns), R}, {direction, R}, {projected, W}}),
        bind(builder.Kernel(apply, "apply_constraint_curvature", {0, 1, 2, 6, 7, 8, 9}), groups(rows),
             {{settings, R}, {get(ConstraintTapeBuffer::Counts), R}, {get(ConstraintTapeBuffer::Rows), R},
              {projected, R}, {get(ConstraintTapeBuffer::RowStates), R}, {get(ConstraintTapeBuffer::Contacts), R},
              {curved, W}}),
        bind(builder.Kernel(apply, "gather_stationarity_direction", {0, 4, 10, 11, 12, 13, 14, 15}), groups(dofs),
             {{settings, R}, {direction, R}, {curved, R}, {get(ConstraintTapeBuffer::TransposeOffsets), R},
              {get(ConstraintTapeBuffer::TransposeEntries), R}, {topology, R}, {mass, R}, {product, W}}),
    };
    auto iteration = matvec;
    iteration.push_back(bind(kernel("advance_iteration", {0, 1, 5, 6, 7, 8}), 1,
                             {{settings, R}, {parameters, R}, {vectors, RW}, {direction, RW}, {control, RW}, {product, R}}));
    auto block = rhi::PrepareComputeDispatchBlock(host, std::move(iteration));
    std::vector dispatches{
        bind(kernel("initialize_vectors", {0, 1, 2, 3, 4, 5, 6}), groups(dofs),
             {{settings, R}, {parameters, R}, {seed, R}, {topology, R}, {mass, R}, {vectors, W}, {direction, W}}),
        bind(kernel("initialize_control", {0, 5, 7}), 1, {{settings, R}, {vectors, R}, {control, W}}),
    };
    const auto afterInitialization = static_cast<uint32_t>(dispatches.size());
    dispatches.push_back(bind(kernel("verify_direction", {0, 1, 5, 6, 9}), groups(tape.dofs),
                              {{settings, R}, {parameters, R}, {vectors, R}, {direction, RW}, {forceGradient, W}}));
    dispatches.insert(dispatches.end(), matvec.begin(), matvec.end());
    dispatches.push_back(bind(kernel("write_reference_gradient", {0, 1, 11, 12}), groups(tape.rowCapacity),
                              {{settings, R}, {parameters, R}, {curved, R}, {referenceGradient, W}}));
    dispatches.push_back(bind(kernel("report_residual", {0, 1, 2, 7, 8, 10}), 1,
                              {{settings, R}, {parameters, R}, {seed, R}, {control, R}, {product, R}, {diagnostics, W}}));
    auto batch = rhi::PrepareComputeBatch(host, {{parameters, 0, {bytes, bytes + sizeof(options)}}},
                                          std::move(dispatches), {}, {}, {{std::move(block), iterations, afterInitialization}},
                                          rhi::ComputeBatchSignature::Omit);
    return {std::move(batch), std::move(forceGradient), std::move(referenceGradient), std::move(diagnostics)};
}

} // namespace infernux::physics::inxphygpu
