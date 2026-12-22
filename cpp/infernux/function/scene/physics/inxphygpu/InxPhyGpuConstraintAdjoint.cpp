// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuConstraintAdjoint.h"
#include "InxPhyGpuStepBuilder.h"

#include <cmath>

namespace infernux::physics::inxphygpu
{

PreparedConstraintAdjoint PrepareConstraintAdjoint(rhi::ComputeHost &host, const InxPhyGpuConstraintTape &tape,
                                                   uint32_t world, uint32_t substep,
                                                   const std::shared_ptr<rhi::ComputeBuffer> &seed, uint32_t iterations,
                                                   float tolerance)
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
    const auto get = [&record](ConstraintTapeBuffer field) -> const Buffer & {
        return record[static_cast<size_t>(field)];
    };
    const auto &settings = get(ConstraintTapeBuffer::Settings);
    if (!host.SharesServicesWith(settings->GetHost()))
        throw std::invalid_argument("Constraint adjoint tape belongs to a different compute device");
    const auto language = host.device.GetShaderSourceLanguage();
    if (language != rhi::ShaderSourceLanguage::SpirV && language != rhi::ShaderSourceLanguage::Wgsl)
        throw std::invalid_argument("Unsupported InxPhyGPU adjoint shader target");
    const auto target = language == rhi::ShaderSourceLanguage::SpirV ? ShaderCodeTarget::SpirV : ShaderCodeTarget::Wgsl;
    StepBuilder builder(host, target, tape.worlds);
    const auto kernel = [&builder](std::string_view entry, std::initializer_list<uint32_t> bindings) {
        return builder.Kernel("constraint_kkt", entry, bindings);
    };
    const auto makeBuffer = [&host](uint64_t words, Scalar scalar = Scalar::Float32, Usage use = Usage::None) {
        return std::make_shared<rhi::ComputeBuffer>(host,
                                                    rhi::ComputeBufferDesc{words, scalar, 1, Usage::Storage | use});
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
    const uint64_t extent = uint64_t{tape.dofs} + tape.rowCapacity;
    if (extent > UINT32_MAX)
        throw std::length_error("Constraint adjoint system exceeds uint32 indexing");
    const auto parameters = makeBuffer(8, Scalar::UInt32, Usage::TransferDestination);
    const ModelWords options[]{{world, tape.dofs, tape.rowCapacity, tape.columnCapacity},
                               {tape.worlds, FloatWord(tolerance * tolerance), 0, 0}};
    const auto *bytes = reinterpret_cast<const uint8_t *>(options);

    const auto laws = makeBuffer(4ull * tape.rowCapacity);
    const auto scaling = makeBuffer(extent);
    const auto vectors = makeBuffer(5 * extent);
    const auto physical = makeBuffer(extent);
    const auto product = makeBuffer(extent);
    const auto rowWork = makeBuffer(2ull * tape.rowCapacity);
    const auto control = makeBuffer(10);
    auto forceGradient = makeBuffer(tape.dofs, Scalar::Float32, Usage::TransferSource);
    auto referenceGradient = makeBuffer(tape.rowCapacity, Scalar::Float32, Usage::TransferSource);
    auto diagnostics = makeBuffer(4, Scalar::UInt32, Usage::TransferSource);

    const auto &counts = get(ConstraintTapeBuffer::Counts);
    const auto &rows = get(ConstraintTapeBuffer::Rows);
    const auto &columns = get(ConstraintTapeBuffer::Columns);
    const auto &topology = get(ConstraintTapeBuffer::MassTopology);
    const auto &mass = get(ConstraintTapeBuffer::Mass);
    const auto rowGroups = groups(tape.rowCapacity);
    const std::vector matvec{
        bind(kernel("project_rows", {0, 1, 2, 3, 9, 14, 15}), rowGroups,
             {{parameters, R}, {counts, R}, {rows, R}, {columns, R}, {laws, R}, {physical, R}, {rowWork, W}}),
        bind(kernel("apply_momentum", {0, 5, 6, 7, 8, 14, 15, 16}), groups(tape.dofs),
             {{parameters, R},
              {topology, R},
              {mass, R},
              {get(ConstraintTapeBuffer::TransposeOffsets), R},
              {get(ConstraintTapeBuffer::TransposeEntries), R},
              {physical, R},
              {rowWork, R},
              {product, W}}),
        bind(kernel("apply_constitutive_law", {0, 1, 9, 14, 15, 16}), rowGroups,
             {{parameters, R}, {counts, R}, {laws, R}, {physical, R}, {rowWork, R}, {product, RW}}),
    };
    auto iteration = matvec;
    iteration.push_back(
        bind(kernel("advance_minres", {0, 1, 10, 12, 13, 14, 16}), 1,
             {{parameters, R}, {counts, R}, {scaling, R}, {vectors, RW}, {control, RW}, {physical, W}, {product, R}}));
    auto block = rhi::PrepareComputeDispatchBlock(host, std::move(iteration));
    std::vector dispatches{
        bind(kernel("freeze_row_law", {0, 1, 2, 4, 9}), rowGroups,
             {{parameters, R}, {counts, R}, {rows, R}, {get(ConstraintTapeBuffer::RowStates), R}, {laws, W}}),
        bind(kernel("scale_equations", {0, 2, 3, 5, 6, 9, 10}), groups(extent),
             {{parameters, R}, {rows, R}, {columns, R}, {topology, R}, {mass, R}, {laws, R}, {scaling, W}}),
        bind(kernel("initialize_minres", {0, 1, 10, 11, 12, 13, 14}), 1,
             {{parameters, R}, {counts, R}, {scaling, R}, {seed, R}, {vectors, W}, {control, W}, {physical, W}}),
    };
    const auto afterInitialization = static_cast<uint32_t>(dispatches.size());
    dispatches.push_back(
        bind(kernel("unpack_solution", {0, 1, 10, 12, 14, 17}), groups(extent),
             {{parameters, R}, {counts, R}, {scaling, R}, {vectors, R}, {physical, W}, {forceGradient, W}}));
    dispatches.insert(dispatches.end(), matvec.begin(), matvec.end());
    dispatches.push_back(bind(kernel("write_reference_gradient", {0, 1, 15, 18}), rowGroups,
                              {{parameters, R}, {counts, R}, {rowWork, R}, {referenceGradient, W}}));
    dispatches.push_back(bind(kernel("verify_residual", {0, 1, 11, 13, 16, 19}), 1,
                              {{parameters, R}, {counts, R}, {seed, R}, {control, R}, {product, R}, {diagnostics, W}}));
    auto batch = rhi::PrepareComputeBatch(
        host, {{parameters, 0, {bytes, bytes + sizeof(options)}}}, std::move(dispatches), {}, {},
        {{std::move(block), iterations, afterInitialization}}, rhi::ComputeBatchSignature::Omit);
    return {std::move(batch), std::move(forceGradient), std::move(referenceGradient), std::move(diagnostics)};
}

} // namespace infernux::physics::inxphygpu
