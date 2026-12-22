#include "RenderGraphWork.h"
#include "RenderGraphTemporalHistory.h"
#include "RenderViewSchedule.h"
#include "RhiRenderGraphProgram.h"
#include "raytracing/RayWorldMaterials.h"
#include "rhi/ComputePassContext.h"
#include "rhi/RenderViewContext.h"
#include "rhi/RhiBuffer.h"
#include "rhi/RhiComputeBuffer.h"
#include "rhi/RhiComputeKernel.h"

#include <algorithm>
#include <stdexcept>

namespace infernux
{
namespace
{
const std::string &GraphReadResource(const GraphPassDesc &pass, const ShaderResourceLayout &resource)
{
    auto port = resource.name;
    if (resource.binding.type == rhi::BindingType::Sampler) {
        if (port == "ray_color_sampler")
            port = "ray_color_pages";
        else if (port == "ray_data_sampler")
            port = "ray_data_pages";
    }
    const auto &inputs = pass.PrimaryCommand()->inputBindings;
    const auto binding =
        std::find_if(inputs.begin(), inputs.end(), [&](const auto &item) { return item.first == port; });
    if (binding == inputs.end())
        throw std::invalid_argument("Graph compute input is not bound: " + pass.name + "." + port);
    return binding->second;
}

rhi::ComputeGraphReads::Buffer GraphComputeBufferRead(const GraphPassDesc &pass, const GraphBufferDesc &buffer,
                                                      const ShaderResourceLayout &resource,
                                                      const rhi::ComputeBuffer &owner)
{
    const auto &layout = owner.GetDesc();
    const auto &value = resource.value;
    const bool scalarMatches =
        (value.scalar == ShaderScalarKind::Float32 && layout.scalarType == rhi::ComputeScalarType::Float32) ||
        (value.scalar == ShaderScalarKind::Int32 && layout.scalarType == rhi::ComputeScalarType::Int32) ||
        (value.scalar == ShaderScalarKind::UInt32 && layout.scalarType == rhi::ComputeScalarType::UInt32);
    const auto label = pass.name + "." + resource.name;
    const auto stride = layout.GetElementStride();
    if ((value.kind != ShaderValueKind::Scalar && value.kind != ShaderValueKind::Vector) || !scalarMatches ||
        value.columns != layout.lanes || resource.elementStride != stride)
        throw std::invalid_argument("Graph compute input '" + label + "' does not match buffer '" + buffer.name +
                                    "' element layout");
    const auto &capabilities = owner.GetHost().device.GetCapabilities();
    if (buffer.byteOffset % stride != 0 || buffer.byteSize % stride != 0 ||
        !capabilities.IsStorageBufferRangeValid(buffer.byteOffset, buffer.byteSize) ||
        buffer.byteOffset > owner.GetByteSize() || buffer.byteSize > owner.GetByteSize() - buffer.byteOffset)
        throw std::invalid_argument("Graph compute input '" + label + "' has an unsupported storage binding range");
    auto allocation = owner.GetAllocation();
    return {allocation->GetBuffer(), buffer.byteOffset, buffer.byteSize, std::move(allocation)};
}

struct ReflectedWorkTexture
{
    std::string resource;
    bool sampled = false;
    bool sampler = false;
    bool storageRead = false;
    bool storageWrite = false;

    [[nodiscard]] bool Reads() const noexcept
    {
        return sampled || storageRead || (sampler && !storageWrite);
    }
};

std::vector<ReflectedWorkTexture> DescribeWorkTextures(const GraphPassDesc &pass,
                                                       const rhi::ComputeWorkDispatch &dispatch)
{
    std::vector<ReflectedWorkTexture> textures;
    const auto use = [&](const std::string &name) -> ReflectedWorkTexture & {
        const auto found = std::find_if(textures.begin(), textures.end(),
                                        [&](const auto &texture) { return texture.resource == name; });
        return found == textures.end() ? textures.emplace_back(ReflectedWorkTexture{name}) : *found;
    };
    for (const auto &name : pass.readTextures)
        use(name).sampled = true;
    for (const auto &resource : dispatch.kernel->GetGraphReadBindings()) {
        if (resource.binding.type == rhi::BindingType::StorageBuffer)
            continue;
        auto &texture = use(GraphReadResource(pass, resource));
        switch (resource.binding.type) {
        case rhi::BindingType::StorageTexture:
            texture.storageRead |= resource.binding.storageAccess != rhi::StorageTextureAccess::WriteOnly;
            texture.storageWrite |= resource.binding.storageAccess != rhi::StorageTextureAccess::ReadOnly;
            break;
        case rhi::BindingType::SampledTexture:
            texture.sampled = true;
            break;
        case rhi::BindingType::Sampler:
            texture.sampler = true;
            break;
        default:
            throw std::logic_error("Unexpected reflected graph Work image binding");
        }
    }
    for (const auto &texture : textures)
        if (texture.sampled && (texture.storageRead || texture.storageWrite))
            throw std::invalid_argument("Graph Work cannot sample and bind the same storage image in one dispatch: " +
                                        pass.name + "." + texture.resource);
    return textures;
}

std::vector<GraphWorkDispatchUse> DescribeGraphWorkPass(const RenderGraphDescription &graph, const GraphPassDesc &pass)
{
    const auto &work = *FindGraphWorkBinding(graph, pass.PrimaryCommand()->workBinding);
    const auto &slots = work.recipe->GetSlots();
    std::vector<std::string_view> names(slots.size());
    for (const auto &buffer : graph.buffers)
        if (buffer.workBinding == work.name && buffer.byteOffset == 0 &&
            buffer.byteSize == slots[buffer.workSlot].allocation.GetByteSize())
            names[buffer.workSlot] = buffer.name;

    std::vector<GraphWorkDispatchUse> result;
    result.reserve(work.recipe->GetDispatches().size());
    for (const auto &dispatch : work.recipe->GetDispatches()) {
        auto &uses = result.emplace_back();
        const auto useBuffer = [&](std::string_view name) -> GraphWorkAccess & {
            const auto found =
                std::find_if(uses.begin(), uses.end(), [&](const auto &use) { return use.resource == name; });
            return found == uses.end() ? uses.emplace_back(GraphWorkAccess{std::string(name)}) : *found;
        };
        const auto readBuffer = [&](std::string_view name, rhi::Access access, rhi::PipelineStage stages) {
            auto &use = useBuffer(name);
            use.readAccess = use.readAccess | access;
            use.readStages = use.readStages | stages;
        };
        constexpr auto compute = rhi::PipelineStage::ComputeShader;
        const auto &types = dispatch.kernel->GetBufferBindingTypes();
        for (size_t index = 0; index < dispatch.bindings.size(); ++index) {
            const auto &binding = dispatch.bindings[index];
            const auto name = names[binding.range.slot];
            const auto bits = static_cast<uint8_t>(binding.access);
            if (bits & static_cast<uint8_t>(rhi::ComputeBufferAccess::Read))
                readBuffer(name,
                           types[index] == rhi::BindingType::UniformBuffer ? rhi::Access::UniformRead
                                                                           : rhi::Access::ShaderRead,
                           compute);
            if (bits & static_cast<uint8_t>(rhi::ComputeBufferAccess::Write))
                useBuffer(name).writes = true;
        }
        if (dispatch.indirectArguments)
            readBuffer(names[dispatch.indirectArguments->slot], rhi::Access::IndirectRead,
                       rhi::PipelineStage::DrawIndirect);
        for (const auto &access : pass.bufferAccesses)
            if (access.type == GraphBufferAccessType::StorageRead)
                readBuffer(access.resource, rhi::Access::ShaderRead, compute);
        for (const auto &resource : dispatch.kernel->GetGraphReadBindings())
            if (resource.binding.type == rhi::BindingType::StorageBuffer)
                readBuffer(GraphReadResource(pass, resource), rhi::Access::ShaderRead, compute);

        for (auto &texture : DescribeWorkTextures(pass, dispatch)) {
            const auto description = std::find_if(graph.textures.begin(), graph.textures.end(),
                                                  [&](const auto &item) { return item.name == texture.resource; });
            if (description == graph.textures.end())
                throw std::invalid_argument("Graph work uses an unknown texture: " + texture.resource);
            auto layout = rhi::TextureLayout::ShaderReadOnly;
            if (texture.storageRead || texture.storageWrite)
                layout = rhi::TextureLayout::General;
            else if (description->IsDepth())
                layout = rhi::TextureLayout::DepthStencilReadOnly;
            const bool reads = texture.Reads();
            uses.push_back({std::move(texture.resource), layout, reads ? rhi::Access::ShaderRead : rhi::Access::None,
                            reads ? compute : rhi::PipelineStage::None, texture.storageWrite});
        }
    }
    return result;
}

std::shared_ptr<rhi::ComputeBuffer> ReuseGraphBuffer(const RenderGraphWorkStorage &storage, rhi::ComputeHost &host,
                                                     const std::string &name, const rhi::ComputeBufferDesc &layout)
{
    const auto found = storage.buffers.find(name);
    if (found == storage.buffers.end())
        return {};
    const auto &owner = found->second;
    const auto &previous = owner->GetDesc();
    if (!owner->GetHost().SharesServicesWith(host) || owner->GetAllocation()->IsReadProtected() ||
        !owner->GetAllocation()->IsGraphWritable() || previous.elementCount != layout.elementCount ||
        previous.scalarType != layout.scalarType || previous.lanes != layout.lanes ||
        !rhi::HasBufferUsage(previous.usage, layout.usage))
        return {};
    return owner;
}
} // namespace

std::vector<GraphWorkTextureOverwrite> ResolveGraphWorkTextureOverwrites(const RenderGraphDescription &graph,
                                                                         const GraphPassDesc &pass,
                                                                         const rhi::RenderViewContext &view)
{
    const auto &command = *pass.PrimaryCommand();
    std::vector<GraphWorkTextureOverwrite> overwrites;
    if (command.completeTextureWrites.empty())
        return overwrites;

    const auto boundTexture = [&](std::string_view port) -> const GraphTextureDesc * {
        const auto input = std::find_if(command.inputBindings.begin(), command.inputBindings.end(),
                                        [&](const auto &item) { return item.first == port; });
        if (input == command.inputBindings.end())
            return nullptr;
        const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                          [&](const auto &item) { return item.name == input->second; });
        // Sampled asset extents come from the physical publication, not the view.
        return texture == graph.textures.end() || texture->IsSampledImport() ? nullptr : &*texture;
    };
    const auto &dispatches = FindGraphWorkBinding(graph, command.workBinding)->recipe->GetDispatches();
    for (const auto &port : command.completeTextureWrites) {
        const auto *output = boundTexture(port);
        const auto priorCount = overwrites.size();
        if (output) {
            const auto extent = output->ResolveExtent(view.width, view.height);
            for (uint32_t index = 0; index < dispatches.size(); ++index) {
                const auto &dispatch = dispatches[index];
                const auto *domain = boundTexture(dispatch.textureDomain);
                if (!domain || domain->ResolveExtent(view.width, view.height) != extent)
                    continue;
                const auto &resources = dispatch.kernel->GetGraphReadBindings();
                const auto findsImage = [&](std::string_view name, auto accepts) {
                    return std::any_of(resources.begin(), resources.end(), [&](const auto &resource) {
                        return resource.name == name &&
                               resource.binding.viewDimension == rhi::TextureViewDimension::Texture2D &&
                               accepts(resource.binding);
                    });
                };
                if (findsImage(dispatch.textureDomain,
                               [](const auto &binding) {
                                   return binding.type == rhi::BindingType::StorageTexture ||
                                          binding.type == rhi::BindingType::SampledTexture;
                               }) &&
                    findsImage(port, [](const auto &binding) {
                        return binding.type == rhi::BindingType::StorageTexture &&
                               binding.storageAccess == rhi::StorageTextureAccess::WriteOnly;
                    }))
                    overwrites.push_back({index, output->name});
            }
        }
        if (overwrites.size() == priorCount)
            throw std::invalid_argument(
                "Graph Work writes_all requires a write-only 2D texture matching its dispatch extent: " + pass.name +
                "." + port);
    }
    return overwrites;
}

GraphWorkPassPlan PrepareGraphWorkPass(const RenderGraphDescription &graph, const GraphPassDesc &pass,
                                       const rhi::RenderViewContext &view,
                                       const std::vector<GraphWorkDispatchUse> &dispatches)
{
    const auto overwrites = ResolveGraphWorkTextureOverwrites(graph, pass, view);
    GraphWorkPassPlan plan{pass.asyncCompute ? rhi::QueueRole::Compute : rhi::QueueRole::Graphics, pass.sideEffect, {}};
    plan.nodes.reserve(dispatches.size());
    for (uint32_t dispatch = 0; dispatch < dispatches.size(); ++dispatch) {
        auto &node = plan.nodes.emplace_back();
        node.accesses.reserve(dispatches[dispatch].size());
        for (const auto &use : dispatches[dispatch]) {
            const bool fullyOverwrites = use.writes && use.IsTexture() &&
                                         std::any_of(overwrites.begin(), overwrites.end(), [&](const auto &write) {
                                             return write.dispatch == dispatch && write.texture == use.resource;
                                         });
            node.accesses.push_back({use, !fullyOverwrites});
        }
    }
    return plan;
}

void DeclareGraphWorkNode(RhiRenderGraphProgram &program, uint32_t passId, const GraphWorkPassPlan &work,
                          uint32_t dispatch, const ResolveGraphWorkResource &resolve)
{
    using Usage = GraphResourceUsage;
    using rhi::Access;
    using rhi::PipelineStage;
    using rhi::TextureLayout;
    auto &pass = program.Declarations()[passId];
    auto &versions = program.ResourceVersions();
    pass.queue = static_cast<uint8_t>(work.queue);
    pass.sideEffect = work.sideEffect;
    const auto find = [](auto &uses, uint32_t id) {
        return std::find_if(uses.begin(), uses.end(), [id](const auto &use) { return use.resource.id == id; });
    };
    const auto checkAlias = [](const GraphScheduleAccess &a, const GraphScheduleAccess &b) {
        if (a.resource != b.resource || a.layout != b.layout)
            throw std::invalid_argument("Graph Work resource aliases require the same version and layout");
    };
    const auto merge = [&](auto &uses, const GraphScheduleAccess &use) {
        const auto found = find(uses, use.resource.id);
        if (found == uses.end()) {
            uses.push_back(use);
            return;
        }
        checkAlias(*found, use);
        found->usage = found->usage | use.usage;
        found->access = found->access | use.access;
        found->stages = found->stages | use.stages;
        found->retainProducer |= use.retainProducer;
    };
    for (const auto &[access, retainsPreviousContents] : work.nodes[dispatch].accesses) {
        const auto resource = resolve(access);
        if (!versions.Owns(resource) || versions.Latest(resource.id) != resource)
            throw std::invalid_argument("Graph Work requires a current resource version: " + access.resource);
        if (access.Reads()) {
            auto usage = Usage::Read;
            if (access.layout == TextureLayout::General)
                usage = usage | Usage::Storage;
            else if (rhi::HasAny(access.readAccess, Access::ShaderRead | Access::UniformRead))
                usage = usage | Usage::ShaderRead;
            if (access.layout == TextureLayout::DepthStencilReadOnly)
                usage = usage | Usage::DepthRead;
            if (rhi::HasAny(access.readAccess, Access::IndirectRead))
                usage = usage | Usage::IndirectArgument;
            merge(pass.reads, {resource, usage, access.readStages, access.readAccess, access.layout});
        }
        if (access.writes) {
            GraphScheduleAccess write{resource, Usage::Write | (access.IsTexture() ? Usage::Storage : Usage::None),
                                      PipelineStage::ComputeShader, Access::ShaderWrite, access.layout};
            write.retainProducer = retainsPreviousContents;
            merge(pass.writes, write);
        }
    }
    for (const auto &write : pass.writes) {
        const auto read = find(pass.reads, write.resource.id);
        if (read != pass.reads.end())
            checkAlias(*read, write);
    }
    for (auto &write : pass.writes) {
        auto &previous = pass.reads.emplace_back(write.resource, Usage::Read | Usage::VersionDependency);
        previous.retainProducer = write.retainProducer;
        if (!previous.retainProducer)
            write.usage = write.usage | Usage::Discard;
        write.retainProducer = true;
        write.resource = versions.Advance(write.resource);
    }
}

void CaptureGraphWorkTextureAccesses(RenderGraphDescription &graph)
{
    for (auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command || command->type != GraphCommandType::ComputeWork)
            continue;
        const auto *work = FindGraphWorkBinding(graph, command->workBinding);
        if (!work || !work->recipe)
            throw std::invalid_argument("Graph Work pass references unknown work: " + pass.name);
        pass.workTextureReads.clear();
        pass.workTextureWrites.clear();
        const auto add = [](std::vector<std::string> &names, const std::string &name) {
            if (std::find(names.begin(), names.end(), name) == names.end())
                names.push_back(name);
        };
        for (const auto &dispatch : work->recipe->GetDispatches())
            for (const auto &texture : DescribeWorkTextures(pass, dispatch)) {
                if (texture.Reads() && std::find(pass.workTextureWrites.begin(), pass.workTextureWrites.end(),
                                                 texture.resource) == pass.workTextureWrites.end())
                    add(pass.workTextureReads, texture.resource);
                if (texture.storageWrite)
                    add(pass.workTextureWrites, texture.resource);
            }
    }
}

std::unordered_set<std::string_view> CollectGraphWorkStorageTextures(const RenderGraphDescription &graph)
{
    std::unordered_set<std::string_view> textures;
    if (graph.workBindings.empty())
        return textures;
    for (const auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command || command->type != GraphCommandType::ComputeWork)
            continue;
        const auto &work = *FindGraphWorkBinding(graph, command->workBinding);
        for (const auto &dispatch : work.recipe->GetDispatches())
            for (const auto &resource : dispatch.kernel->GetGraphReadBindings())
                if (resource.binding.type == rhi::BindingType::StorageTexture)
                    textures.insert(GraphReadResource(pass, resource));
    }
    return textures;
}

void PublishGraphWorkTexture(rhi::ComputeGraphReads &publications, const std::string &name, const rhi::Device &device,
                             const rhi::TextureViewDesc &description, rhi::TextureViewHandle view,
                             rhi::SamplerHandle sampler, std::shared_ptr<const void> owner)
{
    rhi::TextureDesc allocation;
    if (!device.GetTextureDesc(description.texture, allocation))
        throw std::logic_error("Graph compute texture has no resident allocation: " + name);
    const auto mipExtent = [mip = description.baseMip](uint32_t size) { return std::max(1u, size >> mip); };
    const auto usage = description.usage == rhi::TextureUsageFlags::None ? allocation.usage : description.usage;
    const auto format = description.format == rhi::PixelFormat::Undefined ? allocation.format : description.format;
    const auto depth = description.dimension == rhi::TextureViewDimension::Texture3D ? allocation.depthOrLayers : 1u;
    publications.textures.emplace(
        name,
        rhi::ComputeGraphReads::Texture{view,
                                        sampler,
                                        std::move(owner),
                                        format,
                                        allocation.samples,
                                        usage,
                                        description.dimension,
                                        {mipExtent(allocation.width), mipExtent(allocation.height), mipExtent(depth)}});
}

void PublishGraphWorkHistoryTexture(rhi::ComputeGraphReads &publications, const GraphTextureDesc &texture,
                                    const GraphTemporalHistory &history)
{
    const auto generation = texture.role == GraphTextureRole::TemporalRead ? history.Read() : history.Write();
    const auto &color = generation->color;
    const auto usage = generation->description.storage
                           ? rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::Storage
                           : rhi::TextureUsageFlags::Sampled;
    publications.textures.emplace(texture.name,
                                  rhi::ComputeGraphReads::Texture{color->GetView(),
                                                                  color->GetSampler(),
                                                                  color,
                                                                  color->GetFormat(),
                                                                  rhi::SampleCount::One,
                                                                  usage,
                                                                  rhi::TextureViewDimension::Texture2D,
                                                                  {generation->width, generation->height, 1u}});
}

std::optional<RenderGraphWorkStorage> PrepareRenderGraphWork(rhi::ComputeHost &host,
                                                             const RenderGraphDescription &graph,
                                                             const RenderGraphWorkStorage &previous)
{
    for (const auto &binding : graph.workBindings)
        if (!binding.recipe->GetHost().SharesServicesWith(host))
            throw std::invalid_argument("Graph work belongs to an expired or different compute host");

    RenderGraphWorkStorage next;
    for (const auto &buffer : graph.buffers) {
        if (buffer.computeBuffer) {
            if (!buffer.computeBuffer->GetHost().SharesServicesWith(host))
                throw std::invalid_argument("Graph buffer belongs to an expired or different compute host: " +
                                            buffer.name);
            next.buffers.emplace(buffer.name, buffer.computeBuffer);
        } else if (buffer.workBinding.empty() && buffer.exportLayout) {
            auto layout = *buffer.exportLayout;
            layout.usage = static_cast<rhi::BufferUsageFlags>(buffer.usage);
            auto owner = ReuseGraphBuffer(previous, host, buffer.name, layout);
            if (!owner)
                owner = rhi::ComputeBuffer::TryCreateGraphBuffer(host, layout);
            if (!owner)
                return std::nullopt;
            next.buffers.emplace(buffer.name, std::move(owner));
        }
    }
    for (const auto &binding : graph.workBindings) {
        std::vector<rhi::ComputeWorkInput> inputs;
        inputs.reserve(binding.inputBindings.size());
        for (const auto &[port, resource] : binding.inputBindings) {
            const auto owner = next.buffers.find(resource);
            if (owner == next.buffers.end())
                throw std::invalid_argument("Work input has no earlier typed graph allocation owner: " + resource);
            inputs.push_back({port, owner->second});
        }
        const auto old = previous.instances.find(binding.name);
        auto instance = old != previous.instances.end() && &old->second->GetRecipe() == binding.recipe.get()
                            ? old->second->Rebind(std::move(inputs), binding.externalInputs)
                            : binding.recipe->Instantiate(std::move(inputs), binding.externalInputs);
        if (!instance)
            return std::nullopt;
        for (const auto &buffer : graph.buffers)
            if (buffer.workBinding == binding.name)
                next.buffers.emplace(buffer.name, instance->GetBuffers()[buffer.workSlot]);
        next.instances.emplace(binding.name, std::move(instance));
    }
    for (const auto &pass : graph.passes)
        if (const auto *command = pass.PrimaryCommand(); command && command->type == GraphCommandType::ComputeWork)
            next.passUses.emplace(pass.name, std::make_shared<const std::vector<GraphWorkDispatchUse>>(
                                                 DescribeGraphWorkPass(graph, pass)));
    return next;
}

std::unordered_set<std::string_view> CollectGraphWorkResources(const RenderGraphDescription &graph,
                                                               const RenderGraphWorkStorage &storage,
                                                               const GraphWorkSchedule &live)
{
    std::unordered_set<std::string_view> resources;
    for (size_t index = 0; index < live.size(); ++index) {
        if (live[index].empty())
            continue;
        const auto &uses = *storage.passUses.at(graph.passes[index].name);
        for (const uint32_t dispatch : live[index])
            for (const auto &access : uses[dispatch])
                if (access.IsTexture() || access.Reads())
                    resources.insert(access.resource);
    }
    return resources;
}

bool PrepareGraphWorkPipelines(const RenderGraphDescription &graph, const GraphWorkSchedule &live)
{
    bool ready = true;
    for (size_t index = 0; index < live.size(); ++index) {
        if (live[index].empty())
            continue;
        const auto &pass = graph.passes[index];
        const auto &work = *FindGraphWorkBinding(graph, pass.PrimaryCommand()->workBinding);
        const auto &dispatches = work.recipe->GetDispatches();
        for (const auto dispatch : live[index])
            ready &= dispatches[dispatch].kernel->TryPreparePipeline();
    }
    return ready;
}

bool BindRenderGraphWorkReads(const RenderGraphDescription &graph, RenderGraphWorkStorage &storage,
                              const rhi::ComputeGraphReads &publications, const GraphWorkSchedule &live)
{
    RenderGraphWorkStorage::BoundPasses next;
    for (size_t index = 0; index < live.size(); ++index) {
        const auto &operations = live[index];
        if (operations.empty())
            continue;
        const auto &pass = graph.passes[index];
        const auto &base = storage.instances.at(pass.PrimaryCommand()->workBinding);
        const auto &dispatches = base->GetRecipe().GetDispatches();
        std::shared_ptr<rhi::ComputeGraphReads> reads;
        for (const uint32_t operation : operations)
            for (const auto &resource : dispatches[operation].kernel->GetGraphReadBindings()) {
                if (!reads)
                    reads = std::make_shared<rhi::ComputeGraphReads>();
                const auto &name = GraphReadResource(pass, resource);
                if (resource.binding.type == rhi::BindingType::StorageBuffer) {
                    const auto found = publications.buffers.find(name);
                    if (found != publications.buffers.end()) {
                        reads->buffers.emplace(resource.name, found->second);
                        continue;
                    }
                    const auto buffer = std::find_if(graph.buffers.begin(), graph.buffers.end(),
                                                     [&](const auto &item) { return item.name == name; });
                    if (buffer == graph.buffers.end())
                        throw std::invalid_argument("Graph compute input '" + pass.name + "." + resource.name +
                                                    "' requires a buffer: " + name);
                    if (buffer->HasFrameBuffer())
                        return false;
                    const auto owner = storage.buffers.find(name);
                    if (owner == storage.buffers.end())
                        throw std::invalid_argument("Graph compute input '" + pass.name + "." + resource.name +
                                                    "' requires a typed buffer: " + name);
                    reads->buffers.emplace(resource.name,
                                           GraphComputeBufferRead(pass, *buffer, resource, *owner->second));
                } else {
                    const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                                      [&](const auto &item) { return item.name == name; });
                    if (texture == graph.textures.end() ||
                        (!texture->IsSampledImport() && texture->role != GraphTextureRole::Persistent &&
                         texture->role != GraphTextureRole::Transient && !texture->IsTemporalHistory()))
                        throw std::invalid_argument("Graph compute input '" + pass.name + "." + resource.name +
                                                    "' requires a bound graph texture: " + name);
                    const auto found = publications.textures.find(name);
                    if (found == publications.textures.end())
                        return false;
                    const auto &view = found->second;
                    const auto &binding = resource.binding;
                    const auto reject = [&](const char *reason) {
                        throw std::invalid_argument("Graph compute input '" + pass.name + "." + resource.name + "' " +
                                                    reason + " for texture '" + name + "'");
                    };
                    if (binding.type == rhi::BindingType::Sampler) {
                        if (!view.sampler.IsValid() || binding.samplerType == rhi::SamplerBindingType::Comparison)
                            reject("requires an ordinary sampler");
                    } else {
                        if (binding.viewDimension != view.dimension)
                            reject("has a different dimension from the bound view");
                        const bool multisampled = view.samples != rhi::SampleCount::One;
                        if (binding.type == rhi::BindingType::SampledTexture) {
                            if (!rhi::HasTextureUsage(view.usage, rhi::TextureUsageFlags::Sampled))
                                reject("requires Sampled usage");
                            if (binding.multisampled != multisampled)
                                reject("does not match the sample count");
                            if (binding.depthRead != rhi::IsDepthFormat(view.format))
                                reject("does not match the depth sampling type of the bound view");
                            texture->ValidateSampledInput(binding, view.format, pass.name + "." + resource.name);
                        } else {
                            if (!rhi::HasTextureUsage(view.usage, rhi::TextureUsageFlags::Storage))
                                reject("requires Storage usage");
                            if (multisampled || binding.storageFormat != view.format)
                                reject("requires a single-sample view with the reflected storage format");
                        }
                    }
                    reads->textures.emplace(resource.name, view);
                }
            }
        RenderGraphWorkStorage::PassBindings bindings;
        if (reads) {
            const auto *old = [&]() -> const RenderGraphWorkStorage::PassBindings * {
                if (!storage.passInstances)
                    return nullptr;
                const auto found = storage.passInstances->find(pass.name);
                return found == storage.passInstances->end() ? nullptr : &found->second;
            }();
            if (old) {
                bindings = *old;
                if (!bindings.current->HasGraphReads(*reads)) {
                    if (bindings.previous && bindings.previous->HasGraphReads(*reads))
                        std::swap(bindings.current, bindings.previous);
                    else
                        bindings = {base->WithGraphReads(std::move(reads)),
                                    storage.usesTemporalTextures ? std::move(bindings.current) : nullptr};
                }
            } else {
                bindings.current = base->WithGraphReads(std::move(reads));
            }
        } else {
            bindings.current = base;
        }
        for (const uint32_t operation : operations)
            (void)bindings.current->GetDispatch(operation);
        next.emplace(pass.name, std::move(bindings));
    }
    storage.passInstances = std::make_shared<const RenderGraphWorkStorage::BoundPasses>(std::move(next));
    return true;
}

rhi::ComputeGraphReads
GraphWorkReadPublications(const RenderGraphDescription &graph, const GraphWorkViewBuffers &view,
                          const std::array<std::shared_ptr<const rhi::BufferResource>, 2> &geometry,
                          const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials)
{
    rhi::ComputeGraphReads result;
    for (const auto &buffer : graph.buffers) {
        std::shared_ptr<const rhi::BufferResource> owner;
        switch (buffer.frameBuffer) {
        case GraphFrameBuffer::ViewLights:
            owner = view.lights;
            break;
        case GraphFrameBuffer::WorldSurfaces:
            owner = view.surfaces;
            break;
        case GraphFrameBuffer::WorldRayGeometry:
            owner = geometry[0];
            break;
        case GraphFrameBuffer::WorldRayMeshes:
            owner = geometry[1];
            break;
        case GraphFrameBuffer::WorldRayLitMaterials:
            owner = materials ? materials->materials : nullptr;
            break;
        default:
            continue;
        }
        if (owner) {
            const auto size =
                buffer.frameBuffer == GraphFrameBuffer::ViewLights ? view.lightBytes : owner->GetByteSize();
            result.buffers.emplace(buffer.name, rhi::ComputeGraphReads::Buffer{owner->GetBuffer(), 0, size, owner});
        }
    }
    if (materials)
        for (const auto &texture : graph.textures)
            if (texture.IsWorldRayPage()) {
                const auto &owner = materials->pages[texture.role == GraphTextureRole::WorldRayDataPages ? 1 : 0];
                result.textures.emplace(texture.name, rhi::ComputeGraphReads::Texture{
                                                          owner->GetView(), owner->GetSampler(), owner,
                                                          owner->GetFormat(), rhi::SampleCount::One,
                                                          owner->GetViewDesc().usage, owner->GetViewDesc().dimension});
            }
    return result;
}

void DeclareAuthoredGraphWork(RhiRenderGraphProgram &program, const RenderGraphDescription &graph,
                              const GraphPassDesc &pass, const rhi::RenderViewContext &view, uint32_t scope,
                              const GraphWorkPassBindings &bindings)
{
    const auto work = PrepareGraphWorkPass(graph, pass, view, *bindings.storage().passUses.at(pass.name));
    for (uint32_t dispatch = 0; dispatch < work.nodes.size(); ++dispatch) {
        const auto node = bindings.append(pass.name + "/" + std::to_string(dispatch), dispatch);
        program.Pass(node).computeScope = scope;
        DeclareGraphWorkNode(program, node, work, dispatch, bindings.resolve);
        if (bindings.declareFrameSlotReads)
            bindings.declareFrameSlotReads(node);
        program.DeclarePassWork(node).commands = rhi::ComputePassExecuteCallback(
            [name = pass.name, dispatch, storage = bindings.storage](rhi::ComputePassContext &context) {
                storage().RecordDispatch(name, dispatch, context);
            });
    }
}

void RenderGraphWorkStorage::RecordDispatch(const std::string &pass, uint32_t index,
                                            rhi::ComputePassContext &context) const
{
    const auto &dispatch = passInstances->at(pass).current->GetDispatch(index);
    if (!dispatch.RecordOne(context.GetComputeCommandEncoder()))
        throw std::runtime_error("Prepared graph work could not record: " + pass);
    if (dispatch.IsIndirect()) {
        context.RecordComputeDispatch(0, 0, 0, 0, true);
    } else {
        const auto [x, y, z] = dispatch.GetGroupCounts();
        context.RecordComputeDispatch(x, y, z, 0);
    }
}

void RenderGraphWorkStorage::Publish() const
{
    const auto publish = [](const auto &owner) {
        if (owner->GetAllocation()->IsGraphWritable())
            owner->PublishStorage();
    };
    for (const auto &[name, owner] : buffers)
        publish(owner);
    for (const auto &[name, instance] : instances)
        for (const auto &owner : instance->GetBuffers())
            publish(owner);
}

bool AppendPendingGraphBufferResults(RenderViewAccess &access, const std::vector<const GraphBufferDesc *> &inputs)
{
    bool pending = false;
    for (const auto *buffer : inputs) {
        const auto &input = *buffer->input;
        if (!input.IsWaitingForResult())
            continue;
        pending = true;
        auto *author = buffer->inputAuthor ? buffer->inputAuthor.get() : buffer->input.get();
        for (const auto &source : input.GetResultSources())
            if (source->status == GraphBufferCapture::Status::Pending)
                access.pendingResults.push_back({author, source->view});
    }
    return pending;
}

void GraphBufferWrite::Publish(rhi::SubmissionTicket ticket) noexcept
{
    allocation->PublishGraphValue(ticket, rhi::QueueRole::Graphics, std::move(initialized), std::move(written));
}

std::vector<GraphBufferWrite> CaptureGraphBufferWrites(const RenderGraphDescription &graph,
                                                       const RenderGraphWorkStorage &storage,
                                                       const GraphBufferContents &contents,
                                                       const std::unordered_set<std::string> &writes)
{
    std::unordered_set<const rhi::ComputeBufferAllocation *> writers;
    for (const auto &name : writes) {
        const auto owner = storage.buffers.find(name);
        if (owner != storage.buffers.end())
            writers.insert(owner->second->GetAllocation().get());
    }
    std::vector<GraphBufferWrite> result;
    for (const auto &buffer : graph.buffers) {
        if (!buffer.exportLayout)
            continue;
        const auto &allocation = storage.buffers.at(buffer.name)->GetAllocation();
        if (writers.erase(allocation.get())) {
            const auto &known = contents.at(buffer.name);
            result.push_back({allocation, known, known});
        }
    }
    return result;
}

GraphFramePublication::~GraphFramePublication()
{
    for (const auto &capture : captures)
        capture.request->Cancel("graph submission did not succeed");
}

void GraphFramePublication::Accept(rhi::SubmissionTicket completion, GraphEventQueue &acceptedEvents) noexcept
{
    for (auto &write : writes)
        write.Publish(completion);
    for (auto &capture : captures)
        if (capture.request->status == GraphBufferCapture::Status::Pending) {
            capture.request->value = std::move(capture.value);
            capture.request->status = GraphBufferCapture::Status::Accepted;
        }
    captures.clear();
    for (auto &event : events)
        event.submission = completion;
    acceptedEvents.splice(acceptedEvents.end(), events);
}

bool RenderGraphResults::HasPendingCaptures() const
{
    return std::any_of(m_captures.begin(), m_captures.end(), [](const auto &weak) {
        const auto capture = weak.lock();
        return capture && capture->status == GraphBufferCapture::Status::Pending;
    });
}

void RenderGraphResults::Reset(const std::string &reason)
{
    Cancel(reason);
    ++m_generation;
}

void RenderGraphResults::Cancel(const std::string &reason)
{
    for (const auto &weak : m_captures)
        if (const auto capture = weak.lock())
            capture->Cancel(reason);
    m_captures.clear();
}

static const GraphBufferDesc &FindBufferExport(const RenderGraphDescription &graph, const std::string &name)
{
    const auto buffer = std::find_if(graph.buffers.begin(), graph.buffers.end(), [&](const auto &item) {
        return item.name == name && item.exportLayout.has_value();
    });
    if (buffer == graph.buffers.end())
        throw std::invalid_argument("No exported buffer in this view: " + name);
    return *buffer;
}

std::shared_ptr<GraphBufferCapture> RenderGraphResults::MakeCapture(const GraphBufferDesc &buffer,
                                                                    rhi::RenderViewId view) const
{
    auto capture = std::make_shared<GraphBufferCapture>();
    capture->name = buffer.name;
    capture->shape = buffer.exportShape;
    capture->scalarType = buffer.exportLayout->scalarType;
    capture->byteOffset = buffer.byteOffset;
    capture->storageByteSize = buffer.exportLayout->GetByteSize();
    capture->view = view;
    capture->generation = m_generation;
    capture->occurrence = m_occurrence + 1;
    return capture;
}

std::shared_ptr<GraphBufferCapture> RenderGraphResults::CaptureBuffer(const RenderGraphDescription &graph,
                                                                      rhi::RenderViewId view, const std::string &name)
{
    const auto &buffer = FindBufferExport(graph, name);
    auto capture = MakeCapture(buffer, view);
    const auto &storage = ResolveGraphBufferStorage(graph, buffer);
    auto imported = storage.computeBuffer;
    if (!storage.workBinding.empty()) {
        const auto *work = FindGraphWorkBinding(graph, storage.workBinding);
        imported = work->recipe->GetSlots()[storage.workSlot].external;
        capture->storageClaim = "work:" + work->name + "/" + std::to_string(storage.workSlot);
    }
    if (storage.input) {
        capture->storageClaim = "input:" + std::to_string(reinterpret_cast<uintptr_t>(storage.input.get()));
    } else if (imported && imported->IsFrozen()) {
        capture->storageBuffer = imported;
        const auto handle = imported->GetBuffer();
        capture->storageClaim = "frozen:" + std::to_string(handle.index) + ":" + std::to_string(handle.generation);
    } else if (imported)
        capture->storageClaim = "import:" + std::to_string(reinterpret_cast<uintptr_t>(imported.get()));
    else if (capture->storageClaim.empty())
        capture->storageClaim = "buffer:" + storage.name;
    m_captures.push_back(capture);
    return capture;
}

std::shared_ptr<GraphEventInterest> FindActiveGraphEventInterest(const GraphEventInterests &interests,
                                                                 const std::string &label)
{
    const auto found = interests.find(label);
    if (found == interests.end())
        return {};
    auto interest = found->second.lock();
    return interest && interest->active ? interest : nullptr;
}

std::shared_ptr<GraphFramePublication> RenderGraphResults::Prepare(
    const RenderGraphDescription &graph, const RenderGraphWorkStorage &storage, const GraphBufferContents &contents,
    const std::unordered_set<std::string> &writes, const std::vector<uint32_t> &eventPasses,
    const GraphEventInterests &interests, rhi::RenderViewId view, uint64_t historyEpoch,
    const std::function<std::shared_ptr<GraphEventViewSample>()> &sample,
    const std::shared_ptr<const GameScreenAdmission> &screenAdmission, const rhi::ComputeBufferBindings *recordedReads)
{
    if (storage.buffers.empty() && eventPasses.empty())
        return {};
    std::shared_ptr<GraphFramePublication> publication;
    const auto prepare = [&]() -> GraphFramePublication & {
        if (!publication)
            publication = std::make_shared<GraphFramePublication>();
        return *publication;
    };
    auto written = CaptureGraphBufferWrites(graph, storage, contents, writes);
    if (!written.empty())
        prepare().writes = std::move(written);
    ++m_occurrence;
    std::unordered_map<std::string, std::shared_ptr<rhi::ComputeBuffer>> frozen;
    const auto prepareCapture = [&](const std::shared_ptr<GraphBufferCapture> &capture) {
        auto [entry, inserted] = frozen.try_emplace(capture->name);
        if (inserted) {
            const auto &owner = storage.buffers.at(capture->name);
            // Keep the allocation used by this execution's descriptors and commands.
            if (recordedReads && owner->GetAllocation() != recordedReads->at(owner.get()))
                throw std::logic_error("Graph output changed after actual resource capture");
            entry->second = owner->FreezeScalars();
        }
        prepare().captures.push_back({capture, entry->second});
        capture->occurrence = m_occurrence;
        capture->screenAdmission = screenAdmission;
        capture->selected = true;
    };
    auto output = m_captures.begin();
    for (auto it = m_captures.begin(); it != m_captures.end(); ++it) {
        const auto capture = it->lock();
        if (!capture || capture->status != GraphBufferCapture::Status::Pending)
            continue;
        *output++ = *it;
        if (!capture->selected)
            prepareCapture(capture);
    }
    m_captures.erase(output, m_captures.end());
    std::shared_ptr<GraphEventViewSample> viewSample;
    for (size_t index : eventPasses) {
        const auto &pass = graph.passes[index];
        for (size_t ordinal = 0; ordinal < pass.events.size(); ++ordinal) {
            const auto &declaration = pass.events[ordinal];
            const auto interest = FindActiveGraphEventInterest(interests, declaration.label);
            if (!interest)
                continue;
            if (!viewSample)
                viewSample = sample();
            decltype(GraphEventRecord::sources) sources;
            sources.reserve(declaration.buffers.size());
            for (const auto &[name, resource] : declaration.buffers) {
                auto capture = MakeCapture(FindBufferExport(graph, resource), view);
                prepareCapture(capture);
                sources.emplace_back(name, std::move(capture));
            }
            prepare().events.push_back({declaration.label,
                                        declaration.metadata,
                                        interest,
                                        pass.name,
                                        ordinal,
                                        view,
                                        m_generation,
                                        m_occurrence,
                                        historyEpoch,
                                        {},
                                        viewSample,
                                        std::move(sources)});
        }
    }
    return publication;
}

} // namespace infernux
