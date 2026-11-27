#include "RenderGraphWork.h"
#include "RenderGraphTemporalHistory.h"
#include "RenderViewSchedule.h"
#include "raytracing/RayWorldMaterials.h"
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
    const auto binding = std::find_if(inputs.begin(), inputs.end(), [&](const auto &item) { return item.first == port; });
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
    if ((value.kind != ShaderValueKind::Scalar && value.kind != ShaderValueKind::Vector) ||
        !scalarMatches || value.columns != layout.lanes || resource.elementStride != stride)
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

std::vector<GraphWorkDispatchUse::Texture> DescribeWorkTextures(const GraphPassDesc &pass,
                                                              const rhi::ComputeWorkDispatch &dispatch)
{
    std::vector<GraphWorkDispatchUse::Texture> textures;
    const auto use = [&](const std::string &name) -> GraphWorkDispatchUse::Texture & {
        const auto found = std::find_if(textures.begin(), textures.end(),
                                        [&](const auto &texture) { return texture.resource == name; });
        return found == textures.end() ? textures.emplace_back(GraphWorkDispatchUse::Texture{name}) : *found;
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
        const auto addBuffer = [&](std::string_view name, GraphWorkBufferAccess access) {
            const auto found = std::find_if(uses.buffers.begin(), uses.buffers.end(),
                                            [&](const auto &use) { return use.resource == name; });
            if (found == uses.buffers.end())
                uses.buffers.push_back({std::string(name), static_cast<uint8_t>(access)});
            else
                found->access |= static_cast<uint8_t>(access);
        };
        const auto &types = dispatch.kernel->GetBufferBindingTypes();
        for (size_t index = 0; index < dispatch.bindings.size(); ++index) {
            const auto &binding = dispatch.bindings[index];
            const auto name = names[binding.range.slot];
            const auto bits = static_cast<uint8_t>(binding.access);
            if (bits & static_cast<uint8_t>(rhi::ComputeBufferAccess::Read))
                addBuffer(name, types[index] == rhi::BindingType::UniformBuffer ? GraphWorkBufferAccess::UniformRead
                                                                                : GraphWorkBufferAccess::StorageRead);
            if (bits & static_cast<uint8_t>(rhi::ComputeBufferAccess::Write))
                addBuffer(name, GraphWorkBufferAccess::StorageWrite);
        }
        if (dispatch.indirectArguments)
            addBuffer(names[dispatch.indirectArguments->slot], GraphWorkBufferAccess::IndirectRead);
        for (const auto &access : pass.bufferAccesses)
            if (access.type == GraphBufferAccessType::StorageRead)
                addBuffer(access.resource, GraphWorkBufferAccess::StorageRead);
        for (const auto &resource : dispatch.kernel->GetGraphReadBindings())
            if (resource.binding.type == rhi::BindingType::StorageBuffer)
                addBuffer(GraphReadResource(pass, resource), GraphWorkBufferAccess::StorageRead);
        uses.textures = DescribeWorkTextures(pass, dispatch);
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

void PublishGraphWorkHistoryTexture(rhi::ComputeGraphReads &publications, const GraphTextureDesc &texture,
                                    const GraphTemporalHistory &history)
{
    const auto generation = texture.role == GraphTextureRole::TemporalRead ? history.Read() : history.Write();
    const auto &color = generation->color;
    publications.textures.emplace(
        texture.name, rhi::ComputeGraphReads::Texture{color->GetView(), color->GetSampler(), color, color->GetFormat(),
                                                     rhi::SampleCount::One, generation->description.storage,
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

std::unordered_set<std::string_view>
CollectGraphWorkTextures(const RenderGraphDescription &graph, const RenderGraphWorkStorage &storage,
                         const GraphWorkSchedule &live)
{
    std::unordered_set<std::string_view> textures;
    for (size_t index = 0; index < live.size(); ++index) {
        if (live[index].empty())
            continue;
        const auto &uses = *storage.passUses.at(graph.passes[index].name);
        for (const uint32_t dispatch : live[index])
            for (const auto &texture : uses[dispatch].textures)
                textures.insert(texture.resource);
    }
    return textures;
}

bool BindRenderGraphWorkReads(const RenderGraphDescription &graph, RenderGraphWorkStorage &storage,
                              const rhi::ComputeGraphReads &publications, const GraphWorkSchedule &live)
{
    decltype(storage.passInstances) next;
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
                    reads->buffers.emplace(resource.name, GraphComputeBufferRead(pass, *buffer, resource, *owner->second));
                } else {
                    const auto texture = std::find_if(graph.textures.begin(), graph.textures.end(),
                                                      [&](const auto &item) { return item.name == name; });
                    if (texture == graph.textures.end() || (!texture->IsSampledImport() &&
                                                            texture->role != GraphTextureRole::Persistent &&
                                                            texture->role != GraphTextureRole::Transient &&
                                                            !texture->IsTemporalHistory()))
                        throw std::invalid_argument("Graph compute input '" + pass.name + "." + resource.name +
                                                    "' requires a bound graph texture: " + name);
                    const auto found = publications.textures.find(name);
                    if (found == publications.textures.end())
                        return false;
                    if (resource.binding.type == rhi::BindingType::SampledTexture) {
                        texture->ValidateSampledInput(resource.binding, found->second.format, resource.name);
                        const bool multisampled = found->second.samples != rhi::SampleCount::One;
                        if (resource.binding.multisampled != multisampled)
                            throw std::invalid_argument("Graph compute input '" + resource.name +
                                                        "' does not match the sample count of '" + name + "'");
                    } else if (resource.binding.type == rhi::BindingType::StorageTexture) {
                        if (!found->second.storage || found->second.samples != rhi::SampleCount::One ||
                            resource.binding.storageFormat != found->second.format ||
                            resource.binding.viewDimension != texture->SampledViewDimension())
                            throw std::invalid_argument("Graph storage image '" + pass.name + "." + resource.name +
                                                        "' requires matching format, dimension and storage usage");
                    } else if (!found->second.sampler.IsValid() ||
                               resource.binding.samplerType == rhi::SamplerBindingType::Comparison) {
                        throw std::invalid_argument("Graph compute input '" + resource.name +
                                                    "' requires an ordinary sampler from '" + name + "'");
                    }
                    reads->textures.emplace(resource.name, found->second);
                }
            }
        RenderGraphWorkStorage::PassBindings bindings;
        if (reads) {
            const auto old = storage.passInstances.find(pass.name);
            if (old != storage.passInstances.end()) {
                bindings = old->second;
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
    storage.passInstances = std::move(next);
    return true;
}

rhi::ComputeGraphReads
WorldRayGraphReadPublications(const RenderGraphDescription &graph,
                              const std::array<std::shared_ptr<const rhi::BufferResource>, 2> &geometry,
                              const std::shared_ptr<const raytracing::RayWorldMaterialPublication> &materials)
{
    rhi::ComputeGraphReads result;
    for (const auto &buffer : graph.buffers) {
        std::shared_ptr<const rhi::BufferResource> owner;
        switch (buffer.frameBuffer) {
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
        if (owner)
            result.buffers.emplace(buffer.name,
                                   rhi::ComputeGraphReads::Buffer{owner->GetBuffer(), buffer.byteOffset,
                                                                  owner->GetByteSize() - buffer.byteOffset, owner});
    }
    if (materials)
        for (const auto &texture : graph.textures)
            if (texture.IsWorldRayPage()) {
                const auto &owner = materials->pages[texture.role == GraphTextureRole::WorldRayDataPages ? 1 : 0];
                result.textures.emplace(
                    texture.name,
                    rhi::ComputeGraphReads::Texture{owner->GetView(), owner->GetSampler(), owner, owner->GetFormat()});
            }
    return result;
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
