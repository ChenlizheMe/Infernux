#include "RayWorldMaterials.h"
#include "RayMaterial.h"

#include <core/error/InxError.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/shader/ShaderProgramCode.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <exception>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tuple>

namespace infernux::raytracing
{
namespace
{

constexpr uint64_t TransferWindow = 4 * 1024 * 1024;
constexpr uint64_t RasterWriteWindow = 1024 * 1024;
// Conservative starting estimate per normalized RGBA8 texel until backend timings are available.
constexpr uint64_t NanosecondsPerPagePixel = 4;
constexpr uint32_t StripeLimit = 16;
constexpr uint64_t MeasuredRasterWriteWindow = 8 * 1024 * 1024;
constexpr uint32_t MeasuredStripeLimit = 64;
struct MaterialRevision
{
    struct Surface
    {
        uint32_t id;
        std::shared_ptr<InxMaterial> material;
        std::shared_ptr<const RendererParameterBlock> parameters;
    };

    MaterialRevision(const RenderWorldFrame &world, uint64_t textureGeneration)
        : worldId(world.WorldId()), epoch(world.SimulationEpoch()), textures(textureGeneration),
          structuralRevision(world.StructuralRevision()), meshMaterialRevision(world.MeshMaterialRevision()),
          contentRevision(world.ContentRevision())
    {
        surfaces.reserve(world.DrawCalls().drawCalls.size());
        for (const auto &draw : world.DrawCalls().drawCalls)
            if (draw.indexCount)
                surfaces.push_back({draw.surfaceId, draw.material,
                                    UsesRayMaterialParameters(draw.material.get()) ? draw.parameterBlock : nullptr});
    }

    bool Matches(const RenderWorldFrame &world, uint64_t textureGeneration, const RayLitMaterialLayout &layout) const
    {
        if (worldId != world.WorldId() || epoch != world.SimulationEpoch() || textures != textureGeneration)
            return false;
        if (structuralRevision == world.StructuralRevision() && meshMaterialRevision == world.MeshMaterialRevision() &&
            contentRevision == world.ContentRevision()) {
            return true;
        }
        size_t surface = 0;
        for (const auto &draw : world.DrawCalls().drawCalls) {
            if (!draw.indexCount)
                continue;
            if (surface == surfaces.size())
                return false;
            const auto &previous = surfaces[surface++];
            if (previous.id != draw.surfaceId || previous.material != draw.material)
                return false;
            if (previous.parameters != draw.parameterBlock && UsesRayMaterialParameters(draw.material.get()) &&
                !layout.SameParameters(*draw.material, previous.parameters.get(), draw.parameterBlock.get())) {
                return false;
            }
        }
        if (surface != surfaces.size())
            return false;
        size_t updateIdx = 0;
        for (const auto &draw : world.DrawCalls().drawCalls) {
            if (!draw.indexCount)
                continue;
            auto &previous = surfaces[updateIdx++];
            previous.parameters = UsesRayMaterialParameters(draw.material.get()) ? draw.parameterBlock : nullptr;
        }
        structuralRevision = world.StructuralRevision();
        meshMaterialRevision = world.MeshMaterialRevision();
        contentRevision = world.ContentRevision();
        return true;
    }

    uint64_t worldId, epoch, textures;
    mutable uint64_t structuralRevision = 0;
    mutable uint64_t meshMaterialRevision = 0;
    mutable uint64_t contentRevision = 0;
    // These are immutable publications from the frozen World, not the live authors.
    // Retain their owners after publication so allocator address reuse cannot match
    // a later material edit. Pose, camera and light changes do not change this key.
    mutable std::vector<Surface> surfaces;
};

uint64_t PageWindow(uint64_t gpuNanoseconds) noexcept
{
    return std::min(RasterWriteWindow / 4, gpuNanoseconds / NanosecondsPerPagePixel) * 4;
}

uint64_t PageCost(uint64_t bytes, double nanosecondsPerPixel) noexcept
{
    return static_cast<uint64_t>(std::ceil(double(bytes / 4) * nanosecondsPerPixel));
}

bool SameMaterialRecords(const ShaderTargetCode &a, const ShaderTargetCode &b)
{
    const auto recordResources = [](const auto &resources) {
        std::vector<const ShaderResourceLayout *> result;
        for (const auto &resource : resources)
            if (resource.set == 3)
                result.push_back(&resource);
        return result;
    };
    const auto left = recordResources(a.resources), right = recordResources(b.resources);
    if (left.size() != right.size())
        return false;
    for (size_t i = 0; i < left.size(); ++i)
        if (left[i]->name != right[i]->name || left[i]->elementStride != right[i]->elementStride ||
            !(left[i]->value == right[i]->value))
            return false;
    if (a.reflection == b.reflection)
        return true;
    return nlohmann::json::parse(a.reflection).value("infernux_ray_surfaces", nlohmann::json::array()) ==
           nlohmann::json::parse(b.reflection).value("infernux_ray_surfaces", nlohmann::json::array());
}

constexpr uint64_t InlineTableByteLimit = 4 * 1024 * 1024;

uint64_t RoundTableStorageBytes(const rhi::Device &device, uint64_t bytes) noexcept
{
    uint64_t capacity = 64ull * 1024ull;
    while (capacity < bytes && capacity <= (std::numeric_limits<uint64_t>::max)() / 2)
        capacity *= 2;
    if (capacity < bytes || !device.GetCapabilities().IsStorageBufferRangeValid(0, capacity))
        return bytes;
    return capacity;
}

std::shared_ptr<const rhi::BufferResource> AllocateTable(rhi::Device &device, uint64_t bytes)
{
    if (!device.GetCapabilities().IsStorageBufferRangeValid(0, bytes))
        throw std::length_error("Ray material table exceeds the device storage range");
    rhi::BufferDesc desc;
    desc.byteSize = RoundTableStorageBytes(device, bytes);
    desc.usage = rhi::BufferUsageFlags::Storage;
    desc.memory = rhi::BufferMemory::Upload;
    desc.queueAccess = rhi::QueueAccessFlags::Graphics | rhi::QueueAccessFlags::Compute;
    const auto buffer = device.CreateBuffer(desc);
    if (!buffer.IsValid())
        throw std::runtime_error("Could not allocate a ray material table");
    return std::make_shared<rhi::BufferResource>(device, buffer, bytes);
}

const char *PageIssue(RayTexturePageIssue issue) noexcept
{
    switch (issue) {
    case RayTexturePageIssue::SourceUnavailable:
        return "has no resident allocation";
    case RayTexturePageIssue::UnsupportedSource:
        return "must be a filterable single-sampled 2D color view";
    case RayTexturePageIssue::DeviceLimit:
        return "exceeds the texture page device limits";
    case RayTexturePageIssue::ByteBudget:
        return "exceeds the texture page storage budget";
    case RayTexturePageIssue::None:
        return "has no texture page plan";
    }
    return "cannot be placed in a ray texture page";
}

} // namespace

rhi::TextureUploadRequest RayPlaceholderTextureUpload(RayTexturePageClass pageClass) noexcept
{
    static constexpr std::array<uint8_t, 4> texel{0, 0, 0, 0};
    static constexpr rhi::TextureSubresourceUpload subresource{texel.data(), texel.size(), 0, 0, 1, 1, 1, 1, 4, 4};
    rhi::TextureUploadRequest request;
    request.texture.format =
        pageClass == RayTexturePageClass::Color ? rhi::PixelFormat::RGBA8Srgb : rhi::PixelFormat::RGBA8UNorm;
    request.texture.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::TransferDestination;
    request.view.dimension = rhi::TextureViewDimension::Texture2DArray;
    request.view.format = request.texture.format;
    request.view.usage = rhi::TextureUsageFlags::Sampled;
    request.sampler.addressU = request.sampler.addressV = request.sampler.addressW = rhi::AddressMode::ClampToEdge;
    request.sampler.minFilter = request.sampler.magFilter = request.sampler.mipFilter = rhi::FilterMode::Linear;
    request.subresources = &subresource;
    request.subresourceCount = 1;
    return request;
}

class RayWorldMaterialAtlas final
{
  public:
    explicit RayWorldMaterialAtlas(const RayTexturePagePlan &plan) : layout(plan.pages), bytes(plan.byteSize)
    {
        for (const auto &layer : plan.layers)
            layers.emplace(Identity(layer.source), layer.slot);
    }

    std::optional<std::vector<RayTexturePageSlot>> FindSlots(const RayTexturePagePlan &plan) const
    {
        for (size_t i = 0; i < layout.size(); ++i) {
            if (!plan.pages[i])
                continue;
            if (!layout[i])
                return std::nullopt;
            const auto &wanted = *plan.pages[i];
            if (layout[i]->width != wanted.width || layout[i]->height != wanted.height ||
                layout[i]->mipLevels != wanted.mipLevels)
                return std::nullopt;
        }
        std::array<std::vector<RayTexturePageSlot>, 2> remap;
        for (const auto &layer : plan.layers) {
            const auto found = layers.find(Identity(layer.source));
            if (found == layers.end())
                return std::nullopt;
            remap[static_cast<size_t>(layer.slot.pageClass)].push_back(found->second);
        }
        std::vector<RayTexturePageSlot> slots;
        slots.reserve(plan.slots.size());
        for (const auto &slot : plan.slots)
            slots.push_back(remap[static_cast<size_t>(slot.pageClass)][slot.layer]);
        return slots;
    }

    std::array<std::shared_ptr<const rhi::TextureGpuView>, 2> pages;
    const std::array<std::optional<rhi::TextureDesc>, 2> layout;
    const uint64_t bytes;

  private:
    using TextureIdentity = std::tuple<RayTexturePageClass, std::string, uint64_t, uint64_t, uint32_t, uint32_t,
                                       uint32_t, rhi::PixelFormat>;
    static TextureIdentity Identity(const RayTexturePageSource &source)
    {
        const auto &view = source.view->GetViewDesc();
        return {source.pageClass,
                std::string(source.view->GetSourceId()),
                source.view->GetRevision(),
                source.contentGeneration,
                view.baseLayer,
                view.baseMip,
                view.mipCount,
                view.format};
    }

    std::map<TextureIdentity, RayTexturePageSlot> layers;
};

class RayWorldMaterialRequest final
{
  public:
    RayWorldMaterialRequest(std::shared_ptr<const RenderWorldFrame> frame,
                            std::shared_ptr<const RayLitMaterialLayout> materialLayout, MaterialRevision key)
        : revision(std::move(key)), layout(std::move(materialLayout)), world(std::move(frame))
    {
    }

    const MaterialRevision revision;
    const std::shared_ptr<const RayLitMaterialLayout> layout;
    std::shared_ptr<const RenderWorldFrame> world;
    std::shared_ptr<const RayWorldMaterialPublication> value;
    std::string error;
};

class RayWorldMaterialBuild final
{
  public:
    explicit RayWorldMaterialBuild(const std::shared_ptr<RayWorldMaterialRequest> &value) : request(value)
    {
    }

    const char *preparation = "Resolve source textures";
    uint64_t requiredAtlasBytes = 0, availableAtlasBytes = 0;
    // Keep resolved dependencies resident until this frozen request can finish.
    using TextureKey = std::tuple<uintptr_t, uintptr_t, std::string_view>;
    struct CapturedTexture
    {
        std::optional<RayLitTexture> value;
        std::shared_ptr<RaySourceTextureLease> pending;
    };
    std::map<TextureKey, CapturedTexture> capturedTextures;

    [[nodiscard]] bool UploadPending() const noexcept
    {
        return (atlas || (candidate && !candidate->Failed())) && !materialBytes.empty();
    }

    [[nodiscard]] uint64_t UploadBytes(uint64_t allowance) const noexcept
    {
        const uint64_t window = (std::min)(allowance, TransferWindow);
        return (std::min)(uint64_t{materialBytes.size()} - tableOffset, window & ~uint64_t{3});
    }

    void Upload(rhi::Device &device, uint64_t bytes)
    {
        if (!materials)
            materials = AllocateTable(device, materialBytes.size());
        if (!device.WriteBuffer(materials->GetBuffer(), tableOffset, materialBytes.data() + tableOffset, bytes))
            throw std::runtime_error("Could not upload a ray material table");
        tableOffset += bytes;
        if (tableOffset == materialBytes.size()) {
            std::vector<std::byte>{}.swap(materialBytes);
            storage.reset();
        }
    }

    std::weak_ptr<RayWorldMaterialRequest> request;
    std::optional<RayTexturePagePlan> plan;
    std::shared_ptr<RayTexturePageCandidate> candidate;
    std::shared_ptr<RayWorldMaterialAtlas> candidateAtlas;
    std::shared_ptr<const RayWorldMaterialAtlas> atlas;
    std::vector<std::byte> materialBytes;
    std::shared_ptr<const rhi::BufferResource> materials;
    std::shared_ptr<FrameCpuStorageClaim> storage;
    std::shared_ptr<rhi::WorkCompletionReceipt> receipt;
    std::exception_ptr failure;
    uint64_t retryOpportunity = 0;
    uint64_t tableOffset = 0;
    CollectRayPageTiming collectTiming;
    uint64_t timedBytes = 0, timingOpportunity = 0, timingGrant = 0;
};

RayWorldMaterials::RayWorldMaterials(FrameWorkOwner &owner, rhi::Device &device, ResolveRayWorldTexture resolver,
                                     ResolveRayPlaceholderTexture placeholders, uint64_t atlasByteBudget)
    : m_owner(owner), m_device(device), m_pageRenderer(device), m_resolve(std::move(resolver)),
      m_placeholder(std::move(placeholders)), m_atlasByteBudget(atlasByteBudget)
{
    FrameWorkSource source;
    source.observe = [this] { Observe(); };
    source.refresh = source.observe;
    source.describe = [this] { return Describe(); };
    source.advance = [this](bool, uint64_t) { return Advance(); };
    m_source = owner.AddSource(std::move(source));
}

RayWorldMaterials::~RayWorldMaterials()
{
    m_owner.RemoveSource(m_source);
}

RayWorldMaterialBinding RayWorldMaterials::Acquire(const std::shared_ptr<const RenderWorldFrame> &world,
                                                   const std::shared_ptr<const ShaderTargetCode> &program,
                                                   uint64_t textureContentGeneration,
                                                   std::shared_ptr<const RayWorldMaterialRequest> &request)
{
    assert(world && program);
    std::shared_ptr<const RayLitMaterialLayout> layout;
    m_layouts.erase(std::remove_if(m_layouts.begin(), m_layouts.end(),
                                   [](const auto &entry) { return entry.program.expired() || entry.layout.expired(); }),
                    m_layouts.end());
    for (const auto &entry : m_layouts)
        if (!entry.program.owner_before(program) && !program.owner_before(entry.program)) {
            layout = entry.layout.lock();
            break;
        }
    if (!layout) {
        for (const auto &entry : m_layouts)
            if (const auto existing = entry.program.lock(); SameMaterialRecords(*existing, *program)) {
                layout = entry.layout.lock();
                break;
            }
        if (!layout)
            layout = std::make_shared<RayLitMaterialLayout>(*program);
        m_layouts.push_back({program, layout});
    }
    if (!request || !request->revision.Matches(*world, textureContentGeneration, *layout) ||
        request->layout != layout) {
        request.reset();
        m_requests.erase(
            std::remove_if(m_requests.begin(), m_requests.end(), [](const auto &entry) { return entry.expired(); }),
            m_requests.end());
        for (const auto &entry : m_requests) {
            if (auto item = entry.lock();
                item && item->layout == layout && item->revision.Matches(*world, textureContentGeneration, *layout)) {
                request = std::move(item);
                break;
            }
        }
        if (!request) {
            auto item = std::make_shared<RayWorldMaterialRequest>(world, layout,
                                                                  MaterialRevision(*world, textureContentGeneration));
            m_requests.emplace_back(item);
            if (!TryPublishInline(item)) {
                m_waiting.emplace_back(item);
                m_owner.Wake(m_source);
            }
            request = std::move(item);
        }
    }
    return {request->value, static_cast<bool>(request->world), request->error};
}

bool RayWorldMaterials::TryPublishInline(const std::shared_ptr<RayWorldMaterialRequest> &request)
{
    if (m_active || !m_waiting.empty() || m_atlases.empty())
        return false;
    try {
        std::map<RayWorldMaterialBuild::TextureKey, std::optional<RayLitTexture>> capturedTextures;
        const std::shared_ptr<RaySourceTextureLease> noLease;
        auto input = request->layout->Capture(request->world->DrawCalls(),
                                              [&](const InxMaterial &material, const RendererParameterBlock *parameters,
                                                  std::string_view property) -> std::optional<RayLitTexture> {
                                                  const RayWorldMaterialBuild::TextureKey key{
                                                      reinterpret_cast<uintptr_t>(&material),
                                                      reinterpret_cast<uintptr_t>(parameters), property};
                                                  auto [it, inserted] = capturedTextures.try_emplace(key);
                                                  if (inserted)
                                                      it->second = m_resolve(material, parameters, property, noLease);
                                                  return it->second;
                                              });
        if (!input || input->materials.empty() || input->materials.size() > InlineTableByteLimit)
            return false;
        auto prepared =
            PrepareRayTexturePages(m_device.GetDeviceId(), m_device.GetCapabilities(), m_atlasByteBudget,
                                   PageWindow(m_owner.ResourceState(FrameWorkResource::Gpu).limit), input->sources);
        if (!prepared.plan)
            return false;
        std::shared_ptr<const RayWorldMaterialAtlas> matchedAtlas;
        for (const auto &entry : m_atlases) {
            if (auto atlas = entry.lock()) {
                if (auto slots = atlas->FindSlots(*prepared.plan)) {
                    prepared.plan->slots = std::move(*slots);
                    matchedAtlas = std::move(atlas);
                    break;
                }
            }
        }
        if (!matchedAtlas)
            return false;
        input->ApplyPageSlots(prepared.plan->slots);
        auto materials = AllocateTable(m_device, input->materials.size());
        if (!m_device.WriteBuffer(materials->GetBuffer(), 0, input->materials.data(), input->materials.size()))
            return false;
        auto value = std::make_shared<RayWorldMaterialPublication>();
        value->materials = std::move(materials);
        value->pages = matchedAtlas->pages;
        value->atlas = matchedAtlas;
        m_residentAtlases.erase(std::remove(m_residentAtlases.begin(), m_residentAtlases.end(), matchedAtlas),
                                m_residentAtlases.end());
        m_residentAtlases.push_back(std::move(matchedAtlas));
        request->value = std::move(value);
        request->world.reset();
        m_lastCompletedRequest = request;
        return true;
    } catch (...) {
        return false;
    }
}

std::string RayWorldMaterials::DescribePreparation(const std::shared_ptr<const RayWorldMaterialRequest> &request) const
{
    if (!request)
        return {};
    if (!request->error.empty())
        return "Failed to prepare ray materials (" + request->error + ")";
    if (!request->world)
        return {};
    if (!m_active || m_active->request.lock() != request)
        return "Queued";
    const auto &build = *m_active;
    if (build.UploadPending())
        return "Upload material table";
    if (build.receipt)
        return "Await atlas normalization GPU receipt";
    if (build.candidate && !build.candidate->Publication()) {
        if (m_owner.IsGpuForegroundBlocked())
            return std::string("Normalize atlas, ") + m_owner.GpuUnavailableReason();
        return "Normalize atlas";
    }
    if (build.plan && build.requiredAtlasBytes > build.availableAtlasBytes)
        return "Atlas budget: need " + std::to_string(build.requiredAtlasBytes) + " B, available " +
               std::to_string(build.availableAtlasBytes) + " B";
    return build.preparation;
}

std::shared_ptr<RayTexturePageBatch> RayWorldMaterials::PreparePageBatch()
{
    constexpr auto resource = FrameWorkResource::Gpu;
    if (!m_active || !m_active->candidate || m_active->UploadPending() || m_active->request.expired() ||
        m_owner.IsGpuForegroundBlocked())
        return {};
    const auto maximum = m_hasPageTiming ? MeasuredRasterWriteWindow : RasterWriteWindow;
    const auto pixels =
        std::min(double(maximum / 4), double(m_owner.ResourceRemaining(resource)) / m_pageNanosecondsPerPixel);
    const auto bytes = static_cast<uint64_t>(pixels) * 4;
    if (!bytes || !m_owner.CanAdmitResource(resource, PageCost(bytes, m_pageNanosecondsPerPixel)))
        return {};
    try {
        return m_active->candidate->PrepareBatch(m_pageRenderer, bytes,
                                                 m_hasPageTiming ? MeasuredStripeLimit : StripeLimit);
    } catch (...) {
        m_active->failure = std::current_exception();
        FailPageBatch();
        return {};
    }
}

bool RayWorldMaterials::AcceptPageBatch(const RayTexturePageBatch &batch, CollectRayPageTiming timing) noexcept
{
    if (!m_active || !m_active->candidate || !m_active->candidate->Accept(batch))
        return false;
    m_active->receipt = batch.Receipt();
    m_active->collectTiming = std::move(timing);
    m_active->timedBytes = batch.ByteSize();
    m_active->timingOpportunity = m_owner.Opportunity();
    m_active->timingGrant =
        m_owner.RecordAcceptedResource(FrameWorkResource::Gpu, PageCost(batch.ByteSize(), m_pageNanosecondsPerPixel));
    return true;
}

void RayWorldMaterials::FailPageBatch() noexcept
{
    assert(m_active && m_active->candidate && !m_active->receipt);
    m_active->candidate->Fail();
    m_owner.ReportProgress();
}

void RayWorldMaterials::Observe()
{
    if (!m_active)
        return;
    auto &build = *m_active;
    if (build.receipt) {
        if (!build.candidate->Observe())
            return;
        if (build.collectTiming) {
            const auto elapsed = build.collectTiming(*build.receipt);
            if (elapsed && *elapsed && build.timedBytes >= 4) {
                m_owner.ObserveResource(FrameWorkResource::Gpu, *elapsed, build.timingOpportunity, build.timingGrant);
                // Slow samples raise the estimate immediately within the bounded update.
                // Faster samples converge gradually rather than trusting one short batch.
                const auto sample = std::clamp(double(*elapsed) / double(build.timedBytes / 4),
                                               std::max(0.05, m_pageNanosecondsPerPixel / 4.0),
                                               std::min(1024.0, m_pageNanosecondsPerPixel * 4.0));
                m_pageNanosecondsPerPixel = std::max(sample, m_pageNanosecondsPerPixel * 0.25 + sample * 0.75);
                m_hasPageTiming = true;
            }
            build.collectTiming = {};
        }
        build.receipt.reset();
    }
    if (build.request.expired()) {
        m_active.reset();
        m_owner.ReportProgress();
    }
}

FrameWorkFacts RayWorldMaterials::Describe()
{
    while (!m_waiting.empty() && m_waiting.front().expired())
        m_waiting.pop_front();

    FrameWorkFacts facts;
    facts.pending = m_active || !m_waiting.empty();
    if (!facts.pending)
        return facts;
    if (m_active && m_active->UploadPending()) {
        constexpr auto resource = FrameWorkResource::Transfer;
        const auto bytes = m_active->UploadBytes(m_owner.ResourceRemaining(resource));
        facts.host.ready = bytes && m_owner.CanAdmitResource(resource, bytes);
    } else if (!m_active ||
               ((!m_active->candidate || m_active->candidate->Publication() || m_active->candidate->Failed()) &&
                m_active->retryOpportunity != m_owner.Opportunity())) {
        facts.host.ready = m_owner.CanAdmitResource(FrameWorkResource::Cpu, 0);
    }
    return facts;
}

bool RayWorldMaterials::Advance()
{
    if (!m_active && m_waiting.empty())
        return false;
    auto request = m_active ? m_active->request.lock() : m_waiting.front().lock();
    if (!request)
        return false;
    if (!m_active) {
        m_active = std::make_unique<RayWorldMaterialBuild>(request);
        m_waiting.pop_front();
    }
    auto &build = *m_active;
    try {
        if (build.UploadPending()) {
            constexpr auto resource = FrameWorkResource::Transfer;
            const auto bytes = build.UploadBytes(m_owner.ResourceRemaining(resource));
            if (!bytes || !m_owner.CanAdmitResource(resource, bytes))
                return false;
            build.Upload(m_device, bytes);
            const auto grant = m_owner.RecordAcceptedResource(resource, bytes);
            m_owner.ObserveResource(resource, bytes, m_owner.Opportunity(), grant);
            return true;
        }
        constexpr auto resource = FrameWorkResource::Cpu;
        if (!m_owner.CanAdmitResource(resource, 0))
            return false;
        const auto grant = m_owner.RecordAcceptedResource(resource, 0);
        const auto started = std::chrono::steady_clock::now();
        const bool progressed = AdvanceCpu(request);
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started);
        m_owner.ObserveResource(resource, static_cast<uint64_t>(elapsed.count()), m_owner.Opportunity(), grant);
        if (!progressed)
            build.retryOpportunity = m_owner.Opportunity();
        return progressed;
    } catch (const std::exception &error) {
        request->error = error.what();
        request->world.reset();
        m_active.reset();
        INXLOG_ERROR("World ray material preparation failed: ", request->error);
        return true;
    }
}

bool RayWorldMaterials::AdvanceCpu(const std::shared_ptr<RayWorldMaterialRequest> &request)
{
    auto &build = *m_active;
    if (!build.atlas && !build.candidate) {
        if (!build.plan) {
            build.preparation = "Resolve source textures";
            auto input = request->layout->Capture(
                request->world->DrawCalls(),
                [&](const InxMaterial &material, const RendererParameterBlock *parameters,
                    std::string_view property) -> std::optional<RayLitTexture> {
                    const RayWorldMaterialBuild::TextureKey key{reinterpret_cast<uintptr_t>(&material),
                                                                reinterpret_cast<uintptr_t>(parameters), property};
                    auto &capture = build.capturedTextures[key];
                    if (capture.value)
                        return capture.value;
                    if (!capture.pending)
                        capture.pending = std::make_shared<RaySourceTextureLease>();
                    capture.value = m_resolve(material, parameters, property, capture.pending);
                    if (capture.value)
                        capture.pending.reset();
                    return capture.value;
                });
            if (!input)
                return false;
            auto prepared =
                PrepareRayTexturePages(m_device.GetDeviceId(), m_device.GetCapabilities(), m_atlasByteBudget,
                                       PageWindow(m_owner.ResourceState(FrameWorkResource::Gpu).limit), input->sources);
            if (!prepared.plan)
                throw std::invalid_argument("Ray Lit texture source " + std::to_string(prepared.sourceIndex) + " " +
                                            PageIssue(prepared.issue));
            build.capturedTextures.clear();
            // Texture layers are independent of each World's surface-indexed
            // material records. Rebind the records to a matching complete atlas.
            for (const auto &entry : m_atlases)
                if (auto atlas = entry.lock())
                    if (auto slots = atlas->FindSlots(*prepared.plan)) {
                        prepared.plan->slots = std::move(*slots);
                        build.atlas = std::move(atlas);
                        break;
                    }
            input->ApplyPageSlots(prepared.plan->slots);
            build.materialBytes = std::move(input->materials);
            build.storage = m_owner.TrackOwnedCpuStorage(build.materialBytes.size());
            if (build.atlas)
                return true;
            build.plan = std::move(prepared.plan);
        }
        // Evict cached atlases in use order. In-flight publications remain charged.
        build.requiredAtlasBytes = build.plan->byteSize;
        build.availableAtlasBytes = AvailableAtlasBytes();
        if (build.requiredAtlasBytes > build.availableAtlasBytes && m_lastCompletedRequest) {
            m_lastCompletedRequest.reset();
            build.availableAtlasBytes = AvailableAtlasBytes();
        }
        while (build.requiredAtlasBytes > build.availableAtlasBytes) {
            if (m_residentAtlases.empty())
                return false;
            m_residentAtlases.pop_front();
            build.availableAtlasBytes = AvailableAtlasBytes();
        }
        build.preparation = "Prepare atlas storage";
        for (std::size_t index = 0; index < m_emptyPages.size(); ++index) {
            if (!build.plan->pages[index] && !m_emptyPages[index]) {
                m_emptyPages[index] = m_placeholder(static_cast<RayTexturePageClass>(index));
                if (!m_emptyPages[index])
                    return false;
            }
        }
        build.candidateAtlas = std::make_shared<RayWorldMaterialAtlas>(*build.plan);
        build.candidate = RayTexturePageCandidate::Create(
            m_device, std::move(*build.plan), "world/ray_materials/" + std::to_string(request->world->WorldId()),
            ++m_revision);
        build.plan.reset();
        build.preparation = "Publish material atlas";
        return true;
    }
    if (!build.atlas) {
        if (build.failure)
            std::rethrow_exception(build.failure);
        if (build.candidate->Failed())
            throw std::runtime_error("Ray texture page submission failed");
        const auto &textures = build.candidate->Publication();
        if (!textures)
            return false;
        for (size_t i = 0; i < textures->pages.size(); ++i)
            build.candidateAtlas->pages[i] = textures->pages[i] ? textures->pages[i] : m_emptyPages[i];
        build.atlas = std::move(build.candidateAtlas);
        m_atlases.emplace_back(build.atlas);
    }

    auto value = std::make_shared<RayWorldMaterialPublication>();
    value->materials = std::move(build.materials);
    value->pages = build.atlas->pages;
    value->atlas = build.atlas;
    m_residentAtlases.erase(std::remove(m_residentAtlases.begin(), m_residentAtlases.end(), build.atlas),
                            m_residentAtlases.end());
    m_residentAtlases.push_back(std::move(build.atlas));
    request->value = std::move(value);
    request->world.reset();
    // Allow a later view to reacquire the finished table when it temporarily
    // stops requesting GI. Acquire still validates the World and layout.
    m_lastCompletedRequest = request;
    m_active.reset();
    return true;
}

uint64_t RayWorldMaterials::AvailableAtlasBytes()
{
    uint64_t available = m_atlasByteBudget;
    m_atlases.erase(std::remove_if(m_atlases.begin(), m_atlases.end(),
                                   [&](const auto &entry) {
                                       const auto value = entry.lock();
                                       if (!value)
                                           return true;
                                       available -= (std::min)(available, value->bytes);
                                       return false;
                                   }),
                    m_atlases.end());
    return available;
}

} // namespace infernux::raytracing
