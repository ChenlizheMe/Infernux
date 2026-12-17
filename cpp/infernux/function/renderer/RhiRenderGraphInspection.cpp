#include "RhiRenderGraph.h"
#include "RhiRenderGraphProgram.h"

#include <sstream>

namespace infernux
{

const std::vector<uint32_t> &RhiRenderGraph::CompiledPassOrder() const noexcept
{
    return m_program->StructureCompiler().Result().schedule.order;
}

const std::vector<GraphQueueOwnershipTransferInfo> &RhiRenderGraph::QueueOwnershipTransfers() const noexcept
{
    return m_program->Ownership().transfers;
}

std::vector<std::string> RhiRenderGraph::CompiledPassNames() const
{
    std::vector<std::string> names;
    names.reserve(CompiledPassOrder().size());
    for (uint32_t passIndex : CompiledPassOrder())
        names.push_back(m_program->Pass(passIndex).name);
    return names;
}

std::vector<GraphPassCompileInfo> RhiRenderGraph::PassCompileInfos() const
{
    std::vector<GraphPassCompileInfo> infos;
    infos.reserve(m_program->Declarations().size());
    for (uint32_t id = 0; id < m_program->Declarations().size(); ++id) {
        const auto &pass = m_program->Pass(id);
        infos.push_back({pass.name, pass.type, m_program->IsPassCulled(id), m_program->PassRetention(id), pass.device,
                         m_program->PassQueue(id), pass.domain, pass.view});
    }
    return infos;
}

GraphPassRenderingContract RhiRenderGraph::PassRenderingContract(std::string_view passName) const noexcept
{
    const auto pass = m_program->FindPass(passName);
    if (pass == GraphPassHandle::InvalidId)
        return {};

    GraphPassRenderingContract contract;
    contract.found = true;
    contract.culled = m_program->IsPassCulled(pass);
    if (const auto *declaration = m_program->FindRasterDeclaration(pass)) {
        contract.depthReadOnly = declaration->DepthReadOnly();
        contract.depthAttachment = declaration->Depth().resource;
    }
    if (const auto *raster = m_program->FindRasterPass(pass))
        contract.attachments = raster->signature;
    return contract;
}

std::string RhiRenderGraph::DescribeCompiledGraph() const
{
    std::ostringstream oss;
    oss << "RhiRenderGraph (" << m_program->Declarations().size() << " passes, " << m_program->ResourceVersions().Size()
        << " resources)\n";

    const auto &structure = m_program->StructureCompiler();
    oss << "Structural cache: " << structure.Hits() << " hits, " << structure.Misses() << " misses, "
        << structure.CacheSize() << " entries\n";
    oss << "\nPasses:\n";
    for (uint32_t id = 0; id < m_program->Declarations().size(); ++id) {
        oss << "  [" << id << "] " << m_program->Pass(id).name;
        const char *reason = "unreachable";
        switch (m_program->PassRetention(id)) {
        case GraphPassRetention::GraphOutput:
            reason = "graph-output";
            break;
        case GraphPassRetention::SideEffect:
            reason = "side-effect";
            break;
        case GraphPassRetention::ExternalWrite:
            reason = "external-write";
            break;
        case GraphPassRetention::Dependency:
            reason = "dependency";
            break;
        case GraphPassRetention::Unreachable:
            break;
        }
        oss << (m_program->IsPassCulled(id) ? " (CULLED: " : " (RETAINED: ") << reason << ")";
        oss << "\n";

        const auto &declaration = m_program->Declarations()[id];
        if (!declaration.reads.empty()) {
            oss << "    Reads: ";
            for (const auto &read : declaration.reads) {
                oss << m_program->Resource(read.resource.id).name << "#" << read.resource.version;
                if (static_cast<int>(read.usage & GraphResourceUsage::VersionDependency) != 0)
                    oss << "[order]";
                oss << " ";
            }
            oss << "\n";
        }

        if (!declaration.writes.empty()) {
            oss << "    Writes: ";
            for (const auto &write : declaration.writes) {
                oss << m_program->Resource(write.resource.id).name << "#" << write.resource.version << " ";
            }
            oss << "\n";
        }
    }

    oss << "\nResources:\n";
    const auto &lifetimes = m_program->StructureCompiler().Result().lifetimes;
    for (uint32_t id = 0; id < m_program->ResourceVersions().Size(); ++id) {
        const auto &resource = m_program->Resource(id);
        oss << "  " << resource.name;
        if (resource.imported) {
            oss << " (external)";
        }
        if (id < lifetimes.size())
            oss << " - first pass: " << lifetimes[id].first << ", last pass: " << lifetimes[id].last;
        oss << "\n";
    }

    return oss.str();
}

} // namespace infernux
