#include "RhiBackend.h"

#include "../host/RendererBackendHost.h"

namespace infernux::rhi
{

std::unique_ptr<RendererBackendHost> Backend::CreateEditorRenderHost(int /*framesInFlight*/)
{
    return nullptr;
}

} // namespace infernux::rhi

