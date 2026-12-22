#include "ShaderBuildStatistics.h"

#include <atomic>

namespace infernux
{
namespace
{
std::atomic<uint64_t> compilationAttempts{0};
std::atomic<uint64_t> graphicsPipelineCreationAttempts{0};
std::atomic<uint64_t> computePipelineCreationAttempts{0};
std::array<std::atomic<uint64_t>, static_cast<std::size_t>(ShaderBuildPhase::Count)> elapsedNanoseconds{};
} // namespace

void RecordShaderCompilationAttempt() noexcept
{
    compilationAttempts.fetch_add(1, std::memory_order_relaxed);
}

void RecordGraphicsPipelineCreationAttempt() noexcept
{
    graphicsPipelineCreationAttempts.fetch_add(1, std::memory_order_relaxed);
}

void RecordComputePipelineCreationAttempt() noexcept
{
    computePipelineCreationAttempts.fetch_add(1, std::memory_order_relaxed);
}

ShaderBuildStatistics GetShaderBuildStatistics() noexcept
{
    ShaderBuildStatistics result{compilationAttempts.load(std::memory_order_relaxed),
                                 graphicsPipelineCreationAttempts.load(std::memory_order_relaxed),
                                 computePipelineCreationAttempts.load(std::memory_order_relaxed)};
    for (std::size_t phase = 0; phase < elapsedNanoseconds.size(); ++phase)
        result.elapsedNanoseconds[phase] = elapsedNanoseconds[phase].load(std::memory_order_relaxed);
    return result;
}

void RecordShaderBuildTime(ShaderBuildPhase phase, uint64_t nanoseconds) noexcept
{
    elapsedNanoseconds[static_cast<std::size_t>(phase)].fetch_add(nanoseconds, std::memory_order_relaxed);
}

} // namespace infernux
