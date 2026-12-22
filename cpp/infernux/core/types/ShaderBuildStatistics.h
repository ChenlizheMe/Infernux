#pragma once

#include <array>
#include <chrono>
#include <core/FoundationApi.h>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace infernux
{

enum class ShaderBuildPhase : uint8_t
{
    SlangWait,
    SlangModule,
    SlangLink,
    SlangTarget,
    GraphicsPipeline,
    ComputePipeline,
    Count,
};

/// Process totals of build attempts and elapsed time at instrumented build
/// sites. Concurrent work contributes separately to the elapsed totals.
struct ShaderBuildStatistics
{
    uint64_t compilationAttempts = 0;
    uint64_t graphicsPipelineCreationAttempts = 0;
    uint64_t computePipelineCreationAttempts = 0;
    std::array<uint64_t, static_cast<std::size_t>(ShaderBuildPhase::Count)> elapsedNanoseconds{};

    [[nodiscard]] double Milliseconds(ShaderBuildPhase phase) const noexcept
    {
        return static_cast<double>(elapsedNanoseconds[static_cast<std::size_t>(phase)]) / 1.0e6;
    }
};

INFERNUX_FOUNDATION_API void RecordShaderCompilationAttempt() noexcept;
INFERNUX_FOUNDATION_API void RecordGraphicsPipelineCreationAttempt() noexcept;
INFERNUX_FOUNDATION_API void RecordComputePipelineCreationAttempt() noexcept;
INFERNUX_FOUNDATION_API void RecordShaderBuildTime(ShaderBuildPhase phase, uint64_t nanoseconds) noexcept;
[[nodiscard]] INFERNUX_FOUNDATION_API ShaderBuildStatistics GetShaderBuildStatistics() noexcept;

class ShaderBuildTimer
{
  public:
    explicit ShaderBuildTimer(ShaderBuildPhase phase) noexcept : m_phase(phase), m_started(Clock::now())
    {
    }
    ShaderBuildTimer(const ShaderBuildTimer &) = delete;
    ShaderBuildTimer &operator=(const ShaderBuildTimer &) = delete;
    ~ShaderBuildTimer()
    {
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - m_started);
        RecordShaderBuildTime(m_phase, static_cast<uint64_t>(elapsed.count()));
    }

  private:
    using Clock = std::chrono::steady_clock;
    ShaderBuildPhase m_phase;
    Clock::time_point m_started;
};

template <class Operation> decltype(auto) MeasureShaderBuild(ShaderBuildPhase phase, Operation &&operation)
{
    ShaderBuildTimer timer(phase);
    return std::forward<Operation>(operation)();
}

} // namespace infernux
