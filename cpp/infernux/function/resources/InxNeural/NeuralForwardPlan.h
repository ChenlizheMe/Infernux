#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace infernux::rhi
{
class ComputeBuffer;
class ComputeWorkInstance;
class ComputeWorkRecipe;
class PreparedComputeBatch;
} // namespace infernux::rhi

namespace infernux
{

/// Owns the resident bindings and invocation ABI of a compiled neural graph.
/// ComputeWork owns allocation, writer versions and dispatch order. The caller
/// submits the prepared batch through its normal ordered compute stream.
class NeuralForwardPlan final
{
  public:
    using Buffer = std::shared_ptr<rhi::ComputeBuffer>;
    using Binding = std::pair<uint32_t, Buffer>;
    using InputPort = std::pair<uint32_t, uint32_t>; // model input index, recipe port
    using RandomKey = std::array<int32_t, 4>;

    struct RandomUniform
    {
        uint32_t slot;
        std::vector<uint8_t> arguments;
        std::array<uint32_t, 4> offsets;
    };

    NeuralForwardPlan(std::shared_ptr<const rhi::ComputeWorkRecipe> recipe, std::vector<InputPort> inputPorts,
                      std::vector<Binding> resident, std::vector<RandomUniform> uniforms);

    [[nodiscard]] std::shared_ptr<rhi::ComputeWorkInstance> Bind(const std::vector<Buffer> &inputs) const;
    [[nodiscard]] std::shared_ptr<rhi::PreparedComputeBatch> Prepare(const rhi::ComputeWorkInstance &instance,
                                                                     const std::vector<RandomKey> &keys) const;
    [[nodiscard]] std::pair<std::shared_ptr<rhi::PreparedComputeBatch>, std::shared_ptr<rhi::ComputeWorkInstance>>
    PrepareInvocation(const std::vector<Buffer> &inputs) const;
    [[nodiscard]] const rhi::ComputeWorkRecipe &Recipe() const noexcept
    {
        return *m_recipe;
    }

  private:
    std::shared_ptr<const rhi::ComputeWorkRecipe> m_recipe;
    std::vector<InputPort> m_inputPorts;
    std::vector<Binding> m_resident;
    std::vector<RandomUniform> m_uniforms;
};

} // namespace infernux
