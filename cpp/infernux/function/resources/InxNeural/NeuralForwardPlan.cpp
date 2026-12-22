#include "NeuralForwardPlan.h"

#include "function/renderer/rhi/RhiComputeKernel.h"
#include <cstring>
#include <stdexcept>

namespace infernux
{

NeuralForwardPlan::NeuralForwardPlan(std::shared_ptr<const rhi::ComputeWorkRecipe> recipe,
                                     std::vector<InputPort> inputPorts, std::vector<Binding> resident,
                                     std::vector<RandomUniform> uniforms)
    : m_recipe(std::move(recipe)), m_inputPorts(std::move(inputPorts)), m_resident(std::move(resident)),
      m_uniforms(std::move(uniforms))
{
    if (!m_recipe)
        throw std::invalid_argument("A native neural forward plan requires a ComputeWork recipe");
    for (const auto &uniform : m_uniforms) {
        if (uniform.slot >= m_recipe->GetSlots().size())
            throw std::invalid_argument("Neural random uniform does not name a recipe slot");
        for (const auto offset : uniform.offsets) {
            if (static_cast<uint64_t>(offset) + sizeof(int32_t) > uniform.arguments.size())
                throw std::invalid_argument("Neural random uniform is outside its argument buffer");
        }
    }
}

std::shared_ptr<rhi::ComputeWorkInstance> NeuralForwardPlan::Bind(const std::vector<Buffer> &inputs) const
{
    std::vector<Binding> bindings;
    bindings.reserve(m_inputPorts.size() + m_resident.size());
    bindings.insert(bindings.end(), m_resident.begin(), m_resident.end());
    for (const auto &[index, port] : m_inputPorts)
        bindings.emplace_back(port, inputs.at(index));
    auto instance = m_recipe->InstantiateIndexed(bindings);
    if (!instance)
        throw std::bad_alloc();
    return instance;
}

std::shared_ptr<rhi::PreparedComputeBatch> NeuralForwardPlan::Prepare(const rhi::ComputeWorkInstance &instance,
                                                                      const std::vector<RandomKey> &keys) const
{
    if (&instance.GetRecipe() != m_recipe.get() || keys.size() != m_uniforms.size())
        throw std::invalid_argument("Neural forward instance or random keys do not match the compiled recipe");
    std::vector<rhi::ComputeBufferUpdate> updates;
    updates.reserve(keys.size());
    for (size_t index = 0; index < keys.size(); ++index) {
        const auto &uniform = m_uniforms[index];
        rhi::ComputeBufferUpdate update{instance.GetBuffers()[uniform.slot], 0, uniform.arguments};
        for (size_t word = 0; word < keys[index].size(); ++word)
            std::memcpy(update.data.data() + uniform.offsets[word], &keys[index][word], sizeof(int32_t));
        updates.push_back(std::move(update));
    }
    return instance.PrepareBatch(std::move(updates));
}

std::pair<std::shared_ptr<rhi::PreparedComputeBatch>, std::shared_ptr<rhi::ComputeWorkInstance>>
NeuralForwardPlan::PrepareInvocation(const std::vector<Buffer> &inputs) const
{
    auto instance = Bind(inputs);
    auto batch = Prepare(*instance, {});
    return {std::move(batch), std::move(instance)};
}

} // namespace infernux
