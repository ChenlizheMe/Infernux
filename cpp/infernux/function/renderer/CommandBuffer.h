/**
 * @file CommandBuffer.h
 * @brief Deferred commands for the Scriptable Render Pipeline.
 *
 * Python records commands before a backend command buffer is available.
 * ScriptableRenderContext executes the list during frame recording.
 */

#pragma once

#include "InxRenderStruct.h"
#include "RendererParameterBlock.h"
#include "rhi/RhiTypes.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernux
{

class InxMaterial;
class InxMesh;
struct MeshGeometry;

struct DrawMeshCommand
{
    std::shared_ptr<const MeshGeometry> geometry;
    const std::vector<Vertex> *vertices = nullptr;
    const std::vector<uint32_t> *indices = nullptr;
    glm::mat4 worldMatrix{1.0f};
    std::shared_ptr<InxMaterial> material;
    std::shared_ptr<const RendererParameterBlock> parameterBlock;
    AABB worldBounds;
    uint64_t objectId = 0;
    std::string meshGuid;
    uint64_t meshGeneration = 0;
    MeshIndexFormat meshIndexFormat = MeshIndexFormat::Auto;
    int submeshIndex = 0;
};

/**
 * @brief Deferred explicit mesh draws.
 * RenderGraph passes own attachments and clear values.
 *
 * Usage from Python:
 * @code
 *   cmd = CommandBuffer("ForwardRenderer")
 *   cmd.draw_mesh(mesh, world_matrix, material)
 *   context.execute_command_buffer(cmd)
 * @endcode
 */
class CommandBuffer
{
  public:
    explicit CommandBuffer(const std::string &name = "");
    ~CommandBuffer() = default;

    // Movable, non-copyable
    CommandBuffer(CommandBuffer &&) noexcept = default;
    CommandBuffer &operator=(CommandBuffer &&) noexcept = default;
    CommandBuffer(const CommandBuffer &) = delete;
    CommandBuffer &operator=(const CommandBuffer &) = delete;

    /// @brief Record one explicit mesh draw and capture parameter values now.
    void DrawMesh(const std::shared_ptr<InxMesh> &mesh, const glm::mat4 &worldMatrix,
                  const std::shared_ptr<InxMaterial> &material, int submeshIndex = 0, int pass = 0,
                  const DrawParameterBlock *parameters = nullptr);

    // ====================================================================
    // Accessors
    // ====================================================================

    /// @brief Get all recorded commands (for execution by SRC).
    [[nodiscard]] const std::vector<DrawMeshCommand> &GetCommands() const noexcept
    {
        return m_commands;
    }

    /// @brief Get the command buffer's name (for debugging / profiling).
    [[nodiscard]] const std::string &GetName() const noexcept
    {
        return m_name;
    }

    /// @brief Get number of recorded commands.
    [[nodiscard]] size_t GetCommandCount() const noexcept
    {
        return m_commands.size();
    }

    /// @brief Discard all recorded commands (reuse the buffer).
    void Clear();

  private:
    std::string m_name;
    std::vector<DrawMeshCommand> m_commands;
};

} // namespace infernux
