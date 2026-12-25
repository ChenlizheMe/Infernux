// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <function/renderer/shader/ShaderProgramCode.h>

#include <string_view>
#include <vector>

namespace infernux::physics::inxphygpu
{

struct InxPhyGpuProgramSource
{
    std::string_view module;
    bool packedWorlds = false;
};

inline constexpr std::string_view InxPhyGpuArchiveMagic = "INXPHYG1";
inline constexpr char InxPhyGpuArchiveFilename[] = "InxPhyGpu.bin";

inline constexpr InxPhyGpuProgramSource InxPhyGpuProgramSources[] = {
    {"acceleration"},
    {"bias"},
    {"body_controls"},
    {"broadphase"},
    {"contact_avbd_dual"},
    {"contact_avbd_graph"},
    {"contact_avbd_primal"},
    {"contact_avbd_reduced_graph"},
    {"contact_avbd_reduced_mass"},
    {"contact_avbd_reduced_primal"},
    {"contact_avbd_status"},
    {"constraint_transpose"},
    {"contact_constraints"},
    {"contact_force_adjoint"},
    {"constraint_adjoint"},
    {"constraint_kkt"},
    {"contact_reports"},
    {"convex_contacts"},
    {"euler"},
    {"fixed_substeps"},
    {"heightfield_contacts"},
    {"inertia"},
    {"joint_constraints"},
    {"mass_solve"},
    {"mesh_speculative_motion"},
    {"pair_query"},
    {"particle_collision"},
    {"passive"},
    {"position"},
    {"primitive_contacts"},
    {"ray_bvh_refit"},
    {"ray_queries"},
    {"render_poses"},
    {"scene_ccd"},
    {"scene_joint_reactions"},
    {"scene_step_adjoint"},
    {"shape_cast"},
    {"sleep"},
    {"spatial_constraints"},
    {"state_snapshot"},
    {"triangle_mesh_contacts"},
    {"wrench"},
    {"contact_constraints", true},
    {"mass_solve", true},
    {"acceleration", true},
    {"bias", true},
    {"body_controls", true},
    {"broadphase", true},
    {"euler", true},
    {"fixed_substeps", true},
    {"inertia", true},
    {"mesh_speculative_motion", true},
    {"position", true},
    {"sleep", true},
    {"spatial_constraints", true},
    {"scene_joint_reactions", true},
    {"wrench", true},
};

// Only the detached decode runs on an asset worker. The physics owner
// publishes the complete archive before admitting any of its kernels.
[[nodiscard]] std::vector<ShaderTargetCode> ReadInxPhyGpuArchive(std::string_view path, ShaderCodeTarget target);
[[nodiscard]] bool HasInxPhyGpuArchive(ShaderCodeTarget target);
void PublishInxPhyGpuArchive(std::vector<ShaderTargetCode> programs);
[[nodiscard]] const ShaderTargetCode &LoadInxPhyGpuProgram(std::string_view module, ShaderCodeTarget target,
                                                           bool packedWorlds = false);

} // namespace infernux::physics::inxphygpu
