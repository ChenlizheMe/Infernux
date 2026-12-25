// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "InxPhyGpuProgramSources.h"

#include <function/renderer/shader/ShaderTargetArchive.h>
#include <platform/filesystem/InxPath.h>

#include <iterator>
#include <stdexcept>

namespace infernux::physics::inxphygpu
{
namespace
{
std::vector<ShaderTargetCode> s_programs;
}

bool HasInxPhyGpuArchive(ShaderCodeTarget target)
{
    if (!s_programs.empty() && s_programs.front().target != target)
        throw std::logic_error("Cooked inxphygpu physics target does not match the compute device");
    return !s_programs.empty();
}

std::vector<ShaderTargetCode> ReadInxPhyGpuArchive(std::string_view path, ShaderCodeTarget target)
{
    std::string bytes;
    if (!ReadFileText(std::string(path), bytes))
        throw std::runtime_error("Could not open InxPhyGPU shader archive: " + std::string(path));
    shader_target_archive::Reader archive(bytes);
    constexpr auto count = std::size(InxPhyGpuProgramSources);
    if (!archive.ReadPrefix(InxPhyGpuArchiveMagic) || archive.ReadU32() != count)
        throw std::runtime_error("InxPhyGPU shader archive does not match this engine build: " + std::string(path));
    std::vector<ShaderTargetCode> programs;
    programs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto code = DecodeShaderTarget(archive.ReadStringView());
        if (code.target != target)
            throw std::runtime_error("InxPhyGPU shader archive target does not match the compute device");
        programs.push_back(std::move(code));
    }
    if (!archive.AtEnd())
        throw std::runtime_error("Trailing data in InxPhyGPU shader archive: " + std::string(path));
    return programs;
}

void PublishInxPhyGpuArchive(std::vector<ShaderTargetCode> programs)
{
    if (s_programs.empty())
        s_programs = std::move(programs);
}

const ShaderTargetCode &LoadInxPhyGpuProgram(std::string_view module, ShaderCodeTarget target, bool packedWorlds)
{
    if (s_programs.empty())
        throw std::logic_error("This runtime has no InxPhyGPU shader archive");
    for (unsigned i = 0; i < std::size(InxPhyGpuProgramSources); ++i) {
        const auto &source = InxPhyGpuProgramSources[i];
        if (source.module != module || source.packedWorlds != packedWorlds)
            continue;
        const auto &code = s_programs[i];
        if (code.target != target)
            throw std::logic_error("Cooked inxphygpu physics target does not match the compute device");
        return code;
    }
    throw std::invalid_argument("Unknown inxphygpu physics program: " + std::string(module));
}

} // namespace infernux::physics::inxphygpu
