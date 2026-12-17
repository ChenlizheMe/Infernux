include_guard(GLOBAL)

function(infernux_add_builtin_shader_cooker)
    get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    add_executable(InfernuxBuiltinShaderCook "${_root}/cpp/apps/cook/BuiltinShaderCook.cpp")
    target_compile_features(InfernuxBuiltinShaderCook PRIVATE cxx_std_17)
    target_include_directories(InfernuxBuiltinShaderCook PRIVATE
        "${_root}/cpp/infernux" "${_root}/external")

    if(TARGET InfernuxShaderCompiler)
        target_link_libraries(InfernuxBuiltinShaderCook PRIVATE InfernuxShaderCompiler)
    else()
        # A cross build needs only the native compiler, not a second engine SDK.
        target_sources(InfernuxBuiltinShaderCook PRIVATE
            "${_root}/cpp/infernux/core/types/ShaderBuildStatistics.cpp"
            "${_root}/cpp/infernux/function/resources/ShaderAsset/SlangCompiler.cpp"
            "${_root}/cpp/infernux/function/resources/ShaderAsset/SlangLayout.cpp")
        target_compile_definitions(InfernuxBuiltinShaderCook PRIVATE
            INFERNUX_FOUNDATION_EXPORTS=1 INFERNUX_SHADER_COMPILER_EXPORTS=1)
        target_link_libraries(InfernuxBuiltinShaderCook PRIVATE ${INFERNUX_SLANG_TARGET})
        infernux_add_rt_slang_module(InfernuxBuiltinShaderCook)
    endif()
    if(MSVC)
        target_compile_options(InfernuxBuiltinShaderCook PRIVATE /utf-8)
    endif()
    if(WIN32)
        add_custom_command(TARGET InfernuxBuiltinShaderCook POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                $<TARGET_RUNTIME_DLLS:InfernuxBuiltinShaderCook> "$<TARGET_FILE_DIR:InfernuxBuiltinShaderCook>"
            COMMAND_EXPAND_LISTS VERBATIM)
    endif()
endfunction()

function(infernux_get_shader_cooker executable build_target)
    if(CMAKE_CROSSCOMPILING)
        set(_cooker "${INFERNUX_SLANG_HOST_COOKER}")
        set(_cooker_target infernux_slang_generators)
    else()
        if(NOT TARGET InfernuxBuiltinShaderCook)
            infernux_add_builtin_shader_cooker()
        endif()
        set(_cooker "$<TARGET_FILE:InfernuxBuiltinShaderCook>")
        set(_cooker_target InfernuxBuiltinShaderCook)
    endif()

    set(${executable} "${_cooker}" PARENT_SCOPE)
    set(${build_target} "${_cooker_target}" PARENT_SCOPE)
endfunction()

function(infernux_cook_program_archive target format group filename)
    get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    infernux_get_shader_cooker(_cooker _cooker_target)
    set(_directory "${CMAKE_CURRENT_BINARY_DIR}/generated/${group}/${format}/$<CONFIG>")
    set(_archive "${_directory}/${filename}")
    add_custom_command(OUTPUT "${_archive}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_directory}"
        COMMAND "${CMAKE_COMMAND}" -E chdir "${_directory}"
            "${_cooker}" "${group}" "${_root}" "${format}" "${filename}.tmp"
        COMMAND "${CMAKE_COMMAND}" -E copy "${_archive}.tmp" "${_archive}"
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${_archive}.tmp"
        DEPENDS ${_cooker_target} "${_cooker}" ${ARGN}
        COMMENT "Cook built-in ${group} programs to ${format}"
        VERBATIM)
    target_sources(${target} PRIVATE "${_archive}")
    target_compile_features(${target} PRIVATE c_std_11)
endfunction()

function(infernux_cook_inxphygpu_programs target format)
    get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_inxphygpu "${_root}/cpp/infernux/function/scene/physics/inxphygpu")
    file(GLOB _shader_sources CONFIGURE_DEPENDS "${_inxphygpu}/*.slang")
    infernux_get_shader_cooker(_cooker _cooker_target)
    set(_directory "${CMAKE_CURRENT_BINARY_DIR}/generated/inxphygpu/${format}/$<CONFIG>")
    set(_archive "${_directory}/InxPhyGpu.bin")
    add_custom_command(OUTPUT "${_archive}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${_directory}"
        COMMAND "${_cooker}" inxphygpu "${_root}" "${format}" "${_archive}.tmp"
        COMMAND "${CMAKE_COMMAND}" -E rename "${_archive}.tmp" "${_archive}"
        DEPENDS ${_cooker_target} "${_cooker}" ${_shader_sources} "${_inxphygpu}/InxPhyGpuProgramSources.h"
        COMMENT "Cook InxPhyGPU shader archive to ${format}"
        VERBATIM)
    add_custom_target(${target}PhysicsPrograms DEPENDS "${_archive}")
    add_dependencies(${target} ${target}PhysicsPrograms)
    set(INFERNUX_PHYSICS_PROGRAM_ARCHIVE "${_archive}" PARENT_SCOPE)
endfunction()

function(infernux_cook_ui_programs target format)
    infernux_cook_program_archive(${target} ${format} ui UIShaderArchive.c
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cpp/infernux/function/resources/ShaderAsset/SlangUIModule.h"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cpp/infernux/function/renderer/shaders/outline_mask.slang")
endfunction()

function(infernux_cook_scene_programs target format)
    set(_shaders "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cpp/infernux/function/renderer/shaders")
    infernux_cook_program_archive(${target} ${format} scene SceneShaderArchive.c
        "${_shaders}/scene_depth_resolve.slang" "${_shaders}/forward_plus_grid.slang"
        "${_shaders}/scene_mesh_visibility.slang" "${_shaders}/texture_region.slang"
        "${_shaders}/ray_texture_page.slang" "${_shaders}/fullscreen_triangle.slang"
        "${_shaders}/scene_hiz_pyramid.slang"
        "${_shaders}/../raytracing/shaders/ray_deformation.slang")
endfunction()

function(infernux_cook_particle_programs target format)
    set(_renderer "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../cpp/infernux/function/renderer")
    file(GLOB _compute_sources CONFIGURE_DEPENDS "${_renderer}/particle/shader_sources/*.h")
    infernux_cook_program_archive(${target} ${format} particle ParticleShaderArchive.c
        ${_compute_sources} "${_renderer}/particle/ParticleGpuSortModule.h"
        "${_renderer}/../resources/ShaderAsset/SlangParticleModule.h")
endfunction()
