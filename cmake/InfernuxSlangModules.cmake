include_guard(GLOBAL)

# Keep each raw string below MSVC's literal limit while preserving the shader text.
function(_infernux_embed_slang_source _source output)
    string(REPLACE "\r\n" "\n" _source "${_source}")
    string(LENGTH "${_source}" _length)
    set(_statements "            source.reserve(${_length});\n")
    set(_offset 0)
    while(_offset LESS _length)
        math(EXPR _end "${_offset} + 8192")
        if(_end GREATER _length)
            set(_end "${_length}")
        endif()
        # Move the cut back to a UTF-8 character boundary.
        while(_end LESS _length)
            string(SUBSTRING "${_source}" "${_end}" 1 _character)
            string(HEX "${_character}" _byte)
            if(NOT _byte MATCHES "^[89ab]")
                break()
            endif()
            math(EXPR _end "${_end} - 1")
        endwhile()
        math(EXPR _size "${_end} - ${_offset}")
        string(SUBSTRING "${_source}" "${_offset}" "${_size}" _chunk)
        string(APPEND _statements "            source.append(R\"inxslang(${_chunk})inxslang\");\n")
        set(_offset "${_end}")
    endwhile()
    set("${output}" "${_statements}" PARENT_SCOPE)
endfunction()

function(_infernux_embed_ray_source path output)
    file(READ "${path}" _source)
    _infernux_embed_slang_source("\n${_source}" _embedded)
    set("${output}" "${_embedded}" PARENT_SCOPE)
endfunction()

# All resident compilers use the same modules and rebuild on authored source changes.
function(infernux_add_rt_slang_module compiler_target)
    get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_shader_dir "${_root}/cpp/infernux/function/renderer/raytracing/shaders")
    set(_lighting_dir "${_root}/cpp/infernux/function/resources/ShaderAsset/lighting")
    # Authored programs can outlive an engine update. Identify the code that
    # lowers their sources once at build time, including the built-in modules.
    file(GLOB _author_inputs CONFIGURE_DEPENDS
        "${_root}/python/infernux/_compiler/shader*.py" "${_root}/python/infernux/_compiler/shading_model.py"
        "${_root}/python/infernux/_compiler/vertex.py" "${_root}/python/infernux/_compiler/slang_ast.py"
        "${_root}/python/infernux/_compiler/diagnostics.py"
        "${_root}/cpp/infernux/function/resources/ShaderAsset/Slang*.h"
        "${_root}/cpp/infernux/function/resources/ShaderAsset/Slang*.cpp"
        "${_root}/cpp/infernux/function/resources/ShaderAsset/ShaderAuthor*.cpp"
        "${_root}/cpp/infernux/function/resources/ShaderAsset/ShaderAuthor*.h"
        "${_root}/cpp/infernux/function/renderer/shader/ShaderTargetArchive.h"
        "${_shader_dir}/*.slang")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_author_inputs})
    set(_author_identity "")
    foreach(_file IN LISTS _author_inputs)
        file(READ "${_file}" _source)
        string(REPLACE "\r\n" "\n" _source "${_source}")
        string(SHA1 _digest "${_source}")
        string(APPEND _author_identity "${_digest}")
    endforeach()
    set(_traversal "${_shader_dir}/ray_traversal.slang")
    set(_bsdf "${_shader_dir}/ray_bsdf.slang")
    set(_layout "${_shader_dir}/ray_layout.slang")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_traversal}" "${_bsdf}" "${_layout}")
    _infernux_embed_ray_source("${_traversal}" _ray_traversal_source)
    _infernux_embed_ray_source("${_shader_dir}/ray_transport.slang" _ray_transport_source)
    _infernux_embed_ray_source("${_bsdf}" _ray_bsdf_source)
    # Traversal stacks are sized from the same bound enforced by the CPU builder.
    set(_bvh_header "${_root}/cpp/infernux/core/math/Bvh.h")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_bvh_header}")
    file(STRINGS "${_bvh_header}" _depth_line REGEX "kBvhMaximumDepth = [0-9]+")
    if(NOT _depth_line MATCHES "kBvhMaximumDepth = ([0-9]+)")
        message(FATAL_ERROR "Cannot read the BVH maximum depth from ${_bvh_header}")
    endif()
    set(_bvh_maximum_depth "${CMAKE_MATCH_1}")
    file(READ "${_layout}" _layout_source)
    if(NOT _layout_source MATCHES "ray_bvh_maximum_depth = ${_bvh_maximum_depth}u;")
        message(FATAL_ERROR "BVH traversal depth in ${_layout} must match ${_bvh_header}")
    endif()
    _infernux_embed_slang_source("${_layout_source}" _ray_layout_source)
    set(_output "${CMAKE_CURRENT_BINARY_DIR}/infernux-slang-modules")
    set(_header "${_output}/SlangRayModules.h")
    configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SlangRayModules.h.in" "${_header}" @ONLY)
    # These sections form one module, including the methods of InxLighting.
    # Keep assembly order and its virtual diagnostic path identical on all targets.
    set(_lighting_source "")
    foreach(_section IN ITEMS bindings transport view_context shadow_sampling light_evaluation)
        set(_section_path "${_lighting_dir}/${_section}.slang")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_section_path}")
        file(READ "${_section_path}" _section_source)
        string(APPEND _lighting_source "${_section_source}")
    endforeach()
    _infernux_embed_slang_source("${_lighting_source}" _lighting_module_source)
    set(_lighting_header "${_output}/SlangLightingModule.h")
    configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SlangLightingModule.h.in" "${_lighting_header}" @ONLY)
    # Include the assembled payload and module identity in the author cache key.
    file(READ "${_lighting_header}" _embedded_lighting)
    string(REPLACE "\r\n" "\n" _embedded_lighting "${_embedded_lighting}")
    string(SHA1 _lighting_digest "${_embedded_lighting}")
    string(SHA1 _author_contract "${_author_identity}${_lighting_digest}/bvh-depth=${_bvh_maximum_depth}")
    target_compile_definitions(${compiler_target} PRIVATE INFERNUX_SHADER_AUTHOR_CONTRACT="${_author_contract}")
    get_directory_property(_compiler_id DIRECTORY "${_root}/external/slang_for_infernux"
        DEFINITION SLANG_COMPILER_ID)
    set_property(TARGET ${compiler_target} PROPERTY INFERNUX_SHADER_AUTHOR_CONTRACT
        "${_compiler_id}/${_author_contract}")
    set_property(SOURCE "${_root}/cpp/infernux/function/resources/ShaderAsset/SlangCompiler.cpp"
        APPEND PROPERTY OBJECT_DEPENDS "${_header}" "${_lighting_header}")
    target_include_directories("${compiler_target}" PRIVATE "${_output}")
endfunction()
