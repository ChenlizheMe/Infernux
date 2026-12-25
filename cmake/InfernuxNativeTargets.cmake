# Native engine libraries and Python extension modules.

# NO_EXTRAS keeps pybind11 from choosing its own LTO flags. Release IPO/LTO is
# enabled explicitly below where the target's export strategy supports it, so
# compile and link settings always agree.
add_library(InfernuxFoundation SHARED ${INFERNUX_FOUNDATION_SOURCES})
add_library(InfernuxAudioRuntime SHARED ${INFERNUX_AUDIO_RUNTIME_SOURCES})
add_library(InfernuxAssetRuntime SHARED ${INFERNUX_ASSET_RUNTIME_SOURCES})
add_library(InfernuxParticleRuntime SHARED ${INFERNUX_PARTICLE_RUNTIME_SOURCES})
add_library(InfernuxModelImport SHARED ${INFERNUX_MODEL_IMPORT_SOURCES})
add_library(InfernuxShaderCompiler SHARED ${INFERNUX_SHADER_COMPILER_SOURCES})
target_link_libraries(InfernuxShaderCompiler PRIVATE ${INFERNUX_SLANG_TARGET})
infernux_add_rt_slang_module(InfernuxShaderCompiler)
add_library(InfernuxRenderCore SHARED ${INFERNUX_RENDER_CORE_SOURCES})
add_library(InfernuxRendererRuntime SHARED ${INFERNUX_RENDERER_RUNTIME_SOURCES})
add_library(InfernuxVulkanBackend SHARED ${INFERNUX_VULKAN_BACKEND_SOURCES})

set(_infernux_vulkan_loader Vulkan::Vulkan)
if(INFERNUX_VULKAN_LOADER_TARGET)
    set(_infernux_vulkan_loader ${INFERNUX_VULKAN_LOADER_TARGET})
endif()

# The composition layer is private to its final executable or extension.
add_library(InfernuxRuntime STATIC ${INFERNUX_RUNTIME_SOURCES})
include("${CMAKE_CURRENT_LIST_DIR}/InfernuxPhysicsCook.cmake")
if(ANDROID)
    infernux_cook_inxphygpu_programs(InfernuxRuntime spirv-mobile)
else()
    infernux_cook_inxphygpu_programs(InfernuxRuntime spirv)
endif()
infernux_cook_ui_programs(InfernuxRuntime spirv)
infernux_cook_scene_programs(InfernuxRuntime spirv)
infernux_cook_particle_programs(InfernuxRuntime spirv)
set_target_properties(InfernuxRuntime PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

if(INFERNUX_USE_TARGET_PYTHON)
    add_library(_Infernux MODULE ${BINDING_SOURCES})
    add_library(_InfernuxBootstrap MODULE ${INFERNUX_BOOTSTRAP_BINDING_SOURCE})
    foreach(_infernux_python_module _Infernux _InfernuxBootstrap)
        set_target_properties(${_infernux_python_module} PROPERTIES PREFIX "")
        target_link_libraries(${_infernux_python_module} PRIVATE
            pybind11::headers
            InfernuxTargetPython
        )
    endforeach()
else()
    pybind11_add_module(_Infernux MODULE NO_EXTRAS ${BINDING_SOURCES})
    pybind11_add_module(_InfernuxBootstrap MODULE NO_EXTRAS ${INFERNUX_BOOTSTRAP_BINDING_SOURCE})
endif()

set(INFERNUX_RUNTIME_DLL_TARGETS
    InfernuxFoundation
    InfernuxAudioRuntime
    InfernuxAssetRuntime
    InfernuxParticleRuntime
    InfernuxModelImport
    InfernuxShaderCompiler
    InfernuxRenderCore
    InfernuxRendererRuntime
    InfernuxVulkanBackend
)

set(INFERNUX_NATIVE_TARGETS
    InfernuxFoundation
    InfernuxAudioRuntime
    InfernuxAssetRuntime
    InfernuxParticleRuntime
    InfernuxModelImport
    InfernuxShaderCompiler
    InfernuxRenderCore
    InfernuxRendererRuntime
    InfernuxVulkanBackend
    InfernuxRuntime
    _Infernux
    _InfernuxBootstrap
)
foreach(_infernux_target ${INFERNUX_NATIVE_TARGETS})
    target_include_directories(${_infernux_target} PRIVATE
        ${INFERNUX_INCLUDE_DIRS}
        ${CMAKE_SOURCE_DIR}/cpp
        ${CMAKE_SOURCE_DIR}/external
        ${CMAKE_SOURCE_DIR}/cpp/infernux
    )
endforeach()
if(INFERNUX_VULKAN_LOADER_TARGET)
    foreach(_infernux_target IN ITEMS InfernuxVulkanBackend InfernuxRuntime _Infernux)
        target_compile_definitions(${_infernux_target} PRIVATE
            VK_NO_PROTOTYPES=1
            INFERNUX_USE_VOLK=1
        )
        if(MSVC)
            target_compile_options(${_infernux_target} PRIVATE /FIvolk.h)
        else()
            target_compile_options(${_infernux_target} PRIVATE
                "$<$<COMPILE_LANGUAGE:C,CXX>:-include>"
                "$<$<COMPILE_LANGUAGE:C,CXX>:volk.h>"
            )
        endif()
    endforeach()
endif()

target_link_libraries(InfernuxFoundation PRIVATE infernux_utf8proc ${CMAKE_DL_LIBS})
target_compile_definitions(InfernuxFoundation
    PRIVATE INFERNUX_FOUNDATION_EXPORTS=1
    INTERFACE "$<$<PLATFORM_ID:Windows>:INFERNUX_FOUNDATION_IMPORTS=1>"
)

target_link_libraries(InfernuxAudioRuntime PUBLIC InfernuxFoundation SDL3::SDL3)
target_link_libraries(InfernuxAudioRuntime PRIVATE dr_libs stb_vorbis)
target_compile_definitions(InfernuxAudioRuntime PRIVATE INFERNUX_AUDIO_RUNTIME_EXPORTS=1)
target_link_libraries(InfernuxAssetRuntime PUBLIC InfernuxFoundation)
target_compile_definitions(InfernuxAssetRuntime PRIVATE INFERNUX_ASSET_RUNTIME_EXPORTS=1)
target_link_libraries(InfernuxParticleRuntime PUBLIC InfernuxRenderCore)
target_compile_definitions(InfernuxParticleRuntime PRIVATE INFERNUX_PARTICLE_RUNTIME_EXPORTS=1)
target_link_libraries(InfernuxModelImport PRIVATE InfernuxFoundation assimp::assimp)
if(WIN32)
    add_custom_command(TARGET InfernuxModelImport POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:assimp>"
            "$<TARGET_FILE_DIR:InfernuxModelImport>"
        VERBATIM
    )
endif()
target_link_libraries(InfernuxShaderCompiler PUBLIC InfernuxFoundation)
target_compile_definitions(InfernuxShaderCompiler PRIVATE INFERNUX_SHADER_COMPILER_EXPORTS=1)
target_link_libraries(InfernuxRenderCore PUBLIC InfernuxFoundation)
target_compile_definitions(InfernuxRenderCore PRIVATE INFERNUX_RENDER_CORE_EXPORTS=1)
target_link_libraries(InfernuxRendererRuntime PUBLIC InfernuxFoundation)
target_compile_definitions(InfernuxRendererRuntime PRIVATE INFERNUX_RENDERER_RUNTIME_EXPORTS=1)
set_target_properties(
    InfernuxFoundation InfernuxAssetRuntime
    InfernuxAudioRuntime InfernuxParticleRuntime InfernuxModelImport InfernuxShaderCompiler
    InfernuxRenderCore InfernuxRendererRuntime InfernuxVulkanBackend
    PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
set_target_properties(InfernuxAudioRuntime PROPERTIES C_VISIBILITY_PRESET hidden)
if(UNIX AND NOT APPLE)
    # Keep linked archives local to the module or library that owns them.
    foreach(_infernux_target IN ITEMS InfernuxFoundation InfernuxModelImport InfernuxShaderCompiler _Infernux)
        target_link_options(${_infernux_target} PRIVATE "LINKER:--exclude-libs,ALL")
    endforeach()
endif()
target_link_libraries(InfernuxVulkanBackend PUBLIC InfernuxRenderCore)
target_compile_definitions(InfernuxVulkanBackend PRIVATE INFERNUX_VULKAN_BACKEND_EXPORTS=1)
target_link_libraries(InfernuxRuntime PUBLIC
    InfernuxFoundation
    InfernuxAudioRuntime
    InfernuxAssetRuntime
    InfernuxParticleRuntime
    InfernuxShaderCompiler
    InfernuxRenderCore
    InfernuxRendererRuntime
    InfernuxVulkanBackend
)
target_include_directories(InfernuxRuntime SYSTEM PUBLIC
    $<TARGET_PROPERTY:assimp::assimp,INTERFACE_INCLUDE_DIRECTORIES>
)
target_link_libraries(InfernuxRuntime PRIVATE lunasvg::lunasvg mikktspace stb ${CMAKE_DL_LIBS})
if(INFERNUX_USE_TARGET_PYTHON)
    target_link_libraries(InfernuxRuntime PRIVATE pybind11::headers InfernuxTargetPython)
else()
    # InfernuxRuntime is ultimately loaded through the _Infernux extension.
    # Python3::Module links the import library where a platform requires it
    # (Windows), but deliberately leaves Python symbols for the interpreter on
    # ELF platforms. pybind11::embed would add a DT_NEEDED libpython entry to
    # the wheel and make an otherwise valid venv depend on its creator prefix.
    target_link_libraries(InfernuxRuntime PRIVATE pybind11::headers Python3::Module)
endif()
target_link_libraries(_Infernux PRIVATE InfernuxRuntime)
add_dependencies(_Infernux InfernuxModelImport)
target_link_libraries(_InfernuxBootstrap PRIVATE InfernuxFoundation)
if(WIN32)
    target_link_libraries(_InfernuxBootstrap PRIVATE user32 Vulkan::Headers)
endif()

if(MSVC)
    # Public runtime headers need conforming C++ member lookup. Propagate the
    # mode to Python bindings and native tests that consume those headers.
    target_compile_options(InfernuxRuntime PUBLIC
        "$<$<COMPILE_LANGUAGE:CXX>:/permissive->"
    )
    # MSBuild already compiles independent projects concurrently. Bound /MP and
    # serialize writes to the shared compiler PDB.
    foreach(_infernux_target ${INFERNUX_NATIVE_TARGETS})
        target_compile_options(${_infernux_target} PRIVATE
            /utf-8
            /MP
            /FS
            /bigobj
            /W4
            "$<$<CONFIG:RelWithDebInfo>:/UNDEBUG>"
            # Release keeps full optimization; symbols only enable profiling.
            "$<$<CONFIG:Release>:/Zi>"
        )
        get_target_property(_infernux_target_type ${_infernux_target} TYPE)
        if(NOT _infernux_target_type STREQUAL "STATIC_LIBRARY")
            target_link_options(${_infernux_target} PRIVATE
                "$<$<CONFIG:Release>:/DEBUG:FULL;/OPT:REF;/OPT:ICF>")
        endif()
    endforeach()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    foreach(_infernux_target ${INFERNUX_NATIVE_TARGETS})
        target_compile_options(${_infernux_target} PRIVATE
            -Wall -Wextra
            "$<$<CONFIG:RelWithDebInfo>:-UNDEBUG>"
        )
    endforeach()
endif()

if(INFERNUX_RELEASE_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _infernux_ipo_supported OUTPUT _infernux_ipo_error)
    if(_infernux_ipo_supported)
        set_property(TARGET _Infernux PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        set_property(TARGET _InfernuxBootstrap PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        set_property(TARGET InfernuxRuntime PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            # Incremental LTCG reused an inlined pre-change class layout after
            # all source objects had been rebuilt. Use full LTO for final modules.
            foreach(_infernux_module _Infernux _InfernuxBootstrap)
                target_link_options(${_infernux_module} PRIVATE "$<$<CONFIG:Release>:/LTCG>")
            endforeach()
        endif()
        if(WIN32)
            # Auto-exported subsystem DLLs cannot consume MSVC /GL objects.
            foreach(_infernux_dll ${INFERNUX_RUNTIME_DLL_TARGETS})
                set_property(TARGET ${_infernux_dll} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
            endforeach()
        else()
            foreach(_infernux_dll ${INFERNUX_RUNTIME_DLL_TARGETS})
                set_property(TARGET ${_infernux_dll} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
            endforeach()
        endif()
    else()
        message(FATAL_ERROR "Release IPO/LTO is required but unsupported: ${_infernux_ipo_error}")
    endif()
endif()

foreach(_infernux_target ${INFERNUX_NATIVE_TARGETS})
    # ProfileConfig.h is included by public renderer headers whose class
    # layouts contain profiling state in RelWithDebInfo.  Consumers must see
    # the same configuration-specific value as the library or objects such as
    # SceneRenderExtractor are allocated with the wrong size.
    target_compile_definitions(${_infernux_target} PUBLIC
        $<$<CONFIG:RelWithDebInfo>:INFERNUX_FRAME_PROFILE=1>
    )
    target_compile_definitions(${_infernux_target} PRIVATE
        GLM_FORCE_DEPTH_ZERO_TO_ONE
        GLM_FORCE_LEFT_HANDED
        INFERNUX_FILE_LOGGING=1
        $<$<CONFIG:Release>:INFERNUX_DEFERRED_FILE_LOGGING=1>
        $<$<CONFIG:MinSizeRel>:INFERNUX_DEFERRED_FILE_LOGGING=1>
        $<$<OR:$<CONFIG:Release>,$<CONFIG:MinSizeRel>>:INFERNUX_COMPILE_OUT_DEBUG_LOGS=1>
        ${_infernux_vulkan_validation_definition}
    )
endforeach()

if(INFERNUX_FRAME_PROFILE_TERMINAL)
    target_compile_definitions(InfernuxRuntime PRIVATE INFERNUX_FRAME_PROFILE_TERMINAL=1)
endif()

target_link_libraries(InfernuxRuntime PUBLIC
    SDL3::SDL3
    glm::glm
    imgui
    dr_libs
    ${_infernux_vulkan_loader}
    Jolt
    GPUOpen::VulkanMemoryAllocator
)
target_link_libraries(InfernuxRuntime PRIVATE ZLIB::ZLIBSTATIC)
target_link_libraries(InfernuxFoundation PUBLIC glm::glm)
target_link_libraries(InfernuxRenderCore PUBLIC glm::glm)
target_link_libraries(InfernuxRendererRuntime PUBLIC glm::glm)
target_link_libraries(InfernuxParticleRuntime PUBLIC glm::glm)
target_link_libraries(InfernuxVulkanBackend PUBLIC
    SDL3::SDL3
    glm::glm
    ${_infernux_vulkan_loader}
    GPUOpen::VulkanMemoryAllocator
)

if(NOT INFERNUX_ZSTD_TARGET)
    message(FATAL_ERROR
        "InfernuxFoundation requires the native InxPack Zstandard target; "
        "initialize external/zstd_for_infernux with git submodule update --init --recursive")
endif()
target_link_libraries(InfernuxFoundation PRIVATE ${INFERNUX_ZSTD_TARGET})
