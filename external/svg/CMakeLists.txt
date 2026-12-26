# Portable CPU rasterization, with no additional deployment DLL or GPU backend.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LUNASVG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_PLUTOVG OFF CACHE BOOL "" FORCE)
add_subdirectory("${INFERNUX_EXTERNAL_ROOT}/lunasvg_for_infernux" "${CMAKE_CURRENT_BINARY_DIR}/lunasvg" EXCLUDE_FROM_ALL)
if(EMSCRIPTEN)
    target_compile_options(lunasvg PRIVATE -fwasm-exceptions)
endif()
