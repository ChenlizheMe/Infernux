# ------------------------------------------------------------------------------
# Native regression tests
# ------------------------------------------------------------------------------
if(INFERNUX_BUILD_TESTS)
    enable_testing()
    if(Python3_EXECUTABLE)
        add_test(NAME infernux.rhi_boundary
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/check_rhi_boundary.py")
        set_tests_properties(infernux.rhi_boundary PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    endif()
    find_package(Threads REQUIRED)
    get_property(_infernux_targets_before_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)

    # Native test executables are standalone CPython hosts whenever they pull
    # the full InfernuxRuntime graph.  Keep this linkage out of the extension
    # module itself so Linux wheels do not gain a creator-prefix libpython
    # dependency, while every executable gets the symbols LTO may expose.
    function(infernux_add_native_test target)
        add_executable(${target} ${ARGN})
        target_include_directories(${target} PRIVATE
            ${CMAKE_SOURCE_DIR}/cpp/infernux ${CMAKE_SOURCE_DIR}/external)
    endfunction()

    infernux_add_native_test(infernux_slang_compiler_tests tests/native/SlangCompilerTests.cpp)
    target_link_libraries(infernux_slang_compiler_tests PRIVATE InfernuxShaderCompiler)
    add_test(NAME infernux.slang_compiler COMMAND infernux_slang_compiler_tests)
    set_tests_properties(infernux.slang_compiler PROPERTIES TIMEOUT 60)
    infernux_add_native_test(infernux_slang_graphics_tests tests/native/SlangGraphicsTests.cpp)
    target_link_libraries(infernux_slang_graphics_tests PRIVATE InfernuxShaderCompiler InfernuxVulkanBackend SDL3::SDL3)
    add_test(NAME infernux.slang_graphics COMMAND infernux_slang_graphics_tests)
    set_tests_properties(infernux.slang_graphics PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")
    if(WIN32)
        set_tests_properties(infernux.slang_compiler infernux.slang_graphics PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${INFERNUX_SLANG_TARGET}>")
    endif()

    add_library(infernux_runtime_test_support INTERFACE)
    target_link_libraries(infernux_runtime_test_support INTERFACE
        InfernuxRuntime
        pybind11::embed
    )

    infernux_add_native_test(infernux_scene_material_pass_vulkan_tests tests/native/SceneMaterialPassVulkanTests.cpp)
    target_link_libraries(infernux_scene_material_pass_vulkan_tests PRIVATE infernux_runtime_test_support InfernuxShaderCompiler)
    add_test(NAME infernux.scene_material_pass_vulkan COMMAND infernux_scene_material_pass_vulkan_tests)
    set_tests_properties(infernux.scene_material_pass_vulkan PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")

    infernux_add_native_test(infernux_rhi_render_host_tests tests/native/RhiRenderHostTests.cpp)
    target_link_libraries(infernux_rhi_render_host_tests PRIVATE infernux_runtime_test_support InfernuxShaderCompiler SDL3::SDL3)
    add_test(NAME infernux.rhi_render_host COMMAND infernux_rhi_render_host_tests)
    set_tests_properties(infernux.rhi_render_host PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")

    infernux_add_native_test(infernux_render_graph_schedule_tests tests/native/RenderGraphScheduleTests.cpp)
    target_link_libraries(infernux_render_graph_schedule_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.render_graph_schedule COMMAND infernux_render_graph_schedule_tests)

    infernux_add_native_test(infernux_ray_geometry_tests
        tests/native/RayGeometryTests.cpp
        cpp/infernux/function/renderer/raytracing/RayGeometry.cpp
        cpp/infernux/function/renderer/raytracing/RayWideBvh.cpp)
    target_link_libraries(infernux_ray_geometry_tests PRIVATE InfernuxFoundation glm::glm)
    add_test(NAME infernux.ray_geometry COMMAND infernux_ray_geometry_tests)

    infernux_add_native_test(infernux_scene_document_read_cache_tests
        tests/native/SceneDocumentReadCacheTests.cpp
        cpp/infernux/function/scene/SceneDocumentReadCache.cpp)
    target_link_libraries(infernux_scene_document_read_cache_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.scene_document_read_cache COMMAND infernux_scene_document_read_cache_tests)

    infernux_add_native_test(infernux_path_tests
        tests/native/PathTests.cpp
    )
    add_test(NAME infernux.path COMMAND infernux_path_tests)

    infernux_add_native_test(infernux_text_segments_tests tests/native/TextSegmentsTests.cpp)
    target_link_libraries(infernux_text_segments_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.text_segments COMMAND infernux_text_segments_tests)

    infernux_add_native_test(infernux_frame_work_owner_tests tests/native/FrameWorkOwnerTests.cpp)
    target_link_libraries(infernux_frame_work_owner_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.frame_work_owner COMMAND infernux_frame_work_owner_tests)

    infernux_add_native_test(infernux_contact_readback_prefix_tests tests/native/InxPhyGpuContactReadbackTests.cpp)
    add_test(NAME infernux.contact_readback_prefix COMMAND infernux_contact_readback_prefix_tests)

    infernux_add_native_test(infernux_world_ui_occlusion_plan_tests
        tests/native/WorldUIOcclusionPlanTests.cpp
    )
    add_test(NAME infernux.world_ui_occlusion_plan COMMAND infernux_world_ui_occlusion_plan_tests)

    infernux_add_native_test(infernux_gizmo_draw_buffer_tests
        tests/native/GizmosDrawCallBufferTests.cpp
    )
    target_link_libraries(infernux_gizmo_draw_buffer_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.gizmo_draw_buffer COMMAND infernux_gizmo_draw_buffer_tests)

    infernux_add_native_test(infernux_scene_icon_picking_tests
        tests/native/SceneIconPickingTests.cpp
    )
    target_link_libraries(infernux_scene_icon_picking_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.scene_icon_picking COMMAND infernux_scene_icon_picking_tests)

    infernux_add_native_test(infernux_material_texture_readiness_vulkan_tests
        tests/native/MaterialTextureReadinessVulkanTests.cpp)
    target_link_libraries(infernux_material_texture_readiness_vulkan_tests
        PRIVATE infernux_runtime_test_support InfernuxShaderCompiler)
    add_test(NAME infernux.material_texture_readiness_vulkan
        COMMAND infernux_material_texture_readiness_vulkan_tests)
    set_tests_properties(infernux.material_texture_readiness_vulkan PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 FAIL_REGULAR_EXPRESSION "Validation Error:")

    infernux_add_native_test(infernux_material_publication_vulkan_tests
        tests/native/MaterialPublicationVulkanTests.cpp)
    target_link_libraries(infernux_material_publication_vulkan_tests PRIVATE infernux_runtime_test_support InfernuxShaderCompiler)
    foreach(_frames RANGE 1 4)
        foreach(_mode IN ITEMS recorded queued)
            add_test(NAME infernux.material_publication_${_frames}_${_mode}
                COMMAND infernux_material_publication_vulkan_tests
                    "${_frames}" "${_mode}")
            set_tests_properties(infernux.material_publication_${_frames}_${_mode} PROPERTIES
                LABELS "requires_vulkan_device" TIMEOUT 60 FAIL_REGULAR_EXPRESSION "Validation Error:")
        endforeach()
    endforeach()

    infernux_add_native_test(infernux_web_index_packing_tests
        tests/native/WebIndexPackingTests.cpp
        cpp/infernux/function/renderer/MeshIndexPacking.cpp
    )
    target_include_directories(infernux_web_index_packing_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external
        ${CMAKE_SOURCE_DIR}/external/glm
    )
    add_test(NAME infernux.web_index_packing COMMAND infernux_web_index_packing_tests)

    infernux_add_native_test(infernux_web_scene_world_contract_tests
        tests/native/WebSceneWorldContractTests.cpp
    )
    target_include_directories(infernux_web_scene_world_contract_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external
        ${CMAKE_SOURCE_DIR}/external/glm
    )
    target_link_libraries(infernux_web_scene_world_contract_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.web_scene_world_contract COMMAND infernux_web_scene_world_contract_tests)

    infernux_add_native_test(infernux_audio_mixer_tests
        tests/native/AudioMixerTests.cpp
    )
    target_link_libraries(infernux_audio_mixer_tests PRIVATE Threads::Threads)
    add_test(NAME infernux.audio_mixer COMMAND infernux_audio_mixer_tests)

    infernux_add_native_test(infernux_audio_clip_tests
        tests/native/AudioClipTests.cpp
    )
    target_link_libraries(infernux_audio_clip_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.audio_clip COMMAND infernux_audio_clip_tests)

    infernux_add_native_test(infernux_audio_playback_tests tests/native/AudioPlaybackTests.cpp)
    target_link_libraries(infernux_audio_playback_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.audio_playback COMMAND infernux_audio_playback_tests)
    set_tests_properties(infernux.audio_playback PROPERTIES
        TIMEOUT 20
        ENVIRONMENT "SDL_AUDIODRIVER=dummy")

    infernux_add_native_test(infernux_inxpack_tests
        tests/native/InxPackTests.cpp
    )
    target_link_libraries(infernux_inxpack_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.inxpack COMMAND infernux_inxpack_tests)

    infernux_add_native_test(infernux_player_host_tests
        tests/native/PlayerHostTests.cpp
        cpp/apps/player/PlayerHost.cpp
        cpp/apps/player/PlayerHost.h
    )
    target_include_directories(infernux_player_host_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external
        ${Python3_INCLUDE_DIRS}
    )
    target_link_libraries(infernux_player_host_tests PRIVATE ${CMAKE_DL_LIBS})
    if(WIN32)
        target_link_libraries(infernux_player_host_tests PRIVATE shell32)
        set_target_properties(infernux_player_host_tests PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
        )
    endif()
    if(MSVC)
        target_compile_options(infernux_player_host_tests PRIVATE /utf-8)
        target_link_options(infernux_player_host_tests PRIVATE
            "/NODEFAULTLIB:python${Python3_VERSION_MAJOR}${Python3_VERSION_MINOR}.lib"
        )
    endif()
    add_test(NAME infernux.player_host COMMAND infernux_player_host_tests)

    infernux_add_native_test(infernux_editor_search_model_tests
        tests/native/EditorSearchModelTests.cpp
    )
    add_test(NAME infernux.editor_search_model COMMAND infernux_editor_search_model_tests)

    infernux_add_native_test(infernux_editor_collection_model_tests
        tests/native/EditorCollectionModelTests.cpp
    )
    add_test(NAME infernux.editor_collection_model COMMAND infernux_editor_collection_model_tests)

    infernux_add_native_test(infernux_editor_theme_registry_tests
        tests/native/EditorThemeRegistryTests.cpp
        cpp/infernux/function/editor/EditorThemeRegistry.cpp
    )
    target_include_directories(infernux_editor_theme_registry_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux
    )
    target_link_libraries(infernux_editor_theme_registry_tests PRIVATE imgui)
    add_test(NAME infernux.editor_theme_registry COMMAND infernux_editor_theme_registry_tests)

    infernux_add_native_test(infernux_text_layout_tests
        tests/native/InxTextLayoutTests.cpp
        cpp/infernux/function/renderer/gui/InxTextLayout.cpp
    )
    target_include_directories(infernux_text_layout_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux
    )
    target_link_libraries(infernux_text_layout_tests PRIVATE imgui InfernuxFoundation)
    add_test(NAME infernux.text_layout COMMAND infernux_text_layout_tests)

    infernux_add_native_test(infernux_selectable_row_tests tests/native/SelectableRowTests.cpp)
    target_include_directories(infernux_selectable_row_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux)
    target_link_libraries(infernux_selectable_row_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.selectable_row COMMAND infernux_selectable_row_tests)

    infernux_add_native_test(infernux_inspector_selection_lifetime_tests tests/native/InspectorSelectionLifetimeTests.cpp)
    target_include_directories(infernux_inspector_selection_lifetime_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux)
    target_link_libraries(infernux_inspector_selection_lifetime_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.inspector_selection_lifetime COMMAND infernux_inspector_selection_lifetime_tests)

    infernux_add_native_test(infernux_editor_window_bounds_tests tests/native/EditorWindowBoundsTests.cpp)
    target_include_directories(infernux_editor_window_bounds_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux
    )
    target_link_libraries(infernux_editor_window_bounds_tests PRIVATE imgui)
    add_test(NAME infernux.editor_window_bounds COMMAND infernux_editor_window_bounds_tests)

    infernux_add_native_test(infernux_editor_shortcut_input_tests tests/native/EditorShortcutInputTests.cpp)
    target_link_libraries(infernux_editor_shortcut_input_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.editor_shortcut_input COMMAND infernux_editor_shortcut_input_tests)

    infernux_add_native_test(infernux_hierarchy_projection_tests tests/native/HierarchyProjectionTests.cpp)
    target_link_libraries(infernux_hierarchy_projection_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.hierarchy_projection COMMAND infernux_hierarchy_projection_tests)

    infernux_add_native_test(infernux_editor_text_input_tests tests/native/EditorTextInputTests.cpp)
    target_link_libraries(infernux_editor_text_input_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.editor_text_input COMMAND infernux_editor_text_input_tests)

    infernux_add_native_test(infernux_material_preview_latitude_tests tests/native/MaterialPreviewLatitudeTests.cpp)
    target_link_libraries(infernux_material_preview_latitude_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.material_preview_latitude COMMAND infernux_material_preview_latitude_tests)

    infernux_add_native_test(infernux_editor_drag_drop_tests tests/native/EditorDragDropTests.cpp)
    target_link_libraries(infernux_editor_drag_drop_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.editor_drag_drop COMMAND infernux_editor_drag_drop_tests)

    infernux_add_native_test(infernux_editor_tools_tests
        tests/native/EditorToolsTests.cpp
    )
    target_link_libraries(infernux_editor_tools_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.editor_tools COMMAND infernux_editor_tools_tests)

    infernux_add_native_test(infernux_job_system_tests tests/native/JobSystemTests.cpp)
    target_link_libraries(infernux_job_system_tests PRIVATE InfernuxFoundation Threads::Threads)
    add_test(NAME infernux.job_system COMMAND infernux_job_system_tests)
    set_tests_properties(infernux.job_system PROPERTIES TIMEOUT 30)

    infernux_add_native_test(infernux_jolt_job_system_adapter_tests
        tests/native/InfernuxJoltJobSystemAdapterTests.cpp
        cpp/infernux/function/scene/physics/InfernuxJoltJobSystemAdapter.cpp
    )
    target_link_libraries(infernux_jolt_job_system_adapter_tests PRIVATE InfernuxFoundation Jolt Threads::Threads)
    add_test(NAME infernux.jolt_job_system_adapter COMMAND infernux_jolt_job_system_adapter_tests)
    set_tests_properties(infernux.jolt_job_system_adapter PROPERTIES TIMEOUT 30)

    infernux_add_native_test(infernux_gpu_retirement_queue_tests
        tests/native/GpuRetirementQueueTests.cpp
    )
    target_link_libraries(infernux_gpu_retirement_queue_tests PRIVATE InfernuxRenderCore)
    add_test(NAME infernux.gpu_retirement_queue COMMAND infernux_gpu_retirement_queue_tests)

    infernux_add_native_test(infernux_editor_gui_frame_scheduler_tests
        tests/native/EditorGuiFrameSchedulerTests.cpp
    )
    add_test(NAME infernux.editor_gui_frame_scheduler COMMAND infernux_editor_gui_frame_scheduler_tests)

    infernux_add_native_test(infernux_gui_tree_stack_tests tests/native/GuiTreeStackTests.cpp)
    target_include_directories(infernux_gui_tree_stack_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux)
    target_link_libraries(infernux_gui_tree_stack_tests PRIVATE imgui)
    add_test(NAME infernux.gui_tree_stack COMMAND infernux_gui_tree_stack_tests)

    infernux_add_native_test(infernux_log_release_policy_tests tests/native/InxLogReleasePolicyTests.cpp)
    target_link_libraries(infernux_log_release_policy_tests PRIVATE InfernuxFoundation)
    target_compile_definitions(infernux_log_release_policy_tests PRIVATE
        INFERNUX_COMPILE_OUT_DEBUG_LOGS=1
    )
    add_test(NAME infernux.log_release_policy COMMAND infernux_log_release_policy_tests)

    infernux_add_native_test(infernux_input_manager_tests
        tests/native/InputManagerTests.cpp
        cpp/infernux/platform/input/InputManager.cpp
    )
    target_link_libraries(infernux_input_manager_tests PRIVATE InfernuxFoundation SDL3::SDL3)
    add_test(NAME infernux.input_manager COMMAND infernux_input_manager_tests)

    infernux_add_native_test(infernux_web_keyboard_tests
        tests/native/WebKeyboardTests.cpp
        cpp/infernux/platform/input/InputManager.cpp
    )
    target_include_directories(infernux_web_keyboard_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/plugins/infernux_web/native
    )
    target_link_libraries(infernux_web_keyboard_tests PRIVATE InfernuxFoundation SDL3::SDL3)
    add_test(NAME infernux.web_keyboard COMMAND infernux_web_keyboard_tests)

    infernux_add_native_test(infernux_window_sizing_policy_tests
        tests/native/WindowSizingPolicyTests.cpp
    )
    target_link_libraries(infernux_window_sizing_policy_tests PRIVATE InfernuxFoundation SDL3::SDL3 Vulkan::Vulkan)
    add_test(NAME infernux.window_sizing_policy COMMAND infernux_window_sizing_policy_tests)

    infernux_add_native_test(infernux_android_presentation_lifecycle_tests
        tests/native/AndroidPresentationLifecycleTests.cpp
    )
    target_link_libraries(infernux_android_presentation_lifecycle_tests PRIVATE
        InfernuxFoundation
        Threads::Threads
    )
    add_test(NAME infernux.android_presentation_lifecycle
        COMMAND infernux_android_presentation_lifecycle_tests)

    infernux_add_native_test(infernux_editor_display_scale_tests tests/native/EditorDisplayScaleTests.cpp)
    target_include_directories(infernux_editor_display_scale_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/imgui_for_infernux
    )
    target_link_libraries(infernux_editor_display_scale_tests PRIVATE imgui)
    add_test(NAME infernux.editor_display_scale COMMAND infernux_editor_display_scale_tests)

    if(WIN32)
        infernux_add_native_test(infernux_windows_dpi_policy_tests
            tests/native/WindowsDpiPolicyTests.cpp
            cpp/infernux/platform/window/WindowsDpiPolicy.cpp
        )
            target_link_libraries(infernux_windows_dpi_policy_tests PRIVATE SDL3::SDL3)
        if(MSVC)
            target_compile_options(infernux_windows_dpi_policy_tests PRIVATE /utf-8)
        endif()
        add_test(NAME infernux.windows_dpi_policy COMMAND infernux_windows_dpi_policy_tests)
    endif()

    infernux_add_native_test(infernux_atomic_file_tests tests/native/AtomicFileTests.cpp)
    target_link_libraries(infernux_atomic_file_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.atomic_file COMMAND infernux_atomic_file_tests)

    infernux_add_native_test(infernux_document_store_tests tests/native/DocumentStoreTests.cpp)
    target_link_libraries(infernux_document_store_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.document_store COMMAND infernux_document_store_tests)

    infernux_add_native_test(infernux_document_transaction_tests tests/native/DocumentTransactionTests.cpp)
    target_link_libraries(infernux_document_transaction_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.document_transaction COMMAND infernux_document_transaction_tests)

    infernux_add_native_test(infernux_semantic_type_registry_tests tests/native/SemanticTypeRegistryTests.cpp)
    target_link_libraries(infernux_semantic_type_registry_tests PRIVATE InfernuxFoundation Threads::Threads)
    add_test(NAME infernux.semantic_type_registry COMMAND infernux_semantic_type_registry_tests)

    infernux_add_native_test(infernux_component_data_store_tests
        tests/native/ComponentDataStoreTests.cpp
        cpp/infernux/function/scene/ComponentDataStore.cpp
    )
    add_test(NAME infernux.component_data_store COMMAND infernux_component_data_store_tests)

    infernux_add_native_test(infernux_component_document_validation_tests
        tests/native/ComponentDocumentValidationTests.cpp
        cpp/infernux/function/scene/ComponentDocumentValidation.cpp
    )
    add_test(NAME infernux.component_document_validation COMMAND infernux_component_document_validation_tests)

    infernux_add_native_test(infernux_render_identity_tests
        tests/native/RenderIdentityTests.cpp
    )
    add_test(NAME infernux.render_identity COMMAND infernux_render_identity_tests)

    infernux_add_native_test(infernux_canonical_light_snapshot_tests
        tests/native/CanonicalLightSnapshotTests.cpp
        cpp/infernux/function/renderer/lighting/CanonicalLightGpuBuffer.cpp
        cpp/infernux/function/renderer/lighting/ForwardPlusLightGrid.cpp
    )
    target_link_libraries(infernux_canonical_light_snapshot_tests PRIVATE glm::glm InfernuxShaderCompiler InfernuxRenderCore)
    # Match the runtime GLM conventions so shadow math is tested under the
    # exact same handedness and clip-depth range the engine renders with.
    target_compile_definitions(infernux_canonical_light_snapshot_tests PRIVATE
        GLM_FORCE_DEPTH_ZERO_TO_ONE
        GLM_FORCE_LEFT_HANDED
    )
    add_test(NAME infernux.canonical_light_snapshot COMMAND infernux_canonical_light_snapshot_tests)

    infernux_add_native_test(infernux_render_instance_history_tests
        tests/native/RenderInstanceHistoryTests.cpp
    )
    target_link_libraries(infernux_render_instance_history_tests PRIVATE glm::glm)
    add_test(NAME infernux.render_instance_history COMMAND infernux_render_instance_history_tests)
    infernux_add_native_test(infernux_vulkan_instance_stream_storage_tests
        tests/native/VulkanInstanceStreamStorageTests.cpp
    )
    add_test(NAME infernux.vulkan_instance_stream_storage COMMAND infernux_vulkan_instance_stream_storage_tests)

    infernux_add_native_test(infernux_material_pass_pipeline_tests
        tests/native/MaterialPassPipelineTests.cpp
    )
    add_test(NAME infernux.material_pass_pipeline COMMAND infernux_material_pass_pipeline_tests)

    infernux_add_native_test(infernux_render_graph_identity_tests
        tests/native/RenderGraphIdentityTests.cpp
    )
    add_test(NAME infernux.render_graph_identity COMMAND infernux_render_graph_identity_tests)

    infernux_add_native_test(infernux_rhi_query_tests
        tests/native/RhiQueryTests.cpp
    )
    add_test(NAME infernux.rhi_query COMMAND infernux_rhi_query_tests)

    infernux_add_native_test(infernux_rhi_capabilities_tests
        tests/native/RhiCapabilitiesTests.cpp
    )
    add_test(NAME infernux.rhi_capabilities COMMAND infernux_rhi_capabilities_tests)

    infernux_add_native_test(infernux_rhi_resource_index_tests
        tests/native/RhiResourceIndexTests.cpp
    )
    add_test(NAME infernux.rhi_resource_index COMMAND infernux_rhi_resource_index_tests)

    infernux_add_native_test(infernux_msaa_policy_tests
        tests/native/MsaaPolicyTests.cpp
    )
    add_test(NAME infernux.msaa_policy COMMAND infernux_msaa_policy_tests)

    infernux_add_native_test(infernux_frustum_tests
        tests/native/FrustumTests.cpp
    )
    target_link_libraries(infernux_frustum_tests PRIVATE glm::glm)
    target_compile_definitions(infernux_frustum_tests PRIVATE
        GLM_FORCE_DEPTH_ZERO_TO_ONE
        GLM_FORCE_LEFT_HANDED
    )
    add_test(NAME infernux.frustum COMMAND infernux_frustum_tests)

    infernux_add_native_test(infernux_rhi_contracts_tests
        tests/native/RhiContractsTests.cpp
    )
    target_link_libraries(infernux_rhi_contracts_tests PRIVATE InfernuxRenderCore Vulkan::Vulkan)
    add_test(NAME infernux.rhi_contracts COMMAND infernux_rhi_contracts_tests)

    infernux_add_native_test(infernux_render_texture_tests tests/native/RenderTextureTests.cpp)
    target_link_libraries(infernux_render_texture_tests PRIVATE InfernuxRenderCore)
    add_test(NAME infernux.render_texture COMMAND infernux_render_texture_tests)

    infernux_add_native_test(infernux_capture_service_tests tests/native/CaptureServiceTests.cpp)
    target_link_libraries(infernux_capture_service_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.capture_service COMMAND infernux_capture_service_tests)

    infernux_add_native_test(infernux_rigid_model_tests
        tests/native/InxPhyGpuModelTests.cpp
        cpp/infernux/function/scene/physics/inxphygpu/InxPhyGpuModel.cpp
    )
    add_test(NAME infernux.rigid_model COMMAND infernux_rigid_model_tests)

    infernux_add_native_test(infernux_compute_resource_lifetime_tests tests/native/ComputeResourceLifetimeTests.cpp)
    target_link_libraries(infernux_compute_resource_lifetime_tests PRIVATE InfernuxRenderCore)
    add_test(NAME infernux.compute_resource_lifetime COMMAND infernux_compute_resource_lifetime_tests)

    set(_compute_dispatch_fixture "${CMAKE_SOURCE_DIR}/tests/native/shaders/compute_dispatch_limits.comp.slang")
    infernux_add_native_test(infernux_compute_dispatch_limits_vulkan_tests
        tests/native/ComputeDispatchLimitsVulkanTests.cpp)
    target_link_libraries(infernux_compute_dispatch_limits_vulkan_tests PRIVATE
        infernux_runtime_test_support InfernuxShaderCompiler)
    add_test(NAME infernux.compute_dispatch_limits_vulkan
        COMMAND infernux_compute_dispatch_limits_vulkan_tests "${_compute_dispatch_fixture}")
    set_tests_properties(infernux.compute_dispatch_limits_vulkan PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")

    infernux_add_native_test(infernux_render_texture_artifact_tests tests/native/RenderTextureArtifactTests.cpp)
    target_link_libraries(infernux_render_texture_artifact_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.render_texture_artifact COMMAND infernux_render_texture_artifact_tests)

    infernux_add_native_test(infernux_vulkan_rhi_device_tests
        tests/native/VulkanRhiDeviceTests.cpp
    )
    target_link_libraries(infernux_vulkan_rhi_device_tests PRIVATE InfernuxVulkanBackend)
    add_test(NAME infernux.vulkan_rhi_device COMMAND infernux_vulkan_rhi_device_tests)
    set_tests_properties(infernux.vulkan_rhi_device PROPERTIES TIMEOUT 30)

    infernux_add_native_test(infernux_vulkan_submission_executor_tests
        tests/native/VulkanSubmissionExecutorTests.cpp
    )
    target_link_libraries(infernux_vulkan_submission_executor_tests PRIVATE InfernuxVulkanBackend)
    add_test(NAME infernux.vulkan_submission_executor COMMAND infernux_vulkan_submission_executor_tests)
    set_tests_properties(infernux.vulkan_submission_executor PROPERTIES
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:"
    )

    infernux_add_native_test(infernux_vulkan_startup_lifecycle_tests tests/native/VulkanStartupLifecycleTests.cpp)
    target_link_libraries(infernux_vulkan_startup_lifecycle_tests PRIVATE infernux_runtime_test_support)
    foreach(_stage IN ITEMS default rejected_init instance_failure instance_only missing_surface
            surface_only surface_suspend device_ready destroy_twice presentation_resize presentation_graph)
        add_test(NAME infernux.vulkan_startup.${_stage}
            COMMAND infernux_vulkan_startup_lifecycle_tests ${_stage})
        set_tests_properties(infernux.vulkan_startup.${_stage} PROPERTIES
            LABELS "requires_vulkan_device" TIMEOUT 45 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")
    endforeach()

    infernux_add_native_test(infernux_vulkan_descriptor_lease_tests tests/native/VulkanDescriptorLeaseTests.cpp)
    target_link_libraries(infernux_vulkan_descriptor_lease_tests PRIVATE InfernuxVulkanBackend)
    foreach(_case IN ITEMS own deferred native_mark device_owns device_retire device_mark
            identity_owns identity_retire identity_mark
            owner_owns owner_retire owner_mark reset_owns reset_retire reset_mark
            recreate_owns recreate_retire recreate_mark)
        add_test(NAME infernux.descriptor_lease.${_case}
            COMMAND infernux_vulkan_descriptor_lease_tests ${_case})
        set_tests_properties(infernux.descriptor_lease.${_case} PROPERTIES
            LABELS "requires_vulkan_device" TIMEOUT 45 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")
    endforeach()

    set(_buffer_upload_fixture "${CMAKE_SOURCE_DIR}/tests/native/shaders/buffer_upload_consumer.comp.slang")
    infernux_add_native_test(infernux_vulkan_buffer_upload_consumer_tests
        tests/native/VulkanBufferUploadConsumerTests.cpp)
    target_link_libraries(infernux_vulkan_buffer_upload_consumer_tests PRIVATE
        InfernuxVulkanBackend InfernuxShaderCompiler)
    foreach(_case IN ITEMS async_graphics async_compute sync_graphics sync_compute invalid_none invalid_unknown)
        add_test(NAME infernux.buffer_upload_consumer.${_case}
            COMMAND infernux_vulkan_buffer_upload_consumer_tests "${_buffer_upload_fixture}" ${_case})
        set_tests_properties(infernux.buffer_upload_consumer.${_case} PROPERTIES
            LABELS "requires_vulkan_device" TIMEOUT 45 RUN_SERIAL TRUE
            ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")
    endforeach()

    infernux_add_native_test(infernux_vulkan_image_readback_tests tests/native/VulkanImageReadbackTests.cpp)
    target_link_libraries(infernux_vulkan_image_readback_tests PRIVATE InfernuxVulkanBackend)
    foreach(_case IN ITEMS frame_early frame_cancelled frame_completed frame_drain invalid_epoch
            graphics graphics_cancelled graphics_drain recorder_abandon)
        add_test(NAME infernux.image_readback.${_case} COMMAND infernux_vulkan_image_readback_tests ${_case})
        set_tests_properties(infernux.image_readback.${_case} PROPERTIES
            LABELS "requires_vulkan_device" TIMEOUT 45 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD")
    endforeach()

    infernux_add_native_test(infernux_scene_render_graph_validation_tests
        tests/native/SceneRenderGraphValidationTests.cpp
    )
    # SceneRenderGraph validation now reaches the full Scene/GameObject graph,
    # which includes PyComponentProxy.  Standalone executables must provide the
    # CPython host symbols explicitly on ELF; the extension-module build leaves
    # those symbols to its already-running interpreter by design.
    target_link_libraries(infernux_scene_render_graph_validation_tests PRIVATE
        infernux_runtime_test_support
    )
    add_test(NAME infernux.scene_render_graph_validation COMMAND infernux_scene_render_graph_validation_tests)

    infernux_add_native_test(infernux_py_component_proxy_tests
        tests/native/PyComponentProxyTests.cpp
    )
    target_link_libraries(infernux_py_component_proxy_tests PRIVATE
        infernux_runtime_test_support
    )
    add_test(NAME infernux.py_component_proxy COMMAND infernux_py_component_proxy_tests)

    infernux_add_native_test(infernux_runtime_frame_barrier_tests
        tests/native/RuntimeFrameBarrierTests.cpp
    )
    get_filename_component(_physics_archive_directory "${INFERNUX_PHYSICS_PROGRAM_ARCHIVE}" DIRECTORY)
    target_compile_definitions(infernux_runtime_frame_barrier_tests PRIVATE
        INFERNUX_TEST_PHYSICS_ARCHIVE_DIR="${_physics_archive_directory}")
    target_link_libraries(infernux_runtime_frame_barrier_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.runtime_frame_barrier COMMAND infernux_runtime_frame_barrier_tests)

    infernux_add_native_test(infernux_runtime_persistent_scene_tests
        tests/native/RuntimePersistentSceneTests.cpp
    )
    target_link_libraries(infernux_runtime_persistent_scene_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.runtime_persistent_scene COMMAND infernux_runtime_persistent_scene_tests)

    infernux_add_native_test(infernux_additive_scene_world_tests
        tests/native/AdditiveSceneWorldTests.cpp
    )
    target_link_libraries(infernux_additive_scene_world_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.additive_scene_world COMMAND infernux_additive_scene_world_tests)

    infernux_add_native_test(infernux_ui_transform_dependencies_tests tests/native/UITransformDependenciesTests.cpp)
    target_link_libraries(infernux_ui_transform_dependencies_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.ui_transform_dependencies COMMAND infernux_ui_transform_dependencies_tests)

    infernux_add_native_test(infernux_camera_culling_isolation_tests
        tests/native/CameraCullingIsolationTests.cpp
    )
    target_link_libraries(infernux_camera_culling_isolation_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.camera_culling_isolation COMMAND infernux_camera_culling_isolation_tests)

    infernux_add_native_test(infernux_blend_model_import_tests
        tests/native/BlendModelImportTests.cpp
    )
    target_link_libraries(infernux_blend_model_import_tests PRIVATE
        infernux_runtime_test_support
        assimp::assimp
    )
    add_dependencies(infernux_blend_model_import_tests InfernuxModelImport)
    target_compile_definitions(infernux_blend_model_import_tests PRIVATE
        INFERNUX_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME infernux.blend_model_import COMMAND infernux_blend_model_import_tests)

    infernux_add_native_test(infernux_model_animation_import_settings_tests
        tests/native/ModelAnimationImportSettingsTests.cpp
    )
    target_link_libraries(infernux_model_animation_import_settings_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.model_animation_import_settings COMMAND infernux_model_animation_import_settings_tests)

    infernux_add_native_test(infernux_skinned_bind_pose_tests tests/native/SkinnedBindPoseTests.cpp)
    target_link_libraries(infernux_skinned_bind_pose_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.skinned_bind_pose COMMAND infernux_skinned_bind_pose_tests)

    infernux_add_native_test(infernux_particle_gpu_runtime_tests tests/native/ParticleGpuRuntimeTests.cpp)
    target_link_libraries(infernux_particle_gpu_runtime_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.particle_gpu_runtime COMMAND infernux_particle_gpu_runtime_tests)

    infernux_add_native_test(infernux_particle_contact_graph_tests tests/native/ParticleContactGraphTests.cpp)
    target_include_directories(infernux_particle_contact_graph_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/cpp/infernux" "${CMAKE_SOURCE_DIR}/external")
    target_link_libraries(infernux_particle_contact_graph_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.particle_contact_graph COMMAND infernux_particle_contact_graph_tests)

    infernux_add_native_test(infernux_particle_surface_recovery_tests tests/native/ParticleSurfaceRecoveryTests.cpp)
    target_include_directories(infernux_particle_surface_recovery_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/cpp/infernux" "${CMAKE_SOURCE_DIR}/external")
    target_link_libraries(infernux_particle_surface_recovery_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.particle_surface_recovery COMMAND infernux_particle_surface_recovery_tests)

    infernux_add_native_test(infernux_render_graph_compute_indirect_tests
        tests/native/RenderGraphComputeIndirectTests.cpp
    )
    target_link_libraries(infernux_render_graph_compute_indirect_tests PRIVATE
        infernux_runtime_test_support
        InfernuxShaderCompiler
        GPUOpen::VulkanMemoryAllocator
    )
    add_test(NAME infernux.render_graph_compute_indirect
        COMMAND infernux_render_graph_compute_indirect_tests
            "${CMAKE_SOURCE_DIR}/tests/native/shaders/RenderGraphComputeIndirect.comp.slang"
            "${CMAKE_SOURCE_DIR}/tests/native/shaders/ShaderReflectionStorage.comp.slang"
            "${CMAKE_SOURCE_DIR}/tests/native/shaders/particle_gpu_fixture.comp.slang"
    )
    set_tests_properties(infernux.render_graph_compute_indirect PROPERTIES
        LABELS "requires_vulkan_device"
        TIMEOUT 180
    )

    set(_render_texture_sample "${CMAKE_SOURCE_DIR}/tests/native/shaders/render_texture_sample.comp.slang")
    infernux_add_native_test(infernux_render_texture_vulkan_tests
        tests/native/RenderTextureVulkanTests.cpp)
    target_link_libraries(infernux_render_texture_vulkan_tests PRIVATE
        infernux_runtime_test_support InfernuxShaderCompiler)
    add_test(NAME infernux.render_texture_vulkan COMMAND infernux_render_texture_vulkan_tests
        "${_render_texture_sample}")
    add_test(NAME infernux.texture_region_vulkan COMMAND infernux_render_texture_vulkan_tests --sample-regions)
    set_tests_properties(infernux.render_texture_vulkan infernux.texture_region_vulkan PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 FAIL_REGULAR_EXPRESSION "Validation Error:")

    infernux_add_native_test(infernux_screen_ui_vulkan_tests tests/native/ScreenUIVulkanTests.cpp)
    target_link_libraries(infernux_screen_ui_vulkan_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.screen_ui_vulkan COMMAND infernux_screen_ui_vulkan_tests)
    set_tests_properties(infernux.screen_ui_vulkan PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60 FAIL_REGULAR_EXPRESSION "Validation Error:"
        ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")

    infernux_add_native_test(infernux_render_graph_queue_replay_tests
        tests/native/RenderGraphQueueReplayTests.cpp)
    target_link_libraries(infernux_render_graph_queue_replay_tests
        PRIVATE infernux_runtime_test_support InfernuxShaderCompiler)
    add_test(NAME infernux.render_graph_queue_replay COMMAND infernux_render_graph_queue_replay_tests
        "${_render_texture_sample}")
    set_tests_properties(infernux.render_graph_queue_replay PROPERTIES
        LABELS "requires_vulkan_device" TIMEOUT 60
        FAIL_REGULAR_EXPRESSION "\\[ERROR\\]|Validation Error:"
        ENVIRONMENT "VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT")

    infernux_add_native_test(infernux_renderer_list_tests
        tests/native/RendererListTests.cpp
    )
    target_link_libraries(infernux_renderer_list_tests PRIVATE Vulkan::Vulkan glm::glm)
    add_test(NAME infernux.renderer_list COMMAND infernux_renderer_list_tests)

    infernux_add_native_test(infernux_command_buffer_tests
        tests/native/CommandBufferTests.cpp
    )
    target_link_libraries(infernux_command_buffer_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.command_buffer COMMAND infernux_command_buffer_tests)

    infernux_add_native_test(infernux_render_world_tests
        tests/native/RenderWorldTests.cpp
    )
    target_link_libraries(infernux_render_world_tests PRIVATE
        Vulkan::Vulkan
        glm::glm
        GPUOpen::VulkanMemoryAllocator
    )
    add_test(NAME infernux.render_world COMMAND infernux_render_world_tests)

    infernux_add_native_test(infernux_asset_index_tests
        tests/native/AssetIndexTests.cpp
    )
    target_link_libraries(infernux_asset_index_tests PRIVATE InfernuxAssetRuntime)
    add_test(NAME infernux.asset_index COMMAND infernux_asset_index_tests)

    infernux_add_native_test(infernux_asset_database_refresh_tests
        tests/native/AssetDatabaseRefreshTests.cpp
    )
    target_link_libraries(infernux_asset_database_refresh_tests PRIVATE infernux_runtime_test_support)
    target_compile_definitions(infernux_asset_database_refresh_tests PRIVATE
        INFERNUX_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME infernux.asset_database_refresh COMMAND infernux_asset_database_refresh_tests)

    infernux_add_native_test(infernux_asset_dependency_graph_tests
        tests/native/AssetDependencyGraphTests.cpp
    )
    target_link_libraries(infernux_asset_dependency_graph_tests PRIVATE InfernuxAssetRuntime)
    add_test(NAME infernux.asset_dependency_graph COMMAND infernux_asset_dependency_graph_tests)

    infernux_add_native_test(infernux_material_document_tests
        tests/native/MaterialDocumentTests.cpp
    )
    target_link_libraries(infernux_material_document_tests PRIVATE
        infernux_runtime_test_support
    )
    add_test(NAME infernux.material_document COMMAND infernux_material_document_tests)

    infernux_add_native_test(infernux_material_render_state_vulkan_tests
        tests/native/MaterialRenderStateVulkanTests.cpp
    )
    target_link_libraries(infernux_material_render_state_vulkan_tests PRIVATE Vulkan::Vulkan glm::glm)
    add_test(NAME infernux.material_render_state_vulkan COMMAND infernux_material_render_state_vulkan_tests)

    infernux_add_native_test(infernux_mesh_artifact_tests
        tests/native/MeshArtifactTests.cpp
        cpp/infernux/function/resources/InxMesh/MeshArtifact.cpp
        cpp/infernux/function/resources/InxMesh/InxMesh.cpp
        cpp/infernux/function/resources/InxSkinnedMesh/InxSkinnedMesh.cpp
    )
    target_link_libraries(infernux_mesh_artifact_tests PRIVATE InfernuxAssetRuntime InfernuxFoundation Vulkan::Vulkan glm::glm)
    add_test(NAME infernux.mesh_artifact COMMAND infernux_mesh_artifact_tests)

    infernux_add_native_test(infernux_skinned_mesh_artifact_tests
        tests/native/SkinnedMeshArtifactTests.cpp
        cpp/infernux/function/resources/InxSkinnedMesh/SkinnedMeshArtifact.cpp
        cpp/infernux/function/resources/InxSkinnedMesh/InxSkinnedMesh.cpp
    )
    target_link_libraries(infernux_skinned_mesh_artifact_tests PRIVATE InfernuxFoundation Vulkan::Vulkan glm::glm)
    add_test(NAME infernux.skinned_mesh_artifact COMMAND infernux_skinned_mesh_artifact_tests)

    infernux_add_native_test(infernux_texture_artifact_tests
        tests/native/TextureArtifactTests.cpp
        cpp/infernux/function/resources/InxTexture/TextureArtifact.cpp
    )
    target_link_libraries(infernux_texture_artifact_tests PRIVATE InfernuxFoundation)
    add_test(NAME infernux.texture_artifact COMMAND infernux_texture_artifact_tests)

    infernux_add_native_test(infernux_texture_processor_tests
        tests/native/TextureProcessorTests.cpp
        cpp/infernux/function/resources/InxTexture/TextureProcessor.cpp
    )
    target_include_directories(infernux_texture_processor_tests PRIVATE
        ${CMAKE_SOURCE_DIR}/cpp/infernux
        ${CMAKE_SOURCE_DIR}/external/stb
        ${CMAKE_SOURCE_DIR}/external/glm
    )
    add_test(NAME infernux.texture_processor COMMAND infernux_texture_processor_tests)

    infernux_add_native_test(infernux_texture_decoder_tests tests/native/TextureDecoderTests.cpp)
    target_link_libraries(infernux_texture_decoder_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.texture_decoder COMMAND infernux_texture_decoder_tests)

    infernux_add_native_test(infernux_svg_rasterizer_tests
        tests/native/SvgRasterizerTests.cpp
        cpp/infernux/function/resources/InxTexture/SvgRasterizer.cpp)
    target_link_libraries(infernux_svg_rasterizer_tests PRIVATE lunasvg::lunasvg Threads::Threads)
    add_test(NAME infernux.svg_rasterizer COMMAND infernux_svg_rasterizer_tests)

    infernux_add_native_test(infernux_vector_field_source_tests
        tests/native/VectorFieldSourceTests.cpp
        cpp/infernux/function/resources/InxTexture/VectorFieldSource.cpp
    )
    add_test(NAME infernux.vector_field_source COMMAND infernux_vector_field_source_tests)

    infernux_add_native_test(infernux_signed_distance_field_source_tests
        tests/native/SignedDistanceFieldSourceTests.cpp
        cpp/infernux/function/resources/InxTexture/SignedDistanceFieldSource.cpp
    )
    add_test(NAME infernux.signed_distance_field_source COMMAND infernux_signed_distance_field_source_tests)

    infernux_add_native_test(infernux_vector_field_importer_tests
        tests/native/VectorFieldImporterTests.cpp
    )
    target_link_libraries(infernux_vector_field_importer_tests PRIVATE infernux_runtime_test_support)
    add_test(NAME infernux.vector_field_importer COMMAND infernux_vector_field_importer_tests)

    add_test(
        NAME infernux.headless
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/acceptance/headless_smoke_test.py
    )

    add_test(
        NAME infernux.bootstrap_import
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/acceptance/bootstrap_import_test.py
    )
    set_tests_properties(infernux.bootstrap_import PROPERTIES
        ENVIRONMENT "INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_InfernuxBootstrap>"
    )
    set_tests_properties(infernux.headless PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;INFERNUX_PACKAGE_CACHE_ROOT=${CMAKE_BINARY_DIR}/test-package-cache"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        # The smoke test intentionally exercises two fresh headless lifetimes.
        # The first package/index publication is cold-cache work and can exceed
        # one minute on Windows without indicating a runtime deadlock.
        TIMEOUT 180
        RUN_SERIAL TRUE
    )

    # These executables pull substantial portions of the static runtime into
    # separate processes. Serializing their cold starts avoids paging and
    # executable-scanning stalls on small Windows CI runners while leaving the
    # lightweight native tests free to run in parallel.
    set_tests_properties(
        infernux.scene_render_graph_validation
        infernux.py_component_proxy
        infernux.runtime_frame_barrier
        infernux.runtime_persistent_scene
        infernux.camera_culling_isolation
        infernux.particle_gpu_runtime
        infernux.asset_database_refresh
        infernux.material_document
        infernux.vector_field_importer
        PROPERTIES RESOURCE_LOCK infernux_runtime_process
    )

    add_test(
        NAME infernux.gpu_upload
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/gpu_upload_smoke_test.py
    )
    set_tests_properties(infernux.gpu_upload PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        LABELS "requires_vulkan_device"
        # Cold Vulkan startup also compiles/imports the probe assets before
        # the first frame; allow that deterministic work to finish on CI GPUs.
        TIMEOUT 120
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )

    add_test(
        NAME infernux.mesh_index_format_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/mesh_index_format_gpu_test.py
    )
    set_tests_properties(infernux.mesh_index_format_gpu PROPERTIES
        LABELS "requires_vulkan_device"
        TIMEOUT 30
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )

    add_test(
        NAME infernux.material_first_shadow_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/material_first_shadow_gpu_test.py
    )
    add_test(
        NAME infernux.default_material_first_shadow_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/default_material_first_shadow_gpu_test.py
    )
    foreach(_variant_instances 1 2)
        set(_variant_test "infernux.material_geometry_variants_${_variant_instances}_gpu")
        add_test(NAME ${_variant_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/material_geometry_variants_gpu_test.py
                --instances ${_variant_instances}
        )
        set_tests_properties(${_variant_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.surface_gbuffer_scalars_dsl_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/surface_gbuffer_scalars_gpu_test.py --path dsl
    )
    set_tests_properties(infernux.surface_gbuffer_scalars_dsl_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    foreach(_surface_contract lit_surface_contract surface_gbuffer_scalars unlit_hdr_render_paths deformed_tangent_frame deformed_shadow vertex_time_shadow motion_blur)
        set(_surface_test "infernux.${_surface_contract}_gpu")
        add_test(NAME ${_surface_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/${_surface_contract}_gpu_test.py
        )
        set_tests_properties(${_surface_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.effect_stage_context_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/effect_stage_context_gpu_test.py
    )
    set_tests_properties(infernux.effect_stage_context_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    add_test(NAME infernux.renderstack_recovery_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/renderstack_recovery_gpu_test.py
    )
    set_tests_properties(infernux.renderstack_recovery_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    add_test(NAME infernux.render_effect_group_order_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/render_effect_group_order_gpu_test.py
    )
    set_tests_properties(infernux.render_effect_group_order_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    add_test(NAME infernux.material_raster_state_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/material_raster_state_gpu_test.py
    )
    set_tests_properties(infernux.material_raster_state_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    foreach(_tutorial_material_surface lit painted)
        set(_tutorial_material_test "infernux.tutorial_material_${_tutorial_material_surface}_views_gpu")
        add_test(NAME ${_tutorial_material_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/tutorial_material_views_gpu_test.py
                --surface ${_tutorial_material_surface}
        )
        set_tests_properties(${_tutorial_material_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    foreach(_mesh_rejected_domain Fullscreen ParticleSprite)
        foreach(_mesh_domain_pipeline forward forward_plus deferred)
            set(_mesh_domain_test "infernux.mesh_reject_${_mesh_rejected_domain}_${_mesh_domain_pipeline}_gpu")
            add_test(NAME ${_mesh_domain_test}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/gpu/mesh_shader_domain_gpu_test.py
                    --domain ${_mesh_rejected_domain} --pipeline ${_mesh_domain_pipeline}
            )
            set_tests_properties(${_mesh_domain_test} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
                LABELS "requires_vulkan_device"
                TIMEOUT 120
                RUN_SERIAL TRUE
                FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
            )
        endforeach()
    endforeach()
    foreach(_mesh_reload_mode cold warm)
        set(_mesh_reload_args)
        if(_mesh_reload_mode STREQUAL "warm")
            list(APPEND _mesh_reload_args --start-mesh)
        endif()
        set(_mesh_reload_test "infernux.mesh_domain_reload_${_mesh_reload_mode}_gpu")
        add_test(NAME ${_mesh_reload_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/mesh_shader_domain_reload_gpu_test.py
                ${_mesh_reload_args}
        )
        set_tests_properties(${_mesh_reload_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.deformed_pbr_lighting_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/deformed_shadow_gpu_test.py --shading pbr)
    set_tests_properties(infernux.deformed_pbr_lighting_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 510
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
    foreach(_skinned_contract deformed_tangent_frame deformed_shadow motion_blur)
        set(_skinned_args --skinned)
        if(_skinned_contract STREQUAL "deformed_shadow")
            list(APPEND _skinned_args --shading pbr)
        endif()
        set(_skinned_test "infernux.skinned_${_skinned_contract}_gpu")
        add_test(NAME ${_skinned_test} COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/${_skinned_contract}_gpu_test.py ${_skinned_args})
        set_tests_properties(${_skinned_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
        if(_skinned_contract STREQUAL "deformed_shadow")
            # Both deformation audits compile five pipeline/MSAA combinations
            # and compare all 15 scale variants on software Vulkan.
            set_tests_properties(${_skinned_test} PROPERTIES TIMEOUT 510)
        endif()
    endforeach()
    foreach(_skin_instances 1 2)
        set(_skin_motion_test "infernux.skinned_motion_${_skin_instances}_gpu")
        add_test(NAME ${_skin_motion_test} COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/material_geometry_variants_gpu_test.py --skinned --instances ${_skin_instances})
        set_tests_properties(${_skin_motion_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device" TIMEOUT 60 RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
    endforeach()
    foreach(_camera_commit_target screen asset)
        set(_camera_commit_test "infernux.camera_commit_grade_${_camera_commit_target}_gpu")
        add_test(NAME ${_camera_commit_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/camera_commit_grade_gpu_test.py
                --target ${_camera_commit_target}
        )
        set_tests_properties(${_camera_commit_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.view_globals_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/view_globals_gpu_test.py
    )
    set_tests_properties(infernux.view_globals_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    add_test(NAME infernux.presentation_sequence_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/presentation_sequence_gpu_test.py
    )
    set_tests_properties(infernux.presentation_sequence_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Validation Error:;SYNC-HAZARD"
    )
    foreach(_shared_camera_pipeline forward forward_plus deferred)
        set(_shared_camera_test "infernux.shared_camera_${_shared_camera_pipeline}_gpu")
        add_test(NAME ${_shared_camera_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/shared_camera_gpu_test.py
                --pipeline ${_shared_camera_pipeline}
        )
        set_tests_properties(${_shared_camera_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    foreach(_view_lighting_pipeline forward forward_plus deferred)
        set(_view_lighting_test "infernux.view_lighting_${_view_lighting_pipeline}_gpu")
        add_test(NAME ${_view_lighting_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/view_lighting_gpu_test.py
                --pipeline ${_view_lighting_pipeline}
        )
        set_tests_properties(${_view_lighting_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.view_history_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/view_history_gpu_test.py
    )
    set_tests_properties(infernux.view_history_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    foreach(_view_shadow_pipeline forward forward_plus deferred)
        set(_view_shadow_test "infernux.view_shadow_${_view_shadow_pipeline}_gpu")
        add_test(NAME ${_view_shadow_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/view_shadow_gpu_test.py
                --pipeline ${_view_shadow_pipeline}
        )
        set_tests_properties(${_view_shadow_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    add_test(NAME infernux.graph_publication_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/graph_publication_gpu_test.py
    )
    set_tests_properties(infernux.graph_publication_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    foreach(_outline_check background deformation multiple reload game-alpha gizmo properties)
        set(_outline_test "infernux.selection_outline_${_outline_check}_gpu")
        add_test(NAME ${_outline_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/selection_outline_gpu_test.py
                --check ${_outline_check}
        )
        set_tests_properties(${_outline_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 45
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()
    foreach(_transparency_path forward forward_plus deferred)
        foreach(_transparency_samples 1 4)
            set(_transparency_test "infernux.material_transparency_${_transparency_path}_${_transparency_samples}_gpu")
            add_test(NAME ${_transparency_test}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/gpu/material_transparency_gpu_test.py
                    --path ${_transparency_path} --samples ${_transparency_samples})
            set_tests_properties(${_transparency_test} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
                LABELS "requires_vulkan_device"
                TIMEOUT 120
                RUN_SERIAL TRUE
                FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
        endforeach()
    endforeach()
    foreach(_depth_samples 1 2 4 8)
        set(_depth_test "infernux.fullscreen_depth_${_depth_samples}_gpu")
        add_test(NAME ${_depth_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/fullscreen_depth_gpu_test.py
                --samples ${_depth_samples})
        set_tests_properties(${_depth_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 45
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
    endforeach()
    foreach(_shadow_path forward forward_plus deferred)
        set(_shadow_test "infernux.material_shadow_controls_${_shadow_path}_gpu")
        add_test(NAME ${_shadow_test}
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/material_shadow_controls_gpu_test.py
                --path ${_shadow_path})
        set_tests_properties(${_shadow_test} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 60
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
    endforeach()
    add_test(NAME infernux.texture_import_semantics_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/texture_import_semantics_gpu_test.py)
    set_tests_properties(infernux.texture_import_semantics_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 45
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD")
    foreach(_buffer_check copy direct)
        foreach(_buffer_completion pending completed)
            set(_buffer_test "infernux.rendergraph_buffer_${_buffer_check}_${_buffer_completion}_gpu")
            add_test(NAME ${_buffer_test}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/gpu/rendergraph_buffer_gpu_test.py
                    --check ${_buffer_check} --completion ${_buffer_completion}
            )
            set_tests_properties(${_buffer_test} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
                LABELS "requires_vulkan_device"
                TIMEOUT 45
                RUN_SERIAL TRUE
                FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
            )
        endforeach()
    endforeach()
    add_test(
        NAME infernux.mixed_deferred_coverage_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/mixed_deferred_coverage_gpu_test.py
    )
    foreach(_bloom_path forward forward_plus deferred)
        foreach(_bloom_scope layer route)
            set(_bloom_test "infernux.bloom_chain_${_bloom_path}_${_bloom_scope}_gpu")
            add_test(NAME ${_bloom_test}
                COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/gpu/bloom_route_occlusion_gpu_test.py
                    --path ${_bloom_path} --scope ${_bloom_scope}
            )
            set_tests_properties(${_bloom_test} PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
                LABELS "requires_vulkan_device"
                TIMEOUT 120
                RUN_SERIAL TRUE
                FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
            )
        endforeach()
    endforeach()
    # Software Vulkan compiles both Forward+ and Deferred during this test.
    set_tests_properties(infernux.mixed_deferred_coverage_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 120
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )
    set_tests_properties(infernux.material_first_shadow_gpu infernux.default_material_first_shadow_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 30
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )

    add_test(NAME infernux.shadow_topology_transition_gpu
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/gpu/shadow_topology_transition_gpu_test.py
    )
    set_tests_properties(infernux.shadow_topology_transition_gpu PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
        LABELS "requires_vulkan_device"
        TIMEOUT 30
        RUN_SERIAL TRUE
        FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
    )

    foreach(_queue_case live asset)
        set(_queue_arguments)
        if(_queue_case STREQUAL "asset")
            set(_queue_arguments --asset)
        endif()
        add_test(
            NAME infernux.material_queue_${_queue_case}_gpu
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/gpu/material_queue_gpu_test.py ${_queue_arguments}
        )
        set_tests_properties(infernux.material_queue_${_queue_case}_gpu PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>;VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT"
            LABELS "requires_vulkan_device"
            TIMEOUT 30
            RUN_SERIAL TRUE
            FAIL_REGULAR_EXPRESSION "Vulkan Validation Error:;SYNC-HAZARD"
        )
    endforeach()

    add_test(
        NAME infernux.compute_buffer_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_buffer_gpu_test.py
    )
    add_test(
        NAME infernux.compute_kernel_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_kernel_gpu_test.py
    )
    add_test(
        NAME infernux.compute_mesh_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_mesh_gpu_test.py
    )
    add_test(
        NAME infernux.compute_gizmo_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_gizmo_gpu_test.py
    )
    add_test(
        NAME infernux.compute_physics_exchange_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_physics_exchange_gpu_test.py
    )
    add_test(
        NAME infernux.compute_pose_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_pose_gpu_test.py
    )
    add_test(
        NAME infernux.compute_dynamic_scalar_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/compute_dynamic_scalar_gpu_test.py
    )
    add_test(
        NAME infernux.skinned_culling_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/skinned_culling_gpu_test.py
    )
    add_test(
        NAME infernux.world_ray_geometry_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/world_ray_geometry_gpu_test.py
    )
    add_test(
        NAME infernux.world_ray_deformation_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/world_ray_deformation_gpu_test.py
    )
    add_test(
        NAME infernux.device_pose_shadow_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/device_pose_shadow_gpu_test.py
    )
    set_tests_properties(
        infernux.compute_buffer_gpu
        infernux.compute_kernel_gpu
        infernux.compute_mesh_gpu
        infernux.compute_gizmo_gpu
        infernux.compute_physics_exchange_gpu
        infernux.compute_pose_gpu
        infernux.compute_dynamic_scalar_gpu
        infernux.skinned_culling_gpu
        infernux.world_ray_geometry_gpu
        infernux.world_ray_deformation_gpu
        infernux.device_pose_shadow_gpu
        PROPERTIES
        FAIL_REGULAR_EXPRESSION "Validation Error:"
        ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/python;INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>"
        LABELS "requires_vulkan_device"
        TIMEOUT 60
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )

    add_test(
        NAME infernux.mesh_publication_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/mesh_publication_gpu_test.py
    )
    add_test(
        NAME infernux.mesh_publication_gpu_continuous
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/mesh_publication_gpu_test.py --continuous
    )
    add_test(
        NAME infernux.runtime_mesh_retirement_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/runtime_mesh_retirement_gpu_test.py
    )
    add_test(
        NAME infernux.runtime_mesh_retirement_multi_camera_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/runtime_mesh_retirement_gpu_test.py --multiple-cameras
    )
    add_test(
        NAME infernux.runtime_mesh_resource_gpu
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/runtime_mesh_resource_gpu_test.py
    )
    # Multi-frame lifetime assertions also run on software Vulkan. Give CPU
    # rasterizers time to complete their fixed work and shut down normally.
    set_tests_properties(infernux.mesh_publication_gpu infernux.mesh_publication_gpu_continuous
        infernux.runtime_mesh_retirement_gpu infernux.runtime_mesh_retirement_multi_camera_gpu
        infernux.runtime_mesh_resource_gpu PROPERTIES
        FAIL_REGULAR_EXPRESSION "Validation Error:"
        LABELS "requires_vulkan_device"
        TIMEOUT 90
        RUN_SERIAL TRUE
    )

    # Two game cameras plus the editor view render all 260 lifetime-test
    # frames. The hosted Windows CPU rasterizer reached frame 240 within 180
    # seconds; preserve the full workload and allow its final retirement checks.
    set_tests_properties(infernux.runtime_mesh_retirement_multi_camera_gpu PROPERTIES TIMEOUT 240)

    add_test(
        NAME infernux.scene_residency_soak
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/acceptance/scene_residency_soak_test.py
    )
    set_tests_properties(infernux.scene_residency_soak PROPERTIES
        LABELS "requires_vulkan_device"
        TIMEOUT 90
        RUN_SERIAL TRUE
        SKIP_RETURN_CODE 77
    )

    # Performance diagnostics are intentionally opt-in. Their wall-clock
    # thresholds depend on the host CPU and filesystem, so they must not make
    # correctness CI fail on slower remote workers.
    add_custom_target(infernux_performance_diagnostics
        COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
                "INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>"
                ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/acceptance/physics_profile_gate.py
        COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
                "INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>"
                ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/acceptance/asset_scan_profile_gate.py
        DEPENDS _Infernux
        USES_TERMINAL
        VERBATIM
    )

    # Assertions are part of the regression-test contract in every build
    # configuration. Apply this to every executable created by this file,
    # including standalone tests that do not link runtime_test_support.
    get_property(_infernux_targets_after_tests DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_infernux_target IN LISTS _infernux_targets_after_tests)
        if(_infernux_target IN_LIST _infernux_targets_before_tests)
            continue()
        endif()
        get_target_property(_infernux_target_type ${_infernux_target} TYPE)
        if(_infernux_target_type STREQUAL "EXECUTABLE")
            if(MSVC)
                target_compile_options(${_infernux_target} PRIVATE
                    /utf-8 /UNDEBUG "/FI${CMAKE_SOURCE_DIR}/tests/native/TestAssertionsEnabled.h")
            else()
                target_compile_options(${_infernux_target} PRIVATE
                    -UNDEBUG -include "${CMAKE_SOURCE_DIR}/tests/native/TestAssertionsEnabled.h")
            endif()
        endif()
    endforeach()

    option(INFERNUX_SOFTWARE_VULKAN_TESTS "Budget Vulkan correctness tests for CPU rasterization" OFF)
    get_property(_infernux_registered_tests DIRECTORY PROPERTY TESTS)
    foreach(_infernux_test IN LISTS _infernux_registered_tests)
        set_property(TEST ${_infernux_test} APPEND PROPERTY ENVIRONMENT
            "PYTHONPATH=${CMAKE_SOURCE_DIR}/python"
            "INFERNUX_NATIVE_MODULE_DIR=$<TARGET_FILE_DIR:_Infernux>")
        if(INFERNUX_SOFTWARE_VULKAN_TESTS)
            get_test_property(${_infernux_test} LABELS _labels)
            get_test_property(${_infernux_test} TIMEOUT _seconds)
            if("requires_vulkan_device" IN_LIST _labels AND _seconds AND NOT "performance" IN_LIST _labels)
                # CPU rendering on hosted runners varies by over 2x. Bound the
                # whole process separately from the fixture's rendering budget
                # so cold startup and driver teardown do not eat that budget.
                set(_render_scale 2)
                math(EXPR _process_timeout "${_seconds} * ${_render_scale} + 30")
                set_property(TEST ${_infernux_test} PROPERTY TIMEOUT "${_process_timeout}")
                set_property(TEST ${_infernux_test} APPEND PROPERTY ENVIRONMENT
                    "INFERNUX_GPU_TEST_TIME_SCALE=${_render_scale}")
            endif()
        endif()
    endforeach()

    # ELF test processes load the Python extension from the build tree, while
    # its subsystem libraries are staged beside that extension.  Keep the
    # runtime search path on every CTest entry so invoking ctest directly has
    # the same deterministic environment as the build-time smoke commands.
    if(UNIX AND NOT APPLE)
        if(INFERNUX_USE_TARGET_PYTHON)
            set(_infernux_test_python_library "${INFERNUX_TARGET_PYTHON_LIBRARY}")
        else()
            list(GET Python3_LIBRARIES 0 _infernux_test_python_library)
        endif()
        get_filename_component(
            _infernux_test_python_library_dir
            "${_infernux_test_python_library}"
            DIRECTORY
        )
        get_property(_infernux_registered_tests DIRECTORY PROPERTY TESTS)
        foreach(_infernux_test IN LISTS _infernux_registered_tests)
            set_property(TEST ${_infernux_test} APPEND PROPERTY
                ENVIRONMENT
                    "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:_Infernux>:${INFERNUX_PYTHON_SYNC_DIR}:${_infernux_test_python_library_dir}")
        endforeach()
    endif()
endif()
