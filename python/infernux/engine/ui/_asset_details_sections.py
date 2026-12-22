"""Category header, preview, material, shader, mesh, and effect inspector sections."""

from __future__ import annotations

from .asset_details_renderer import (
    Any,
    AssetCategoryDef,
    Callable,
    Debug,
    FieldDef,
    FilterMode,
    ImGuiCol,
    InxGUIContext,
    KEY_LEFT_CTRL,
    KEY_RIGHT_CTRL,
    List,
    Optional,
    ShaderAssetInfo,
    SpriteFrame,
    TextureCompression,
    TextureFormat,
    TextureImportSettings,
    TextureType,
    Theme,
    WidgetType,
    _ImportSettingsBatch,
    _State,
    _apply_editable_resource_document,
    _categories,
    _shader_source_cache,
    _state,
    field_label,
    islice,
    json,
    max_label_w,
    os,
    query_or_schedule_texture,
    relative_path,
    render_resource_preview_rect,
    resolved_path,
    t,
    texture_stamp,
    uuid,
)

def _render_header(ctx: InxGUIContext, cat_def: AssetCategoryDef,
                   state: _State):
    """Render the standard asset header: name, path, extra metadata."""
    filename = (state.meta or {}).get("resource_name") or os.path.basename(state.file_path)
    ctx.label(f"{t(cat_def.display_name)}: {filename}")

    # Path
    ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
    ctx.label(t("asset.path_label").format(path=state.file_path))
    ctx.pop_style_color(1)

    # Extra metadata from .meta (e.g. file_size, extension for audio)
    if cat_def.extra_meta_keys and state.meta:
        for key in cat_def.extra_meta_keys:
            val = state.meta.get(key, "")
            if not val:
                continue
            ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
            if key == "file_size":
                _render_file_size(ctx, val)
            else:
                ctx.label(f"{key.replace('_', ' ').title()}: {val}")
            ctx.pop_style_color(1)

    ctx.separator()

def _render_file_size(ctx: InxGUIContext, val):
    try:
        size = int(val)
        if size >= 1048576:
            ctx.label(t("asset.size_mb").format(size=f"{size / 1048576:.2f}"))
        elif size >= 1024:
            ctx.label(t("asset.size_kb").format(size=f"{size / 1024:.1f}"))
        else:
            ctx.label(t("asset.size_bytes").format(size=size))
    except (ValueError, TypeError):
        ctx.label(t("asset.size_bytes").format(size=val))

def _audio_engine():
    try:
        from infernux.lib import AudioEngine

        engine = AudioEngine.instance()
        return engine if engine is not None and engine.is_initialized else None
    except (ImportError, RuntimeError, AttributeError):
        return None

def _stop_audio_preview() -> None:
    engine = _audio_engine()
    if engine is not None and hasattr(engine, "stop_preview"):
        engine.stop_preview()

def _render_audio_header(ctx: InxGUIContext, panel, state: _State) -> None:
    """Render shared-device playback controls and source metadata."""
    del panel
    engine = _audio_engine()
    can_preview = engine is not None and hasattr(engine, "play_preview")
    playing = bool(
        can_preview
        and hasattr(engine, "is_preview_playing")
        and engine.is_preview_playing(state.file_path)
    )

    duration = float(state.extra.get("duration", 0.0) or 0.0)
    from .preview_transport import render_preview_transport
    render_preview_transport(
        ctx, "asset.audio.preview", playing=playing, seconds=None, duration=duration,
        on_toggle=lambda: engine.play_preview(state.file_path), on_stop=lambda: engine.stop_preview(),
        enabled=can_preview, toggle_icon="play", toggle_label=t("asset.audio_play_preview"),
    )
    sample_rate = int(state.extra.get("sample_rate", 0) or 0)
    channels = int(state.extra.get("channels", 0) or 0)
    sample_count = int(state.extra.get("sample_count", 0) or 0)
    if sample_rate > 0:
        ctx.text_wrapped(
            t("asset.audio_summary").format(
                duration=f"{duration:.2f}",
                sample_rate=sample_rate,
                channels=channels,
                samples=sample_count,
            )
        )
    ctx.separator()

def _is_plugin_page_texture(state: _State) -> bool:
    from infernux.engine.project_context import get_project_root, is_plugin_page_path
    from infernux.engine.path_utils import is_path_within

    if state.category != "texture" or os.path.splitext(state.file_path)[1].casefold() in {".inxvfield", ".inxsdf"}:
        return False
    root = get_project_root()
    return bool(root and is_path_within(state.file_path, root, allow_root=False)
                and is_plugin_page_path(relative_path(state.file_path, root)))

def _render_import_fields(ctx: InxGUIContext, cat_def: AssetCategoryDef,
                          state: _State, *, fields=None):
    """Auto-render editable import-settings fields from descriptors."""
    from .inspector_utils import render_compact_section_header, render_inspector_checkbox

    if _is_plugin_page_texture(state):
        ctx.text_wrapped(t("asset.plugin_page_texture_policy"))
        return

    if render_compact_section_header(ctx, t("asset.import_settings"), level="secondary"):
        fields = cat_def.editable_fields if fields is None else fields
        batch = state.extra.get("import_batch")
        if isinstance(batch, _ImportSettingsBatch):
            _render_import_field_batch(ctx, state, batch, fields)
            return
        labels = [t(f.label) for f in fields]
        lw = max_label_w(ctx, labels)

        for fdef in fields:
            cur = getattr(state.settings, fdef.key)
            wid = f"##{fdef.key}"
            semantic_id = f"asset.{state.category}.import.{fdef.key}"

            if fdef.field_type == WidgetType.CHECKBOX:
                # Disable sRGB when texture_type is NORMAL_MAP
                disabled = (state.category == "mesh" and fdef.key == "import_animations"
                            and state.settings.rig_type == "none") or (fdef.key == "srgb"
                            and hasattr(state.settings, "texture_type")
                            and state.settings.texture_type in {
                                TextureType.NORMAL_MAP, TextureType.DATA, TextureType.VECTOR_FIELD, TextureType.SDF,
                            })
                if disabled:
                    ctx.begin_disabled(True)
                new_val = render_inspector_checkbox(ctx, t(fdef.label), cur)
                ctx.record_semantic_item(
                    "checkbox", t(fdef.label), not disabled, semantic_id, bool(new_val),
                )
                if new_val != cur:
                    _edit_import_settings(
                        state,
                        fdef.key,
                        lambda settings, key=fdef.key, value=new_val: setattr(settings, key, value),
                        f"Set {t(fdef.label)}",
                    )
                if disabled:
                    ctx.end_disabled()

            elif fdef.field_type == WidgetType.COMBO:
                field_label(ctx, t(fdef.label), lw)
                display_labels = [t(e[0]) if e[0].startswith("asset.") else e[0] for e in fdef.combo_entries]
                values = [e[1] for e in fdef.combo_entries]
                try:
                    idx = values.index(cur)
                except ValueError:
                    idx = 0
                new_idx = ctx.combo(wid, idx, display_labels)
                display_value = display_labels[new_idx] if 0 <= new_idx < len(display_labels) else ""
                ctx.record_semantic_item(
                    "combo", f"{t(fdef.label)}: {display_value}", True, semantic_id,
                )
                if new_idx != idx:
                    selected_value = values[new_idx]

                    def _apply_combo(settings, key=fdef.key, value=selected_value):
                        setattr(settings, key, value)
                        if key == "texture_type" and hasattr(settings, "_sync_derived_fields"):
                            settings._sync_derived_fields()
                            if value is TextureType.SPRITE and not settings.sprite_frames:
                                metadata = state.meta or {}
                                width = int(metadata.get("width", metadata.get("artifact_width", 0)) or 0)
                                height = int(metadata.get("height", metadata.get("artifact_height", 0)) or 0)
                                if width <= 0 or height <= 0:
                                    raise ValueError(
                                        "sprite texture dimensions are unavailable; reimport the texture before changing its type"
                                    )
                                settings.sprite_frames = [
                                    SpriteFrame(
                                        name="frame_0",
                                        x=0,
                                        y=0,
                                        w=width,
                                        h=height,
                                    )
                                ]
                        elif key == "format" and value != TextureFormat.AUTO:
                            settings.compression = TextureCompression.NONE
                        elif key == "compression" and value != TextureCompression.NONE:
                            settings.format = TextureFormat.AUTO

                    _edit_import_settings(
                        state,
                        fdef.key,
                        _apply_combo,
                        f"Set {t(fdef.label)}",
                    )

            elif fdef.field_type in (WidgetType.FLOAT, WidgetType.INT):
                field_label(ctx, t(fdef.label), lw)
                speed = fdef.float_speed
                v_min = fdef.float_range[0] if fdef.float_range else 0.0
                v_max = fdef.float_range[1] if fdef.float_range else 0.0
                integer = fdef.field_type == WidgetType.INT
                new_val = (ctx.drag_int(wid, int(cur), speed, int(v_min), int(v_max)) if integer
                           else ctx.drag_float(wid, float(cur), speed, v_min, v_max))
                ctx.record_semantic_item(
                    "drag_int" if integer else "drag_float", f"{t(fdef.label)}: {new_val:g}", True, semantic_id,
                )
                if new_val != cur:
                    _edit_import_settings(
                        state,
                        fdef.key,
                        lambda settings, key=fdef.key, value=new_val: setattr(settings, key, value),
                        f"Set {t(fdef.label)}",
                    )

def _render_import_field_batch(
    ctx: InxGUIContext,
    state: _State,
    batch: _ImportSettingsBatch,
    fields: List[FieldDef],
) -> None:
    """Render common import fields with native mixed-value presentation."""
    from .inspector_utils import PROP_BOOL, PROP_ENUM, PROP_FLOAT, PROP_INT

    labels = [t(field.label) for field in fields]
    label_width = max_label_w(ctx, labels) if labels else 0.0
    descriptors = []
    definitions = []
    for field_def in fields:
        values = batch.values(field_def.key)
        current = values[0]
        descriptor = {
            "w": f"##batch_{field_def.key}",
            "n": t(field_def.label),
            "sid": f"asset.{state.category}.import.{field_def.key}",
            "mix": any(value != current for value in values[1:]),
        }
        if field_def.field_type is WidgetType.CHECKBOX:
            descriptor.update({"t": PROP_BOOL, "b": bool(current), "fl": True})
        elif field_def.field_type is WidgetType.COMBO:
            choices = list(field_def.combo_entries)
            choice_values = [choice[1] for choice in choices]
            try:
                current_index = choice_values.index(current)
            except ValueError:
                current_index = 0
            descriptor.update({
                "t": PROP_ENUM,
                "ei": current_index,
                "en": [t(label) if label.startswith("asset.") else label for label, _value in choices],
            })
        elif field_def.field_type is WidgetType.INT:
            descriptor.update({"t": PROP_INT, "i": int(current), "sp": field_def.float_speed})
            if field_def.float_range:
                descriptor.update({"mn": int(field_def.float_range[0]), "mx": int(field_def.float_range[1])})
        elif field_def.field_type is WidgetType.FLOAT:
            descriptor.update({"t": PROP_FLOAT, "f": float(current), "sp": field_def.float_speed})
            if field_def.float_range:
                descriptor.update({"mn": float(field_def.float_range[0]), "mx": float(field_def.float_range[1])})
        else:
            continue
        descriptors.append(descriptor)
        definitions.append(field_def)

    if batch.is_applying():
        ctx.begin_disabled(True)
    try:
        changes = ctx.render_property_batch(descriptors, label_width) if descriptors else {}
    finally:
        if batch.is_applying():
            ctx.end_disabled()
    for raw_index, raw_value in changes.items():
        field_def = definitions[int(raw_index)]
        value = raw_value
        if field_def.field_type is WidgetType.COMBO:
            choices = list(field_def.combo_entries)
            index = int(raw_value)
            if index < 0 or index >= len(choices):
                raise ValueError(f"invalid import setting choice for {field_def.key}")
            value = choices[index][1]
        elif field_def.field_type is WidgetType.INT:
            value = int(raw_value)
        elif field_def.field_type is WidgetType.FLOAT:
            value = float(raw_value)
        elif field_def.field_type is WidgetType.CHECKBOX:
            value = bool(raw_value)
        batch.apply_mutation(
            field_def.key,
            lambda settings, key=field_def.key, value=value: setattr(settings, key, value),
            f"Set {t(field_def.label)} on selected models",
        )

def _edit_import_settings(
    state: _State,
    edit_key: str,
    mutator: Callable[[Any], None],
    description: str,
    *,
    selection_after: Optional[Callable[[Any, Any, Any], Any]] = None,
) -> bool:
    """Apply one import draft edit through the global Action Journal."""
    controller = state.import_controller
    if controller is None or not state.document_id:
        return False

    return controller.apply_mutation(
        mutator,
        view_id="inspector",
        edit_key=edit_key,
        description=description,
        selection_after=selection_after,
    )

def _on_apply():
    if _state.settings is None or _state.exec_layer is None:
        return
    if not _state.document_id:
        return
    from infernux.engine.interaction import DocumentRegistry

    batch = _state.extra.get("import_batch")
    if isinstance(batch, _ImportSettingsBatch):
        batch.request_apply()
        return
    DocumentRegistry.instance().request_save(_state.document_id)

def _on_revert():
    batch = _state.extra.get("import_batch")
    if isinstance(batch, _ImportSettingsBatch):
        batch.request_revert()
        return
    if _state.document_id:
        from infernux.engine.interaction import DocumentRegistry

        DocumentRegistry.instance().request_discard(_state.document_id)
        return
    if _state.category == "texture" and _state.file_path:
        from .asset_resource_preview import invalidate_live_texture_preview
        invalidate_live_texture_preview(_state.file_path)
    _state.file_path = ""  # force full reload next frame

_model_mesh_preview_info = (None, None)

def _render_model_mesh_resource(ctx, panel, file_path):
    """Imported meshes are read-only children; import settings belong to the model."""
    global _model_mesh_preview_info
    from infernux.lib import AssetRegistry
    from infernux.lib._Infernux import split_model_mesh_reference
    source, node_path = split_model_mesh_reference(file_path)
    mesh = AssetRegistry.instance().load_mesh(source)
    if mesh is None:
        ctx.label(t("asset.failed_load").format(name=node_path[-1]))
        return
    key = (file_path, mesh.guid, mesh.generation)
    if _model_mesh_preview_info[0] != key:
        _model_mesh_preview_info = (key, mesh.create_model_node_copy(node_path))
    local = _model_mesh_preview_info[1]
    ctx.label(local.name)
    width = max(32.0, ctx.get_content_region_avail_width() - 8.0)
    render_resource_preview_rect(ctx, panel, file_path, width, min(width, 320.0),
                                 preserve_aspect=True, center=True)
    ctx.separator()
    for label, count in (("asset.mesh_vertices", local.vertex_count),
                         ("asset.mesh_indices", local.index_count),
                         ("asset.mesh_meshes", local.submesh_count)):
        ctx.label(f"{t(label)}: {count}")
    ctx.text_wrapped(" / ".join(node_path))

def _render_mesh_header(ctx: InxGUIContext, panel, state: _State):
    """Render mesh preview + mesh metadata in inspector header."""
    if isinstance(state.extra.get("import_batch"), _ImportSettingsBatch):
        return
    if state.extra.get("model_active_page") == "animation":
        return
    avail_w = max(32.0, ctx.get_content_region_avail_width() - 8.0)
    draw_h = min(max(avail_w, 120.0), 320.0)

    if not render_resource_preview_rect(ctx, panel, state.file_path, avail_w, draw_h,
                                        preview_size=int(draw_h),
                                        preserve_aspect=True,
                                        center=True):
        from .asset_resource_preview import render_preview_placeholder
        render_preview_placeholder(ctx, state.file_path, "model_3d", draw_h)
        ctx.separator()

def _model_page_fields(page: str):
    return [field for field in _categories["mesh"].editable_fields if field.page == page]

def _render_model_import_pages(ctx: InxGUIContext, panel, state: _State):
    batch = state.extra.get("import_batch")
    is_batch = isinstance(batch, _ImportSettingsBatch)
    # Authored engine meshes have no source rig or animation import policy.
    if os.path.splitext(state.file_path)[1].lower() == ".inxmesh":
        if not is_batch:
            _render_mesh_info(ctx, panel, state)
            _render_model_materials(ctx, state)
        _render_import_fields(ctx, _categories["mesh"], state, fields=[
            field for field in _model_page_fields("model")
            if field.key not in {"normal_mode", "tangent_mode", "normal_weighting", "tangent_algorithm"}
        ])
        return
    if not ctx.begin_tab_bar("##model_import_pages"):
        return
    first = not state.model_tabs_initialized
    state.model_tabs_initialized = True
    try:
        for page in ("model", "rig", "animation", "materials"):
            label = t(f"asset.model_page_{page}")
            opened = ctx.begin_tab_item(f"{label}##model_import_{page}", selected=first and page == "model")
            ctx.record_semantic_item("tab", label, True, f"asset.mesh.page.{page}")
            if not opened:
                continue
            try:
                state.extra["model_active_page"] = page
                transport = state.extra.get("model_animation_transport")
                if page != "animation" and transport is not None:
                    transport.playing = False
                    transport.last_time = None
                if page == "animation" and not is_batch:
                    from .model_animation_preview import render_model_animation_preview
                    render_model_animation_preview(ctx, panel, state,
                        json.loads((state.meta or {}).get("model_animations", "[]")))
                if page == "model" and not is_batch:
                    _render_mesh_info(ctx, panel, state)
                if page == "materials":
                    _render_import_fields(ctx, _categories["mesh"], state, fields=_model_page_fields(page))
                    if is_batch:
                        ctx.text_wrapped(t("asset.model_multi_source_specific"))
                    elif state.settings.material_import_mode == "none":
                        ctx.text_wrapped(t("asset.material_import_disabled"))
                    else:
                        _render_model_materials(ctx, state)
                else:
                    _render_import_fields(ctx, _categories["mesh"], state, fields=_model_page_fields(page))
                if page == "model":
                    ctx.text_wrapped(t("asset.basis_modes_hint"))
                    if state.settings.generate_colliders:
                        ctx.text_wrapped(t("asset.generate_colliders_hint"))
                if page == "animation" and is_batch:
                    ctx.text_wrapped(t("asset.model_multi_source_specific"))
                elif page == "animation":
                    _render_model_animation_clips(ctx, state)
                elif page == "rig" and not is_batch:
                    _render_model_rig_definition(ctx, state)
                if page in {"rig", "animation"} and not is_batch:
                    meta = state.meta or {}
                    count_key, names_key = (("bone_count", "bone_names_csv") if page == "rig"
                                            else ("animation_count", "animation_names_csv"))
                    ctx.text_wrapped(t(f"asset.model_source_{page}").format(count=meta.get(count_key, 0)))
                    names = meta.get(names_key, "")
                    if names:
                        ctx.text_wrapped(str(names))
                    ctx.text_wrapped(t(f"asset.model_{page}_scope"))
                    if state.settings.rig_type == "none":
                        ctx.text_wrapped(t("asset.model_rig_disabled"))
            finally:
                ctx.end_tab_item()
    finally:
        ctx.end_tab_bar()

def _render_model_rig_definition(ctx: InxGUIContext, state: _State) -> None:
    """Render source-node choices without turning names or paths into asset identity."""
    settings = state.settings
    meta = state.meta or {}
    nodes = json.loads(str(meta.get("skeleton_node_names", "[]")))
    if settings.skeleton_definition_mode == "copy":
        guid = ctx.text_input("Source Skeleton GUID##skeleton_definition_guid",
                              settings.skeleton_definition_guid, 32)
        if guid != settings.skeleton_definition_guid:
            _edit_import_settings(state, "skeleton_definition_guid",
                                  lambda value, guid=guid: setattr(value, "skeleton_definition_guid", guid),
                                  "Set Skeleton Definition Source")
        definition_id = ctx.text_input("Skeleton Subresource ID##skeleton_definition_id",
                                       settings.skeleton_definition_id, 1024)
        if definition_id != settings.skeleton_definition_id:
            _edit_import_settings(state, "skeleton_definition_id",
                                  lambda value, definition_id=definition_id:
                                      setattr(value, "skeleton_definition_id", definition_id),
                                  "Set Skeleton Definition ID")
    else:
        if nodes:
            choices = ["<Source Root>", *nodes]
            current = 0 if not settings.rig_root_node else (choices.index(settings.rig_root_node)
                                                             if settings.rig_root_node in choices else 0)
            new_index = ctx.combo("##rig_root_node", current, choices)
            if new_index != current:
                selected = "" if new_index == 0 else choices[new_index]
                _edit_import_settings(state, "rig_root_node",
                                      lambda value, selected=selected: setattr(value, "rig_root_node", selected),
                                      "Set Rig Root Node")
        for node in nodes:
            exposed = node in settings.exposed_bones
            checked = ctx.checkbox(f"Expose {node}##expose_rig_{node}", exposed)
            if checked != exposed:
                def _toggle(value, node=node, checked=checked):
                    current_nodes = list(value.exposed_bones)
                    if checked:
                        current_nodes.append(node)
                    else:
                        current_nodes.remove(node)
                    value.exposed_bones = current_nodes
                _edit_import_settings(state, "exposed_bones", _toggle, f"Toggle exposed bone {node}")
    if settings.rig_type == "humanoid":
        _render_humanoid_mapping(ctx, state, nodes)

_HUMANOID_BONES = (
    "hips", "spine", "chest", "upper_chest", "neck", "head",
    "left_shoulder", "left_upper_arm", "left_lower_arm", "left_hand",
    "right_shoulder", "right_upper_arm", "right_lower_arm", "right_hand",
    "left_upper_leg", "left_lower_leg", "left_foot", "left_toes",
    "right_upper_leg", "right_lower_leg", "right_foot", "right_toes",
)

def _render_humanoid_mapping(ctx: InxGUIContext, state: _State, nodes: list[str]) -> None:
    """Unity-style auto mapping with sparse, Pythonic explicit overrides."""
    ctx.separator()
    ctx.text_wrapped(t("asset.humanoid_mapping_hint"))
    report = json.loads(str((state.meta or {}).get("published_humanoid_rig", "{}")))
    resolved = report.get("mapping", {})
    choices = [t("asset.humanoid_auto"), *nodes]
    for slot in _HUMANOID_BONES:
        override = state.settings.humanoid_bone_overrides.get(slot)
        current = choices.index(override) if override in choices else 0
        suffix = f" ({resolved[slot]})" if not override and slot in resolved else ""
        new_index = ctx.combo(f"{slot}{suffix}##humanoid_{slot}", current, choices)
        if new_index != current:
            def set_override(settings, slot=slot, index=new_index):
                overrides = dict(settings.humanoid_bone_overrides)
                if index == 0:
                    overrides.pop(slot, None)
                else:
                    overrides[slot] = choices[index]
                settings.humanoid_bone_overrides = overrides
            _edit_import_settings(state, f"humanoid_bone_overrides.{slot}", set_override,
                                  f"Set Humanoid Bone {slot}")
    if report:
        status = t("asset.humanoid_valid") if report.get("valid") else t("asset.humanoid_invalid")
        ctx.text_wrapped(status)
        for issue in report.get("issues", []):
            ctx.text_wrapped(f"{issue.get('bone') or 'rig'}: {issue.get('detail', issue.get('code', ''))}")

def _render_model_animation_clips(ctx: InxGUIContext, state: _State):
    sources = json.loads((state.meta or {}).get("source_animations", "[]"))
    if not state.settings.custom_animation_clips:
        _render_model_animation_clip_extras(ctx, state)
        return
    ctx.text_wrapped(t("asset.animation_clips_hint"))
    names = [source["name"] for source in sources]

    def edit(identity, key, value):
        def mutate(settings):
            next(clip for clip in settings.animation_clips if clip["id"] == identity)[key] = value
        _edit_import_settings(state, f"animation_clips.{identity}.{key}", mutate, "Edit Imported Clip")

    for clip in tuple(state.settings.animation_clips):
        identity = clip["id"]
        ctx.separator()
        value = ctx.text_input(f"{t('asset.animclip3d_name')}##clip_name_{identity}", clip["name"], 256)
        ctx.record_semantic_item("text_input", clip["name"], True, f"asset.mesh.clip.{identity}.name")
        if value != clip["name"]:
            edit(identity, "name", value)
        index = names.index(clip["source_take"]) if clip["source_take"] in names else -1
        new_index = ctx.combo(f"{t('asset.animclip3d_take')}##clip_take_{identity}", index, names)
        ctx.record_semantic_item("combo", clip["source_take"], True, f"asset.mesh.clip.{identity}.source")
        if new_index != index and 0 <= new_index < len(names):
            edit(identity, "source_take", names[new_index])
        for key in ("start", "end"):
            value = ctx.drag_float(f"{t('asset.clip_' + key)}##clip_{key}_{identity}", float(clip[key]), .01, 0, 0)
            ctx.record_semantic_item("drag_float", key, True, f"asset.mesh.clip.{identity}.{key}")
            if value != clip[key]:
                edit(identity, key, value)
        clicked = ctx.button(f"{t('asset.clip_remove')}##remove_clip_{identity}")
        ctx.record_semantic_item("button", t('asset.clip_remove'), True, f"asset.mesh.clip.{identity}.remove")
        if clicked:
            def remove_clip(settings, key=identity):
                settings.animation_clips = [entry for entry in settings.animation_clips if entry["id"] != key]
                settings.animation_clip_extras = [entry for entry in settings.animation_clip_extras
                                                   if entry["clip_id"] != key]
            _edit_import_settings(state, "animation_clips", remove_clip, "Remove Imported Clip")
    timed_sources = [source for source in sources if source["duration"] > 0]
    if timed_sources:
        clicked = ctx.button(t("asset.clip_add") + "##add_imported_clip")
        ctx.record_semantic_item("button", t("asset.clip_add"), True, "asset.mesh.clip.add")
        if clicked:
            used = {clip["name"] for clip in state.settings.animation_clips}
            suffix = 1
            while f"Clip {suffix}" in used:
                suffix += 1
            clip = {"id": uuid.uuid4().hex, "name": f"Clip {suffix}", "source_take": timed_sources[0]["name"],
                    "start": 0.0, "end": float(timed_sources[0]["duration"])}
            _edit_import_settings(state, "animation_clips", lambda s: s.animation_clips.append(clip), "Add Imported Clip")
    _render_model_animation_clip_extras(ctx, state)

def _render_model_animation_clip_extras(ctx: InxGUIContext, state: _State):
    """Author import-owned curves/events/masks against stable published clip IDs."""
    published = json.loads((state.meta or {}).get("model_animations", "[]"))
    if not published:
        return
    ctx.separator()
    ctx.text_wrapped(t("asset.animation_clip_extras_hint"))

    def mutate_extra(clip_id, edit_key, description, callback):
        def mutate(settings):
            extra = next(item for item in settings.animation_clip_extras if item["clip_id"] == clip_id)
            callback(extra)
        _edit_import_settings(state, f"animation_clip_extras.{clip_id}.{edit_key}", mutate, description)

    for descriptor in published:
        clip_id = str(descriptor.get("id", ""))
        if not clip_id:
            continue
        extra = next((item for item in state.settings.animation_clip_extras
                      if item["clip_id"] == clip_id), None)
        ctx.label(str(descriptor.get("name") or clip_id))
        if extra is None:
            if ctx.button(f"{t('asset.animation_extras_add')}##extras_add_{clip_id}"):
                blank = {"clip_id": clip_id, "curves": [], "events": [], "bone_mask": []}
                _edit_import_settings(state, "animation_clip_extras", lambda s, item=blank:
                                      s.animation_clip_extras.append(item), "Add Animation Clip Extras")
            continue

        mask_text = ", ".join(extra["bone_mask"])
        next_mask = ctx.text_input(f"{t('asset.animation_bone_mask')}##mask_{clip_id}", mask_text, 4096)
        if next_mask != mask_text:
            bones = list(dict.fromkeys(part.strip() for part in next_mask.split(",") if part.strip()))
            mutate_extra(clip_id, "bone_mask", "Edit Animation Bone Mask",
                         lambda item, value=bones: item.__setitem__("bone_mask", value))

        for curve_index, curve in enumerate(tuple(extra["curves"])):
            curve_name = ctx.text_input(
                f"{t('asset.animation_curve_name')}##curve_name_{clip_id}_{curve_index}", curve["name"], 256)
            if curve_name and curve_name != curve["name"]:
                mutate_extra(clip_id, f"curves.{curve_index}.name", "Rename Animation Curve",
                             lambda item, i=curve_index, value=curve_name:
                             item["curves"][i].__setitem__("name", value))
            for key_index, key in enumerate(tuple(curve["keys"])):
                time = ctx.drag_float(
                    f"{t('asset.animation_key_time')}##curve_time_{clip_id}_{curve_index}_{key_index}",
                    float(key["time_normalized"]), .005, 0.0, 1.0)
                value = ctx.drag_float(
                    f"{t('asset.animation_key_value')}##curve_value_{clip_id}_{curve_index}_{key_index}",
                    float(key["value"]), .01, 0.0, 0.0)
                if time != key["time_normalized"] or value != key["value"]:
                    def edit_key(item, ci=curve_index, ki=key_index, ti=time, va=value):
                        item["curves"][ci]["keys"][ki] = {"time_normalized": ti, "value": va}
                        item["curves"][ci]["keys"].sort(key=lambda entry: entry["time_normalized"])
                    mutate_extra(clip_id, f"curves.{curve_index}.keys.{key_index}",
                                 "Edit Animation Curve Key", edit_key)
            if ctx.button(f"{t('asset.animation_curve_remove')}##curve_remove_{clip_id}_{curve_index}"):
                mutate_extra(clip_id, f"curves.{curve_index}", "Remove Animation Curve",
                             lambda item, i=curve_index: item["curves"].pop(i))
        if ctx.button(f"{t('asset.animation_curve_add')}##curve_add_{clip_id}"):
            used = {curve["name"] for curve in extra["curves"]}
            suffix = 1
            while f"Curve {suffix}" in used:
                suffix += 1
            curve = {"name": f"Curve {suffix}", "keys": [
                {"time_normalized": 0.0, "value": 0.0}, {"time_normalized": 1.0, "value": 1.0}]}
            mutate_extra(clip_id, "curves", "Add Animation Curve",
                         lambda item, value=curve: item["curves"].append(value))

        for event_index, event in enumerate(tuple(extra["events"])):
            time = ctx.drag_float(
                f"{t('asset.animation_event_time')}##event_time_{clip_id}_{event_index}",
                float(event["time_normalized"]), .005, 0.0, 1.0)
            function = ctx.text_input(
                f"{t('asset.animation_event_function')}##event_fn_{clip_id}_{event_index}",
                event["function"], 256)
            string_arg = ctx.text_input(
                f"{t('asset.animation_event_string')}##event_string_{clip_id}_{event_index}",
                event["string_arg"], 512)
            number_arg = ctx.drag_float(
                f"{t('asset.animation_event_number')}##event_number_{clip_id}_{event_index}",
                float(event["number_arg"]), .01, 0.0, 0.0)
            if function and (time, function, string_arg, number_arg) != (
                    event["time_normalized"], event["function"], event["string_arg"], event["number_arg"]):
                def edit_event(item, i=event_index, ti=time, fn=function, text=string_arg, number=number_arg):
                    item["events"][i] = {"time_normalized": ti, "function": fn,
                                         "string_arg": text, "number_arg": number}
                    item["events"].sort(key=lambda entry: entry["time_normalized"])
                mutate_extra(clip_id, f"events.{event_index}", "Edit Animation Event", edit_event)
            if ctx.button(f"{t('asset.animation_event_remove')}##event_remove_{clip_id}_{event_index}"):
                mutate_extra(clip_id, f"events.{event_index}", "Remove Animation Event",
                             lambda item, i=event_index: item["events"].pop(i))
        if ctx.button(f"{t('asset.animation_event_add')}##event_add_{clip_id}"):
            event = {"time_normalized": 0.5, "function": "on_animation_event",
                     "string_arg": "", "number_arg": 0.0}
            mutate_extra(clip_id, "events", "Add Animation Event",
                         lambda item, value=event: item["events"].append(value))
        if ctx.button(f"{t('asset.animation_extras_remove')}##extras_remove_{clip_id}"):
            _edit_import_settings(state, "animation_clip_extras", lambda s, identity=clip_id: setattr(
                s, "animation_clip_extras", [item for item in s.animation_clip_extras
                                              if item["clip_id"] != identity]),
                                  "Remove Animation Clip Extras")
        ctx.separator()

def _render_model_material_search(ctx, state, mesh, slot_data, set_remap):
    from infernux.core.assets import AssetManager
    from infernux.engine.interaction import asset_reference_catalog
    from .model_material_search import find_material_candidates

    database = AssetManager._asset_database
    stamp = (mesh.generation, database.query_generation)
    search = state.extra.setdefault("model_material_search", {})
    if search.get("stamp") != stamp:
        search.pop("results", None)
        search["stamp"] = stamp
    for key, choices in (("scope", ("local", "upwards", "project")),
                         ("naming", ("material", "model_material"))):
        index = search.get(key, 0)
        labels = [t(f"asset.material_search_{choice}") for choice in choices]
        field_label(ctx, t("asset.material_search_" + key))
        value = ctx.combo(f"##material_search_{key}", index, labels)
        ctx.record_semantic_item("combo", labels[value], True, f"asset.mesh.material.search.{key}")
        if value != index:
            search[key] = value
            search.pop("results", None)
    label = t("asset.material_search")
    clicked = ctx.button(label + "##model_material_search")
    ctx.record_semantic_item("button", label, True, "asset.mesh.material.search")
    if clicked:
        paths = [path for _, path in asset_reference_catalog.items("Material", "")]
        candidates = find_material_candidates(
            state.file_path, slot_data, paths, database.assets_root,
            scope=("local", "upwards", "project")[search.get("scope", 0)],
            naming=("material", "model_material")[search.get("naming", 0)],
        )
        search["results"] = {
            source: [(path, AssetManager._get_guid_from_path(path)) for path in matches]
            for source, matches in candidates.items()
        }
    if "results" not in search:
        return
    ctx.text_wrapped(t("asset.material_search_hint"))
    for source, matches in search["results"].items():
        ctx.label(source.removeprefix("material/"))
        if not matches:
            ctx.text_wrapped(t("asset.material_search_empty"))
        elif len(matches) > 1:
            ctx.text_wrapped(t("asset.material_search_ambiguous"))
        for path, guid in matches:
            ctx.text_wrapped(relative_path(path, database.assets_root))
            label = t("asset.material_search_use")
            clicked = ctx.button(f"{label}##material_search_{source}_{guid}")
            ctx.record_semantic_item("button", label, True, f"asset.mesh.material.search.use.{source}.{guid}")
            if clicked:
                set_remap(source, guid)
    ctx.separator()

def _model_material_diagnostic_messages(meta) -> tuple[str, ...]:
    diagnostics = json.loads((meta or {}).get("model_material_diagnostics", "[]"))
    return tuple(
        t(f"asset.model_material_diagnostic_{diagnostic['code']}").format(
            material=diagnostic["material"], property=diagnostic["property"], detail=diagnostic["detail"])
        for diagnostic in diagnostics
    )

def _render_model_materials(ctx: InxGUIContext, state: _State):
    from infernux.lib import AssetRegistry
    from .inspector_utils import render_compact_section_header
    from ._inspector_references import render_asset_reference_field, _resolve_guid_and_path
    from infernux.core.assets import AssetManager

    if not render_compact_section_header(ctx, t("asset.mesh_materials"), level="secondary"):
        return
    mesh = AssetRegistry.instance().load_mesh(state.file_path)
    if mesh is None:
        return
    diagnostic_messages = _model_material_diagnostic_messages(state.meta)
    if diagnostic_messages:
        ctx.push_style_color(ImGuiCol.Text, *Theme.WARNING_TEXT)
        ctx.label(t("asset.model_material_import_report"))
        ctx.pop_style_color(1)
        for index, message in enumerate(diagnostic_messages):
            ctx.text_wrapped(message)
            ctx.record_semantic_item("label", message, True, f"asset.mesh.material.diagnostic.{index}")
        ctx.separator()
    slot_data = mesh.get_material_slot_data()
    if not slot_data:
        ctx.text_wrapped(t("asset.material_import_apply_required"))
        return

    def set_remap(source_id, guid):
        def mutate(settings):
            if guid:
                settings.material_remaps[source_id] = guid
            else:
                settings.material_remaps.pop(source_id, None)
        _edit_import_settings(state, f"material_remaps.{source_id}", mutate, "Remap Model Material")

    if os.path.splitext(state.file_path)[1].lower() != ".inxmesh":
        _render_model_material_search(ctx, state, mesh, slot_data, set_remap)

    for slot, name in enumerate(mesh.material_slot_names):
        ctx.label(f"{slot}: {name}")
        ctx.same_line()
        label = t("asset.mesh_extract_material")
        clicked = ctx.button(f"{label}##model_material_{slot}")
        ctx.record_semantic_item("button", label, True, f"asset.mesh.material.extract.{slot}")
        if clicked:
            _request_model_material_extraction(state, mesh, slot)
        if os.path.splitext(state.file_path)[1].lower() == ".inxmesh":
            continue
        source_id = slot_data[slot]["source_id"] if slot < len(slot_data) else ""
        if not source_id:
            ctx.text_wrapped(t("asset.material_remap_unavailable"))
            continue
        guid = state.settings.material_remaps.get(source_id, "")
        path = (AssetManager._get_path_from_guid(guid) or "") if guid else ""
        render_asset_reference_field(
            ctx, f"##model_material_remap_{slot}", os.path.basename(path) or guid or t("asset.none"),
            "Material", asset_type="Material", has_value=bool(guid), ping_path=path or None,
            reference_value={"asset_type": "Material", "guid": guid, "path_hint": path},
            on_assign=lambda payload, key=source_id: set_remap(key, _resolve_guid_and_path(payload)[0]),
            on_clear=lambda key=source_id: set_remap(key, ""),
            semantic_id=f"asset.mesh.material.remap.{slot}",
        )
    # Keep removed/renamed source mappings visible so authors can clear them
    # before Apply; they must not be silently attached to a different material.
    available = {data["source_id"] for data in slot_data}
    for source_id in tuple(state.settings.material_remaps):
        if source_id not in available:
            ctx.text_wrapped(t("asset.material_remap_missing").format(source=source_id))
            if ctx.button(f"{t('asset.material_remap_remove')}##{source_id}"):
                set_remap(source_id, "")
    ctx.separator()

def _request_model_material_extraction(state: _State, mesh, slot: int):
    from infernux.engine.interaction import EditorInteractionCore
    from .asset_save_dialog import AssetSaveAsDialog

    service = EditorInteractionCore.instance().project_assets
    # Capture the current imported material, not a slot index that could refer
    # to a different material after reimport while the Save As dialog is open.
    material = mesh.create_material_copy(slot)
    dialog = state.extra.get("material_save_dialog")
    if dialog is None:
        dialog = AssetSaveAsDialog("asset.mesh.material", "material", owner_id="inspector")
        state.extra["material_save_dialog"] = dialog
    default_name = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in material.name)
    dialog.request(
        title=t("asset.mesh_extract_material"), extension="mat",
        default_name=default_name.rstrip(" .") or f"Material_{slot}",
        project_root=service.project_root,
        save_callback=lambda path: bool(service.save_material_copy(material, path)),
    )

def _render_prefab_preview(ctx: InxGUIContext, panel, state: _State):
    """Render prefab preview via standalone resource preview module."""
    avail_w = max(32.0, ctx.get_content_region_avail_width() - 8.0)
    draw_h = min(max(avail_w, 140.0), 360.0)

    if not render_resource_preview_rect(ctx, panel, state.file_path, avail_w, draw_h,
                                        preview_size=int(draw_h),
                                        preserve_aspect=True,
                                        center=True):
        from .asset_resource_preview import render_preview_placeholder
        render_preview_placeholder(ctx, state.file_path, "prefab", draw_h)
    ctx.separator()

def _render_mesh_info(ctx: InxGUIContext, panel, state: _State):
    """Render mesh metadata summary (vertex count, submesh count, etc.)."""
    meta = state.meta
    if not meta:
        return

    from .inspector_utils import render_compact_section_header

    if render_compact_section_header(ctx, t("asset.mesh_info"), level="secondary"):
        labels = [
            t("asset.mesh_file"),
            t("asset.mesh_meshes"),
            t("asset.mesh_vertices"),
            t("asset.mesh_indices"),
            t("asset.source_unit_scale"),
            t("asset.effective_scale"),
            t("asset.mesh_material_slots"),
            t("asset.mesh_bones"),
            t("asset.mesh_anims"),
        ]
        lw = max_label_w(ctx, labels)

        filename = os.path.basename(state.file_path)
        ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
        field_label(ctx, t("asset.mesh_file"), lw)
        ctx.label(filename)
        ctx.pop_style_color(1)

        mesh_count = meta.get("mesh_count", "?")
        vertex_count = meta.get("vertex_count", "?")
        index_count = meta.get("index_count", "?")
        source_unit_scale = meta.get("source_unit_scale", "?")
        effective_scale = meta.get("effective_scale", "?")
        mat_slots = meta.get("material_slot_count", "?")
        mat_names = meta.get("material_slots", "")
        bone_count = meta.get("bone_count", "?")
        bone_names = meta.get("bone_names_csv", "")
        anim_count = meta.get("animation_count", "?")
        anim_names = meta.get("animation_names_csv", "")

        ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
        field_label(ctx, t("asset.mesh_meshes"), lw)
        ctx.label(str(mesh_count))
        field_label(ctx, t("asset.mesh_vertices"), lw)
        ctx.label(str(vertex_count))
        field_label(ctx, t("asset.mesh_indices"), lw)
        ctx.label(str(index_count))
        field_label(ctx, t("asset.source_unit_scale"), lw)
        ctx.label(str(source_unit_scale))
        field_label(ctx, t("asset.effective_scale"), lw)
        ctx.label(str(effective_scale))
        field_label(ctx, t("asset.mesh_material_slots"), lw)
        ctx.label(str(mat_slots))
        if mat_names:
            field_label(ctx, t("asset.mesh_materials"), lw)
            ctx.label(str(mat_names))

        field_label(ctx, t("asset.mesh_bones"), lw)
        ctx.label(str(bone_count))
        if bone_names:
            field_label(ctx, t("asset.mesh_bone_names"), lw)
            ctx.label(str(bone_names))

        field_label(ctx, t("asset.mesh_anims"), lw)
        ctx.label(str(anim_count))
        if anim_names:
            field_label(ctx, t("asset.mesh_anim_names"), lw)
            ctx.label(str(anim_names))
        ctx.pop_style_color(1)

    ctx.separator()

class _SpriteEditorState:
    """Persistent state for the sprite slice editor (one at a time)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.file_path: str = ""
        self.tex_w: int = 0
        self.tex_h: int = 0
        self.texture_id: int = 0
        self.slice_rows: int = 1
        self.slice_cols: int = 1
        self.drag_edge: str = ""  # "", "left", "right", "top", "bottom"
        self.drag_frame_id: str = ""
        self.zoom: float = 0.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.view_initialized: bool = False
        self.pan_drag_button: int = -1
        self.drag_left: float = 0.0
        self.drag_right: float = 0.0
        self.drag_top: float = 0.0
        self.drag_bottom: float = 0.0

_sprite_state = _SpriteEditorState()


def _selected_sprite_frame_index(
    state: _State,
    settings: TextureImportSettings,
) -> int:
    from infernux.engine.interaction import (
        SelectionDomain,
        SelectionService,
    )

    asset_guid = str((state.meta or {}).get("guid", "") or "").strip()
    primary = SelectionService.instance().snapshot.primary
    if (
        not asset_guid
        or primary is None
        or primary.domain is not SelectionDomain.ASSET_SUBRESOURCE
        or primary.sub_kind != "sprite_frame"
        or primary.document_id.casefold() != asset_guid.casefold()
    ):
        return -1
    index = next(
        (
            index
            for index, frame in enumerate(settings.sprite_frames)
            if frame.stable_id == primary.target_id
        ),
        -1,
    )
    if index < 0:
        selection = SelectionService.instance()
        selection.apply_snapshot(
            _sprite_selection_after(
                state,
                settings,
                selection.snapshot,
            ),
            reason="sprite_frame_removed",
            record_history=False,
        )
    return index

def _sprite_selection_after(
    state: _State,
    settings: TextureImportSettings,
    before,
):
    from infernux.engine.interaction import (
        SelectionDomain,
        SelectionService,
        SelectionTarget,
    )

    asset_guid = str((state.meta or {}).get("guid", "") or "").strip()
    if not asset_guid:
        return before
    valid_ids = {frame.stable_id for frame in settings.sprite_frames}

    def is_valid(target) -> bool:
        return not (
            target.domain is SelectionDomain.ASSET_SUBRESOURCE
            and target.sub_kind == "sprite_frame"
            and target.document_id.casefold() == asset_guid.casefold()
            and target.target_id not in valid_ids
        )

    return SelectionService.reconciled_snapshot(
        before,
        is_valid,
        fallback=SelectionTarget.asset(asset_guid),
        fallback_owner_id="inspector",
    )

def _select_sprite_frame(state: _State, frame: Optional[SpriteFrame]) -> None:
    from infernux.engine.interaction import SelectionService, SelectionTarget

    asset_guid = str((state.meta or {}).get("guid", "") or "").strip()
    if not asset_guid:
        return
    selection = SelectionService.instance()
    if frame is None:
        target = SelectionTarget.asset(asset_guid)
        reason = "sprite_frame_deselect"
    else:
        target = SelectionTarget.asset_subresource(
            asset_guid,
            frame.stable_id,
            sub_kind="sprite_frame",
        )
        reason = "sprite_frame_select"
    selection.select(
        target,
        owner_id="inspector",
        reason=reason,
        record_history=True,
    )

def _ensure_sprite_texture(state: _State) -> bool:
    """Query the current descriptor without resetting the slice editing state."""
    from .editor_services import EditorServices

    native = EditorServices.instance().native_engine
    if native is None:
        return False
    ss = _sprite_state
    if ss.file_path != state.file_path:
        ss.reset()
        ss.file_path = state.file_path

    settings: TextureImportSettings = state.settings
    filter_tag = settings.filter_mode.name
    srgb_tag = "srgb" if settings.srgb else "linear"
    norm_path = resolved_path(state.file_path)
    stamp = texture_stamp(norm_path, "sprite_edit_preview", filter_tag, srgb_tag)
    resource_key = f"spriteedit|sprite_preview|{srgb_tag}_{filter_tag}|{norm_path}"
    tex_id, width, height = query_or_schedule_texture(
        native, resource_key, norm_path, stamp,
        nearest=settings.filter_mode == FilterMode.POINT,
        srgb=settings.srgb,
    )
    ss.texture_id = tex_id
    meta = state.meta or {}
    ss.tex_w = int(meta.get("width", width))
    ss.tex_h = int(meta.get("height", height))
    return ss.tex_w > 0 and ss.tex_h > 0

def _render_sprite_body(ctx: InxGUIContext, panel, state: _State):
    """Render the full SPRITE-mode inspector: import fields + slice editor."""
    from .inspector_utils import render_compact_section_header

    settings: TextureImportSettings = state.settings

    # Standard import fields (same as generic texture)
    cat_def = _categories.get("texture")
    if cat_def and cat_def.editable_fields:
        _render_import_fields(ctx, cat_def, state)

    # Sprite slice editor
    if not isinstance(settings, TextureImportSettings):
        return
    if settings.texture_type != TextureType.SPRITE:
        return

    ctx.separator()
    if not render_compact_section_header(ctx, t("sprite.slice_editor")):
        return

    if not _ensure_sprite_texture(state):
        ctx.push_style_color(ImGuiCol.Text, *Theme.WARNING_TEXT)
        ctx.label(t("sprite.cannot_load"))
        ctx.pop_style_color(1)
        return

    ss = _sprite_state

    # Derive rows/cols from existing sprite_frames when the UI state is at
    # the default 1×1 (e.g. first load of a previously-sliced texture).
    if ss.slice_rows == 1 and ss.slice_cols == 1 and settings.sprite_frames:
        frames = settings.sprite_frames
        tex_w = ss.tex_w if ss.tex_w > 0 else max((f.x + f.w for f in frames), default=0)
        tex_h = ss.tex_h if ss.tex_h > 0 else max((f.y + f.h for f in frames), default=0)
        if tex_w > 0 and tex_h > 0:
            v_divs, h_divs = _collect_dividers(settings, tex_w, tex_h)
            ss.slice_rows = max(1, len(h_divs) + 1)
            ss.slice_cols = max(1, len(v_divs) + 1)

    labels = [t("sprite.image_size"), t("sprite.rows"), t("sprite.cols")]
    lw = max_label_w(ctx, labels)

    # Image dimensions (read-only)
    field_label(ctx, t("sprite.image_size"), lw)
    ctx.label(f"{ss.tex_w} x {ss.tex_h}")

    # Auto-slice controls
    field_label(ctx, t("sprite.rows"), lw)
    ctx.set_next_item_width(120)
    ss.slice_rows = max(1, ctx.drag_int("##sprite_rows", ss.slice_rows, 1.0, 0, 0))
    ctx.record_semantic_item(
        "drag_int", f"{t('sprite.rows')}: {ss.slice_rows}", True,
        "asset.texture.sprite.rows",
    )

    field_label(ctx, t("sprite.cols"), lw)
    ctx.set_next_item_width(120)
    ss.slice_cols = max(1, ctx.drag_int("##sprite_cols", ss.slice_cols, 1.0, 0, 0))
    ctx.record_semantic_item(
        "drag_int", f"{t('sprite.cols')}: {ss.slice_cols}", True,
        "asset.texture.sprite.columns",
    )

    valid_grid = _valid_sprite_grid(ss)
    if not valid_grid:
        ctx.push_style_color(ImGuiCol.Text, *Theme.WARNING_TEXT)
        ctx.text_wrapped(t("sprite.invalid_grid").format(width=ss.tex_w, height=ss.tex_h))
        ctx.pop_style_color(1)
    ctx.begin_disabled(not valid_grid)
    ctx.button(t("sprite.auto_slice"), lambda: _auto_slice_and_save(state, ss))
    ctx.record_semantic_item(
        "button", t("sprite.auto_slice"), valid_grid, "asset.texture.sprite.auto_slice",
    )
    ctx.end_disabled()
    ctx.dummy(0, 4)

    # Visual preview with divider lines
    _render_sprite_preview(ctx, settings, ss, state)

def _valid_sprite_grid(ss: _SpriteEditorState) -> bool:
    return 1 <= ss.slice_rows <= ss.tex_h and 1 <= ss.slice_cols <= ss.tex_w

def _auto_slice(settings: TextureImportSettings, ss: _SpriteEditorState):
    """Generate uniform sprite_frames from rows × cols grid."""
    rows, cols = ss.slice_rows, ss.slice_cols
    if not _valid_sprite_grid(ss):
        raise ValueError("Sprite grid must have at least one pixel in every row and column")
    existing = {
        (frame.x, frame.y, frame.w, frame.h): frame
        for frame in settings.sprite_frames
    }
    frames = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x0, x1 = c * ss.tex_w // cols, (c + 1) * ss.tex_w // cols
            y0, y1 = r * ss.tex_h // rows, (r + 1) * ss.tex_h // rows
            rect = (x0, y0, x1 - x0, y1 - y0)
            previous = existing.get(rect)
            frames.append(
                SpriteFrame(
                    stable_id=(previous.stable_id if previous else uuid.uuid4().hex),
                    name=(previous.name if previous else f"frame_{idx}"),
                    x=rect[0],
                    y=rect[1],
                    w=rect[2],
                    h=rect[3],
                    pivot_x=(previous.pivot_x if previous else 0.5),
                    pivot_y=(previous.pivot_y if previous else 0.5),
                )
            )
            idx += 1
    settings.sprite_frames = frames

def _auto_slice_and_save(state: _State, ss: _SpriteEditorState):
    settings = state.settings
    if not isinstance(settings, TextureImportSettings) or not _valid_sprite_grid(ss):
        return False
    if _edit_import_settings(
        state,
        "sprite_frames.auto_slice",
        lambda draft: _auto_slice(draft, ss),
        "Auto Slice Sprite",
        selection_after=lambda _old, new, before: _sprite_selection_after(
            state,
            new,
            before,
        ),
    ):
        _auto_save_sprite(state)

def _auto_save_sprite(state: _State):
    """Persist the current sprite import-settings document."""
    if not state.document_id:
        return False
    from infernux.engine.interaction import DocumentRegistry

    return DocumentRegistry.instance().request_save(state.document_id).accepted

def _collect_dividers(settings: TextureImportSettings,
                      tex_w: int, tex_h: int):
    """Extract unique vertical (X) and horizontal (Y) divider positions
    from sprite_frames, excluding image edges (0 and max)."""
    v_set: set[int] = set()
    h_set: set[int] = set()
    for f in settings.sprite_frames:
        v_set.add(f.x)
        v_set.add(f.x + f.w)
        h_set.add(f.y)
        h_set.add(f.y + f.h)
    # Remove image boundary values — they are implicit
    v_set.discard(0)
    v_set.discard(tex_w)
    h_set.discard(0)
    h_set.discard(tex_h)
    return sorted(v_set), sorted(h_set)

def _fit_sprite_zoom(tex_w: int, tex_h: int, canvas_w: float, canvas_h: float) -> float:
    if tex_w <= 0 or tex_h <= 0 or canvas_w <= 0.0 or canvas_h <= 0.0:
        return 1.0
    return max(min(canvas_w / float(tex_w), canvas_h / float(tex_h)), 0.01)

def _clamp_sprite_pan(ss: _SpriteEditorState, canvas_w: float, canvas_h: float) -> None:
    image_w = ss.tex_w * ss.zoom
    image_h = ss.tex_h * ss.zoom

    if image_w <= canvas_w:
        ss.pan_x = (canvas_w - image_w) * 0.5
    else:
        ss.pan_x = max(canvas_w - image_w, min(0.0, ss.pan_x))

    if image_h <= canvas_h:
        ss.pan_y = (canvas_h - image_h) * 0.5
    else:
        ss.pan_y = max(canvas_h - image_h, min(0.0, ss.pan_y))

def _hit_test_sprite_frame_edge(frame: SpriteFrame, tex_x: float, tex_y: float,
                                threshold_tex: float) -> str:
    left = float(frame.x)
    right = float(frame.x + frame.w)
    top = float(frame.y)
    bottom = float(frame.y + frame.h)

    candidates: list[tuple[str, float]] = []
    if top - threshold_tex <= tex_y <= bottom + threshold_tex:
        dl = abs(tex_x - left)
        dr = abs(tex_x - right)
        if dl <= threshold_tex:
            candidates.append(("left", dl))
        if dr <= threshold_tex:
            candidates.append(("right", dr))
    if left - threshold_tex <= tex_x <= right + threshold_tex:
        dt = abs(tex_y - top)
        db = abs(tex_y - bottom)
        if dt <= threshold_tex:
            candidates.append(("top", dt))
        if db <= threshold_tex:
            candidates.append(("bottom", db))

    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[1])
    return candidates[0][0]

def _frame_contains_point(frame: SpriteFrame, tex_x: float, tex_y: float) -> bool:
    return (frame.x <= tex_x <= frame.x + frame.w
            and frame.y <= tex_y <= frame.y + frame.h)

def _begin_frame_edge_drag(ss: _SpriteEditorState,
                           frame: SpriteFrame, edge: str) -> None:
    ss.drag_frame_id = frame.stable_id
    ss.drag_edge = edge
    ss.drag_left = float(frame.x)
    ss.drag_right = float(frame.x + frame.w)
    ss.drag_top = float(frame.y)
    ss.drag_bottom = float(frame.y + frame.h)

def _commit_frame_edge_drag(ss: _SpriteEditorState, frame: SpriteFrame,
                            tex_w: int, tex_h: int) -> None:
    min_size = 1
    left = max(0, min(int(round(ss.drag_left)), tex_w - min_size))
    right = min(tex_w, max(int(round(ss.drag_right)), left + min_size))
    top = max(0, min(int(round(ss.drag_top)), tex_h - min_size))
    bottom = min(tex_h, max(int(round(ss.drag_bottom)), top + min_size))
    frame.x = left
    frame.y = top
    frame.w = max(min_size, right - left)
    frame.h = max(min_size, bottom - top)

def _apply_frame_edge_drag_preview(ss: _SpriteEditorState, tex_x: float, tex_y: float,
                                   tex_w: int, tex_h: int) -> None:
    min_size = 1.0
    snapped_x = float(max(0, min(tex_w, int(round(tex_x)))))
    snapped_y = float(max(0, min(tex_h, int(round(tex_y)))))
    if ss.drag_edge == "left":
        ss.drag_left = max(0.0, min(snapped_x, ss.drag_right - min_size))
    elif ss.drag_edge == "right":
        ss.drag_right = min(float(tex_w), max(snapped_x, ss.drag_left + min_size))
    elif ss.drag_edge == "top":
        ss.drag_top = max(0.0, min(snapped_y, ss.drag_bottom - min_size))
    elif ss.drag_edge == "bottom":
        ss.drag_bottom = min(float(tex_h), max(snapped_y, ss.drag_top + min_size))

def _render_sprite_preview(ctx: InxGUIContext, settings: TextureImportSettings,
                           ss: _SpriteEditorState, state: _State):
    """Draw a zoomable sprite viewport with per-frame edge editing."""
    avail_w = max(ctx.get_content_region_avail_width() - 8.0, 32.0)
    if avail_w < 32.0 or ss.tex_w <= 0 or ss.tex_h <= 0:
        return

    selected_frame = _selected_sprite_frame_index(state, settings)

    canvas_h = min(max(320.0, avail_w * 0.6), 720.0)
    fit_zoom_hint = _fit_sprite_zoom(ss.tex_w, ss.tex_h, avail_w, canvas_h)

    if ctx.button(f"{t('sprite.fit_view')}##sprite_fit_view"):
        ss.view_initialized = False
    selected_label = t("sprite.preview_none")
    if 0 <= selected_frame < len(settings.sprite_frames):
        selected_label = f"#{selected_frame}"
    shown_zoom = ss.zoom if ss.zoom > 0.0 else fit_zoom_hint
    ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
    ctx.text_wrapped(t("sprite.preview_status").format(
        zoom=f"{shown_zoom:.2f}",
        selected=selected_label,
    ))
    ctx.pop_style_color(1)

    visible = ctx.begin_child("##sprite_zoom_canvas", 0, canvas_h, True)
    try:
        if not visible:
            return
        canvas_w = max(ctx.get_content_region_avail_width(), 8.0)
        canvas_h_inner = max(ctx.get_content_region_avail_height(), 8.0)
        ctx.invisible_button("##sprite_canvas_hit", canvas_w, canvas_h_inner)
        view_min_x = ctx.get_item_rect_min_x()
        view_min_y = ctx.get_item_rect_min_y()
        view_max_x = ctx.get_item_rect_max_x()
        view_max_y = ctx.get_item_rect_max_y()
        hovered = ctx.is_item_hovered()

        fit_zoom = _fit_sprite_zoom(ss.tex_w, ss.tex_h, canvas_w, canvas_h_inner)
        if not ss.view_initialized or ss.zoom <= 0.0:
            ss.zoom = fit_zoom
            ss.pan_x = (canvas_w - ss.tex_w * ss.zoom) * 0.5
            ss.pan_y = (canvas_h_inner - ss.tex_h * ss.zoom) * 0.5
            ss.view_initialized = True

        ss.zoom = max(ss.zoom, fit_zoom)
        _clamp_sprite_pan(ss, canvas_w, canvas_h_inner)

        if ss.pan_drag_button >= 0:
            if ctx.is_mouse_button_down(ss.pan_drag_button):
                dx = ctx.get_mouse_drag_delta_x(ss.pan_drag_button)
                dy = ctx.get_mouse_drag_delta_y(ss.pan_drag_button)
                ss.pan_x += dx
                ss.pan_y += dy
                _clamp_sprite_pan(ss, canvas_w, canvas_h_inner)
                ctx.reset_mouse_drag_delta(ss.pan_drag_button)
            else:
                ss.pan_drag_button = -1

        ctx.draw_filled_rect(view_min_x, view_min_y, view_max_x, view_max_y,
                             0.035, 0.035, 0.04, 1.0)

        img_min_x = view_min_x + ss.pan_x
        img_min_y = view_min_y + ss.pan_y
        img_max_x = img_min_x + ss.tex_w * ss.zoom
        img_max_y = img_min_y + ss.tex_h * ss.zoom

        ctx.draw_rect(view_min_x, view_min_y, view_max_x, view_max_y,
                      1.0, 1.0, 1.0, 0.18, 1.0)

        hovered_frame = -1
        hovered_edge = ""
        tex_x = 0.0
        tex_y = 0.0
        threshold_tex = 4.0 / max(ss.zoom, 0.001)

        if hovered:
            local_mx = ctx.get_mouse_pos_x() - view_min_x
            local_my = ctx.get_mouse_pos_y() - view_min_y
            ctrl_down = (ctx.is_key_down(KEY_LEFT_CTRL)
                         or ctx.is_key_down(KEY_RIGHT_CTRL))

            if ctrl_down and abs(ctx.get_mouse_wheel_delta()) > 0.01:
                old_zoom = ss.zoom
                anchor_x = (local_mx - ss.pan_x) / max(old_zoom, 0.001)
                anchor_y = (local_my - ss.pan_y) / max(old_zoom, 0.001)
                new_zoom = ss.zoom * pow(1.08, ctx.get_mouse_wheel_delta())
                ss.zoom = max(fit_zoom, min(new_zoom, max(fit_zoom * 128.0, 128.0)))
                ss.pan_x = local_mx - anchor_x * ss.zoom
                ss.pan_y = local_my - anchor_y * ss.zoom
                _clamp_sprite_pan(ss, canvas_w, canvas_h_inner)
                img_min_x = view_min_x + ss.pan_x
                img_min_y = view_min_y + ss.pan_y
                img_max_x = img_min_x + ss.tex_w * ss.zoom
                img_max_y = img_min_y + ss.tex_h * ss.zoom

            tex_x = (ctx.get_mouse_pos_x() - img_min_x) / max(ss.zoom, 0.001)
            tex_y = (ctx.get_mouse_pos_y() - img_min_y) / max(ss.zoom, 0.001)

            if 0.0 <= tex_x <= ss.tex_w and 0.0 <= tex_y <= ss.tex_h:
                indices = list(range(len(settings.sprite_frames) - 1, -1, -1))
                if 0 <= selected_frame < len(settings.sprite_frames):
                    indices = [selected_frame] + [i for i in indices if i != selected_frame]

                for idx in indices:
                    edge = _hit_test_sprite_frame_edge(settings.sprite_frames[idx], tex_x, tex_y, threshold_tex)
                    if edge:
                        hovered_frame = idx
                        hovered_edge = edge
                        break

                if hovered_frame < 0:
                    for idx in indices:
                        if _frame_contains_point(settings.sprite_frames[idx], tex_x, tex_y):
                            hovered_frame = idx
                            break

            if hovered_edge in {"left", "right"}:
                ctx.set_mouse_cursor(4)
            elif hovered_edge in {"top", "bottom"}:
                ctx.set_mouse_cursor(3)
            elif ss.pan_drag_button >= 0:
                ctx.set_mouse_cursor(7)

            if ctx.is_mouse_button_clicked(1):
                ss.pan_drag_button = 1
            elif ctx.is_mouse_button_clicked(2):
                ss.pan_drag_button = 2

            if ctx.is_mouse_button_clicked(0):
                _select_sprite_frame(
                    state,
                    settings.sprite_frames[hovered_frame]
                    if hovered_frame >= 0
                    else None,
                )
                selected_frame = hovered_frame
                ss.drag_frame_id = ""
                ss.drag_edge = ""
                if hovered_frame >= 0 and hovered_edge:
                    _begin_frame_edge_drag(
                        ss,
                        settings.sprite_frames[hovered_frame],
                        hovered_edge,
                    )

        ctx.push_draw_list_clip_rect(view_min_x + 1.0, view_min_y + 1.0,
                                     view_max_x - 1.0, view_max_y - 1.0, True)
        try:
            if ss.texture_id:
                ctx.draw_image_rect(ss.texture_id, img_min_x, img_min_y, img_max_x, img_max_y)

            if ss.drag_frame_id and ss.drag_edge:
                if ctx.is_mouse_button_down(0):
                    drag_tex_x = (ctx.get_mouse_pos_x() - img_min_x) / max(ss.zoom, 0.001)
                    drag_tex_y = (ctx.get_mouse_pos_y() - img_min_y) / max(ss.zoom, 0.001)
                    _apply_frame_edge_drag_preview(ss, drag_tex_x, drag_tex_y, ss.tex_w, ss.tex_h)
                else:
                    frame_id = ss.drag_frame_id

                    def _commit_edge(draft, stable_id=frame_id):
                        frame = next(
                            (
                                value
                                for value in draft.sprite_frames
                                if value.stable_id == stable_id
                            ),
                            None,
                        )
                        if frame is None:
                            raise RuntimeError(
                                "sprite frame disappeared during edge drag"
                            )
                        _commit_frame_edge_drag(
                            ss,
                            frame,
                            ss.tex_w,
                            ss.tex_h,
                        )

                    changed = _edit_import_settings(
                        state,
                        f"sprite_frames.{frame_id}",
                        _commit_edge,
                        "Resize Sprite Frame",
                    )
                    ss.drag_frame_id = ""
                    ss.drag_edge = ""
                    if changed:
                        _auto_save_sprite(state)

            for idx, frame in enumerate(settings.sprite_frames):
                if frame.stable_id == ss.drag_frame_id and ss.drag_edge:
                    frame_left = ss.drag_left
                    frame_right = ss.drag_right
                    frame_top = ss.drag_top
                    frame_bottom = ss.drag_bottom
                else:
                    frame_left = float(frame.x)
                    frame_right = float(frame.x + frame.w)
                    frame_top = float(frame.y)
                    frame_bottom = float(frame.y + frame.h)

                fx0 = img_min_x + frame_left * ss.zoom
                fy0 = img_min_y + frame_top * ss.zoom
                fx1 = img_min_x + frame_right * ss.zoom
                fy1 = img_min_y + frame_bottom * ss.zoom

                is_selected = idx == selected_frame
                is_hovered = idx == hovered_frame

                if is_selected:
                    rgba = Theme.ROLE_ACCENT
                    thickness = 2.0
                elif is_hovered:
                    rgba = Theme.TEXT_DIM
                    thickness = 1.5
                else:
                    rgba = Theme.BORDER
                    thickness = 1.0

                ctx.draw_rect(fx0, fy0, fx1, fy1, rgba[0], rgba[1], rgba[2], rgba[3], thickness)

                if min((frame_right - frame_left) * ss.zoom,
                       (frame_bottom - frame_top) * ss.zoom) >= 18.0:
                    ctx.draw_text(fx0 + 3.0, fy0 + 2.0, str(idx), 1.0, 1.0, 1.0, 0.92)

                if is_selected:
                    handle_r = 2.5
                    cx = (fx0 + fx1) * 0.5
                    cy = (fy0 + fy1) * 0.5
                    ctx.draw_filled_circle(fx0, cy, handle_r, rgba[0], rgba[1], rgba[2], 0.95)
                    ctx.draw_filled_circle(fx1, cy, handle_r, rgba[0], rgba[1], rgba[2], 0.95)
                    ctx.draw_filled_circle(cx, fy0, handle_r, rgba[0], rgba[1], rgba[2], 0.95)
                    ctx.draw_filled_circle(cx, fy1, handle_r, rgba[0], rgba[1], rgba[2], 0.95)
        finally:
            ctx.pop_draw_list_clip_rect()

    finally:
        ctx.end_child()

_PREVIEW_MIN_H = 60.0

_PREVIEW_MAX_H = 800.0

_SPLITTER_H = 14.0

def _render_texture_preview(ctx: InxGUIContext, panel, state: _State):
    """Render texture preview via standalone resource preview module."""
    embedded = "::subtex:" in state.file_path
    if embedded:
        ctx.label((state.meta or {}).get("resource_name", "Texture"))
        ctx.text_wrapped(t("asset.model_texture_read_only"))
    avail_w = max(32.0, ctx.get_content_region_avail_width() - 8.0)
    draw_h = min(max(float(state.extra.get("preview_height", 200.0)), _PREVIEW_MIN_H), _PREVIEW_MAX_H)

    if not render_resource_preview_rect(ctx, panel, state.file_path, avail_w, draw_h,
                                        preview_size=int(max(avail_w, draw_h)),
                                        texture_settings=None if embedded else state.settings,
                                        preserve_aspect=True,
                                        center=True):
        from .asset_resource_preview import render_preview_placeholder
        render_preview_placeholder(ctx, state.file_path, "texture", draw_h)

    ctx.separator()

def _render_shader_body(ctx: InxGUIContext, panel, state: _State):
    info = state.settings  # ShaderAssetInfo

    # Shader type (read-only)
    lw = max_label_w(ctx, [t("asset.shader_type")])
    field_label(ctx, t("asset.shader_type"), lw)
    ctx.label(info.shader_type.capitalize() if info.shader_type else t("asset.shader_unknown"))
    ctx.separator()

    # Path editing
    from .inspector_utils import render_compact_section_header

    if render_compact_section_header(ctx, t("asset.shader_path"), level="secondary"):
        plw = max_label_w(ctx, [t("asset.shader_source_path")])
        field_label(ctx, t("asset.shader_source_path"), plw)
        new_path = ctx.text_input("##shader_src_path", info.source_path, 512)

        if new_path != info.source_path:
            ext = os.path.splitext(new_path)[1].lower()
            valid = {".vert", ".frag"}
            if ext not in valid:
                ctx.push_style_color(ImGuiCol.Text, *Theme.ERROR_TEXT)
                ctx.label(t("asset.shader_invalid_ext").format(ext=ext))
                ctx.pop_style_color(1)
            else:
                if not os.path.isfile(new_path):
                    ctx.push_style_color(ImGuiCol.Text, *Theme.WARNING_TEXT)
                    ctx.label(t("asset.file_not_exist_warning"))
                    ctx.pop_style_color(1)
                ctx.button(t("asset.apply_path_change"),
                           lambda np=new_path: _apply_shader_path(
                               state, np))

    ctx.separator()

    # Source preview
    if render_compact_section_header(ctx, t("asset.shader_source_preview"), default_open=False, level="secondary"):
        _render_shader_source(ctx, state.file_path)

def _render_font_body(ctx: InxGUIContext, panel, state: _State):
    info = state.settings
    lw = max_label_w(ctx, [t("asset.font_format"), t("asset.font_source_path")])
    field_label(ctx, t("asset.font_format"), lw)
    ctx.label(info.font_type.capitalize() if info.font_type else t("asset.font_unknown"))
    field_label(ctx, t("asset.font_source_path"), lw)
    ctx.label(info.source_path)

def _apply_shader_path(state: _State, new_path: str):
    info = state.settings
    old_path = info.source_path
    if state.exec_layer is None or not state.exec_layer.move_asset_path(new_path):
        from infernux.debug import Debug

        Debug.log_error(f"Shader path change was rejected: {old_path} -> {new_path}")
        return False
    from infernux.core.shader import Shader
    shader_id = os.path.splitext(os.path.basename(old_path))[0]
    Shader.invalidate(shader_id)
    info.source_path = new_path
    info.shader_type = ShaderAssetInfo.from_path(new_path).shader_type
    return True

def _render_shader_source(ctx: InxGUIContext, file_path: str):
    if not os.path.isfile(file_path):
        ctx.label(t("asset.file_not_found"))
        return
    try:
        def read_source(observed):
            observed.watch(file_path)
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                return tuple(islice(f, 41))

        lines = _shader_source_cache.get(file_path, read_source)
        text = "".join(lines[:40])
        if len(lines) > 40:
            text += "\n" + t("asset.shader_truncated")
        ctx.push_style_color(ImGuiCol.Text, *Theme.SUCCESS_TEXT)
        ctx.label(text)
        ctx.pop_style_color(1)
    except OSError:
        ctx.label(t("asset.failed_read_source"))

def _render_material_body(ctx: InxGUIContext, panel, state: _State):
    from . import inspector_material as mat_ui
    mat_ui.render_material_body(ctx, panel, state)

def _render_render_effect_body(ctx: InxGUIContext, panel, state: _State):
    del panel
    from infernux.core.assets import AssetManager
    from .inspector_utils import render_compact_section_header
    from .render_effect_inspector import render_render_effect_feature, render_render_effect_parameters
    from infernux.renderstack.render_effect import EditableRenderEffectGroup, RenderEffect

    def linked_effect_controller(effect):
        from infernux.engine.interaction import (
            DocumentKind,
            ensure_editable_resource_document,
        )

        file_path = str(getattr(effect, "file_path", "") or "")
        guid = str(getattr(effect, "guid", "") or "")
        if not file_path and not guid:
            return None
        controller = ensure_editable_resource_document(
            category="render_effect",
            document_kind=DocumentKind.RENDER_EFFECT,
            file_path=file_path,
            resource=effect,
            guid=guid,
            title=os.path.basename(file_path) or getattr(effect, "name", "Render Effect"),
            autosave_debounce_sec=0.5,
        )
        controllers = state.extra.setdefault("linked_resource_controllers", {})
        controllers[controller.document_id] = controller
        return controller

    resource = state.settings
    if isinstance(resource, RenderEffect):
        label_width = render_render_effect_feature(ctx, resource, widget_prefix="asset_effect")
        ctx.separator()
        render_render_effect_parameters(
            ctx,
            resource,
            widget_prefix="asset_effect",
            resource_controller=state.resource_controller,
            label_width=label_width,
        )
        return

    # Effect groups are editable assets. Their ordered references
    # are authored here, while each referenced effect keeps its own shared
    # material-like parameter document.
    from infernux.core.asset_ref import RenderEffectRef
    from infernux.engine.ui._inspector_references import (
        _resolve_guid_and_path,
        render_asset_reference_field,
    )

    def apply_group_document(document, edit_key: str, description: str) -> bool:
        return _apply_editable_resource_document(
            state,
            document,
            edit_key=edit_key,
            description=description,
        )

    def replace_entry(index: int, **changes) -> bool:
        document = resource.serialize_document()
        entry_document = dict(document["entries"][index])
        entry_document.update(changes)
        document["entries"][index] = entry_document
        return apply_group_document(
            document,
            f"entries.{index}",
            f"Edit Render Effect Group entry {index + 1}",
        )

    def assign_entry(index: int, payload) -> None:
        guid, _path = _resolve_guid_and_path(payload)
        if guid:
            replace_entry(index, asset={"guid": guid})

    def append_entry(payload) -> None:
        guid, path_hint = _resolve_guid_and_path(payload)
        if not guid:
            return
        document = resource.serialize_document()
        used_ids = {str(entry.get("entry_id", "")) for entry in document["entries"]}
        stem = os.path.splitext(os.path.basename(path_hint))[0].strip() or "Effect"
        entry_id = stem
        suffix = 2
        while entry_id in used_ids:
            entry_id = f"{stem} {suffix}"
            suffix += 1
        document["entries"].append(
            {
                "entry_id": entry_id,
                "asset": {"guid": guid},
                "enabled": True,
                "overrides": {},
            }
        )
        apply_group_document(document, "entries.add", "Add Render Effect Group entry")

    if not render_compact_section_header(
        ctx,
        t("asset.render_effect_group_entries"),
        level="primary",
    ):
        return
    if not resource.entries:
        ctx.label(t("asset.render_effect_group_empty"))

    for index, entry in enumerate(resource.entries):
        entry_path = AssetManager._get_path_from_guid(entry.asset.guid) or ""
        label = entry.entry_id or f"Effect {index + 1}"
        if not render_compact_section_header(
            ctx,
            f"{label}##effect_group_{index}",
            level="secondary",
        ):
            continue
        labels = [
            t("asset.render_effect_group_enabled"),
            t("asset.render_effect_group_name"),
            t("asset.render_effect_group_asset"),
        ]
        label_width = max_label_w(ctx, labels)

        field_label(ctx, labels[0], label_width)
        enabled = bool(ctx.checkbox(f"##effect_group_enabled_{index}", entry.enabled))
        if enabled != entry.enabled:
            replace_entry(index, enabled=enabled)

        field_label(ctx, labels[1], label_width)
        entry_id = ctx.text_input(
            f"##effect_group_name_{index}",
            entry.entry_id,
            256,
        ).strip()
        other_ids = {
            other.entry_id
            for other_index, other in enumerate(resource.entries)
            if other_index != index
        }
        if entry_id and entry_id != entry.entry_id and entry_id not in other_ids:
            replace_entry(index, entry_id=entry_id)

        field_label(ctx, labels[2], label_width)
        render_asset_reference_field(
            ctx,
            f"##effect_group_asset_{index}",
            os.path.basename(entry_path) or entry.asset.guid or t("asset.none"),
            "RenderEffect",
            asset_type="RenderEffect",
            on_assign=lambda payload, _index=index: assign_entry(_index, payload),
            ping_path=entry_path or None,
            has_value=True,
            reference_value={
                "asset_type": "RenderEffect",
                "guid": entry.asset.guid,
                "path_hint": entry_path,
            },
            semantic_id=f"render_effect_group.entry.{index}.asset",
        )

        if index > 0 and ctx.button(f"{t('asset.move_up')}##effect_group_up_{index}"):
            document = resource.serialize_document()
            document["entries"][index - 1], document["entries"][index] = (
                document["entries"][index],
                document["entries"][index - 1],
            )
            apply_group_document(document, "entries.order", "Reorder Render Effect Group")
        if index > 0:
            ctx.same_line()
        if index + 1 < len(resource.entries) and ctx.button(
            f"{t('asset.move_down')}##effect_group_down_{index}"
        ):
            document = resource.serialize_document()
            document["entries"][index], document["entries"][index + 1] = (
                document["entries"][index + 1],
                document["entries"][index],
            )
            apply_group_document(document, "entries.order", "Reorder Render Effect Group")
        if index + 1 < len(resource.entries):
            ctx.same_line()
        if ctx.button(f"{t('asset.remove')}##effect_group_remove_{index}"):
            document = resource.serialize_document()
            del document["entries"][index]
            apply_group_document(document, f"entries.{index}.remove", "Remove Render Effect Group entry")
            return

        reference = RenderEffectRef(guid=entry.asset.guid)
        effect = reference.resolve()
        if effect is None:
            ctx.label(entry_path or entry.asset.guid)
            continue
        if isinstance(effect, EditableRenderEffectGroup):
            # A nested group owns references, not a feature parameter schema.
            # Edit its entries through the referenced group's own Inspector.
            continue
        if not entry.enabled:
            ctx.begin_disabled(True)
        controller = linked_effect_controller(effect)
        try:
            render_render_effect_parameters(
                ctx,
                effect,
                widget_prefix=f"asset_effect_group_{index}",
                resource_controller=controller,
            )
        finally:
            if not entry.enabled:
                ctx.end_disabled()
        if controller is not None:
            controller.flush_autosave()

    ctx.separator()
    field_label(
        ctx,
        t("asset.render_effect_group_add"),
        max_label_w(ctx, [t("asset.render_effect_group_add")]),
    )
    render_asset_reference_field(
        ctx,
        "##effect_group_add",
        t("asset.none"),
        "RenderEffect",
        asset_type="RenderEffect",
        on_assign=append_entry,
        has_value=False,
        reference_value=None,
        semantic_id="render_effect_group.add",
    )

