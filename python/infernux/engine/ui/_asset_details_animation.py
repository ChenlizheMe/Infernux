"""Animation clip, FSM, and ParticleGraph inspector sections."""

from __future__ import annotations

from .asset_details_renderer import (
    Debug,
    FilterMode,
    ImGuiCol,
    InxGUIContext,
    SpriteFrame,
    Theme,
    Tuple,
    _State,
    _U64,
    _apply_editable_resource_document,
    _open_animation_editor,
    field_label,
    max_label_w,
    os,
    read_meta_file,
    read_texture_import_settings,
    resolved_path,
    t,
    zlib,
)

def _load_animclip(path: str):
    from infernux.core.animation_clip import AnimationClip
    clip = AnimationClip.load(path)
    if clip is None:
        return None
    return clip, {"clip_path": path}

def _render_animclip_body(ctx: InxGUIContext, panel, state: _State):
    from infernux.core.animation_clip import AnimationClip
    from .inspector_utils import render_compact_section_header
    from .inspector_components import render_asset_reference_field

    clip: AnimationClip = state.settings
    if not isinstance(clip, AnimationClip):
        ctx.label(t("asset.invalid_animclip"))
        return

    labels = [
        t("asset.animclip_name"),
        t("asset.animclip_texture"),
        t("asset.animclip_preview_texture"),
        t("asset.animclip_fps"),
        t("asset.animclip_frames"),
    ]
    lw = max_label_w(ctx, labels)

    ctx.dummy(0, 4)

    # Clip name (read-only, derived from filename)
    clip_display_name = (
        os.path.splitext(os.path.basename(state.file_path))[0]
        if state.file_path else clip.name
    )
    field_label(ctx, t("asset.animclip_name"), lw)
    ctx.begin_disabled(True)
    ctx.text_input("##animclip_name", clip_display_name, 256)
    ctx.end_disabled()

    # Authoring texture reference (read-only)
    authoring_path = _resolve_authoring_texture_path(clip)
    if authoring_path:
        display = os.path.basename(authoring_path)
    elif clip.authoring_texture_guid:
        display = "(missing) " + clip.authoring_texture_guid[:8] + "…"
    else:
        display = t("igui.none")

    field_label(ctx, t("asset.animclip_texture"), lw)
    render_asset_reference_field(
        ctx,
        "##animclip_texture",
        display,
        "Texture",
        asset_type="Texture",
        ping_path=authoring_path or None,
        has_value=bool(
            clip.authoring_texture_guid
        ),
        reference_value={
            "asset_type": "Texture",
            "guid": str(clip.authoring_texture_guid or ""),
            "path_hint": str(authoring_path or ""),
        },
        read_only=True,
    )

    # Preview texture override (drag-droppable)
    preview_override = state.extra.get("_animclip_preview_override_path", "")
    if preview_override:
        pv_display = os.path.basename(preview_override)
    else:
        pv_display = "None (use authoring)"

    def _on_preview_texture_drop(payload):
        if isinstance(payload, dict):
            tex_path = str(payload.get("path_hint") or "").strip()
            if not tex_path and payload.get("guid"):
                try:
                    from infernux.core.assets import AssetManager

                    adb = getattr(AssetManager, "_asset_database", None)
                    tex_path = (
                        str(adb.get_path_from_guid(payload["guid"]) or "")
                        if adb else ""
                    )
                except (AttributeError, RuntimeError):
                    tex_path = ""
        else:
            tex_path = str(payload or "")
        if tex_path and os.path.isfile(tex_path):
            state.extra["_animclip_preview_override_path"] = tex_path
            # Clear cached preview texture so it reloads
            state.extra.pop("_animclip_pv", None)

    def _clear_preview():
        state.extra.pop("_animclip_preview_override_path", None)
        state.extra.pop("_animclip_pv", None)

    field_label(ctx, t("asset.animclip_preview_texture"), lw)
    render_asset_reference_field(
        ctx,
        "##animclip_pv_tex",
        pv_display,
        "Texture",
        asset_type="Texture",
        accept_drag_type=("TEXTURE_GUID", "TEXTURE_FILE"),
        on_assign=_on_preview_texture_drop,
        on_clear=_clear_preview,
        ping_path=preview_override or None,
        has_value=bool(preview_override),
        reference_value=(
            {"asset_type": "Texture", "path_hint": preview_override}
            if preview_override else None
        ),
    )

    # FPS (editable)
    field_label(ctx, t("asset.animclip_fps"), lw)
    new_fps = ctx.drag_float("##animclip_fps", clip.fps, 0.1, 0.1, 120.0)
    if new_fps != clip.fps:
        document = clip.serialize_document()
        document["fps"] = max(0.1, new_fps)
        _apply_editable_resource_document(
            state,
            document,
            edit_key="fps",
            description="Set Animation Clip FPS",
        )

    ctx.separator()

    # Preview
    _render_animclip_preview(ctx, clip, state)

    ctx.separator()

    # Stable source-frame IDs (read-only)
    if render_compact_section_header(ctx, t("asset.animclip_frames")):
        frame_count = clip.frame_count
        duration = clip.duration
        ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
        ctx.label(t("asset.animclip_frame_count").format(count=frame_count))
        ctx.label(t("asset.animclip_duration").format(duration=f"{duration:.3f}"))
        ctx.pop_style_color(1)

        ctx.dummy(0, 4)

        frame_str = ", ".join(
            frame.sprite_frame_id for frame in clip.frames
        )
        field_label(ctx, t("asset.animclip_sequence"), lw)
        ctx.begin_disabled(True)
        ctx.text_input("##animclip_frame_seq", frame_str, 2048)
        ctx.end_disabled()

    ctx.separator()

def _load_animclip3d(path: str):
    from infernux.core.animation_clip3d import AnimationClip3D

    if "::subanim:" in path:
        clip = AnimationClip3D.from_embedded_take_virtual_path(path)
        if clip is None:
            return None
        return clip, {"clip_path": path, "embedded_model_take": True}
    clip = AnimationClip3D.load(path)
    if clip is None:
        return None
    return clip, {"clip_path": path, "embedded_model_take": False}

def _render_animclip3d_body(ctx: InxGUIContext, panel, state: _State):
    from infernux.core.animation_clip3d import AnimationClip3D
    from infernux.core.assets import AssetManager
    from .inspector_components import render_asset_reference_field

    clip: AnimationClip3D = state.settings
    if not isinstance(clip, AnimationClip3D):
        ctx.label(t("asset.invalid_animclip3d"))
        return

    labels = [
        t("asset.animclip3d_name"),
        t("asset.animclip3d_source_model"),
        t("asset.animclip3d_take"),
        t("asset.animation_bone_mask"),
    ]
    lw = max_label_w(ctx, labels)

    ctx.dummy(0, 4)

    embedded = bool(state.extra.get("embedded_model_take"))
    if embedded:
        ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
        ctx.label(t("asset.animclip3d_embedded_hint"))
        ctx.pop_style_color(1)
        ctx.dummy(0, 4)

    clip_display_name = (clip.name if embedded or not state.file_path
                         else os.path.splitext(os.path.basename(state.file_path))[0])
    field_label(ctx, t("asset.animclip3d_name"), lw)
    ctx.begin_disabled(True)
    ctx.text_input("##animclip3d_name", clip_display_name, 256)
    ctx.end_disabled()

    # Source model reference
    adb = AssetManager._asset_database
    model_path = adb.get_path_from_guid(clip.source_model_guid) if adb and clip.source_model_guid else ""

    if model_path:
        model_display = os.path.basename(model_path)
    elif clip.source_model_guid:
        model_display = t("asset.missing")
    else:
        model_display = "None (Model)"

    if embedded:
        ctx.begin_disabled(True)

    field_label(ctx, t("asset.animclip3d_source_model"), lw)

    def _on_model_pick(path, _clip=clip):
        database = AssetManager._asset_database
        supplied_guid = ""
        if isinstance(path, dict):
            supplied_guid = str(path.get("guid") or "").strip()
            p = str(path.get("path_hint") or "").strip()
            if supplied_guid and not p:
                try:
                    p = str(database.get_path_from_guid(supplied_guid) or "") if database else ""
                except (AttributeError, RuntimeError):
                    p = ""
        else:
            p = str(path or "").strip()
        if not p:
            return
        model_guid = supplied_guid
        model_guid = model_guid or AssetManager._get_guid_from_path(p) or ""
        bone_names = []
        # Read bone names from import metadata.
        metadata = database.get_meta_by_guid(model_guid) if model_guid and database is not None else None
        csv = metadata.get_string("bone_names_csv") if metadata is not None else ""
        if csv:
            bone_names = [x.strip() for x in csv.split(",") if x.strip()]
        document = _clip.serialize_document()
        document["source_model_guid"] = model_guid
        document["bind_pose_bone_names"] = bone_names
        _apply_editable_resource_document(
            state,
            document,
            edit_key="source_model",
            description="Set Animation Clip 3D Source Model",
        )

    def _on_model_clear(_clip=clip):
        document = _clip.serialize_document()
        document["source_model_guid"] = ""
        document["bind_pose_bone_names"] = []
        _apply_editable_resource_document(
            state,
            document,
            edit_key="source_model",
            description="Clear Animation Clip 3D Source Model",
        )

    render_asset_reference_field(
        ctx,
        "##animclip3d_model",
        model_display,
        "Model",
        asset_type="Mesh",
        accept_drag_type=("MODEL_FILE", "MODEL_GUID"),
        on_assign=_on_model_pick,
        on_clear=_on_model_clear,
        ping_path=model_path or None,
        has_value=bool(clip.source_model_guid),
        reference_value={
            "asset_type": "Mesh",
            "guid": str(clip.source_model_guid or ""),
            "path_hint": str(model_path or ""),
        },
    )

    # Take name
    field_label(ctx, t("asset.animclip3d_take"), lw)
    take_buf = clip.name if embedded else clip.take_name or ""
    new_take = ctx.text_input("##animclip3d_take", take_buf, 256)
    if not embedded and new_take != take_buf:
        document = clip.serialize_document()
        document["take_name"] = new_take
        _apply_editable_resource_document(
            state,
            document,
            edit_key="take_name",
            description="Set Animation Clip 3D Take",
        )

    if embedded:
        ctx.end_disabled()

    if not embedded:
        mask_text = ", ".join(clip.bone_mask)
        field_label(ctx, t("asset.animation_bone_mask"), lw)
        next_mask = ctx.text_input("##animclip3d_mask", mask_text, 4096)
        ctx.record_semantic_item("text_input", t("asset.animation_bone_mask"), True, "animclip3d.bone_mask")
        if next_mask != mask_text:
            document = clip.serialize_document()
            document["bone_mask"] = list(dict.fromkeys(name.strip() for name in next_mask.split(",") if name.strip()))
            _apply_editable_resource_document(
                state, document, edit_key="bone_mask", description="Set Animation Clip Bone Mask",
            )

    from .model_animation_preview import render_clip_animation_preview
    render_clip_animation_preview(ctx, panel, state, model_path, clip.take_name)

    # Imported bone summary (read-only)
    if clip.bind_pose_bone_names:
        ctx.separator()
        ctx.push_style_color(ImGuiCol.Text, *Theme.META_TEXT)
        ctx.label(t("asset.animclip3d_bind_pose_bones").format(count=len(clip.bind_pose_bone_names)))
        preview = ", ".join(clip.bind_pose_bone_names[:24])
        if len(clip.bind_pose_bone_names) > 24:
            preview += ", …"
        ctx.label(preview)
        ctx.pop_style_color(1)

def _resolve_authoring_texture_path(clip) -> str:
    """Resolve the actual file path for the clip's authoring texture."""
    if clip.authoring_texture_guid:
        from infernux.core.assets import AssetManager
        p = AssetManager._get_path_from_guid(clip.authoring_texture_guid)
        if p and os.path.isfile(p):
            return p
    return ""

def _safe_mtime_ns(path: str) -> int:
    try:
        return int(os.stat(path).st_mtime_ns)
    except OSError:
        return 0

def _animclip_texture_stamp(path: str, nearest: bool, srgb: bool) -> int:
    image_mtime = _safe_mtime_ns(path)
    meta_mtime = _safe_mtime_ns(f"{path}.meta")
    base = int((image_mtime ^ ((meta_mtime * 2654435761) & _U64)) & _U64)
    setting_hash = int(zlib.crc32(f"{int(nearest)}|{int(srgb)}".encode("utf-8")) & 0xFFFFFFFF)
    return int((base ^ setting_hash) & _U64)

def _read_animclip_preview_settings(tex_file: str):
    settings = read_texture_import_settings(tex_file)
    use_nearest = settings.filter_mode == FilterMode.POINT
    use_srgb = bool(settings.srgb)
    frames = list(settings.sprite_frames)
    meta = read_meta_file(tex_file) or {}
    source_w = int(meta.get("width", 0) or 0)
    source_h = int(meta.get("height", 0) or 0)
    if (source_w <= 0 or source_h <= 0) and frames:
        source_w = max((int(f.x) + int(f.w) for f in frames), default=0)
        source_h = max((int(f.y) + int(f.h) for f in frames), default=0)
    return use_nearest, use_srgb, frames, source_w, source_h

def _sprite_frame_imgui_uv(frame: SpriteFrame, tex_w: int, tex_h: int) -> Tuple[float, float, float, float]:
    """Map sprite-frame coordinates to the existing ImGui preview UV convention."""
    inv_w = float(max(tex_w, 1))
    inv_h = float(max(tex_h, 1))
    uv0_x = float(frame.x) / inv_w
    uv0_y = float(frame.y) / inv_h
    uv1_x = float(frame.x + frame.w) / inv_w
    uv1_y = float(frame.y + frame.h) / inv_h
    return uv0_x, uv0_y, uv1_x, uv1_y

def _ensure_animclip_preview_texture(state: _State, tex_file: str) -> bool:
    """Queue/fetch sprite-sheet preview via native C++ task system."""

    if not tex_file:
        return False

    try:
        from infernux.engine.ui.editor_services import EditorServices

        svc = EditorServices.instance()
        native = svc.native_engine if svc else None
        if not native:
            return False

        use_nearest, use_srgb, frames, source_w, source_h = _read_animclip_preview_settings(tex_file)
        stamp = _animclip_texture_stamp(tex_file, use_nearest, use_srgb)
        if stamp == 0:
            return False

        norm_path = resolved_path(tex_file)
        resource_key = f"animclip_insp|{norm_path}|{int(use_nearest)}|{int(use_srgb)}"

        pv = state.extra.get("_animclip_pv")
        if (
            pv
            and pv.get("resource_key") == resource_key
            and int(pv.get("stamp", 0)) == int(stamp)
            and int(pv.get("tex_id", 0)) != 0
        ):
            # Re-resolve the descriptor every frame: C++ replaces/evicts the
            # underlying ImGui texture, so a handle cached across frames may
            # point at a freed VkDescriptorSet (validation errors + crashes).
            live_id = 0
            if hasattr(native, "get_texture_preview_texture_id"):
                live_id = int(native.get_texture_preview_texture_id(resource_key) or 0)
            if live_id:
                pv["tex_id"] = live_id
                return True
            # Texture gone (replaced mid-flight or evicted) — fall through to
            # a full re-query so a fresh render gets scheduled.

        native.pump_preview_tasks()
        tex_id, tex_w, tex_h = native.query_or_schedule_texture_preview(
            resource_key, norm_path, int(stamp), nearest=bool(use_nearest),
            srgb=bool(use_srgb), pump=False)
        tex_id = int(tex_id)
        tex_w = int(tex_w)
        tex_h = int(tex_h)

        if tex_id == 0:
            return False

        if tex_w <= 0 or tex_h <= 0:
            return False

        if source_w <= 0:
            source_w = tex_w
        if source_h <= 0:
            source_h = tex_h

        state.extra["_animclip_pv"] = {
            "file": norm_path,
            "resource_key": resource_key,
            "stamp": int(stamp),
            "tex_id": tex_id,
            "tex_w": source_w,
            "tex_h": source_h,
            "frames": frames,
        }
        return True
    except Exception as exc:
        Debug.log_suppressed("AssetInspector.animclip_preview", exc)
        return False

def _render_animclip_preview(ctx: InxGUIContext, clip, state: _State):
    """Render an animated preview of the animation clip in the inspector."""
    import time as _time
    from infernux.core.animation_clip import animation_frame_index

    # Use preview override if set, otherwise fall back to authoring texture
    preview_override = state.extra.get("_animclip_preview_override_path", "")
    if preview_override and os.path.isfile(preview_override):
        tex_file = preview_override
    else:
        tex_file = _resolve_authoring_texture_path(clip)

    if not tex_file:
        from .inspector_utils import render_info_text
        if clip.authoring_texture_guid:
            render_info_text(ctx, t("asset.animclip_texture_missing"))
        return

    if not clip.frames:
        return

    if not _ensure_animclip_preview_texture(state, tex_file):
        return

    pv = state.extra.get("_animclip_pv")
    if not pv:
        return

    tex_id = pv["tex_id"]
    tex_w = pv["tex_w"]
    tex_h = pv["tex_h"]
    frames = pv["frames"]
    fc = len(clip.frames)

    # Playback state in state.extra
    pb = state.extra.get("_animclip_pb")
    if pb is None:
        pb = {"playing": False, "frame_idx": 0, "elapsed": 0.0, "last_time": 0.0}
        state.extra["_animclip_pb"] = pb

    now = _time.perf_counter()
    if pb["playing"]:
        pb["elapsed"] += now - pb["last_time"]
        pb["last_time"] = now
        if not clip.loop and pb["elapsed"] >= clip.duration:
            pb["elapsed"] = clip.duration
            pb["playing"] = False

    from .preview_transport import render_preview_transport

    def seek(seconds):
        pb["elapsed"] = seconds
        pb["playing"] = False

    def toggle():
        if not pb["playing"] and not clip.loop and pb["elapsed"] >= clip.duration:
            pb["elapsed"] = 0.0
        pb["playing"] = not pb["playing"]
        pb["last_time"] = now

    render_preview_transport(
        ctx, "asset.animclip.preview", playing=pb["playing"], seconds=pb["elapsed"], duration=clip.duration,
        on_toggle=toggle, on_stop=lambda: seek(0.0), on_seek=seek,
        on_step=lambda direction: seek(min(clip.duration, max(0.0, pb["elapsed"] + direction / clip.fps))),
        frame=pb["frame_idx"] + 1, frame_count=fc,
    )
    pb["frame_idx"] = animation_frame_index(pb["elapsed"], fc, clip.fps, clip.loop)

    source_id = clip.frames[pb["frame_idx"]].sprite_frame_id
    frame = next(
        (candidate for candidate in frames if candidate.stable_id == source_id),
        None,
    )
    if frame is None:
        return

    uv0_x, uv0_y, uv1_x, uv1_y = _sprite_frame_imgui_uv(frame, tex_w, tex_h)

    # Fit into available width, max 200px
    avail_w = ctx.get_content_region_avail_width()
    max_dim = min(200.0, avail_w - 16.0)
    aspect = frame.w / max(frame.h, 1)
    if aspect >= 1.0:
        pw = max_dim
        ph = max_dim / aspect
    else:
        ph = max_dim
        pw = max_dim * aspect

    # Center horizontally
    pad_x = (avail_w - pw) * 0.5
    if pad_x > 0:
        ctx.set_cursor_pos_x(ctx.get_cursor_pos_x() + pad_x)

    ctx.image(tex_id, pw, ph, uv0_x, uv0_y, uv1_x, uv1_y)

def _load_animfsm(path: str):
    from infernux.core.anim_state_machine import AnimStateMachine
    fsm = AnimStateMachine.load(path)
    if fsm is None:
        return None
    return fsm, {"fsm_path": path}

def _load_particlegraph(path: str):
    from infernux.particle.asset import ParticleGraphAsset

    graph = ParticleGraphAsset.load(path)
    return graph, {"particle_graph_path": path}

def _render_particlegraph_body(ctx: InxGUIContext, panel, state: _State):
    from infernux.particle.asset import ParticleGraphAsset
    from .inspector_utils import field_label

    graph = state.settings
    if not isinstance(graph, ParticleGraphAsset):
        ctx.label(t("asset.failed_load").format(name=t("asset.display_particlegraph")))
        return

    label_width = 120.0
    field_label(ctx, t("asset.display_particlegraph"), label_width)
    ctx.same_line()
    ctx.label(graph.name or os.path.basename(state.file_path))
    field_label(ctx, t("asset.particle_emitters"), label_width)
    ctx.same_line()
    ctx.label(str(len(graph.emitters)))

    ctx.dummy(0, 8)
    if not ctx.button(t("asset.particle_open_editor")):
        return
    open_fn = getattr(panel, "open_particle_graph", None) if panel is not None else None
    if callable(open_fn):
        open_fn(state.file_path)
        return
    from infernux.engine.interaction import (
        DocumentKind,
        DocumentOpenStatus,
        EditorInteractionCore,
    )

    core = EditorInteractionCore.instance()
    if core is None:
        raise RuntimeError("document open requires EditorInteractionCore")
    result = core.document_open.open_resource(
        DocumentKind.PARTICLE_GRAPH,
        state.file_path,
    )
    if result.status is DocumentOpenStatus.FAILED:
        raise RuntimeError(result.message or "Particle Graph open failed")

def _render_animfsm_body(ctx: InxGUIContext, panel, state: _State):
    from infernux.core.anim_state_machine import AnimStateMachine
    from .inspector_utils import render_compact_section_header, field_label

    fsm: AnimStateMachine = state.settings
    if not isinstance(fsm, AnimStateMachine):
        ctx.label(t("asset.invalid_animfsm"))
        return

    lw = 120.0

    # Name (read-only)
    field_label(ctx, t("animfsm_editor.name"), lw)
    ctx.same_line()
    ctx.label(fsm.name)

    # Default state
    field_label(ctx, t("asset.animfsm_default_state"), lw)
    ctx.same_line()
    ctx.label(fsm.default_state or "—")

    # States section
    if render_compact_section_header(ctx, t("animfsm_editor.states").format(count=fsm.state_count)):
        for s in fsm.states:
            if s.name == fsm.default_state:
                ctx.push_style_color(ImGuiCol.Text, *Theme.ROLE_ACCENT)
                ctx.label(s.name)
                ctx.pop_style_color(1)
            else:
                ctx.label(s.name)
            if s.kind == "group":
                ctx.same_line()
                ctx.label(f"  [{t('animfsm_editor.node_kind_group')} · {len(s.clips)}]")
            clip_path = ""
            if s.clip_guid:
                from infernux.core.assets import AssetManager
                clip_path = AssetManager._get_path_from_guid(s.clip_guid) or ""
            if clip_path:
                ctx.same_line()
                ctx.label(f"  [{os.path.basename(clip_path)}]")
            for tr in s.transitions:
                from .igui import IGUI
                IGUI.icon(ctx, "arrow_r")
                ctx.same_line()
                ctx.label(tr.target_state)
                if tr.conditions:
                    labels = []
                    for condition in tr.conditions:
                        parameter = fsm.parameter_by_id(condition.parameter_id)
                        name = parameter.name if parameter is not None else "Missing"
                        labels.append(
                            f"{name} {condition.operator} {condition.threshold:g}"
                        )
                    ctx.same_line()
                    ctx.label(f"  ({' AND '.join(labels)})")

    from infernux.engine.interaction import DocumentKind
    _open_animation_editor(ctx, state, DocumentKind.ANIMATION_FSM)

