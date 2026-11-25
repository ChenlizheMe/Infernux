"""
Build Settings — dockable editor panel for managing game builds.

Features:
  * Scene list (drag-drop from Project panel or "Add Open Scene")
  * Output directory picker
  * Display mode: Fullscreen Borderless / Windowed (custom size)
  * Splash items list: images (fade in/out + duration) and videos
  * Build / Build & Run with background progress
"""

import os
import sys
import threading
import copy
from collections import deque
from infernux.engine.path_utils import (
    is_path_within,
    relative_path,
    resolved_path,
)
from typing import Dict, List, Optional

from infernux.debug import Debug
from infernux.engine.build_settings import (
    load_build_settings,
)
from infernux.engine.build_cancellation import BuildCancelled
from infernux.engine.build import (
    BuildCancellationToken,
    BuildConfiguration,
    BuildOptionKind,
    BuildProfile,
    BuildRequest,
    BuildService,
    BuildUnavailableError,
    build_progress_fraction,
    current_host_player_target,
    exporter_registry,
    platform_support_catalog,
)
from infernux.engine.project_context import get_project_root
from infernux.engine.build.contracts import BuildOutputDirectoryError
from infernux.engine.i18n import t
from infernux.engine.interaction import (
    BoundPanelCommand,
    PanelCommandAdapter,
    PanelCommandSpec,
    PanelInteractionDescriptor,
    ensure_project_settings_document,
    normalize_build_settings,
)
from .editor_panel import EditorPanel
from .dpi import scaled_editor_metric
from .panel_registry import editor_panel
from .theme import Theme, ImGuiCol, ImGuiStyleVar
from .inspector_utils import field_label, render_section_kicker
from ._dialogs import pick_folder_dialog, pick_file_dialog


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga"}
_ICON_EXTS = {".png", ".jpg", ".jpeg", ".ico"}

# ---------------------------------------------------------------------------
# Drag-drop type & style constants
# ---------------------------------------------------------------------------

DRAG_DROP_SCENE = "SCENE_FILE"
DRAG_DROP_REORDER = "BUILD_REORDER"


def _metric(ctx, value: float) -> float:
    return scaled_editor_metric(ctx, value)


def _bind_build_settings_panel(panel: object) -> PanelCommandAdapter:
    required = (
        "can_start_build",
        "command_start_build",
        "can_cancel_build",
        "command_cancel_build",
    )
    missing = tuple(name for name in required if not callable(getattr(panel, name, None)))
    if missing:
        raise TypeError(f"build settings interaction contract is missing: {missing}")
    return PanelCommandAdapter(
        {
            "build.start": BoundPanelCommand(
                lambda _context: panel.command_start_build(run_after=False),
                lambda _context: panel.can_start_build(),
            ),
            "build.start_and_run": BoundPanelCommand(
                lambda _context: panel.command_start_build(run_after=True),
                lambda _context: (
                    panel.can_start_build() and panel.can_run_after_build()
                ),
            ),
            "build.cancel": BoundPanelCommand(
                lambda _context: panel.command_cancel_build(),
                lambda _context: panel.can_cancel_build(),
            ),
        }
    )


_BUILD_SETTINGS_INTERACTION = PanelInteractionDescriptor(
    document_backed=True,
    commands=(
        PanelCommandSpec("build.start"),
        PanelCommandSpec("build.start_and_run"),
        PanelCommandSpec("build.cancel"),
    ),
    adapter_factory=_bind_build_settings_panel,
)


@editor_panel(
    "Build Settings",
    type_id="build_settings",
    title_key="menu.build_settings",
    menu_path="",
    interaction=_BUILD_SETTINGS_INTERACTION,
)
class BuildSettingsPanel(EditorPanel):
    """Build Settings utility surface hosted by the global panel lifecycle."""

    def __init__(self):
        super().__init__(title="Build Settings", window_id="build_settings")
        self._build_target: str = ""
        self._platform_options: Dict[str, Dict[str, object]] = {}
        self._game_name: str = ""
        self._scenes: List[str] = []
        self._output_dir: str = ""
        self._icon_guid: str = ""
        self._splash_items: List[Dict] = []
        self._settings_controller = None
        self._pending_settings_edits = deque()
        self._pending_settings_edits_lock = threading.Lock()
        self._load()

        # Build state
        self._building: bool = False
        self._build_progress: float = 0.0
        self._build_message: str = ""
        self._build_cancelled: bool = False
        self._build_error: Optional[str] = None
        self._build_output_dir: Optional[str] = None
        self._cancel_event: threading.Event = threading.Event()
        self._build_cancellation: BuildCancellationToken | None = None
        self._active_build_target: str = ""

    def _initial_size(self) -> tuple[float, float]:
        return 980.0, 720.0

    def on_enable(self) -> None:
        self._bind_project_settings_document()

    def _document_controller_for_registry(self):
        """Claim a persisted settings document with its real shared controller.

        Generic panel restoration runs before ``on_enable``.  Returning the
        panel there used to register a Project Settings document with a panel
        controller, after which the real controller quite correctly rejected
        the incompatible binding and the editor failed during startup.
        """
        root = get_project_root()
        if not root:
            return self
        controller = ensure_project_settings_document(root)
        self._settings_controller = controller
        return controller

    def on_disable(self) -> None:
        if self._settings_controller is not None:
            self._settings_controller.remove_listener(
                self._apply_project_settings_document
            )

    def _bind_project_settings_document(self) -> None:
        root = get_project_root()
        if not root:
            raise RuntimeError("Build Settings requires an active project")
        controller = ensure_project_settings_document(
            root,
            view_id=self.window_id,
        )
        if self._settings_controller is not None and self._settings_controller is not controller:
            self._settings_controller.remove_listener(
                self._apply_project_settings_document
            )
        self._settings_controller = controller
        controller.add_listener(self._apply_project_settings_document)
        self.bind_document(controller.document_id)
        self._apply_project_settings_document(controller.capture_document())

    def get_scene_list(self) -> List[str]:
        return list(self._scenes)

    def _available_build_targets(self):
        targets = exporter_registry.targets()
        desktop = current_host_player_target(targets)
        desktop_id = str(desktop.id) if desktop is not None else ""
        return tuple(
            sorted(
                targets,
                key=lambda item: (
                    str(item.id) != desktop_id,
                    item.platform,
                    item.display_name.casefold(),
                ),
            )
        )

    def _resolved_build_target(self):
        targets = self._available_build_targets()
        selected = str(getattr(self, "_build_target", "") or "")
        for target in targets:
            if target.id == selected:
                return target
        # A persisted non-empty target is intentional. If its platform plugin
        # is unavailable, keep the selection visible instead of silently
        # changing the project to the current host target.
        if selected:
            return None
        desktop = current_host_player_target(targets)
        if desktop is not None:
            for target in targets:
                if target.id == desktop.id:
                    return target
        return targets[0] if targets else None

    def _synchronize_build_target(self, *, persist: bool) -> object | None:
        target = self._resolved_build_target()
        if str(getattr(self, "_build_target", "") or ""):
            return target
        identifier = str(target.id) if target is not None else ""
        if identifier == getattr(self, "_build_target", ""):
            return target
        self._build_target = identifier
        if persist and getattr(self, "_settings_controller", None) is not None:
            self._save()
        return target

    def _is_desktop_target(self, target_id: str | None = None) -> bool:
        desktop = current_host_player_target(exporter_registry.targets())
        identifier = str(
            target_id if target_id is not None else getattr(self, "_build_target", "")
        )
        return desktop is not None and identifier == desktop.id

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self):
        data = (
            self._settings_controller.section("build")
            if self._settings_controller is not None
            else normalize_build_settings(load_build_settings(), project_path=get_project_root())
        )
        self._apply_build_settings(data)

    def _apply_project_settings_document(self, document: dict) -> None:
        self._apply_build_settings(document["build"])

    def _apply_build_settings(self, data: dict) -> None:
        self._build_target = data["build_target"]
        self._platform_options = copy.deepcopy(data["platform_options"])
        self._game_name = data["game_name"]
        self._scenes = list(data["scene_guids"])
        self._output_dir = data["output_dir"]
        self._icon_guid = data["icon_guid"]
        self._debug_mode = data["debug_mode"]
        self._lto = data["lto"]
        self._splash_items = list(data["splash_items"])
        self._render_output = dict(data["render_output"])
        self._frame_pacing = dict(data["frame_pacing"])
        self._player_initial_world_count = data["player_initial_world_count"]

    def _capture_build_settings(self) -> dict:
        return normalize_build_settings({
            "build_target": self._build_target,
            "platform_options": self._platform_options,
            "game_name": self._game_name,
            "scene_guids": self._scenes,
            "output_dir": self._output_dir,
            "icon_guid": self._icon_guid,
            "debug_mode": self._debug_mode,
            "lto": self._lto,
            "splash_items": self._splash_items,
            "render_output": self._render_output,
            "frame_pacing": self._frame_pacing,
            "player_initial_world_count": self._player_initial_world_count,
        }, project_path=get_project_root())

    def _save(self):
        controller = self._settings_controller
        if controller is None:
            raise RuntimeError("Build Settings is not bound to Project Settings")
        following = self._capture_build_settings()
        previous = controller.section("build")
        changed_fields = sorted(
            key for key in following if following[key] != previous.get(key)
        )
        if not changed_fields:
            return False
        self.publish_interaction_ownership(reason="project_settings_edit")
        field_key = "+".join(changed_fields)
        return controller.apply_section(
            "build",
            following,
            edit_key=f"project_settings.build.{field_key}",
            description="Edit Build Settings",
            view_id=self.window_id,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def on_render_content(self, ctx):
        self._drain_pending_settings_edits()
        self._render_body(ctx)

    def _enqueue_settings_edit(self, callback) -> None:
        with self._pending_settings_edits_lock:
            self._pending_settings_edits.append(callback)

    def _drain_pending_settings_edits(self) -> None:
        with self._pending_settings_edits_lock:
            callbacks = tuple(self._pending_settings_edits)
            self._pending_settings_edits.clear()
        for callback in callbacks:
            callback()

    # ------------------------------------------------------------------

    def _is_preflight_active(self) -> bool:
        from infernux.engine.ui.build_preflight_progress import (
            BuildPreflightProgressService,
        )
        return bool(BuildPreflightProgressService.instance().is_active)

    def _footer_reserve_height(self, ctx) -> float:
        if self._building:
            value = 56.0 if self._is_preflight_active() else 96.0
            return _metric(ctx, value)
        if self._build_error:
            return _metric(ctx, 176.0)
        if self._build_cancelled or self._build_output_dir:
            return _metric(ctx, 72.0)
        return _metric(ctx, 52.0)

    def _render_wrapped_message(self, ctx, message: str, *, color=None, height: Optional[float] = None) -> None:
        if color is not None:
            ctx.push_style_color(ImGuiCol.Text, *color)
        try:
            writer = getattr(ctx, "text_wrapped", None)
            if height is not None:
                visible = ctx.begin_child(
                    "##build_status_message", 0, _metric(ctx, height), True
                )
                try:
                    if visible:
                        if callable(writer):
                            writer(str(message))
                        else:
                            ctx.label(str(message))
                finally:
                    ctx.end_child()
            elif callable(writer):
                writer(str(message))
            else:
                ctx.label(str(message))
        finally:
            if color is not None:
                ctx.pop_style_color(1)

    def _render_action_row(self, ctx, buttons) -> None:
        gap = _metric(ctx, 8.0)
        widths = [
            _metric(ctx, width)
            for _label, _callback, width, _semantic_id, _enabled in buttons
        ]
        total = sum(widths) + gap * max(0, len(buttons) - 1)
        avail = float(ctx.get_content_region_avail_width())
        get_x = getattr(ctx, "get_cursor_pos_x", None)
        set_x = getattr(ctx, "set_cursor_pos_x", None)
        if callable(get_x) and callable(set_x) and avail > total:
            set_x(float(get_x()) + avail - total)
        for index, (label, callback, _width, semantic_id, enabled) in enumerate(buttons):
            if index:
                ctx.same_line(0, gap)
            ctx.button(
                label,
                callback,
                width=widths[index],
                height=_metric(ctx, 30.0),
            )
            ctx.record_semantic_item(
                "button",
                str(label).split("##", 1)[0].strip(),
                enabled,
                semantic_id,
            )

    def _render_body(self, ctx):
        ctx.dummy(0.0, _metric(ctx, 4.0))
        child_h = max(
            0, ctx.get_content_region_avail_height() - self._footer_reserve_height(ctx)
        )
        # The worker can complete between BeginDisabled and EndDisabled.
        # Keep the pair governed by one immutable decision for this frame.
        building_this_frame = self._building
         
        ctx.push_style_color(ImGuiCol.ChildBg, 0.0, 0.0, 0.0, 0.0)
        ctx.push_style_var_float(ImGuiStyleVar.ChildBorderSize, 0.0)
        disabled = False
        try:
            if building_this_frame:
                ctx.begin_disabled(True)
                disabled = True
            visible = ctx.begin_child("##build_body", 0, child_h, False)
            try:
                if visible:
                    self._render_target_section(ctx)
                    ctx.separator()
                    self._render_output_section(ctx)
                    ctx.separator()
                    self._render_display_section(ctx)
                    ctx.separator()
                    if self._build_target.startswith(("windows-", "linux-", "android-")):
                        self._render_frame_pacing_section(ctx)
                        ctx.separator()
                    self._render_game_output_section(ctx)
                    ctx.separator()
                    self._render_splash_section(ctx)
                    ctx.separator()
                    self._render_scene_section(ctx)
            finally:
                ctx.end_child()
        finally:
            if disabled:
                ctx.end_disabled()
            ctx.pop_style_var(1)
            ctx.pop_style_color(1)

        ctx.separator()
        self._render_build_controls(ctx)

    def _render_target_section(self, ctx):
        targets = self._available_build_targets()
        target = self._synchronize_build_target(persist=True)
        target_by_id = {str(item.id): item for item in targets}
        support_by_id = {
            item.target_id: item
            for item in platform_support_catalog(get_project_root())
            if not item.registered
        }
        target_ids = [str(item.id) for item in targets]
        target_ids.extend(
            identifier
            for identifier in support_by_id
            if identifier not in target_by_id
        )
        selected_id = str(getattr(self, "_build_target", "") or "")
        if selected_id and selected_id not in target_ids:
            target_ids.append(selected_id)
        ctx.label(t("build.target"))
        if not target_ids:
            ctx.record_semantic_item(
                "status",
                t("build.target"),
                False,
                "build_settings.target",
                string_value="",
            )
            ctx.label(t("build.no_targets"))
            return

        if not selected_id:
            from infernux.engine.build.host_player_export import current_host_platform

            host_id = f"{current_host_platform()}-x64"
            selected_id = str(target.id) if target is not None else (
                host_id if host_id in target_ids else target_ids[0]
            )
            self._build_target = selected_id
            self._save()
        selected_index = target_ids.index(selected_id)
        labels = []
        for identifier in target_ids:
            installed_target = target_by_id.get(identifier)
            if installed_target is not None:
                labels.append(installed_target.display_name)
                continue
            support = support_by_id.get(identifier)
            display = identifier.replace("-", " ").strip().title()
            if support is not None:
                display = f"{display} — {t('build.plugin_required_short')}"
            else:
                display = f"{display} — {t('build.target_unavailable_short')}"
            labels.append(display)
        next_index = ctx.combo("##build_target", selected_index, labels)
        next_index = max(0, min(len(target_ids) - 1, int(next_index)))
        next_id = target_ids[next_index]
        ctx.record_semantic_item(
            "combo",
            t("build.target"),
            True,
            "build_settings.target",
            string_value=next_id,
        )
        if next_id != self._build_target:
            self._build_target = next_id
            self._save()

        selected = target_by_id.get(next_id)
        selected_support = support_by_id.get(next_id)
        if selected_support is not None:
            ctx.dummy(0.0, _metric(ctx, 4.0))
            message_key = (
                "build.plugin_disabled"
                if selected_support.installed and not selected_support.enabled
                else "build.plugin_required"
            )
            ctx.text_wrapped(
                t(message_key).format(
                    reference=selected_support.package_reference,
                )
            )
            ctx.record_semantic_item(
                "status",
                t("build.target"),
                False,
                "build_settings.target_support",
                string_value=selected_support.package_reference,
            )
            reference = selected_support.package_reference
            ctx.dummy(0.0, _metric(ctx, 4.0))
            ctx.button(
                t("build.open_plugins") + "##build_open_platform_plugin",
                lambda value=reference: self._open_platform_plugin(value),
                width=_metric(ctx, 132.0),
                height=_metric(ctx, 28.0),
            )
            ctx.record_semantic_item(
                "button",
                t("build.open_plugins"),
                getattr(self, "_window_manager", None) is not None,
                "build_settings.target_support.open_plugins",
                string_value=reference,
            )

    def _open_platform_plugin(self, reference: str) -> bool:
        manager = getattr(self, "_window_manager", None)
        if manager is None:
            return False
        panel = manager.open_window_from_user(
            "plugins",
            reason="build_platform_plugin_navigation",
        )
        select = getattr(panel, "select_reference", None)
        return bool(callable(select) and select(reference))

    # ------------------------------------------------------------------
    # OUTPUT DIRECTORY
    # ------------------------------------------------------------------

    def _render_output_section(self, ctx):
        field_label(ctx, t("build.game_name"), ctx.inspector_label_width())
        root = get_project_root()
        placeholder = os.path.basename(root) if root else "MyGame"
        new_name = ctx.text_input("##game_name", self._game_name, 256)
        ctx.record_semantic_item(
            "text_input",
            t("build.game_name"),
            True,
            "build_settings.game_name",
            string_value=new_name,
        )
        if new_name != self._game_name:
            self._game_name = new_name
            self._save()
        if not self._game_name:
            ctx.push_style_color(ImGuiCol.Text, *Theme.TEXT_DISABLED)
            ctx.text_wrapped(t("build.game_name_hint").format(name=placeholder))
            ctx.pop_style_color(1)
        field_label(ctx, t("build.debug_mode"), ctx.inspector_label_width())
        new_debug = ctx.checkbox_field("##debug_mode", self._debug_mode)
        ctx.record_semantic_item(
            "checkbox",
            t("build.debug_mode"),
            True,
            "build_settings.debug_mode",
            bool_value=new_debug,
        )
        if new_debug != self._debug_mode:
            self._debug_mode = new_debug
            self._save()
        field_label(ctx, t("build.lto"), ctx.inspector_label_width())
        new_lto = ctx.checkbox_field("##lto", self._lto)
        ctx.record_semantic_item(
            "checkbox", t("build.lto"), True, "build_settings.lto", bool_value=new_lto
        )
        if new_lto != self._lto:
            self._lto = new_lto
            self._save()
        # JIT is selected from the target platform and authored script
        # capabilities by the exporter. It is deliberately not a packaging
        # checkbox: users should not be able to produce a Player whose
        # runtime backend contradicts its platform.
        ctx.push_style_color(ImGuiCol.Text, *Theme.TEXT_DISABLED)
        ctx.text_wrapped(t("build.jit_runtime_automatic"))
        ctx.pop_style_color(1)

        gap = _metric(ctx, Theme.INSPECTOR_INLINE_BTN_GAP)
        field_label(ctx, t("build.output_directory"), ctx.inspector_label_width())
        ctx.set_next_item_width(
            ctx.get_content_region_avail_width() - _metric(ctx, 80.0) - gap
        )
        new_val = ctx.text_input("##output_dir", self._output_dir, 512)
        ctx.record_semantic_item(
            "text_input",
            t("build.output_directory"),
            True,
            "build_settings.output_dir",
            string_value=new_val,
        )
        if new_val != self._output_dir:
            self._output_dir = new_val
            self._save()
        ctx.same_line(0, gap)
        browse_output_label = t("build.browse")
        ctx.button(
            browse_output_label + "##browse_out",
            self._browse_output_dir,
            width=_metric(ctx, 80.0),
        )
        ctx.record_semantic_item(
            "button", browse_output_label, True, "build_settings.output_dir.browse"
        )
        ctx.push_style_color(ImGuiCol.Text, *Theme.TEXT_DISABLED)
        ctx.text_wrapped(t("build.output_directory_hint"))
        ctx.pop_style_color(1)

        field_label(ctx, t("build.icon"), ctx.inspector_label_width())
        icon_path = self._asset_path_for_guid(self._icon_guid)
        clear_btn_w = _metric(ctx, 80.0) if self._icon_guid else 0.0
        icon_input_w = (
            ctx.get_content_region_avail_width()
            - _metric(ctx, 80.0) - gap
            - (clear_btn_w + gap if clear_btn_w else 0.0)
        )
        ctx.set_next_item_width(max(_metric(ctx, 120.0), icon_input_w))
        new_icon = ctx.text_input("##build_icon", icon_path, 512)
        ctx.record_semantic_item(
            "text_input",
            t("build.icon"),
            True,
            "build_settings.icon",
            string_value=new_icon,
        )
        if new_icon != icon_path:
            if new_icon:
                self._accept_icon_path(new_icon)
            else:
                self._clear_icon_path()
        ctx.same_line(0, gap)
        browse_icon_label = t("build.browse")
        ctx.button(
            browse_icon_label + "##browse_icon",
            self._browse_icon_path,
            width=_metric(ctx, 80.0),
        )
        ctx.record_semantic_item(
            "button", browse_icon_label, True, "build_settings.icon.browse"
        )
        if self._icon_guid:
            ctx.same_line(0, gap)
            clear_icon_label = t("build.clear_icon")
            ctx.button(
                clear_icon_label + "##clear_icon",
                self._clear_icon_path,
                width=_metric(ctx, 80.0),
            )
            ctx.record_semantic_item(
                "button", clear_icon_label, True, "build_settings.icon.clear"
            )
        else:
            ctx.push_style_color(ImGuiCol.Text, *Theme.TEXT_DISABLED)
            ctx.text_wrapped(t("build.icon_hint"))
            ctx.pop_style_color(1)

    def _browse_output_dir(self):
        def _do():
            try:
                folder = pick_folder_dialog("Choose Output Directory")
                if folder:
                    self._enqueue_settings_edit(
                        lambda value=folder: self._accept_output_dir(value)
                    )
            except Exception as exc:
                Debug.log_warning(f"Build Settings output directory browse failed: {exc}")
        threading.Thread(target=_do, daemon=True).start()

    def _browse_icon_path(self):
        def _do():
            try:
                path = pick_file_dialog(
                    "Choose Build Icon",
                    win32_filter="Images (*.png;*.jpg;*.jpeg;*.ico)\0*.png;*.jpg;*.jpeg;*.ico\0All Files (*.*)\0*.*\0\0",
                    tk_filetypes=[("Images", "*.png *.jpg *.jpeg *.ico"), ("All Files", "*.*")],
                )
                if path:
                    ext = os.path.splitext(path)[1].lower()
                    if ext not in _ICON_EXTS:
                        raise ValueError("Unsupported icon format")
                    self._enqueue_settings_edit(
                        lambda value=resolved_path(path): self._accept_icon_path(value)
                    )
            except Exception as exc:
                Debug.log_warning(f"Build Settings icon picker failed: {exc}")
        threading.Thread(target=_do, daemon=True).start()

    def _accept_output_dir(self, path: str) -> None:
        self._output_dir = str(path)
        self._save()

    def _asset_path_for_guid(self, guid: str) -> str:
        if not guid:
            return ""
        return str(self.services.asset_database.get_path_from_guid(guid) or "")

    def _guid_for_project_asset(self, path: str) -> str:
        project_root = get_project_root()
        if not project_root:
            raise RuntimeError("No project root found")
        source = resolved_path(path)
        assets_root = os.path.join(project_root, "Assets")
        if not is_path_within(source, assets_root, allow_root=False):
            raise ValueError(
                "Build branding must be imported under the project Assets directory"
            )
        guid = str(
            self.services.asset_database.get_guid_from_path(source) or ""
        ).strip()
        if not guid:
            raise ValueError(
                "Build branding asset has not been imported into the Asset Database"
            )
        return guid

    def _accept_icon_path(self, path: str) -> None:
        self._icon_guid = self._guid_for_project_asset(path)
        self._save()

    def _clear_icon_path(self):
        if not self._icon_guid:
            return
        self._icon_guid = ""
        self._save()

    # ------------------------------------------------------------------
    # PLATFORM OPTIONS
    # ------------------------------------------------------------------

    def _render_display_section(self, ctx):
        target_id = str(self._build_target or "")
        if not target_id:
            return
        try:
            descriptors = exporter_registry.options(target_id)
            values = exporter_registry.resolve_options(
                target_id,
                dict(self._platform_options.get(target_id, {})),
                reserved=(),
            )
        except KeyError:
            from infernux.engine.build.host_player_export import desktop_window_options

            descriptors = desktop_window_options(target_id)
            configured = self._platform_options.get(target_id, {})
            values = {option.key: option.normalize(configured.get(option.key, option.default))
                      for option in descriptors}
        visible = tuple(item for item in descriptors if item.is_visible(values))
        if not visible:
            return
        render_section_kicker(ctx, t("build.platform_options"))
        for option in visible:
            label = t(option.label) if option.label.startswith("build.") else option.label
            semantic_id = f"build_settings.platform_options.{target_id}.{option.key}"
            current = values[option.key]
            changed = False
            following = current
            field_label(ctx, label, ctx.inspector_label_width())
            if option.kind is BuildOptionKind.ENUM:
                choice_values = [item.value for item in option.choices]
                choice_labels = [
                    t(item.label) if item.label.startswith("build.") else item.label
                    for item in option.choices
                ]
                selected = choice_values.index(str(current))
                selected = int(ctx.combo(f"##platform_{option.key}", selected, choice_labels))
                selected = max(0, min(len(choice_values) - 1, selected))
                following = choice_values[selected]
                ctx.record_semantic_item(
                    "combo", label, True, semantic_id, string_value=following
                )
                changed = following != current
            elif option.kind is BuildOptionKind.BOOLEAN:
                following = bool(ctx.checkbox_field(
                    f"##platform_{option.key}", bool(current)
                ))
                ctx.record_semantic_item(
                    "checkbox", label, True, semantic_id, bool_value=following
                )
                changed = following != current
            elif option.kind is BuildOptionKind.INTEGER:
                following = int(ctx.input_int(
                    f"##platform_{option.key}", int(current), option.step,
                ))
                if option.minimum is not None:
                    following = max(option.minimum, following)
                if option.maximum is not None:
                    following = min(option.maximum, following)
                ctx.record_semantic_item(
                    "int_input", label, True, semantic_id,
                    numeric_value=float(following),
                )
                changed = following != current
            else:
                following = ctx.text_input(
                    f"##platform_{option.key}", str(current), 512
                )
                ctx.record_semantic_item(
                    "text_input", label, True, semantic_id,
                    string_value=following,
                )
                changed = following != current
            if changed:
                following = option.normalize(following)
                target_values = self._platform_options.setdefault(target_id, {})
                target_values[option.key] = following
                values[option.key] = following
                self._save()
            if option.description:
                description = (
                    t(option.description)
                    if option.description.startswith("build.")
                    else option.description
                )
                ctx.text_wrapped(description)



    # ------------------------------------------------------------------
    # GAME OUTPUT
    # ------------------------------------------------------------------

    def _render_frame_pacing_section(self, ctx):
        render_section_kicker(ctx, t("build.frame_pacing"))
        pacing = self._frame_pacing
        field_label(ctx, t("build.vsync"), ctx.inspector_label_width())
        vsync = bool(ctx.checkbox_field("##build_vsync", pacing["vsync"]))
        ctx.record_semantic_item("checkbox", t("build.vsync"), True,
                                 "build_settings.frame_pacing.vsync", bool_value=vsync)
        field_label(ctx, t("build.max_fps"), ctx.inspector_label_width())
        max_fps = max(0, int(ctx.input_int("##build_max_fps", pacing["max_fps"], 1)))
        ctx.record_semantic_item("int_input", t("build.max_fps"), True,
                                 "build_settings.frame_pacing.max_fps", numeric_value=float(max_fps))
        ctx.text_wrapped(t("build.frame_pacing_details"))
        following = {"vsync": vsync, "max_fps": max_fps}
        if following != pacing:
            self._frame_pacing = following
            self._save()

    def _render_game_output_section(self, ctx):
        render_section_kicker(ctx, t("build.render_output"))
        fixed = self._render_output["width"] > 0
        field_label(ctx, t("build.fixed_render_resolution"), ctx.inspector_label_width())
        following = bool(ctx.checkbox_field("##fixed_render_resolution", fixed))
        ctx.record_semantic_item("checkbox", t("build.fixed_render_resolution"), True,
                                 "build_settings.fixed_render_resolution", bool_value=following)
        if following != fixed:
            self._render_output.update(width=480 if following else 0, height=270 if following else 0)
            self._save()
        if following:
            for key in ("width", "height"):
                field_label(ctx, t(f"build.render_{key}"), ctx.inspector_label_width())
                value = max(1, min(16384, int(ctx.input_int(f"##render_{key}", self._render_output[key], 1))))
                ctx.record_semantic_item("int_input", t(f"build.render_{key}"), True,
                                         f"build_settings.render_{key}", numeric_value=float(value))
                if value != self._render_output[key]:
                    self._render_output[key] = value
                    self._save()
        modes = ["linear", "nearest"]
        field_label(ctx, t("build.presentation_filter"), ctx.inspector_label_width())
        index = int(ctx.combo("##presentation_filter", modes.index(self._render_output["filter"]),
                              [t("build.filter_linear"), t("build.filter_nearest")]))
        ctx.record_semantic_item("combo", t("build.presentation_filter"), True,
                                 "build_settings.presentation_filter", string_value=modes[index])
        if modes[index] != self._render_output["filter"]:
            self._render_output["filter"] = modes[index]
            self._save()

    def _render_splash_section(self, ctx):
        ctx.label(t("build.splash_sequence"))
        ctx.button(
            t("build.add_splash") + "##add_splash",
            self._browse_splash_file,
            width=_metric(ctx, 200.0),
        )

        remove_idx: Optional[int] = None

        for i, item in enumerate(self._splash_items):
            source_path = self._asset_path_for_guid(item.get("asset_guid", ""))
            fname = os.path.basename(source_path) if source_path else "<missing>"
            item_type = item.get("type", "image")
            badge = "[IMG]" if item_type == "image" else "[VID]"
            source_exists = os.path.isfile(source_path)

            # ── Row 1: name ──
            if not source_exists:
                ctx.push_style_color(ImGuiCol.Text, *Theme.ERROR_TEXT)
            ctx.label(f"  {i + 1}. {badge}  {fname}")
            if not source_exists:
                ctx.same_line(0, _metric(ctx, 8.0))
                ctx.label(t("build.source_missing"))
                ctx.pop_style_color(1)
            if ctx.is_item_hovered():
                ctx.set_tooltip(source_path)

            # ── Row 2: numeric fields ──
            if item_type == "image":
                ctx.label(f"      {t('build.duration')} ({t('build.seconds_short')})")
                ctx.same_line(0, _metric(ctx, 8.0))
                ctx.set_next_item_width(_metric(ctx, 120.0))
                new_dur = ctx.input_float(f"##dur{i}", item.get("duration", 3.0), 0.1, 1.0)
                if new_dur != item.get("duration", 3.0):
                    item["duration"] = max(0.1, new_dur)
                    self._save()
                ctx.same_line(0, _metric(ctx, 24.0))
            else:
                ctx.label("      ")
                ctx.same_line(0, 0)

            ctx.label(f"{t('build.fade_in')} ({t('build.seconds_short')})")
            ctx.same_line(0, _metric(ctx, 8.0))
            ctx.set_next_item_width(_metric(ctx, 120.0))
            new_fi = ctx.input_float(f"##fi{i}", item.get("fade_in", 0.5), 0.1, 0.5)
            if new_fi != item.get("fade_in", 0.5):
                item["fade_in"] = max(0.0, new_fi)
                self._save()

            ctx.same_line(0, _metric(ctx, 24.0))
            ctx.label(f"{t('build.fade_out')} ({t('build.seconds_short')})")
            ctx.same_line(0, _metric(ctx, 8.0))
            ctx.set_next_item_width(_metric(ctx, 120.0))
            new_fo = ctx.input_float(f"##fo{i}", item.get("fade_out", 0.5), 0.1, 0.5)
            if new_fo != item.get("fade_out", 0.5):
                item["fade_out"] = max(0.0, new_fo)
                self._save()

            # ── Row 3: action buttons ──
            ctx.label(" ")
            
            btn_w = _metric(ctx, 64.0)
            btn_spc = _metric(ctx, 4.0)
            num_btns = 1 + int(i > 0) + int(i < len(self._splash_items) - 1)
            btn_area = (
                num_btns * btn_w
                + (num_btns - 1) * btn_spc
                + _metric(ctx, 24.0)
            )
            
            ctx.same_line(
                max(ctx.get_window_width() - btn_area, _metric(ctx, 200.0))
            )
            
            if i > 0:
                def _up(idx=i):
                    self._splash_items[idx - 1], self._splash_items[idx] = (
                        self._splash_items[idx], self._splash_items[idx - 1]
                    )
                    self._save()
                ctx.button(t("build.move_up") + f"##sp_{i}", _up, width=btn_w)
                ctx.same_line(0, btn_spc)

            if i < len(self._splash_items) - 1:
                def _down(idx=i):
                    self._splash_items[idx], self._splash_items[idx + 1] = (
                        self._splash_items[idx + 1], self._splash_items[idx]
                    )
                    self._save()
                ctx.button(t("build.move_down") + f"##sp_{i}", _down, width=btn_w)
                ctx.same_line(0, btn_spc)

            def _rm(idx=i):
                nonlocal remove_idx
                remove_idx = idx
            ctx.button(t("build.remove") + f"##sp_{i}", _rm, width=btn_w)

            ctx.separator()

        if remove_idx is not None:
            del self._splash_items[remove_idx]
            self._save()

        if not self._splash_items:
            ctx.label("  " + t("build.no_splash_items"))

    def _browse_splash_file(self):
        def _do():
            try:
                path = pick_file_dialog(
                    "Add Splash Item",
                    win32_filter="Images (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0Videos (*.mp4;*.avi;*.mov;*.mkv;*.webm)\0*.mp4;*.avi;*.mov;*.mkv;*.webm\0All Files (*.*)\0*.*\0\0",
                    tk_filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("Videos", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All Files", "*.*")],
                )
                if path:
                    ext = os.path.splitext(path)[1].lower()
                    itype = "video" if ext in _VIDEO_EXTS else "image"
                    item = {
                        "type": itype,
                        "path": resolved_path(path),
                        "duration": 3.0 if itype == "image" else 0.0,
                        "fade_in": 0.5,
                        "fade_out": 0.5,
                    }
                    self._enqueue_settings_edit(
                        lambda value=item: self._accept_splash_item(value)
                    )
            except Exception as exc:
                Debug.log_warning(f"Build Settings splash picker failed: {exc}")
        threading.Thread(target=_do, daemon=True).start()

    def _accept_splash_item(self, item: dict) -> None:
        current = copy.deepcopy(item)
        current["asset_guid"] = self._guid_for_project_asset(current.pop("path"))
        self._splash_items.append(current)
        self._save()

    # ------------------------------------------------------------------
    # SCENE LIST
    # ------------------------------------------------------------------

    def _render_scene_section(self, ctx):
        ctx.label(t("build.scenes_in_build"))

        from infernux.engine.scene_manager import SceneFileManager
        sfm = SceneFileManager.instance()
        can_add_open_scene = bool(sfm and sfm.current_scene_path)

        def _add_current():
            if sfm and sfm.current_scene_path:
                self._add_scene(sfm.current_scene_path)

        if not can_add_open_scene:
            ctx.begin_disabled(True)
        add_open_scene_label = t("build.add_open_scene")
        if ctx.button("  " + add_open_scene_label + "  "):
            _add_current()
        ctx.record_semantic_item(
            "button", add_open_scene_label, can_add_open_scene, "build_settings.scene.add_open"
        )
        if not can_add_open_scene:
            ctx.end_disabled()
            if ctx.is_item_hovered():
                ctx.set_tooltip("Please save the current scene before adding it to Build Settings.")

        remove_idx: Optional[int] = None
        swap_pair: Optional[tuple] = None

        for i, scene_guid in enumerate(self._scenes):
            scene_path = str(
                self.services.asset_database.get_path_from_guid(scene_guid) or ""
            )
            name = (
                os.path.splitext(os.path.basename(scene_path))[0]
                if scene_path
                else scene_guid
            )
            root = get_project_root() or ""
            absolute_scene = resolved_path(scene_path) if scene_path else ""
            rel = scene_guid
            if absolute_scene:
                try:
                    rel = relative_path(absolute_scene, root) if root else absolute_scene
                except ValueError:
                    rel = absolute_scene

            # Use a fixed row height so selectable and buttons align
            row_h = _metric(ctx, 24.0)
            ctx.selectable(f"  {i}    {name}    ({rel})##row", False, 16, 0, row_h)
            ctx.record_semantic_item(
                "selectable",
                name,
                True,
                f"build_settings.scene.{i}.row",
                string_value=scene_guid,
            )

            # Drag source — reorder
            if ctx.begin_drag_drop_source(0):
                ctx.set_drag_drop_payload(DRAG_DROP_REORDER, i)
                ctx.label(f"{i}: {name}")
                ctx.end_drag_drop_source()

            # Drop target
            from .igui import IGUI
            def _on_drop(dtype, payload, _i=i):
                nonlocal swap_pair
                if dtype == DRAG_DROP_REORDER:
                    swap_pair = (int(payload), _i)
                elif dtype == DRAG_DROP_SCENE:
                    self._add_scene(str(payload))
            IGUI.multi_drop_target(ctx, (DRAG_DROP_REORDER, DRAG_DROP_SCENE), _on_drop)

            btn_w = _metric(ctx, 64.0)
            btn_spc = _metric(ctx, 4.0)
            num_btns = 1 + int(i > 0) + int(i < len(self._scenes) - 1)
            btn_area = (
                num_btns * btn_w
                + (num_btns - 1) * btn_spc
                + _metric(ctx, 24.0)
            )
            
            ctx.same_line(
                max(ctx.get_window_width() - btn_area, _metric(ctx, 200.0))
            )
            if i > 0:
                def _up(idx=i):
                    self._scenes[idx - 1], self._scenes[idx] = self._scenes[idx], self._scenes[idx - 1]
                    self._save()
                ctx.button(t("build.move_up") + f"##{i}", _up, width=btn_w, height=row_h)
                ctx.record_semantic_item(
                    "button", t("build.move_up"), True, f"build_settings.scene.{i}.move_up"
                )
                ctx.same_line(0, btn_spc)

            if i < len(self._scenes) - 1:
                def _down(idx=i):
                    self._scenes[idx], self._scenes[idx + 1] = self._scenes[idx + 1], self._scenes[idx]
                    self._save()
                ctx.button(t("build.move_down") + f"##{i}", _down, width=btn_w, height=row_h)
                ctx.record_semantic_item(
                    "button", t("build.move_down"), True, f"build_settings.scene.{i}.move_down"
                )
                ctx.same_line(0, btn_spc)

            def _rm(idx=i):
                nonlocal remove_idx
                remove_idx = idx
            ctx.button(t("build.remove") + f"##{i}", _rm, width=btn_w, height=row_h)
            ctx.record_semantic_item(
                "button", t("build.remove"), True, f"build_settings.scene.{i}.remove"
            )

        if remove_idx is not None:
            del self._scenes[remove_idx]
            self._save()
        if swap_pair is not None:
            src, dst = swap_pair
            if 0 <= src < len(self._scenes) and 0 <= dst < len(self._scenes) and src != dst:
                item = self._scenes.pop(src)
                self._scenes.insert(dst, item)
                self._save()

        # Drop target for the entire scene section
        from .igui import IGUI
        IGUI.drop_target(ctx, DRAG_DROP_SCENE, lambda p: self._add_scene(str(p)))

        if not self._scenes:
            ctx.label("")
            ctx.label("  " + t("build.list_empty"))
            ctx.label("  " + t("build.drag_scenes_hint"))

    # ------------------------------------------------------------------
    # Build controls
    # ------------------------------------------------------------------

    def _render_build_controls(self, ctx):
        if self._building:
            ctx.record_semantic_item(
                "status",
                "Building",
                False,
                "build_settings.status",
                string_value="building",
            )
            progress_message = self._build_message or t("build.building")
            ctx.record_semantic_item(
                "status",
                "Build progress message",
                False,
                "build_settings.progress_message",
                string_value=progress_message,
            )
            # Preflight already owns the only visible slider. Drawing another
            # bar in this window stacks an outer track on the inner modal.
            if not self._is_preflight_active():
                ctx.record_semantic_item(
                    "status",
                    "Build progress",
                    False,
                    "build_settings.progress",
                    numeric_value=float(self._build_progress),
                )
                self._render_wrapped_message(ctx, progress_message)
                ctx.progress_bar(self._build_progress, -1.0, _metric(ctx, 20.0), "")
            else:
                self._render_wrapped_message(ctx, progress_message)
            cancel_label = t("build.cancel")
            can_cancel = self.can_cancel_build()
            self._render_action_row(
                ctx,
                (
                    (
                        "  " + cancel_label + "  ##cancel_build",
                        lambda: self._execute_build_command("build.cancel"),
                        120.0,
                        "build_settings.cancel",
                        can_cancel,
                    ),
                ),
            )
        elif self._build_cancelled:
            ctx.record_semantic_item(
                "status", "Cancelled", False, "build_settings.status", string_value="cancelled"
            )
            self._render_wrapped_message(ctx, t("build.cancelled"))
            self._render_action_row(
                ctx,
                (
                    (
                        "OK##dismiss_cancelled",
                        self._dismiss_build_cancelled,
                        80.0,
                        "build_settings.cancelled.dismiss",
                        True,
                    ),
                ),
            )
        elif self._build_error:
            ctx.record_semantic_item(
                "status", "Failed", False, "build_settings.status", string_value="failed"
            )
            ctx.record_semantic_item(
                "status",
                "Build error",
                False,
                "build_settings.error",
                string_value=str(self._build_error),
            )
            self._render_wrapped_message(
                ctx,
                t("build.failed").format(err=self._build_error),
                color=Theme.ERROR_TEXT,
                height=110.0,
            )
            self._render_action_row(
                ctx,
                (
                    (
                        "OK##dismiss_err",
                        self._dismiss_build_error,
                        80.0,
                        "build_settings.error.dismiss",
                        True,
                    ),
                ),
            )
        elif self._build_output_dir:
            ctx.record_semantic_item(
                "status", "Succeeded", False, "build_settings.status", string_value="succeeded"
            )
            ctx.record_semantic_item(
                "status",
                "Build output",
                False,
                "build_settings.result.output_dir",
                string_value=str(self._build_output_dir),
            )
            self._render_wrapped_message(
                ctx,
                t("build.succeeded").format(path=os.path.basename(self._build_output_dir) + "/"),
                color=Theme.SUCCESS_TEXT,
            )

            def _open_folder():
                import subprocess as _sp
                import sys as _sys
                if _sys.platform == "win32":
                    os.startfile(self._build_output_dir)
                elif _sys.platform == "darwin":
                    _sp.Popen(["open", self._build_output_dir])
                else:
                    _sp.Popen(["xdg-open", self._build_output_dir])

            open_folder_label = t("build.open_folder")
            self._render_action_row(
                ctx,
                (
                    (
                        open_folder_label,
                        _open_folder,
                        140.0,
                        "build_settings.result.open_folder",
                        True,
                    ),
                    (
                        "OK##dismiss_ok",
                        self._dismiss_build_result,
                        80.0,
                        "build_settings.result.dismiss",
                        True,
                    ),
                ),
            )
        else:
            ctx.record_semantic_item(
                "status", "Ready", False, "build_settings.status", string_value="ready"
            )
            can_build = self.can_start_build()
            can_build_and_run = can_build and self.can_run_after_build()

            # Align build buttons to the right
            ctx.same_line(
                max(
                    ctx.get_window_width() - _metric(ctx, 360.0),
                    _metric(ctx, 200.0),
                )
            )

            if not can_build:
                ctx.begin_disabled(True)
            ctx.button(
                "  " + t("build.build") + "  ",
                lambda: self._execute_build_command("build.start"),
                width=_metric(ctx, 140.0),
                height=_metric(ctx, 36.0),
            )
            ctx.record_semantic_item("button", t("build.build"), can_build, "build_settings.build")
            if not can_build:
                ctx.end_disabled()
            ctx.same_line(0, _metric(ctx, 16.0))
            if not can_build_and_run:
                ctx.begin_disabled(True)
            ctx.button(
                "  " + t("build.build_and_run") + "  ",
                lambda: self._execute_build_command("build.start_and_run"),
                width=_metric(ctx, 160.0),
                height=_metric(ctx, 36.0),
            )
            ctx.record_semantic_item(
                "button",
                t("build.build_and_run"),
                can_build_and_run,
                "build_settings.build_and_run",
            )
            if not can_build_and_run:
                ctx.end_disabled()

    def _dismiss_build_error(self):
        self._build_error = None

    def _dismiss_build_cancelled(self):
        self._build_cancelled = False

    def _dismiss_build_result(self):
        self._build_output_dir = None

    # ------------------------------------------------------------------
    # Build execution
    # ------------------------------------------------------------------

    def _execute_build_command(self, command_id: str) -> bool:
        from infernux.engine.interaction import CommandSource

        return self.execute_owned_command(command_id, source=CommandSource.TOOLBAR)

    def can_cancel_build(self) -> bool:
        if not self._building:
            return False
        from infernux.engine.ui.build_preflight_progress import (
            BuildPreflightProgressService,
        )
        return bool(
            BuildPreflightProgressService.instance().is_active
            or not self._cancel_event.is_set()
        )

    def command_cancel_build(self) -> bool:
        if not self.can_cancel_build():
            return False
        from infernux.engine.ui.build_preflight_progress import (
            BuildPreflightProgressService,
        )
        preflight = BuildPreflightProgressService.instance()
        if preflight.is_active:
            preflight.cancel()
            return True
        self._cancel_event.set()
        cancellation = getattr(self, "_build_cancellation", None)
        if cancellation is not None:
            cancellation.cancel()
        return True

    def can_start_build(self) -> bool:
        return bool(
            not self._building
            and self._scenes
            and self._output_dir
            and self._resolved_build_target() is not None
        )

    def can_run_after_build(self) -> bool:
        target = self._resolved_build_target()
        return bool(target is not None and self._is_desktop_target(str(target.id)))

    def command_start_build(self, *, run_after: bool) -> bool:
        if not self.can_start_build():
            return False
        if run_after and not self.can_run_after_build():
            return False
        return self._do_build(run_after=bool(run_after))

    def _format_output_directory_error(self, exc: BuildOutputDirectoryError) -> str:
        if exc.reason == "required":
            return t("build.output_directory_error_required")
        if exc.reason == "path-is-file":
            return t("build.output_directory_error_path_is_file").format(path=exc.path)
        if exc.reason == "path-not-directory":
            return t("build.output_directory_error_not_directory").format(path=exc.path)

        found_line = ""
        if exc.entries:
            found_line = "\n\n" + t("build.output_directory_error_found").format(
                entries=", ".join(exc.entries[:5]) + (", ..." if len(exc.entries) > 5 else "")
            )

        return t("build.output_directory_error_not_empty").format(path=exc.path) + found_line

    def _show_output_directory_error(self, exc: BuildOutputDirectoryError) -> None:
        message = self._format_output_directory_error(exc)
        self._build_error = message

    def _on_build_progress(self, message: str, fraction: float):
        self._build_message = message
        self._build_progress = fraction
        from infernux.engine.ui.engine_status import EngineStatus
        # The Build Settings window owns the only determinate slider.
        # The status bar keeps a text pulse so the editor is not frozen-looking
        # when the utility window is behind another panel.
        EngineStatus.set(
            message or "Building player...",
            -1.0,
            kind="activity",
            source="build",
            priority=20,
        )
        if self._cancel_event.is_set():
            raise BuildCancelled()

    def _prepare_asset_catalog_for_build(self) -> dict:
        """Publish a durable asset catalog before the worker reads the project.

        Asset writes intentionally invalidate ``Library/AssetIndex.json`` until
        the native database has observed the new disk state.  Build startup is
        an ownership boundary: finish coalesced writes and rebuild the derived
        catalog on the editor thread before handing immutable inputs to the
        background builder.
        """
        database = self.services.asset_database
        project_root = get_project_root()
        from infernux.engine.player_build_preflight import publish_player_asset_catalog

        return publish_player_asset_catalog(project_root, database)

    def _make_build_request(self, catalog, target_id: str) -> BuildRequest:
        cancellation = BuildCancellationToken()
        self._build_cancellation = cancellation
        configuration = (
            BuildConfiguration.DEVELOPMENT
            if self._debug_mode
            else BuildConfiguration.RELEASE
        )
        return BuildRequest(
            get_project_root(),
            target_id,
            self._output_dir,
            BuildProfile(
                configuration=configuration,
                debug_symbols=self._debug_mode,
                compress_resources=not self._debug_mode,
                options={
                    **exporter_registry.resolve_options(
                        target_id,
                        dict(self._platform_options.get(target_id, {})),
                        reserved=(),
                    ),
                    "build_settings": self._capture_build_settings(),
                },
            ),
            asset_catalog_entries=catalog["entries"],
            runtime_type_records=catalog["runtime_type_records"],
            cancellation=cancellation,
            progress=self._on_platform_build_progress,
        )

    def _on_platform_build_progress(self, progress) -> None:
        self._build_message = progress.message or "Building player..."
        self._build_progress = max(
            self._build_progress,
            build_progress_fraction(progress),
        )
        from infernux.engine.ui.engine_status import EngineStatus

        EngineStatus.set(
            self._build_message,
            -1.0,
            kind="activity",
            source="build",
            priority=20,
        )
        if self._cancel_event.is_set():
            cancellation = self._build_cancellation
            if cancellation is not None:
                cancellation.cancel()
            raise BuildCancelled("Build cancelled")

    @staticmethod
    def _build_failure_message(result) -> str:
        lines = [
            f"[{item.code}] {item.message}"
            for item in result.diagnostics
            if item.message
        ]
        if not lines:
            lines.append("The platform exporter did not produce a Player artifact.")
        if result.logs:
            lines.extend(("", "Last build output:", *result.logs[-12:]))
        return "\n".join(lines)

    def _launch_desktop_result(self, result) -> None:
        import subprocess

        output = str(result.manifest.get("output_dir", self._output_dir))
        game_name = self._game_name.strip() or os.path.basename(get_project_root())
        executable = game_name + (".exe" if sys.platform == "win32" else "")
        launcher = os.path.join(output, executable)
        if not os.path.isfile(launcher):
            raise RuntimeError(f"Built Player launcher is missing: {launcher}")
        subprocess.Popen([launcher], cwd=output)

    def _begin_asset_catalog_for_build(self):
        """Begin durable writes without blocking the build button callback."""
        from infernux.core.assets import AssetManager

        AssetManager.begin_asset_write_flush()
        return {"database": None, "catalog_started": False, "stage": "writes"}

    def _poll_asset_catalog_for_build(self, state):
        """Advance durability and the worker-backed scan between frames."""
        from infernux.core.assets import AssetManager
        from infernux.renderstack.discovery import discover_effect_features

        if not AssetManager.asset_writes_idle():
            state["stage"] = "writes"
            return None
        database = state.get("database")
        if database is None:
            # Feature discovery has to import Python provider modules on the
            # editor thread, but it now occurs after the modal was presented
            # and never competes with a synchronous filesystem flush.
            discover_effect_features()
            database = self.services.asset_database
            if database is None:
                raise RuntimeError("The editor asset database is unavailable")
            database.begin_refresh()
            state["database"] = database
            state["catalog_started"] = True
            state["stage"] = "scan"
            return None
        if database.refresh_pending and not database.try_commit_refresh():
            state["stage"] = "scan"
            return None
        state["stage"] = "index"
        database.flush_derived_index()
        index_path = str(getattr(database, "asset_index_path", "") or "")
        if not index_path or not os.path.isfile(index_path):
            raise RuntimeError(
                "The editor could not publish the current Library/AssetIndex.json"
            )
        from infernux.engine.runtime_artifact_catalog import load_asset_index

        project_root = get_project_root()
        if not project_root:
            raise RuntimeError("No project root found")
        from infernux.particle.artifact import ParticleArtifactRegistry

        try:
            ParticleArtifactRegistry.ensure_project_compiled(
                project_root,
                raise_on_error=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Particle artifact compile failed: {exc}") from exc
        database.flush_derived_index()
        # Snapshot now. A later document transaction can invalidate
        # AssetIndex.json before the worker starts; the frozen entries are
        # the published catalog, not the live file.
        from infernux.engine.player_build_preflight import capture_player_build_inputs

        return capture_player_build_inputs(
            project_root, load_asset_index(project_root), path=index_path,
        )

    def _do_build(self, *, run_after: bool) -> bool:
        if self._building:
            return False
        target = self._synchronize_build_target(persist=True)
        if target is None:
            self._build_error = "No Player build target is currently available"
            return False
        target_id = str(target.id)
        if run_after and not self._is_desktop_target(target_id):
            self._build_error = "Build And Run is available only for the current desktop target"
            return False
        self._building = True
        self._build_progress = 0.0
        self._build_message = "Starting build..."
        self._build_cancelled = False
        self._build_error = None
        self._build_output_dir = None
        self._cancel_event.clear()
        self._build_cancellation = None
        self._active_build_target = target_id
        from infernux.engine.ui.engine_status import EngineStatus
        EngineStatus.set(
            self._build_message,
            -1.0,
            kind="activity",
            source="build",
            priority=20,
        )

        if not get_project_root():
            self._building = False
            self._build_error = "No project root found"
            EngineStatus.flash(
                self._build_error,
                0.0,
                duration=2.5,
                source="build",
                priority=20,
            )
            return False

        def _fail_preflight(exc: Exception) -> bool:
            self._building = False
            self._build_cancellation = None
            self._active_build_target = ""
            if isinstance(exc, BuildOutputDirectoryError):
                self._show_output_directory_error(exc)
            else:
                self._build_error = str(exc)
            EngineStatus.flash(
                self._build_error or "Build preparation failed",
                0.0,
                duration=3.0,
                kind="error",
                source="build",
                priority=20,
            )
            return False

        def _start_worker(request: BuildRequest):
            def _run():
                try:
                    service = BuildService(exporter_registry)
                    plan = service.create_plan(request)
                    result = service.execute(request, plan)
                    if not result.success:
                        self._build_error = self._build_failure_message(result)
                        return
                    self._build_output_dir = request.output_dir
                    if run_after:
                        self._launch_desktop_result(result)
                except BuildCancelled:
                    self._build_cancelled = True
                except BuildUnavailableError as exc:
                    self._build_error = "\n".join(
                        f"[{item.code}] {item.message}"
                        for item in exc.diagnostics
                    )
                except BuildOutputDirectoryError as exc:
                    self._show_output_directory_error(exc)
                except Exception as exc:
                    self._build_error = str(exc)
                finally:
                    self._build_cancellation = None
                    self._active_build_target = ""
                    self._building = False
                    if self._build_cancelled:
                        EngineStatus.flash(
                            "Build cancelled",
                            -1.0,
                            duration=2.0,
                            kind="warning",
                            source="build",
                            priority=20,
                        )
                    elif self._build_error:
                        EngineStatus.flash(
                            "Build failed",
                            0.0,
                            duration=3.0,
                            source="build",
                            priority=20,
                        )
                    else:
                        EngineStatus.flash(
                            "Build completed",
                            1.0,
                            duration=2.0,
                            source="build",
                            priority=20,
                        )

            threading.Thread(target=_run, daemon=True).start()

        def _prepare_and_start(catalog):
            try:
                request = self._make_build_request(catalog, target_id)
                _start_worker(request)
            except Exception as exc:
                return _fail_preflight(exc)
            return True

        # A modal is deliberately presented before catalog work begins.  It
        # makes the build boundary explicit and blocks unrelated authoring
        # commands while the immutable Player catalog is being created.
        from infernux.engine.ui.build_preflight_progress import (
            BuildPreflightProgressService,
        )

        def _complete_preflight(ok: bool, result: object, message: str) -> None:
            if not ok:
                self._building = False
                self._build_cancellation = None
                self._active_build_target = ""
                self._build_cancelled = message == "Build preparation cancelled"
                if not self._build_cancelled:
                    self._build_error = message or "Build preparation failed"
                return
            if result in (None, "", {}):
                _fail_preflight(RuntimeError("The asset catalog was not published"))
                return
            _prepare_and_start(result)

        if not BuildPreflightProgressService.instance().begin(
            begin_scan=self._begin_asset_catalog_for_build,
            poll_scan=self._poll_asset_catalog_for_build,
            complete=_complete_preflight,
        ):
            self._building = False
            self._active_build_target = ""
            self._build_error = "Another editor transaction is already running"
            EngineStatus.flash(self._build_error, 0.0, duration=2.5, kind="warning")
            return False
        return True

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _add_scene(self, path: str):
        abs_path = resolved_path(path)
        if not abs_path.lower().endswith(".scene"):
            return
        root = get_project_root()
        assets_root = resolved_path(os.path.join(root, "Assets")) if root else ""
        if not root or not is_path_within(abs_path, assets_root, allow_root=False):
            Debug.log_warning(
                f"Build scene must be inside the project Assets folder: {path}"
            )
            return
        scene_guid = str(
            self.services.asset_database.get_guid_from_path(abs_path) or ""
        ).strip()
        if not scene_guid:
            Debug.log_warning(
                f"Build scene has not been imported into the Asset Database: {path}"
            )
            return
        if scene_guid in self._scenes:
            return
        self._scenes.append(scene_guid)
        self._save()
