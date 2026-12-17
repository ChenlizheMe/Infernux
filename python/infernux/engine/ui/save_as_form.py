"""Shared presentation and input routing for editor Save As forms."""

from __future__ import annotations

import os
from dataclasses import dataclass

from infernux.engine.i18n import t
from ._dialogs import is_synthetic_input_frame, save_file_dialog
from .editor_modal import (
    EditorModalAction,
    begin_editor_modal,
    end_editor_modal,
    editor_modal_body,
    render_editor_modal_actions,
)


@dataclass
class SaveAsForm:
    """Editor and native presentation state for one Save As transaction."""

    folder: str = "Assets"
    name: str = ""
    error: str = ""
    editor_open: bool = False
    request_open: bool = False
    focus_name: bool = False
    native_pending: bool = False

    @classmethod
    def open(cls, name: str) -> SaveAsForm:
        synthetic = is_synthetic_input_frame()
        return cls(name=name, editor_open=synthetic, request_open=synthetic,
                   focus_name=synthetic, native_pending=not synthetic)

    @property
    def active(self) -> bool:
        return self.editor_open or self.native_pending

    def render(self, ctx, *, title, prefix, semantic_id, widget_id, asset_label,
               save, finish, cancel, native):
        if self.native_pending:
            self.native_pending = False
            native()
            return
        if not self.editor_open:
            return
        request_open, self.request_open = self.request_open, False
        if not begin_editor_modal(ctx, popup_id=f"{title}###{prefix.replace('.', '_')}", title=title,
                                  semantic_id=semantic_id, request_open=request_open, height=280.0):
            return
        with editor_modal_body(ctx):
            ctx.text_wrapped(t("editor.asset_save.message").format(asset=asset_label))
            ctx.spacing()
            folder_label = t("editor.asset_save.folder")
            self.folder = ctx.text_input(f"{folder_label}##{widget_id}_folder", self.folder, 512)
            ctx.record_semantic_item("text_input", folder_label, True, f"{prefix}.folder")
            if self.focus_name:
                ctx.set_keyboard_focus_here()
                self.focus_name = False
            name_label = t("editor.asset_save.name")
            self.name = ctx.text_input(f"{name_label}##{widget_id}_name", self.name, 256)
            ctx.record_semantic_item("text_input", name_label, True, f"{prefix}.name")
            if self.error:
                ctx.spacing()
                ctx.text_wrapped(self.error)

        def submit():
            if save():
                ctx.close_current_popup()
                finish()

        def dismiss():
            ctx.close_current_popup()
            cancel()

        render_editor_modal_actions(ctx, (
            EditorModalAction(t("editor.unsaved.cancel"), "cancel", dismiss, kind="ghost"),
            EditorModalAction(t("editor.unsaved.save"), "confirm", submit, kind="primary"),
        ), semantic_prefix=prefix)
        end_editor_modal(ctx)

    def choose_file(self, *, title, label, extension, project_root):
        pattern = f"*.{extension}"
        filters = f"{label} ({pattern})"
        filename = self.name if self.name.lower().endswith(f".{extension}".lower()) else f"{self.name}.{extension}"
        return save_file_dialog(title=title, win32_filter=f"{filters}\0{pattern}\0\0",
                      initial_dir=os.path.join(project_root, "Assets"), default_filename=filename,
                      default_ext=extension, tk_filetypes=[(filters, pattern)])
