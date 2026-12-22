"""Confirmation content cannot push modal decisions outside the visible footer."""
import pytest

from infernux.engine.ui.editor_modal import (
    EditorModalAction, editor_modal_body, render_editor_modal_actions,
)
from infernux.engine.ui.theme import Theme
from infernux.engine.ui.unsaved_changes_dialog import render_unsaved_changes_dialog
from tests.python.test_editor_restart_and_progress_modal import _FakeGuiContext


class LayoutContext(_FakeGuiContext):
    def __init__(self, dpi):
        super().__init__()
        self.dpi=dpi
        self.y=40*dpi
        self.bottom=210*dpi
        self.x=16*dpi
        self.child=None
        self.button_bounds=[]
        self.separators=0

    def get_dpi_scale(self):return self.dpi
    def get_content_region_avail_height(self):return self.bottom-self.y
    def get_content_region_avail_width(self):return 528*self.dpi
    def get_cursor_pos_y(self):return self.y
    def get_cursor_pos_x(self):return self.x
    def set_cursor_pos_y(self, value):self.y=value
    def set_cursor_pos_x(self, value):self.x=value
    def calc_text_width(self,text):return len(text)*8*self.dpi

    def begin_child(self,label,width=0,height=0,border=False):
        self.child=(self.y,height,self.bottom)
        self.y=0
        self.bottom=height
        self.calls.append(('body',height))
        return True

    def text_wrapped(self,text):
        self.y += (1+len(text)//60)*20*self.dpi

    def label(self,text):self.text_wrapped(text)
    def text_input(self,label,value,capacity):
        self.y+=26*self.dpi
        return value
    def set_keyboard_focus_here(self):pass

    def end_child(self):
        start,height,bottom=self.child
        self.calls.append(('body_content_height',self.y,height))
        self.y=start+height+Theme.MODAL_ITEM_SPC[1]*self.dpi
        self.bottom=bottom
        self.child=None
        self.calls.append(('end_child',))

    def separator(self):self.separators+=1

    def same_line(self,*args):pass

    def _native_bar(self,fraction,height,overlay):
        super()._native_bar(fraction,height,overlay)
        self.y+=height*self.dpi

    def _native_row(self,status):
        super()._native_row(status)
        self.text_wrapped(status)

    def button(self,label,callback,width=0,height=0):
        self.button_bounds.append((label,self.y,self.y+height))
        return super().button(label,callback,width,height)


@pytest.mark.parametrize('dpi',[1.0,1.5,2.0])
def test_long_unsaved_error_preserves_visible_footer_and_cancel_callback(dpi):
    ctx=LayoutContext(dpi)
    ctx._buttons_to_click.add('##cancel')
    selected=render_unsaved_changes_dialog(ctx,popup_id='Unsaved###long',semantic_prefix='test.close',
        document_title='Very long scene name '*20,action='exit',error='Detailed failure\n'*100,request_open=True)
    assert selected=='cancel'
    assert ctx.child is None and ctx.separators==1
    assert len(ctx.button_bounds)==3
    assert all(bottom<=ctx.bottom+1e-6 for _label,_top,bottom in ctx.button_bounds)
    assert [label.rsplit('##',1)[-1] for label,_top,_bottom in ctx.button_bounds]==['discard','cancel','save']
    assert ('end_popup',) in ctx.calls


@pytest.mark.parametrize('dpi',[1.0,1.5,2.0])
@pytest.mark.parametrize('kind',['build','reload','blocked','install','asset_import'])
def test_activity_long_content_scrolls_without_hiding_cancel(dpi,kind):
    from types import SimpleNamespace
    from infernux.engine.ui.build_preflight_progress import BuildPreflightProgressService
    from infernux.engine.ui.plugin_reload_progress import PluginReloadProgressService
    from infernux.engine.ui.plugin_install_progress import PluginInstallProgressService
    from infernux.engine.ui.asset_import_progress import AssetImportProgressService

    ctx=LayoutContext(dpi)
    ctx._buttons_to_click.update(('cancel','dismiss'))
    selected=[]
    long_text='Detailed progress and file paths\n'*100
    if kind=='build':
        owner=object.__new__(BuildPreflightProgressService)
        owner._transaction=SimpleNamespace(presented_phase='',phase='running',message=long_text,progress=.4)
    elif kind=='reload':
        owner=object.__new__(PluginReloadProgressService)
        owner._transaction=SimpleNamespace(presented_phase='',phase='running',message=long_text,progress=.4,
                                            index=1,references=['plugin'])
    elif kind=='asset_import':
        owner=object.__new__(AssetImportProgressService)
        owner._transaction=SimpleNamespace(title='Import',presented_phase='',phase='running',
                                            message=long_text,progress=.4,path=long_text)
    else:
        owner=object.__new__(PluginInstallProgressService)
        owner._blocked_message=long_text if kind=='blocked' else ''
        owner._transaction=SimpleNamespace(presented_phase='',phase='running',stage='install',progress=.4,
                                            detail=long_text,label=long_text,history=[long_text]*4)
    owner.cancel=lambda:selected.append('cancel')
    assert owner.render(ctx)
    assert ctx.child is None and ('end_popup',) in ctx.calls
    content=next(item for item in ctx.calls if item[0]=='body_content_height')
    assert content[1]>content[2]
    if kind in ('install','asset_import'):
        assert not ctx.button_bounds and not selected
        assert content[2]==170*dpi
    else:
        assert selected==['cancel'] and len(ctx.button_bounds)==1
        assert all(bottom<=ctx.bottom+1e-6 for _label,_top,bottom in ctx.button_bounds)


def test_body_closes_its_region_on_error_without_closing_the_owning_popup():
    ctx=LayoutContext(1)
    with pytest.raises(ValueError,match='body failed'):
        with editor_modal_body(ctx):
            raise ValueError('body failed')
    assert ctx.child is None
    assert ('end_child',) in ctx.calls and ('end_popup',) not in ctx.calls


def test_action_layout_without_confirmation_body_remains_available_to_activity_modals():
    ctx=LayoutContext(1)
    render_editor_modal_actions(ctx,[EditorModalAction('Cancel','cancel',lambda:None)],semantic_prefix='activity')
    assert ctx.child is None and not any(call[0]=='body' for call in ctx.calls)
    assert len(ctx.button_bounds)==1


@pytest.mark.parametrize('kind',['scene','asset'])
def test_save_forms_share_one_visible_footer_with_long_errors_and_cancel(kind, monkeypatch):
    from types import SimpleNamespace
    from infernux.engine.scene_manager import SceneFileManager
    from infernux.engine.ui.asset_save_dialog import AssetSaveAsDialog
    from infernux.engine.ui import save_as_form
    monkeypatch.setattr(save_as_form, 'is_synthetic_input_frame', lambda: True)

    ctx=LayoutContext(1.5)
    ctx._buttons_to_click.add('##cancel')
    cancelled=[]
    if kind=='scene':
        form=save_as_form.SaveAsForm.open('Scene')
        form.error='Cannot save this scene\n'*100
        owner=SimpleNamespace(_save_as_form=form,_SAVE_AS_MODAL_ID='scene.save_as',
            _save_with_native_dialog=None,_submit_save_as_form=None,_reset_save_as_state=None,
            _cancel_save_as=lambda:cancelled.append('scene'))
        SceneFileManager.render_save_as_popup(owner,ctx)
    else:
        owner=AssetSaveAsDialog('test.asset','Material')
        owner._form=save_as_form.SaveAsForm.open('Material')
        owner._form.error='Cannot save this material\n'*100
        owner._cancel_callback=lambda:cancelled.append('asset')
        owner.render(ctx)
        assert not owner.is_open
    assert cancelled==[kind]
    assert ctx.child is None and ctx.separators==1
    assert [label.rsplit('##',1)[-1] for label,_top,_bottom in ctx.button_bounds]==['cancel','confirm']
    assert all(bottom<=ctx.bottom+1e-6 for _label,_top,bottom in ctx.button_bounds)
