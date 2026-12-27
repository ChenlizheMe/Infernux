"""Committed font assets must refresh both native faces and text layout."""
from pathlib import Path
import shutil
import time

import pytest

from infernux.core.asset_ref import create_asset_ref
from infernux.core.assets import AssetManager
from infernux.ui import UIText
from infernux.ui.enums import TextResizeMode
from model_test_support import remove_model_test_folder


FONTS = Path(__file__).resolve().parents[2] / "external/imgui_for_infernux/misc/fonts"
SAMPLE = "WWWWWWiiiiii"


def test_script_glyphs_follow_published_changes_and_reuse_library(tmp_path, monkeypatch):
    from infernux.engine import script_glyphs

    assets = tmp_path / "Assets"
    assets.mkdir()
    path = assets / "hud.py"
    path.write_text("def hud(): return ('门', {'灯', '伞'})", encoding="utf-8")
    glyphs = script_glyphs.ProjectScriptGlyphs(tmp_path)
    glyphs.prepare((assets,))
    assert set("门灯伞") <= set(glyphs.characters)
    scan = script_glyphs.ProjectScriptGlyphs(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(script_glyphs, "_file_chars", lambda _: pytest.fail("recompiled unchanged script"))
        scan.prepare((assets,))
        assert scan.characters == glyphs.characters

    path.write_text("title = '桥'", encoding="utf-8")
    scan.changed(path, "modified")
    assert "桥" in scan.characters and "门" not in scan.characters
    path.unlink()
    scan.changed(path, "deleted")
    assert scan.characters == ""
    scan.flush()


@pytest.mark.parametrize("force_store", [True, False], ids=["stored", "compressed"])
def test_player_font_reference_materializes_only_guid_payload_once(tmp_path, monkeypatch, force_store):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine import platform_player_bootstrap
    from infernux.ui import ui_font_asset

    root = tmp_path / "PlayerCache"
    guid = "38f859fb07304f9fbb119d23705e124a"
    relative = f"Library/Artifacts/Blob/{guid}.ttf"
    path = root / relative
    unrelated = root / "Assets/Unrequested.ttf"
    data = (FONTS / "ProggyClean.ttf").read_bytes()
    archive = tmp_path / "Content.inxpkg"
    write_streaming_inxpack([(relative, data), ("Assets/Unrequested.ttf", data)], archive,
                           force_store=force_store)
    registry = VfsRegistry.instance()
    mount = registry.mount_inxpack(str(root), archive)
    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(root))
    monkeypatch.setattr(ui_font_asset.Application, "is_player", staticmethod(lambda: True))
    monkeypatch.setattr(ui_font_asset, "resolve_runtime_asset_guid", lambda value: str(path) if value == guid else None)
    monkeypatch.setattr(ui_font_asset, "_materialized_player_fonts", set())
    reference = create_asset_ref("Font", guid=guid)
    try:
        assert registry.exists(str(path)) and not path.is_file()
        assert ui_font_asset.ui_font_reference_path(reference) == str(path)
        assert path.read_bytes() == data
        assert not unrelated.exists()
        # Repeated layout/render queries keep the already-materialized path
        # without probing the filesystem or reopening the archive.
        with monkeypatch.context() as cached:
            cached.setattr(platform_player_bootstrap, "_materialize_project_files",
                           lambda *_: pytest.fail("cached Player font was materialized again"))
            assert ui_font_asset.ui_font_reference_path(reference) == str(path)
        missing = create_asset_ref("Font", guid="fc8cb7a69a9147468d4ca6ebdaf70694")
        with pytest.raises(ui_font_asset.FontAssetUnavailable, match="absent from the Player catalog"):
            ui_font_asset.ui_font_reference_path(missing)
    finally:
        registry.unmount(mount)


@pytest.fixture
def font_assets(engine, tmp_path, monkeypatch):
    database = engine.get_asset_database()
    monkeypatch.setattr(AssetManager, "_engine", engine)
    monkeypatch.setattr(AssetManager, "_asset_database", database)
    root = Path(database.assets_root) / tmp_path.name
    root.mkdir()
    yield database, root, engine.get_screen_ui_renderer()
    remove_model_test_folder(database, root)


def _import(database, path, filename):
    shutil.copyfile(FONTS / filename, path)
    result = AssetManager.import_asset(str(path), database=database)
    assert result, result.error
    return create_asset_ref("Font", guid=result.guid)


def test_consecutive_glyph_uploads_and_atlas_replacement_keep_retained_packets(font_assets, engine):
    from infernux.lib import ScreenUIList
    from infernux.resources import engine_ui_font_path, engine_font_cjk_path, engine_mono_font_path

    _database, root, renderer = font_assets
    path = root / "ConsecutiveGlyphs.ttf"
    shutil.copyfile(FONTS / "Roboto-Medium.ttf", path)
    packets = []

    def capture(text):
        renderer.begin_command_packet()
        renderer.add_text(ScreenUIList.Overlay, 0, 0, 240, 80, text,
                          1, 1, 1, 1, 0, 0, 24, 0, 0, False, False,
                          str(path), 1.2, 0, False)
        packet = renderer.end_command_packet()
        assert packet is not None
        packets.append(packet)

    # Establish the graphical host's first-frame ImGui draw/font publication
    # state before direct packet capture.
    engine.tick(1 / 60)
    renderer.begin_frame(320, 180)
    # No tick, rendering or receipt drain between the batches: later updates
    # must synchronize previous copy writes even before the first reader.
    for text in ("Aα", "Bβ", "Cγ"):
        capture(text)
    previous_epoch = renderer.command_packet_epoch()
    try:
        engine.set_gui_fonts(engine_ui_font_path, engine_font_cjk_path, engine_mono_font_path, 19)
        assert renderer.command_packet_epoch() != previous_epoch
        capture("Dδ")
        renderer.begin_frame(320, 180)
        renderer.append_command_packets(packets, [1.0] * len(packets))
        assert renderer.has_commands(ScreenUIList.Overlay)
    finally:
        # Drop the replayed overlay before returning the shared renderer.
        renderer.begin_frame(320, 180)
        engine.set_gui_fonts(engine_ui_font_path, engine_font_cjk_path, engine_mono_font_path, 16)


def test_same_guid_font_update_refreshes_native_and_intrinsic_layout(font_assets):
    database, root, renderer = font_assets
    path = root / "Shared.ttf"
    reference = _import(database, path, "Roboto-Medium.ttf")
    text = UIText()
    text.font, text.text, text.font_size, text.resize_mode = reference, SAMPLE, 24, TextResizeMode.AutoWidth
    text.resolve_text_layout(renderer.measure_text)
    before = text.get_resolved_size()[0]
    expected = renderer.measure_text(SAMPLE, 24, 0, str(FONTS / "Cousine-Regular.ttf"))[0]
    assert abs(before-expected) > 5
    epoch = renderer.command_packet_epoch()
    shutil.copyfile(FONTS / "Cousine-Regular.ttf", path)
    result = AssetManager.reimport_asset(str(path), database=database)
    assert result and result.guid == reference.guid
    assert renderer.command_packet_epoch()[0] > epoch[0]
    text.resolve_text_layout(renderer.measure_text)  # Normal cache path, not forced measurement.
    assert text.get_resolved_size()[0] == pytest.approx(expected, abs=.01)
    assert renderer.measure_text(SAMPLE, 24, 0, str(path))[0] == pytest.approx(expected, abs=.01)


def test_missing_font_arrival_delete_restore_and_move(font_assets):
    database, root, renderer = font_assets
    path = root / "Arriving.ttf"
    assert renderer.measure_text(SAMPLE, 24, 0, str(path)) == (0., 0.)
    reference = _import(database, path, "Roboto-Medium.ttf")
    expected = renderer.measure_text(SAMPLE, 24, 0, str(FONTS / "Roboto-Medium.ttf"))[0]
    assert renderer.measure_text(SAMPLE, 24, 0, str(path))[0] == pytest.approx(expected)
    text = UIText()
    text.font, text.text, text.font_size, text.resize_mode = reference, SAMPLE, 24, TextResizeMode.AutoWidth
    text.resolve_text_layout(renderer.measure_text)
    sidecar = Path(str(path)+".meta").read_bytes()
    path.unlink()  # Watcher publication follows the external filesystem edit.
    assert AssetManager.delete_asset(str(path), database=database)
    with pytest.raises(FileNotFoundError, match=reference.guid):
        text.resolve_text_layout(renderer.measure_text)
    assert renderer.measure_text(SAMPLE, 24, 0, str(path)) == (0., 0.)
    Path(str(path)+".meta").write_bytes(sidecar)
    restored = _import(database, path, "Cousine-Regular.ttf")
    assert restored.guid == reference.guid
    expected = renderer.measure_text(SAMPLE, 24, 0, str(FONTS / "Cousine-Regular.ttf"))[0]
    text.resolve_text_layout(renderer.measure_text)
    assert text.get_resolved_size()[0] == pytest.approx(expected)
    renamed = root / "Renamed.ttf"
    path.rename(renamed)
    moved = AssetManager.move_asset(str(path), str(renamed), database=database)
    assert moved, moved.error
    text.resolve_text_layout(renderer.measure_text)
    assert text.get_resolved_size()[0] == pytest.approx(expected)
    assert renderer.measure_text(SAMPLE, 24, 0, str(path)) == (0., 0.)


def test_fallback_face_update_invalidates_text_measurement(font_assets):
    from infernux.resources import engine_font_path

    database, root, renderer = font_assets
    primary = _import(database, root / "ASCII.ttf", "ProggyClean.ttf")
    fallback = _import(database, root / "Fallback.ttf", "Roboto-Medium.ttf")
    text = UIText()
    text.font, text.fallback_fonts = primary, [fallback]
    text.text, text.font_size, text.resize_mode = "ΩΩΩΩΩΩ", 24, TextResizeMode.AutoWidth
    text.resolve_text_layout(renderer.measure_text)
    before = text.get_resolved_size()[0]
    shutil.copyfile(FONTS / "Cousine-Regular.ttf", root / "Fallback.ttf")
    assert AssetManager.reimport_asset(str(root / "Fallback.ttf"), database=database)
    expected = renderer.measure_text(text.text, 24, 0, str(root / "ASCII.ttf"), 1.2, 0,
                                     [str(FONTS / "Cousine-Regular.ttf"), str(engine_font_path)])[0]
    assert abs(before-expected) > 1
    text.resolve_text_layout(renderer.measure_text)
    assert text.get_resolved_size()[0] == pytest.approx(expected, abs=.01)


def test_default_face_completes_the_authored_mixed_language_chain(font_assets, monkeypatch):
    from infernux.resources import engine_font_path
    from infernux.ui.ui_font_asset import ui_font_paths

    database, root, renderer = font_assets
    primary = _import(database, root / "Latin.ttf", "ProggyClean.ttf")
    fallback = _import(database, root / "Greek.ttf", "Roboto-Medium.ttf")
    text = UIText()
    text.font, text.fallback_fonts = primary, [fallback]
    text.text, text.font_size, text.resize_mode = "S中Ω", 24, TextResizeMode.AutoWidth
    font, fallbacks = ui_font_paths(text)
    assert Path(font) == root / "Latin.ttf"
    assert list(map(Path, fallbacks)) == [root / "Greek.ttf", Path(engine_font_path)]
    expected = sum(renderer.measure_text(value, 24, 0, face)[0] for value, face in (
        ("S", font), ("中", str(engine_font_path)), ("Ω", fallbacks[0])))
    text.resolve_text_layout(renderer.measure_text)
    assert text.get_resolved_size()[0] == pytest.approx(expected, abs=.01)
    from infernux.ui import ui_font_asset

    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(ui_font_asset.os.path, "isfile", lambda *_: pytest.fail("cached font was stat'ed"))
        assert ui_font_paths(text) == (font, fallbacks)
    text.font, text.fallback_fonts = None, []
    assert ui_font_paths(text) == (str(engine_font_path), [])


def test_filesystem_watcher_publishes_font_revision(font_assets, engine, monkeypatch):
    import threading
    from watchdog.observers import Observer
    from infernux.engine.resources_manager import ResourceChangeHandler

    database, root, renderer = font_assets
    path = root / "Watched.ttf"
    reference = _import(database, path, "Roboto-Medium.ttf")
    text = UIText()
    text.font, text.text, text.font_size, text.resize_mode = reference, SAMPLE, 24, TextResizeMode.AutoWidth
    text.resolve_text_layout(renderer.measure_text)
    observed = threading.Event()

    class Handler(ResourceChangeHandler):
        def on_modified(self, event):
            super().on_modified(event)
            if not event.is_directory and Path(event.src_path) == path:
                observed.set()

    handler = Handler(engine, project_path=str(root.parent.parent))
    observer = Observer()
    observer.schedule(handler, str(root), recursive=False)
    expected = renderer.measure_text(SAMPLE, 24, 0, str(FONTS / "Cousine-Regular.ttf"))[0]
    observer.start()
    try:
        shutil.copyfile(FONTS / "Cousine-Regular.ttf", path)
        assert observed.wait(5), "Native filesystem watcher did not observe the committed font write"
        deadline = time.monotonic() + 5
        while text.get_resolved_size()[0] != pytest.approx(expected):
            assert time.monotonic() < deadline, "The watched font revision did not publish"
            handler.process_pending_reloads()
            engine.tick(0.016)
            text.resolve_text_layout(renderer.measure_text)
            time.sleep(0.001)
    finally:
        observer.stop()
        observer.join(5)
    assert not observer.is_alive()
    assert text.get_resolved_size()[0] == pytest.approx(expected)
    # Warm text layout does not resolve or stat the font again.
    import infernux.ui.ui_font_asset as fonts

    monkeypatch.setattr(fonts, "ui_font_paths", lambda *_: pytest.fail("warm layout re-resolved font files"))
    for _ in range(30):
        assert not text.resolve_text_layout(renderer.measure_text)


def test_live_gui_releases_changed_fonts_after_submitted_frames(font_assets, engine, scene):
    from infernux.lib import InxGUIRenderable
    from infernux.renderstack import RenderStackPipeline

    database, root, renderer = font_assets
    path = root / "Live.ttf"
    _import(database, path, "Roboto-Medium.ttf")
    names = ("Roboto-Medium.ttf", "Cousine-Regular.ttf")
    widths = [renderer.measure_text(SAMPLE, 24, 0, str(FONTS / name))[0] for name in names]
    assert abs(widths[0]-widths[1]) > 5
    samples, errors = [], []
    phase, sample_start = 0, 0

    class Panel(InxGUIRenderable):
        def on_render(self, ctx):
            ctx.set_next_window_pos(0, 0, 1, 0, 0)
            ctx.set_next_window_size(64, 64, 1)
            ctx.begin_window("Font revision GPU fixture", True, 0)
            try:
                samples.append(ctx.calc_text_size(SAMPLE, 24, str(path))[0])
                ctx.draw_text_ex_aligned(8, 29, 60, 62, SAMPLE, 1, 1, 1, 1,
                                         font_size=24, font_path=str(path))
            finally:
                ctx.end_window()

    panel = Panel()
    pipeline = RenderStackPipeline()

    def after_draw():
        nonlocal phase, sample_start
        try:
            # A host callback without a GUI draw still has the last width.
            # Require two real draws of each revision before replacing it.
            assert len(samples) < 100 and time.monotonic() < deadline, (phase, len(samples))
            if len(samples) < sample_start + 2:
                return
            assert samples[-1] == pytest.approx(widths[phase % 2], abs=.01)
            if phase == 8:
                engine.exit()
                return
            phase += 1
            sample_start = len(samples)
            shutil.copyfile(FONTS / names[phase % 2], path)
            assert AssetManager.reimport_asset(str(path), database=database)
        except BaseException as error:
            errors.append(error)
            engine.exit()

    try:
        engine.set_render_pipeline(pipeline)
        engine.register_gui_renderable("font-reload-test", panel, 0)
        deadline = time.monotonic() + 30
        engine.set_post_draw_callback(after_draw)
        engine.run()
        assert not errors, repr(errors)
        assert phase == 8 and len(samples) >= 18
    finally:
        engine.set_post_draw_callback(None)
        engine.unregister_gui_renderable("font-reload-test")
        engine.set_render_pipeline(None)
