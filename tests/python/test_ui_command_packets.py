"""Retained UI extraction must match a fresh submission after every mutation."""

from types import SimpleNamespace

import pytest

from infernux.ui.ui_texture_cache import UITextureCache


def test_ready_atlas_reused_only_within_one_observed_packet():
    from unittest.mock import Mock

    cache = UITextureCache()
    query = Mock(side_effect=[(0, True), (7, False), (8, False), (9, False), (10, False)])
    native = SimpleNamespace(_get_imported_texture_ui_texture_id=query)
    engine = SimpleNamespace(get_native_engine=lambda: native)
    cache.begin_command_packet()
    assert cache._get_imported(engine, "atlas") == 0
    assert cache._get_imported(engine, "atlas") == 7
    assert cache._get_imported(engine, "atlas") == 7
    cache.invalidate("atlas")
    assert cache._get_imported(engine, "atlas") == 8
    assert cache.end_command_packet() == {"atlas": (8, False)}
    cache.begin_command_packet()
    assert cache._get_imported(engine, "atlas", observe=False) == 9
    assert cache._get_imported(engine, "atlas") == 10
    assert cache.end_command_packet() == {"atlas": (10, False)}


class Renderer:
    def __init__(self):
        self.key = None
        self.commands = []
        self.measures = 0
        self.capture = None
        self.font_epoch = 1
        self.captures = 0
        self.appends = 0
        self.material_resets = 0

    def command_packet_epoch(self):
        return self.font_epoch

    def begin_command_packet(self):
        assert self.capture is None
        self.capture = []
        self.captures += 1

    def end_command_packet(self):
        packet = tuple(self.capture)
        self.capture = None
        return packet

    def abort_command_packet(self):
        self.capture = None
        self.key = None

    def append_command_packets(self, packets, opacities):
        self.appends += 1
        alpha_indices = {"add_text": 9, "add_image": 13, "add_filled_rect": 8}
        for packet, opacity in zip(packets, opacities, strict=True):
            if opacity <= 0:
                continue
            for command in packet:
                name, args, kwargs = self.resolve(command)
                if opacity < 1 and name in alpha_indices:
                    index = alpha_indices[name]
                    args = args[:index] + (args[index] * opacity,) + args[index + 1:]
                self.commands.append((name, args, kwargs))

    @staticmethod
    def resolve(command):
        name, args, kwargs = command
        if name == "world_object":
            obj, pivot_x, pivot_y = args
            element = next(c for c in obj.get_py_components() if hasattr(c, "world_ui_matrix"))
            return "begin_world_element", (element.world_ui_matrix(), pivot_x, pivot_y, 1 << obj.layer), kwargs
        return command

    def begin_world_object(
        self, obj, pivot_x, pivot_y, always_on_top=False, billboard=False, constant_screen_size=False,
        ignored_occluder_id=0,
    ):
        policies = {}
        if always_on_top:
            policies["always_on_top"] = True
        if billboard:
            policies["billboard"] = True
        if constant_screen_size:
            policies["constant_screen_size"] = True
        if ignored_occluder_id:
            policies["ignored_occluder_id"] = ignored_occluder_id
        command = ("world_object", (obj, pivot_x, pivot_y), policies)
        if self.capture is None:
            self.commands.append(self.resolve(command))
        else:
            self.capture.append(command)

    def begin_frame_cached(self, width, height, revision):
        key = width, height, revision, self.font_epoch
        cached = key == self.key
        self.key = key
        return cached

    def begin_frame(self, *_):
        self.key = None

    def measure_text(self, text, size, *_):
        self.measures += 1
        return len(text) * size * 0.5, size

    def set_material_binding(self, list_id, guid, *args):
        if guid:
            output = self.commands if self.capture is None else self.capture
            output.append(("set_material_binding", (list_id, guid, *args), {}))
        else:
            self.material_resets += 1

    def __getattr__(self, name):
        if name not in {
            "begin_world_element",
            "end_world_element",
            "push_clip_rect",
            "pop_clip_rect",
            "add_text",
            "add_image",
            "add_filled_rect",
        }:
            raise AttributeError(name)

        def emit(*args, **kwargs):
            output = self.commands if self.capture is None else self.capture
            output.append((name, args, kwargs))

        setattr(self, name, emit)
        return emit


def test_ui_material_generation_rebuilds_screen_and_world_packets(ui):
    from infernux.core.material import Material
    from infernux.ui import UIImage

    element = ui.add()
    revision = [3]
    native = SimpleNamespace(
        guid="ui-authored-guid",
        name="Authored UI",
        file_path="",
        _texture_assets_pending=False,
        get_version=lambda: revision[0],
        _get_render_texture=lambda _name: None,
        has_property=lambda name: name == "albedo_map",
        get_texture=lambda _name: "material-texture",
        shader_name="Authored UI",
        vert_shader_name="ui-vertex-guid",
        frag_shader_name="ui-fragment-guid",
        get_render_state=lambda: SimpleNamespace(alpha_clip_enabled=False, alpha_clip_threshold=0.0),
    )
    material = Material(native)
    element.material = material
    image = ui.add(UIImage)
    image.material = material
    assert element.material is material

    rebuilt, commands = ui.frame()
    assert rebuilt
    assert any(
        command[0] == "set_material_binding" and command[1][1:3] == ("ui-authored-guid", 3) for command in commands
    )
    revision[0] = 4
    rebuilt, commands = ui.frame()
    assert rebuilt
    assert any(
        command[0] == "set_material_binding" and command[1][1:3] == ("ui-authored-guid", 4) for command in commands
    )
    ui.published_textures["material-texture"] = (89, False)
    ui.textures.invalidate("material-texture")
    commands = ui.frame()[1]
    assert ui.extracted == [image]
    assert next(args[1] for name, args, _ in commands if name == "add_image") == 89
    _assert_current_commands_match_fresh(ui, commands)


@pytest.fixture(params=[False, True], ids=["screen", "world"])
def ui(scene, monkeypatch, request):
    from infernux.ui import UICanvas, UIText
    import infernux.lib as lib
    import infernux.engine.runtime_screen_ui as module

    root = scene.create_game_object("Root")
    canvas = None
    if not request.param:
        canvas = UICanvas()
        root.add_py_component(canvas)
    renderer = Renderer()

    class Engine:
        _service_opportunity = 0

        def get_screen_ui_renderer(self):
            return renderer

    engine = Engine()
    manager = SimpleNamespace(
        _current_runtime_world_id=int(scene._runtime_world_id),
        _authoring_runtime_world_id=int(scene._runtime_world_id),
        _runtime_frame_generation=1,
        get_active_scene=lambda: scene,
        simulation_epoch=1,
        is_playing=lambda: False,
        is_paused=lambda: False,
        _is_executing_step=lambda: False,
        get_runtime_persistent_scene=lambda: None,
        _get_preview_scenes=lambda: (),
        scene_count=1,
        get_scene_at=lambda index: scene if index == 0 else None,
    )
    monkeypatch.setattr(lib, "SceneManager", SimpleNamespace(instance=lambda: manager))
    texture_cache = UITextureCache()
    published_textures = {}
    native = SimpleNamespace(
        _get_imported_texture_ui_texture_id=lambda _key, guid: published_textures.get(guid, (71, False)),
    )
    engine.get_native_engine = lambda: native
    monkeypatch.setattr(module, "_get_tex_cache", lambda: texture_cache)
    submission = module.RuntimeScreenUISubmission(engine)
    extracted = []
    dispatch = module._ui_dispatch

    def inspect_dispatch(element, *args, **kwargs):
        extracted.append(element)
        return dispatch(element, *args, **kwargs)

    monkeypatch.setattr(module, "_ui_dispatch", inspect_dispatch)

    def add(cls=UIText, parent=root):
        obj = scene.create_game_object(cls.__name__)
        obj.set_parent(parent)
        element = cls()
        obj.add_py_component(element)
        return element

    def frame():
        engine._service_opportunity += 1
        renderer.commands.clear()
        extracted.clear()
        rebuilt = submission.submit()
        return rebuilt, list(renderer.commands)

    def matches_fresh():
        from infernux.ui.ui_command_packets import UICommandPackets

        rebuilt, actual = frame()
        assert rebuilt
        submission._command_packets = UICommandPackets(texture_cache)
        renderer.key = None
        _, expected = frame()
        assert actual == expected
        return actual

    return SimpleNamespace(
        root=root,
        canvas=canvas,
        world=request.param,
        scene=scene,
        add=add,
        frame=frame,
        matches_fresh=matches_fresh,
        renderer=renderer,
        extracted=extracted,
        submission=submission,
        textures=texture_cache,
        published_textures=published_textures,
    )


def test_retired_hidden_image_stays_released_until_preload_or_draw(ui):
    from infernux.core.asset_ref import TextureRef
    from infernux.ui import UIImage

    image = ui.add(UIImage)
    guid = "retired-image"
    image.texture = TextureRef(guid=guid)
    host = ui.submission._engine_ref()
    native = host.get_native_engine()
    calls = []
    native.has_imgui_texture = lambda name: True
    native.remove_imgui_texture = lambda name: calls.append(("remove", name))

    def query(name, key):
        calls.append(("read", name))
        return ui.published_textures[key]

    native._get_imported_texture_ui_texture_id = query
    ui.published_textures[guid] = (31, False)
    ui.frame()
    assert ui.textures.binding_state(guid) == (31, False)
    for explicit, new_id in ((False, 32), (True, 33)):
        image.opacity = 0.0
        calls.clear()
        ui.textures.release_imported(native, (guid,))
        ui.published_textures[guid] = (new_id, False)
        ui.frame()
        ui.submission.submit(force=True)
        ui.frame()
        assert calls == [("remove", "ui_img|" + guid)]
        assert ui.textures.binding_state(guid) == (0, False)
        if explicit:
            ui.textures.prepare_imported(host, (guid,))
            assert ui.textures.binding_state(guid) == (new_id, False)
        image.opacity = 1.0
        _, commands = ui.frame()
        assert [args[1] for name, args, _ in commands if name == "add_image"] == [new_id]


def test_text_edit_and_font_epoch_preserve_packet_locality(ui, monkeypatch):
    from infernux.ui import ui_command_packets as packets

    labels = [ui.add() for _ in range(40)]
    ui.frame()
    assert ui.renderer.captures == 40
    assert ui.renderer.appends == 1
    assert ui.renderer.material_resets == 0
    measures = ui.renderer.measures
    visits, classifications = [], []
    measure = packets.UICommandPackets.measure
    classify = packets._can_retain_runtime_commands

    def counted_measure(owner, element, *args):
        visits.append(element)
        return measure(owner, element, *args)

    def counted_classify(element):
        classifications.append(element)
        return classify(element)

    monkeypatch.setattr(packets.UICommandPackets, "measure", counted_measure)
    monkeypatch.setattr(packets, "_can_retain_runtime_commands", counted_classify)
    labels[17].color = [0.2, 0.5, 1.0, 1.0]
    assert ui.frame()[0]
    assert ui.extracted == [labels[17]]
    assert ui.renderer.measures == measures
    assert ui.renderer.captures == 41
    assert classifications == []

    visits.clear()
    labels[17].text = "Changed once"
    rebuilt, actual = ui.frame()
    assert rebuilt
    assert visits == [labels[17]]
    assert ui.extracted == [labels[17]]
    assert ui.renderer.measures == measures + 1
    assert ui.renderer.captures == 42
    assert ui.renderer.appends == 3
    assert ui.renderer.material_resets == 0
    assert classifications == []
    assert sum(name == "add_text" for name, _, _ in actual) == 40
    _assert_current_commands_match_fresh(ui, actual)
    assert ui.frame()[0] is False

    captures, appends = ui.renderer.captures, ui.renderer.appends
    ui.renderer.font_epoch += 1
    ui.frame()
    assert ui.renderer.captures == captures + 40
    assert ui.renderer.appends == appends + 1
    assert set(ui.extracted) == set(labels)


def test_hidden_builtin_packets_capture_latest_text_and_ready_texture_on_reveal(ui, monkeypatch):
    from infernux.core.asset_ref import TextureRef
    from infernux.ui import UIImage, TextResizeMode
    from infernux.ui.ui_command_packets import UICommandPackets

    queued = []
    queue_packet = UICommandPackets._queue_packet

    def track_queue(packets, group, index):
        queued.append(index)
        return queue_packet(packets, group, index)

    monkeypatch.setattr(UICommandPackets, '_queue_packet', track_queue)

    label = ui.add()
    label.text = "Short"
    label.resize_mode = TextResizeMode.AutoWidth
    image = ui.add(UIImage)
    label.opacity = image.opacity = 0.0
    image.texture = TextureRef(guid="hidden-texture")
    ui.published_textures["hidden-texture"] = (0, True)
    assert ui.frame() == (True, [])
    assert ui.extracted == []
    hidden_width = label.get_resolved_size()[0]

    label.text = "Edited while hidden"
    assert ui.frame() == (True, [])
    assert ui.extracted == []
    assert queued == []
    assert label.get_resolved_size()[0] > hidden_width
    packets = ui.submission._command_packets
    assert not packets.selected_textures_pending

    label.opacity = image.opacity = 1.0
    _, commands = ui.frame()
    assert [args[5] for name, args, _ in commands if name == "add_text"] == ["Edited while hidden"]
    assert not any(name == "add_image" for name, _, _ in commands)
    assert packets.selected_textures_pending

    image.opacity = 0.0
    ui.frame()
    assert not packets.selected_textures_pending
    ui.published_textures["hidden-texture"] = (83, False)
    ui.textures.invalidate("hidden-texture")
    ui.frame()
    assert image not in ui.extracted

    image.opacity = 1.0
    _, commands = ui.frame()
    assert [args[1] for name, args, _ in commands if name == "add_image"] == [83]
    assert not packets.selected_textures_pending

    image.opacity = 0.0
    image.texture = TextureRef(guid='next-hidden-texture')
    ui.published_textures['next-hidden-texture'] = (0, True)
    ui.frame()
    assert ui.textures.binding_state('next-hidden-texture') == (0, True)
    assert not packets.selected_textures_pending

    ui.published_textures['next-hidden-texture'] = (84, False)
    ui.frame()
    assert ui.textures.binding_state('next-hidden-texture') == (84, False)
    assert image not in ui.extracted
    image.opacity = 1.0
    _, commands = ui.frame()
    assert [args[1] for name, args, _ in commands if name == 'add_image'] == [84]


@pytest.mark.parametrize('ui', [False], indirect=True, ids=['screen'])
def test_atlas_reallocation_preserves_sealed_packets(ui):
    from infernux.ui import UIImage

    text = ui.add()
    image = ui.add(UIImage)
    ui.renderer.font_epoch = (3, 101, 17)
    _, expected = ui.frame()
    group = ui.submission._command_packets.groups[id(ui.canvas)]
    sealed = tuple(group.geometry)
    for atlas in (0, 102):
        ui.renderer.font_epoch = (3, atlas, 17)
        rebuilt, commands = ui.frame()
        assert rebuilt and commands == expected
        assert ui.extracted == []
        assert ui.submission._command_packets.groups[id(ui.canvas)] is group
        assert all(current is previous for current, previous in zip(group.geometry, sealed, strict=True))

    ui.renderer.font_epoch = (4, 103, 17)
    assert ui.frame() == (True, expected)
    assert set(ui.extracted) == {image, text}


def test_image_packets_track_atlas_region_and_async_texture_publication(ui):
    from infernux.core.asset_ref import TextureRef
    from infernux.ui import UIImage
    from infernux.ui.ui_render_dispatch import _editor_render_image

    ui.add()
    image = ui.add(UIImage)
    image.texture = TextureRef(guid="atlas-texture")
    commands = ui.frame()[1]
    draw = next(args for name, args, _ in commands if name == "add_image")
    assert draw[6:10] == (0.0, 0.0, 1.0, 1.0)
    captures = ui.renderer.captures

    image.uv_rect = (0.125, 0.25, 0.25, 0.5)
    commands = ui.frame()[1]
    draw = next(args for name, args, _ in commands if name == "add_image")
    assert draw[6:10] == (0.125, 0.25, 0.375, 0.75)
    assert ui.renderer.captures == captures + 1
    assert ui.extracted == [image]
    _assert_current_commands_match_fresh(ui, commands)
    captures = ui.renderer.captures
    image.uv_rect = (0.125, 0.25, 0.25, 0.5)
    assert ui.frame()[0] is False
    assert ui.renderer.captures == captures

    editor = []
    _editor_render_image(image, SimpleNamespace(draw_image_rect=lambda *args: editor.append(args)),
                         10, 20, 100, 50, 1.0, lambda _source: 71)
    assert editor[0][5:9] == draw[6:10]

    ui.add()
    alias = ui.add(UIImage)
    alias.texture = TextureRef(guid="atlas-texture")
    unrelated = ui.add(UIImage)
    unrelated.texture = TextureRef(guid="other-texture")
    ui.frame()
    ui.published_textures["atlas-texture"] = (0, True)
    ui.textures.invalidate("atlas-texture")
    for _ in range(2):
        commands = ui.frame()[1]
        assert set(ui.extracted) == {image, alias}
        assert sum(name == "add_image" for name, _, _ in commands) == 1
    ui.published_textures["atlas-texture"] = (83, False)
    commands = ui.frame()[1]
    assert set(ui.extracted) == {image, alias}
    assert [args[1] for name, args, _ in commands if name == "add_image"] == [83, 83, 71]
    _assert_current_commands_match_fresh(ui, commands)
    assert ui.frame() == (False, [])

    ui.published_textures["unrelated-preview"] = (0, True)
    ui.textures.get(ui.submission._engine_ref(), TextureRef(guid="unrelated-preview"))
    assert ui.textures.has_pending
    assert ui.frame() == (False, [])

    failed = ui.add(UIImage)
    failed.texture = TextureRef(guid="failed-texture")
    ui.published_textures["failed-texture"] = (0, False)
    commands = ui.frame()[1]
    assert sum(name == "add_image" for name, _, _ in commands) == 3
    assert ui.textures.binding_state("failed-texture") == (0, False)
    assert ui.submission._command_packets.selected_textures_pending is False
    assert ui.textures.has_pending  # The unrelated preview still cannot block this view.
    assert ui.frame() == (False, [])

    native = ui.submission._engine_ref().get_native_engine()
    query = native._get_imported_texture_ui_texture_id
    polled = []

    def observe_query(key, guid):
        polled.append(guid)
        return query(key, guid)

    native._get_imported_texture_ui_texture_id = observe_query
    assert ui.submission.submit(force=True)
    assert polled.count("atlas-texture") == 1


def test_collect_project_module_texture_refs_discovers_nested_ui_atlases(tmp_path, monkeypatch):
    import sys
    import types
    from infernux.core.asset_ref import TextureRef
    import infernux.engine.runtime_screen_ui as runtime_ui
    from infernux.engine import project_context

    proj = tmp_path / "proj"
    scripts = proj / "Assets" / "Scripts" / "UI"
    scripts.mkdir(parents=True)
    mod_file = scripts / "BattleIcons.py"
    mod_file.write_text("# stub\n", encoding="utf-8")

    mod = types.ModuleType("_test_proj_battle_icons")
    mod.__file__ = str(mod_file)
    mod.PRIMARY = TextureRef(guid="11111111111111111111111111111111")
    mod.PLATES = {
        "a": TextureRef(guid="22222222222222222222222222222222"),
        "b": (TextureRef(guid="33333333333333333333333333333333"), "rect"),
    }
    mod.MISSING = TextureRef(guid="99999999999999999999999999999999")

    valid_guids = {
        "11111111111111111111111111111111": "Assets/UI/Primary.png",
        "22222222222222222222222222222222": "Assets/UI/PlateA.png",
        "33333333333333333333333333333333": "Assets/UI/PlateB.png",
    }
    adb = SimpleNamespace(
        get_path_from_guid=lambda g: valid_guids.get(g, ""),
        get_import_error=lambda _g: "",
    )
    fake_engine = SimpleNamespace(get_asset_database=lambda: adb)
    monkeypatch.setattr(project_context, "get_project_root", lambda: str(proj))
    monkeypatch.setitem(sys.modules, "_test_proj_battle_icons", mod)

    discovered: set[str] = set()
    runtime_ui._collect_project_module_texture_ref_guids(fake_engine, discovered, TextureRef)
    assert discovered == set(valid_guids.keys())


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_unrelated_scene_edits_retain_screen_geometry(ui, monkeypatch):
    from infernux.ui import UIGroup, UIImage
    from infernux.lib import Vector3

    bridge = ui.scene.create_game_object("HUD parent")
    bridge.set_parent(ui.root)
    label = ui.add(parent=bridge)
    label.text = "HUD"
    decoration = ui.add(UIImage)
    decoration.raycast_target = False
    walks = []
    collect = ui.canvas.iter_ui_elements

    def collect_elements():
        walks.append(True)
        yield from collect()

    monkeypatch.setattr(ui.canvas, "iter_ui_elements", collect_elements)
    ui.frame()
    captures = ui.renderer.captures
    ui.canvas.raycast(1, 1)
    hit_geometry = ui.canvas._hit_geometry
    hit_candidates = ui.canvas._hit_candidates_cache
    walks.clear()

    prop = ui.scene.create_game_object("Unrelated projectile")
    assert ui.frame()[0] is False
    prop.active = False
    assert ui.frame()[0] is False
    prop.set_parent(ui.scene.create_game_object("Unrelated parent"))
    assert ui.frame()[0] is False
    assert ui.renderer.captures == captures
    ui.canvas.raycast(1, 1)
    assert ui.canvas._hit_geometry is hit_geometry
    assert ui.canvas._hit_candidates_cache is hit_candidates
    assert walks == []

    decoration.game_object.transform.local_position = Vector3(20, 30, 0)
    ui.canvas.raycast(1, 1)
    assert ui.canvas._hit_geometry is hit_geometry
    assert ui.canvas._hit_candidates_cache is hit_candidates
    decoration.raycast_target = True
    ui.canvas.raycast(1, 1)
    assert decoration in ui.canvas._hit_elements
    decoration.set_rect(30, 40, 20, 20, 1920, 1080)
    ui.frame()
    captures = ui.renderer.captures
    decoration.set_rect(30, 40, 20, 20, 1920, 1080)
    assert ui.frame()[0] is False
    assert ui.renderer.captures == captures

    # Toggling one HUD branch must retain unrelated geometry and hit membership.
    ui.canvas.raycast(1, 1)
    hit_geometry = ui.canvas._hit_geometry
    captures = ui.renderer.captures
    decoration.game_object.active = False
    _, visible = ui.frame()
    assert ui.renderer.captures == captures
    assert [args[5] for name, args, _ in visible if name == "add_text"] == ["HUD"]
    assert all(name not in ("add_image", "add_filled_rect") for name, _, _ in visible)
    assert ui.extracted == []
    ui.canvas.raycast(1, 1)
    assert ui.canvas._hit_geometry is hit_geometry
    assert all(item[0] is not decoration for item in ui.canvas._hit_candidates_cache)
    decoration.game_object.active = True
    ui.matches_fresh()
    captures = ui.renderer.captures
    bridge.active = False
    _, visible = ui.frame()
    assert ui.renderer.captures == captures
    assert all(name != "add_text" for name, _, _ in visible)
    assert ui.extracted == []
    bridge.active = True
    ui.matches_fresh()

    # Reparenting can preserve flattened element order while changing layout.
    label.game_object.set_parent(ui.root)
    ui.matches_fresh()
    label.game_object.set_parent(bridge)
    group = bridge.add_component(UIGroup)
    group.alpha = 0.25
    commands = ui.matches_fresh()
    assert all(args[9] == 0.25 for name, args, _ in commands if name == "add_text")
    bridge.remove_py_component(group)
    commands = ui.matches_fresh()
    assert all(args[9] == 1.0 for name, args, _ in commands if name == "add_text")

    outside = ui.scene.create_game_object("Canvas ancestor")
    ui.root.set_parent(outside)
    group = outside.add_component(UIGroup)
    group.alpha = 0.5
    ui.matches_fresh()
    group.enabled = False
    commands = ui.matches_fresh()
    assert all(args[9] == 1.0 for name, args, _ in commands if name == "add_text")
    outside.active = False
    assert all(name != "add_text" for name, _, _ in ui.matches_fresh())
    outside.active = True
    ui.matches_fresh()


@pytest.mark.parametrize("ui", [True], indirect=True, ids=["world"])
def test_unrelated_scene_edits_retain_world_geometry(ui):
    from infernux.lib import Vector3
    from infernux.ui import UIGroup, UICanvas

    first, second = ui.add(), ui.add()
    first.text, second.text = "first", "second"
    original = ui.frame()[1]
    captures = ui.renderer.captures
    prop = ui.scene.create_game_object("Unrelated projectile")
    assert ui.frame() == (False, [])
    prop.active = False
    assert ui.frame() == (False, [])
    prop.set_parent(ui.scene.create_game_object("Unrelated parent"))
    assert ui.frame() == (False, [])
    ui.scene.destroy_game_object(prop)
    ui.scene.process_pending_destroys()
    assert ui.frame() == (False, [])
    assert ui.renderer.captures == captures

    second.transform.set_as_first_sibling()
    reordered = ui.matches_fresh()
    assert [args[5] for name, args, _ in reordered if name == "add_text"] == ["second", "first"]
    first.transform.set_as_first_sibling()
    assert ui.matches_fresh() == original

    # A new parent can change inherited opacity without changing draw order.
    outside = ui.scene.create_game_object("Group outside the UI")
    outside.add_component(UIGroup).alpha = .25
    ui.root.set_parent(outside)
    faded = ui.matches_fresh()
    assert [args[9] for name, args, _ in faded if name == "add_text"] == [.25, .25]
    outside.active = False
    assert ui.matches_fresh() == []
    outside.active = True
    assert ui.matches_fresh() == faded
    outside.remove_py_component(outside.get_component(UIGroup))
    assert ui.matches_fresh() == original

    world = int(ui.scene._runtime_world_id)
    canvas = ui.scene.create_game_object("HUD")
    canvas.add_component(UICanvas)
    ui.add(parent=canvas)

    def publish(frame):
        ui.renderer.commands.clear()
        ui.extracted.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1, 1),
                             capture_key=(world, 1, frame, 0, 0), world_only=True)
        return list(ui.renderer.commands)

    assert publish(1) == original
    ui.submission.submit(force=True, include_world=False)
    ui.scene.create_game_object("New projectile")
    first.transform.local_position = Vector3(1, 2, 3)
    assert publish(2) != original
    assert ui.extracted == []
    second.text = "updated"
    changed = publish(3)
    assert ui.extracted == [second]
    ui.submission._presentation_packets.clear()
    assert publish(3) == changed


@pytest.mark.parametrize("ui", [True], indirect=True, ids=["world"])
def test_world_packet_drops_a_retired_external_occluder(ui):
    label = ui.add()
    other = ui.scene.create_game_object("External occluder")
    original = ui.frame()[1]
    label.world_ignored_occluder = other
    with_occluder = ui.frame()[1]
    assert any(options.get("ignored_occluder_id") == other.id for _, _, options in with_occluder)
    ui.scene.destroy_game_object(other)
    ui.scene.process_pending_destroys()
    assert ui.matches_fresh() == original


def test_retained_submission_tracks_hierarchy_viewport_and_visibility_edits(ui):
    from infernux.components import serialized_field
    from infernux.lib import Vector3
    from infernux.ui import UIGroup, UIImage
    from infernux.ui.ui_render_revision import get_runtime_ui_revision, mark_runtime_ui_dirty

    group = UIGroup()
    ui.root.add_py_component(group)
    label, other = ui.add(), ui.add()
    ui.frame()

    label.game_object.transform.local_position = Vector3(10, 20, 3)
    label.game_object.transform.local_euler_angles = Vector3(10, 20, 30)
    ui.matches_fresh()
    other.game_object.transform.local_position = Vector3(1, 2, 3)
    ui.root.transform.local_position = Vector3(20, 30, 40)
    ui.root.transform.local_euler_angles = Vector3(20, 30, 40)
    ui.root.transform.local_scale = Vector3(2, 3, 4)
    ui.matches_fresh()

    label.game_object.set_parent(other.game_object)
    ui.matches_fresh()
    ui.submission.set_target_size(1024, 768)
    ui.matches_fresh()
    group.alpha = 0.25
    commands = ui.matches_fresh()
    assert all(args[9] == 0.25 for name, args, _ in commands if name == "add_text")

    captures = ui.renderer.captures
    label.opacity = 0.5
    _, commands = ui.frame()
    assert sorted(args[9] for name, args, _ in commands if name == "add_text") == [0.125, 0.25]
    label.opacity = 0.0
    _, commands = ui.frame()
    assert [args[9] for name, args, _ in commands if name == "add_text"] == [0.25]
    label.opacity = 1.0
    ui.frame()
    assert ui.renderer.captures == captures

    label.mirror_x = True
    ui.matches_fresh()
    label.enabled = False
    commands = ui.matches_fresh()
    assert sum(name == "add_text" for name, _, _ in commands) == 1
    label.enabled = True
    ui.matches_fresh()
    label.game_object.active = False
    commands = ui.matches_fresh()
    assert sum(name == "add_text" for name, _, _ in commands) == 1
    label.game_object.active = True
    ui.matches_fresh()

    label.color[0] = 0.25
    mark_runtime_ui_dirty()
    ui.matches_fresh()
    assert ui.frame()[0] is False

    image = ui.add(UIImage)
    image.color = [1.0, 1.0, 1.0, 0.0]
    image.game_object.active = False
    ui.frame()
    revision = get_runtime_ui_revision()
    captures, appends = ui.renderer.captures, ui.renderer.appends
    image.color = [1, 1, 1, 0]
    assert get_runtime_ui_revision() == revision
    assert ui.frame() == (False, [])
    assert (ui.renderer.captures, ui.renderer.appends) == (captures, appends)

    image.game_object.active = True
    ui.frame()
    image.color = (0.25, 0.5, 1, 1)
    assert get_runtime_ui_revision() > revision
    assert ui.frame()[0] and ui.extracted == [image]
    color = image.color
    color[0] = 0.75
    image.color = color
    assert ui.frame()[0] and ui.extracted == [image]
    image.color[1] = 0.25
    mark_runtime_ui_dirty(image)
    assert ui.frame()[0] and ui.extracted == [image]

    class VectorImage(UIImage):
        offset: Vector3 = serialized_field(default=Vector3(1, 2, 3))

    vector_image = ui.add(VectorImage)
    ui.frame()
    revision = get_runtime_ui_revision()
    vector_image.offset = [1, 2, 3]
    assert get_runtime_ui_revision() == revision
    assert ui.frame() == (False, [])
    vector_image.offset = (4, 2, 3)
    assert ui.frame()[0] and ui.extracted == [vector_image]


@pytest.mark.parametrize("ui", [True], indirect=True, ids=["world"])
def test_two_submission_owners_observe_edits_independently(ui):
    from infernux.engine.runtime_screen_ui import RuntimeScreenUISubmission

    first, second = ui.add(), ui.add()
    ui.frame()
    renderer = Renderer()

    class OtherEngine:
        _service_opportunity = 0

        def get_screen_ui_renderer(self):
            return renderer

    engine = OtherEngine()
    other = RuntimeScreenUISubmission(engine)
    other.submit()
    first.text = "Both owners need this edit"
    _, expected = ui.frame()
    # Another edit while this owner is not drawing must remain pending too.
    second.color = [0.2, 0.5, 0.8, 1.0]
    _, expected = ui.frame()
    engine._service_opportunity += 1
    renderer.commands.clear()
    assert other.submit()
    assert renderer.commands == expected
    assert renderer.captures == 4  # Two initial packets, two changed packets.


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_released_submission_groups_do_not_stay_on_components(ui):
    import gc
    import weakref

    label = ui.add()
    ui.frame()
    packets = ui.submission._command_packets
    groups = [weakref.ref(group) for group in packets.groups.values()]
    packets.prepare(("different target",))
    gc.collect()
    assert all(group() is None for group in groups)
    assert not label.__dict__["_ui_command_groups"]
    label.text = "No dead subscriber callbacks"


def test_parent_ui_pose_updates_descendants_not_unrelated_branches(ui):
    from infernux.lib import Vector3
    from infernux.ui import UIFrame

    parent = ui.add(UIFrame)
    child = ui.add(parent=parent.game_object)
    bridge = ui.scene.create_game_object("Non-UI hierarchy bridge")
    bridge.set_parent(parent.game_object)
    descendant = ui.add(parent=bridge)
    unrelated = ui.add()
    ui.frame()
    parent.game_object.transform.local_position = Vector3(30.0, 40.0, 2.0)
    rebuilt, actual = ui.frame()
    assert rebuilt
    assert set(ui.extracted) == (set() if ui.world else {parent, child, descendant})
    assert unrelated not in ui.extracted
    _assert_current_commands_match_fresh(ui, actual)
    if not ui.world:
        from infernux.ui import UICanvas
        from infernux.ui.inx_ui_screen_component import _get_layout_revision
        from infernux.ui.ui_render_dispatch import _runtime_command_epoch

        nested_canvas = ui.scene.create_game_object("Nested Canvas")
        nested_canvas.set_parent(parent.game_object)
        nested_canvas.add_component(UICanvas)
        nested = ui.add(parent=nested_canvas)
        ui.frame()
        revision, epoch = _get_layout_revision(), _runtime_command_epoch()
        for move in (
            lambda: parent.set_rect(200, 300, parent.width, parent.height, 1920, 1080),
            lambda: parent.set_visual_position(240, 320, 1920, 1080),
            lambda: parent.set_layout_rotation(30),
        ):
            move()
            _, actual = ui.frame()
            assert set(ui.extracted) == {parent, child, descendant}
            assert unrelated not in ui.extracted and nested not in ui.extracted
            assert _get_layout_revision() == revision
            assert _runtime_command_epoch() == epoch
            _assert_current_commands_match_fresh(ui, actual)
        captures = ui.renderer.captures
        child.set_rect(20, 30, child.width, child.height, 1920, 1080)
        ui.frame()
        assert ui.extracted == [child]
        assert ui.renderer.captures == captures + 1


@pytest.mark.parametrize("position", ["before", "after"])
def test_custom_draw_remeasures_successive_text_and_size_edits(ui, position):
    from infernux.ui import UIButton, UIText, UIFrame, UILayoutDirection, TextResizeMode
    from infernux.ui import ui_render_dispatch as dispatch

    parent = ui.add(UIFrame)
    parent.layout_direction = UILayoutDirection.Horizontal
    parent.width = 2000
    parent.clip_content = True
    if position == "before":
        target = ui.add(UIText, parent.game_object)
        custom = ui.add(UIButton, parent.game_object)
    else:
        custom = ui.add(UIButton, parent.game_object)
        target = ui.add(UIText, parent.game_object)
    tail = ui.add(UIText, parent.game_object)
    tail.text = "tail"
    target.text, target.font_size = "A", 18
    target.resize_mode = TextResizeMode.AutoWidth
    original = dispatch.get_ui_renderer("UIButton", "runtime")
    mutate = False
    change = "text"

    def draw(element, renderer, **kwargs):
        if mutate:
            if change == "position":
                parent.set_visual_position(200, 100, 1920, 1080)
            else:
                setattr(target, change, "TenLetters" if change == "text" else 36)

    def text_command(commands, content):
        return next(args for name, args, _ in commands if name == "add_text" and args[5] == content)

    try:
        dispatch.register_ui_renderer("UIButton", "runtime", draw)
        _, before = ui.frame()
        ui.frame()
        old_width = target.get_resolved_size()[0]
        tail_before = text_command(before, "tail")
        scale = (tail_before[3] - tail_before[1]) / tail.width
        mutate = True
        custom.label = "Publish mutation"
        _, after = ui.frame()
        expected_width = len(target.text) * target.font_size * 0.5
        assert target.get_resolved_size()[0] == pytest.approx(expected_width)
        tail_after = text_command(after, "tail")
        if not ui.world:
            assert tail_after[1] - tail_before[1] == pytest.approx((expected_width - old_width) * scale)
        if position == "after":
            command = text_command(after, target.text)
            assert command[3] - command[1] == pytest.approx(expected_width * scale)
        # An already-drawn element changes on the next publication; later
        # elements use the new layout immediately. Warm custom frames must
        # neither remeasure native glyphs nor rebuild unchanged packets.
        mutate = False
        _, settled = ui.frame()
        measures, captures = ui.renderer.measures, ui.renderer.captures
        rebuilt, warm = ui.frame()
        assert not rebuilt and warm == []
        assert ui.renderer.measures == measures
        assert ui.renderer.captures == captures
        command = text_command(settled, target.text)
        assert command[3] - command[1] == pytest.approx(expected_width * scale)

        old_width = target.get_resolved_size()[0]
        tail_before = text_command(settled, "tail")
        change = "font_size"
        mutate = True
        custom.label = "Publish font-size mutation"
        _, after = ui.frame()
        expected_width = len(target.text) * 36 * 0.5
        assert target.get_resolved_size()[0] == pytest.approx(expected_width)
        if not ui.world:
            assert text_command(after, "tail")[1] - tail_before[1] == pytest.approx(
                (expected_width - old_width) * scale
            )
        mutate = False
        _, settled = ui.frame()
        command = text_command(settled, target.text)
        assert command[3] - command[1] == pytest.approx(expected_width * scale)
        assert ui.frame() == (False, [])
        if not ui.world:
            tail_before = text_command(settled, "tail")
            shift = 200 - parent.get_visual_rect(1920, 1080)[0]
            change, mutate = "position", True
            custom.label = "Publish parent movement"
            _, after = ui.frame()
            assert text_command(after, "tail")[1] - tail_before[1] == pytest.approx(shift * scale)
            mutate = False
            _, settled = ui.frame()
            _assert_current_commands_match_fresh(ui, settled)
    finally:
        dispatch.register_ui_renderer("UIButton", "runtime", original)


def _assert_current_commands_match_fresh(ui, actual):
    from infernux.ui.ui_command_packets import UICommandPackets

    ui.submission._command_packets = UICommandPackets(ui.textures)
    ui.renderer.key = None
    assert ui.frame()[1] == actual


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_material_owner_replacement_does_not_hide_other_reference_owners(ui):
    from infernux.core.material import Material
    from infernux.lib import InxMaterial

    original = Material(InxMaterial("Previous owner", "Unlit"))
    replacement = Material(InxMaterial("Replacement owner", "Unlit"))
    replacement.set_color("base_color", 0.1, 0.5, 0.9, 1.0)
    first, second = ui.add(), ui.add()
    first.material = original
    second.material = original
    ui.frame()
    ui.frame()
    assert ui.frame() == (False, [])
    reference = type(first).material.get_raw(first)
    # A runtime-only reference has no GUID from which to resolve a replacement.
    reference._seed_cache(replacement)
    assert first.material is replacement
    assert second.material is original
    rebuilt, actual = ui.frame()
    assert rebuilt
    assert ui.extracted == [first]
    _assert_current_commands_match_fresh(ui, actual)
    original.set_color("base_color", 0.8, 0.6, 0.4, 1.0)
    assert ui.frame()[0]
    assert ui.extracted == [second]


@pytest.mark.parametrize("ui", [True], indirect=True, ids=["world"])
def test_material_binding_document_restore_and_removal_match_fresh(ui, monkeypatch):
    from infernux.components.value_document import make_asset_ref
    from infernux.core.assets import AssetManager
    from infernux.core.material import Material
    from infernux.lib import InxMaterial

    material = Material(InxMaterial("Inspector material", "Unlit"))
    material.set_color("base_color", 0.2, 0.4, 0.8, 1.0)
    monkeypatch.setattr(AssetManager, "load_by_guid", lambda *_args, **_kwargs: material)
    label = ui.add()
    ui.add()
    ui.frame()
    for reference in (make_asset_ref("Material", "1234567890abcdef1234567890abcdef"), None):
        label._deserialize_fields_document({"material": reference})
        _, actual = ui.frame()
        assert ui.extracted == [label]
        _assert_current_commands_match_fresh(ui, actual)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_renderer_replacement_releases_old_bound_calls(ui):
    label = ui.add()
    ui.frame()
    original = ui.submission._engine_ref().get_screen_ui_renderer
    replacement = Renderer()
    ui.submission._engine_ref().get_screen_ui_renderer = lambda: replacement
    label.text = "New renderer"
    ui.frame()
    assert ui.renderer.commands == []
    assert any(name == "add_text" for name, _, _ in replacement.commands)
    ui.submission._engine_ref().get_screen_ui_renderer = original


def test_destroyed_element_packets_do_not_survive_membership_change(ui):
    doomed = ui.add()
    ui.add()
    ui.frame()
    ui.scene.destroy_game_object(doomed.game_object)
    ui.scene.process_pending_destroys()
    commands = ui.matches_fresh()
    assert sum(name == "add_text" for name, _, _ in commands) == 1
    assert all(doomed not in group.indices for group in ui.submission._command_packets.groups.values())
    replacement = ui.add()
    replacement.text = "Replacement"
    commands = ui.matches_fresh()
    assert sum(name == "add_text" for name, _, _ in commands) == 2


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_custom_renderer_can_retain_commands_until_explicit_edit(ui):
    from infernux.ui import UIButton
    from infernux.ui import ui_render_dispatch as dispatch
    from infernux.ui.ui_render_revision import mark_runtime_ui_dirty

    button = ui.add(UIButton)
    world = int(ui.scene._runtime_world_id)
    calls = []
    resize = False

    def draw(element, renderer, **kwargs):
        calls.append(element)
        renderer.add_text(kwargs["ui_list"], 0, 0, kwargs["sw"], 20, str(len(calls)))
        if resize:
            element.width += 20

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    original = dispatch.get_ui_renderer("UIButton", "runtime")
    try:
        dispatch.register_ui_renderer("UIButton", "runtime", draw, retain_commands=True)
        first = submit(1)
        assert submit(2) == first
        assert calls == [button]
        mark_runtime_ui_dirty(button)
        resize = True
        edited = submit(3)
        assert edited != first
        assert calls == [button, button]
        # An edit during a retained draw must reach the following source.
        resize = False
        settled = submit(4)
        assert settled[0][1][3] > edited[0][1][3]
        assert submit(5) == settled
        dispatch.register_ui_renderer("UIButton", "runtime", draw)
        submit(6)
        submit(7)
        assert calls == [button] * 5
    finally:
        dispatch.register_ui_renderer("UIButton", "runtime", original)


def test_canvas_membership_preserves_peer_packets_pose_and_custom_retry(ui):
    from infernux.lib import Vector3
    from infernux.ui import UICanvas, UIButton
    from infernux.ui import ui_render_dispatch as dispatch
    from infernux.ui.ui_render_revision import get_runtime_ui_revision

    first = ui.add()
    first.text = "first Canvas"
    peer_root = ui.scene.create_game_object("Peer Canvas")
    peer_canvas = UICanvas()
    peer_root.add_py_component(peer_canvas)
    moving = ui.add(parent=peer_root)
    moving.text = "peer moving"
    stable = ui.add(parent=peer_root)
    stable.text = "peer retained"
    custom = ui.add(UIButton, peer_root)
    calls = []

    def draw(element, renderer, **kwargs):
        calls.append(element)
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, "peer custom")

    original = dispatch.get_ui_renderer("UIButton", "runtime")
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.extracted.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    try:
        dispatch.register_ui_renderer("UIButton", "runtime", draw)
        before = submit(1)
        packets = ui.submission._presentation_packets[world, 10][1]
        peer_group = packets.groups[id(peer_canvas)]
        stable_packet = peer_group.geometry[peer_group.indices[stable]]
        captures = ui.renderer.captures
        revision = get_runtime_ui_revision()
        detached = UICanvas()
        detached.reference_width = 1440
        detached.target_camera_id = ui.root.id
        detached.sort_order = 2
        assert get_runtime_ui_revision() == revision
        added = ui.add()
        added.text = "added to first Canvas"
        moving.transform.local_position = Vector3(140, -80, 0)
        after = submit(2)
        assert after != before
        assert ui.renderer.captures == captures + 4  # First Canvas's two, moved peer, authored callback.
        assert set(ui.extracted) == {first, added, moving, custom}
        assert packets.groups[id(peer_canvas)] is peer_group
        assert peer_group.geometry[peer_group.indices[stable]] is stable_packet
        assert calls == [custom, custom]
        captures = ui.renderer.captures
        assert submit(2) == after
        assert ui.renderer.captures == captures and calls == [custom, custom]

        ui.scene.destroy_game_object(added.game_object)
        ui.scene.process_pending_destroys()
        removed = submit(3)
        assert ui.renderer.captures == captures + 2  # Remaining first-Canvas label and callback only.
        assert set(ui.extracted) == {first, custom}
        assert "added to first Canvas" not in [args[5] for name, args, _ in removed if name == "add_text"]
        assert all(added not in group.indices for group in packets.groups.values())
        assert packets.groups[id(peer_canvas)] is peer_group
        assert peer_group.geometry[peer_group.indices[stable]] is stable_packet
        assert calls == [custom] * 3

        first_scope = id(ui.canvas)
        ui.scene.destroy_game_object(ui.root)
        ui.scene.process_pending_destroys()
        remaining = submit(4)
        assert first_scope not in packets.groups
        assert set(ui.extracted) == {custom}
        assert [args[5] for name, args, _ in remaining if name == "add_text"] == [
            moving.text, stable.text, "peer custom",
        ]
        assert packets.groups[id(peer_canvas)] is peer_group
        assert calls == [custom] * 4
        assert submit(4) == remaining and calls == [custom] * 4
        ui.submission._presentation_packets.clear()
        assert submit(4) == remaining  # Complete geometry and authored order match fresh capture.
    finally:
        dispatch.register_ui_renderer("UIButton", "runtime", original)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
@pytest.mark.parametrize("field", ["anchored_position", "anchored_position3d"])
def test_independent_leaf_position_keeps_completed_packets_and_hits_local(ui, field):
    from infernux.lib import Vector2, Vector3
    from infernux.ui.inx_ui_screen_component import _get_layout_revision

    moving, stable = ui.add(), ui.add()
    moving.anchored_position = Vector2(100, -100)
    stable.anchored_position = Vector2(1400, -800)
    view = SimpleNamespace(camera_id=10, simulation_epoch=1, world_frame=1)
    world = int(ui.scene._runtime_world_id)

    def submit():
        ui.renderer.commands.clear()
        ui.extracted.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             camera_size=(1920, 1080), completed_view=view, include_world=False)
        return tuple(ui.renderer.commands)

    first = submit()
    x, y, width, height = moving.get_visual_rect(1920, 1080)
    old_hit = x + width / 2, y + height / 2
    assert ui.canvas.raycast(*old_hit) is moving
    captures, revision = ui.renderer.captures, _get_layout_revision()
    setattr(moving, field, Vector2(700, -500) if field == "anchored_position" else Vector3(700, -500, 3))
    assert _get_layout_revision() == revision
    view.world_frame += 1
    moved = submit()
    assert moved != first and ui.extracted == [moving]
    assert ui.renderer.captures == captures + 1
    assert ui.canvas.raycast(*old_hit) is not moving
    x, y, width, height = moving.get_visual_rect(1920, 1080)
    assert ui.canvas.raycast(x + width / 2, y + height / 2) is moving
    assert [args[5] for name, args, _ in moved if name == "add_text"] == [moving.text, stable.text]
    ui.submission._completed_view_packets.retire_world(world)
    assert submit() == moved


def test_parent_and_flow_positions_keep_conservative_layout_invalidation(ui):
    from infernux.lib import Vector2
    from infernux.ui import UIFrame
    from infernux.ui.enums import UILayoutDirection
    from infernux.ui.inx_ui_screen_component import _get_layout_revision

    parent = ui.add(UIFrame)
    parent.layout_direction = UILayoutDirection.Horizontal
    child = ui.add(parent=parent.game_object)
    ui.add()
    ui.frame()
    for element in (parent, child):
        revision = _get_layout_revision()
        element.anchored_position = Vector2(200, 100)
        assert _get_layout_revision() > revision
        ui.matches_fresh()
    parent.width += 80
    ui.matches_fresh()


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_completed_views_retain_their_own_commands(ui, monkeypatch):
    from infernux.lib import Vector2

    label = ui.add()
    label.anchored_position = Vector2(80.0, 90.0)
    world = int(ui.scene._runtime_world_id)
    views = [SimpleNamespace(camera_id=camera_id, simulation_epoch=1, world_frame=1) for camera_id in (10, 20)]
    sizes = [(1920, 1080), (960, 1080)]
    scale_inputs = []
    compute_scale = ui.canvas.compute_scale

    def observe_scale(width, height):
        scale_inputs.append((width, height))
        return compute_scale(width, height)

    monkeypatch.setattr(ui.canvas, "compute_scale", observe_scale)

    def submit(view, size):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=size, camera_size=size,
                             completed_view=view, include_world=False)
        return tuple(ui.renderer.commands)

    first, second = [submit(view, size) for view, size in zip(views, sizes)]
    assert first != second
    assert scale_inputs == sizes
    assert ui.renderer.captures == 2
    for view in views:
        view.world_frame += 1
    assert [submit(view, size) for view, size in zip(views, sizes)] == [first, second]
    assert ui.renderer.captures == 2

    label.text = "Changed in Play"
    for view, size in zip(views, sizes):
        view.world_frame += 1
        commands = submit(view, size)
        assert [args[5] for name, args, _ in commands if name == "add_text"] == [label.text]
    assert ui.renderer.captures == 4

    views[0].world_frame += 1
    submit(views[0], sizes[0])
    views[0].world_frame += 1
    submit(views[0], sizes[0])
    views[1].world_frame = views[0].world_frame
    submit(views[1], sizes[1])
    assert ui.renderer.captures == 5


def test_presentation_captures_retain_builtin_packets_across_sources(ui):
    from infernux.lib import Vector3

    label, stable = ui.add(), ui.add()
    label.text, stable.text = "changing", "stable"
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    first = submit(1)
    captures = ui.renderer.captures
    assert captures == 2
    assert submit(1) == first  # Retrying the same immutable capture.
    assert submit(2) == first  # A new source can reuse its unchanged geometry.
    assert ui.renderer.captures == captures
    label.opacity = .4
    faded = submit(3)
    assert faded != first and ui.renderer.captures == captures
    label.text = "current source"
    updated = submit(4)
    assert updated != faded and ui.renderer.captures == captures + 1
    label.transform.local_position = Vector3(120, -80, 0)
    moved = submit(5)
    assert moved != updated
    assert ui.renderer.captures == captures + (1 if ui.world else 2), (ui.world, captures, ui.renderer.captures)
    # A fresh extraction must produce precisely the retained publication.
    ui.submission._presentation_packets.clear()
    assert submit(5) == moved


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_presentation_capture_cache_keeps_camera_and_epoch_ownership(ui):
    ui.add().text = "per-camera"
    world = int(ui.scene._runtime_world_id)

    def submit(camera, size, epoch=1, frame=1):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=size, camera_size=size,
                             capture_key=(world, epoch, frame, 0, camera))
        return tuple(ui.renderer.commands)

    first = submit(10, (1920, 1080))
    first_owner = ui.submission._presentation_packets[world, 10][1]
    second = submit(20, (960, 1080))
    assert first != second
    assert ui.submission._presentation_packets[world, 20][1] is not first_owner
    captures = ui.renderer.captures
    assert submit(10, (1920, 1080)) == first
    assert submit(20, (960, 1080)) == second
    assert ui.renderer.captures == captures
    submit(10, (1920, 1080), frame=2)
    assert ui.submission._presentation_packets[world, 10][1] is first_owner
    submit(10, (1920, 1080), epoch=2)
    assert ui.submission._presentation_packets[world, 10][1] is not first_owner
    ui.submission.retire_world(world)
    assert not ui.submission._presentation_packets


def test_presentation_capture_runs_custom_draw_once_per_new_source(ui, monkeypatch):
    from infernux.ui import ui_render_dispatch as dispatch

    label = ui.add()
    state = {"text": "first", "calls": 0}

    def custom(element, renderer, **kwargs):
        state["calls"] += 1
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, state["text"])

    original = dispatch.get_ui_renderer("UIText", "runtime")
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    try:
        dispatch.register_ui_renderer("UIText", "runtime", custom)
        first = submit(1)
        assert state["calls"] == 1
        state["text"] = "second"
        assert submit(1) == first and state["calls"] == 1
        second = submit(2)
        assert second != first and state["calls"] == 2
        assert submit(2) == second and state["calls"] == 2
    finally:
        dispatch.register_ui_renderer("UIText", "runtime", original)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_presentation_capture_custom_membership_keeps_retry_sealed(ui):
    from infernux.ui import UIButton
    from infernux.ui import ui_render_dispatch as dispatch

    ui.add(UIButton)
    added = []
    calls = []

    def draw(element, renderer, **kwargs):
        calls.append(element)
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, "custom source")
        if not added:
            added.append(ui.add())
            added[0].text = "next source member"

    original = dispatch.get_ui_renderer("UIButton", "runtime")
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    try:
        dispatch.register_ui_renderer("UIButton", "runtime", draw)
        first = submit(1)
        assert len(calls) == 1
        assert submit(1) == first and len(calls) == 1
        assert [args[5] for name, args, _ in first if name == "add_text"] == ["custom source"]
        second = submit(2)
        assert len(calls) == 2
        assert [args[5] for name, args, _ in second if name == "add_text"] == [
            "custom source", "next source member",
        ]
        assert submit(2) == second and len(calls) == 2
    finally:
        dispatch.register_ui_renderer("UIButton", "runtime", original)


def test_presentation_capture_custom_reflow_keeps_retry_sealed(ui):
    from infernux.ui import UIButton
    from infernux.ui.enums import TextResizeMode
    from infernux.ui import ui_render_dispatch as dispatch

    ui.add(UIButton)
    target = ui.add()
    target.resize_mode = TextResizeMode.AutoWidth
    state = {"text": "first source reflow", "calls": 0}

    def custom(element, renderer, **kwargs):
        state["calls"] += 1
        target.text = state["text"]
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, "custom")

    original = dispatch.get_ui_renderer("UIButton", "runtime")
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(force=True, world_id=world, target_size=(1920, 1080),
                             capture_key=(world, 1, frame, 0, 10))
        return tuple(ui.renderer.commands)

    try:
        dispatch.register_ui_renderer("UIButton", "runtime", custom)
        first = submit(1)
        assert state["calls"] == 1
        assert submit(1) == first and state["calls"] == 1
        state["text"] = "second source has a different intrinsic width"
        second = submit(2)
        assert second != first and state["calls"] == 2
        assert submit(2) == second and state["calls"] == 2
    finally:
        dispatch.register_ui_renderer("UIButton", "runtime", original)


def test_empty_ui_capture_does_not_wait_for_removed_texture(ui):
    from infernux.core.asset_ref import TextureRef
    from infernux.ui import UICanvas, UIImage

    captures = []
    ui.renderer._set_prepared_pose_reads = lambda _enabled: False
    context = SimpleNamespace(
        _has_screen_ui_snapshot=False,
        _ui_author_revision=0,
        _ui_world_only=False,
        view=SimpleNamespace(paused_author_presentation=False),
        capture_screen_ui=lambda renderer: captures.append(tuple(renderer.commands)) or True,
    )
    image = ui.add(UIImage)
    image.texture = TextureRef(guid="pending-image")
    ui.published_textures["pending-image"] = (0, True)
    ui.frame()
    assert ui.submission.capture_completed(context) is False
    assert captures == []

    ui.scene.destroy_game_object(ui.root)
    ui.scene.process_pending_destroys()
    assert ui.frame() == (True, [])
    assert ui.submission.capture_completed(context) is True
    assert captures == [()]
    assert ui.frame() == (False, [])

    replacement = ui.scene.create_game_object("Replacement root")
    if not ui.world:
        replacement.add_py_component(UICanvas())
    ui.add(parent=replacement).text = "Ready"
    rebuilt, commands = ui.frame()
    assert rebuilt
    assert [args[5] for name, args, _ in commands if name == "add_text"] == ["Ready"]
    assert ui.submission.capture_completed(context) is True
    assert captures[-1] == tuple(commands)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_registered_renderer_replacement_invalidates_warm_packets(ui):
    from infernux.ui import ui_render_dispatch as dispatch

    label = ui.add()
    ui.frame()
    original = dispatch.get_ui_renderer("UIText", "runtime")
    calls = []

    def custom(element, renderer, **kwargs):
        calls.append(element)
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, "REPLACED")

    try:
        dispatch.register_ui_renderer("UIText", "runtime", custom)
        _, commands = ui.frame()
        assert calls == [label]
        assert [args[5] for name, args, _ in commands if name == "add_text"] == ["REPLACED"]
        label.color = [0.2, 0.5, 0.8, 1.0]
        ui.frame()
        assert calls == [label, label]
    finally:
        dispatch.register_ui_renderer("UIText", "runtime", original)
    _, commands = ui.frame()
    assert [args[5] for name, args, _ in commands if name == "add_text"] == [label.text]


def test_packet_capture_failure_does_not_publish_partial_geometry(ui, monkeypatch):
    import infernux.engine.runtime_screen_ui as runtime

    ui.add()
    original = runtime._ui_dispatch

    def fail(*_args, **_kwargs):
        raise RuntimeError("deliberate capture failure")

    monkeypatch.setattr(runtime, "_ui_dispatch", fail)
    with pytest.raises(RuntimeError, match="deliberate capture failure"):
        ui.frame()
    assert ui.renderer.capture is None
    assert not ui.submission._command_packets.groups
    monkeypatch.setattr(runtime, "_ui_dispatch", original)
    ui.matches_fresh()


@pytest.mark.parametrize("inactive,ui", [(False, True), (True, False)], indirect=["ui"])
def test_font_epoch_remeasures_intrinsic_size_without_field_edits(ui, monkeypatch, inactive):
    from infernux.ui import TextResizeMode

    label = ui.add()
    label.resize_mode = TextResizeMode.AutoWidth
    ui.frame()
    previous = label.get_resolved_size()
    if inactive:
        label.enabled = False
        ui.frame()
    monkeypatch.setattr(ui.renderer, "measure_text", lambda *_: (previous[0] + 40, previous[1] + 8))
    ui.renderer.font_epoch += 1
    ui.frame()
    if inactive:
        label.enabled = True
        ui.frame()
    assert label.get_resolved_size() == (previous[0] + 40, label.height)


def test_equal_numeric_ui_assignments_keep_retained_packets(ui):
    from infernux.ui import UIButton

    button = ui.add(UIButton)
    button.font_size = 8.0
    button.width = 100.0
    ui.frame()
    captures = ui.renderer.captures
    button.font_size = 8
    button.width = 100
    assert ui.frame()[0] is False
    assert ui.renderer.captures == captures
    button.font_size = 9
    assert ui.frame()[0] is True


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_flow_and_native_rect_edits_keep_other_canvas_packets(ui, monkeypatch):
    from infernux.lib import Vector2
    from infernux.ui import UICanvas, UIFrame, UILayoutElement, UIText, TextResizeMode
    from infernux.ui import _layout_driver
    from infernux.ui.enums import UILayoutDirection, UILayoutJustify

    flow = ui.add(UIFrame)
    flow.width, flow.height = 800.0, 80.0
    flow.pivot = Vector2(0.0, 0.5)
    flow.layout_direction = UILayoutDirection.Horizontal
    flow.justify_content = UILayoutJustify.Center
    flow.gap = 12.0
    first = ui.add(UIText, flow.game_object)
    first.text, first.resize_mode = "first", TextResizeMode.AutoWidth
    preferred = UILayoutElement()
    preferred.preferred_width = 120.0
    first.game_object.add_py_component(preferred)
    tail = ui.add(UIText, flow.game_object)
    tail.text, tail.resize_mode = "tail", TextResizeMode.AutoWidth

    peer_root = ui.scene.create_game_object("Independent Canvas")
    peer_canvas = UICanvas()
    peer_root.add_py_component(peer_canvas)
    peer = ui.add(UIText, peer_root)
    peer.text = "retained peer"

    def text_command(commands, text):
        return next(args for name, args, _ in commands if name == "add_text" and args[5] == text)

    _, previous = ui.frame()
    assert ui.frame() == (False, [])
    tail_command = text_command(previous, tail.text)
    scale = (tail_command[3] - tail_command[1]) / tail.get_resolved_size()[0]
    published_layouts = []
    publish_layout = _layout_driver._publish_layout

    def track_layout(canvas, *args, **kwargs):
        published_layouts.append(canvas)
        return publish_layout(canvas, *args, **kwargs)

    monkeypatch.setattr(_layout_driver, '_publish_layout', track_layout)

    def check_edit(mutate, first_delta, tail_delta):
        nonlocal previous
        packets = ui.submission._command_packets
        peer_group = packets.groups[id(peer_canvas)]
        peer_index = peer_group.indices[peer]
        peer_packet = peer_group.geometry[peer_index]
        captures = ui.renderer.captures
        published_layouts.clear()
        mutate()
        rebuilt, actual = ui.frame()
        assert rebuilt
        assert published_layouts and set(published_layouts) == {ui.canvas}
        assert first in ui.extracted and tail in ui.extracted
        assert set(ui.extracted) <= {flow, first, tail}
        assert ui.renderer.captures - captures == len(ui.extracted)
        assert ui.submission._command_packets.groups[id(peer_canvas)] is peer_group
        assert peer_group.geometry[peer_index] is peer_packet
        assert text_command(actual, peer.text) == text_command(previous, peer.text)
        assert text_command(actual, first.text)[1] - text_command(previous, first.text)[1] == pytest.approx(
            first_delta * scale
        )
        assert text_command(actual, tail.text)[1] - text_command(previous, tail.text)[1] == pytest.approx(
            tail_delta * scale
        )
        # Fresh extraction validates complete geometry/order, not just the
        # expected horizontal displacement. Start the next edit fully warm.
        _assert_current_commands_match_fresh(ui, actual)
        assert ui.frame() == (False, [])
        previous = actual

    check_edit(lambda: setattr(flow, "gap", 28.0), -8.0, 8.0)
    check_edit(lambda: setattr(preferred, "preferred_width", 180.0), -30.0, 30.0)
    # Bypass UI setters: native rectangle input must wake only this Canvas's
    # layout preparation, then move both centered siblings by half the delta.
    width = flow.width
    check_edit(lambda: flow.rect_transform.set_size_with_current_anchors(0, width + 120.0), 60.0, 60.0)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_screen_packet_resolves_geometry_and_clip_once_per_draw(ui, monkeypatch):
    from infernux.ui import UIFrame, UIImage
    from infernux.ui.inx_ui_screen_component import InxUIScreenComponent

    parent = ui.add(UIFrame)
    parent.clip_content = True
    image = ui.add(UIImage, parent.game_object)
    ui.frame()
    reads = []

    def count(method):
        def resolve(element, *args):
            if element is image:
                reads.append(method.__name__)
            return method(element, *args)
        return resolve

    for name in ("_resolved_rect_geometry", "get_effective_clip_rect"):
        monkeypatch.setattr(InxUIScreenComponent, name, count(getattr(InxUIScreenComponent, name)))
    image.color = [1, 0, 0, 1]
    rebuilt, commands = ui.frame()
    assert rebuilt and ui.extracted == [image]
    assert reads == ["_resolved_rect_geometry", "get_effective_clip_rect"]
    _assert_current_commands_match_fresh(ui, commands)


@pytest.mark.parametrize('ui', [False], indirect=True, ids=['screen'])
def test_ancestor_clipping_updates_cached_child_packets(ui):
    from infernux.ui import UIFrame

    frame = ui.add(UIFrame)
    child = ui.add(parent=frame.game_object)
    child.text = 'inside frame'
    sibling = ui.add()
    sibling.text = 'outside frame'
    assert 'push_clip_rect' not in [name for name, _, _ in ui.frame()[1]]

    frame.clip_content = True
    rebuilt, commands = ui.frame()
    assert rebuilt
    assert child in ui.extracted and sibling not in ui.extracted
    assert sum(name == 'push_clip_rect' for name, _, _ in commands) == 1
    _assert_current_commands_match_fresh(ui, commands)

    child.game_object.set_parent(ui.root)
    rebuilt, commands = ui.frame()
    assert rebuilt
    assert 'push_clip_rect' not in [name for name, _, _ in commands]
    _assert_current_commands_match_fresh(ui, commands)


def test_custom_renderer_preserves_order_between_retained_packets(ui, monkeypatch):
    from infernux.ui import UIButton
    from infernux.ui import ui_render_dispatch as dispatch

    first = ui.add(UIButton)
    first.label = "before"
    custom = ui.add()
    custom.text = "middle"
    custom.opacity = 0.0
    last = ui.add(UIButton)
    last.label = "after"

    def draw(element, renderer, **kwargs):
        renderer.add_text(kwargs["ui_list"], 0, 0, 20, 20, element.text)

    monkeypatch.setitem(dispatch._RENDERERS, ("UIText", "runtime"), draw)
    dispatch._RESOLVED_RENDERERS.clear()
    _, commands = ui.frame()
    assert [args[5] for name, args, _ in commands if name == "add_text"] == ["before", "middle", "after"]
    assert ui.renderer.appends == 2
    first.color = [1, 0, 0, 1]
    commands = ui.matches_fresh()
    assert [args[5] for name, args, _ in commands if name == "add_text"] == ["before", "middle", "after"]
    dispatch._RESOLVED_RENDERERS.clear()


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_bridge_node_and_non_raycast_parent_moves_update_retained_packets_and_raycast(ui):
    from infernux.lib import Vector3
    from infernux.ui import UIButton, UIFrame, UIText

    bridge = ui.scene.create_game_object("Bridge Group")
    bridge.set_parent(ui.root)
    btn = ui.add(UIButton, parent=bridge)
    btn.width, btn.height = 120.0, 40.0
    btn.set_rect(40.0, 50.0, 120.0, 40.0, 1920.0, 1080.0)
    sibling = ui.add(UIText, parent=bridge)
    sibling.text = "Bridge Sibling"
    sibling.set_rect(40.0, 110.0, 200.0, 32.0, 1920.0, 1080.0)

    panel = ui.add(UIFrame)
    panel.raycast_target = False
    panel.set_rect(300.0, 200.0, 240.0, 120.0, 1920.0, 1080.0)
    panel_btn = ui.add(UIButton, parent=panel.game_object)
    panel_btn.set_rect(320.0, 220.0, 100.0, 40.0, 1920.0, 1080.0)

    rebuilt, _ = ui.frame()
    assert rebuilt
    assert ui.canvas.raycast(60.0, 60.0, layout_width=1920.0, layout_height=1080.0) is btn
    assert ui.canvas.raycast(340.0, 235.0, layout_width=1920.0, layout_height=1080.0) is panel_btn

    # Moving an ordinary bridge GameObject (no UI component) must invalidate all
    # descendant packets together and move raycast hitboxes in lockstep.
    bridge.transform.local_position = Vector3(
        bridge.transform.local_position.x + 200.0,
        bridge.transform.local_position.y - 80.0,
        0.0,
    )
    ui.matches_fresh()
    assert ui.canvas.raycast(60.0, 60.0, layout_width=1920.0, layout_height=1080.0) is None
    assert ui.canvas.raycast(260.0, 140.0, layout_width=1920.0, layout_height=1080.0) is btn
    # Materializing native RectLayout on one sibling must not shift it away from unbound siblings.
    _ = btn.rect_transform
    assert btn.get_rect(1920.0, 1080.0) == pytest.approx((240.0, 130.0, 120.0, 40.0))
    assert sibling.get_rect(1920.0, 1080.0) == pytest.approx((240.0, 190.0, 200.0, 32.0))

    # Moving a non-raycast_target UIFrame container must also update child hitboxes.
    panel.game_object.transform.local_position = Vector3(
        panel.game_object.transform.local_position.x + 150.0,
        panel.game_object.transform.local_position.y,
        0.0,
    )
    ui.matches_fresh()
    assert ui.canvas.raycast(340.0, 235.0, layout_width=1920.0, layout_height=1080.0) is None
    assert ui.canvas.raycast(490.0, 235.0, layout_width=1920.0, layout_height=1080.0) is panel_btn


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_parent_min_size_constraint_reflows_fast_rect_chain_children(ui):
    from infernux.ui import ScreenAlignH, UIFrame, UIText

    parent = ui.add(UIFrame)
    parent.width, parent.height = 160.0, 80.0
    parent.set_rect(100.0, 100.0, 160.0, 80.0, 1920.0, 1080.0)
    child = ui.add(UIText, parent=parent.game_object)
    child.align_h = ScreenAlignH.Right
    child.width, child.height = 60.0, 24.0
    child.set_rect(200.0, 110.0, 60.0, 24.0, 1920.0, 1080.0)
    # Materialize native RectLayout chain so _fast_rect_chain_unchanged is active.
    _ = parent.rect_transform, child.rect_transform

    ui.frame()
    assert ui.frame() == (False, [])
    parent.min_width = 460.0
    commands = ui.matches_fresh()
    text_cmd = next(args for name, args, _ in commands if name == "add_text")
    assert text_cmd[1] == pytest.approx(350.0)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_sealed_presentation_retry_defers_transform_invalidation_to_next_capture(ui):
    from infernux.lib import Vector3

    bridge = ui.scene.create_game_object("Retry Bridge")
    bridge.set_parent(ui.root)
    label = ui.add(parent=bridge)
    label.text = "Deferred move"
    label.set_rect(50.0, 60.0, 120.0, 30.0, 1920.0, 1080.0)
    world = int(ui.scene._runtime_world_id)

    def submit(frame):
        ui.renderer.commands.clear()
        ui.submission.submit(
            force=True,
            world_id=world,
            target_size=(1920, 1080),
            capture_key=(world, 1, frame, 0, 10),
        )
        return tuple(ui.renderer.commands)

    first = submit(1)
    # Move parent bridge before retrying sealed frame 1: frame 1 must stay sealed,
    # while frame 2 must observe the buffered invalidation and re-capture at +300px.
    bridge.transform.local_position = Vector3(
        bridge.transform.local_position.x + 300.0,
        bridge.transform.local_position.y,
        0.0,
    )
    assert submit(1) == first
    second = submit(2)
    assert second != first
    first_x = next(args[1] for name, args, _ in first if name == "add_text")
    second_x = next(args[1] for name, args, _ in second if name == "add_text")
    assert second_x - first_x == pytest.approx(300.0)


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_incomplete_glyph_packet_and_zero_measure_retry_until_atlas_ready(ui, monkeypatch):
    from infernux.ui import TextResizeMode, UIText

    label = ui.add(UIText)
    label.text = "大.远.征"
    label.font_size = 176.0
    label.resize_mode = TextResizeMode.AutoWidth

    ready = [False]
    real_measure = ui.renderer.measure_text

    def staged_measure(text, size, *rest):
        if not ready[0]:
            return 0.0, 0.0
        return real_measure(text, size, *rest)

    monkeypatch.setattr(ui.renderer, "measure_text", staged_measure)
    ui.renderer._packet_glyphs_incomplete = True

    rebuilt1, _ = ui.frame()
    assert rebuilt1
    # Must not lock _text_layout_key to 1x1 while glyphs are unavailable.
    assert getattr(label, "_text_layout_key", None) is None
    assert ui.submission._command_packets.has_pending_glyphs

    ready[0] = True
    ui.renderer._packet_glyphs_incomplete = False
    rebuilt2, commands2 = ui.frame()
    assert rebuilt2
    assert not ui.submission._command_packets.has_pending_glyphs
    assert label.get_resolved_size()[0] > 400.0
    text_cmd = next(args for name, args, _ in commands2 if name == "add_text")
    assert text_cmd[3] - text_cmd[1] > 400.0


@pytest.mark.parametrize("ui", [False], indirect=True, ids=["screen"])
def test_submission_pass_deduplicates_imported_texture_queries_across_elements(ui):
    from infernux.core.asset_ref import TextureRef
    from infernux.ui import UIImage

    images = [ui.add(UIImage) for _ in range(12)]
    for idx, image in enumerate(images):
        image.texture = TextureRef(guid="atlas-texture")
        image.set_rect(idx * 10, 0, 8, 8, 1920, 1080)

    native = ui.submission._engine_ref().get_native_engine()
    query = native._get_imported_texture_ui_texture_id
    polled = []

    def observe_query(key, guid, *rest):
        polled.append(guid)
        return query(key, guid, *rest)

    native._get_imported_texture_ui_texture_id = observe_query
    rebuilt, commands = ui.frame()
    assert rebuilt
    assert sum(name == "add_image" for name, _, _ in commands) == 12
    assert polled.count("atlas-texture") <= 2

    polled.clear()
    images[0].uv_rect = (0.0, 0.0, 0.5, 0.5)
    images[1].uv_rect = (0.5, 0.0, 0.5, 0.5)
    images[2].uv_rect = (0.0, 0.5, 0.5, 0.5)
    assert ui.frame()[0]
    assert polled.count("atlas-texture") == 1
