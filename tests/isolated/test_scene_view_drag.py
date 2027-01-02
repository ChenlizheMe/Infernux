"""Regression coverage for Scene viewport gestures via the editor's SDL input queue."""
import os
from pathlib import Path
import subprocess
import sys


def test_prefab_drag_from_project(tmp_path):
    _start_editor(tmp_path, "prefab")


def test_scene_marquee(tmp_path):
    _start_editor(tmp_path, "marquee")


def _start_editor(tmp_path, scenario):
    from tests.isolated import engine_python_path

    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), str(tmp_path), scenario],
        env={**os.environ, "PYTHONPATH": engine_python_path(), "INFERNUX_DATA_ROOT": str(tmp_path / "User")},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SCENE_DRAG_OK" in result.stdout, result.stdout + result.stderr


def _drag_prefab(editor, project):
    from infernux.engine.prefab_manager import save_prefab
    from infernux.engine.undo import UndoManager
    from infernux.lib import AssetRegistry, PrimitiveType, SceneManager, Vector3, get_gui_semantic_snapshot

    native = editor.engine._engine
    scenes = SceneManager.instance()
    scene = scenes.get_active_scene()
    other = scenes.create_scene("Secondary")
    scenes.set_active_scene(scene)
    parent = other.create_game_object("Parent")
    source = scene.create_primitive(PrimitiveType.Cube, "Source")
    source.transform.position = Vector3(5, 2, 3)
    asset = project / "Assets" / "Test.prefab"
    assert save_prefab(source, str(asset), asset_database=AssetRegistry.instance().get_asset_database())
    editor.project_panel.set_current_path(str(asset.parent))
    editor.project_panel.invalidate_dir_cache()
    undo = UndoManager.instance()

    yield from range(4)
    native.select_docked_window("scene_view")
    native.select_docked_window("project")

    def drag(target, owner, objects, expected_height=2.0):
        before = {obj.id for obj in objects()}
        for _ in range(120):
            yield
            points = {t["semantic_id"]: t["click_point"] for t in get_gui_semantic_snapshot()["targets"]
                      if t.get("visible")}
            if target in points and "project.asset.Assets/Test.prefab" in points:
                break
        x, y = points["project.asset.Assets/Test.prefab"]
        u, v = points[target]
        native.queue_synthetic_mouse_motion_input(x, y, 0, 0)
        yield from range(3)
        native.queue_synthetic_mouse_button_input(0, True, x, y)
        yield from range(3)
        native.queue_synthetic_mouse_motion_input(x + 12, y, 12, 0)
        yield from range(3)
        native.queue_synthetic_mouse_motion_input(u, v, u - x - 12, v - y)
        yield from range(4)
        assert {obj.id for obj in objects()} == before, target
        native.queue_synthetic_mouse_button_input(0, False, u, v)
        yield from range(5)
        created, = [obj for obj in objects() if obj.id not in before]
        identity, position = created.id, tuple(created.transform.position)
        assert abs(position[1] - expected_height) < 1e-4, (target, position)
        if target != "scene_view.viewport":
            assert position == (5, 2, 3), (target, position)
        assert scenes.get_active_scene() is scene
        assert undo.undo_description == "Instantiate Prefab"
        undo.undo()
        assert owner.find_by_id(identity) is None
        undo.redo()
        assert tuple(owner.find_by_id(identity).transform.position) == position
        assert {obj.id for obj in objects()} == before | {identity}
        undo.undo()

    yield from drag("scene_view.viewport", scene, scene.get_root_objects, 0.0)
    # Repeat the same drop over a solid surface at y=0.25.
    platform = scene.create_primitive(PrimitiveType.Cube, "Platform")
    platform.transform.position = Vector3(0, -0.25, 0)
    platform.transform.local_scale = Vector3(8, 1, 6)
    yield from drag("scene_view.viewport", scene, scene.get_root_objects, 0.75)
    yield from drag("hierarchy.background", scene, scene.get_root_objects)
    yield from drag(f"hierarchy.scene.{other.world_id}", other, other.get_root_objects)
    yield from drag(f"hierarchy.object.{parent.id}", other, parent.get_children)


def _marquee(editor, project):
    from infernux.engine.interaction import SelectionService, TransientInteractionService
    from infernux.engine.prefab_manager import instantiate_prefab, save_prefab
    from infernux.engine.undo import UndoManager
    from infernux.lib import AssetRegistry, PrimitiveType, SceneManager, Vector3, get_gui_semantic_snapshot

    native = editor.engine._engine
    inspector = editor.inspector_panel
    yield from range(4)
    native.select_docked_window("scene_view")
    for _ in range(120):
        yield
        viewport = next((t for t in get_gui_semantic_snapshot()["targets"]
                         if t["semantic_id"] == "scene_view.viewport" and t["visible"]), None)
        if viewport:
            break
    assert viewport, "Scene did not become interactive"
    left, top, width, height = viewport["rect"]
    scene = SceneManager.instance().get_active_scene()
    selection = SelectionService.instance()

    # Use the actual camera and viewport, independent of DPI and window dimensions.
    def cube(name, x, depth=6):
        ray = native.screen_to_world_ray(x * width, 0.7 * height, width, height)
        obj = scene.create_primitive(PrimitiveType.Cube, name)
        obj.transform.position = Vector3(*(a + depth * b for a, b in zip(ray[:3], ray[3:])))
        obj.transform.local_scale = Vector3(0.4, 0.4, 0.4)
        return obj.id

    first, second, third = cube("Left", 0.25), cube("Middle", 0.47), cube("Right", 0.78)
    cube("Behind camera", 0.35, depth=-6)
    yield from range(6)

    def gesture(start, end, expected, *, modifier=None, cancel=False):
        initial = set(selection.scene_object_ids())
        x, y = left + start[0] * width, top + start[1] * height
        native.queue_synthetic_mouse_motion_input(x, y, 0, 0)
        if modifier:
            native.queue_synthetic_key_input(modifier, True)
        yield from range(3)
        native.queue_synthetic_mouse_button_input(0, True, x, y)
        yield from range(3)
        if end:
            u, v = left + end[0] * width, top + end[1] * height
            native.queue_synthetic_mouse_motion_input(u, v, u - x, v - y)
            x, y = u, v
            yield from range(4)
            assert set(selection.scene_object_ids()) == initial
            if cancel:
                native.queue_synthetic_key_input(41, True)  # Escape
                yield from range(2)
                native.queue_synthetic_key_input(41, False)
                yield from range(2)
        native.queue_synthetic_mouse_button_input(0, False, x, y)
        yield from range(3)
        # Single-pixel picking completes asynchronously after the GPU readback.
        for _ in range(90):
            if set(selection.scene_object_ids()) == expected:
                break
            yield
        if modifier:
            native.queue_synthetic_key_input(modifier, False)
            yield from range(2)
        actual = set(selection.scene_object_ids())
        assert actual == expected, (start, end, modifier, actual, expected)
        assert inspector.get_selected_object_id() == selection.primary_scene_object_id()
        assert inspector.is_multi_selection() == (len(expected) > 1)
        assert not TransientInteractionService.instance().can_cancel

    a, b = (0.14, 0.58), (0.58, 0.82)
    undo = UndoManager.instance()
    history_size = len(undo.action_journal.entries)
    yield from gesture(a, b, {first, second})
    assert len(undo.action_journal.entries) == history_size + 1
    undo.undo()
    assert not selection.scene_object_ids()
    undo.redo()
    assert set(selection.scene_object_ids()) == {first, second}
    yield from gesture((0.78, 0.7), None, {third})
    yield from gesture(b, a, {first, second, third}, modifier=225)
    assert inspector.get_selected_object_id() == third
    yield from gesture(b, a, {third}, modifier=224)
    yield from gesture((0.25, 0.7), None, {first, third}, modifier=225)
    yield from gesture((0.78, 0.7), None, {first, third}, modifier=225)
    assert selection.primary_scene_object_id() == third
    yield from gesture((0.78, 0.7), None, {first}, modifier=224)
    yield from gesture(a, None, set())
    yield from gesture(b, a, {first, second})
    yield from gesture((0.77, 0.69), (0.91, 0.84), {first, second}, cancel=True)
    yield from gesture((0.77, 0.69), (0.91, 0.84), {first, second, third}, modifier=225)
    yield from gesture((0.08, 0.12), (0.18, 0.25), set())

    # D occludes C. Empty groups A and B do not intercept a Scene click.
    root = scene.create_game_object("A")
    group = scene.create_game_object("B")
    back = scene.find_by_id(cube("C", 0.65, depth=7))
    front = scene.find_by_id(cube("D", 0.65, depth=5))
    root.transform.position = group.transform.position = front.transform.position
    group.set_parent(root)
    back.set_parent(root)
    front.set_parent(group)
    yield from range(6)
    for node in (front, back, front):
        yield from gesture((0.65, 0.7), None, {node.id})
    start = front.transform.position
    yield from gesture((0.65, 0.7), (0.69, 0.74), {front.id})
    assert (front.transform.position - start).magnitude > .001
    undo.undo()
    assert (front.transform.position - start).magnitude < .001
    assert selection.primary_scene_object_id() == front.id

    def click_row(obj, *, arrow=False, modifier=None):
        yield from range(5)
        target = next(t for t in get_gui_semantic_snapshot()["targets"]
                      if t["semantic_id"] == f"hierarchy.object.{obj.id}" and t["visible"])
        x, y = target["click_point"]
        if arrow:
            x = target["rect"][0] + target["rect"][3] * .4
        native.queue_synthetic_mouse_motion_input(x, y, 0, 0)
        if modifier:
            native.queue_synthetic_key_input(modifier, True)
        yield from range(3)
        native.queue_synthetic_mouse_button_input(0, True, x, y)
        yield from range(2)
        native.queue_synthetic_mouse_button_input(0, False, x, y)
        yield from range(4)
        if modifier:
            native.queue_synthetic_key_input(modifier, False)
            yield from range(2)
        assert inspector.get_selected_object_id() == selection.primary_scene_object_id()

    yield from click_row(group, arrow=True)
    assert group.id not in editor.hierarchy.get_expanded_object_ids()
    assert inspector.get_selected_object_id() == front.id
    yield from click_row(group, arrow=True)
    assert group.id in editor.hierarchy.get_expanded_object_ids()
    yield from click_row(group)
    assert inspector.get_selected_object_id() == group.id
    yield from click_row(back, modifier=225)
    assert set(selection.scene_object_ids()) == {group.id, front.id, back.id}
    assert inspector.get_selected_object_id() == back.id and inspector.is_multi_selection()
    yield from click_row(front, modifier=224)
    assert set(selection.scene_object_ids()) == {group.id, back.id}
    yield from click_row(group)
    assert selection.scene_object_ids() == (group.id,)
    yield from gesture((0.25, 0.7), None, {first})
    yield from gesture((0.65, 0.7), None, {front.id})

    # The visible member of a linked instance selects the prefab first.
    # Neither an intervening trigger nor the empty grouping parent is a surface.
    asset = project / "Assets" / "Nested.prefab"
    database = AssetRegistry.instance().get_asset_database()
    source = scene.create_game_object("Prefab")
    source.transform.position = Vector3(0, -100, 0)
    child = scene.create_primitive(PrimitiveType.Cube, "Member")
    child.set_parent(source)
    child.transform.local_position = Vector3.zero()
    assert save_prefab(source, str(asset), asset_database=database)
    instance = instantiate_prefab(file_path=str(asset), scene=scene, asset_database=database)
    ray = native.screen_to_world_ray(.35 * width, .7 * height, width, height)
    instance.transform.position = Vector3(*(a + 6 * b for a, b in zip(ray[:3], ray[3:])))
    volume = scene.create_game_object("Invisible")
    volume.transform.position = Vector3(*(a + 4 * b for a, b in zip(ray[:3], ray[3:])))
    volume.add_component("BoxCollider").is_trigger = True
    member = instance.get_children()[0]
    yield from range(6)
    assert native.pick_scene_object_ids(.35 * width, .7 * height, width, height) == [member.id]
    for obj in (instance, member, instance):
        yield from gesture((.35, .7), None, {obj.id})
    yield from click_row(member)
    assert inspector.get_selected_object_id() == member.id
    yield from click_row(instance)
    assert inspector.get_selected_object_id() == instance.id
    # A Hierarchy selection has no prior Scene pick at this pivot.
    yield from gesture((.35, .7), None, {member.id})
    yield from gesture((.35, .7), None, {instance.id})
    yield from gesture((.31, .61), (.39, .79), {member.id})


def _run(project, scenario):
    from infernux import resources
    from infernux.engine.bootstrap import EditorBootstrap
    from infernux.engine.library_sync import sync_resources
    from infernux.lib import LogLevel, get_gui_semantic_snapshot, set_gui_semantic_capture_enabled

    (project / "Assets").mkdir()
    (project / "ProjectSettings").mkdir()
    (project / "ProjectSettings" / "requirements.txt").touch()
    sync_resources(str(project))
    resources.activate_library(str(project))
    editor = EditorBootstrap(str(project), LogLevel.Warn)
    try:
        editor.run()
        native = editor.engine._engine
        set_gui_semantic_capture_enabled(True)
        steps = _drag_prefab(editor, project) if scenario == "prefab" else _marquee(editor, project)
        last_frame = -1
        failure = None

        def step(_dt):
            nonlocal last_frame, failure
            frame = get_gui_semantic_snapshot()["frame"]
            if frame == last_frame:
                return
            last_frame = frame
            try:
                next(steps)
            except StopIteration:
                print("SCENE_DRAG_OK", flush=True)
                native.exit()
            except Exception as exc:
                failure = exc
                native.exit()

        native.set_pre_scene_update_callback(step)
        editor.engine.show()
        editor.engine.run()
        if failure:
            raise failure
    finally:
        editor.engine.exit()


if __name__ == "__main__":
    _run(Path(sys.argv[1]), sys.argv[2])
