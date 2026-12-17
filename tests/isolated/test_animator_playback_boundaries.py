"""Playback contracts with real assets, attached animators and native transforms."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

if __name__ != "__main__":
    from tests.isolated import engine_python_path


CASES = [
    *(f"timeline-{kind}-{mode}" for kind in ("sprite", "skeletal")
      for mode in ("transition", "hold", "loop", "clear", "additive")),
    "sprite-shared", "sprite-distinct", "sprite-restart", "sprite-external-sample",
    "sprite-terminal-exact", "sprite-terminal-overshoot",
    "events-long", "events-partitioned", "events-boundary",
    "events-reentrant-switch", "events-reentrant-terminal", "events-reentrant-restart",
]


@pytest.mark.parametrize("case", CASES)
def test_animator_playback_boundary(tmp_path, case):

    # A subprocess must exercise the same source or installed package as its
    # parent. Pytest's pythonpath setting is not inherited by child Python.
    package_root = engine_python_path()
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path), case],
        env=dict(os.environ, PYTHONPATH=package_root), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ANIMATOR_BOUNDARY_OK" in result.stdout


def exercise(project, case):
    from infernux.components import InxComponent
    from infernux.components.sprite_animator import SpriteAnimator
    from infernux.components.skeletal_animator import SkeletalAnimator
    from infernux.components.builtin.sprite_renderer import SpriteRenderer
    from infernux.components.builtin.skinned_mesh_renderer import SkinnedMeshRenderer
    from infernux.core.animation_timeline import AnimationTimeline, TimelineKeyframe, APPLY_ABSOLUTE, APPLY_ADDITIVE
    from infernux.core.anim_state_machine import AnimStateMachine, AnimState, AnimTransition
    from infernux.core.animation_clip import AnimationClip, AnimationFrame
    from infernux.core.animation_event import AnimationEvent
    from infernux.core.asset_ref import AnimStateMachineRef
    from infernux.core.assets import AssetManager
    from infernux.engine.engine import Engine
    from infernux.engine.preferences_store import PreferencesStore
    from infernux.lib import LogLevel, RuntimeMode, SceneManager

    (project / "Assets").mkdir()
    (project / "ProjectSettings").mkdir()
    PreferencesStore()._path = str(project / "preferences.json")
    engine = Engine(LogLevel.Warn, RuntimeMode.Headless)

    def save(name, suffix, asset):
        path = project / "Assets" / (name + suffix)
        assert asset.save(str(path))
        handle = AssetManager.import_asset(str(path))
        assert handle and handle.guid
        return handle.guid

    def attach(fsm, kind="sprite", *, base_pose=None):
        guid = save("Controller", ".animfsm", fsm)
        owner = SceneManager.instance().get_active_scene().create_game_object("Animator")
        if base_pose is not None:
            owner.transform.set_local_trs(*base_pose)
        owner.add_component(SpriteRenderer if kind == "sprite" else SkinnedMeshRenderer)
        actor = owner.add_component(SpriteAnimator if kind == "sprite" else SkeletalAnimator)
        actor.controller = AnimStateMachineRef(guid=guid)
        actor.awake()
        actor.start()
        assert actor.current_state == "A" and actor.is_playing
        return owner, actor

    try:
        engine.init_headless(str(project))
        manager = SceneManager.instance()
        manager.set_active_scene(manager.create_scene("Playback"))
        if case.startswith("timeline-"):
            _, kind, mode = case.split("-")
            additive = mode == "additive"
            timeline = AnimationTimeline(
                duration=1.0, apply_mode=APPLY_ADDITIVE if additive else APPLY_ABSOLUTE, keyframes=[
                    TimelineKeyframe(time=0.0, position=[0.0, 0.0, 0.0]),
                    TimelineKeyframe(time=1.0, position=[8.0, 0.0, 0.0],
                                     rotation=[0.0, 20.0, 0.0], scale=[3.0, 2.0, 1.0]),
                ],
            )
            guid = save("Motion", ".animtimeline", timeline)
            first = AnimState(name="A", kind="timeline", timeline_guid=guid, loop=mode == "loop")
            second = AnimState(name="B", kind="timeline", timeline_guid=guid, loop=False)
            if mode == "transition":
                first.transitions = [AnimTransition(target_state="B")]
            owner, actor = attach(AnimStateMachine(
                mode="2d" if kind == "sprite" else "3d", default_state="A", states=[first, second],
            ), kind, base_pose=(5, 2, 3, 0, 10, 0, 2, 4, 1) if additive else None)
            advance = actor.animation_update if kind == "skeletal" else actor.update
            if additive:
                advance(0.5)
                assert tuple(owner.transform.local_position) == pytest.approx((9.0, 2.0, 3.0))
                assert tuple(owner.transform.local_euler_angles) == pytest.approx((0.0, 20.0, 0.0), abs=1e-4)
                assert tuple(owner.transform.local_scale) == pytest.approx((4.0, 6.0, 1.0))
                return
            if mode == "clear":
                actor.controller = None
                actor.reload_controller()
                assert actor.current_state == "" and not actor.is_playing
                assert actor.normalized_time == 0.0
                advance(2.0)
                assert owner.transform.local_position.x == 0.0
                return
            advance(0.5)
            assert actor.normalized_time == pytest.approx(0.5)
            assert owner.transform.local_position.x == pytest.approx(4.0)
            advance(0.5)
            if mode == "transition":
                assert actor.current_state == "B" and actor.is_playing
                assert actor.normalized_time == 0.0
                assert owner.transform.local_position.x == 0.0
            else:
                assert actor.is_playing is (mode == "loop")
                assert actor.normalized_time == (0.0 if mode == "loop" else 1.0)
                assert owner.transform.local_position.x == (0.0 if mode == "loop" else 8.0)
            return

        from PIL import Image
        from infernux.core.asset_types import (
            TextureImportSettings, TextureType, SpriteFrame, write_texture_import_settings,
        )
        texture_path = project / "Assets" / "Frames.png"
        Image.new("RGBA", (3, 1), (255, 255, 255, 255)).save(texture_path)
        texture = AssetManager.import_asset(str(texture_path))
        ids = [f"{index + 1:032x}" for index in range(3)]
        settings = TextureImportSettings(
            texture_type=TextureType.SPRITE, sprite_frames=[
                SpriteFrame(stable_id=value, name=str(index), x=index, y=0, w=1, h=1)
                for index, value in enumerate(ids)
            ],
        )
        assert write_texture_import_settings(str(texture_path), settings)

        def clip(name, frames, *, events=()):
            return save(name, ".animclip2d", AnimationClip(
                authoring_texture_guid=texture.guid,
                frames=[AnimationFrame(sprite_frame_id=value) for value in frames],
                fps=2.0, events=list(events),
            ))

        if case == "sprite-external-sample":
            assert AssetManager.reimport_asset(str(texture_path))
            second_path = project / "Assets" / "NextSheet.png"
            Image.new("RGBA", (3, 1), (0, 0, 0, 255)).save(second_path)
            second = AssetManager.import_asset(str(second_path))
            assert second.guid != texture.guid
            assert write_texture_import_settings(str(second_path), settings)
            assert AssetManager.reimport_asset(str(second_path))

            calls = []

            class Receiver(InxComponent):
                def on_animation_event(self, function, string_arg, number_arg):
                    calls.append(function)

            owner = manager.get_active_scene().create_game_object("Externally clocked sprite")
            renderer = owner.add_component(SpriteRenderer)
            actor = owner.add_component(SpriteAnimator)
            owner.add_component(Receiver)
            sample = AnimationClip(frames=[AnimationFrame(sprite_frame_id=id_) for id_ in ids],
                                   fps=2.0, events=[AnimationEvent(0.25, "crossed")])
            # A timeline may expose the opening frame before the first start callback.
            actor.sample_clip(sample, 0.5, texture_guid=texture.guid)
            native = renderer._get_bound_native_component()
            assert (native.sprite_guid, native.frame_id) == (texture.guid, ids[1])
            # Both pages deliberately reuse the same local sprite IDs.
            actor.sample_clip(sample, 0.5, texture_guid=second.guid)
            assert (native.sprite_guid, native.frame_id) == (second.guid, ids[1])
            for time, loop, expected in ((10, False, ids[2]), (1.5, True, ids[0]),
                                         (0.5, False, ids[1]), (-1, False, ids[0])):
                actor.sample_clip(sample, time, loop=loop)
                assert (native.sprite_guid, native.frame_id) == (second.guid, expected)
            actor.sample_clip(AnimationClip(), 1.0, texture_guid=texture.guid)
            assert (native.sprite_guid, native.frame_id) == (second.guid, ids[0])
            assert not actor.is_playing and actor.current_state == "" and actor.normalized_time == 0.0

            # Sampling a running FSM leaves its clock and event cursor intact.
            playing = clip("Playing", ids, events=[AnimationEvent(0.25, "crossed")])
            actor.controller = AnimStateMachineRef(guid=save(
                "Clocked", ".animfsm", AnimStateMachine(default_state="A", states=[
                    AnimState(name="A", clip_guid=playing, loop=False),
                ]),
            ))
            actor.awake()
            actor.start()
            actor.update(0.125)
            actor.sample_clip(sample, 1.0, texture_guid=texture.guid)
            assert actor.normalized_time == pytest.approx(0.125 / sample.duration)
            assert actor.current_state == "A" and actor.is_playing and not calls
            assert native.frame_id == ids[2]
            actor.update(0.375)
            assert native.frame_id == ids[1] and calls == ["crossed"]
            return

        if case.startswith("events-reentrant-"):
            terminal = case.endswith("terminal")
            restart = case.endswith("restart")
            calls = []

            class Receiver(InxComponent):
                def on_animation_event(self, function, string_arg, number_arg):
                    calls.append(function)
                    if len(calls) == 1:
                        assert actor.play("A" if restart else "B")

            first = clip("First", [ids[0], ids[1]], events=[
                AnimationEvent(1.0 if terminal else 0.25, "first"),
            ])
            second = clip("Second", [ids[1], ids[2]], events=[AnimationEvent(0.25, "second")])
            owner, actor = attach(AnimStateMachine(default_state="A", states=[
                AnimState(name="A", clip_guid=first, loop=not terminal, restart_same_clip=restart),
                AnimState(name="B", clip_guid=second),
            ]))
            owner.add_component(Receiver)
            actor.update(1.0 if terminal else 0.5)
            assert actor.current_state == ("A" if restart else "B") and actor.is_playing
            assert actor.normalized_time == 0.0
            actor.update(0.3)
            assert calls == ["first", "first" if restart else "second"]
            return

        if case.startswith("events-"):
            calls = []

            class Receiver(InxComponent):
                def on_animation_event(self, function, string_arg, number_arg):
                    calls.append(function)

            # Deliberately unsorted authored order. Dispatch follows playback time.
            events = [AnimationEvent(0.75, "late"), AnimationEvent(0.0, "zero"),
                      AnimationEvent(1.0, "end"), AnimationEvent(0.25, "early")]
            guid = clip("Loop", [ids[0], ids[1]], events=events)
            owner, actor = attach(AnimStateMachine(default_state="A", states=[
                AnimState(name="A", clip_guid=guid, loop=True),
            ]))
            owner.add_component(Receiver)
            actor.update(0.5)
            assert calls == ["zero", "early"]
            calls.clear()
            deltas = ([2.0] if case == "events-long" else
                      [0.25] * 8 if case == "events-partitioned" else [0.5])
            for delta in deltas:
                actor.update(delta)
            expected = (["late", "end", "zero", "early"] * 2
                        if case != "events-boundary" else ["late", "end", "zero"])
            assert calls == expected, (case, calls, expected)
            assert actor.normalized_time == pytest.approx(0.0 if case == "events-boundary" else 0.5)
            return

        terminal = case.startswith("sprite-terminal")
        restart = case == "sprite-restart"
        first = clip("First", [ids[1], ids[0]] if restart else [ids[0], ids[2] if terminal else ids[0]])
        second = clip("Second", [ids[1], ids[2] if case == "sprite-distinct" else ids[0]])
        owner, actor = attach(AnimStateMachine(default_state="A", states=[
            AnimState(name="A", clip_guid=first, loop=not terminal, restart_same_clip=restart),
            AnimState(name="B", clip_guid=second),
        ]))
        renderer = owner.get_component(SpriteRenderer)
        if terminal:
            actor.update(1.0 if case.endswith("exact") else 1.5)
            assert not actor.is_playing and actor.normalized_time == 1.0
            assert renderer.frame_id == ids[2]
            actor.update(5.0)
            assert renderer._get_bound_native_component().frame_id == ids[2]
        else:
            actor.update(0.6)
            assert renderer.frame_id == ids[0]
            assert actor.play("A" if restart else "B")
            assert renderer.frame_id == ids[1]
            actor.update(0.6)
            expected = ids[2] if case == "sprite-distinct" else ids[0]
            assert renderer.frame_id == renderer._get_bound_native_component().frame_id == expected
    finally:
        engine.exit()


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), sys.argv[2])
    print("ANIMATOR_BOUNDARY_OK")
