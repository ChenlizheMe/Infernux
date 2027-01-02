"""Public animation authoring workflows and invalid document boundaries."""

from __future__ import annotations


import pytest


from infernux.core.animation_timeline import (
    AnimationTimeline,
    TimelineKeyframe,
    INTERP_CONSTANT,
    INTERP_LINEAR,
    INTERP_EASE_IN_OUT,
    APPLY_ABSOLUTE,
)


def test_sample_zero_span_coincident_keys():
    tl = AnimationTimeline(
        keyframes=[
            TimelineKeyframe(time=1.0, position=[1, 0, 0]),
            TimelineKeyframe(time=1.0, position=[2, 0, 0]),
        ]
    )
    result = tl.sample(1.0)
    assert result is not None  # must not divide by zero


def test_timeline_rejects_duplicate_keyframe_ids():
    first = TimelineKeyframe(stable_id="same")
    second = TimelineKeyframe(stable_id="same")
    timeline = AnimationTimeline(keyframes=[first, second])

    with pytest.raises(ValueError, match="must be unique"):
        timeline.to_dict()


@pytest.mark.parametrize(
    "interp,fraction", [(INTERP_CONSTANT, 0.0), (INTERP_LINEAR, 0.25), (INTERP_EASE_IN_OUT, 0.15625)]
)
def test_authored_timeline_samples_all_transform_channels_and_boundaries(interp, fraction):
    first = TimelineKeyframe(time=0.0, position=[0, 0, 0], rotation=[0, 0, 0], scale=[1, 1, 1])
    last = TimelineKeyframe(time=2.0, position=[10, 0, 0], rotation=[0, 90, 0], scale=[3, 3, 3], interp=interp)
    timeline = AnimationTimeline(keyframes=[last, first])
    position, rotation, scale = timeline.sample(0.5)
    assert position == pytest.approx([10 * fraction, 0, 0])
    assert rotation == pytest.approx([0, 90 * fraction, 0])
    assert scale == pytest.approx([1 + 2 * fraction] * 3)
    assert timeline.sample(-1.0)[0] == [0.0, 0.0, 0.0]
    assert timeline.sample(3.0)[0] == [10.0, 0.0, 0.0]
    assert timeline.keyframes == [last, first]
    position[0] = 999
    assert first.position == [0, 0, 0] and last.position == [10, 0, 0]


def test_timeline_document_and_file_preserve_stable_keyframe_identity(tmp_path):
    first = TimelineKeyframe(time=0.0, position=[1, 2, 3])
    last = TimelineKeyframe(time=3.5, position=[7, 8, 9], rotation=[10, 20, 30], scale=[2, 2, 2])
    timeline = AnimationTimeline(name="Spin", duration=3.5, apply_mode=APPLY_ABSOLUTE, keyframes=[first, last])
    assert not timeline.save()
    document = timeline.to_dict()
    assert "file_path" not in document
    restored = AnimationTimeline.from_dict(document)
    assert restored.to_dict() == document
    assert restored.find_keyframe(first.stable_id).position == [1.0, 2.0, 3.0]
    assert restored.find_keyframe("missing") is None
    path = str(tmp_path / "Spin.animtimeline")
    assert timeline.save(path)
    loaded = AnimationTimeline.load(path)
    assert loaded.to_dict() == document
    loaded.keyframes[0].position[0] = 100
    assert first.position == [1, 2, 3]


@pytest.mark.parametrize("contents", [None])
def test_timeline_load_rejects_unreadable_documents(tmp_path, contents):
    path = tmp_path / "Invalid.animtimeline"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    assert AnimationTimeline.load(str(path)) is None


def test_prepared_track_keeps_key_boundaries_and_rebinds_constant_pose():
    from infernux.core._timeline_playback import TimelinePlayback

    class Target:
        def __init__(self):
            self.writes = []

        def set_local_trs(self, *pose):
            self.writes.append(pose)

    a, b = Target(), Target()
    for values in ((1, 1, 1, 1), (1, 3, 4, 7)):
        clip = AnimationTimeline(apply_mode=APPLY_ABSOLUTE, keyframes=[
            TimelineKeyframe(time=t, position=[v, 0, 0])
            for v, t in zip(values, (0., .4, .4, 1.))
        ])
        track = TimelinePlayback(clip, None)
        for t in (0., .1, .4, .41, 1., .1):
            track.apply(a, t)
            assert a.writes[-1][:3] == tuple(clip.sample(t)[0])
        if values[0] == values[-1]:
            assert len(a.writes) == 1
        track.apply(b, .2)
        assert b.writes[-1][:3] == tuple(clip.sample(.2)[0])


def test_constant_joint_loop_keeps_clock_across_wraps_and_rebinding():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from infernux.core._timeline_playback import TimelinePlayback
    from infernux.core.timeline_fsm_runtime import TimelineFSMRuntime

    clip = AnimationTimeline(duration=.75, apply_mode=APPLY_ABSOLUTE, keyframes=[
        TimelineKeyframe(time=0.), TimelineKeyframe(time=.75),
    ])
    owner = TimelineFSMRuntime()
    owner._playing = True
    owner.playback_speed = 1.5
    owner._state = SimpleNamespace(loop=True, speed=.5, transitions=[])
    owner._timeline_playback = TimelinePlayback(clip, None)
    a, b = Mock(), Mock()
    for dt in (0., .25, .75, 3.5):
        owner.update(dt, a)
    assert owner.normalized_time == .5
    assert a.set_local_trs.call_count == 1
    owner.update(0., b)
    b.set_local_trs.assert_called_once_with(*a.set_local_trs.call_args.args)
    owner._state.loop = False
    owner.update(.5, b)
    assert not owner.is_playing


def test_held_track_rebinds_and_checks_transitions_without_resampling(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from infernux.core import _timeline_playback as playback
    from infernux.core.timeline_fsm_runtime import TimelineFSMRuntime

    sample = Mock(wraps=playback._sample_pose)
    monkeypatch.setattr(playback, "_sample_pose", sample)
    clip = AnimationTimeline(duration=1., apply_mode=APPLY_ABSOLUTE, keyframes=[
        TimelineKeyframe(time=0.), TimelineKeyframe(time=1., position=[2., 0., 0.]),
    ])
    owner = TimelineFSMRuntime()
    owner._playing = True
    owner._state = SimpleNamespace(loop=True, speed=1., transitions=[])
    owner._timeline_playback = playback.TimelinePlayback(clip, None)
    a, b = Mock(), Mock()
    owner.update(.25, a)
    owner.update(0., a)
    assert sample.call_count == 1
    owner.update(0., b)
    assert sample.call_count == 2
    assert b.set_local_trs.call_args == a.set_local_trs.call_args
    owner.update(1., b)
    assert owner.normalized_time == .25
    owner._state.transitions = [object()]
    owner._try_transition = Mock()
    owner.update(0., b)
    owner._try_transition.assert_called_once_with(b)
    owner._state.transitions.clear()
    owner._state.loop = False
    owner.update(.9, b)
    assert not owner.is_playing
    assert b.set_local_trs.call_args.args[:3] == (2., 0., 0.)
