"""Prepared transform trajectory shared by the animation state machines."""

from infernux.core.animation_timeline import APPLY_ADDITIVE, _sample_pose


class TimelinePlayback:
    """Sample a state's timeline against the pose captured on entry."""

    __slots__ = ("duration", "span", "_keys", "_times", "_constant", "_additive", "_base", "_target", "_set_trs", "_last_pose")

    def __init__(self, timeline, transform, *, previous=None):
        self.duration = float(timeline.duration)
        self.span = max(1e-6, self.duration)
        self._keys = keys = timeline.sorted_keys()
        # One prepared clip per state entry. Idle rigs often have several
        # dozen identical keys per joint, even when a sibling is moving.
        self._constant = all(k.position == keys[0].position and k.rotation == keys[0].rotation
                             and k.scale == keys[0].scale for k in keys)
        self._times = None if self._constant else tuple(k.time for k in keys)
        self._additive = timeline.apply_mode == APPLY_ADDITIVE
        if previous is not None:
            self._base = previous._base
        elif transform is None:
            self._base = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        else:
            position, rotation, scale = transform.local_position, transform.local_euler_angles, transform.local_scale
            self._base = (position.x, position.y, position.z, rotation.x, rotation.y, rotation.z,
                          scale.x, scale.y, scale.z)
        self._target = None
        self._set_trs = None
        self._last_pose = None

    def apply(self, transform, time):
        if transform is None:
            return
        if self._constant and transform is self._target:
            return
        sampled = _sample_pose(self._keys, time, True, self._times)
        if sampled is None:
            return
        if transform is not self._target:
            self._target = transform
            self._set_trs = transform.set_local_trs
            self._last_pose = None
        position, rotation, scale = sampled
        if self._additive:
            base = self._base
            pose = (base[0] + position[0], base[1] + position[1], base[2] + position[2],
                    base[3] + rotation[0], base[4] + rotation[1], base[5] + rotation[2],
                    base[6] * scale[0], base[7] * scale[1], base[8] * scale[2])
        else:
            pose = (*position, *rotation, *scale)
        if pose != self._last_pose:
            self._set_trs(*pose)
            self._last_pose = pose

    def advance(self, owner, delta_time, state, transform, try_transition, *transition_args):
        """Advance the owner's clock, returning true when the state finishes."""
        if not owner._playing:
            return False
        revision = owner._playback_revision
        speed = owner.playback_speed * (state.speed if state is not None else 1.0)
        elapsed = owner._elapsed
        owner._elapsed = now = elapsed + delta_time * speed
        finished = now >= self.span
        # A fixed-step attack can hold its sample across several render
        # frames. A newly bound transform still needs that sample immediately.
        if transform is not self._target or (not self._constant and now != elapsed):
            self.apply(transform, self.span if finished else now)
        # Exit-time conditions see the final pose before a loop wraps. A
        # transition can replace the playback while this method is running.
        if try_transition is not None:
            try_transition(*transition_args)
        if not finished or owner._playback_revision != revision or not owner._playing:
            return False
        if state is None or state.loop:
            owner._elapsed %= self.span
            self.apply(transform, owner._elapsed)
            return False
        owner._elapsed = self.span
        owner._playing = False
        return True
