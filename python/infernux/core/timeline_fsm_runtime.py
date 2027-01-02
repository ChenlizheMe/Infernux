"""TimelineFSMRuntime — a standalone state machine that plays Timeline states.

A Timeline FSM (``.timelinefsm``) is an :class:`AnimStateMachine` whose states
are all timeline nodes (``kind == 'timeline'``).  This runtime advances the
active state's timeline, drives a target transform (additive or absolute), and
evaluates transitions (exit-time + parameter conditions + triggers) — mirroring
the animator FSM semantics but with no dependency on a renderer.

Used by the :class:`TimelineAction` component; kept renderer-agnostic so it can
be reused elsewhere.
"""

from __future__ import annotations

from typing import Dict, Optional

from infernux.core.anim_state_machine import (
    AnimStateMachine, AnimState, AnimTransition,
)
from infernux.core._timeline_playback import TimelinePlayback
from infernux.core.animation_timeline import AnimationTimeline
from infernux.debug import Debug
from infernux.graph.types import ValueType

def _get_asset_database():
    from infernux.core.assets import AssetManager

    return AssetManager.require_asset_database()


def _resolve_timeline_path(state: AnimState) -> str:
    guid = state.timeline_guid.strip()
    if not guid:
        raise ValueError(f"timeline state '{state.name}' has no asset GUID")
    path = _get_asset_database().get_path_from_guid(guid)
    if not path:
        raise FileNotFoundError(f"timeline asset GUID is not registered: {guid}")
    return path


class TimelineFSMRuntime:
    """Plays a Timeline FSM, driving a supplied transform each frame."""

    def __init__(self):
        self._fsm: Optional[AnimStateMachine] = None
        self._params: Dict[str, object] = {}
        self._pending_triggers: frozenset[str] = frozenset()
        self._timeline_cache: Dict[str, AnimationTimeline] = {}
        self._state_name: str = ""
        self._timeline_playback: Optional[TimelinePlayback] = None
        self._elapsed: float = 0.0
        self._playing: bool = False
        self._playback_revision: int = 0
        self.playback_speed: float = 1.0
        self._state: Optional[AnimState] = None

    # ── Setup ──────────────────────────────────────────────────────────
    def set_fsm(self, fsm: Optional[AnimStateMachine]):
        self._fsm = fsm
        self._timeline_cache = {}
        self._params = {}
        self._pending_triggers = frozenset()
        self._state_name = ""
        self._timeline_playback = None
        self._elapsed = 0.0
        self._playing = False
        self._state = None
        if fsm is not None:
            for p in fsm.parameters:
                if p.value_type.value_type is ValueType.BOOL:
                    self._params[p.name] = bool(p.default)
                elif p.value_type.value_type is ValueType.I32:
                    self._params[p.name] = int(p.default)
                else:
                    self._params[p.name] = float(p.default)

    @property
    def fsm(self) -> Optional[AnimStateMachine]:
        return self._fsm

    @property
    def current_state(self) -> str:
        return self._state_name

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def normalized_time(self) -> float:
        if self._timeline_playback is None:
            return 0.0
        dur = self._timeline_playback.span
        state = self._state
        if state is None:
            raise RuntimeError("timeline runtime has no active state")
        if state.loop:
            return (self._elapsed % dur) / dur
        return min(self._elapsed / dur, 1.0)

    # ── Parameter API ──────────────────────────────────────────────────
    def set_parameter(self, name: str, value: object):
        self._params[name] = value
        if name in self._pending_triggers:
            self._pending_triggers -= {name}

    def get_parameter(self, name: str, default: object = None) -> object:
        return self._params.get(name, default)

    def set_bool(self, name: str, value: bool):
        self.set_parameter(name, bool(value))

    def get_bool(self, name: str) -> bool:
        return bool(self._params.get(name, False))

    def set_float(self, name: str, value: float):
        self.set_parameter(name, float(value))

    def get_float(self, name: str) -> float:
        return float(self._params.get(name, 0.0))

    def set_int(self, name: str, value: int):
        self.set_parameter(name, int(value))

    def get_int(self, name: str) -> int:
        return int(self._params.get(name, 0))

    def set_trigger(self, name: str):
        self._params[name] = True
        self._pending_triggers |= {name}

    # ── Playback ───────────────────────────────────────────────────────
    def play(self, state_name: str = "", *, transform=None) -> bool:
        if not self._fsm:
            return False
        name = state_name or self._fsm.default_state
        if not name:
            return False
        return self._enter_state(name, transform)

    def stop(self):
        self._playing = False

    @property
    def needs_update(self) -> bool:
        """Whether this runtime has simulation work for the current frame."""
        return self._playing

    def update(self, delta_time: float, transform=None):
        track = self._timeline_playback
        if track is None or not self._playing:
            return
        state = self._state
        if state.transitions:
            track.advance(self, delta_time, state, transform, self._try_transition, transform)
        elif state.loop and track._constant and transform is track._target:
            # A held joint cannot emit a sample or transition. Keep its exact
            # clock, including multi-loop steps, for later changes of state.
            now = self._elapsed + delta_time * (self.playback_speed * state.speed)
            self._elapsed = now % track.span if now >= track.span else now
        else:
            track.advance(self, delta_time, state, transform, None)

    # ── Internals ──────────────────────────────────────────────────────
    def _resolve_timeline(self, state: AnimState) -> AnimationTimeline:
        key = state.name
        if key in self._timeline_cache:
            return self._timeline_cache[key]
        path = _resolve_timeline_path(state)
        tl = AnimationTimeline.load(path)
        if tl is None:
            raise ValueError(f"failed to load timeline for state '{state.name}': {path}")
        self._timeline_cache[key] = tl
        return tl

    def _enter_state(self, state_name: str, transform) -> bool:
        if not self._fsm:
            return False
        state = self._fsm.get_state(state_name)
        if state is None:
            Debug.log_warning(f"[TimelineFSM] State not found: '{state_name}'")
            return False
        if not getattr(state, "restart_same_clip", False):
            if self._playing and self._state_name == state_name:
                return True
        tl = self._resolve_timeline(state)
        self._playback_revision += 1
        self._state_name = state_name
        self._state = state
        self._timeline_playback = TimelinePlayback(tl, transform)
        self._elapsed = 0.0
        self._playing = True
        self._timeline_playback.apply(transform, 0.0)
        return True

    def _exit_gate_ok(self, state: AnimState) -> bool:
        dur = self._timeline_playback.span
        thr = max(0.0, min(1.0, float(getattr(state, "exit_time_normalized", 1.0))))
        progress = min(max(self._elapsed / dur, 0.0), 1.0)
        return progress + 1e-7 >= thr

    def _try_transition(self, transform):
        state = self._state
        if state is None:
            raise RuntimeError("timeline runtime has no active state")
        transitions = state.transitions
        if not transitions:
            return
        if not self._exit_gate_ok(state):
            return
        for tr in transitions:
            if self._evaluate_condition(tr, state):
                self._consume_triggers(tr)
                self._enter_state(tr.target_state, transform)
                return

    def _evaluate_condition(self, transition: AnimTransition, state: AnimState) -> bool:
        if not transition.conditions:
            # No explicit condition: advance only when a non-looping timeline ends.
            if state.loop:
                return False
            return self._elapsed >= self._timeline_playback.span
        return bool(
            self._fsm
            and self._fsm.evaluate_transition_conditions(
                transition, self._params
            )
        )

    def _consume_triggers(self, transition: AnimTransition):
        if not self._pending_triggers or self._fsm is None:
            return
        consumed = self._pending_triggers.intersection(self._fsm.transition_parameter_names(transition))
        for name in consumed:
            self._params[name] = False
        self._pending_triggers -= consumed
