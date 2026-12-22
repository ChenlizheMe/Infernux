"""Small CPU control plane for GPU-resident particle emitters."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .asset import EmitterSettings
from .spawn_schedule import ParticleSpawnScheduleState


@dataclass(frozen=True)
class GpuParticleFrameSchedule:
    spawn_count: int
    spawn_base_id: int
    spawn_generation: int
    system_seed: int
    simulation_step: int
    simulation_time_ticks: int
    delta_time: float
    simulate: bool
    render: bool = True


class GpuParticleEmitterController:
    """Schedules emitter-level work without storing or reading back particles."""

    def __init__(
        self,
        settings: EmitterSettings,
        *,
        playing: bool = True,
        system_seed: int = 0,
    ) -> None:
        if not isinstance(settings, EmitterSettings):
            raise TypeError("GPU particle controller requires EmitterSettings")
        if type(system_seed) is not int or not 0 <= system_seed <= 0xFFFFFFFF:
            raise ValueError("GPU particle system seed must be an unsigned 32-bit integer")
        self.settings = settings
        self.system_seed = system_seed
        self._playing = bool(playing)
        self._spawn_schedule = ParticleSpawnScheduleState(settings, system_seed)
        self._simulation_step = 0
        self._simulation_time_ticks = 0
        self._next_particle_id = 0
        self._spawn_generation = 0
        self._has_output = False
        self.reset(playing=playing)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def simulation_step(self) -> int:
        return self._simulation_step

    @property
    def simulation_time_ticks(self) -> int:
        return self._simulation_time_ticks

    def play(self) -> None:
        self._playing = True

    def pause(self) -> None:
        self._playing = False

    def reset(self, *, playing: bool | None = None) -> None:
        if playing is not None:
            self._playing = bool(playing)
        self._spawn_schedule.reset()
        self._simulation_step = 0
        self._simulation_time_ticks = 0
        self._next_particle_id = 0
        self._spawn_generation = 0
        self._has_output = False

    def _checkpoint(self) -> tuple:
        return (
            self._playing,
            self._spawn_schedule._checkpoint(),
            self._simulation_step,
            self._simulation_time_ticks,
            self._next_particle_id,
            self._spawn_generation,
            self._has_output,
        )

    def _restore(self, checkpoint: tuple) -> None:
        (
            self._playing,
            schedule,
            self._simulation_step,
            self._simulation_time_ticks,
            self._next_particle_id,
            self._spawn_generation,
            self._has_output,
        ) = checkpoint
        self._spawn_schedule._restore(schedule)

    def migrate_to(self, settings: EmitterSettings) -> "GpuParticleEmitterController":
        """Apply compatible settings without resetting emitter-level scheduling."""
        if not isinstance(settings, EmitterSettings):
            raise TypeError("GPU particle controller migration requires EmitterSettings")
        if (
            settings.simulation_space != self.settings.simulation_space
            or settings.bursts != self.settings.bursts
            or settings.duration != self.settings.duration
            or settings.loop != self.settings.loop
            or settings.start_delay != self.settings.start_delay
        ):
            raise ValueError("GPU particle controller settings require an emitter restart")
        migrated = GpuParticleEmitterController(
            settings,
            playing=self._playing,
            system_seed=self.system_seed,
        )
        migrated._spawn_schedule = self._spawn_schedule.migrate_to(settings)
        migrated._simulation_step = self._simulation_step
        migrated._simulation_time_ticks = self._simulation_time_ticks
        migrated._next_particle_id = self._next_particle_id
        migrated._spawn_generation = self._spawn_generation
        migrated._has_output = self._has_output
        return migrated

    def tick(
        self,
        delta_time: float,
        emitter_position=None,
        *,
        enabled: bool = True,
        runtime_managed_playing: bool = False,
        simulation_step: int | None = None,
        simulation_time_ticks: int | None = None,
    ) -> GpuParticleFrameSchedule:
        delta_time = float(delta_time)
        if not math.isfinite(delta_time) or delta_time < 0.0:
            raise ValueError("particle delta_time must be finite and non-negative")
        if type(enabled) is not bool:
            raise TypeError("particle emitter enabled must be a boolean")
        if type(runtime_managed_playing) is not bool:
            raise TypeError("runtime_managed_playing must be a boolean")

        spawn_count = 0
        base_id = self._next_particle_id
        generation = self._spawn_generation
        step = self._simulation_step if simulation_step is None else int(simulation_step)
        executing = enabled and (self._playing or runtime_managed_playing)
        if executing:
            self._has_output = True
            spawn_count = min(
                self._spawn_schedule.advance(delta_time, emitter_position),
                self.settings.capacity,
            )
            # Graph Burst counts are finalized on the GPU after this frame
            # request is published. Reserve one full-capacity ID range so
            # every accepted automatic or queued spawn remains unique without
            # a GPU readback or a second Python/native synchronization point.
            base_id, generation = self._advance_particle_ids(self.settings.capacity)
            if simulation_step is None:
                self._simulation_step = (self._simulation_step + 1) & 0xFFFFFFFF
            else:
                if not 0 <= step <= 0xFFFFFFFF:
                    raise ValueError("particle simulation_step must be an unsigned 32-bit integer")
                self._simulation_step = (step + 1) & 0xFFFFFFFF
            if simulation_time_ticks is None:
                elapsed_ticks = int(round(delta_time * 1_000_000_000.0))
                self._simulation_time_ticks = min(
                    0xFFFFFFFFFFFFFFFF,
                    self._simulation_time_ticks + elapsed_ticks,
                )
            else:
                authoritative_ticks = int(simulation_time_ticks)
                if not 0 <= authoritative_ticks <= 0xFFFFFFFFFFFFFFFF:
                    raise ValueError(
                        "particle simulation_time_ticks must be an unsigned 64-bit integer"
                    )
                self._simulation_time_ticks = authoritative_ticks
        else:
            self._spawn_schedule.observe_position(emitter_position)

        return GpuParticleFrameSchedule(
            spawn_count,
            base_id,
            generation,
            self.system_seed,
            step,
            self._simulation_time_ticks,
            delta_time,
            executing,
            enabled and self._has_output,
        )

    def _advance_particle_ids(self, count: int) -> tuple[int, int]:
        base_id = self._next_particle_id
        generation = self._spawn_generation
        total = base_id + int(count)
        self._next_particle_id = total & 0xFFFFFFFF
        self._spawn_generation = (generation + (total >> 32)) & 0xFFFFFFFF
        return base_id, generation


__all__ = ["GpuParticleEmitterController", "GpuParticleFrameSchedule"]
