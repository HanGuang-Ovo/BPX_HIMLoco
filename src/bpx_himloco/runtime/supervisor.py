"""Deterministic high-level behavior state machine for BPX.

Ported from BPX_DreamWaQ runtime.supervisor. Defaults follow configs/sim2sim/bpx_flat.toml.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

from .transition import SlewRateLimiter


@dataclass(frozen=True)
class SupervisorConfig:
    """上层状态机、command 过滤器和策略切换器的集中参数。"""

    command_scale: tuple[float, float, float] = (1.0, 0.5, 1.0)
    command_slew_rate: tuple[float, float, float] = (1.5, 1.0, 2.0)
    walk_enter_threshold: float = 0.12
    walk_exit_threshold: float = 0.05
    walk_enter_delay: float = 0.15
    walk_exit_delay: float = 0.30
    minimum_walk_time: float = 0.30
    stop_linear_speed: float = 0.05
    stop_angular_speed: float = 0.10
    stand_confirm_time: float = 0.20
    stopping_timeout: float = 1.50
    fall_base_height: float = 0.20
    fall_tilt: float = 0.70
    init_start_max_tilt: float = 0.35
    init_abort_tilt: float = 0.55
    init_base_height: float = 0.36
    init_tilt: float = 0.25
    init_confirm_time: float = 0.50
    action_blend_duration: float = 0.30

    @property
    def recovery_base_height(self) -> float:
        return self.init_base_height

    @property
    def recovery_tilt(self) -> float:
        return self.init_tilt

    @property
    def recovery_confirm_time(self) -> float:
        return self.init_confirm_time


class BehaviorMode(str, Enum):
    WAITING_INIT = "waiting_init"
    STAND = "stand"
    WALK = "walk"
    STOPPING = "stopping"
    INIT = "init"
    RECOVERY = "init"
    DISABLED = "disabled"


@dataclass(frozen=True)
class SupervisorState:
    base_height: float
    tilt: float
    planar_speed: float
    angular_speed: float
    feet_in_contact: int = 4
    init_trajectory_complete: bool = True


@dataclass(frozen=True)
class SupervisorDecision:
    mode: BehaviorMode
    command: npt.NDArray[np.float32]
    mode_changed: bool
    reason: str


class BehaviorSupervisor:
    """使用 RB 触发、稳定确认、迟滞和驻留时间选择起身/站立/行走行为。"""

    def __init__(
        self,
        config: SupervisorConfig | None = None,
        init_available: bool = False,
        *,
        recovery_available: bool | None = None,
        pose_protection: bool = True,
    ):
        self.config = config or SupervisorConfig()
        self.init_available = init_available if recovery_available is None else recovery_available
        self.pose_protection = pose_protection
        self.command_scale = np.asarray(self.config.command_scale, dtype=np.float32)
        self.command_limiter = SlewRateLimiter(self.config.command_slew_rate)
        self.mode = BehaviorMode.STAND
        self.mode_time = 0.0
        self.condition_time = 0.0
        self.condition_name: str | None = None
        self.reason = "initialized"

    def reset(self) -> None:
        self.command_limiter.reset()
        self.mode = (
            BehaviorMode.WAITING_INIT
            if self.init_available and not self.pose_protection
            else BehaviorMode.STAND
        )
        self.mode_time = 0.0
        self.condition_time = 0.0
        self.condition_name = None
        self.reason = "reset"

    def command_activity(self, command: npt.ArrayLike) -> float:
        command_array = np.asarray(command, dtype=np.float32)
        if command_array.shape != (3,) or not np.all(np.isfinite(command_array)):
            raise ValueError("supervisor command 必须为 [vx, vy, wz] 三个有限数")
        return float(np.max(np.abs(command_array) / self.command_scale))

    def _transition(self, mode: BehaviorMode, reason: str) -> bool:
        if mode == self.mode:
            return False
        self.mode = mode
        self.mode_time = 0.0
        self.condition_time = 0.0
        self.condition_name = None
        self.reason = reason
        if mode in (
            BehaviorMode.WAITING_INIT,
            BehaviorMode.STAND,
            BehaviorMode.INIT,
            BehaviorMode.DISABLED,
        ):
            self.command_limiter.reset()
        return True

    def _condition_duration(self, name: str, active: bool, dt: float) -> float:
        if not active:
            self.condition_time = 0.0
            self.condition_name = None
            return 0.0
        if self.condition_name != name:
            self.condition_time = 0.0
            self.condition_name = name
        self.condition_time += dt
        return self.condition_time

    def update(
        self,
        raw_command: npt.ArrayLike,
        state: SupervisorState,
        dt: float,
        init_requested: bool = False,
    ) -> SupervisorDecision:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("supervisor dt 必须大于零")
        command = np.asarray(raw_command, dtype=np.float32)
        activity = self.command_activity(command)
        self.mode_time += dt
        mode_changed = False

        state_values = (state.base_height, state.tilt, state.planar_speed, state.angular_speed)
        if not np.all(np.isfinite(state_values)):
            mode_changed = self._transition(BehaviorMode.DISABLED, "non_finite_state")
        if state.planar_speed < 0.0 or state.angular_speed < 0.0:
            raise ValueError("supervisor 速度模长不能小于零")
        if not 0 <= state.feet_in_contact <= 4:
            raise ValueError("supervisor 足端接触数量必须位于 [0, 4]")

        low_height = state.base_height < self.config.fall_base_height
        excessive_tilt = state.tilt > self.config.fall_tilt
        not_standing = low_height or excessive_tilt
        prone_for_init = low_height and state.tilt < self.config.init_start_max_tilt
        if self.pose_protection and self.mode not in (
            BehaviorMode.WAITING_INIT,
            BehaviorMode.INIT,
            BehaviorMode.DISABLED,
        ) and not_standing:
            if self.init_available and prone_for_init:
                target = BehaviorMode.WAITING_INIT
                reason = "awaiting_init_request"
            else:
                target = BehaviorMode.DISABLED
                reason = "unsupported_init_pose" if self.init_available else "not_standing_without_init"
            mode_changed = self._transition(target, reason)

        if self.mode == BehaviorMode.WAITING_INIT:
            if not self.init_available:
                mode_changed = self._transition(
                    BehaviorMode.DISABLED, "not_standing_without_init"
                ) or mode_changed
            elif not low_height and state.tilt < self.config.fall_tilt:
                mode_changed = self._transition(BehaviorMode.STAND, "already_standing") or mode_changed
            elif self.pose_protection and not prone_for_init:
                mode_changed = self._transition(
                    BehaviorMode.DISABLED, "unsupported_init_pose"
                ) or mode_changed
            elif init_requested:
                mode_changed = self._transition(BehaviorMode.INIT, "init_requested") or mode_changed

        elif self.mode == BehaviorMode.STAND:
            duration = self._condition_duration(
                "walk_enter", activity > self.config.walk_enter_threshold, dt
            )
            if duration >= self.config.walk_enter_delay:
                mode_changed = self._transition(BehaviorMode.WALK, "command_enter") or mode_changed

        elif self.mode == BehaviorMode.WALK:
            can_stop = self.mode_time >= self.config.minimum_walk_time
            duration = self._condition_duration(
                "walk_exit", can_stop and activity < self.config.walk_exit_threshold, dt
            )
            if duration >= self.config.walk_exit_delay:
                mode_changed = self._transition(BehaviorMode.STOPPING, "command_exit") or mode_changed

        elif self.mode == BehaviorMode.STOPPING:
            if activity > self.config.walk_enter_threshold:
                duration = self._condition_duration("walk_resume", True, dt)
                if duration >= self.config.walk_enter_delay:
                    mode_changed = self._transition(BehaviorMode.WALK, "command_resumed") or mode_changed
            else:
                stable = (
                    state.planar_speed < self.config.stop_linear_speed
                    and state.angular_speed < self.config.stop_angular_speed
                    and self.command_activity(self.command_limiter.value) < self.config.walk_exit_threshold
                )
                duration = self._condition_duration("stand_confirm", stable, dt)
                if duration >= self.config.stand_confirm_time:
                    mode_changed = self._transition(BehaviorMode.STAND, "robot_stopped") or mode_changed
                elif self.mode_time >= self.config.stopping_timeout:
                    mode_changed = self._transition(BehaviorMode.STAND, "stopping_timeout") or mode_changed

        elif self.mode == BehaviorMode.INIT:
            if self.pose_protection and state.tilt >= self.config.init_abort_tilt:
                mode_changed = self._transition(
                    BehaviorMode.DISABLED, "init_tilt_abort"
                ) or mode_changed

            initialized = self.mode == BehaviorMode.INIT and (
                state.init_trajectory_complete
                and state.base_height > self.config.init_base_height
                and state.tilt < self.config.init_tilt
                and state.planar_speed < self.config.stop_linear_speed
                and state.angular_speed < self.config.stop_angular_speed
                and state.feet_in_contact == 4
            )
            duration = self._condition_duration("init_confirm", initialized, dt)
            if duration >= self.config.init_confirm_time:
                mode_changed = self._transition(BehaviorMode.STAND, "init_complete") or mode_changed

        target_command = (np.clip(command, -self.command_scale, self.command_scale)
                          if self.mode == BehaviorMode.WALK else np.zeros(3, dtype=np.float32))
        if self.mode in (
            BehaviorMode.WAITING_INIT,
            BehaviorMode.STAND,
            BehaviorMode.INIT,
            BehaviorMode.DISABLED,
        ):
            filtered_command = np.zeros(3, dtype=np.float32)
        else:
            filtered_command = self.command_limiter.update(target_command, dt)
        return SupervisorDecision(
            mode=self.mode,
            command=filtered_command,
            mode_changed=mode_changed,
            reason=self.reason,
        )
