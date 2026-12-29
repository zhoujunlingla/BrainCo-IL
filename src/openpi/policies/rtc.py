"""Inference-time Real-Time Chunking helpers.

This module intentionally contains only runtime configuration and mask
construction.  The ordinary policy path does not import or call these helpers
unless RTC is explicitly selected by the deployment frontend.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np


@dataclasses.dataclass(frozen=True)
class RTCConfig:
    """Runtime configuration for guided and training-time RTC."""

    prefix_horizon: int = 8
    max_guidance_weight: float = 5.0
    schedule: str = "exp"
    mode: str = "auto"
    max_delay_steps: int | None = None
    clean_time: float = 0.0

    def validate(self, action_horizon: int) -> None:
        if self.mode not in ("auto", "guided", "training_time_hard_prefix"):
            raise ValueError(f"unsupported RTC mode {self.mode!r}")
        if self.max_delay_steps is not None and (
            type(self.max_delay_steps) is not int or not 0 <= self.max_delay_steps < action_horizon
        ):
            raise ValueError(f"max_delay_steps must be an integer in [0, {action_horizon})")
        if not math.isfinite(self.clean_time) or not 0.0 <= self.clean_time <= 1.0:
            raise ValueError("clean_time must be finite and in [0, 1]")
        if action_horizon <= 1:
            raise ValueError("RTC requires action_horizon > 1")
        if not 1 <= self.prefix_horizon <= action_horizon:
            raise ValueError(f"RTC prefix_horizon must be in [1, {action_horizon}], got {self.prefix_horizon}")
        if not math.isfinite(self.max_guidance_weight) or self.max_guidance_weight <= 0:
            raise ValueError("RTC max_guidance_weight must be finite and > 0")
        if self.schedule.lower() != "exp":
            raise ValueError(f"unsupported RTC schedule {self.schedule!r}; this deployment currently supports 'exp'")

    def validate_delay(self, inference_delay: int, training_time_rtc) -> None:
        if inference_delay < 0:
            raise ValueError("RTC inference_delay must be >= 0")
        limit = self.max_delay_steps
        if getattr(training_time_rtc, "enabled", False):
            trained = training_time_rtc.max_delay
            limit = trained if limit is None else min(limit, trained)
        if limit is not None and inference_delay > limit:
            raise ValueError(f"RTC inference_delay {inference_delay} exceeds max_delay {limit}")


def build_exp_prefix_weights(
    *,
    action_horizon: int,
    inference_delay: int,
    prefix_horizon: int,
    available_prefix_steps: int,
) -> np.ndarray:
    """Build the RTC exponential soft mask as ``float32[H, 1]``.

    The first ``inference_delay`` available actions receive full weight.  The
    rest decay exponentially until ``prefix_horizon``; actions outside the
    available previous-chunk prefix receive zero weight.
    """

    action_horizon = int(action_horizon)
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be > 0, got {action_horizon}")
    available = min(max(0, int(available_prefix_steps)), action_horizon)
    end = min(max(0, int(prefix_horizon)), available)
    start = min(max(0, int(inference_delay)), end)

    weights = np.zeros((action_horizon,), dtype=np.float32)
    weights[:start] = 1.0
    decay_steps = end - start
    if decay_steps > 0:
        linear = np.linspace(1.0, 0.0, decay_steps + 2, dtype=np.float32)[1:-1]
        weights[start:end] = linear * np.expm1(linear) / np.float32(math.e - 1.0)
    return weights[:, None]
