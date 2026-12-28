"""Training-time RTC flow targets, delay sampling and hard action prefixes."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

DELAY_DISTRIBUTIONS = ("exp", "uniform", "constant")


@dataclasses.dataclass(frozen=True)
class TrainingTimeRTCConfig:
    enabled: bool = False
    max_delay: int = 16
    delay_distribution: str = "exp"
    exp_decay: float = 0.35
    zero_delay_prob: float = 0.2
    clean_time: float = 0.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")
        if type(self.max_delay) is not int or self.max_delay < 0:
            raise ValueError("max_delay must be a nonnegative integer")
        if self.delay_distribution not in DELAY_DISTRIBUTIONS:
            raise ValueError(f"unknown delay_distribution {self.delay_distribution!r}")
        if self.delay_distribution == "exp" and (not math.isfinite(self.exp_decay) or self.exp_decay <= 0):
            raise ValueError("exp_decay must be positive and finite")
        if not 0.0 <= self.zero_delay_prob <= 1.0:
            raise ValueError("zero_delay_prob must be in [0, 1]")
        if self.enabled and self.max_delay > 0 and self.zero_delay_prob == 1.0:
            raise ValueError("zero_delay_prob must be < 1 when training with positive delays")
        if not math.isfinite(self.clean_time) or not 0.0 <= self.clean_time <= 1.0:
            raise ValueError("clean_time must be finite and in [0, 1]")

    def validate_horizon(self, action_horizon: int) -> None:
        if self.enabled and not 0 <= self.max_delay < action_horizon:
            raise ValueError(f"max_delay must be in [0, {action_horizon})")

    @classmethod
    def from_mapping(cls, raw, *, action_horizon=None) -> TrainingTimeRTCConfig:
        if isinstance(raw, cls):
            config = raw
        elif isinstance(raw, Mapping):
            config = cls(**raw)
        else:
            raise TypeError("training_time_rtc must be a mapping or TrainingTimeRTCConfig")
        if action_horizon is not None:
            config.validate_horizon(action_horizon)
        return config

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class RTCFlowBatch:
    x_t: jax.Array
    u_t: jax.Array
    timestep: jax.Array
    delays: jax.Array
    loss_mask: jax.Array


def sample_inference_delays(rng, batch_shape, action_horizon, config) -> jnp.ndarray:
    config.validate_horizon(action_horizon)
    if not config.enabled or config.max_delay == 0:
        return jnp.zeros(batch_shape, dtype=jnp.int32)
    rng_d, rng_z = jax.random.split(rng)
    if config.delay_distribution == "constant":
        delays = jnp.full(batch_shape, config.max_delay, dtype=jnp.int32)
    elif config.delay_distribution == "uniform":
        delays = jax.random.randint(rng_d, batch_shape, 0, config.max_delay + 1, dtype=jnp.int32)
    else:
        support = jnp.arange(0, config.max_delay + 1, dtype=jnp.float32)
        logits = -config.exp_decay * support
        delays = jax.random.categorical(rng_d, logits, shape=batch_shape).astype(jnp.int32)
    if config.zero_delay_prob > 0.0:
        delays = jnp.where(jax.random.uniform(rng_z, batch_shape) < config.zero_delay_prob, 0, delays)
    return delays


def prepare_rtc_flow_targets(actions, noise, time, delays, *, clean_time=0.0) -> RTCFlowBatch:
    delays = jnp.broadcast_to(jnp.asarray(delays, dtype=jnp.int32), actions.shape[:-2])
    step_idx = jnp.arange(actions.shape[-2], dtype=jnp.int32)
    is_prefix = step_idx < delays[..., None]
    base_time = time[..., None] if time.ndim == actions.ndim - 2 else time
    t_exp = base_time[..., None]
    x_t = jnp.where(is_prefix[..., None], actions, t_exp * noise + (1.0 - t_exp) * actions)
    token_timestep = jnp.where(is_prefix, jnp.asarray(clean_time, dtype=base_time.dtype), base_time)
    return RTCFlowBatch(x_t, noise - actions, token_timestep, delays, ~is_prefix)


def masked_rtc_step_loss(v_t, u_t, loss_mask) -> jnp.ndarray:
    """The trainer averages all slots, so rescale the supervised slots once across the batch."""
    step_mse = jnp.mean(jnp.square(v_t.astype(jnp.float32) - u_t.astype(jnp.float32)), axis=-1)
    mask_f32 = loss_mask.astype(jnp.float32)
    scale = jnp.asarray(mask_f32.size, dtype=jnp.float32) / jnp.maximum(jnp.sum(mask_f32), 1.0)
    return step_mse * mask_f32 * scale


def build_hard_prefix_mask(
    action_horizon: int, inference_delay: int, available_prefix_steps: int
) -> tuple[np.ndarray, int]:
    effective_delay = min(max(0, int(inference_delay)), max(0, int(available_prefix_steps)), int(action_horizon))
    mask = np.zeros(int(action_horizon), dtype=np.bool_)
    mask[:effective_delay] = True
    return mask, effective_delay
