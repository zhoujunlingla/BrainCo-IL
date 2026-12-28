import logging
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
) -> _policy.Policy:
    """Create a JAX policy from a self-describing BrainCo checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    in_transforms = [
        *repack_transforms.inputs,
        transforms.InjectDefaultPrompt(default_prompt),
        *data_config.data_transforms.inputs,
        transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]
    out_transforms = [
        *data_config.model_transforms.outputs,
        transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.data_transforms.outputs,
        *repack_transforms.outputs,
    ]

    try:
        from openpi.policies import pi05_rba_torch as _pi05_rba  # noqa: PLC0415
        if _pi05_rba.should_use_fast_pi05(train_config):
            logging.info("Loading RBA-optimized PyTorch Pi0.5 engine...")
            return _pi05_rba.create_fast_pi05_policy(
                train_config,
                checkpoint_dir,
                transforms_in=in_transforms,
                transforms_out=out_transforms,
                sample_kwargs=sample_kwargs,
                metadata=train_config.policy_metadata,
            )
    except Exception as exc:
        logging.warning("RBA PyTorch Pi0.5 fast path unavailable (%s); falling back to JAX.", exc)

    logging.info("Loading model...")
    # Preserve diffusion epsilon/scheduler precision; legacy PI/ACT loading is unchanged.
    dtype = jnp.float32 if train_config.model.model_type == _model.ModelType.DIFFUSION else jnp.bfloat16
    model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=dtype))

    return _policy.Policy(
        model,
        transforms=in_transforms,
        output_transforms=out_transforms,
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
    )
