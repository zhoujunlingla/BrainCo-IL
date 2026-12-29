"""Training-time RTC regression tests for the JAX model and v1 policy interface."""

import dataclasses
import io
import subprocess
import sys
from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from openpi.deploy import contract
from openpi.deploy import contract_test
from openpi.deploy import policy_inferencer
from openpi.deploy import protocol
from openpi.models import gemma
from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import pi0_config
from openpi.models import rtc_training as rtc
from openpi.policies.policy import Policy
from openpi.policies.rtc import RTCConfig
from openpi.shared import nnx_utils
from openpi.training import config_io


@pytest.mark.parametrize("bad", [
    {"enabled": 1}, {"max_delay": True}, {"max_delay": -1}, {"max_delay": 3.5},
    {"delay_distribution": "linear"}, {"exp_decay": 0.0}, {"exp_decay": float("inf")},
    {"zero_delay_prob": -0.1}, {"zero_delay_prob": 1.1}, {"zero_delay_prob": float("nan")},
    {"enabled": True, "zero_delay_prob": 1}, {"clean_time": -0.01}, {"clean_time": 1.1},
    {"clean_time": float("nan")},
])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        rtc.TrainingTimeRTCConfig(**bad)


def test_config_and_horizon():
    cfg = rtc.TrainingTimeRTCConfig(enabled=True)
    assert rtc.TrainingTimeRTCConfig.from_mapping(cfg.to_dict(), action_horizon=17) == cfg
    with pytest.raises(ValueError):
        cfg.validate_horizon(16)
    with pytest.raises(ValueError):
        pi0_config.Pi0Config(training_time_rtc=cfg)
    assert pi0_config.Pi0Config(pi05=True, training_time_rtc=cfg.to_dict()).training_time_rtc == cfg
    for bad in ({"mode": "other"}, {"max_delay_steps": True}, {"max_delay_steps": 32},
                {"max_delay_steps": -1}, {"clean_time": float("nan")}):
        with pytest.raises(ValueError):
            RTCConfig(**bad).validate(32)


@pytest.mark.parametrize("distribution", rtc.DELAY_DISTRIBUTIONS)
@pytest.mark.parametrize("prob", [0.0, 0.2])
def test_delay_distribution(distribution, prob):
    cfg = rtc.TrainingTimeRTCConfig(enabled=True, delay_distribution=distribution, zero_delay_prob=prob)
    samples = rtc.sample_inference_delays(jax.random.key(42), (256, 512), 32, cfg)
    assert samples.shape == (256, 512) and samples.dtype == jnp.int32
    actual = np.bincount(np.asarray(samples).ravel(), minlength=17) / samples.size
    expected = np.ones(17)
    if distribution == "exp":
        expected = np.exp(-cfg.exp_decay * np.arange(17))
    if distribution == "constant":
        expected[:-1] = 0
    expected = (1 - prob) * expected / expected.sum()
    expected[0] += prob
    print(distribution, prob, actual.tolist())
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.006)


def test_zero_and_clipped_delay():
    for config in (rtc.TrainingTimeRTCConfig(), rtc.TrainingTimeRTCConfig(enabled=True, max_delay=0)):
        np.testing.assert_array_equal(rtc.sample_inference_delays(jax.random.key(1), (4,), 8, config), 0)
    for d, available, expected in [(-1, 10, 0), (8, -1, 0), (9, 3, 3), (40, 60, 32)]:
        mask, effective = rtc.build_hard_prefix_mask(32, d, available)
        assert mask.dtype == np.bool_ and effective == expected
        np.testing.assert_array_equal(mask, np.arange(32) < expected)


def test_flow_targets_and_prefix_gradient():
    actions = jnp.arange(2 * 32 * 3, dtype=jnp.float32).reshape(2, 32, 3)
    noise = -actions
    delays = jnp.array([4, 16])
    mask = jnp.arange(32) >= delays[:, None]
    for t in (jnp.array([0.5, 0.75]), jnp.linspace(0, 1, 64).reshape(2, 32)):
        flow = rtc.prepare_rtc_flow_targets(actions, noise, t, delays)
        times = jnp.broadcast_to(t[:, None] if t.ndim == 1 else t, mask.shape)
        np.testing.assert_array_equal(flow.timestep, jnp.where(mask, times, 0))
        np.testing.assert_array_equal(flow.loss_mask, mask)
        np.testing.assert_array_equal(flow.x_t[~mask], actions[~mask])
        np.testing.assert_allclose(flow.x_t[mask], (times[..., None] * noise + (1 - times[..., None]) * actions)[mask])
        np.testing.assert_array_equal(flow.u_t, noise - actions)
    u = jnp.zeros_like(actions, dtype=jnp.bfloat16)
    v = jnp.ones_like(u)
    loss = rtc.masked_rtc_step_loss(v, u, mask)
    assert loss.dtype == jnp.float32
    np.testing.assert_array_equal(loss[~mask], 0.0)
    np.testing.assert_array_equal(loss, rtc.masked_rtc_step_loss(v.at[~mask].set(73), u.at[~mask].set(-42), mask))
    grad = jax.grad(lambda pred: rtc.masked_rtc_step_loss(pred, u, mask).mean())(v)
    print("prefix_grad_max", float(jnp.max(jnp.abs(grad[~mask]))))
    np.testing.assert_array_equal(grad[~mask], 0.0)
    assert jnp.all(grad[mask] > 0)
    for d in (0, 4, 8, 16, 31):
        m = jnp.broadcast_to(jnp.arange(32) >= d, mask.shape)
        pred = jnp.arange(v.size, dtype=jnp.float32).reshape(v.shape) / 256
        mse = jnp.mean(jnp.square(pred), axis=-1)
        np.testing.assert_allclose(rtc.masked_rtc_step_loss(pred, u, m).mean(), (mse * m).sum() / m.sum(), rtol=1e-6)
        np.testing.assert_allclose(rtc.masked_rtc_step_loss(v, u, m).mean(), 1.0, rtol=1e-6)


def test_tokenwise_modulation():
    norm = gemma.RMSNorm()
    x = jnp.arange(2 * 8 * 16, dtype=jnp.float32).reshape(2, 8, 16)
    cond = jnp.arange(32, dtype=jnp.float32).reshape(2, 16) / 32
    variables = norm.init(jax.random.key(0), x, cond)
    variables["params"]["Dense_0"]["kernel"] = jnp.arange(16 * 48, dtype=jnp.float32).reshape(16, 48) / 1024
    y, gate = norm.apply(variables, x, cond)
    z, gates = norm.apply(variables, x, jnp.broadcast_to(cond[:, None, :], x.shape))
    np.testing.assert_array_equal(y, z)
    np.testing.assert_array_equal(jnp.broadcast_to(gate, x.shape), gates)
    t = jnp.array([0.0, 0.5])
    emb = pi0.posemb_sincos(t, 16, 0.004, 4.0)
    actual = pi0.posemb_sincos(jnp.broadcast_to(t[:, None], (2, 8)), 16, 0.004, 4.0)
    np.testing.assert_array_equal(actual, jnp.broadcast_to(emb[:, None], x.shape))


def test_yaml_and_framed_describe(tmp_path):
    data = tmp_path / "dataset"
    contract_test._dataset(data)
    path = tmp_path / "experiment.yaml"
    contract_test._experiment(path, data, "pi05")
    old = config_io.load_train_config(path)
    assert not old.model.training_time_rtc.enabled
    payload = yaml.safe_load(path.read_text())
    payload["policy"]["action_horizon"] = 32
    payload["model"] = {"training_time_rtc": {"enabled": True, "max_delay": 16, "clean_time": 0.125}}
    path.write_text(yaml.safe_dump(payload))
    new = config_io.load_train_config(path)
    for cfg, enabled in ((old, False), (new, True)):
        ckpt = tmp_path / ("new" if enabled else "old")
        ckpt.mkdir()
        contract.save_policy_contract(cfg, ckpt)
        saved = config_io.save_train_config(cfg, ckpt)
        if not enabled:
            legacy = yaml.safe_load(saved.read_text())
            legacy["train_config"]["fields"]["model"]["fields"].pop("training_time_rtc")
            legacy["content_sha256"] = config_io._plain_hash(legacy["train_config"])
            saved.write_text(yaml.safe_dump(legacy))
        restored = config_io.load_train_config(ckpt)
        assert restored.model.training_time_rtc == cfg.model.training_time_rtc
        request = io.BytesIO()
        protocol.send_frame(request, {"type": "DESCRIBE"})
        protocol.send_frame(request, {"type": "CLOSE"})
        program = (
            "import sys; from openpi.deploy.policy_inferencer import serve; "
            "serve(sys.argv[1]); assert 'jax' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-c", program, str(ckpt)], input=request.getvalue(),
                                capture_output=True, check=True)
        stream = io.BytesIO(result.stdout)
        desc = protocol.recv_frame(stream)
        assert desc["type"] == "CONTRACT" and desc["contract"] == contract.load_policy_contract(ckpt)
        assert protocol.recv_frame(stream)["type"] == "CLOSED"
        caps = desc["capabilities"]
        assert caps["rtc_modes"] == (["training_time_hard_prefix", "guided"] if enabled else ["guided"])
        if enabled:
            assert caps["rtc_default_mode"] == "training_time_hard_prefix" and caps["rtc_max_delay_steps"] == 16
        else:
            assert "rtc_default_mode" not in caps and "rtc_max_delay_steps" not in caps
        policy = SimpleNamespace(supports_rtc=True)
        msg = {"strategy": "rtc", "rtc": {"initial_delay_steps": 1}}
        _, runtime, initial = policy_inferencer._parse_inference_config(msg, policy, restored)
        assert runtime.mode == "auto" and initial == 1
        if enabled:
            assert runtime.max_delay_steps == 16 and runtime.clean_time == 0.125
            msg["rtc"]["initial_delay_steps"] = 17
            with pytest.raises(ValueError, match="initial_delay_steps"):
                policy_inferencer._parse_inference_config(msg, policy, restored)
            msg["rtc"]["mode"] = "guided"
            assert policy_inferencer._parse_inference_config(msg, policy, restored)[1].mode == "guided"


def _original_loss(model, rng, observation, actions):
    """Pre-RTC Pi0.compute_loss at 5bbf261, with train=False."""
    train = False
    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

    batch_shape = actions.shape[:-2]
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    time_expanded = time[..., None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions

    prefix_tokens, prefix_mask_tokens, prefix_ar_mask = model.embed_prefix(observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time)
    input_mask = jnp.concatenate([prefix_mask_tokens, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = pi0.make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
    )
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])

    return jnp.mean(jnp.square(v_t - u_t), axis=-1)


@pytest.fixture(scope="module")
def pi05():
    cfg = pi0_config.Pi0Config(pi05=True, action_horizon=32, max_token_len=8,
                               paligemma_variant="dummy", action_expert_variant="dummy")
    model = cfg.create(jax.random.key(1))
    return cfg, model


def test_zero_delay_n0(pi05):
    cfg, model = pi05
    key = jax.random.key(17)
    obs, actions = cfg.fake_obs(1), cfg.fake_act(1)
    ref = nnx_utils.module_jit(_original_loss.__get__(model))(key, obs, actions)
    disabled = nnx_utils.module_jit(model.compute_loss)(key, obs, actions)
    enabled = dataclasses.replace(cfg, training_time_rtc=rtc.TrainingTimeRTCConfig(enabled=True))
    graphdef, state = nnx.split(model)
    tt = nnx.merge(graphdef, state)
    tt.training_time_rtc = enabled.training_time_rtc
    zero = nnx_utils.module_jit(tt.compute_loss)(key, obs, actions, rtc_delays=jnp.zeros((1,), jnp.int32))
    for label, actual in (("disabled", disabled), ("delay_zero", zero)):
        print(label, "max_abs_diff", float(jnp.max(jnp.abs(ref - actual))))
        assert jnp.all(jnp.isfinite(actual))
        np.testing.assert_array_equal(ref, actual)


def test_jax_hard_prefix_and_policy(pi05):
    cfg, model = pi05
    assert Policy(model).default_rtc_mode == "guided"
    tt = nnx.merge(*nnx.split(model))
    tt.training_time_rtc = rtc.TrainingTimeRTCConfig(enabled=True)
    obs = cfg.fake_obs(1)
    noise = jax.random.normal(jax.random.key(23), (1, 32, cfg.action_dim))
    previous = jnp.ones_like(noise) * 0.25
    sampler = nnx_utils.module_jit(tt.sample_actions_rtc_prefix)
    outputs = []
    for d in (0, 4, 8, 16):
        mask = jnp.arange(32)[None] < d
        pred = sampler(jax.random.key(0), obs, previous, mask, noise=noise)
        assert jnp.all(jnp.isfinite(pred))
        np.testing.assert_array_equal(pred[:, :d], previous[:, :d])
        outputs.append(pred)
    assert jnp.any(outputs[0] != outputs[-1])
    policy = Policy(tt, output_transforms=[lambda out: {**out, "actions": out["actions"] + 1}])
    assert policy.default_rtc_mode == "training_time_hard_prefix"
    raw = jax.tree.map(lambda x: np.asarray(x[0]), obs.to_dict())
    args = dict(previous_actions=np.asarray(previous[0, :4]), rtc_config=RTCConfig(), noise=np.asarray(noise[0]))
    for d in (-1, 17):
        with pytest.raises(ValueError, match="inference_delay"):
            policy.infer_rtc(raw, inference_delay=d, **args)
    result = policy.infer_rtc(raw, inference_delay=8, **args)
    np.testing.assert_array_equal(result["actions"][:4], previous[0, :4])
    assert result["policy_timing"]["rtc_effective_delay_steps"] == 4
    assert result["policy_timing"]["rtc_mode"] == "training_time_hard_prefix"
