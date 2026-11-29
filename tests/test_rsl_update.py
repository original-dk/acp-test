from copy import deepcopy

import pytest
import torch

from acp_stairs.rsl_update import RslPPOUpdater


def config():
    return dict(hidden=[16, 8], initial_std=.3, rollout_steps=4, epochs=2, minibatches=2,
                clip=.2, gamma=.99, gae_lambda=.95, value_coefficient=1., entropy_coefficient=.006,
                max_grad_norm=1., target_kl=.02, learning_rate=1e-5)


def collect(updater, device):
    values, rewards, dones = [], [], []
    for t in range(4):
        state = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
        with torch.no_grad():
            action = updater.act(state)
            values.append(updater.algorithm.transition.values.squeeze(-1).clone())
            assert action.shape == (2, 23)
        following = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
        reward = torch.tensor([.1, -.2], device=device)
        done = torch.tensor([t in (1, 3), False], device=device)
        updater.process_step(following, reward, done)
        rewards.append(reward); dones.append(done)
    expected = torch.zeros(4, 2, device=device)
    with torch.no_grad():
        last = updater.algorithm.critic(updater.observations(following)).squeeze(-1)
        gae = torch.zeros(2, device=device)
        for t in reversed(range(4)):
            nv = last if t == 3 else values[t+1]
            mask = (~dones[t]).float()
            gae = rewards[t]+.99*mask*nv-values[t]+.99*.95*mask*gae
            expected[t] = gae+values[t]
    return following, expected


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required"))])
def test_official_rsl_gae_asymmetric_observations_update_and_checkpoint(device):
    torch.manual_seed(17)
    updater = RslPPOUpdater(config(), 2, device)
    before = deepcopy(updater.algorithm.save())
    state = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
    with torch.no_grad():
        actor = updater.deterministic_action(state)
        torch.testing.assert_close(actor, updater.deterministic_action((state[0], state[1]*100)))
    final, expected = collect(updater, device)
    metrics = updater.update(final)
    torch.testing.assert_close(updater.algorithm.storage.returns.squeeze(-1), expected)
    assert metrics["optimizer_steps"] > 0
    assert updater.algorithm.schedule == "adaptive"
    saved = updater.algorithm.save()
    for key in ("actor_state_dict", "critic_state_dict"):
        assert any(not torch.equal(before[key][k], v) for k,v in saved[key].items())
    restored = RslPPOUpdater(config(), 2, device)
    restored.algorithm.load(saved, load_cfg=None, strict=True)
    torch.testing.assert_close(restored.deterministic_action(final), updater.deterministic_action(final))


def test_rsl_stores_raw_sample_while_environment_applies_projected_target():
    from acp_stairs.genesis_env import GenesisTracker
    updater = RslPPOUpdater(config(), 2, "cpu")
    with torch.no_grad():
        updater.algorithm.actor.mlp.output_layer.weight.zero_()
        updater.algorithm.actor.mlp.output_layer.bias.fill_(1000.)
        state = (torch.zeros(2, 468), torch.zeros(2, 353))
        raw = updater.act(state)
        original = raw.clone()
    env = GenesisTracker.__new__(GenesisTracker)
    env.num_envs = 2; env.active = list(range(23)); env.default = torch.zeros(29)
    env.joint_bounds = torch.tensor([[-1.5, 1.5]]*29); env.action_clip = 10.
    applied, target = env.project_action(raw)
    updater.process_step(state, torch.zeros(2), torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(updater.algorithm.storage.actions[0], original)
    torch.testing.assert_close(raw, original)
    assert applied.abs().max() <= 6. and target.abs().max() <= 1.5


def test_integrity_check_detects_corrupted_rollout_before_optimizer():
    updater = RslPPOUpdater(config(), 2, "cpu")
    final, _ = collect(updater, "cpu")
    before = deepcopy(updater.algorithm.actor.state_dict())
    updater.algorithm.storage.distribution_params[0][0, 0, 0] += 2.
    with pytest.raises(RuntimeError, match="integrity failed before PPO"):
        updater.update(final)
    for name, value in updater.algorithm.actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_wrapper_matches_native_ppo_update_exactly():
    torch.manual_seed(31)
    cfg = config()
    updater = RslPPOUpdater(cfg, 2, "cpu")
    final, _ = collect(updater, "cpu")
    native = RslPPOUpdater(cfg, 2, "cpu").algorithm
    native.load(deepcopy(updater.algorithm.save()), load_cfg=None, strict=True)
    source, target = updater.algorithm.storage, native.storage
    target.observations.copy_(source.observations)
    for name in ("actions", "rewards", "dones", "values", "actions_log_prob"):
        getattr(target, name).copy_(getattr(source, name))
    target.distribution_params = tuple(p.clone() for p in source.distribution_params)
    target.step = source.step
    rng = torch.get_rng_state()
    metrics = updater.update(final)
    torch.set_rng_state(rng)
    with torch.no_grad():
        native.compute_returns(updater.observations(final))
    losses, stats = native.update()
    assert metrics["policy_loss"] == losses["surrogate"]
    assert metrics["learning_rate"] == stats["Optimizer/learning_rate"]
    assert "kl_early_stop" not in metrics and "update_retry_count" not in metrics
    actual, expected = updater.algorithm.save(), native.save()
    for key in ("actor_state_dict", "critic_state_dict"):
        for name, value in actual[key].items():
            torch.testing.assert_close(value, expected[key][name], rtol=0, atol=0)
